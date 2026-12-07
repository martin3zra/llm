package anthropic

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"

	"github.com/martin3zra/llm"
)

// marshalOne is a test helper: MessageParam's exported fields are behind a
// custom MarshalJSON, so asserting on the wire shape is more robust (and
// more honest about what the API actually receives) than reaching into the
// SDK struct's internals.
func marshalOne(t *testing.T, v any) map[string]any {
	t.Helper()
	raw, err := json.Marshal(v)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatalf("unmarshal into map: %v (raw: %s)", err, raw)
	}
	return m
}

func TestToAnthropicMessages_PlainUserText(t *testing.T) {
	out := toAnthropicMessages([]llm.Message{
		{Role: llm.RoleUser, Text: "what's the status?"},
	})
	if len(out) != 1 {
		t.Fatalf("got %d messages, want 1", len(out))
	}
	m := marshalOne(t, out[0])
	if m["role"] != "user" {
		t.Errorf("role = %v, want user", m["role"])
	}
}

func TestToAnthropicMessages_PlainAssistantText(t *testing.T) {
	out := toAnthropicMessages([]llm.Message{
		{Role: llm.RoleAssistant, Text: "here's the answer"},
	})
	m := marshalOne(t, out[0])
	if m["role"] != "assistant" {
		t.Errorf("role = %v, want assistant", m["role"])
	}
}

func TestToAnthropicMessages_ToolUseBecomesAssistantToolUseBlock(t *testing.T) {
	out := toAnthropicMessages([]llm.Message{
		{ToolUse: &llm.ToolUse{ID: "tu_1", Name: "get_payroll_period_status", Input: json.RawMessage(`{"period_uuid":"abc"}`)}},
	})
	m := marshalOne(t, out[0])
	if m["role"] != "assistant" {
		t.Errorf("role = %v, want assistant", m["role"])
	}
	content, ok := m["content"].([]any)
	if !ok || len(content) != 1 {
		t.Fatalf("content = %v, want a single block", m["content"])
	}
	block := content[0].(map[string]any)
	if block["type"] != "tool_use" || block["id"] != "tu_1" || block["name"] != "get_payroll_period_status" {
		t.Errorf("tool_use block = %+v", block)
	}
}

// TestToAnthropicMessages_ToolResultIsAlwaysUserRole documents a real API
// constraint, not just this code's choice: the Messages API has no
// distinct "tool" role, so a tool result must be fed back as a user turn.
func TestToAnthropicMessages_ToolResultIsAlwaysUserRole(t *testing.T) {
	out := toAnthropicMessages([]llm.Message{
		{ToolResult: &llm.ToolResult{ToolUseID: "tu_1", Content: `{"status":"draft"}`, IsError: false}},
	})
	m := marshalOne(t, out[0])
	if m["role"] != "user" {
		t.Errorf("role = %v, want user (Anthropic has no tool role)", m["role"])
	}
	block := m["content"].([]any)[0].(map[string]any)
	if block["type"] != "tool_result" || block["tool_use_id"] != "tu_1" {
		t.Errorf("tool_result block = %+v", block)
	}
}

func TestToAnthropicMessages_ToolResultErrorFlagPropagates(t *testing.T) {
	out := toAnthropicMessages([]llm.Message{
		{ToolResult: &llm.ToolResult{ToolUseID: "tu_1", Content: "boom", IsError: true}},
	})
	m := marshalOne(t, out[0])
	block := m["content"].([]any)[0].(map[string]any)
	if isErr, _ := block["is_error"].(bool); !isErr {
		t.Errorf("is_error = %v, want true", block["is_error"])
	}
}

func TestToAnthropicTools_MapsNameDescriptionAndSchema(t *testing.T) {
	specs := []llm.ToolSpec{
		{
			Name:        "get_payroll_period_status",
			Description: "look up a period",
			InputSchema: json.RawMessage(`{"type":"object","properties":{"period_uuid":{"type":"string"}},"required":["period_uuid"]}`),
		},
	}
	out := toAnthropicTools(specs)
	if len(out) != 1 {
		t.Fatalf("got %d tools, want 1", len(out))
	}
	m := marshalOne(t, out[0])
	if m["name"] != "get_payroll_period_status" {
		t.Errorf("name = %v", m["name"])
	}
	if m["description"] != "look up a period" {
		t.Errorf("description = %v", m["description"])
	}
	schema, ok := m["input_schema"].(map[string]any)
	if !ok {
		t.Fatalf("input_schema missing or wrong shape: %v", m["input_schema"])
	}
	required, _ := schema["required"].([]any)
	if len(required) != 1 || required[0] != "period_uuid" {
		t.Errorf("input_schema.required = %v, want [period_uuid]", schema["required"])
	}
}

func TestNormalizeError_MapsStatusCodesToKind(t *testing.T) {
	cases := []struct {
		status int
		want   llm.Kind
	}{
		{http.StatusUnauthorized, llm.KindAuth},
		{http.StatusForbidden, llm.KindAuth},
		{http.StatusTooManyRequests, llm.KindRateLimit},
		{http.StatusBadRequest, llm.KindInvalidReq},
		{http.StatusNotFound, llm.KindInvalidReq},
		{http.StatusInternalServerError, llm.KindUnavailable},
	}

	for _, c := range cases {
		apiErr := &sdk.Error{StatusCode: c.status}
		got := normalizeError(apiErr)
		if got.Kind != c.want {
			t.Errorf("status %d: kind = %q, want %q", c.status, got.Kind, c.want)
		}
	}
}

func TestNormalizeError_NonAPIErrorIsUnknown(t *testing.T) {
	got := normalizeError(plainError{})
	if got.Kind != llm.KindUnknown {
		t.Errorf("kind = %q, want unknown", got.Kind)
	}
}

type plainError struct{}

func (plainError) Error() string { return "context deadline exceeded" }

// apiErrorWithBody is an *sdk.Error as the SDK builds it from a response.
func apiErrorWithBody(t *testing.T, status int, body string) *sdk.Error {
	t.Helper()
	e := &sdk.Error{}
	if err := json.Unmarshal([]byte(body), e); err != nil {
		t.Fatalf("unmarshal error body: %v", err)
	}
	e.StatusCode = status
	return e
}

func TestNormalizeError_OutOfCreditIsNoCredit(t *testing.T) {
	cases := map[string]*sdk.Error{
		"400 credit balance": apiErrorWithBody(t, http.StatusBadRequest,
			`{"type":"error","error":{"type":"invalid_request_error","message":"Your credit balance is too low to access the Anthropic API. Please go to Plans & Billing to upgrade or purchase credits."}}`),
		"402 billing_error": apiErrorWithBody(t, http.StatusPaymentRequired,
			`{"type":"error","error":{"type":"billing_error","message":"Billing issue."}}`),
		"402 without a body": {StatusCode: http.StatusPaymentRequired},
	}
	for name, apiErr := range cases {
		if got := normalizeError(apiErr); got.Kind != llm.KindNoCredit {
			t.Errorf("%s: kind = %q, want no_credit", name, got.Kind)
		}
	}
}

func TestNormalizeError_OtherBadRequestKeepsReason(t *testing.T) {
	got := normalizeError(apiErrorWithBody(t, http.StatusBadRequest,
		`{"type":"error","error":{"type":"invalid_request_error","message":"max_tokens: too large"}}`))
	if got.Kind != llm.KindInvalidReq || got.Message != "Anthropic rejected the request: max_tokens: too large" {
		t.Errorf("got %q %q, want invalid_req with the reason", got.Kind, got.Message)
	}
}

func TestToAnthropicParams_MaxTokens(t *testing.T) {
	if got := toAnthropicParams(llm.ChatRequest{Model: "m"}).MaxTokens; got != defaultMaxTokens {
		t.Errorf("default max_tokens = %d, want %d", got, defaultMaxTokens)
	}
	if got := toAnthropicParams(llm.ChatRequest{Model: "m", MaxTokens: 1}).MaxTokens; got != 1 {
		t.Errorf("max_tokens = %d, want 1", got)
	}
}

func TestStreamChat_StoppedReportsUsageSoFar(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		fl := w.(http.Flusher)
		for _, e := range []string{
			`{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","model":"claude","content":[],"usage":{"input_tokens":120,"output_tokens":1}}}`,
			`{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`,
			`{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Half"}}`,
		} {
			var head struct{ Type string }
			_ = json.Unmarshal([]byte(e), &head)
			fmt.Fprintf(w, "event: %s\ndata: %s\n\n", head.Type, e)
		}
		fl.Flush()
		<-r.Context().Done()
	}))
	defer srv.Close()

	a := New("sk-test", option.WithBaseURL(srv.URL), option.WithMaxRetries(0))
	ch, err := a.StreamChat(ctx, llm.ChatRequest{Model: "claude", Messages: []llm.Message{{Role: llm.RoleUser, Text: "hi"}}})
	if err != nil {
		t.Fatal(err)
	}
	var got []llm.Event
	for ev := range ch {
		got = append(got, ev)
		if ev.Kind == llm.EventDelta {
			cancel()
		}
	}
	last := got[len(got)-1]
	if last.Kind != llm.EventDone || !last.Stopped || last.Usage == nil || last.Usage.Input != 120 {
		t.Fatalf("last = %+v (usage %+v)", last, last.Usage)
	}
}

func TestToAnthropicMessages_DocumentsGoBeforeTheText(t *testing.T) {
	out := toAnthropicMessages([]llm.Message{{
		Role: llm.RoleUser,
		Text: "list the rows",
		Documents: []llm.Document{
			{MediaType: llm.MediaPDF, Data: []byte("%PDF"), Name: "ventas.pdf"},
			{MediaType: llm.MediaPNG, Data: []byte{0x89, 'P'}},
		},
	}})
	m := marshalOne(t, out[0])
	content := m["content"].([]any)
	if len(content) != 3 {
		t.Fatalf("content = %v, want document, image, text", content)
	}
	doc := content[0].(map[string]any)
	src := doc["source"].(map[string]any)
	if doc["type"] != "document" || doc["title"] != "ventas.pdf" ||
		src["type"] != "base64" || src["media_type"] != "application/pdf" || src["data"] != "JVBERg==" {
		t.Errorf("document block = %+v", doc)
	}
	img := content[1].(map[string]any)
	src = img["source"].(map[string]any)
	if img["type"] != "image" || src["media_type"] != "image/png" || src["data"] != "iVA=" {
		t.Errorf("image block = %+v", img)
	}
	if text := content[2].(map[string]any); text["type"] != "text" || text["text"] != "list the rows" {
		t.Errorf("text block = %+v", text)
	}
}

func TestStreamChat_RefusesBadDocumentsWithoutACall(t *testing.T) {
	_, err := New("key", option.WithBaseURL("http://127.0.0.1:1")).StreamChat(context.Background(), llm.ChatRequest{
		Model:    "claude-x",
		Messages: []llm.Message{{Role: llm.RoleUser, Text: "x", Documents: []llm.Document{{MediaType: "image/heic", Data: []byte{1}}}}},
	})
	var e *llm.Error
	if !errors.As(err, &e) || e.Kind != llm.KindInvalidReq {
		t.Errorf("err = %v, want KindInvalidReq", err)
	}
}
