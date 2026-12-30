package anthropic

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"slices"
	"testing"

	"github.com/anthropics/anthropic-sdk-go/option"

	"github.com/martin3zra/llm"
)

// breakpoints are the indexes of the messages with a cache breakpoint.
func breakpoints(t *testing.T, req llm.ChatRequest) []int {
	t.Helper()
	raw, err := json.Marshal(toAnthropicParams(req))
	if err != nil {
		t.Fatal(err)
	}
	var body struct {
		Messages []struct{ Content []map[string]any }
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	var at []int
	for i, m := range body.Messages {
		for _, b := range m.Content {
			if b["cache_control"] != nil {
				at = append(at, i)
			}
		}
	}
	return at
}

func TestCacheSystemCachesTheConversationToo(t *testing.T) {
	q := func(s string) llm.Message { return llm.Message{Role: llm.RoleUser, Text: s} }
	a := func(s string) llm.Message { return llm.Message{Role: llm.RoleAssistant, Text: s} }
	use := llm.Message{Role: llm.RoleAssistant, ToolUse: &llm.ToolUse{ID: "1", Name: "x", Input: json.RawMessage(`{}`)}}
	res := llm.Message{Role: llm.RoleUser, ToolResult: &llm.ToolResult{ToolUseID: "1", Content: "3"}}
	file := llm.Message{Role: llm.RoleUser, Text: "read it", Documents: []llm.Document{{MediaType: llm.MediaPDF, Data: []byte("%PDF")}}}
	for name, c := range map[string]struct {
		msgs []llm.Message
		want []int
	}{
		"first question":   {[]llm.Message{q("one")}, []int{0}},
		"after a tool":     {[]llm.Message{q("one"), use, res}, []int{0, 2}},
		"after more tools": {[]llm.Message{q("one"), use, res, use, res}, []int{0, 4}},
		"next question":    {[]llm.Message{q("one"), use, res, a("3"), q("two")}, []int{4}},
		"its first tool":   {[]llm.Message{q("one"), a("3"), q("two"), use, res}, []int{2, 4}},
		"with a file":      {[]llm.Message{file}, []int{0}},
		"no messages":      {nil, nil},
	} {
		if got := breakpoints(t, llm.ChatRequest{System: "s", Messages: c.msgs, CacheSystem: true}); !slices.Equal(got, c.want) {
			t.Errorf("%s: breakpoints on %v, want %v", name, got, c.want)
		}
		if got := breakpoints(t, llm.ChatRequest{System: "s", Messages: c.msgs}); got != nil {
			t.Errorf("%s: breakpoints on %v without CacheSystem", name, got)
		}
	}
}

func streamed(t *testing.T, events ...string) []llm.Event {
	t.Helper()
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		for _, e := range events {
			var head struct{ Type string }
			_ = json.Unmarshal([]byte(e), &head)
			fmt.Fprintf(w, "event: %s\ndata: %s\n\n", head.Type, e)
		}
	}))
	defer srv.Close()
	ch, err := New("sk-test", option.WithBaseURL(srv.URL), option.WithMaxRetries(0)).
		StreamChat(context.Background(), llm.ChatRequest{Model: "claude", Messages: []llm.Message{{Role: llm.RoleUser, Text: "hi"}}})
	if err != nil {
		t.Fatal(err)
	}
	var got []llm.Event
	for ev := range ch {
		got = append(got, ev)
	}
	return got
}

const (
	msgStart  = `{"type":"message_start","message":{"id":"m","type":"message","role":"assistant","model":"claude","content":[],"usage":{"input_tokens":120,"output_tokens":0}}}`
	textStart = `{"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}`
	textHalf  = `{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Half"}}`
	toolStart = `{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t","name":"x","input":{}}}`
	toolInput = `{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{}"}}`
	blockStop = `{"type":"content_block_stop","index":0}`
	refusal   = `{"type":"message_delta","delta":{"stop_reason":"refusal","stop_details":{"type":"refusal","category":"cyber","explanation":null}},"usage":{"output_tokens":4}}`
	maxTokens = `{"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":4}}`
	msgStop   = `{"type":"message_stop"}`
)

// A refusal is a 200 with no content, part of it, or a whole tool call.
func TestStreamChat_RefusalIsAnError(t *testing.T) {
	for name, events := range map[string][]string{
		"empty":     {msgStart, refusal, msgStop},
		"partway":   {msgStart, textStart, textHalf, blockStop, refusal, msgStop},
		"tool call": {msgStart, toolStart, toolInput, blockStop, refusal, msgStop},
	} {
		got := streamed(t, events...)
		last := got[len(got)-1]
		e, ok := last.Err.(*llm.Error)
		if last.Kind != llm.EventError || !ok || e.Kind != llm.KindRefused || last.Usage == nil || last.Usage.Input != 120 {
			t.Errorf("%s: last = %+v, want a refusal with its usage", name, last)
		}
		for _, ev := range got {
			if ev.Kind == llm.EventToolCall {
				t.Errorf("%s: a tool call of a refused answer got out", name)
			}
		}
	}
}

func TestStreamChat_LengthLimitIsTruncated(t *testing.T) {
	for name, events := range map[string][]string{
		"text":      {msgStart, textStart, textHalf, blockStop, maxTokens, msgStop},
		"tool call": {msgStart, toolStart, toolInput, blockStop, maxTokens, msgStop},
	} {
		got := streamed(t, events...)
		if last := got[len(got)-1]; last.Kind != llm.EventDone || !last.Truncated || last.Usage == nil {
			t.Errorf("%s: last = %+v, want a truncated end", name, last)
		}
		if name == "tool call" && len(got) != 1 {
			t.Errorf("events = %+v, want the cut tool call dropped", got)
		}
	}
}
