// Package openai adapts the Responses API to the vendor-neutral
// llm.Provider interface. It targets Responses rather than Chat Completions
// because newer reasoning models (gpt-6-luna, for one) refuse function
// tools on Chat Completions unless reasoning is switched off.
package openai

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"

	sdk "github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/packages/ssestream"
	"github.com/openai/openai-go/v3/responses"

	"github.com/martin3zra/llm"
)

type Adapter struct {
	client sdk.Client
}

// New builds an adapter scoped to a single caller's API key. Adapters are
// cheap — one is created per chat request from the caller's own key,
// never shared or cached across users.
//
// Unlike the Anthropic SDK, openai-go has no "without environment
// defaults" option — NewClient always reads OPENAI_API_KEY/OPENAI_BASE_URL
// first. option.WithAPIKey below is applied after those environment
// defaults and overrides them for this client instance, so a box-wide
// OPENAI_API_KEY (there shouldn't be one, but if there ever is) can't leak
// into a per-user request.
//
// opts are applied after the key (tests use them for option.WithBaseURL).
func New(apiKey string, opts ...option.RequestOption) *Adapter {
	opts = append([]option.RequestOption{option.WithAPIKey(apiKey)}, opts...)
	return &Adapter{client: sdk.NewClient(opts...)}
}

func (a *Adapter) StreamChat(ctx context.Context, req llm.ChatRequest) (<-chan llm.Event, error) {
	if err := llm.CheckDocuments(req.Messages); err != nil {
		return nil, err
	}
	params := toOpenAIParams(req)

	stream := a.client.Responses.NewStreaming(ctx, params)

	out := make(chan llm.Event)
	go func() {
		defer close(out)
		defer stream.Close()

		var calls []llm.ToolUse
		var usage *llm.Usage
		truncated := false
		for stream.Next() {
			ev := stream.Current()
			switch ev.Type {
			case "response.output_text.delta":
				if d := ev.AsResponseOutputTextDelta().Delta; d != "" {
					out <- llm.Event{Kind: llm.EventDelta, Text: d}
				}
			case "response.refusal.delta":
				// The model declining in its own words, apart from its text.
				if d := ev.AsResponseRefusalDelta().Delta; d != "" {
					out <- llm.Event{Kind: llm.EventDelta, Text: d}
				}
			case "response.output_item.done":
				if item := ev.AsResponseOutputItemDone().Item; item.Type == "function_call" {
					calls = append(calls, llm.ToolUse{
						ID:    item.CallID,
						Name:  item.Name,
						Input: json.RawMessage(item.Arguments.OfString),
					})
				}
			case "response.completed", "response.incomplete":
				usage = toUsage(ev.Response.Usage)
				switch ev.Response.IncompleteDetails.Reason {
				case "content_filter":
					out <- llm.Event{Kind: llm.EventError, Err: llm.NewError(llm.KindRefused, "OpenAI declined this request", nil), Usage: usage}
					return
				case "max_output_tokens":
					truncated = true
				}
			case "response.failed":
				r := ev.AsResponseFailed().Response
				out <- llm.Event{Kind: llm.EventError, Err: streamError(string(r.Error.Code), r.Error.Message), Usage: toUsage(r.Usage)}
				return
			case "error":
				e := ev.AsError()
				out <- llm.Event{Kind: llm.EventError, Err: streamError(e.Code, e.Message)}
				return
			}
		}

		if ctx.Err() != nil {
			// Stopped. The Responses API reports usage only when a response
			// completes, so a stopped one has none to give.
			out <- llm.Event{Kind: llm.EventDone, Stopped: true, Usage: usage}
			return
		}
		if err := stream.Err(); err != nil {
			out <- llm.Event{Kind: llm.EventError, Err: normalizeError(err)}
			return
		}

		if truncated {
			calls = nil
		}
		for i := range calls {
			out <- llm.Event{Kind: llm.EventToolCall, ToolUse: &calls[i]}
		}
		out <- llm.Event{Kind: llm.EventDone, Truncated: truncated, Usage: usage}
	}()

	return out, nil
}

func toUsage(u responses.ResponseUsage) *llm.Usage {
	if u.TotalTokens == 0 {
		return nil
	}
	// input_tokens includes both cache counts.
	cached, written := int(u.InputTokensDetails.CachedTokens), int(u.InputTokensDetails.CacheWriteTokens)
	return &llm.Usage{
		Input:      max(int(u.InputTokens)-cached-written, 0),
		Output:     int(u.OutputTokens),
		CacheWrite: written,
		CacheRead:  cached,
	}
}

// minMaxTokens is the smallest max_output_tokens the Responses API accepts.
const minMaxTokens = 16

// toOpenAIParams maps one ChatRequest onto the Responses request.
func toOpenAIParams(req llm.ChatRequest) responses.ResponseNewParams {
	params := responses.ResponseNewParams{
		Model: req.Model,
		Input: responses.ResponseNewParamsInputUnion{OfInputItemList: toOpenAIInput(req.Messages)},
		Tools: toOpenAITools(req.Tools),
		// Chat Completions kept nothing by default; Responses stores every
		// response on OpenAI's side unless told not to. The caller keeps
		// the history, so there's nothing to gain from storing it.
		Store: sdk.Bool(false),
	}
	if req.System != "" {
		params.Instructions = sdk.String(req.System)
	}
	if req.MaxTokens > 0 {
		// The Responses API rejects max_output_tokens below 16.
		params.MaxOutputTokens = sdk.Int(int64(max(req.MaxTokens, minMaxTokens)))
	}
	if req.ToolChoice != "" {
		params.ToolChoice = responses.ResponseNewParamsToolChoiceUnion{
			OfFunctionTool: &responses.ToolChoiceFunctionParam{Name: req.ToolChoice},
		}
	}
	return params
}

// Verify looks up model: free, no tokens. It fails with 401 for a bad or
// revoked key, and 404 for a model the key can't use.
func (a *Adapter) Verify(ctx context.Context, model string) error {
	if _, err := a.client.Models.Get(ctx, model); err != nil {
		return normalizeError(err)
	}
	return nil
}

// toOpenAIInput maps history onto Responses input items. The system prompt
// isn't one of them: Responses takes it as top-level instructions.
func toOpenAIInput(msgs []llm.Message) responses.ResponseInputParam {
	out := make(responses.ResponseInputParam, 0, len(msgs))
	for _, m := range msgs {
		switch {
		case m.ToolResult != nil:
			// Results are their own item type, matched to the call by
			// call_id, unlike Anthropic which feeds them back as a user turn.
			item := responses.ResponseInputItemParamOfFunctionCallOutput(m.ToolResult.Content)
			item.OfFunctionCallOutput.CallID = param.NewOpt(m.ToolResult.ToolUseID)
			out = append(out, item)
		case m.ToolUse != nil:
			out = append(out, responses.ResponseInputItemParamOfFunctionCall(string(m.ToolUse.Input), m.ToolUse.ID, m.ToolUse.Name))
		case m.Role == llm.RoleAssistant:
			out = append(out, responses.ResponseInputItemParamOfMessage(m.Text, responses.EasyInputMessageRoleAssistant))
		case len(m.Documents) > 0:
			parts := make(responses.ResponseInputMessageContentListParam, 0, len(m.Documents)+1)
			for _, d := range m.Documents {
				parts = append(parts, toOpenAIDocument(d))
			}
			parts = append(parts, responses.ResponseInputContentUnionParam{
				OfInputText: &responses.ResponseInputTextParam{Text: m.Text},
			})
			out = append(out, responses.ResponseInputItemParamOfMessage(parts, responses.EasyInputMessageRoleUser))
		default:
			out = append(out, responses.ResponseInputItemParamOfMessage(m.Text, responses.EasyInputMessageRoleUser))
		}
	}
	return out
}

// toOpenAIDocument maps a PDF to an input_file part and an image to an
// input_image part, both as base64 data URLs. Images go at high detail:
// they're read for exact figures. llm.CheckDocuments has vetted the type.
func toOpenAIDocument(d llm.Document) responses.ResponseInputContentUnionParam {
	url := "data:" + d.MediaType + ";base64," + base64.StdEncoding.EncodeToString(d.Data)
	if d.IsImage() {
		return responses.ResponseInputContentUnionParam{OfInputImage: &responses.ResponseInputImageParam{
			ImageURL: sdk.String(url),
			Detail:   responses.ResponseInputImageDetailHigh,
		}}
	}
	name := d.Name
	if name == "" {
		name = "document.pdf"
	}
	return responses.ResponseInputContentUnionParam{OfInputFile: &responses.ResponseInputFileParam{
		FileData: sdk.String(url),
		Filename: sdk.String(name),
	}}
}

func toOpenAITools(specs []llm.ToolSpec) []responses.ToolUnionParam {
	out := make([]responses.ToolUnionParam, 0, len(specs))
	for _, spec := range specs {
		var schema map[string]any
		// Malformed schemas are a programmer error in the caller's tool list, not a
		// runtime condition to recover from — an empty parameter list is
		// an acceptable degraded fallback rather than crashing the request.
		if json.Unmarshal(spec.InputSchema, &schema) != nil || schema == nil {
			schema = map[string]any{"type": "object", "properties": map[string]any{}}
		}

		fn := &responses.FunctionToolParam{
			Name:       spec.Name,
			Parameters: schema,
			// Strict mode wants every property required and
			// additionalProperties false; callers' schemas aren't written
			// that way.
			Strict: sdk.Bool(false),
		}
		if spec.Description != "" {
			fn.Description = sdk.String(spec.Description)
		}
		out = append(out, responses.ToolUnionParam{OfFunction: fn})
	}
	return out
}

// normalizeError sorts an HTTP failure by status. For a rejected request it
// keeps OpenAI's own reason: it names the parameter at fault and never
// contains the key.
func normalizeError(err error) *llm.Error {
	var apiErr *sdk.Error
	if errors.As(err, &apiErr) {
		// An account over its quota or out of credit is a 429 like
		// throttling, told apart by its code or type.
		if isNoCredit(apiErr.Code, apiErr.Type) {
			return llm.NewError(llm.KindNoCredit, "The OpenAI account is out of credit", err)
		}
		switch apiErr.StatusCode {
		case http.StatusUnauthorized, http.StatusForbidden:
			return llm.NewError(llm.KindAuth, "OpenAI rejected the configured API key", err)
		case http.StatusTooManyRequests:
			return llm.NewError(llm.KindRateLimit, "OpenAI is rate-limiting this request", err)
		case http.StatusBadRequest, http.StatusNotFound:
			msg := "OpenAI rejected the request"
			if apiErr.Message != "" {
				msg += ": " + apiErr.Message
			}
			return llm.NewError(llm.KindInvalidReq, msg, err)
		}
		return llm.NewError(llm.KindUnavailable, "OpenAI API error", err)
	}
	// An error event in the stream, which the SDK reports with the event's
	// raw data: {"error":{"type":...,"code":...,"message":...}}.
	var sErr *ssestream.StreamError
	if errors.As(err, &sErr) {
		var body struct {
			Error struct {
				Type    string `json:"type"`
				Code    string `json:"code"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if json.Unmarshal(sErr.Event.Data, &body) == nil {
			e := body.Error
			code := e.Code
			if isNoCredit(e.Code, e.Type) {
				code = "insufficient_quota"
			}
			return streamError(code, e.Message)
		}
	}
	return llm.NewError(llm.KindUnknown, err.Error(), err)
}

// isNoCredit: OpenAI marks an account out of quota or credit with type or
// code insufficient_quota, and an empty prepaid balance with code
// credit_balance_exhausted.
func isNoCredit(code, typ string) bool {
	return code == "insufficient_quota" || typ == "insufficient_quota" || code == "credit_balance_exhausted"
}

// streamError sorts a failure reported inside the stream, after the HTTP
// request itself succeeded.
func streamError(code, message string) *llm.Error {
	if message == "" {
		message = "OpenAI failed to finish the response"
	}
	cause := errors.New(code + ": " + message)
	if isNoCredit(code, "") {
		return llm.NewError(llm.KindNoCredit, "The OpenAI account is out of credit", cause)
	}
	if code == "rate_limit_exceeded" {
		return llm.NewError(llm.KindRateLimit, "OpenAI is rate-limiting this request", cause)
	}
	return llm.NewError(llm.KindUnavailable, message, cause)
}
