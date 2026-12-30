// Package anthropic adapts the Claude Messages API to the vendor-neutral
// llm.Provider interface.
package anthropic

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"strings"
	"sync"

	sdk "github.com/anthropics/anthropic-sdk-go"
	"github.com/anthropics/anthropic-sdk-go/option"

	"github.com/martin3zra/llm"
)

const defaultMaxTokens = 4096

type Adapter struct {
	client sdk.Client
}

// New builds an adapter scoped to a single caller's API key. Adapters are
// cheap — one is created per chat request from the caller's own key,
// never shared or cached across users.
//
// opts are applied after the key (tests use them for option.WithBaseURL).
func New(apiKey string, opts ...option.RequestOption) *Adapter {
	opts = append([]option.RequestOption{
		option.WithAPIKey(apiKey),
		option.WithoutEnvironmentDefaults(), // never fall back to a box-wide ANTHROPIC_API_KEY
	}, opts...)
	return &Adapter{client: sdk.NewClient(opts...)}
}

func (a *Adapter) StreamChat(ctx context.Context, req llm.ChatRequest) (<-chan llm.Event, error) {
	if err := llm.CheckDocuments(req.Messages); err != nil {
		return nil, err
	}
	params := toAnthropicParams(req)
	if req.ToolChoice != "" && forcedChoiceUnsupported(req.Model) {
		params = withAutoToolChoice(params, req.ToolChoice)
	}

	out := make(chan llm.Event)
	go func() {
		defer close(out)
		emitted, usage, err := a.stream(ctx, params, out)
		// Some models (Claude Sonnet/Opus 5.5) reject a forced tool_choice.
		// The rejection comes before any output, so retry once letting the
		// model choose, told to call the named tool, and remember the model.
		if err != nil && !emitted && req.ToolChoice != "" && rejectsForcedChoice(err) {
			noForcedChoice.Store(req.Model, true)
			_, usage, err = a.stream(ctx, withAutoToolChoice(params, req.ToolChoice), out)
		}
		if err != nil {
			out <- llm.Event{Kind: llm.EventError, Err: normalizeError(err), Usage: usage}
		}
	}()

	return out, nil
}

// stream runs one Messages request and sends its events, except errors,
// which it returns with the usage reported before them (nil when none).
// emitted reports whether any event was sent.
func (a *Adapter) stream(ctx context.Context, params sdk.MessageNewParams, out chan<- llm.Event) (emitted bool, usage *llm.Usage, err error) {
	stream := a.client.Messages.NewStreaming(ctx, params)
	defer stream.Close()

	acc := sdk.Message{}
	for stream.Next() {
		event := stream.Current()
		if err := acc.Accumulate(event); err != nil {
			return emitted, toUsage(acc.Usage), err
		}
		if event.Type == "content_block_delta" && event.Delta.Type == "text_delta" {
			out <- llm.Event{Kind: llm.EventDelta, Text: event.Delta.Text}
			emitted = true
		}
	}
	if ctx.Err() != nil {
		// Stopped: report the usage the stream got to (input from
		// message_start, output from the last message_delta) and drop any
		// tool call, whose input may be cut short.
		out <- llm.Event{Kind: llm.EventDone, Stopped: true, Usage: toUsage(acc.Usage)}
		return true, nil, nil
	}
	if err := stream.Err(); err != nil {
		return emitted, toUsage(acc.Usage), err
	}

	switch acc.StopReason {
	case sdk.StopReasonRefusal:
		// A normal 200 with no content, or part of one.
		msg := "Claude declined this request"
		if c := acc.StopDetails.Category; c != "" {
			msg += " (" + string(c) + ")"
		}
		return emitted, toUsage(acc.Usage), llm.NewError(llm.KindRefused, msg, nil)
	case sdk.StopReasonMaxTokens, sdk.StopReasonModelContextWindowExceeded:
		out <- llm.Event{Kind: llm.EventDone, Truncated: true, Usage: toUsage(acc.Usage)}
		return true, nil, nil
	}

	for _, block := range acc.Content {
		if block.Type != "tool_use" {
			continue
		}
		out <- llm.Event{
			Kind: llm.EventToolCall,
			ToolUse: &llm.ToolUse{
				ID:    block.ID,
				Name:  block.Name,
				Input: json.RawMessage(block.Input),
			},
		}
	}
	out <- llm.Event{Kind: llm.EventDone, Usage: toUsage(acc.Usage)}
	return true, nil, nil
}

// toUsage is nil when the stream was stopped before message_start.
func toUsage(u sdk.Usage) *llm.Usage {
	if u.InputTokens == 0 && u.OutputTokens == 0 && u.CacheCreationInputTokens == 0 && u.CacheReadInputTokens == 0 {
		return nil
	}
	return &llm.Usage{
		Input:      int(u.InputTokens),
		Output:     int(u.OutputTokens),
		CacheWrite: int(u.CacheCreationInputTokens),
		CacheRead:  int(u.CacheReadInputTokens),
	}
}

// noForcedChoice holds the models that rejected a forced tool_choice.
var noForcedChoice sync.Map

func forcedChoiceUnsupported(model string) bool {
	_, ok := noForcedChoice.Load(model)
	return ok
}

func rejectsForcedChoice(err error) bool {
	var apiErr *sdk.Error
	return errors.As(err, &apiErr) && apiErr.StatusCode == http.StatusBadRequest &&
		strings.Contains(apiErr.Error(), "tool_choice")
}

// withAutoToolChoice lets the model choose and tells it, in the system
// prompt, to answer by calling tool. It doesn't change params.
func withAutoToolChoice(params sdk.MessageNewParams, tool string) sdk.MessageNewParams {
	params.ToolChoice = sdk.ToolChoiceUnionParam{OfAuto: &sdk.ToolChoiceAutoParam{}}
	system := append([]sdk.TextBlockParam(nil), params.System...)
	system = append(system, sdk.TextBlockParam{
		Text: "Answer only by calling the `" + tool + "` tool, exactly once. Don't reply in text.",
	})
	params.System = system
	return params
}

// toAnthropicParams maps one ChatRequest onto the Messages API request.
func toAnthropicParams(req llm.ChatRequest) sdk.MessageNewParams {
	params := sdk.MessageNewParams{
		Model:     sdk.Model(req.Model),
		MaxTokens: defaultMaxTokens,
		System: []sdk.TextBlockParam{
			{Text: req.System},
		},
		Messages: toAnthropicMessages(req.Messages),
		Tools:    toAnthropicTools(req.Tools),
	}
	if req.MaxTokens > 0 {
		params.MaxTokens = int64(req.MaxTokens)
	}
	if req.ToolChoice != "" {
		params.ToolChoice = sdk.ToolChoiceParamOfTool(req.ToolChoice)
	}
	if req.CacheSystem {
		// A breakpoint on the system block caches tools and system together:
		// the API renders tools first.
		params.System[0].CacheControl = sdk.NewCacheControlEphemeralParam()
		cacheConversation(req.Messages, params.Messages)
	}
	return params
}

// cacheConversation puts a breakpoint on the last message, which the next
// request reads back, and one on the last question. The API looks for an
// earlier entry only a few blocks behind a breakpoint, so after a step with
// many tool calls the question's own still finds everything before it.
// msgs and params hold the same messages, one to one.
func cacheConversation(msgs []llm.Message, params []sdk.MessageParam) {
	last := len(params) - 1
	mark := func(i int) {
		content := params[i].Content
		if cc := content[len(content)-1].GetCacheControl(); cc != nil {
			*cc = sdk.NewCacheControlEphemeralParam()
		}
	}
	for i := last; i >= 0; i-- {
		if m := msgs[i]; m.Role == llm.RoleUser && m.ToolResult == nil {
			mark(i)
			if i == last {
				return
			}
			break
		}
	}
	if last >= 0 {
		mark(last)
	}
}

// Verify looks up model: free, no tokens. It fails with 401/403 for a bad or
// disabled key, and 404 for a model the key can't use.
func (a *Adapter) Verify(ctx context.Context, model string) error {
	_, err := a.client.Models.Get(ctx, model, sdk.ModelGetParams{})
	if err != nil {
		return normalizeError(err)
	}
	return nil
}

func toAnthropicMessages(msgs []llm.Message) []sdk.MessageParam {
	out := make([]sdk.MessageParam, 0, len(msgs))
	for _, m := range msgs {
		switch {
		case m.ToolResult != nil:
			// Tool results are always fed back as a user-role turn per the
			// Messages API — Anthropic doesn't have a distinct "tool" role.
			out = append(out, sdk.NewUserMessage(
				sdk.NewToolResultBlock(m.ToolResult.ToolUseID, m.ToolResult.Content, m.ToolResult.IsError),
			))
		case m.ToolUse != nil:
			out = append(out, sdk.NewAssistantMessage(sdk.ContentBlockParamUnion{
				OfToolUse: &sdk.ToolUseBlockParam{
					ID:    m.ToolUse.ID,
					Name:  m.ToolUse.Name,
					Input: json.RawMessage(m.ToolUse.Input),
				},
			}))
		case m.Role == llm.RoleAssistant:
			out = append(out, sdk.NewAssistantMessage(sdk.NewTextBlock(m.Text)))
		default:
			blocks := make([]sdk.ContentBlockParamUnion, 0, len(m.Documents)+1)
			for _, d := range m.Documents {
				blocks = append(blocks, toAnthropicDocument(d))
			}
			out = append(out, sdk.NewUserMessage(append(blocks, sdk.NewTextBlock(m.Text))...))
		}
	}
	return out
}

// toAnthropicDocument maps a PDF to a document block and an image to an
// image block, both base64. llm.CheckDocuments has vetted the media type.
func toAnthropicDocument(d llm.Document) sdk.ContentBlockParamUnion {
	data := base64.StdEncoding.EncodeToString(d.Data)
	if d.IsImage() {
		return sdk.NewImageBlockBase64(d.MediaType, data)
	}
	block := sdk.NewDocumentBlock(sdk.Base64PDFSourceParam{Data: data})
	if d.Name != "" {
		block.OfDocument.Title = sdk.String(d.Name)
	}
	return block
}

func toAnthropicTools(specs []llm.ToolSpec) []sdk.ToolUnionParam {
	out := make([]sdk.ToolUnionParam, 0, len(specs))
	for _, spec := range specs {
		var schema struct {
			Properties any      `json:"properties"`
			Required   []string `json:"required"`
		}
		// Malformed schemas are a programmer error in the caller's tool list, not a
		// runtime condition to recover from — zero-value schema is an
		// acceptable degraded fallback rather than crashing the request.
		_ = json.Unmarshal(spec.InputSchema, &schema)

		out = append(out, sdk.ToolUnionParam{
			OfTool: &sdk.ToolParam{
				Name:        spec.Name,
				Description: sdk.String(spec.Description),
				InputSchema: sdk.ToolInputSchemaParam{
					Properties: schema.Properties,
					Required:   schema.Required,
				},
			},
		})
	}
	return out
}

func normalizeError(err error) *llm.Error {
	var own *llm.Error
	if errors.As(err, &own) {
		return own
	}
	var apiErr *sdk.Error
	if errors.As(err, &apiErr) {
		var body struct {
			Error struct{ Type, Message string } `json:"error"`
		}
		_ = json.Unmarshal([]byte(apiErr.RawJSON()), &body)
		// An empty account comes back as 402 billing_error, or as a 400
		// saying the credit balance is too low. Check this before the
		// generic 400 below.
		if apiErr.StatusCode == http.StatusPaymentRequired || body.Error.Type == "billing_error" ||
			(apiErr.StatusCode == http.StatusBadRequest && strings.Contains(strings.ToLower(body.Error.Message), "credit balance")) {
			return llm.NewError(llm.KindNoCredit, "The Anthropic account is out of credit", err)
		}
		switch apiErr.StatusCode {
		case http.StatusUnauthorized, http.StatusForbidden:
			return llm.NewError(llm.KindAuth, "Anthropic rejected the configured API key", err)
		case http.StatusTooManyRequests:
			return llm.NewError(llm.KindRateLimit, "Anthropic is rate-limiting this request", err)
		case http.StatusNotFound:
			return llm.NewError(llm.KindInvalidReq, "Anthropic rejected the request (check model name)", err)
		case http.StatusBadRequest:
			msg := "Anthropic rejected the request"
			if body.Error.Message != "" {
				msg += ": " + body.Error.Message
			}
			return llm.NewError(llm.KindInvalidReq, msg, err)
		}
		return llm.NewError(llm.KindUnavailable, "Anthropic API error", err)
	}
	return llm.NewError(llm.KindUnknown, err.Error(), err)
}
