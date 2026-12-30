// Package llm defines a vendor-neutral contract between an app's
// tool-calling loop and an LLM backend. Callers work only with the types in
// this file — never with a specific vendor's SDK types — so adding a
// provider is a new adapter package (see anthropic and openai), not a change
// to the caller's loop.
package llm

import (
	"context"
	"encoding/json"
	"fmt"
)

type Role string

const (
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
)

// ToolUse is a model-issued request to call a tool.
type ToolUse struct {
	ID    string
	Name  string
	Input json.RawMessage
}

// ToolResult is the outcome of executing a ToolUse, fed back to the model.
type ToolResult struct {
	ToolUseID string
	Content   string
	IsError   bool
}

// Media types a Document can have.
const (
	MediaPDF  = "application/pdf"
	MediaJPEG = "image/jpeg"
	MediaPNG  = "image/png"
	MediaGIF  = "image/gif"
	MediaWebP = "image/webp"
)

// Document is a file the model reads with a user turn: a PDF, or an image
// such as a photo of a receipt. Data is the raw file, not base64; the
// adapter encodes it. Name is optional; providers that take a file name get
// it (OpenAI requires one for a PDF and gets "document.pdf" when it's empty).
type Document struct {
	MediaType string
	Data      []byte
	Name      string
}

// IsImage reports whether d is one of the image media types.
func (d Document) IsImage() bool {
	switch d.MediaType {
	case MediaJPEG, MediaPNG, MediaGIF, MediaWebP:
		return true
	}
	return false
}

// Message is one turn of conversation history. A single turn carries either
// plain text, a tool use (assistant asked to call a tool), or a tool result
// (the answer being fed back) — never more than one of these three.
//
// A user text turn may also carry Documents, which the model reads before
// Text (providers read a question best after the files it's about).
// Documents on any other turn are an invalid request.
type Message struct {
	Role       Role
	Text       string
	ToolUse    *ToolUse
	ToolResult *ToolResult
	Documents  []Document
}

// CheckDocuments returns a KindInvalidReq error when a message carries
// documents on a turn other than a user text turn, or a document that is
// empty or of a media type no adapter reads. Adapters call it before
// sending, so a bad request fails without a network call.
func CheckDocuments(msgs []Message) error {
	for i, m := range msgs {
		if len(m.Documents) == 0 {
			continue
		}
		if m.Role == RoleAssistant || m.ToolUse != nil || m.ToolResult != nil {
			return NewError(KindInvalidReq, fmt.Sprintf("message %d: documents go only on a user text turn", i), nil)
		}
		for _, d := range m.Documents {
			if len(d.Data) == 0 {
				return NewError(KindInvalidReq, fmt.Sprintf("message %d: document %q is empty", i, d.Name), nil)
			}
			if d.MediaType != MediaPDF && !d.IsImage() {
				return NewError(KindInvalidReq, fmt.Sprintf("message %d: document %q has media type %q; send a PDF, JPEG, PNG, GIF or WebP", i, d.Name, d.MediaType), nil)
			}
		}
	}
	return nil
}

// ToolSpec describes one callable tool. InputSchema is a JSON Schema object,
// vendor-neutral — each adapter translates it into its own wire format.
type ToolSpec struct {
	Name        string
	Description string
	InputSchema json.RawMessage
}

type EventKind string

const (
	EventDelta    EventKind = "delta"
	EventToolCall EventKind = "tool_call"
	EventDone     EventKind = "done"
	EventError    EventKind = "error"
)

// Usage is the token count of one model turn, for metering. Input counts
// uncached prompt tokens; prompt-cache writes and reads are reported apart
// because providers price them differently.
type Usage struct {
	Input      int
	Output     int
	CacheWrite int
	CacheRead  int
}

// Add sums u and v, for totalling several turns.
func (u Usage) Add(v Usage) Usage {
	return Usage{u.Input + v.Input, u.Output + v.Output, u.CacheWrite + v.CacheWrite, u.CacheRead + v.CacheRead}
}

// Event is one unit of streamed output from a provider.
type Event struct {
	Kind    EventKind
	Text    string   // set on EventDelta: an incremental chunk of assistant text
	ToolUse *ToolUse // set on EventToolCall
	Usage   *Usage   // set on EventDone, and on an EventError after output began, when the provider reported it
	Err     error    // set on EventError; normalized, see errors.go
	// Truncated is set on EventDone when the answer reached its length limit
	// (ChatRequest.MaxTokens or the model's own). Tool calls are dropped
	// then: their input may be cut short.
	Truncated bool
	// Stopped is set on EventDone when the stream ended because ctx was
	// cancelled. Usage then holds what the provider reported before the
	// stop (it may be nil), and no tool calls are sent for that turn.
	Stopped bool
}

// ChatRequest is one turn of the tool-calling loop sent to a provider.
type ChatRequest struct {
	System   string
	Messages []Message
	Tools    []ToolSpec
	Model    string
	// ToolChoice, when set, names the one tool the model must call this
	// turn instead of answering in text — for structured extraction, where
	// the tool's input is the result. Empty leaves the choice to the model.
	// It must name one of Tools.
	ToolChoice string
	// CacheSystem asks the provider to cache the prompt: tools and System on
	// their own, for callers that resend a large, unchanged System, and the
	// conversation so far, so the next step of a tool loop or the next
	// question reads it back instead of paying for it again. Providers that
	// cache prefixes on their own (OpenAI) ignore it; prompts below the
	// provider's minimum aren't cached either way.
	CacheSystem bool
	// MaxTokens caps the reply's length. Zero keeps the adapter's default.
	// Providers with a higher minimum (OpenAI's is 16) raise it to theirs.
	MaxTokens int
}

// Provider streams a single model turn. Implementations must close the
// returned channel after emitting a terminal EventDone or EventError. When
// ctx is cancelled mid-stream they end with EventDone{Stopped: true} and the
// usage reported so far, so a caller can still meter a stopped call.
// Callers must keep reading until the channel is closed.
type Provider interface {
	StreamChat(ctx context.Context, req ChatRequest) (<-chan Event, error)
}

// Verifier checks, without spending tokens, that the adapter's API key is
// accepted and can use model: for validating a key and model when they're
// saved. A rejected key comes back as an *Error of KindAuth, an unknown model
// as KindInvalidReq.
type Verifier interface {
	Verify(ctx context.Context, model string) error
}
