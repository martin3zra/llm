// Package agent runs one user turn of a tool-calling conversation over any
// llm.Provider: stream the model's answer, run the tools it asks for, feed
// the results back, and repeat until it answers without calling a tool.
//
// The caller owns storage. Run takes the conversation so far and reports the
// messages the turn added in its done event, so apps with different
// conversation stores can share the loop.
package agent

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/martin3zra/llm"
)

// Tool is one callable tool.
type Tool interface {
	Spec() llm.ToolSpec
	Call(ctx context.Context, input json.RawMessage) (Result, error)
}

// Result is a tool's outcome.
type Result struct {
	Content string // what the model sees
	IsError bool
	// Payload is optional out-of-band data for the caller (a result set id, a
	// chart). It's passed through on the tool_end event and never sent to the
	// model.
	Payload any
}

type Limits struct {
	// MaxIter is the model round-trips that may call tools in a turn. A turn
	// that uses them all gets one more, only to answer.
	MaxIter     int
	ToolTimeout time.Duration // per tool call
}

var DefaultLimits = Limits{MaxIter: 8, ToolTimeout: 10 * time.Second}

type Request struct {
	System string
	// History is the conversation so far, ending with the new user message.
	History []llm.Message
	Model   string
	Tools   []Tool
	Limits  Limits // zero fields fall back to DefaultLimits
	// CacheSystem asks the provider to cache tools and System on every
	// round trip of the turn (llm.ChatRequest.CacheSystem).
	CacheSystem bool
}

type EventKind string

const (
	EventDelta     EventKind = "delta"      // Text
	EventToolStart EventKind = "tool_start" // ToolUse
	EventToolEnd   EventKind = "tool_end"   // ToolUse, Result
	EventDone      EventKind = "done"       // Messages, Usage
	EventStopped   EventKind = "stopped"    // Messages, Usage
	EventError     EventKind = "error"      // Err, Messages, Usage
)

type Event struct {
	Kind    EventKind
	Text    string
	ToolUse *llm.ToolUse
	Result  *Result
	// Messages are the ones this turn appended after Request.History: the
	// assistant's text, its tool uses and the tool results, in order. On
	// stopped they end with the text streamed before the stop, and every
	// tool use has its result (a call cut short is dropped). On error they
	// are the rounds that completed before it.
	Messages []llm.Message
	Usage    llm.Usage // summed over every model round-trip in the turn
	Err      error
}

// ErrTruncated ends a turn whose answer reached its length limit.
// Event.Messages hold it as far as it got.
var ErrTruncated = llm.NewError(llm.KindTruncated, "the answer reached its length limit", nil)

// lastStep asks for the answer once Limits.MaxIter is used up. The model reads
// it after its last results; it isn't part of Event.Messages.
const lastStep = "You have used all the steps allowed for this question. Without calling any more tools, answer the user now, in their language, from the results you already have. If those aren't enough, say what you couldn't find out and suggest a narrower question."

// ErrTooManySteps means the model kept calling tools past Limits.MaxIter, even
// when asked to answer.
var ErrTooManySteps = errors.New("agent: too many tool-calling steps")

// Run executes one turn. The channel ends with exactly one done, stopped or
// error event and is then closed.
//
// Cancelling ctx stops the turn: no further model calls or tools run, and
// the last event is stopped, carrying what the turn produced so far and the
// usage the provider reported up to the stop. That event is delivered even
// though ctx is done, so keep reading until the channel is closed.
func Run(ctx context.Context, p llm.Provider, req Request) <-chan Event {
	out := make(chan Event)
	go func() {
		defer close(out)
		send := func(e Event) bool {
			select {
			case out <- e:
				return true
			case <-ctx.Done():
				return false
			}
		}

		lim := req.Limits
		if lim.MaxIter <= 0 {
			lim.MaxIter = DefaultLimits.MaxIter
		}
		if lim.ToolTimeout <= 0 {
			lim.ToolTimeout = DefaultLimits.ToolTimeout
		}

		specs := make([]llm.ToolSpec, len(req.Tools))
		byName := make(map[string]Tool, len(req.Tools))
		for i, t := range req.Tools {
			specs[i] = t.Spec()
			byName[specs[i].Name] = t
		}

		history := append([]llm.Message(nil), req.History...)
		start := len(history)
		var usage llm.Usage

		// stop ends a stopped turn. partial is the text of the round trip
		// the stop cut short.
		stop := func(partial string) {
			msgs := history[start:]
			if partial != "" {
				msgs = append(msgs, llm.Message{Role: llm.RoleAssistant, Text: partial})
			}
			deliver(out, Event{Kind: EventStopped, Messages: msgs, Usage: usage})
		}
		fail := func(err error) {
			if ctx.Err() != nil {
				stop("")
				return
			}
			deliver(out, Event{Kind: EventError, Err: err, Messages: history[start:], Usage: usage})
		}

		for i := range lim.MaxIter + 1 {
			if ctx.Err() != nil {
				stop("")
				return
			}
			messages, last := history, i == lim.MaxIter
			if last {
				messages = append(slices.Clip(history), llm.Message{Role: llm.RoleUser, Text: lastStep})
			}
			events, err := p.StreamChat(ctx, llm.ChatRequest{
				System: req.System, Messages: messages, Tools: specs, Model: req.Model, CacheSystem: req.CacheSystem,
			})
			if err != nil {
				fail(err)
				return
			}

			var text string
			var calls []*llm.ToolUse
			var streamErr error
			stopped, truncated := false, false
			// Read to the end even after a stop: the provider's last event
			// carries the usage to meter, and it can't send it otherwise.
			for ev := range events {
				switch ev.Kind {
				case llm.EventDelta:
					text += ev.Text
					if !stopped && !send(Event{Kind: EventDelta, Text: ev.Text}) {
						stopped = true
					}
				case llm.EventToolCall:
					calls = append(calls, ev.ToolUse)
				case llm.EventDone:
					if ev.Usage != nil {
						usage = usage.Add(*ev.Usage)
					}
					stopped, truncated = stopped || ev.Stopped, ev.Truncated
				case llm.EventError:
					streamErr = ev.Err
					if ev.Usage != nil {
						usage = usage.Add(*ev.Usage)
					}
				}
			}
			if stopped || ctx.Err() != nil {
				stop(text)
				return
			}
			if streamErr != nil {
				fail(streamErr)
				return
			}

			if text != "" {
				history = append(history, llm.Message{Role: llm.RoleAssistant, Text: text})
			}
			if truncated {
				fail(ErrTruncated)
				return
			}
			if len(calls) == 0 {
				deliver(out, Event{Kind: EventDone, Messages: history[start:], Usage: usage})
				return
			}
			if last {
				break
			}

			for _, call := range calls {
				if !send(Event{Kind: EventToolStart, ToolUse: call}) {
					stop("")
					return
				}
				res := callTool(ctx, byName[call.Name], call, lim.ToolTimeout)
				if ctx.Err() != nil {
					// Cut short: drop the call, so every tool use in the
					// history keeps its result.
					stop("")
					return
				}
				history = append(history,
					llm.Message{Role: llm.RoleAssistant, ToolUse: call},
					llm.Message{Role: llm.RoleUser, ToolResult: &llm.ToolResult{
						ToolUseID: call.ID, Content: res.Content, IsError: res.IsError,
					}})
				if !send(Event{Kind: EventToolEnd, ToolUse: call, Result: &res}) {
					stop("")
					return
				}
			}
		}
		fail(ErrTooManySteps)
	}()
	return out
}

// finalWait is how long the final event waits for a reader: ctx may already be
// done, and a caller that stopped reading must not keep the goroutine.
const finalWait = 5 * time.Second

func deliver(out chan<- Event, e Event) {
	t := time.NewTimer(finalWait)
	defer t.Stop()
	select {
	case out <- e:
	case <-t.C:
	}
}

type toolUseKey struct{}

// ToolUseID returns the id of the model's tool call a Tool.Call is serving,
// so a tool can tie what it records (a run log, a stored result) to that
// call in the conversation history. It's "" outside Run.
func ToolUseID(ctx context.Context) string {
	id, _ := ctx.Value(toolUseKey{}).(string)
	return id
}

func callTool(ctx context.Context, t Tool, call *llm.ToolUse, timeout time.Duration) Result {
	if t == nil {
		return Result{Content: fmt.Sprintf("error: unknown tool %q", call.Name), IsError: true}
	}
	ctx = context.WithValue(ctx, toolUseKey{}, call.ID)
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	res, err := t.Call(ctx, call.Input)
	if err != nil {
		return Result{Content: "error: " + err.Error(), IsError: true}
	}
	return res
}
