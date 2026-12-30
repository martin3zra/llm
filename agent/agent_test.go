package agent

import (
	"context"
	"encoding/json"
	"errors"
	"testing"
	"time"

	"github.com/martin3zra/llm"
)

// scripted replays one list of events per StreamChat call and records the
// requests it got.
type scripted struct {
	turns [][]llm.Event
	reqs  []llm.ChatRequest
}

func (s *scripted) StreamChat(_ context.Context, req llm.ChatRequest) (<-chan llm.Event, error) {
	s.reqs = append(s.reqs, req)
	var evs []llm.Event
	if len(s.turns) > 0 {
		evs, s.turns = s.turns[0], s.turns[1:]
	}
	ch := make(chan llm.Event, len(evs))
	for _, e := range evs {
		ch <- e
	}
	close(ch)
	return ch, nil
}

type echoTool struct {
	err   error
	delay time.Duration
}

func (echoTool) Spec() llm.ToolSpec {
	return llm.ToolSpec{Name: "echo", InputSchema: json.RawMessage(`{"type":"object"}`)}
}

func (e echoTool) Call(ctx context.Context, input json.RawMessage) (Result, error) {
	if e.delay > 0 {
		select {
		case <-time.After(e.delay):
		case <-ctx.Done():
			return Result{}, ctx.Err()
		}
	}
	if e.err != nil {
		return Result{}, e.err
	}
	return Result{Content: "echo " + string(input), Payload: map[string]int{"rows": 3}}, nil
}

func use(id string) llm.Event {
	return llm.Event{Kind: llm.EventToolCall, ToolUse: &llm.ToolUse{ID: id, Name: "echo", Input: json.RawMessage(`{"q":1}`)}}
}

func done(in, out int) llm.Event {
	return llm.Event{Kind: llm.EventDone, Usage: &llm.Usage{Input: in, Output: out}}
}

func collect(ch <-chan Event) []Event {
	var evs []Event
	for e := range ch {
		evs = append(evs, e)
	}
	return evs
}

func TestRunToolLoop(t *testing.T) {
	p := &scripted{turns: [][]llm.Event{
		{{Kind: llm.EventDelta, Text: "Let me check."}, use("a"), done(100, 10)},
		{{Kind: llm.EventDelta, Text: "There are "}, {Kind: llm.EventDelta, Text: "3."}, done(150, 5)},
	}}
	history := []llm.Message{{Role: llm.RoleUser, Text: "how many?"}}
	evs := collect(Run(context.Background(), p, Request{
		System: "sys", History: history, Model: "m", Tools: []Tool{echoTool{}},
	}))

	var kinds []EventKind
	for _, e := range evs {
		kinds = append(kinds, e.Kind)
	}
	want := []EventKind{EventDelta, EventToolStart, EventToolEnd, EventDelta, EventDelta, EventDone}
	if len(kinds) != len(want) {
		t.Fatalf("events = %v", kinds)
	}
	for i := range want {
		if kinds[i] != want[i] {
			t.Fatalf("events = %v, want %v", kinds, want)
		}
	}

	end := evs[2]
	if end.Result.Content != `echo {"q":1}` || end.Result.Payload == nil {
		t.Errorf("tool_end = %+v", end.Result)
	}

	last := evs[len(evs)-1]
	if last.Usage != (llm.Usage{Input: 250, Output: 15}) {
		t.Errorf("usage = %+v", last.Usage)
	}
	// assistant text, tool use, tool result, final text.
	if len(last.Messages) != 4 || last.Messages[0].Text != "Let me check." || last.Messages[1].ToolUse.ID != "a" ||
		last.Messages[2].ToolResult.ToolUseID != "a" || last.Messages[3].Text != "There are 3." {
		t.Errorf("messages = %+v", last.Messages)
	}
	if len(history) != 1 {
		t.Error("Run modified the caller's history")
	}
	// The second request carried the tool round-trip; the payload never did.
	if got := p.reqs[1].Messages; len(got) != 4 || got[3].ToolResult == nil {
		t.Errorf("second request messages = %+v", got)
	}
	if p.reqs[0].System != "sys" || p.reqs[0].Model != "m" || len(p.reqs[0].Tools) != 1 {
		t.Errorf("first request = %+v", p.reqs[0])
	}
}

func TestRunToolErrorsGoBackToTheModel(t *testing.T) {
	for name, tools := range map[string][]Tool{
		"failing tool": {echoTool{err: errors.New("boom")}},
		"unknown tool": nil,
		"timeout":      {echoTool{delay: time.Second}},
	} {
		p := &scripted{turns: [][]llm.Event{{use("a"), done(1, 1)}, {{Kind: llm.EventDelta, Text: "sorry"}, done(1, 1)}}}
		evs := collect(Run(context.Background(), p, Request{
			History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: tools,
			Limits: Limits{ToolTimeout: 20 * time.Millisecond},
		}))
		if evs[len(evs)-1].Kind != EventDone {
			t.Fatalf("%s: last event = %+v", name, evs[len(evs)-1])
		}
		res := p.reqs[1].Messages[2].ToolResult
		if res == nil || !res.IsError {
			t.Errorf("%s: tool result = %+v", name, res)
		}
	}
}

func TestRunStopsAfterMaxIter(t *testing.T) {
	p := &scripted{turns: [][]llm.Event{{use("a"), done(1, 1)}, {use("b"), done(1, 1)}, {use("c"), done(1, 1)}}}
	evs := collect(Run(context.Background(), p, Request{
		History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: []Tool{echoTool{}}, Limits: Limits{MaxIter: 2},
	}))
	last := evs[len(evs)-1]
	if last.Kind != EventError || !errors.Is(last.Err, ErrTooManySteps) || len(p.reqs) != 3 {
		t.Fatalf("last = %+v after %d requests", last, len(p.reqs))
	}
}

func TestRunPassesProviderErrors(t *testing.T) {
	boom := llm.NewError(llm.KindRateLimit, "slow down", nil)
	p := &scripted{turns: [][]llm.Event{{{Kind: llm.EventDelta, Text: "par"}, {Kind: llm.EventError, Err: boom}}}}
	evs := collect(Run(context.Background(), p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}}))
	last := evs[len(evs)-1]
	if last.Kind != EventError || !errors.Is(last.Err, boom) {
		t.Fatalf("last = %+v", last)
	}
}

func TestRunStopsWhenCancelled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	p := &scripted{turns: [][]llm.Event{{{Kind: llm.EventDelta, Text: "a"}, {Kind: llm.EventDelta, Text: "b"}, done(1, 1)}}}
	ch := Run(ctx, p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}})
	<-ch // first delta
	cancel()
	for range ch {
	}
	// The channel closed without the caller draining every event: no leak.
}

type idTool struct{ seen *string }

func (idTool) Spec() llm.ToolSpec {
	return llm.ToolSpec{Name: "echo", InputSchema: json.RawMessage(`{"type":"object"}`)}
}

func (t idTool) Call(ctx context.Context, _ json.RawMessage) (Result, error) {
	*t.seen = ToolUseID(ctx)
	return Result{Content: "ok"}, nil
}

func TestToolSeesItsCallID(t *testing.T) {
	var seen string
	p := &scripted{turns: [][]llm.Event{{use("call_42"), done(1, 1)}, {done(1, 1)}}}
	collect(Run(context.Background(), p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: []Tool{idTool{&seen}}}))
	if seen != "call_42" {
		t.Fatalf("ToolUseID = %q", seen)
	}
	if ToolUseID(context.Background()) != "" {
		t.Fatal("ToolUseID outside Run should be empty")
	}
}

func TestRunPassesCacheSystem(t *testing.T) {
	p := &scripted{turns: [][]llm.Event{
		{{Kind: llm.EventToolCall, ToolUse: &llm.ToolUse{ID: "1", Name: "echo", Input: json.RawMessage(`{}`)}}, {Kind: llm.EventDone}},
		{{Kind: llm.EventDelta, Text: "ok"}, {Kind: llm.EventDone}},
	}}
	for range Run(context.Background(), p, Request{System: "s", Tools: []Tool{echoTool{}}, CacheSystem: true}) {
	}
	if len(p.reqs) != 2 || !p.reqs[0].CacheSystem || !p.reqs[1].CacheSystem {
		t.Fatalf("requests = %+v", p.reqs)
	}
}

// stoppable streams its events, then waits for ctx and ends the way the
// adapters do on a stop: a stopped done with the usage so far.
type stoppable struct {
	turns [][]llm.Event // completed turns, then the one that waits
	usage llm.Usage
}

func (s *stoppable) StreamChat(ctx context.Context, _ llm.ChatRequest) (<-chan llm.Event, error) {
	evs := s.turns[0]
	s.turns = s.turns[1:]
	ch := make(chan llm.Event)
	go func() {
		defer close(ch)
		for _, e := range evs {
			ch <- e
		}
		if len(s.turns) > 0 {
			return
		}
		<-ctx.Done()
		u := s.usage
		ch <- llm.Event{Kind: llm.EventDone, Stopped: true, Usage: &u}
	}()
	return ch, nil
}

func TestRunStoppedMidTextKeepsTheTextAndUsage(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	p := &stoppable{turns: [][]llm.Event{{{Kind: llm.EventDelta, Text: "Half "}, {Kind: llm.EventDelta, Text: "an answer"}}}, usage: llm.Usage{Input: 40, Output: 3}}
	ch := Run(ctx, p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}})
	<-ch
	<-ch
	cancel()
	evs := collect(ch)
	last := evs[len(evs)-1]
	if last.Kind != EventStopped {
		t.Fatalf("last = %+v, want stopped", last)
	}
	if len(last.Messages) != 1 || last.Messages[0].Text != "Half an answer" || last.Messages[0].Role != llm.RoleAssistant {
		t.Fatalf("messages = %+v", last.Messages)
	}
	if last.Usage != (llm.Usage{Input: 40, Output: 3}) {
		t.Fatalf("usage = %+v", last.Usage)
	}
}

func TestRunStoppedMidToolDropsTheCall(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	p := &scripted{turns: [][]llm.Event{
		{{Kind: llm.EventDelta, Text: "Checking."}, use("a"), done(100, 10)},
		{use("b"), done(120, 5)},
	}}
	ch := Run(ctx, p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: []Tool{echoTool{delay: time.Minute}}})
	var evs []Event
	for e := range ch {
		evs = append(evs, e)
		if e.Kind == EventToolStart {
			cancel()
		}
	}
	last := evs[len(evs)-1]
	if last.Kind != EventStopped {
		t.Fatalf("last = %+v, want stopped", last)
	}
	// The text stays; the call that never finished is gone with its use.
	if len(last.Messages) != 1 || last.Messages[0].Text != "Checking." {
		t.Fatalf("messages = %+v", last.Messages)
	}
	if last.Usage != (llm.Usage{Input: 100, Output: 10}) {
		t.Fatalf("usage = %+v", last.Usage)
	}
	if len(p.reqs) != 1 {
		t.Fatalf("model called %d times after the stop, want 1 call in all", len(p.reqs))
	}
}

func TestRunStoppedBetweenRoundsKeepsFinishedTools(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	// The second round trip waits for the stop, which may land before it.
	p := &stoppable{turns: [][]llm.Event{{use("a"), done(100, 10)}, {}}}
	ch := Run(ctx, p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: []Tool{echoTool{}}})
	var evs []Event
	for e := range ch {
		evs = append(evs, e)
		if e.Kind == EventToolEnd {
			cancel()
		}
	}
	last := evs[len(evs)-1]
	if last.Kind != EventStopped {
		t.Fatalf("last = %+v, want stopped", last)
	}
	if len(last.Messages) != 2 || last.Messages[0].ToolUse == nil || last.Messages[1].ToolResult == nil {
		t.Fatalf("messages = %+v, want the finished tool use and its result", last.Messages)
	}
}

func TestRunErrorKeepsFinishedRounds(t *testing.T) {
	boom := errors.New("boom")
	p := &scripted{turns: [][]llm.Event{{use("a"), done(10, 1)}, {{Kind: llm.EventError, Err: boom}}}}
	evs := collect(Run(context.Background(), p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: []Tool{echoTool{}}}))
	last := evs[len(evs)-1]
	if last.Kind != EventError || len(last.Messages) != 2 || last.Usage.Input != 10 {
		t.Fatalf("last = %+v", last)
	}
}

func TestRunTruncatedAnswerIsAnErrorWithItsText(t *testing.T) {
	p := &scripted{turns: [][]llm.Event{
		{use("a"), done(10, 1)},
		{{Kind: llm.EventDelta, Text: "The list is"}, {Kind: llm.EventDone, Truncated: true, Usage: &llm.Usage{Input: 20, Output: 9}}},
	}}
	evs := collect(Run(context.Background(), p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: []Tool{echoTool{}}}))
	last := evs[len(evs)-1]
	if last.Kind != EventError || !errors.Is(last.Err, ErrTruncated) || last.Usage != (llm.Usage{Input: 30, Output: 10}) {
		t.Fatalf("last = %+v", last)
	}
	if n := len(last.Messages); n != 3 || last.Messages[2].Text != "The list is" {
		t.Fatalf("messages = %+v", last.Messages)
	}
}

func TestRunErrorCountsItsUsage(t *testing.T) {
	refused := llm.NewError(llm.KindRefused, "declined", nil)
	p := &scripted{turns: [][]llm.Event{{use("a"), done(10, 1)}, {{Kind: llm.EventError, Err: refused, Usage: &llm.Usage{Input: 5}}}}}
	evs := collect(Run(context.Background(), p, Request{History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: []Tool{echoTool{}}}))
	if last := evs[len(evs)-1]; !errors.Is(last.Err, refused) || last.Usage.Input != 15 {
		t.Fatalf("last = %+v", last)
	}
}

// Out of steps, the turn still ends in an answer from what it found.
func TestRunAnswersAfterItsLastStep(t *testing.T) {
	p := &scripted{turns: [][]llm.Event{{use("a"), done(10, 1)}, {use("b"), done(10, 1)}, {{Kind: llm.EventDelta, Text: "It was 3."}, done(10, 1)}}}
	evs := collect(Run(context.Background(), p, Request{
		History: []llm.Message{{Role: llm.RoleUser, Text: "x"}}, Tools: []Tool{echoTool{}}, Limits: Limits{MaxIter: 2},
	}))
	last := evs[len(evs)-1]
	if last.Kind != EventDone || len(p.reqs) != 3 || last.Messages[len(last.Messages)-1].Text != "It was 3." {
		t.Fatalf("last = %+v after %d calls", last, len(p.reqs))
	}
	for _, m := range last.Messages {
		if m.Text == lastStep {
			t.Error("the last step's note was kept as part of the turn")
		}
	}
	if asked := p.reqs[2].Messages; asked[len(asked)-1].Text != lastStep || len(p.reqs[2].Tools) == 0 {
		t.Errorf("the last request asks %+v", asked[len(asked)-1])
	}
}
