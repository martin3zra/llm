# llm

A small, vendor-neutral interface for talking to an LLM with tool calling, plus
adapters for Anthropic (Messages API) and OpenAI (Responses API).

The caller runs its own tool-calling loop against `llm.Provider` and never
touches a vendor SDK type, so switching or adding a provider doesn't change
that loop. Every adapter is built from one user's own key (`anthropic.New`,
`openai.New`) and never falls back to a server-wide key from the environment.

- `llm.Provider` streams one model turn: text deltas, tool calls, then done or
  an error.
- `llm.ChatRequest.ToolChoice` forces a named tool, for structured extraction.
- `llm.Message.Documents` sends files with a user turn: PDFs
  (`llm.MediaPDF`) and images (JPEG, PNG, GIF, WebP), as raw bytes. Anthropic
  gets `document`/`image` blocks, OpenAI `input_file`/`input_image` parts
  (images at high detail), all placed before the turn's text. Pair it with
  `ToolChoice` to get a table or fields back as structured output. A document
  on any other turn, an empty one or another media type fails with
  `KindInvalidReq` before any call (`llm.CheckDocuments`).
- `llm.ChatRequest.CacheSystem` caches the tools, the system prompt and the
  conversation so far on Anthropic; OpenAI caches stable prefixes on its own.
- `llm.ChatRequest.MaxTokens` caps the reply, for example 1 token to check
  that an account still has credit. OpenAI raises anything under 16 to 16.
- `llm.Verifier` checks a key and a model without spending tokens, for when
  they're saved.
- `llm.Transcriber` turns a recording into text (OpenAI's audio
  transcriptions; the Anthropic adapter has none). `TranscribeRequest` takes
  the audio as raw bytes with its media type (`llm.MediaWebM`, `MediaMP4`, …;
  a `;codecs=` suffix is fine), a `Prompt`, and `Keywords` and several
  `Languages` for models that take them (`gpt-transcribe`; others get one
  language and no keywords). The `Transcript` carries `Usage` for models billed
  by token or `Seconds` for those billed by time. An empty recording or
  another media type fails with `KindInvalidReq` before any call.
- `EventDone` carries the turn's `llm.Usage` (input, output, cache write and
  cache read tokens), for metering. When ctx is cancelled mid-stream it comes
  with `Stopped: true` and the usage reported up to the stop (Anthropic: input
  from `message_start`, output so far; OpenAI reports none until a response
  completes). Keep reading the channel until it closes.
- `agent.Run` (in `llm/agent`) runs one user turn of the tool-calling loop:
  stream the answer, call the tools the model asks for, feed results back,
  and repeat. The caller keeps the history: `Run` takes it and reports the
  messages the turn added, plus summed usage, in its done event. A tool's
  `Result.Payload` reaches the caller but never the model. Cancelling ctx
  stops the turn: no further model calls or tools, and the last event is
  `agent.EventStopped` with the text streamed so far and the usage up to the
  stop (a tool call cut short is dropped, so the history stays valid). An
  error event also carries the rounds that finished before it.
  Out of steps (`Limits.MaxIter`), the model gets one more round trip only to
  answer with what it found.
- `llm.Error` sorts vendor failures into `KindAuth`, `KindRateLimit`,
  `KindNoCredit`, `KindInvalidReq`, `KindUnavailable` and `KindUnknown`.
  `KindRefused` means the provider's safeguards declined: drop what streamed.
  `KindTruncated` ends an `agent.Run` turn whose answer reached its length
  limit; a provider reports it as `Event.Truncated` on `EventDone`.
  `KindNoCredit` means the account is out of credit or quota (Anthropic's 402
  `billing_error` or "credit balance is too low", OpenAI's
  `insufficient_quota` or `credit_balance_exhausted`, also when it arrives
  mid-stream), so retrying won't help until credit is added. Show
  the `Kind` or `Message`, never the wrapped cause.

Used by `cactus-agent` and `tallyo` as a sibling checkout, through a `replace`
directive in each one's `go.mod`:

```
replace github.com/martin3zra/llm => ../llm
```

## Testing

```bash
go test ./...
```

The tests cover request mapping and error normalization, with `Verify` run
against a local test server. They don't call a real API.
