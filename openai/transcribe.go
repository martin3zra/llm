package openai

import (
	"bytes"
	"context"
	"strings"

	sdk "github.com/openai/openai-go/v3"

	"github.com/martin3zra/llm"
)

// listModels take Keywords and a list of Languages; other models get one
// language and no keywords.
var listModels = map[string]bool{"gpt-transcribe": true}

// Transcribe sends one recording to the audio transcriptions endpoint. The
// recording is sent from memory and never stored by this package.
func (a *Adapter) Transcribe(ctx context.Context, req llm.TranscribeRequest) (llm.Transcript, error) {
	if err := llm.CheckTranscribe(req); err != nil {
		return llm.Transcript{}, err
	}
	res, err := a.client.Audio.Transcriptions.New(ctx, toTranscriptionParams(req))
	if err != nil {
		return llm.Transcript{}, normalizeError(err)
	}
	t := llm.Transcript{Text: res.Text}
	switch u := res.Usage; u.Type {
	case "tokens":
		t.Usage = &llm.Usage{Input: int(u.InputTokens), Output: int(u.OutputTokens)}
	case "duration":
		t.Seconds = u.Seconds
	}
	return t, nil
}

func toTranscriptionParams(req llm.TranscribeRequest) sdk.AudioTranscriptionNewParams {
	ext := llm.AudioExt(req.MediaType)
	p := sdk.AudioTranscriptionNewParams{
		File:           sdk.File(bytes.NewReader(req.Audio), "audio."+ext, contentType(req.MediaType)),
		Model:          sdk.AudioModel(req.Model),
		ResponseFormat: sdk.AudioResponseFormatJSON,
	}
	if req.Prompt != "" {
		p.Prompt = sdk.String(req.Prompt)
	}
	lists := listModels[req.Model]
	if lists && len(req.Keywords) > 0 {
		p.Keywords = req.Keywords
	}
	switch {
	case len(req.Languages) == 1:
		p.Language = sdk.String(req.Languages[0])
	case len(req.Languages) > 1 && lists:
		p.Languages = req.Languages
	}
	return p
}

// contentType drops parameters such as ";codecs=opus": the endpoint goes by
// the file's type and name.
func contentType(mediaType string) string {
	base, _, _ := strings.Cut(mediaType, ";")
	return strings.TrimSpace(base)
}
