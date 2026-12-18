package llm

import (
	"context"
	"strings"
)

// Audio media types a TranscribeRequest can have.
const (
	MediaWebM = "audio/webm"
	MediaMP4  = "audio/mp4"
	MediaMPEG = "audio/mpeg"
	MediaWAV  = "audio/wav"
	MediaOGG  = "audio/ogg"
	MediaFLAC = "audio/flac"
)

// TranscribeRequest is one recording to turn into text.
type TranscribeRequest struct {
	Model string
	// Audio is the raw recording; MediaType is one of the Media* audio
	// types. Parameters after a ";" (such as "audio/webm;codecs=opus", as
	// browsers report it) are ignored.
	Audio     []byte
	MediaType string
	// Prompt is free text that guides the transcription, such as the words
	// the speaker is likely to use. It should be in the audio's language.
	Prompt string
	// Keywords are words or phrases to expect, such as names. Only some
	// models take them (OpenAI: gpt-transcribe); for others they're dropped.
	Keywords []string
	// Languages are the audio's possible languages, ISO-639-1 ("es", "en").
	// One is sent as the language; several only to models that take a list
	// (OpenAI: gpt-transcribe), and are dropped for others.
	Languages []string
}

// Transcript is a recording's text and what it cost: Usage for models
// billed by token, Seconds of audio for models billed by time. A provider
// sets whichever its model reports, or neither.
type Transcript struct {
	Text    string
	Usage   *Usage
	Seconds float64
}

// Transcriber turns a recording into text. Errors are *Error, as for
// Provider: a bad media type or an empty recording fails with
// KindInvalidReq before any call.
type Transcriber interface {
	Transcribe(ctx context.Context, req TranscribeRequest) (Transcript, error)
}

// AudioExt is the file extension for an audio media type, or "" when the
// type isn't one of the Media* audio types.
func AudioExt(mediaType string) string {
	base, _, _ := strings.Cut(mediaType, ";")
	switch strings.TrimSpace(strings.ToLower(base)) {
	case MediaWebM:
		return "webm"
	case MediaMP4, "audio/x-m4a", "audio/m4a":
		return "m4a"
	case MediaMPEG, "audio/mp3":
		return "mp3"
	case MediaWAV, "audio/x-wav", "audio/wave":
		return "wav"
	case MediaOGG:
		return "ogg"
	case MediaFLAC:
		return "flac"
	}
	return ""
}

// CheckTranscribe returns a KindInvalidReq error for an empty recording or
// an audio type no adapter reads. Adapters call it before sending.
func CheckTranscribe(req TranscribeRequest) error {
	if len(req.Audio) == 0 {
		return NewError(KindInvalidReq, "the recording is empty", nil)
	}
	if AudioExt(req.MediaType) == "" {
		return NewError(KindInvalidReq, "media type "+req.MediaType+" isn't audio this can read; send WebM, MP4, MP3, WAV, OGG or FLAC", nil)
	}
	return nil
}
