package openai

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/openai/openai-go/v3/option"

	"github.com/martin3zra/llm"
)

// transcribeServer answers the transcriptions endpoint with body and status,
// and keeps the request's multipart fields and file for the test to check.
type transcribeServer struct {
	fields   map[string][]string
	file     []byte
	fileName string
	fileType string
}

func newTranscribeServer(t *testing.T, status int, body string) (*Adapter, *transcribeServer) {
	t.Helper()
	got := &transcribeServer{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/audio/transcriptions" {
			t.Errorf("path = %s, want /audio/transcriptions", r.URL.Path)
		}
		if err := r.ParseMultipartForm(1 << 20); err != nil {
			t.Fatalf("multipart: %v", err)
		}
		got.fields = r.MultipartForm.Value
		if f, h, err := r.FormFile("file"); err == nil {
			got.file, _ = io.ReadAll(f)
			got.fileName, got.fileType = h.Filename, h.Header.Get("Content-Type")
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(srv.Close)
	return New("sk-test", option.WithBaseURL(srv.URL), option.WithMaxRetries(0)), got
}

func TestTranscribe_TokenUsage(t *testing.T) {
	a, got := newTranscribeServer(t, 200, `{"text":"¿Cuánto vendimos hoy?","usage":{"type":"tokens","input_tokens":120,"input_token_details":{"audio_tokens":100,"text_tokens":20},"output_tokens":8,"total_tokens":128}}`)
	tr, err := a.Transcribe(context.Background(), llm.TranscribeRequest{
		Model: "gpt-4o-mini-transcribe", Audio: []byte("RIFF"), MediaType: "audio/webm;codecs=opus",
		Prompt: "Ferretería Ochoa", Keywords: []string{"PVC"}, Languages: []string{"es", "en"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if tr.Text != "¿Cuánto vendimos hoy?" || tr.Usage == nil || tr.Usage.Input != 120 || tr.Usage.Output != 8 || tr.Seconds != 0 {
		t.Errorf("transcript = %+v (usage %+v)", tr, tr.Usage)
	}
	if string(got.file) != "RIFF" || got.fileName != "audio.webm" || got.fileType != "audio/webm" {
		t.Errorf("file = %q %q %q", got.file, got.fileName, got.fileType)
	}
	want := map[string]string{"model": "gpt-4o-mini-transcribe", "prompt": "Ferretería Ochoa", "response_format": "json"}
	for k, v := range want {
		if g := got.fields[k]; len(g) != 1 || g[0] != v {
			t.Errorf("%s = %v, want %q", k, g, v)
		}
	}
	// This model takes neither keywords nor a language list.
	for _, k := range []string{"keywords", "keywords[]", "languages", "languages[]", "language"} {
		if g, ok := got.fields[k]; ok {
			t.Errorf("%s = %v, want it left out", k, g)
		}
	}
}

func TestTranscribe_ListModelGetsKeywordsAndLanguages(t *testing.T) {
	a, got := newTranscribeServer(t, 200, `{"text":"hola","usage":{"type":"duration","seconds":4.5}}`)
	tr, err := a.Transcribe(context.Background(), llm.TranscribeRequest{
		Model: "gpt-transcribe", Audio: []byte("x"), MediaType: "audio/mp4",
		Keywords: []string{"PVC", "Ochoa"}, Languages: []string{"es", "en"},
	})
	if err != nil {
		t.Fatal(err)
	}
	if tr.Seconds != 4.5 || tr.Usage != nil {
		t.Errorf("transcript = %+v, want 4.5 seconds and no token usage", tr)
	}
	if got.fileName != "audio.m4a" {
		t.Errorf("file name = %q, want audio.m4a", got.fileName)
	}
	joined := func(keys ...string) []string {
		var out []string
		for _, k := range keys {
			out = append(out, got.fields[k]...)
		}
		return out
	}
	if k := joined("keywords", "keywords[]"); len(k) != 2 || k[0] != "PVC" || k[1] != "Ochoa" {
		t.Errorf("keywords = %v (fields %v)", k, got.fields)
	}
	if l := joined("languages", "languages[]"); len(l) != 2 {
		t.Errorf("languages = %v (fields %v)", l, got.fields)
	}
}

func TestTranscribe_OneLanguage(t *testing.T) {
	a, got := newTranscribeServer(t, 200, `{"text":"hola"}`)
	tr, err := a.Transcribe(context.Background(), llm.TranscribeRequest{Model: "gpt-4o-mini-transcribe", Audio: []byte("x"), MediaType: "audio/wav", Languages: []string{"es"}})
	if err != nil {
		t.Fatal(err)
	}
	if g := got.fields["language"]; len(g) != 1 || g[0] != "es" {
		t.Errorf("language = %v, want es", g)
	}
	if tr.Usage != nil || tr.Seconds != 0 {
		t.Errorf("transcript = %+v, want no usage when none is reported", tr)
	}
}

func TestTranscribe_RefusesBadInputWithoutACall(t *testing.T) {
	a := New("sk-test", option.WithBaseURL("http://127.0.0.1:1"), option.WithMaxRetries(0))
	for _, req := range []llm.TranscribeRequest{
		{Model: "m", MediaType: "audio/webm"},
		{Model: "m", Audio: []byte("x"), MediaType: "video/quicktime"},
	} {
		_, err := a.Transcribe(context.Background(), req)
		var e *llm.Error
		if !errors.As(err, &e) || e.Kind != llm.KindInvalidReq {
			t.Errorf("%+v: err = %v, want KindInvalidReq", req.MediaType, err)
		}
	}
}

func TestTranscribe_NoCredit(t *testing.T) {
	a, _ := newTranscribeServer(t, 429, `{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}`)
	_, err := a.Transcribe(context.Background(), llm.TranscribeRequest{Model: "m", Audio: []byte("x"), MediaType: "audio/ogg"})
	var e *llm.Error
	if !errors.As(err, &e) || e.Kind != llm.KindNoCredit {
		t.Errorf("err = %v, want KindNoCredit", err)
	}
}
