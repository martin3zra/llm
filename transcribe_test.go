package llm

import "testing"

func TestAudioExt(t *testing.T) {
	for in, want := range map[string]string{
		"audio/webm;codecs=opus": "webm", "audio/mp4": "m4a", "audio/x-m4a": "m4a", "audio/mpeg": "mp3",
		"audio/wav": "wav", "audio/ogg; codecs=opus": "ogg", "AUDIO/FLAC": "flac", "video/mp4": "", "": "",
	} {
		if got := AudioExt(in); got != want {
			t.Errorf("AudioExt(%q) = %q, want %q", in, got, want)
		}
	}
}
