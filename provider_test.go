package llm

import (
	"errors"
	"testing"
)

func TestCheckDocuments(t *testing.T) {
	pdf := Document{MediaType: MediaPDF, Data: []byte("%PDF-1.7"), Name: "a.pdf"}
	cases := []struct {
		name string
		msgs []Message
		ok   bool
	}{
		{"no documents", []Message{{Role: RoleUser, Text: "hi"}}, true},
		{"pdf and photo on a user turn", []Message{{Role: RoleUser, Text: "read", Documents: []Document{pdf, {MediaType: MediaJPEG, Data: []byte{0xff}}}}}, true},
		{"on an assistant turn", []Message{{Role: RoleAssistant, Text: "x", Documents: []Document{pdf}}}, false},
		{"on a tool result", []Message{{Role: RoleUser, ToolResult: &ToolResult{ToolUseID: "t"}, Documents: []Document{pdf}}}, false},
		{"empty data", []Message{{Role: RoleUser, Documents: []Document{{MediaType: MediaPDF}}}}, false},
		{"unsupported type", []Message{{Role: RoleUser, Documents: []Document{{MediaType: "image/heic", Data: []byte{1}}}}}, false},
	}
	for _, c := range cases {
		err := CheckDocuments(c.msgs)
		if c.ok && err != nil {
			t.Errorf("%s: err = %v, want nil", c.name, err)
		}
		if !c.ok {
			var e *Error
			if !errors.As(err, &e) || e.Kind != KindInvalidReq {
				t.Errorf("%s: err = %v, want KindInvalidReq", c.name, err)
			}
		}
	}
}
