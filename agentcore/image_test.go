package agentcore

import (
	"context"
	"iter"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/harness"
	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/tool"
)

// captureMessagesProvider records every request's messages and replies with a
// single text chunk.
type captureMessagesProvider struct {
	reqs [][]llm.Message
}

func (p *captureMessagesProvider) Stream(_ context.Context, req llm.CompletionRequest) iter.Seq2[llm.StreamEvent, error] {
	p.reqs = append(p.reqs, req.Messages)
	return func(yield func(llm.StreamEvent, error) bool) {
		if !yield(llm.StreamEvent{Type: llm.SETextDelta, Text: "ok"}, nil) {
			return
		}
		yield(llm.StreamEvent{Type: llm.SEMessageStop}, nil)
	}
}

func (p *captureMessagesProvider) Complete(ctx context.Context, req llm.CompletionRequest) (llm.Message, string, llm.Usage, error) {
	acc := llm.NewAccumulator()
	for ev, err := range p.Stream(ctx, req) {
		if err != nil {
			return llm.Message{}, "", llm.Usage{}, err
		}
		acc.Add(ev)
	}
	return acc.Message(), acc.StopReason, acc.Usage, nil
}

func TestPromptMessageRejectsNonCanonicalImage(t *testing.T) {
	s := NewSession(Options{})
	defer s.Close()
	raw := llm.ImageDataBlock("image/png", []byte{1, 2, 3}, llm.ImageOriginOperatorUpload)
	var gotErr error
	for _, err := range s.PromptMessage(context.Background(), llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{raw}}) {
		if err != nil {
			gotErr = err
		}
	}
	if gotErr == nil {
		t.Fatal("expected an error for a user message carrying unregistered pixel data")
	}
	if len(s.Messages()) != 0 {
		t.Fatalf("invalid message was appended: %d messages", len(s.Messages()))
	}
}

func TestPromptMessageRejectsNonUserRole(t *testing.T) {
	s := NewSession(Options{})
	defer s.Close()
	var gotErr error
	for _, err := range s.PromptMessage(context.Background(), llm.Message{Role: llm.RoleAssistant, Content: []llm.ContentBlock{llm.TextBlock("hi")}}) {
		if err != nil {
			gotErr = err
		}
	}
	if gotErr == nil {
		t.Fatal("expected an error for a non-user role")
	}
	if len(s.Messages()) != 0 {
		t.Fatalf("invalid message was appended: %d messages", len(s.Messages()))
	}
}

func TestPromptBlocksPreservesImageRefs(t *testing.T) {
	prov := &captureMessagesProvider{}
	s := NewSession(Options{Provider: prov, Tools: []tool.CoreTool{}})
	defer s.Close()
	img := llm.ImageRefBlock("img_01", "image/png", 10, 10, llm.ImageOriginOperatorUpload)
	var sawText string
	for ev, err := range s.PromptBlocks(context.Background(), []llm.ContentBlock{llm.TextBlock("look"), img}) {
		if err != nil {
			t.Fatalf("err: %v", err)
		}
		if ev.Kind == harness.KindText {
			sawText += ev.Text
		}
	}
	if sawText != "ok" {
		t.Fatalf("streamed text = %q", sawText)
	}
	if len(prov.reqs) == 0 {
		t.Fatal("provider was not called")
	}
	found := false
	for _, m := range prov.reqs[0] {
		for i, b := range m.Content {
			if b.Type != llm.BlockImage {
				continue
			}
			if i == 0 || m.Content[i-1].Type != llm.BlockText || m.Content[i-1].Text != "look" {
				t.Fatalf("image lost its position: %+v", m.Content)
			}
			if b.Image == nil || b.Image.Ref != "img_01" || len(b.Image.Data) != 0 {
				t.Fatalf("image block = %+v", b.Image)
			}
			found = true
		}
	}
	if !found {
		t.Fatal("provider request lost the canonical image block")
	}
	// The session history recorded the same canonical block (ref only).
	msgs := s.Messages()
	if len(msgs) == 0 || !llm.HasImage(msgs[0].Content) {
		t.Fatalf("session history lost the image: %+v", msgs)
	}
}

func TestPromptMessageRejectsInvalidOrigin(t *testing.T) {
	s := NewSession(Options{})
	defer s.Close()
	img := llm.ImageRefBlock("img_01", "image/png", 10, 10, "some-target-filename.png")
	var gotErr error
	for _, err := range s.PromptMessage(context.Background(), llm.Message{Role: llm.RoleUser, Content: []llm.ContentBlock{img}}) {
		if err != nil {
			gotErr = err
		}
	}
	if gotErr == nil || !strings.Contains(gotErr.Error(), "origin") {
		t.Fatalf("expected origin validation error, got %v", gotErr)
	}
}
