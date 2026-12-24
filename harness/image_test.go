package harness

import (
	"context"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/tool"
)

func TestRawToolImageRequiresMaterializer(t *testing.T) {
	l := &loop{ctx: context.Background(), in: QueryInput{}}
	raw := llm.ImageDataBlock("image/png", []byte{1, 2, 3}, llm.ImageOriginMCPImage)
	if _, err := l.materializeImages(&tool.ToolContext{}, []llm.ContentBlock{raw}); err == nil {
		t.Fatal("raw image without a materializer must fail the tool result")
	}
	// A canonical reference block passes through untouched even without one.
	canon := llm.ImageRefBlock("img_01", "image/png", 1, 1, llm.ImageOriginViewImage)
	out, err := l.materializeImages(&tool.ToolContext{}, []llm.ContentBlock{llm.TextBlock("shot"), canon})
	if err != nil || len(out) != 2 || out[1].Image.Ref != "img_01" {
		t.Fatalf("canonical passthrough: out=%+v err=%v", out, err)
	}
}

func TestToolImageMaterializerInvokedAndValidated(t *testing.T) {
	called := false
	l := &loop{ctx: context.Background(), in: QueryInput{
		ImageMaterializer: func(_ context.Context, blocks []llm.ContentBlock, _ *tool.ToolContext) ([]llm.ContentBlock, error) {
			called = true
			out := make([]llm.ContentBlock, 0, len(blocks))
			for _, b := range blocks {
				if b.Type == llm.BlockImage {
					out = append(out, llm.ImageRefBlock("img_mcp_1", "image/png", 10, 10, llm.ImageOriginMCPImage))
					continue
				}
				out = append(out, b)
			}
			return out, nil
		},
	}}
	raw := llm.ImageDataBlock("image/png", []byte{1, 2, 3}, llm.ImageOriginMCPImage)
	out, err := l.materializeImages(&tool.ToolContext{}, []llm.ContentBlock{llm.TextBlock("shot"), raw})
	if err != nil {
		t.Fatalf("materialize: %v", err)
	}
	if !called {
		t.Fatal("materializer was not invoked")
	}
	if len(out) != 2 || out[1].Type != llm.BlockImage || out[1].Image.Ref != "img_mcp_1" || len(out[1].Image.Data) != 0 {
		t.Fatalf("materialized blocks = %+v", out)
	}
}

func TestToolImageMaterializerMustReturnCanonical(t *testing.T) {
	l := &loop{ctx: context.Background(), in: QueryInput{
		ImageMaterializer: func(_ context.Context, _ []llm.ContentBlock, _ *tool.ToolContext) ([]llm.ContentBlock, error) {
			// Still raw: ref empty and pixels attached.
			return []llm.ContentBlock{llm.ImageDataBlock("image/png", []byte{1}, llm.ImageOriginMCPImage)}, nil
		},
	}}
	raw := llm.ImageDataBlock("image/png", []byte{1}, llm.ImageOriginMCPImage)
	if _, err := l.materializeImages(&tool.ToolContext{}, []llm.ContentBlock{raw}); err == nil {
		t.Fatal("materializer output that is still raw must be rejected")
	}
}
