package noaadapter

import (
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
	"github.com/Autumn-27/norma/noa"
)

func TestImageProjectsAsLabelAndReassembles(t *testing.T) {
	img := llm.ImageRefBlock("img_01", "image/png", 640, 480, llm.ImageOriginOperatorUpload)
	msgs := []llm.Message{
		{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("look"), img}},
	}
	cores, sc := Project(msgs)
	if len(cores) != 2 {
		t.Fatalf("cores = %d, want 2 (text + image label): %+v", len(cores), cores)
	}
	if cores[1].Role != noa.RoleUser || cores[1].ContentType != noa.CTText {
		t.Fatalf("image core = %s/%s", cores[1].Role, cores[1].ContentType)
	}
	if !strings.Contains(cores[1].Text, "img_01") {
		t.Fatalf("image core text = %q", cores[1].Text)
	}
	out := Reassemble(cores, msgs, sc, ReassembleOptions{})
	if len(out) != 1 || !llm.HasImage(out[0].Content) {
		t.Fatalf("reassembly lost the image: %+v", out)
	}
	got := out[0].Content[1]
	if got.Type != llm.BlockImage || got.Image == nil || got.Image.Ref != "img_01" || len(got.Image.Data) != 0 {
		t.Fatalf("reassembled image block = %+v", got)
	}
}

func TestToolResultImageSurvivesReassembly(t *testing.T) {
	msgs := []llm.Message{
		assistantWith(toolUse("t1", "view_image", `{}`)),
		{Role: llm.RoleUser, Content: []llm.ContentBlock{{
			Type:      llm.BlockToolResult,
			ToolUseID: "t1",
			Content: []llm.ContentBlock{
				llm.TextBlock("shot"),
				llm.ImageRefBlock("img_02", "image/png", 10, 10, llm.ImageOriginViewImage),
			},
		}}},
	}
	cores, sc := Project(msgs)
	var tr *noa.CoreMessage
	for i := range cores {
		if cores[i].ContentType == noa.CTToolResult {
			tr = &cores[i]
		}
	}
	if tr == nil || !strings.Contains(tr.Text, "img_02") {
		t.Fatalf("tool result core = %+v", tr)
	}
	out := Reassemble(cores, msgs, sc, ReassembleOptions{})
	found := false
	for _, m := range out {
		for _, b := range m.Content {
			if b.Type != llm.BlockToolResult {
				continue
			}
			if len(b.Content) != 2 || b.Content[0].Type != llm.BlockText || b.Content[1].Type != llm.BlockImage {
				t.Fatalf("reassembled tool_result = %+v", b.Content)
			}
			if b.Content[1].Image == nil || b.Content[1].Image.Ref != "img_02" {
				t.Fatalf("reassembled tool image = %+v", b.Content[1].Image)
			}
			found = true
		}
	}
	if !found {
		t.Fatal("tool result with image disappeared during reassembly")
	}
}

func TestRewrittenImageCoreBecomesTextOnly(t *testing.T) {
	img := llm.ImageRefBlock("img_03", "image/png", 10, 10, llm.ImageOriginOperatorUpload)
	msgs := []llm.Message{{Role: llm.RoleUser, Content: []llm.ContentBlock{img}}}
	cores, sc := Project(msgs)
	cores[0].Text = "[image replaced by noa]"
	out := Reassemble(cores, msgs, sc, ReassembleOptions{})
	if len(out) != 1 || llm.HasImage(out[0].Content) {
		t.Fatalf("rewritten core resurrected the image: %+v", out)
	}
	if out[0].Content[0].Type != llm.BlockText || out[0].Content[0].Text != "[image replaced by noa]" {
		t.Fatalf("rewritten content = %+v", out[0].Content)
	}
}
