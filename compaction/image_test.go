package compaction

import (
	"context"
	"encoding/base64"
	"strconv"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
)

func TestEstimateTokensCountsImages(t *testing.T) {
	img := llm.ImageRefBlock("img_01", "image/png", 100, 100, llm.ImageOriginOperatorUpload)
	msgs := []llm.Message{{Role: llm.RoleUser, Content: []llm.ContentBlock{img}}}
	if got := EstimateTokens(msgs); got != imageBlockTokenEstimate {
		t.Fatalf("EstimateTokens = %d, want %d", got, imageBlockTokenEstimate)
	}
	// An image nested in a tool result is charged the same flat cost.
	nested := []llm.Message{{Role: llm.RoleUser, Content: []llm.ContentBlock{{
		Type:      llm.BlockToolResult,
		ToolUseID: "c1",
		Content:   []llm.ContentBlock{llm.TextBlock("shot"), img},
	}}}}
	if got := EstimateTokens(nested); got != imageBlockTokenEstimate+1 {
		t.Fatalf("nested EstimateTokens = %d, want %d", got, imageBlockTokenEstimate+1)
	}
}

func TestSummarizerReceivesPlaceholderNotPixels(t *testing.T) {
	prov := &captureProvider{reply: "SUMMARY"}
	img := llm.ImageRefBlock("img_01", "image/png", 100, 100, llm.ImageOriginOperatorUpload)
	img.Image.Data = []byte{9, 8, 7}
	msgs := []llm.Message{
		{Role: llm.RoleUser, Content: []llm.ContentBlock{llm.TextBlock("look"), img}},
		asstText("ok"),
	}
	if _, err := ProviderSummarizer(prov, 0, true)(context.Background(), msgs); err != nil {
		t.Fatalf("summarize: %v", err)
	}
	if len(prov.reqs) != 1 {
		t.Fatalf("requests = %d", len(prov.reqs))
	}
	b64 := base64.StdEncoding.EncodeToString([]byte{9, 8, 7})
	foundRef := false
	for _, m := range prov.reqs[0].Messages {
		for _, b := range m.Content {
			if b.Type == llm.BlockImage {
				t.Fatalf("summarizer request still carries an image block: %+v", b)
			}
			if strings.Contains(b.Text, b64) {
				t.Fatalf("summarizer request carries pixel bytes: %q", b.Text)
			}
			if strings.Contains(b.Text, "img_01") {
				foundRef = true
			}
		}
	}
	if !foundRef {
		t.Fatal("summarizer request lost the image reference placeholder")
	}
}

func TestMicroCompactKeepsImagePlaceholder(t *testing.T) {
	c := New(Config{ContextWindow: 200000}, nil)
	var msgs []llm.Message
	total := microKeepRecent + 1
	for i := 0; i < total; i++ {
		pair := toolPair("Read", "r"+strconv.Itoa(i), "body")
		if i == 0 {
			pair[1].Content[0].Content = append(pair[1].Content[0].Content,
				llm.ImageRefBlock("img_old", "image/png", 10, 10, llm.ImageOriginViewImage))
		}
		msgs = append(msgs, pair...)
	}
	out, changed := c.microCompact(msgs)
	if !changed {
		t.Fatal("microCompact should report a change")
	}
	var cleared []llm.ContentBlock
	for _, m := range out {
		for _, b := range m.Content {
			if b.Type == llm.BlockToolResult && b.ToolUseID == "r0" {
				cleared = b.Content
			}
		}
	}
	if len(cleared) < 2 || cleared[0].Type != llm.BlockText || cleared[0].Text != microClearedMessage {
		t.Fatalf("cleared content = %+v", cleared)
	}
	if cleared[1].Type != llm.BlockText || !strings.Contains(cleared[1].Text, "img_old") {
		t.Fatalf("image reference was dropped when clearing: %+v", cleared)
	}
	if _, again := c.microCompact(out); again {
		t.Fatal("second microCompact pass should be a no-op (isCleared must stay idempotent)")
	}
}
