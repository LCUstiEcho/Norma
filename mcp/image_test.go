package mcp

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"io"
	"strings"
	"testing"

	"github.com/Autumn-27/norma/llm"
)

func TestDecodeMCPImageBlock(t *testing.T) {
	raw := []byte{0x89, 'P', 'N', 'G'}
	b, err := decodeMCPImageBlock("image/png", base64.StdEncoding.EncodeToString(raw))
	if err != nil {
		t.Fatalf("decode: %v", err)
	}
	if b.Type != llm.BlockImage || b.Image == nil {
		t.Fatalf("block = %+v", b)
	}
	if b.Image.Origin != llm.ImageOriginMCPImage || b.Image.Ref != "" || string(b.Image.Data) != string(raw) {
		t.Fatalf("image = %+v", b.Image)
	}
	if _, err := decodeMCPImageBlock("image/svg+xml", base64.StdEncoding.EncodeToString(raw)); err == nil {
		t.Fatal("non-allowlisted mime must be rejected")
	}
	if _, err := decodeMCPImageBlock("image/png", "not-base64!!"); err == nil {
		t.Fatal("invalid base64 must be rejected")
	}
	if _, err := decodeMCPImageBlock("image/png", ""); err == nil {
		t.Fatal("empty image data must be rejected")
	}
}

// fakeImageServer speaks just enough MCP to list and call one tool that
// returns a text block followed by an image block.
func fakeImageServer(in io.Reader, out io.Writer) {
	sc := bufio.NewScanner(in)
	enc := json.NewEncoder(out)
	for sc.Scan() {
		var req map[string]any
		if json.Unmarshal(sc.Bytes(), &req) != nil {
			continue
		}
		id, hasID := req["id"]
		if !hasID {
			continue
		}
		var result any
		switch req["method"] {
		case "initialize":
			result = map[string]any{"protocolVersion": "2024-11-05"}
		case "tools/list":
			result = map[string]any{"tools": []any{map[string]any{
				"name": "shot", "description": "captures", "inputSchema": map[string]any{"type": "object"},
			}}}
		case "tools/call":
			result = map[string]any{"content": []any{
				map[string]any{"type": "text", "text": "captured"},
				map[string]any{"type": "image", "mimeType": "image/png", "data": base64.StdEncoding.EncodeToString([]byte{0x89, 'P', 'N', 'G'})},
			}}
		}
		enc.Encode(map[string]any{"jsonrpc": "2.0", "id": id, "result": result})
	}
}

func TestStdioClientImageResult(t *testing.T) {
	cReader, sWriter := io.Pipe()
	sReader, cWriter := io.Pipe()
	go fakeImageServer(sReader, sWriter)

	ctx := context.Background()
	client, err := newClientWithConn(ctx, "srv", cReader, cWriter, nil)
	if err != nil {
		t.Fatalf("init: %v", err)
	}
	tools, err := client.Tools(ctx)
	if err != nil {
		t.Fatalf("tools: %v", err)
	}
	res, err := tools[0].Call(ctx, []byte(`{}`), nil)
	if err != nil {
		t.Fatalf("call: %v", err)
	}
	if res.IsError {
		t.Fatalf("unexpected error result: %s", res.Flatten())
	}
	if len(res.Content) != 2 {
		t.Fatalf("content blocks = %d: %+v", len(res.Content), res.Content)
	}
	if res.Content[0].Type != llm.BlockText || res.Content[0].Text != "captured" {
		t.Fatalf("text block = %+v", res.Content[0])
	}
	img := res.Content[1]
	if img.Type != llm.BlockImage || img.Image == nil {
		t.Fatalf("image block = %+v", img)
	}
	if img.Image.Origin != llm.ImageOriginMCPImage || len(img.Image.Data) != 4 {
		t.Fatalf("image payload = %+v", img.Image)
	}
	// The text projection carries the code-generated label, never the pixels.
	flat := res.Flatten()
	if !strings.Contains(flat, "captured") || strings.Contains(flat, base64.StdEncoding.EncodeToString(img.Image.Data)) {
		t.Fatalf("flatten = %q", flat)
	}
}
