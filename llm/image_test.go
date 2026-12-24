package llm

import (
	"encoding/base64"
	"encoding/json"
	"strings"
	"testing"
)

// sampleImageRef returns a canonical image reference block (no pixels).
func sampleImageRef() ContentBlock {
	return ImageRefBlock("img_01", "image/png", 640, 480, ImageOriginOperatorUpload)
}

// hydratedImage returns a canonical reference block with an in-memory pixel
// copy, as a request copy has before provider serialization.
func hydratedImage(data []byte) ContentBlock {
	b := sampleImageRef()
	b.Image.Data = data
	return b
}

func TestImageBlockJSONCarriesRefOnly(t *testing.T) {
	b := hydratedImage([]byte("raw-pixel-secret"))
	raw, err := json.Marshal(b)
	if err != nil {
		t.Fatal(err)
	}
	s := string(raw)
	if strings.Contains(s, "raw-pixel-secret") || strings.Contains(s, base64.StdEncoding.EncodeToString([]byte("raw-pixel-secret"))) {
		t.Fatalf("image pixels leaked into JSON: %s", s)
	}
	if strings.Contains(s, `"data"`) {
		t.Fatalf("unexpected data key in image JSON: %s", s)
	}
	var m map[string]any
	if err := json.Unmarshal(raw, &m); err != nil {
		t.Fatal(err)
	}
	if m["type"] != "image" {
		t.Fatalf("type = %v", m["type"])
	}
	img, ok := m["image"].(map[string]any)
	if !ok {
		t.Fatalf("image payload missing: %s", s)
	}
	if img["ref"] != "img_01" || img["mime_type"] != "image/png" || img["origin"] != ImageOriginOperatorUpload {
		t.Fatalf("image metadata = %+v", img)
	}
	var back ContentBlock
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	if back.Image == nil || back.Image.Ref != "img_01" || len(back.Image.Data) != 0 {
		t.Fatalf("round trip lost ref or kept pixels: %+v", back.Image)
	}
}

func TestMessageJSONRoundTripKeepsImageRef(t *testing.T) {
	msg := Message{Role: RoleUser, Content: []ContentBlock{
		TextBlock("look at this"),
		hydratedImage([]byte{0x89, 'P', 'N', 'G'}),
	}}
	raw, err := json.Marshal(msg)
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(raw), base64.StdEncoding.EncodeToString([]byte{0x89, 'P', 'N', 'G'})) {
		t.Fatalf("message JSON contains pixels: %s", raw)
	}
	var back Message
	if err := json.Unmarshal(raw, &back); err != nil {
		t.Fatal(err)
	}
	if !HasImage(back.Content) {
		t.Fatal("round trip lost the image block")
	}
	if back.Content[1].Image == nil || back.Content[1].Image.Ref != "img_01" || len(back.Content[1].Image.Data) != 0 {
		t.Fatalf("round trip = %+v", back.Content[1].Image)
	}
}

func TestImageHelpers(t *testing.T) {
	nested := []ContentBlock{{
		Type:      BlockToolResult,
		ToolUseID: "c1",
		Content:   []ContentBlock{TextBlock("shot"), hydratedImage([]byte{1, 2, 3})},
	}}
	if !HasImage(nested) {
		t.Fatal("HasImage must see images nested in tool_result")
	}
	if !MessagesHaveImage([]Message{{Role: RoleUser, Content: nested}}) {
		t.Fatal("MessagesHaveImage must see nested images")
	}

	orig := hydratedImage([]byte{9, 9, 9})
	stripped := StripImageData([]ContentBlock{orig})
	if len(stripped[0].Image.Data) != 0 {
		t.Fatal("StripImageData kept pixels")
	}
	if len(orig.Image.Data) != 3 {
		t.Fatal("StripImageData mutated the input block")
	}

	replaced := ReplaceImageWithRef([]ContentBlock{TextBlock("a"), orig, TextBlock("b")})
	if len(replaced) != 3 || replaced[1].Type != BlockText || !strings.Contains(replaced[1].Text, "img_01") {
		t.Fatalf("ReplaceImageWithRef = %+v", replaced)
	}
	if strings.Contains(replaced[1].Text, base64.StdEncoding.EncodeToString([]byte{9, 9, 9})) {
		t.Fatal("placeholder contains pixels")
	}

	proj := ProjectBlocksText([]ContentBlock{TextBlock("see "), orig})
	if !strings.Contains(proj, "img_01") || strings.Contains(proj, base64.StdEncoding.EncodeToString([]byte{9, 9, 9})) {
		t.Fatalf("projection = %q", proj)
	}

	placeholders := ImageRefPlaceholders(nested)
	if len(placeholders) != 1 || !strings.Contains(placeholders[0].Text, "img_01") {
		t.Fatalf("ImageRefPlaceholders = %+v", placeholders)
	}
}

func TestValidateCanonicalContent(t *testing.T) {
	if err := ValidateCanonicalContent([]ContentBlock{sampleImageRef()}); err != nil {
		t.Fatalf("canonical block rejected: %v", err)
	}
	cases := map[string]ContentBlock{
		"no ref": func() ContentBlock {
			b := sampleImageRef()
			b.Image.Ref = ""
			return b
		}(),
		"pixels": hydratedImage([]byte{1}),
		"bad mime": func() ContentBlock {
			b := sampleImageRef()
			b.Image.MIMEType = "image/svg+xml"
			return b
		}(),
		"bad origin": func() ContentBlock {
			b := sampleImageRef()
			b.Image.Origin = "attacker-controlled"
			return b
		}(),
	}
	for name, b := range cases {
		if err := ValidateCanonicalContent([]ContentBlock{b}); err == nil {
			t.Errorf("%s: expected validation error", name)
		}
	}
}

// ---- OpenAI Chat Completions ----

type oaWireMessage struct {
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
}

func TestOpenAIUserImageWire(t *testing.T) {
	p := &openaiProvider{cfg: Config{Model: "gpt-4o"}}
	req := CompletionRequest{Messages: []Message{
		UserText("before"),
		{Role: RoleUser, Content: []ContentBlock{
			TextBlock("look "),
			hydratedImage([]byte{0x89, 'P', 'N', 'G'}),
			TextBlock(" now"),
		}},
	}}
	raw, err := p.buildBody(req, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	var body struct {
		Messages []oaWireMessage `json:"messages"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	if len(body.Messages) != 2 {
		t.Fatalf("messages = %d: %s", len(body.Messages), raw)
	}
	// Text-only messages keep the plain string content.
	var s string
	if err := json.Unmarshal(body.Messages[0].Content, &s); err != nil || s != "before" {
		t.Fatalf("text-only content changed: %s", body.Messages[0].Content)
	}
	var parts []oaContentPart
	if err := json.Unmarshal(body.Messages[1].Content, &parts); err != nil {
		t.Fatalf("image message must be a content array: %s", body.Messages[1].Content)
	}
	if len(parts) != 3 || parts[0].Text != "look " || parts[2].Text != " now" {
		t.Fatalf("parts = %+v", parts)
	}
	if parts[1].Type != "image_url" || parts[1].ImageURL == nil {
		t.Fatalf("image part = %+v", parts[1])
	}
	data, err := base64.StdEncoding.DecodeString(strings.TrimPrefix(parts[1].ImageURL.URL, "data:image/png;base64,"))
	if err != nil || string(data) != string([]byte{0x89, 'P', 'N', 'G'}) {
		t.Fatalf("image url = %q", parts[1].ImageURL.URL)
	}
}

func TestOpenAIToolResultImageBridge(t *testing.T) {
	p := &openaiProvider{cfg: Config{Model: "gpt-4o"}}
	tr := ToolResultText("c1", "shot", false)
	tr.Content = append(tr.Content, hydratedImage([]byte{1, 2, 3}))
	req := CompletionRequest{Messages: []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: BlockToolUse, ID: "c1", Name: "view_image", Input: json.RawMessage(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{tr}},
	}}
	raw, err := p.buildBody(req, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	var body struct {
		Messages []oaWireMessage `json:"messages"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	if len(body.Messages) != 3 {
		t.Fatalf("messages = %d: %s", len(body.Messages), raw)
	}
	if body.Messages[1].Role != "tool" {
		t.Fatalf("role[1] = %q", body.Messages[1].Role)
	}
	var toolText string
	if err := json.Unmarshal(body.Messages[1].Content, &toolText); err != nil {
		t.Fatalf("tool content must stay text: %s", body.Messages[1].Content)
	}
	if !strings.Contains(toolText, "img_01") || strings.Contains(toolText, base64.StdEncoding.EncodeToString([]byte{1, 2, 3})) {
		t.Fatalf("tool text = %q", toolText)
	}
	if body.Messages[2].Role != "user" {
		t.Fatalf("bridge role = %q", body.Messages[2].Role)
	}
	var parts []oaContentPart
	if err := json.Unmarshal(body.Messages[2].Content, &parts); err != nil {
		t.Fatalf("bridge content: %v", err)
	}
	if len(parts) != 2 || parts[0].Type != "text" || !strings.Contains(parts[0].Text, "untrusted tool output") || parts[1].Type != "image_url" {
		t.Fatalf("bridge parts = %+v", parts)
	}
}

func TestOpenAIImageMissingDataErrors(t *testing.T) {
	p := &openaiProvider{cfg: Config{Model: "gpt-4o"}}
	req := CompletionRequest{Messages: []Message{{Role: RoleUser, Content: []ContentBlock{sampleImageRef()}}}}
	if _, err := p.buildBody(req, false); err == nil {
		t.Fatal("missing pixel data must fail the request, not be dropped")
	}
}

// ---- Anthropic ----

type anthropicWireBlock struct {
	Type      string `json:"type"`
	Text      string `json:"text"`
	Thinking  string `json:"thinking"`
	Signature string `json:"signature"`
	ToolUseID string `json:"tool_use_id"`
	Source    *struct {
		Type      string `json:"type"`
		MediaType string `json:"media_type"`
		Data      string `json:"data"`
	} `json:"source"`
	Content []anthropicWireBlock `json:"content"`
}

func TestAnthropicImageWire(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Model: "claude-sonnet-4"}}
	tr := ToolResultText("c1", "shot", false)
	tr.Content = append(tr.Content, hydratedImage([]byte{0x89, 'P', 'N', 'G'}))
	req := CompletionRequest{Messages: []Message{
		{Role: RoleUser, Content: []ContentBlock{
			TextBlock("look "),
			hydratedImage([]byte{0x89, 'P', 'N', 'G'}),
		}},
		{Role: RoleAssistant, Content: []ContentBlock{{Type: BlockToolUse, ID: "c1", Name: "view_image", Input: json.RawMessage(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{tr}},
	}}
	raw, err := p.buildBody(req, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	var body struct {
		Messages []struct {
			Role    string               `json:"role"`
			Content []anthropicWireBlock `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	if len(body.Messages) != 3 {
		t.Fatalf("messages = %d: %s", len(body.Messages), raw)
	}
	user := body.Messages[0].Content
	if len(user) != 2 || user[0].Type != "text" || user[1].Type != "image" || user[1].Source == nil {
		t.Fatalf("user content = %+v", user)
	}
	if user[1].Source.Type != "base64" || user[1].Source.MediaType != "image/png" {
		t.Fatalf("image source = %+v", user[1].Source)
	}
	data, err := base64.StdEncoding.DecodeString(user[1].Source.Data)
	if err != nil || string(data) != string([]byte{0x89, 'P', 'N', 'G'}) {
		t.Fatalf("image data = %q", user[1].Source.Data)
	}
	// The tool_result keeps its nested text and image blocks in order.
	trBlock := body.Messages[2].Content[0]
	if trBlock.Type != "tool_result" || len(trBlock.Content) != 2 {
		t.Fatalf("tool_result = %+v", trBlock)
	}
	if trBlock.Content[0].Type != "text" || trBlock.Content[1].Type != "image" || trBlock.Content[1].Source == nil {
		t.Fatalf("tool_result content = %+v", trBlock.Content)
	}
}

func TestAnthropicTextOnlyWireShapeUnchanged(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Model: "claude-sonnet-4"}}
	raw, err := p.buildBody(CompletionRequest{Messages: []Message{UserText("hi")}}, false)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `"content":[{"type":"text","text":"hi"}]`) {
		t.Fatalf("text-only wire shape changed: %s", raw)
	}
}

func TestAnthropicImageMissingDataErrors(t *testing.T) {
	p := &anthropicProvider{cfg: Config{Model: "claude-sonnet-4"}}
	req := CompletionRequest{Messages: []Message{{Role: RoleUser, Content: []ContentBlock{sampleImageRef()}}}}
	if _, err := p.buildBody(req, false); err == nil {
		t.Fatal("missing pixel data must fail the request, not be dropped")
	}
}

// ---- OpenAI Responses ----

type orWireItem struct {
	Type    string          `json:"type"`
	Role    string          `json:"role"`
	Content json.RawMessage `json:"content"`
	CallID  string          `json:"call_id"`
	Output  string          `json:"output"`
}

func TestResponsesImageWire(t *testing.T) {
	p := &openaiResponsesProvider{cfg: Config{Model: "gpt-5"}}
	req := CompletionRequest{Messages: []Message{
		UserText("before"),
		{Role: RoleUser, Content: []ContentBlock{
			TextBlock("look "),
			hydratedImage([]byte{0x89, 'P', 'N', 'G'}),
			TextBlock(" now"),
		}},
	}}
	raw, err := p.buildBody(req, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	var body struct {
		Input []orWireItem `json:"input"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	if len(body.Input) != 2 {
		t.Fatalf("input = %d: %s", len(body.Input), raw)
	}
	var s string
	if err := json.Unmarshal(body.Input[0].Content, &s); err != nil || s != "before" {
		t.Fatalf("text-only content changed: %s", body.Input[0].Content)
	}
	var parts []orContentPart
	if err := json.Unmarshal(body.Input[1].Content, &parts); err != nil {
		t.Fatalf("image message must be a content array: %s", body.Input[1].Content)
	}
	if len(parts) != 3 || parts[0].Type != "input_text" || parts[0].Text != "look " || parts[2].Text != " now" {
		t.Fatalf("parts = %+v", parts)
	}
	if parts[1].Type != "input_image" || !strings.HasPrefix(parts[1].ImageURL, "data:image/png;base64,") {
		t.Fatalf("image part = %+v", parts[1])
	}
}

func TestResponsesToolResultImageBridge(t *testing.T) {
	p := &openaiResponsesProvider{cfg: Config{Model: "gpt-5"}}
	tr := ToolResultText("c1", "shot", false)
	tr.Content = append(tr.Content, hydratedImage([]byte{1, 2, 3}))
	req := CompletionRequest{Messages: []Message{
		{Role: RoleAssistant, Content: []ContentBlock{{Type: BlockToolUse, ID: "c1", Name: "view_image", Input: json.RawMessage(`{}`)}}},
		{Role: RoleUser, Content: []ContentBlock{tr}},
	}}
	raw, err := p.buildBody(req, false)
	if err != nil {
		t.Fatalf("buildBody: %v", err)
	}
	var body struct {
		Input []orWireItem `json:"input"`
	}
	if err := json.Unmarshal(raw, &body); err != nil {
		t.Fatal(err)
	}
	if len(body.Input) != 3 {
		t.Fatalf("input = %d: %s", len(body.Input), raw)
	}
	if body.Input[1].Type != "function_call_output" || !strings.Contains(body.Input[1].Output, "img_01") {
		t.Fatalf("function_call_output = %+v", body.Input[1])
	}
	if body.Input[2].Role != "user" {
		t.Fatalf("bridge item = %+v", body.Input[2])
	}
	var parts []orContentPart
	if err := json.Unmarshal(body.Input[2].Content, &parts); err != nil {
		t.Fatalf("bridge content: %v", err)
	}
	if len(parts) != 2 || parts[0].Type != "input_text" || !strings.Contains(parts[0].Text, "untrusted tool output") ||
		!strings.Contains(parts[0].Text, "img_01") || parts[1].Type != "input_image" {
		t.Fatalf("bridge parts = %+v", parts)
	}
}

func TestResponsesImageMissingDataErrors(t *testing.T) {
	p := &openaiResponsesProvider{cfg: Config{Model: "gpt-5"}}
	req := CompletionRequest{Messages: []Message{{Role: RoleUser, Content: []ContentBlock{sampleImageRef()}}}}
	if _, err := p.buildBody(req, false); err == nil {
		t.Fatal("missing pixel data must fail the request, not be dropped")
	}
}

func TestResponsesAssistantImageRejected(t *testing.T) {
	p := &openaiResponsesProvider{cfg: Config{Model: "gpt-5"}}
	req := CompletionRequest{Messages: []Message{{Role: RoleAssistant, Content: []ContentBlock{hydratedImage([]byte{1})}}}}
	if _, err := p.buildBody(req, false); err == nil {
		t.Fatal("assistant image block has no Responses representation and must error")
	}
}
