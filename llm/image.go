package llm

import (
	"encoding/base64"
	"errors"
	"fmt"
	"strings"
)

// Image origins are a host-defined closed set. They describe where an image
// occurrence came from and are never taken from target-controlled text.
const (
	ImageOriginOperatorUpload  = "operator_upload"
	ImageOriginViewImage       = "view_image"
	ImageOriginMCPImage        = "mcp_image"
	ImageOriginPlannerHandoff  = "planner_handoff"
	ImageOriginAssetScreenshot = "asset_screenshot"
)

var allowedImageOrigins = map[string]bool{
	ImageOriginOperatorUpload:  true,
	ImageOriginViewImage:       true,
	ImageOriginMCPImage:        true,
	ImageOriginPlannerHandoff:  true,
	ImageOriginAssetScreenshot: true,
}

// IsSupportedImageMIME reports whether mime is one of the still-image formats
// the wire adapters can serialize. Anything else (SVG, HTML, unknown) is
// rejected rather than forwarded.
func IsSupportedImageMIME(mime string) bool {
	switch strings.ToLower(mime) {
	case "image/png", "image/jpeg", "image/webp", "image/gif":
		return true
	}
	return false
}

// IsAllowedImageOrigin reports whether origin belongs to the closed set of
// host-defined occurrence labels.
func IsAllowedImageOrigin(origin string) bool { return allowedImageOrigins[origin] }

// ImageBlock is the canonical payload of a ContentBlock of type BlockImage.
//
// Canonical history, transcripts, activity logs and snapshots carry only the
// reference metadata: Ref, MIMEType, Width, Height and Origin. Data is the
// decoded pixel copy used exclusively while building one provider request; it
// is excluded from JSON so serialization can never leak image bytes.
type ImageBlock struct {
	Ref      string `json:"ref"`
	MIMEType string `json:"mime_type"`
	Width    int    `json:"width,omitempty"`
	Height   int    `json:"height,omitempty"`
	// Origin is a host-defined closed-set label describing where this
	// occurrence came from (never a filename, URL or model-authored text).
	Origin string `json:"origin,omitempty"`

	// Data is populated only on the in-memory request copy. Never serialize it.
	Data []byte `json:"-"`
}

// ImageRefBlock builds a canonical image block that references a registered
// image by its opaque Ref. It carries no pixels.
func ImageRefBlock(ref, mimeType string, width, height int, origin string) ContentBlock {
	return ContentBlock{Type: BlockImage, Image: &ImageBlock{
		Ref: ref, MIMEType: mimeType, Width: width, Height: height, Origin: origin,
	}}
}

// ImageDataBlock builds a raw, not-yet-materialized image block. Tool and MCP
// adapters return these; the harness materializer must register them and
// replace them with an ImageRefBlock before the block enters history.
func ImageDataBlock(mimeType string, data []byte, origin string) ContentBlock {
	return ContentBlock{Type: BlockImage, Image: &ImageBlock{
		MIMEType: mimeType, Origin: origin, Data: data,
	}}
}

// ImageProjectionLabel renders the stable text projection for an image block.
// It is what text-only consumers (flattenText, hooks, summaries) see; it never
// includes pixels or paths.
func ImageProjectionLabel(img *ImageBlock) string {
	if img == nil {
		return "[image missing metadata]"
	}
	ref := img.Ref
	if ref == "" {
		ref = "(unregistered)"
	}
	mime := img.MIMEType
	if mime == "" {
		mime = "unknown"
	}
	size := fmt.Sprintf("%dx%d", img.Width, img.Height)
	if img.Width <= 0 || img.Height <= 0 {
		size = "unknown"
	}
	origin := img.Origin
	if origin == "" {
		origin = "unknown"
	}
	return fmt.Sprintf("[image ref=%s mime=%s size=%s origin=%s]", ref, mime, size, origin)
}

// ImageRemovedPlaceholder is the text that replaces an image whose pixels
// have been dropped from the model context by compaction.
func ImageRemovedPlaceholder(img *ImageBlock) string {
	base := ImageProjectionLabel(img)
	return strings.TrimSuffix(base, "]") + "; removed from context; reload by ref if permitted]"
}

// ProjectBlocksText is the canonical text projection of a block list: text
// blocks verbatim, image blocks as their stable code-generated label, nested
// tool_result content recursively. Base64 and file paths never appear. It is
// what text-only consumers (hooks, summaries, activity logs) see.
func ProjectBlocksText(blocks []ContentBlock) string {
	var s strings.Builder
	for _, b := range blocks {
		switch b.Type {
		case BlockText:
			s.WriteString(b.Text)
		case BlockImage:
			if s.Len() > 0 {
				s.WriteString("\n")
			}
			s.WriteString(ImageProjectionLabel(b.Image))
		case BlockToolResult:
			if inner := ProjectBlocksText(b.Content); inner != "" {
				if s.Len() > 0 {
					s.WriteString("\n")
				}
				s.WriteString(inner)
			}
		}
	}
	return s.String()
}

// ImageRefPlaceholders returns one text placeholder per image block found in
// blocks, including images nested inside tool results, in encounter order.
func ImageRefPlaceholders(blocks []ContentBlock) []ContentBlock {
	var out []ContentBlock
	for _, b := range blocks {
		switch b.Type {
		case BlockImage:
			out = append(out, TextBlock(ImageProjectionLabel(b.Image)))
		case BlockToolResult:
			out = append(out, ImageRefPlaceholders(b.Content)...)
		}
	}
	return out
}

// ValidateCanonicalContent enforces the canonical-history contract on a block
// list: every image carries a Ref, an allowlisted MIME type and origin, and no
// pixel data. Hosts validate at the session entry so a hydrated request copy
// can never be appended to history.
func ValidateCanonicalContent(blocks []ContentBlock) error {
	for _, b := range blocks {
		switch b.Type {
		case BlockImage:
			if b.Image == nil {
				return errors.New("image block has no image metadata")
			}
			if b.Image.Ref == "" {
				return errors.New("canonical image block requires a non-empty ref")
			}
			if len(b.Image.Data) > 0 {
				return fmt.Errorf("canonical image block %q must not carry pixel data", b.Image.Ref)
			}
			if !IsSupportedImageMIME(b.Image.MIMEType) {
				return fmt.Errorf("image block %q has unsupported mime type %q", b.Image.Ref, b.Image.MIMEType)
			}
			if !IsAllowedImageOrigin(b.Image.Origin) {
				return fmt.Errorf("image block %q has invalid origin %q", b.Image.Ref, b.Image.Origin)
			}
		case BlockToolResult:
			if err := ValidateCanonicalContent(b.Content); err != nil {
				return err
			}
		}
	}
	return nil
}

// HasImage reports whether any block (or nested tool_result content) is an
// image block.
func HasImage(blocks []ContentBlock) bool {
	for _, b := range blocks {
		if b.Type == BlockImage {
			return true
		}
		if b.Type == BlockToolResult && HasImage(b.Content) {
			return true
		}
	}
	return false
}

// MessagesHaveImage reports whether any message contains an image block.
func MessagesHaveImage(msgs []Message) bool {
	for _, m := range msgs {
		if HasImage(m.Content) {
			return true
		}
	}
	return false
}

// StripImageData returns a copy of blocks with every in-memory image payload
// cleared and every image metadata pointer copied, so the result never shares
// pixel memory with the input. Reference metadata is preserved.
func StripImageData(blocks []ContentBlock) []ContentBlock {
	out := make([]ContentBlock, len(blocks))
	for i, b := range blocks {
		out[i] = b
		if b.Type == BlockImage && b.Image != nil {
			img := *b.Image
			img.Data = nil
			out[i].Image = &img
		}
		if b.Type == BlockToolResult && len(b.Content) > 0 {
			out[i].Content = StripImageData(b.Content)
		}
	}
	return out
}

// ReplaceImageWithRef replaces every image block (including inside a
// tool_result) with a text placeholder that keeps its reference metadata.
// Non-image blocks keep their relative order.
func ReplaceImageWithRef(blocks []ContentBlock) []ContentBlock {
	out := make([]ContentBlock, 0, len(blocks))
	for _, b := range blocks {
		switch b.Type {
		case BlockImage:
			out = append(out, TextBlock(ImageRemovedPlaceholder(b.Image)))
		case BlockToolResult:
			cp := b
			if HasImage(b.Content) {
				cp.Content = ReplaceImageWithRef(b.Content)
			}
			out = append(out, cp)
		default:
			out = append(out, b)
		}
	}
	return out
}

// ReplaceImagesWithPlaceholders is the message-level form of
// ReplaceImageWithRef.
func ReplaceImagesWithPlaceholders(msgs []Message) []Message {
	out := make([]Message, len(msgs))
	for i, m := range msgs {
		out[i] = Message{Role: m.Role, Content: ReplaceImageWithRef(m.Content)}
	}
	return out
}

// imageDataURL validates an image block for wire serialization and returns a
// base64 data URL. It fails when the request copy was not hydrated.
func imageDataURL(img *ImageBlock) (string, error) {
	if err := validateImageForWire(img); err != nil {
		return "", err
	}
	return "data:" + img.MIMEType + ";base64," + base64.StdEncoding.EncodeToString(img.Data), nil
}

// validateImageForWire checks an image block on the request copy right before
// a provider serializes it. Missing pixels, an unknown MIME type or an origin
// outside the host-defined closed set all fail loudly.
func validateImageForWire(img *ImageBlock) error {
	if img == nil {
		return errors.New("image block has no image payload")
	}
	if !IsSupportedImageMIME(img.MIMEType) {
		return fmt.Errorf("image block %q has unsupported mime type %q", img.Ref, img.MIMEType)
	}
	if !IsAllowedImageOrigin(img.Origin) {
		return fmt.Errorf("image block %q has invalid origin %q", img.Ref, img.Origin)
	}
	if len(img.Data) == 0 {
		return fmt.Errorf("image block %q has no pixel data; hydrate the request copy before provider serialization", img.Ref)
	}
	return nil
}
