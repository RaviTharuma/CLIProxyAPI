package helps

import (
	"strconv"
	"strings"
	"unicode"

	"github.com/MoeForge/moego/ojson"
)

// claudeContinueTurn answers a trailing assistant turn on models that reject
// prefill, so the partial answer stays in context and the model resumes it.
const claudeContinueTurn = `{"role":"user","content":[{"type":"text","text":"Continue."}]}`

// FinalizeClaudeTrailingAssistantDoc makes a conversation that ends on an
// assistant turn acceptable to Anthropic on every request path (Chat
// Completions, native Messages, Responses, count_tokens):
//
//   - Models that reject assistant prefill (Fable, Opus/Sonnet 4.6+, every 5.x
//     family) get a "Continue." user turn appended when the assistant turn has
//     text or thinking, and the turn is dropped when it is only whitespace.
//   - Models that still accept prefill keep it, with trailing whitespace trimmed
//     from the final text block ("final assistant content cannot end with
//     trailing whitespace").
//
// A turn that ends on a tool or server-tool block (for example a pause_turn
// continuation) is left untouched.
func FinalizeClaudeTrailingAssistantDoc(doc *ojson.Doc) bool {
	if doc == nil {
		return false
	}
	model := doc.Get("model").String()
	if !isClaudeModelName(model) {
		return false
	}
	messages := doc.Get("messages").Array()
	if len(messages) == 0 {
		return false
	}
	lastIndex := len(messages) - 1
	last := messages[lastIndex]
	if !strings.EqualFold(strings.TrimSpace(last.Get("role").String()), "assistant") {
		return false
	}
	lastPath := "messages." + strconv.Itoa(lastIndex)
	content := last.Get("content")
	rejectsPrefill := ClaudeModelRejectsAssistantPrefill(model)

	if content.Type == ojson.String {
		text := content.String()
		trimmed := strings.TrimRightFunc(text, unicode.IsSpace)
		switch {
		case strings.TrimSpace(text) == "":
			return doc.Delete(lastPath) == nil
		case rejectsPrefill:
			return doc.SetRaw("messages.-1", claudeContinueTurn) == nil
		case trimmed != text:
			return doc.Set(lastPath+".content", trimmed) == nil
		}
		return false
	}
	if !content.IsArray() {
		return false
	}
	parts := content.Array()
	if len(parts) == 0 {
		if rejectsPrefill {
			return doc.Delete(lastPath) == nil
		}
		return false
	}
	lastPartType := parts[len(parts)-1].Get("type").String()
	if lastPartType != "text" && lastPartType != "thinking" && lastPartType != "redacted_thinking" {
		return false
	}
	if rejectsPrefill {
		for _, part := range parts {
			partType := part.Get("type").String()
			if partType != "text" || strings.TrimSpace(part.Get("text").String()) != "" {
				return doc.SetRaw("messages.-1", claudeContinueTurn) == nil
			}
		}
		return doc.Delete(lastPath) == nil
	}
	if lastPartType != "text" {
		return false
	}
	textPath := lastPath + ".content." + strconv.Itoa(len(parts)-1) + ".text"
	text := parts[len(parts)-1].Get("text").String()
	trimmed := strings.TrimRightFunc(text, unicode.IsSpace)
	if trimmed == text {
		return false
	}
	if trimmed != "" {
		return doc.Set(textPath, trimmed) == nil
	}
	if len(parts) == 1 {
		return doc.Delete(lastPath) == nil
	}
	return doc.Delete(lastPath+".content."+strconv.Itoa(len(parts)-1)) == nil
}

func isClaudeModelName(model string) bool {
	name := claudeModelFamilyName(model)
	for _, family := range []string{"fable", "opus", "sonnet", "haiku"} {
		if name == family || strings.HasPrefix(name, family+"-") {
			return true
		}
	}
	return strings.HasPrefix(strings.ToLower(strings.TrimSpace(model)), "claude")
}

func claudeModelFamilyName(model string) string {
	normalized := strings.ToLower(strings.TrimSpace(model))
	// Provider namespaces are not part of the model family.
	if index := strings.LastIndexByte(normalized, '/'); index >= 0 {
		normalized = normalized[index+1:]
	}
	return strings.TrimPrefix(normalized, "claude-")
}

// ClaudeModelRejectsAssistantPrefill reports whether a Claude model family
// disallows a trailing assistant message. It mirrors the Responses translator
// check and extends it to Opus 4.6+, which rejects prefill as well.
func ClaudeModelRejectsAssistantPrefill(model string) bool {
	tokens := strings.Split(strings.ReplaceAll(claudeModelFamilyName(model), ".", "-"), "-")
	if tokens[0] == "fable" {
		return true
	}
	if len(tokens) < 2 || (tokens[0] != "opus" && tokens[0] != "sonnet" && tokens[0] != "haiku") {
		return false
	}
	major := claudeModelVersion(tokens[1])
	if major >= 5 {
		return true
	}
	return (tokens[0] == "sonnet" || tokens[0] == "opus") && major == 4 && len(tokens) > 2 && claudeModelVersion(tokens[2]) >= 6
}

func claudeModelVersion(token string) int {
	// Eight-digit snapshot dates must never be treated as versions.
	if token == "" || len(token) >= 8 {
		return -1
	}
	version, errAtoi := strconv.Atoi(token)
	if errAtoi != nil || version < 0 {
		return -1
	}
	return version
}
