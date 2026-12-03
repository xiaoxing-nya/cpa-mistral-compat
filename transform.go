package main

import (
	"bytes"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"path"
	"regexp"
	"strconv"
	"strings"
	"unicode"
	"unicode/utf8"
)

const (
	defaultVibeVersion    = "3.1.5"
	vibeUserAgentPrefix   = "mistral-client-python/Mistral-Vibe/"
	defaultVibeClientName = "vibe_rs"
	defaultVibeEntrypoint = "cli"
	defaultVibeHostKind   = "local"
	defaultVibeOS         = "linux"
	defaultVibeArch       = "x86_64"
	defaultVibeOSVersion  = "24.04"
)

// Config holds runtime plugin settings.
type Config struct {
	Enabled                bool
	EmulateVibeClient      bool
	VibeVersion            string
	Models                 []string
	Providers              []string
	NormalizeToolCallIDs   bool
	ConvertThinkingHistory bool
	ExtraBody              map[string]any
	MaxRequestBytes        int
}

// RequestContext carries per-request metadata (resolved session / parent session IDs) for Vibe emulation & template expansion.
type RequestContext struct {
	SessionID           string
	SessionFromClaudeID bool // true when SessionID came from X-Claude-Code-Session-Id (outranks body Claude metadata.user_id)
	FallbackSessionID   string
	ParentSessionID     string
}

var canonicalUUIDRe = regexp.MustCompile(`^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$`)

// NormalizeToVibeUUID ensures session/affinity identifiers match official Mistral Vibe's
// 36-char lowercase UUID format (xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx).
// Already-valid UUIDs are lowercased verbatim; non-UUID IDs (e.g. 64-hex hashes or custom strings)
// are deterministically projected to an RFC 9562 UUIDv8 via SHA-256.
func NormalizeToVibeUUID(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	if canonicalUUIDRe.MatchString(s) {
		return strings.ToLower(s)
	}
	return formatDeterministicUUID("cpa-mistral-compat:vibe-uuid:v1", s)
}

// EffectiveVibeVersion returns the trimmed configured Vibe version or the built-in default.
func EffectiveVibeVersion(cfg Config) string {
	if v := strings.TrimSpace(cfg.VibeVersion); v != "" {
		return v
	}
	return defaultVibeVersion
}

// EffectiveVibeUserAgent returns the official Mistral Vibe CLI User-Agent for cfg.
func EffectiveVibeUserAgent(cfg Config) string {
	return vibeUserAgentPrefix + EffectiveVibeVersion(cfg)
}

// ShouldOverrideUserAgent reports whether an inbound User-Agent should be replaced with the official Vibe UA.
// Real official Mistral Vibe UAs are preserved untouched.
func ShouldOverrideUserAgent(currentUA string) bool {
	trimmed := strings.TrimSpace(currentUA)
	return !strings.HasPrefix(strings.ToLower(trimmed), strings.ToLower(vibeUserAgentPrefix))
}

var (
	builtinMistralModels = []string{
		"mistral*",
		"*mistral*",
		"codestral*",
		"devstral*",
		"ministral*",
		"magistral*",
		"pixtral*",
		"voxtral*",
		"open-mistral*",
		"open-mixtral*",
		"labs-leanstral*",
	}
	builtinMistralProviders = []string{
		"mistral",
		"mistral-vibe",
		"la-plateforme",
	}
)

// DefaultConfig returns out-of-the-box defaults for Mistral protocol wire-format compatibility and official Vibe emulation.
func DefaultConfig() Config {
	return Config{
		Enabled:                true,
		EmulateVibeClient:      true,
		VibeVersion:            defaultVibeVersion,
		NormalizeToolCallIDs:   true,
		ConvertThinkingHistory: true,
		MaxRequestBytes:        defaultMaxRequestBytes,
	}
}

var validMistralToolID = regexp.MustCompile(`^[A-Za-z0-9]{9}$`)

// HashMistralToolID deterministically hashes any tool_call_id into a 9-char [A-Za-z0-9] ID.
func HashMistralToolID(value string) string {
	fnv36 := func(seed uint32) string {
		res := seed
		for i := 0; i < len(value); i++ {
			res = (res ^ uint32(value[i])) * 16777619
		}
		s := strconv.FormatUint(uint64(res), 36)
		if len(s) < 7 {
			s = strings.Repeat("0", 7-len(s)) + s
		}
		return s
	}
	combined := fnv36(2166136261) + fnv36(2246822519)
	if len(combined) > 9 {
		return combined[len(combined)-9:]
	}
	return combined
}

// stripThinkingSuffix strips CPA's model thinking suffix such as "mistral-large-4(high)" for model matching.
func stripThinkingSuffix(model string) string {
	model = strings.TrimSpace(model)
	if idx := strings.LastIndexByte(model, '('); idx > 0 && strings.HasSuffix(model, ")") {
		return strings.TrimSpace(model[:idx])
	}
	return model
}

func matchPattern(pattern, value string) bool {
	pattern = strings.ToLower(strings.TrimSpace(pattern))
	value = strings.ToLower(strings.TrimSpace(value))
	if pattern == "" || value == "" {
		return false
	}
	if pattern == "*" || pattern == value {
		return true
	}
	if ok, err := path.Match(pattern, value); err == nil && ok {
		return true
	}
	if slash := strings.IndexByte(value, '/'); slash >= 0 {
		prefix := value[:slash]
		rest := value[slash+1:]
		if pattern == prefix || pattern == rest {
			return true
		}
		if ok, err := path.Match(pattern, rest); err == nil && ok {
			return true
		}
	}
	return false
}

// IsMistralTarget reports whether the request targets a Mistral model or provider.
func IsMistralTarget(model, requestedModel, provider string, body []byte, cfg Config) bool {
	candidates := []string{
		stripThinkingSuffix(model),
		stripThinkingSuffix(requestedModel),
	}
	if len(body) > 0 && len(candidates[0]) == 0 && len(candidates[1]) == 0 {
		var partial struct {
			Model string `json:"model"`
		}
		if json.Unmarshal(body, &partial) == nil && partial.Model != "" {
			candidates = append(candidates, stripThinkingSuffix(partial.Model))
		}
	}
	for _, list := range [][]string{builtinMistralProviders, cfg.Providers} {
		for _, p := range list {
			trimmed := strings.TrimSpace(p)
			if trimmed == "" {
				continue
			}
			if provider != "" && strings.EqualFold(trimmed, strings.TrimSpace(provider)) {
				return true
			}
			prefix := strings.ToLower(trimmed) + "/"
			for _, c := range candidates {
				if strings.HasPrefix(strings.ToLower(c), prefix) {
					return true
				}
			}
		}
	}
	for _, c := range candidates {
		if c == "" {
			continue
		}
		for _, list := range [][]string{builtinMistralModels, cfg.Models} {
			for _, pat := range list {
				if matchPattern(pat, c) {
					return true
				}
			}
		}
	}
	return false
}

// forbiddenTopLevelFields are non-Mistral OpenAI / 3rd-party fields that trigger Mistral 422 extra_forbidden.
var forbiddenTopLevelFields = []string{
	"store",
	"user",
	"verbosity",
	"reasoning",
	"reasoning_summary",
	"prompt_cache_retention",
	"prompt_cache_options",
	"safety_identifier",
	"include_reasoning",
	"reasoning_format",
	"thinking",
	"enable_thinking",
	"thinking_budget",
	"preserve_thinking",
	"clear_thinking",
	"tool_stream",
	"do_sample",
	"request_id",
	"user_id",
	"options",
	"web_search_options",
	"logit_bias",
	"truncation",
	"background",
	"previous_response_id",
	"max_output_tokens",
	"instructions",
	"include",
	"conversation",
	"prompt",
	"input",
	"text",
	"logprobs",
	"top_logprobs",
}

var forbiddenTopLevelFieldSet = func() map[string]struct{} {
	m := make(map[string]struct{}, len(forbiddenTopLevelFields))
	for _, f := range forbiddenTopLevelFields {
		m[f] = struct{}{}
	}
	return m
}()

const messageReasoningDetailsField = "reasoning_details"

var (
	messageTextReasoningFields = []string{"reasoning_content", "reasoning", "reasoning_text"}
	messageReasoningFields     = append(append([]string(nil), messageTextReasoningFields...), messageReasoningDetailsField)
)

const (
	maxMistralCappedImages = 8
	droppedImageNotice     = "[Image removed: only the 8 most recent images are sent]"
	nonVisionImageNotice   = "[Image]"
)

// modelProfile holds all wire-level capability constraints for a matched model family.
// Entries are evaluated in order; more specific patterns (e.g. *glm-5?3-flash*, *glm-5?2*,
// mistral-large-4*, mistral-large-24*/25*) MUST precede broader family wildcards.
type modelProfile struct {
	pattern          string
	effortRestricted bool     // false => pass reasoning_effort through untouched; true => only effortLevels allowed (empty => non-reasoning)
	effortLevels     []string // valid levels when effortRestricted == true
	vision           bool     // false => text-only (replace image_url with [Image])
	maxImages        int      // 0 => text-only, >0 => keep N most recent images, -1 => unlimited
}

var modelCapabilities = []modelProfile{
	// DeepSeek: supports none, low, high, xhigh, max; unlimited vision.
	{pattern: "*deepseek*", effortRestricted: true, effortLevels: []string{"none", "low", "high", "xhigh", "max"}, vision: true, maxImages: -1},

	// GLM 5.3 Flash: vision-capable with <= 8 images cap; must precede *glm-5?3* / *zai-glm* / *glm-5*.
	{pattern: "*glm-5?3-flash*", effortRestricted: true, effortLevels: []string{"low", "high", "max"}, vision: true, maxImages: maxMistralCappedImages},

	// GLM 5.2 (zai-glm-5-2, glm-5-2, glm-5.2): all standard levels except auto; text-only.
	{pattern: "*glm-5?2*", effortRestricted: true, effortLevels: []string{"none", "minimal", "low", "medium", "high", "xhigh", "max"}, vision: false, maxImages: 0},

	// GLM 5.3 & generic GLM-5 aliases (text-only; supports low, high, max).
	{pattern: "*glm-5?3*", effortRestricted: true, effortLevels: []string{"low", "high", "max"}, vision: false, maxImages: 0},
	{pattern: "*zai-glm*", effortRestricted: true, effortLevels: []string{"low", "high", "max"}, vision: false, maxImages: 0},
	{pattern: "*glm-5*", effortRestricted: true, effortLevels: []string{"low", "high", "max"}, vision: false, maxImages: 0},

	// Mistral Large 4 (mistral-large-4*, mistral-large-latest): supports low, medium, high; unlimited vision.
	{pattern: "mistral-large-4*", effortRestricted: true, effortLevels: []string{"low", "medium", "high"}, vision: true, maxImages: -1},
	{pattern: "mistral-large-latest", effortRestricted: true, effortLevels: []string{"low", "medium", "high"}, vision: true, maxImages: -1},

	// Legacy Mistral Large 24xx/25xx: non-reasoning; vision capped at 8 images.
	{pattern: "mistral-large-24*", effortRestricted: true, effortLevels: []string{}, vision: true, maxImages: maxMistralCappedImages},
	{pattern: "mistral-large-25*", effortRestricted: true, effortLevels: []string{}, vision: true, maxImages: maxMistralCappedImages},
	// Other legacy Mistral Large models: non-reasoning; unlimited vision.
	{pattern: "mistral-large*", effortRestricted: true, effortLevels: []string{}, vision: true, maxImages: -1},

	// Mistral Small 4 / Medium 3.x / Magistral / Vibe CLI: supports none, high; vision capped at 8 images.
	{pattern: "mistral-small-2603*", effortRestricted: true, effortLevels: []string{"none", "high"}, vision: true, maxImages: maxMistralCappedImages},
	{pattern: "mistral-small-4*", effortRestricted: true, effortLevels: []string{"none", "high"}, vision: true, maxImages: maxMistralCappedImages},
	{pattern: "mistral-small-latest", effortRestricted: true, effortLevels: []string{"none", "high"}, vision: true, maxImages: maxMistralCappedImages},
	// Legacy mistral-small* (e.g. mistral-small-2503): unrestricted effort pass-through, 8-image cap.
	{pattern: "mistral-small*", effortRestricted: false, vision: true, maxImages: maxMistralCappedImages},
	{pattern: "mistral-medium*", effortRestricted: true, effortLevels: []string{"none", "high"}, vision: true, maxImages: maxMistralCappedImages},
	{pattern: "magistral-*", effortRestricted: true, effortLevels: []string{"none", "high"}, vision: true, maxImages: maxMistralCappedImages},
	{pattern: "mistral-vibe-*", effortRestricted: true, effortLevels: []string{"none", "high"}, vision: true, maxImages: maxMistralCappedImages},

	// Pixtral vision models: unrestricted effort pass-through, 8-image cap.
	{pattern: "pixtral*", effortRestricted: false, vision: true, maxImages: maxMistralCappedImages},

	// Non-reasoning Mistral models.
	{pattern: "codestral*", effortRestricted: true, effortLevels: []string{}, vision: false, maxImages: 0},
	{pattern: "ministral*", effortRestricted: true, effortLevels: []string{}, vision: true, maxImages: -1},
	{pattern: "mistral-code*", effortRestricted: true, effortLevels: []string{}, vision: false, maxImages: 0},
	{pattern: "voxtral*", effortRestricted: true, effortLevels: []string{}, vision: false, maxImages: 0},
}

var defaultModelProfile = modelProfile{vision: true, maxImages: -1}

func resolveModelProfile(model string) (modelProfile, bool) {
	m := stripThinkingSuffix(model)
	for _, prof := range modelCapabilities {
		if matchPattern(prof.pattern, m) {
			return prof, true
		}
	}
	return defaultModelProfile, false
}

// isKnownNonReasoningModel reports whether model is known to reject reasoning_effort AND replayed thinking blocks (code 3051).
func isKnownNonReasoningModel(model string) bool {
	prof, ok := resolveModelProfile(model)
	return ok && prof.effortRestricted && len(prof.effortLevels) == 0
}

func isKnownNonVisionModel(model string) bool {
	prof, ok := resolveModelProfile(model)
	return ok && !prof.vision
}

func maxAllowedImagesForModel(model string) int {
	prof, ok := resolveModelProfile(model)
	if !ok {
		return -1
	}
	if !prof.vision {
		return 0
	}
	return prof.maxImages
}

// resolveReasoningEffortSupport returns the supported levels and whether the model matched a restricted pattern.
func resolveReasoningEffortSupport(model string) ([]string, bool) {
	prof, ok := resolveModelProfile(model)
	if !ok || !prof.effortRestricted {
		return nil, false
	}
	return prof.effortLevels, true
}

func isReasoningEffortSupported(model, effort string) bool {
	levels, matched := resolveReasoningEffortSupport(model)
	if !matched {
		return true
	}
	norm := strings.ToLower(strings.TrimSpace(effort))
	for _, level := range levels {
		if norm == level {
			return true
		}
	}
	return false
}

func resolveEffectiveEffortModel(primary, fallback string) string {
	if _, matched := resolveReasoningEffortSupport(primary); matched {
		return primary
	}
	if _, matched := resolveReasoningEffortSupport(fallback); matched {
		return fallback
	}
	if primary != "" {
		return primary
	}
	return fallback
}

func convertBudgetToLevel(budget int) (string, bool) {
	switch {
	case budget < -1:
		return "", false
	case budget == -1:
		return "auto", true
	case budget == 0:
		return "none", true
	case budget <= 512:
		return "minimal", true
	case budget <= 1024:
		return "low", true
	case budget <= 8192:
		return "medium", true
	case budget <= 24576:
		return "high", true
	default:
		return "xhigh", true
	}
}

func marshalNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	return bytes.TrimRight(buf.Bytes(), "\n"), nil
}

func extractJSONString(raw json.RawMessage, lower bool) string {
	var s string
	if json.Unmarshal(raw, &s) != nil {
		return ""
	}
	s = strings.TrimSpace(s)
	if lower {
		return strings.ToLower(s)
	}
	return s
}

func jsonStringValue(raw json.RawMessage) string {
	return extractJSONString(raw, true)
}

func jsonStringValuePreserveCase(raw json.RawMessage) string {
	return extractJSONString(raw, false)
}

func jsonIntValue(raw json.RawMessage) (int, bool) {
	var i int
	if json.Unmarshal(raw, &i) == nil {
		return i, true
	}
	var f float64
	if json.Unmarshal(raw, &f) == nil {
		return int(f), true
	}
	return 0, false
}

// StripUnsupportedSourceThinking strips known-unsupported reasoning effort settings
// from the source request payload before CPA translates and applies thinking config.
// Supported efforts and unknown models remain untouched.
func stripGeminiThinkingInContainer(container map[string]json.RawMessage, targetModel string) bool {
	if container == nil {
		return false
	}
	changed := false
	for _, gcKey := range []string{"generationConfig", "generation_config"} {
		gcRaw, hasGC := container[gcKey]
		if !hasGC || string(bytes.TrimSpace(gcRaw)) == "null" {
			continue
		}
		var gc map[string]json.RawMessage
		if json.Unmarshal(gcRaw, &gc) != nil || gc == nil {
			continue
		}
		gcChanged := false
		for _, tcKey := range []string{"thinkingConfig", "thinking_config"} {
			tcRaw, hasTC := gc[tcKey]
			if !hasTC || string(bytes.TrimSpace(tcRaw)) == "null" {
				continue
			}
			var tc map[string]json.RawMessage
			if json.Unmarshal(tcRaw, &tc) != nil || tc == nil {
				continue
			}
			effectiveEffort := ""
			for _, lk := range []string{"thinkingLevel", "thinking_level"} {
				if v := jsonStringValue(tc[lk]); v != "" {
					effectiveEffort = v
					break
				}
			}
			if effectiveEffort == "" {
				for _, bk := range []string{"thinkingBudget", "thinking_budget"} {
					if bRaw, ok := tc[bk]; ok && string(bytes.TrimSpace(bRaw)) != "null" {
						if b, okInt := jsonIntValue(bRaw); okInt {
							if lvl, okLvl := convertBudgetToLevel(b); okLvl {
								effectiveEffort = lvl
							}
						}
						break
					}
				}
			}
			if effectiveEffort != "" && !isReasoningEffortSupported(targetModel, effectiveEffort) {
				tcChanged := false
				for _, k := range []string{"thinkingLevel", "thinking_level", "thinkingBudget", "thinking_budget"} {
					if _, exists := tc[k]; exists {
						delete(tc, k)
						tcChanged = true
					}
				}
				if tcChanged {
					if len(tc) == 0 {
						delete(gc, tcKey)
					} else {
						gc[tcKey], _ = marshalNoEscape(tc)
					}
					gcChanged = true
				}
			}
		}
		for _, directKey := range []string{"thinkingLevel", "thinking_level"} {
			if v := jsonStringValue(gc[directKey]); v != "" && !isReasoningEffortSupported(targetModel, v) {
				delete(gc, directKey)
				gcChanged = true
			}
		}
		for _, directBKey := range []string{"thinkingBudget", "thinking_budget"} {
			if bRaw, ok := gc[directBKey]; ok && string(bytes.TrimSpace(bRaw)) != "null" {
				if b, okInt := jsonIntValue(bRaw); okInt {
					if lvl, okLvl := convertBudgetToLevel(b); okLvl && !isReasoningEffortSupported(targetModel, lvl) {
						delete(gc, directBKey)
						gcChanged = true
					}
				}
			}
		}
		if gcChanged {
			container[gcKey], _ = marshalNoEscape(gc)
			changed = true
		}
	}
	return changed
}

func StripUnsupportedSourceThinking(body []byte, sourceFormat, model, requestedModel string) ([]byte, bool) {
	if len(body) == 0 {
		return body, false
	}
	targetModel := resolveEffectiveEffortModel(model, requestedModel)
	if targetModel != "" {
		if _, restricted := resolveReasoningEffortSupport(targetModel); !restricted {
			return body, false
		}
	}

	var root map[string]json.RawMessage
	if err := json.Unmarshal(body, &root); err != nil || root == nil {
		return body, false
	}
	if targetModel == "" {
		var bodyModel string
		_ = json.Unmarshal(root["model"], &bodyModel)
		targetModel = bodyModel
		if _, restricted := resolveReasoningEffortSupport(targetModel); !restricted {
			return body, false
		}
	}

	changed := false
	switch strings.ToLower(strings.TrimSpace(sourceFormat)) {
	case "openai-response":
		if rRaw, hasR := root["reasoning"]; hasR && string(bytes.TrimSpace(rRaw)) != "null" {
			var rMap map[string]json.RawMessage
			if json.Unmarshal(rRaw, &rMap) == nil && rMap != nil {
				if effort := jsonStringValue(rMap["effort"]); effort != "" && !isReasoningEffortSupported(targetModel, effort) {
					delete(rMap, "effort")
					if len(rMap) == 0 {
						delete(root, "reasoning")
					} else {
						root["reasoning"], _ = marshalNoEscape(rMap)
					}
					changed = true
				}
			}
		}
		if reRaw, hasRE := root["reasoning_effort"]; hasRE && string(bytes.TrimSpace(reRaw)) != "null" {
			if effort := jsonStringValue(reRaw); effort != "" && !isReasoningEffortSupported(targetModel, effort) {
				delete(root, "reasoning_effort")
				changed = true
			}
		}

	case "claude":
		var outCfg map[string]json.RawMessage
		if ocRaw, hasOC := root["output_config"]; hasOC {
			_ = json.Unmarshal(ocRaw, &outCfg)
		}
		outputEffort := ""
		if outCfg != nil {
			outputEffort = jsonStringValue(outCfg["effort"])
		}

		var thMap map[string]json.RawMessage
		hasThinking := false
		if thRaw, ok := root["thinking"]; ok && string(bytes.TrimSpace(thRaw)) != "null" {
			if json.Unmarshal(thRaw, &thMap) == nil && thMap != nil {
				hasThinking = true
			}
		}

		effectiveEffort := ""
		if hasThinking {
			switch jsonStringValue(thMap["type"]) {
			case "disabled":
				effectiveEffort = "none"
			case "adaptive", "auto":
				if outputEffort != "" {
					effectiveEffort = outputEffort
				} else {
					effectiveEffort = "xhigh"
				}
			case "enabled":
				if btRaw, hasBT := thMap["budget_tokens"]; hasBT && string(bytes.TrimSpace(btRaw)) != "null" {
					if b, ok := jsonIntValue(btRaw); ok {
						if lvl, okLvl := convertBudgetToLevel(b); okLvl {
							effectiveEffort = lvl
						}
					}
				} else if outputEffort != "" {
					effectiveEffort = outputEffort
				} else {
					effectiveEffort = "auto"
				}
			}
		} else if outputEffort != "" {
			effectiveEffort = outputEffort
		}

		if effectiveEffort != "" && !isReasoningEffortSupported(targetModel, effectiveEffort) {
			if hasThinking {
				delete(root, "thinking")
				changed = true
			}
			if outCfg != nil {
				if _, hasEff := outCfg["effort"]; hasEff {
					delete(outCfg, "effort")
					if len(outCfg) == 0 {
						delete(root, "output_config")
					} else {
						root["output_config"], _ = marshalNoEscape(outCfg)
					}
					changed = true
				}
			}
		} else if outputEffort != "" && !isReasoningEffortSupported(targetModel, outputEffort) && outCfg != nil {
			delete(outCfg, "effort")
			if len(outCfg) == 0 {
				delete(root, "output_config")
			} else {
				root["output_config"], _ = marshalNoEscape(outCfg)
			}
			changed = true
		}

	case "gemini":
		if stripGeminiThinkingInContainer(root, targetModel) {
			changed = true
		}
		if reqRaw, hasReq := root["request"]; hasReq && string(bytes.TrimSpace(reqRaw)) != "null" {
			var reqObj map[string]json.RawMessage
			if json.Unmarshal(reqRaw, &reqObj) == nil && reqObj != nil {
				if stripGeminiThinkingInContainer(reqObj, targetModel) {
					root["request"], _ = marshalNoEscape(reqObj)
					changed = true
				}
			}
		}
	}

	if !changed {
		return body, false
	}
	out, err := marshalNoEscape(root)
	if err != nil {
		return body, false
	}
	return out, true
}

// TransformMistralChatRequest performs Mistral Chat Completions normalization with an empty RequestContext.
func TransformMistralChatRequest(body []byte, envelopeModel string, cfg Config) ([]byte, bool) {
	return TransformMistralChatRequestWithContext(body, envelopeModel, cfg, RequestContext{})
}

// TransformMistralChatRequestWithContext performs wire-format normalization and default extra_body merging
// (including ${sessionId} expansion) for Mistral Chat Completions.
// It preserves supported reasoning_effort values and omits known-unsupported ones so the upstream model uses its default.
func TransformMistralChatRequestWithContext(body []byte, envelopeModel string, cfg Config, rctx RequestContext) ([]byte, bool) {
	out, changed, _ := transformMistralChatRequestDetailed(body, envelopeModel, cfg, rctx)
	return out, changed
}

func sanitizeTopLevelProtocolFields(root map[string]json.RawMessage, targetModel string, checkToolsAndRF bool) bool {
	changed := false

	// 1. Rename "seed" -> "random_seed"
	if seedRaw, hasSeed := root["seed"]; hasSeed {
		if _, hasRandomSeed := root["random_seed"]; !hasRandomSeed && string(bytes.TrimSpace(seedRaw)) != "null" {
			root["random_seed"] = seedRaw
		}
		delete(root, "seed")
		changed = true
	}

	// 2. Strip forbidden top-level fields (422 extra_forbidden on Mistral)
	for field := range root {
		if _, forbidden := forbiddenTopLevelFieldSet[field]; forbidden {
			delete(root, field)
			changed = true
		}
	}

	// 3. Sanitize stream_options (Mistral rejects null and unknown keys like include_obfuscation / continuous_usage_stats)
	if soRaw, ok := root["stream_options"]; ok {
		if string(bytes.TrimSpace(soRaw)) == "null" {
			delete(root, "stream_options")
			changed = true
		} else {
			var so map[string]json.RawMessage
			if json.Unmarshal(soRaw, &so) == nil && so != nil {
				soChanged := false
				for k := range so {
					if k != "include_usage" {
						delete(so, k)
						soChanged = true
					}
				}
				if len(so) == 0 {
					delete(root, "stream_options")
					changed = true
				} else if soChanged {
					root["stream_options"], _ = marshalNoEscape(so)
					changed = true
				}
			}
		}
	}

	// 3b. Drop null values on strict Mistral fields and resolve max_tokens/max_completion_tokens conflict
	for _, nonNullField := range []string{"response_format", "parallel_tool_calls", "tool_choice", "tools", "service_tier"} {
		if rawVal, exists := root[nonNullField]; exists && string(bytes.TrimSpace(rawVal)) == "null" {
			delete(root, nonNullField)
			changed = true
		}
	}
	if checkToolsAndRF {
		if rfRaw, hasRF := root["response_format"]; hasRF {
			var rf map[string]json.RawMessage
			if json.Unmarshal(rfRaw, &rf) == nil && rf != nil {
				if jsRaw, hasJS := rf["json_schema"]; hasJS && string(bytes.TrimSpace(jsRaw)) != "null" {
					var js map[string]json.RawMessage
					if json.Unmarshal(jsRaw, &js) == nil && js != nil {
						jsChanged := false
						if strictRaw, hasStrict := js["strict"]; hasStrict && string(bytes.TrimSpace(strictRaw)) == "null" {
							delete(js, "strict")
							jsChanged = true
						}
						if schemaRaw, hasSchema := js["schema"]; hasSchema && string(bytes.TrimSpace(schemaRaw)) != "null" {
							if normSchema, sChg := normalizeToolParametersSchema(schemaRaw); sChg {
								js["schema"] = normSchema
								jsChanged = true
							}
						}
						if jsChanged {
							rf["json_schema"], _ = marshalNoEscape(js)
							root["response_format"], _ = marshalNoEscape(rf)
							changed = true
						}
					}
				}
			}
		}
	}
	if stRaw, hasST := root["service_tier"]; hasST {
		if string(bytes.TrimSpace(stRaw)) != "null" {
			var st string
			if json.Unmarshal(stRaw, &st) == nil {
				switch st {
				case "auto", "standard_only", "priority", "fast":
				default:
					delete(root, "service_tier")
					changed = true
				}
			}
		}
	}
	_, hasMT := root["max_tokens"]
	mtIsNull := hasMT && string(bytes.TrimSpace(root["max_tokens"])) == "null"
	mctRaw, hasMCT := root["max_completion_tokens"]
	mctIsNull := hasMCT && string(bytes.TrimSpace(mctRaw)) == "null"
	if mtIsNull {
		delete(root, "max_tokens")
		changed = true
	}
	if hasMCT {
		if mctIsNull {
			delete(root, "max_completion_tokens")
			changed = true
		} else if hasMT && !mtIsNull {
			delete(root, "max_completion_tokens")
			changed = true
		}
	}

	// 4. Drop only known-unsupported efforts (upstream default); otherwise preserve protocol mutual exclusion.
	if reRaw, hasRE := root["reasoning_effort"]; hasRE && string(bytes.TrimSpace(reRaw)) != "null" {
		var effort string
		_ = json.Unmarshal(reRaw, &effort)
		if !isReasoningEffortSupported(targetModel, effort) {
			delete(root, "reasoning_effort")
			if _, hasPM := root["prompt_mode"]; hasPM {
				delete(root, "prompt_mode")
			}
			changed = true
		} else {
			if normEffort := strings.ToLower(strings.TrimSpace(effort)); normEffort != "" && normEffort != effort {
				if _, restricted := resolveReasoningEffortSupport(targetModel); restricted {
					root["reasoning_effort"], _ = marshalNoEscape(normEffort)
					changed = true
				}
			}
			if _, hasPM := root["prompt_mode"]; hasPM {
				delete(root, "prompt_mode")
				changed = true
			}
		}
	} else if _, hasPM := root["prompt_mode"]; hasPM {
		if levels, restricted := resolveReasoningEffortSupport(targetModel); restricted && len(levels) == 0 {
			delete(root, "prompt_mode")
			changed = true
		}
	}

	// 5. Sanitize tools & normalize Gemini uppercase JSON Schema types (lazy re-marshal only when changed)
	if checkToolsAndRF {
		if toolsRaw, ok := root["tools"]; ok && string(bytes.TrimSpace(toolsRaw)) != "null" {
			var tools []json.RawMessage
			if json.Unmarshal(toolsRaw, &tools) == nil {
				toolsChanged := false
				var kept []json.RawMessage
				ensureKept := func(upTo int) {
					if kept == nil {
						kept = make([]json.RawMessage, 0, len(tools))
						kept = append(kept, tools[:upTo]...)
					}
				}
				for idx, rawTool := range tools {
					var t map[string]json.RawMessage
					if json.Unmarshal(rawTool, &t) != nil || t == nil {
						ensureKept(idx)
						toolsChanged = true
						continue
					}
					var typ string
					hasType := false
					if typeRaw, exists := t["type"]; exists {
						hasType = json.Unmarshal(typeRaw, &typ) == nil && typ != ""
					}
					toolChanged := false
					if !hasType {
						typ = "function"
						toolChanged = true
					}
					if typ != "function" && typ != "image_generation" && typ != "document_library" && typ != "connector" {
						ensureKept(idx)
						toolsChanged = true
						continue
					}
					if typ == "function" {
						for k := range t {
							if k != "type" && k != "function" {
								toolChanged = true
								break
							}
						}
						var fn map[string]json.RawMessage
						fnChanged := false
						if json.Unmarshal(t["function"], &fn) != nil || fn == nil {
							fn = map[string]json.RawMessage{}
							for _, k := range []string{"name", "description", "parameters", "strict"} {
								if v, exists := t[k]; exists {
									fn[k] = v
								}
							}
							fnChanged = true
						} else {
							for k := range fn {
								if k != "name" && k != "description" && k != "parameters" && k != "strict" {
									delete(fn, k)
									fnChanged = true
								}
							}
						}
						for _, optNull := range []string{"description", "strict"} {
							if v, exists := fn[optNull]; exists && string(bytes.TrimSpace(v)) == "null" {
								delete(fn, optNull)
								fnChanged = true
							}
						}
						if pRaw, hasP := fn["parameters"]; !hasP || string(bytes.TrimSpace(pRaw)) == "null" {
							fn["parameters"] = json.RawMessage(`{"type":"object","properties":{}}`)
							fnChanged = true
						} else if normP, pChg := normalizeToolParametersSchema(pRaw); pChg {
							fn["parameters"] = normP
							fnChanged = true
						}
						if fnChanged || toolChanged {
							ensureKept(idx)
							toolsChanged = true
							fnBytes := t["function"]
							if fnChanged {
								fnBytes, _ = marshalNoEscape(fn)
							}
							cleanBytes, _ := marshalNoEscape(map[string]json.RawMessage{
								"type":     json.RawMessage(`"function"`),
								"function": fnBytes,
							})
							kept = append(kept, cleanBytes)
						} else if kept != nil {
							kept = append(kept, rawTool)
						}
					} else if kept != nil {
						kept = append(kept, rawTool)
					}
				}
				keptCount := len(tools)
				if kept != nil {
					keptCount = len(kept)
				}
				if toolsChanged || keptCount == 0 {
					if keptCount == 0 {
						delete(root, "tools")
						delete(root, "tool_choice")
					} else {
						root["tools"], _ = marshalNoEscape(kept)
					}
					changed = true
				}
			}
		}

	}

	// 5b. Sanitize tool_choice and drop orphaned tool_choice when no tools remain
	if tcRaw, hasTC := root["tool_choice"]; hasTC {
		toolsRaw, hasTools := root["tools"]
		trimmedTools := bytes.TrimSpace(toolsRaw)
		if !hasTools || len(trimmedTools) == 0 || bytes.Equal(trimmedTools, []byte("null")) || bytes.Equal(trimmedTools, []byte("[]")) {
			delete(root, "tool_choice")
			changed = true
		} else {
			var tcStr string
			if json.Unmarshal(tcRaw, &tcStr) == nil {
				switch tcStr {
				case "auto", "none", "any", "required":
				default:
					delete(root, "tool_choice")
					changed = true
				}
			} else {
				var tcObj map[string]json.RawMessage
				validTCObj := false
				if json.Unmarshal(tcRaw, &tcObj) == nil && tcObj != nil {
					typ := jsonStringValue(tcObj["type"])
					if typ == "" || typ == "function" {
						var fnObj map[string]json.RawMessage
						var fnName string
						if json.Unmarshal(tcObj["function"], &fnObj) == nil && fnObj != nil {
							fnName = jsonStringValuePreserveCase(fnObj["name"])
						} else {
							fnName = jsonStringValuePreserveCase(tcObj["name"])
						}
						if fnName != "" {
							validTCObj = true
							cleanFn, _ := marshalNoEscape(map[string]string{"name": fnName})
							cleanTC, _ := marshalNoEscape(map[string]json.RawMessage{
								"type":     json.RawMessage(`"function"`),
								"function": cleanFn,
							})
							if !bytes.Equal(bytes.TrimSpace(tcRaw), cleanTC) {
								root["tool_choice"] = cleanTC
								changed = true
							}
						}
					}
				}
				if !validTCObj {
					delete(root, "tool_choice")
					changed = true
				}
			}
		}
	}

	return changed
}

// sanitizeMistralMetadataValues removes invalid (empty, null, or non-string) entries from
// request.metadata. Live Mistral Chat API rejects any non-string or empty metadata value with 422
// ("metadata value must be a string" / "metadata value cannot be empty") regardless of Vibe mode.
func sanitizeMistralMetadataValues(root map[string]json.RawMessage) bool {
	rawMeta, hasMeta := root["metadata"]
	if !hasMeta {
		return false
	}
	trimmed := bytes.TrimSpace(rawMeta)
	if bytes.Equal(trimmed, []byte("null")) {
		delete(root, "metadata")
		return true
	}
	var meta map[string]json.RawMessage
	if json.Unmarshal(trimmed, &meta) != nil || meta == nil {
		delete(root, "metadata")
		return true
	}
	metaChanged := false
	for k, v := range meta {
		if !isValidMistralMetadataValue(v) {
			delete(meta, k)
			metaChanged = true
		}
	}
	if !metaChanged {
		return false
	}
	if len(meta) == 0 {
		delete(root, "metadata")
		return true
	}
	if enc, err := marshalNoEscape(meta); err == nil {
		root["metadata"] = enc
		return true
	}
	return false
}

func transformMistralChatRequestDetailed(body []byte, envelopeModel string, cfg Config, rctx RequestContext) ([]byte, bool, string) {
	var root map[string]json.RawMessage
	if err := json.Unmarshal(body, &root); err != nil || root == nil {
		return body, false, ""
	}

	// Capture body-level session IDs BEFORE forbidden-field stripping removes "conversation" or Vibe scrubs "metadata.user_id".
	// Per CPA host priority (sdk/cliproxy/session/info.go), Claude metadata.user_id outranks generic headers
	// (only X-Claude-Code-Session-Id ranks above it).
	var preStripClaudeSID, preStripBodySID string
	if !rctx.SessionFromClaudeID {
		preStripClaudeSID = extractClaudeMetadataSessionFromRoot(root)
	}
	if rctx.SessionID == "" && preStripClaudeSID == "" {
		preStripBodySID = extractSessionIDFromRoot(root)
	}

	var bodyModel string
	_ = json.Unmarshal(root["model"], &bodyModel)
	targetModel := resolveEffectiveEffortModel(envelopeModel, bodyModel)

	changed := false
	if sanitizeTopLevelProtocolFields(root, targetModel, true) {
		changed = true
	}

	// 6. Transform messages (including model-aware reasoning replay & single-pass image budget enforcement)
	var rawMsgs []json.RawMessage
	if err := json.Unmarshal(root["messages"], &rawMsgs); err == nil && len(rawMsgs) > 0 {
		msgsChanged, newMsgs := transformMessagesForModel(rawMsgs, targetModel, cfg)
		if msgsChanged {
			root["messages"], _ = marshalNoEscape(newMsgs)
			rawMsgs = newMsgs
			changed = true
		}
	}

	// 6b. Official Vibe CLI defaults parallel_tool_calls=true whenever tools are present.
	if cfg.EmulateVibeClient {
		if toolsRaw, hasTools := root["tools"]; hasTools && string(bytes.TrimSpace(toolsRaw)) != "null" && string(bytes.TrimSpace(toolsRaw)) != "[]" {
			if _, hasPTC := root["parallel_tool_calls"]; !hasPTC {
				root["parallel_tool_calls"] = json.RawMessage("true")
				changed = true
			}
		}
	}

	// 7. Resolve session identity, normalize existing prompt_cache_key, apply Vibe metadata, and merge extra_body.
	sessionID := ""
	parentSessionID := ""
	needSession := cfg.EmulateVibeClient || (len(cfg.ExtraBody) > 0 && extraBodyNeedsSessionID(cfg.ExtraBody))
	if needSession {
		if rctx.SessionFromClaudeID {
			sessionID = sanitizeClientSessionID(rctx.SessionID)
		}
		if sessionID == "" {
			sessionID = sanitizeClientSessionID(preStripClaudeSID)
		}
		if sessionID == "" {
			sessionID = sanitizeClientSessionID(rctx.SessionID)
		}
		if sessionID == "" {
			sessionID = sanitizeClientSessionID(preStripBodySID)
		}
		if sessionID == "" {
			sessionID = sanitizeClientSessionID(rctx.FallbackSessionID)
		}
		if sessionID == "" {
			sessionID = deriveFallbackSessionID(rawMsgs, targetModel)
		}
		parentSessionID = sanitizeClientSessionID(rctx.ParentSessionID)
		if cfg.EmulateVibeClient {
			sessionID = NormalizeToVibeUUID(sessionID)
			parentSessionID = NormalizeToVibeUUID(parentSessionID)
		}
	}

	// Normalize or populate prompt_cache_key:
	//  - Under Vibe emulation:
	//      * Existing non-empty prompt_cache_key is aligned to the canonical 36-char Vibe session UUID
	//        so prompt_cache_key, X-Affinity, and metadata.session_id stay strictly identical across
	//        same-protocol and cross-protocol paths (even when a higher-priority session header exists).
	//      * Missing/empty prompt_cache_key is populated automatically with sessionID unless explicitly
	//        overridden via extra_body.prompt_cache_key.
	//  - Without Vibe emulation:
	//      * Never injects prompt_cache_key implicitly; keeps client keys verbatim up to 64 chars and
	//        hashes overlong (>64) keys.
	_, extraHasPCK := cfg.ExtraBody["prompt_cache_key"]
	existingPCK := ""
	if pckRaw, hasPCK := root["prompt_cache_key"]; hasPCK {
		existingPCK = jsonStringValuePreserveCase(pckRaw)
	}
	if existingPCK != "" {
		targetPCK := ""
		if cfg.EmulateVibeClient && sessionID != "" {
			targetPCK = sessionID
		} else {
			targetPCK = normalizePromptCacheKeyValue(existingPCK, cfg.EmulateVibeClient)
		}
		if targetPCK != "" && targetPCK != existingPCK {
			if enc, err := marshalNoEscape(targetPCK); err == nil {
				root["prompt_cache_key"] = enc
				changed = true
			}
		}
	} else if cfg.EmulateVibeClient && sessionID != "" && !extraHasPCK {
		if enc, err := marshalNoEscape(sessionID); err == nil {
			root["prompt_cache_key"] = enc
			changed = true
		}
	}

	_, hasExtraMetaObj := cfg.ExtraBody["metadata"].(map[string]any)
	if cfg.EmulateVibeClient {
		var configuredExtraMeta map[string]any
		if hasExtraMetaObj {
			configuredExtraMeta = cfg.ExtraBody["metadata"].(map[string]any)
		}
		if applyVibeMetadataEmulation(root, rawMsgs, cfg, sessionID, parentSessionID, configuredExtraMeta) {
			changed = true
		}
	} else if !hasExtraMetaObj {
		// When extra_body has a metadata map, applyDefaultExtraBody sanitizes metadata in the
		// same pass; otherwise enforce Mistral's non-empty string metadata rule here.
		if sanitizeMistralMetadataValues(root) {
			changed = true
		}
	}

	if len(cfg.ExtraBody) > 0 {
		if applyDefaultExtraBody(root, cfg.ExtraBody, sessionID) {
			changed = true
			// Re-enforce top-level Mistral wire invariants so extra_body cannot reintroduce
			// forbidden fields (e.g. store), unsupported reasoning_effort, or max_tokens conflicts.
			// Skip re-parsing tools/response_format unless extra_body explicitly carries those keys.
			_, extraHasTools := cfg.ExtraBody["tools"]
			_, extraHasRF := cfg.ExtraBody["response_format"]
			if sanitizeTopLevelProtocolFields(root, targetModel, extraHasTools || extraHasRF) {
				changed = true
			}
		}
	}

	if !changed {
		return body, false, sessionID
	}
	out, err := marshalNoEscape(root)
	if err != nil {
		return body, false, sessionID
	}
	return out, true, sessionID
}

const sessionIDPlaceholder = "${sessionId}"

var (
	legacyClaudeSessionRe = regexp.MustCompile(`_session_([A-Za-z0-9_-]+)$`)
	knownSessionPrefixes  = []string{
		"lcp:v1:", "lcp:",
		"ctx:v1:", "ctx:",
		"codex:", "claude:", "header:", "session:",
		"affinity:", "slot:", "task:", "conv:",
		"thread:", "clientreq:", "geminicache:",
		"pck:", "user:", "execution:", "agy:", "derived:",
	}
)

type parsedRequestHeaders struct {
	userAgent           string
	xAffinity           string
	sessionID           string
	sessionFromClaudeID bool
}

// extractRequestHeadersFast scans inbound headers in a single zero-allocation pass (length-gated
// EqualFold) to extract User-Agent, X-Affinity, and the highest-priority session ID aligned with
// CPA host priority (sdk/cliproxy/session/info.go):
//
//	 0: x-claude-code-session-id
//	 1: session-id             2: session_id
//	 3: x-http-session-id      4: x-session-id
//	 5: x-session-affinity     6: x-slot-session-id
//	 7: x-task-id              8: x-task_id
//	 9: x-conversation-id     10: x-thread-id
//	11: x-client-request-id   12: x-affinity
//	13: x-opencode-session    14: x-opencode-session-id
//	15: conversation-id
func extractRequestHeadersFast(headers map[string][]string) parsedRequestHeaders {
	var out parsedRequestHeaders
	if len(headers) == 0 {
		return out
	}
	bestRank := 16
	for rawKey, vals := range headers {
		k := strings.TrimSpace(rawKey)
		rank := -1
		isUA := false
		isAffinity := false
		switch len(k) {
		case 9:
			switch {
			case strings.EqualFold(k, "x-task-id"):
				rank = 7
			case strings.EqualFold(k, "x-task_id"):
				rank = 8
			}
		case 10:
			switch {
			case strings.EqualFold(k, "user-agent"):
				isUA = true
			case strings.EqualFold(k, "x-affinity"):
				isAffinity = true
				rank = 12
			case strings.EqualFold(k, "session-id"):
				rank = 1
			case strings.EqualFold(k, "session_id"):
				rank = 2
			}
		case 11:
			if strings.EqualFold(k, "x-thread-id") {
				rank = 10
			}
		case 12:
			if strings.EqualFold(k, "x-session-id") {
				rank = 4
			}
		case 15:
			if strings.EqualFold(k, "conversation-id") {
				rank = 15
			}
		case 17:
			switch {
			case strings.EqualFold(k, "x-http-session-id"):
				rank = 3
			case strings.EqualFold(k, "x-slot-session-id"):
				rank = 6
			case strings.EqualFold(k, "x-conversation-id"):
				rank = 9
			}
		case 18:
			switch {
			case strings.EqualFold(k, "x-session-affinity"):
				rank = 5
			case strings.EqualFold(k, "x-opencode-session"):
				rank = 13
			}
		case 19:
			if strings.EqualFold(k, "x-client-request-id") {
				rank = 11
			}
		case 21:
			if strings.EqualFold(k, "x-opencode-session-id") {
				rank = 14
			}
		case 24:
			if strings.EqualFold(k, "x-claude-code-session-id") {
				rank = 0
			}
		}
		if !isUA && !isAffinity && (rank < 0 || rank >= bestRank) {
			continue
		}
		val := ""
		for _, v := range vals {
			if trimmed := strings.TrimSpace(v); trimmed != "" {
				val = trimmed
				break
			}
		}
		if val == "" {
			continue
		}
		if isUA && out.userAgent == "" {
			out.userAgent = val
		}
		if isAffinity && out.xAffinity == "" {
			out.xAffinity = val
		}
		if rank >= 0 && rank < bestRank {
			if cleaned := sanitizeClientSessionID(val); cleaned != "" {
				bestRank = rank
				out.sessionID = cleaned
				out.sessionFromClaudeID = rank == 0
			}
		}
	}
	return out
}

// looksLikeOpenAIChatBody performs a structural shape check used only when SourceFormat is
// omitted, avoiding destructive OpenAI Chat rewrites on Gemini, Responses, or Claude payloads
// (including Claude payloads without a top-level "system" field) while still allowing valid
// OpenAI Chat requests that carry cache_control annotations.
func looksLikeOpenAIChatBody(body []byte) bool {
	var root map[string]json.RawMessage
	if json.Unmarshal(body, &root) != nil || root == nil {
		return false
	}
	for _, nonOpenAIKey := range []string{
		"contents", "systemInstruction", "system_instruction", // Gemini
		"input", "instructions", // OpenAI Responses
		"system", "thinking", "anthropic_version", "stop_sequences", "top_k", // Claude
	} {
		if _, exists := root[nonOpenAIKey]; exists {
			return false
		}
	}
	msgsRaw, hasMessages := root["messages"]
	if !hasMessages {
		return false
	}
	if toolsRaw, hasTools := root["tools"]; hasTools && bytes.Contains(toolsRaw, []byte(`"input_schema"`)) {
		var tools []map[string]json.RawMessage
		if json.Unmarshal(toolsRaw, &tools) == nil {
			for _, tool := range tools {
				if _, hasInputSchema := tool["input_schema"]; hasInputSchema {
					return false
				}
			}
		}
	}
	if bytes.Contains(msgsRaw, []byte(`"tool_use"`)) || bytes.Contains(msgsRaw, []byte(`"tool_result"`)) {
		var msgs []struct {
			Content json.RawMessage `json:"content"`
		}
		if json.Unmarshal(msgsRaw, &msgs) == nil {
			for _, msg := range msgs {
				cTrim := bytes.TrimSpace(msg.Content)
				if len(cTrim) == 0 || cTrim[0] != '[' {
					continue
				}
				var parts []struct {
					Type string `json:"type"`
				}
				if json.Unmarshal(cTrim, &parts) == nil {
					for _, p := range parts {
						if p.Type == "tool_use" || p.Type == "tool_result" {
							return false
						}
					}
				}
			}
		}
	}
	return true
}

func formatDeterministicUUID(domain, seed string) string {
	sum := sha256.Sum256([]byte(domain + "\x00" + seed))
	var b [16]byte
	copy(b[:], sum[:16])
	// RFC 9562 UUIDv8 version (8) and variant (10xx).
	b[6] = (b[6] & 0x0f) | 0x80
	b[8] = (b[8] & 0x3f) | 0x80
	var out [36]byte
	hex.Encode(out[0:8], b[0:4])
	out[8] = '-'
	hex.Encode(out[9:13], b[4:6])
	out[13] = '-'
	hex.Encode(out[14:18], b[6:8])
	out[18] = '-'
	hex.Encode(out[19:23], b[8:10])
	out[23] = '-'
	hex.Encode(out[24:36], b[10:16])
	return string(out[:])
}

func sanitizeClientSessionID(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	if len(s) > 64 {
		return formatDeterministicUUID("cpa-mistral-compat:session:v1", s)
	}
	return s
}

func cleanHostSessionID(raw string) string {
	s := strings.TrimSpace(raw)
	if s == "" {
		return ""
	}
	for {
		low := strings.ToLower(s)
		stripped := false
		for _, prefix := range knownSessionPrefixes {
			if strings.HasPrefix(low, prefix) {
				s = strings.TrimSpace(s[len(prefix):])
				stripped = true
				break
			}
		}
		if !stripped || s == "" {
			break
		}
	}
	return sanitizeClientSessionID(s)
}

func extractClaudeMetadataSessionID(userID string) string {
	trimmed := strings.TrimSpace(userID)
	if trimmed == "" {
		return ""
	}
	if strings.HasPrefix(trimmed, "{") {
		var obj struct {
			SessionID string `json:"session_id"`
		}
		if json.Unmarshal([]byte(trimmed), &obj) == nil && strings.TrimSpace(obj.SessionID) != "" {
			return strings.TrimSpace(obj.SessionID)
		}
	}
	if m := legacyClaudeSessionRe.FindStringSubmatch(trimmed); len(m) == 2 {
		return strings.TrimSpace(m[1])
	}
	return ""
}

func normalizePromptCacheKeyValue(raw string, emulateVibe bool) string {
	s := sanitizeClientSessionID(raw)
	if s == "" {
		return ""
	}
	if emulateVibe {
		return NormalizeToVibeUUID(s)
	}
	return s
}

// normalizeSourcePromptCacheKey rewrites an existing top-level prompt_cache_key inside a cross-protocol
// source payload (e.g. OpenAI Responses) in-place during request.intercept_after. This keeps CPA's
// post-normalize support-prompt-cache-key pass (which reads req.Payload's prompt_cache_key) aligned
// with the plugin's X-Affinity header and metadata.session_id.
func normalizeSourcePromptCacheKey(body []byte, emulateVibe bool, resolvedSessionID string) ([]byte, bool) {
	if len(body) == 0 || !bytes.Contains(body, []byte(`"prompt_cache_key"`)) {
		return body, false
	}
	var root map[string]json.RawMessage
	if json.Unmarshal(body, &root) != nil || root == nil {
		return body, false
	}
	pckRaw, hasPCK := root["prompt_cache_key"]
	if !hasPCK {
		return body, false
	}
	existing := jsonStringValuePreserveCase(pckRaw)
	if existing == "" {
		return body, false
	}
	norm := ""
	if emulateVibe && resolvedSessionID != "" {
		norm = NormalizeToVibeUUID(resolvedSessionID)
	} else {
		norm = normalizePromptCacheKeyValue(existing, emulateVibe)
	}
	if norm == "" || norm == existing {
		return body, false
	}
	enc, err := marshalNoEscape(norm)
	if err != nil {
		return body, false
	}
	root["prompt_cache_key"] = enc
	out, err := marshalNoEscape(root)
	if err != nil {
		return body, false
	}
	return out, true
}

func extractClaudeMetadataSessionFromRoot(root map[string]json.RawMessage) string {
	if len(root) == 0 {
		return ""
	}
	if metaRaw, ok := root["metadata"]; ok {
		var meta map[string]json.RawMessage
		if json.Unmarshal(metaRaw, &meta) == nil && meta != nil {
			if uid := jsonStringValuePreserveCase(meta["user_id"]); uid != "" {
				if sid := extractClaudeMetadataSessionID(uid); sid != "" {
					return sid
				}
			}
		}
	}
	return ""
}

// extractSessionIDFromRoot extracts body-level session identity aligned with CPA host priority
// (sdk/cliproxy/session/info.go):
//  1. Claude metadata.user_id session
//  2. thread_id / threadId / metadata.thread_id
//  3. session_id / sessionId / sessionID / metadata.session_id / metadata.sessionId / metadata.sessionID
//  4. task_id / taskId / metadata.task_id
//  5. prompt_cache_key / promptCacheKey
//  6. conversation / conversation.id
//  7. conversation_id / chat_id
func extractSessionIDFromRoot(root map[string]json.RawMessage) string {
	if len(root) == 0 {
		return ""
	}
	var meta map[string]json.RawMessage
	if metaRaw, ok := root["metadata"]; ok {
		_ = json.Unmarshal(metaRaw, &meta)
	}
	if meta != nil {
		if uid := jsonStringValuePreserveCase(meta["user_id"]); uid != "" {
			if sid := extractClaudeMetadataSessionID(uid); sid != "" {
				return sid
			}
		}
	}
	for _, k := range []string{"thread_id", "threadId"} {
		if v := jsonStringValuePreserveCase(root[k]); v != "" {
			return v
		}
	}
	if meta != nil {
		if v := jsonStringValuePreserveCase(meta["thread_id"]); v != "" {
			return v
		}
	}
	for _, k := range []string{"session_id", "sessionId", "sessionID"} {
		if v := jsonStringValuePreserveCase(root[k]); v != "" {
			return v
		}
	}
	if meta != nil {
		for _, k := range []string{"session_id", "sessionId", "sessionID"} {
			if v := jsonStringValuePreserveCase(meta[k]); v != "" {
				return v
			}
		}
	}
	for _, k := range []string{"task_id", "taskId"} {
		if v := jsonStringValuePreserveCase(root[k]); v != "" {
			return v
		}
	}
	if meta != nil {
		for _, k := range []string{"task_id", "taskId"} {
			if v := jsonStringValuePreserveCase(meta[k]); v != "" {
				return v
			}
		}
	}
	for _, k := range []string{"prompt_cache_key", "promptCacheKey"} {
		if pck := jsonStringValuePreserveCase(root[k]); pck != "" {
			return pck
		}
	}
	if convRaw, ok := root["conversation"]; ok {
		if conv := jsonStringValuePreserveCase(convRaw); conv != "" {
			return conv
		}
		var convObj struct {
			ID string `json:"id"`
		}
		if json.Unmarshal(convRaw, &convObj) == nil && strings.TrimSpace(convObj.ID) != "" {
			return strings.TrimSpace(convObj.ID)
		}
	}
	for _, k := range []string{"conversation_id", "chat_id"} {
		if v := jsonStringValuePreserveCase(root[k]); v != "" {
			return v
		}
	}
	return ""
}

func extractBodySessionIDs(body []byte) (claudeSID string, bodySID string) {
	if len(body) == 0 {
		return "", ""
	}
	var root map[string]json.RawMessage
	if json.Unmarshal(body, &root) != nil || root == nil {
		return "", ""
	}
	return extractClaudeMetadataSessionFromRoot(root), extractSessionIDFromRoot(root)
}

func extractSessionIDFromHeaders(headers map[string][]string) string {
	return extractRequestHeadersFast(headers).sessionID
}

func extractSessionIDFromHostMetadata(meta map[string]any) string {
	if len(meta) == 0 {
		return ""
	}
	if v, _ := meta["execution_session_id"].(string); v != "" {
		if cleaned := cleanHostSessionID(v); cleaned != "" {
			return cleaned
		}
	}
	canonical, _ := meta["canonical_session_id"].(string)
	canonicalTrim := strings.TrimSpace(canonical)
	if canonicalTrim != "" && !strings.HasPrefix(strings.ToLower(canonicalTrim), "lcp:") {
		if cleaned := cleanHostSessionID(canonicalTrim); cleaned != "" {
			return cleaned
		}
	}
	if v, _ := meta["derived_session_id"].(string); v != "" {
		if cleaned := cleanHostSessionID(v); cleaned != "" {
			return cleaned
		}
	}
	if canonicalTrim != "" {
		if cleaned := cleanHostSessionID(canonicalTrim); cleaned != "" {
			return cleaned
		}
	}
	if v, _ := meta["parent_session_id"].(string); v != "" {
		if cleaned := cleanHostSessionID(v); cleaned != "" {
			return cleaned
		}
	}
	return ""
}

func extractSessionIDFromRequest(headers map[string][]string, meta map[string]any, body []byte) string {
	parsed := extractRequestHeadersFast(headers)
	if parsed.sessionFromClaudeID && parsed.sessionID != "" {
		return parsed.sessionID
	}
	claudeSID, bodySID := extractBodySessionIDs(body)
	if claudeSID != "" {
		if cleaned := sanitizeClientSessionID(claudeSID); cleaned != "" {
			return cleaned
		}
	}
	if parsed.sessionID != "" {
		return parsed.sessionID
	}
	if bodySID != "" {
		if cleaned := sanitizeClientSessionID(bodySID); cleaned != "" {
			return cleaned
		}
	}
	return extractSessionIDFromHostMetadata(meta)
}

func extractParentSessionIDFromRequest(meta map[string]any, sessionID string) string {
	if len(meta) == 0 {
		return ""
	}
	for _, key := range []string{"parent_session_id", "root_session_id"} {
		if v, _ := meta[key].(string); v != "" {
			if cleaned := cleanHostSessionID(v); cleaned != "" && cleaned != sessionID {
				return cleaned
			}
		}
	}
	return ""
}

// officialVibeMetadataKeys mirrors TelemetryRequestMetadata in mistralai/mistral-vibe.
var officialVibeMetadataKeys = map[string]struct{}{
	"call_source":       {},
	"call_type":         {},
	"host_kind":         {},
	"agent_entrypoint":  {},
	"agent_version":     {},
	"client_name":       {},
	"client_version":    {},
	"version":           {},
	"os":                {},
	"arch":              {},
	"os_version":        {},
	"terminal_emulator": {},
	"session_id":        {},
	"parent_session_id": {},
	"message_id":        {},
	"user_plan":         {},
}

// inferVibeCallTypeAndMessageID mirrors Mistral Vibe's turn attribution:
//   - call_type: "secondary_call" for tool-loop follow-ups (trailing tool message after the last user turn),
//     "main_call" for the first completion answering a user prompt.
//   - message_id: deterministic UUID bound to the active turn's last user message so all tool iterations
//     within the same user turn share one message_id and advance on the next user prompt.
func inferVibeCallTypeAndMessageID(rawMsgs []json.RawMessage, sessionID string) (callType string, messageID string) {
	callType = "main_call"
	if len(rawMsgs) == 0 {
		return callType, ""
	}
	sawToolBeforeUser := false
	lastUserIdx := -1
	var lastUserText string
	for i := len(rawMsgs) - 1; i >= 0; i-- {
		var msg map[string]json.RawMessage
		if json.Unmarshal(rawMsgs[i], &msg) != nil || msg == nil {
			continue
		}
		role := jsonStringValue(msg["role"])
		switch role {
		case "tool":
			if lastUserIdx == -1 {
				sawToolBeforeUser = true
			}
		case "user":
			if lastUserIdx == -1 {
				lastUserIdx = i
				lastUserText = extractTextForSessionSeedLimited(msg["content"], 2048)
			}
		}
		if lastUserIdx != -1 {
			break
		}
	}
	if sawToolBeforeUser {
		callType = "secondary_call"
	}
	if lastUserIdx >= 0 {
		if len(lastUserText) > 2048 {
			lastUserText = lastUserText[:2048]
		}
		seed := sessionID + "\x00" + strconv.Itoa(lastUserIdx) + "\x00" + lastUserText
		messageID = formatDeterministicUUID("cpa-mistral-compat:vibe-msg:v1", seed)
	}
	return callType, messageID
}

// applyVibeMetadataEmulation aligns request.metadata with the official Mistral Vibe CLI shape:
//  1. Strips non-Vibe leaked keys (e.g. Claude Code's metadata.user_id) unless explicitly declared in extra_body.metadata.
//  2. Strips empty/null/non-string values for Vibe telemetry compatibility.
//  3. Applies extra_body.metadata defaults (higher priority, scalar-stringified) and then official Vibe defaults
//     without overwriting existing non-empty official Vibe values.
func applyVibeMetadataEmulation(
	root map[string]json.RawMessage,
	rawMsgs []json.RawMessage,
	cfg Config,
	sessionID string,
	parentSessionID string,
	extraMeta map[string]any,
) bool {
	var existing map[string]json.RawMessage
	rawExisting, hasExisting := root["metadata"]
	wasValidObj := hasExisting && string(bytes.TrimSpace(rawExisting)) != "null" &&
		json.Unmarshal(rawExisting, &existing) == nil && existing != nil
	if !wasValidObj {
		existing = make(map[string]json.RawMessage, 14)
	}

	changed := !wasValidObj
	if wasValidObj {
		for k, v := range existing {
			_, isOfficial := officialVibeMetadataKeys[k]
			_, isConfigured := extraMeta[k]
			if (!isOfficial && !isConfigured) || !isValidMistralMetadataValue(v) {
				delete(existing, k)
				changed = true
			}
		}
	}

	// Let user-configured extra_body.metadata win over built-in defaults (still without overwriting valid client fields).
	if len(extraMeta) > 0 {
		coercedMeta := make(map[string]any, len(extraMeta))
		for mk, mv := range extraMeta {
			if s, ok := stringifyMetadataScalar(mv); ok {
				coercedMeta[mk] = s
			}
		}
		if applyDefaultExtraBody(existing, coercedMeta, sessionID) {
			changed = true
		}
	}

	ver := EffectiveVibeVersion(cfg)
	callType, messageID := inferVibeCallTypeAndMessageID(rawMsgs, sessionID)
	defaults := map[string]any{
		"call_source":      "vibe_code",
		"call_type":        callType,
		"host_kind":        defaultVibeHostKind,
		"agent_entrypoint": defaultVibeEntrypoint,
		"agent_version":    ver,
		"client_name":      defaultVibeClientName,
		"client_version":   ver,
		"version":          ver,
		"os":               defaultVibeOS,
		"arch":             defaultVibeArch,
		"os_version":       defaultVibeOSVersion,
	}
	if sessionID != "" {
		defaults["session_id"] = sessionID
	}
	if parentSessionID != "" && parentSessionID != sessionID {
		defaults["parent_session_id"] = parentSessionID
	}
	if messageID != "" {
		defaults["message_id"] = messageID
	}
	if applyDefaultExtraBody(existing, defaults, sessionID) {
		changed = true
	}

	if len(existing) == 0 {
		if hasExisting {
			delete(root, "metadata")
			return true
		}
		return false
	}
	if !changed {
		return false
	}
	enc, err := marshalNoEscape(existing)
	if err != nil {
		return false
	}
	root["metadata"] = enc
	return true
}

// extractJSONStringPrefixFast extracts the leading trimmed prefix (up to maxBytes) of a raw JSON string
// without allocating the entire string when the prefix contains no JSON escape sequences.
func extractJSONStringPrefixFast(trimmed json.RawMessage, maxBytes int) (string, bool) {
	if len(trimmed) < 2 || trimmed[0] != '"' || trimmed[len(trimmed)-1] != '"' {
		return "", false
	}
	inner := trimmed[1 : len(trimmed)-1]
	// Skip leading ASCII whitespace.
	start := 0
	for start < len(inner) && (inner[start] == ' ' || inner[start] == '\t' || inner[start] == '\r' || inner[start] == '\n') {
		start++
	}
	if start >= len(inner) {
		return "", true
	}
	// If a leading non-ASCII byte might be Unicode whitespace or an escape is present, fall back to json.Unmarshal.
	if inner[start] == '\\' || inner[start] >= 0x80 {
		return "", false
	}
	end := start + maxBytes
	truncated := true
	if end >= len(inner) {
		end = len(inner)
		truncated = false
	}
	slice := inner[start:end]
	if bytes.IndexByte(slice, '\\') >= 0 || bytes.IndexByte(slice, '"') >= 0 {
		return "", false
	}
	for _, c := range slice {
		if c < 0x20 {
			return "", false
		}
	}
	if !truncated {
		return strings.TrimSpace(string(slice)), true
	}
	return string(slice), true
}

func extractTextForSessionSeedLimited(raw json.RawMessage, maxBytes int) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return ""
	}
	if trimmed[0] == '"' {
		if maxBytes > 0 && len(trimmed) > maxBytes*2 {
			if fast, ok := extractJSONStringPrefixFast(trimmed, maxBytes); ok {
				return fast
			}
		}
		var s string
		if json.Unmarshal(trimmed, &s) == nil {
			s = strings.TrimSpace(s)
			if maxBytes > 0 && len(s) > maxBytes {
				return s[:maxBytes]
			}
			return s
		}
		return ""
	}
	if trimmed[0] == '[' {
		var parts []struct {
			Type string `json:"type"`
			Text string `json:"text"`
		}
		if json.Unmarshal(trimmed, &parts) == nil {
			var b strings.Builder
			for _, p := range parts {
				if p.Type == "text" || p.Type == "input_text" {
					if t := strings.TrimSpace(p.Text); t != "" {
						if b.Len() > 0 {
							b.WriteByte('\n')
						}
						b.WriteString(t)
						if maxBytes > 0 && b.Len() >= maxBytes {
							return b.String()[:maxBytes]
						}
					}
				}
			}
			return b.String()
		}
	}
	return ""
}

// deriveFallbackSessionID deterministically derives a conversation-root UUID from leading system
// instructions and the first user message so multi-turn calls without explicit session headers stay sticky.
func deriveFallbackSessionID(rawMsgs []json.RawMessage, model string) string {
	if len(rawMsgs) == 0 {
		return ""
	}
	var b strings.Builder
	if m := strings.ToLower(strings.TrimSpace(stripThinkingSuffix(model))); m != "" {
		b.WriteString("m:")
		b.WriteString(m)
		b.WriteByte('\x00')
	}
	gotSystem := false
	gotUser := false
	for _, rm := range rawMsgs {
		var msg map[string]json.RawMessage
		if json.Unmarshal(rm, &msg) != nil || msg == nil {
			continue
		}
		role := jsonStringValue(msg["role"])
		switch role {
		case "system", "developer":
			if gotUser {
				continue
			}
			if txt := extractTextForSessionSeedLimited(msg["content"], 4096); txt != "" {
				if len(txt) > 4096 {
					txt = txt[:4096]
				}
				b.WriteString("s:")
				b.WriteString(txt)
				b.WriteByte('\x00')
				gotSystem = true
			}
		case "user":
			if !gotUser {
				if txt := extractTextForSessionSeedLimited(msg["content"], 4096); txt != "" {
					if len(txt) > 4096 {
						txt = txt[:4096]
					}
					b.WriteString("u:")
					b.WriteString(txt)
					b.WriteByte('\x00')
					gotUser = true
				}
			}
		}
		if gotUser {
			break
		}
	}
	if !gotSystem && !gotUser {
		return ""
	}
	return formatDeterministicUUID("cpa-mistral-compat:conv-root:v1", b.String())
}

func combineSystemAndUserDigest(sysText, userText string) string {
	s := strings.TrimSpace(sysText)
	u := strings.TrimSpace(userText)
	if s == "" && u == "" {
		return ""
	}
	if len(s) > 1024 {
		s = s[:1024]
	}
	if len(u) > 512 {
		u = u[:512]
	}
	var seed string
	if s != "" {
		seed = "sys:" + s + "\x00usr:" + u
	} else {
		seed = u
	}
	sum := sha256.Sum256([]byte(seed))
	return hex.EncodeToString(sum[:8])
}

func combineSystemAndUsersDigest(sysText, firstUser, lastUser string) string {
	s := strings.TrimSpace(sysText)
	u1 := strings.TrimSpace(firstUser)
	u2 := strings.TrimSpace(lastUser)
	if len(s) > 1024 {
		s = s[:1024]
	}
	if len(u1) > 512 {
		u1 = u1[:512]
	}
	if len(u2) > 512 {
		u2 = u2[:512]
	}
	if u2 == "" || u2 == u1 {
		return combineSystemAndUserDigest(s, u1)
	}
	var seed string
	if s != "" {
		seed = "sys:" + s + "\x00usr:" + u1 + "\x00last:" + u2
	} else {
		seed = "usr:" + u1 + "\x00last:" + u2
	}
	sum := sha256.Sum256([]byte(seed))
	return hex.EncodeToString(sum[:8])
}

func extractGeminiPartsText(raw json.RawMessage) string {
	if len(raw) == 0 {
		return ""
	}
	var obj struct {
		Parts []struct {
			Text    string `json:"text"`
			Thought bool   `json:"thought"`
		} `json:"parts"`
	}
	if json.Unmarshal(raw, &obj) != nil {
		return ""
	}
	var b strings.Builder
	for _, p := range obj.Parts {
		if p.Thought {
			continue
		}
		if t := strings.TrimSpace(p.Text); t != "" {
			if b.Len() > 0 {
				b.WriteByte('\n')
			}
			b.WriteString(t)
		}
	}
	return b.String()
}

type geminiContentTurn struct {
	Role  string `json:"role"`
	Parts []struct {
		Text       string          `json:"text"`
		Thought    bool            `json:"thought"`
		InlineData json.RawMessage `json:"inlineData"`
		InlineSnk  json.RawMessage `json:"inline_data"`
		FileData   json.RawMessage `json:"fileData"`
		FileSnk    json.RawMessage `json:"file_data"`
	} `json:"parts"`
}

func extractGeminiUserTurnText(c geminiContentTurn) string {
	r := strings.ToLower(strings.TrimSpace(c.Role))
	if r != "" && r != "user" {
		return ""
	}
	onlyText := true
	for _, p := range c.Parts {
		if p.Thought {
			continue
		}
		if len(p.InlineData) > 0 || len(p.InlineSnk) > 0 || len(p.FileData) > 0 || len(p.FileSnk) > 0 {
			onlyText = false
			break
		}
	}
	// Mirror CPA's Gemini->OpenAI translator: pure-text user turns concatenate
	// part texts directly into a string, while multimodal turns keep separate text blocks.
	var b strings.Builder
	for _, p := range c.Parts {
		if p.Thought {
			continue
		}
		if onlyText {
			b.WriteString(p.Text)
		} else if t := strings.TrimSpace(p.Text); t != "" {
			if b.Len() > 0 {
				b.WriteByte('\n')
			}
			b.WriteString(t)
		}
	}
	return strings.TrimSpace(b.String())
}

// extractCrossProtoFingerprintsFromSourceBody returns:
//   - reqFP: digest of leading system + first user + last user (isolates concurrent multi-turn sessions sharing an opening)
//   - rootFP: digest of leading system + first user (stays sticky across turns for X-Affinity session synthesis)
func extractCrossProtoFingerprintsFromSourceBody(sourceFormat string, body []byte) (reqFP string, rootFP string) {
	if len(body) == 0 {
		return "", ""
	}
	var root map[string]json.RawMessage
	if json.Unmarshal(body, &root) != nil || root == nil {
		return "", ""
	}
	switch strings.ToLower(strings.TrimSpace(sourceFormat)) {
	case "claude":
		sysTxt := extractTextForSessionSeedLimited(root["system"], 1024)
		var firstUser, lastUser string
		var msgs []json.RawMessage
		if json.Unmarshal(root["messages"], &msgs) == nil {
			firstUser, lastUser = extractFirstAndLastUserTextFromMessages(msgs)
		}
		return combineSystemAndUsersDigest(sysTxt, firstUser, lastUser), combineSystemAndUserDigest(sysTxt, firstUser)
	case "openai-response":
		sysParts := make([]string, 0, 2)
		if inst := extractTextForSessionSeedLimited(root["instructions"], 1024); inst != "" {
			sysParts = append(sysParts, inst)
		}
		var firstUser, lastUser string
		if inpRaw, ok := root["input"]; ok {
			if s := extractTextForSessionSeedLimited(inpRaw, 512); s != "" {
				firstUser = s
				lastUser = s
			} else {
				var items []json.RawMessage
				if json.Unmarshal(inpRaw, &items) == nil {
					firstUserIdx := -1
					for i, itemRaw := range items {
						var item map[string]json.RawMessage
						if json.Unmarshal(itemRaw, &item) != nil || item == nil {
							continue
						}
						switch jsonStringValue(item["role"]) {
						case "system", "developer":
							if firstUser == "" {
								if txt := extractTextForSessionSeedLimited(item["content"], 1024); txt != "" {
									sysParts = append(sysParts, txt)
								}
							}
						case "user":
							if firstUser == "" {
								if txt := extractTextForSessionSeedLimited(item["content"], 512); txt != "" {
									firstUser = txt
									firstUserIdx = i
								}
							}
						}
						if firstUser != "" {
							break
						}
					}
					lastUser = firstUser
					if firstUserIdx >= 0 {
						for i := len(items) - 1; i > firstUserIdx; i-- {
							var item map[string]json.RawMessage
							if json.Unmarshal(items[i], &item) != nil || item == nil {
								continue
							}
							if jsonStringValue(item["role"]) == "user" {
								if txt := extractTextForSessionSeedLimited(item["content"], 512); txt != "" {
									lastUser = txt
									break
								}
							}
						}
					}
				}
			}
		}
		sysJoined := strings.Join(sysParts, "\n")
		return combineSystemAndUsersDigest(sysJoined, firstUser, lastUser), combineSystemAndUserDigest(sysJoined, firstUser)
	case "gemini":
		container := root
		if _, hasC := root["contents"]; !hasC {
			var reqObj map[string]json.RawMessage
			if json.Unmarshal(root["request"], &reqObj) == nil && reqObj != nil {
				container = reqObj
			}
		}
		sysTxt := extractGeminiPartsText(container["systemInstruction"])
		if sysTxt == "" {
			sysTxt = extractGeminiPartsText(container["system_instruction"])
		}
		var firstUser, lastUser string
		var contents []geminiContentTurn
		if json.Unmarshal(container["contents"], &contents) == nil {
			firstIdx := -1
			for i, c := range contents {
				if txt := extractGeminiUserTurnText(c); txt != "" {
					firstUser = txt
					firstIdx = i
					break
				}
			}
			lastUser = firstUser
			if firstIdx >= 0 {
				for i := len(contents) - 1; i > firstIdx; i-- {
					if txt := extractGeminiUserTurnText(contents[i]); txt != "" {
						lastUser = txt
						break
					}
				}
			}
		}
		return combineSystemAndUsersDigest(sysTxt, firstUser, lastUser), combineSystemAndUserDigest(sysTxt, firstUser)
	}
	return "", ""
}

func extractFirstAndLastUserTextFromMessages(rawMsgs []json.RawMessage) (firstUser string, lastUser string) {
	firstIdx := -1
	for i, rm := range rawMsgs {
		var msg map[string]json.RawMessage
		if json.Unmarshal(rm, &msg) != nil || msg == nil {
			continue
		}
		if jsonStringValue(msg["role"]) == "user" {
			if txt := extractTextForSessionSeedLimited(msg["content"], 512); txt != "" {
				firstUser = txt
				firstIdx = i
				break
			}
		}
	}
	lastUser = firstUser
	if firstIdx >= 0 {
		for i := len(rawMsgs) - 1; i > firstIdx; i-- {
			var msg map[string]json.RawMessage
			if json.Unmarshal(rawMsgs[i], &msg) != nil || msg == nil {
				continue
			}
			if jsonStringValue(msg["role"]) == "user" {
				if txt := extractTextForSessionSeedLimited(msg["content"], 512); txt != "" {
					lastUser = txt
					break
				}
			}
		}
	}
	return firstUser, lastUser
}

func extractCrossProtoFingerprintFromOpenAIBody(body []byte) string {
	if len(body) == 0 {
		return ""
	}
	var root struct {
		Messages []json.RawMessage `json:"messages"`
	}
	if json.Unmarshal(body, &root) != nil || len(root.Messages) == 0 {
		return ""
	}
	var sysParts []string
	var firstUser, lastUser string
	firstIdx := -1
	for i, rm := range root.Messages {
		var msg map[string]json.RawMessage
		if json.Unmarshal(rm, &msg) != nil || msg == nil {
			continue
		}
		switch jsonStringValue(msg["role"]) {
		case "system", "developer":
			if firstUser == "" {
				if txt := extractTextForSessionSeedLimited(msg["content"], 1024); txt != "" {
					sysParts = append(sysParts, txt)
				}
			}
		case "user":
			if firstUser == "" {
				if txt := extractTextForSessionSeedLimited(msg["content"], 512); txt != "" {
					firstUser = txt
					firstIdx = i
				}
			}
		}
		if firstUser != "" {
			break
		}
	}
	lastUser = firstUser
	if firstIdx >= 0 {
		for i := len(root.Messages) - 1; i > firstIdx; i-- {
			var msg map[string]json.RawMessage
			if json.Unmarshal(root.Messages[i], &msg) != nil || msg == nil {
				continue
			}
			if jsonStringValue(msg["role"]) == "user" {
				if txt := extractTextForSessionSeedLimited(msg["content"], 512); txt != "" {
					lastUser = txt
					break
				}
			}
		}
	}
	return combineSystemAndUsersDigest(strings.Join(sysParts, "\n"), firstUser, lastUser)
}

func extraBodyNeedsSessionID(v any) bool {
	switch node := v.(type) {
	case string:
		return strings.Contains(node, sessionIDPlaceholder)
	case map[string]any:
		for _, child := range node {
			if extraBodyNeedsSessionID(child) {
				return true
			}
		}
	case []any:
		for _, item := range node {
			if extraBodyNeedsSessionID(item) {
				return true
			}
		}
	}
	return false
}

func resolveExtraBodyValue(v any, sessionID string) (any, bool) {
	switch node := v.(type) {
	case string:
		if strings.Contains(node, sessionIDPlaceholder) {
			if sessionID == "" {
				return nil, false
			}
			return strings.ReplaceAll(node, sessionIDPlaceholder, sessionID), true
		}
		return node, true
	case map[string]any:
		out := make(map[string]any, len(node))
		for k, child := range node {
			if resolved, ok := resolveExtraBodyValue(child, sessionID); ok {
				out[k] = resolved
			}
		}
		if len(out) == 0 && len(node) > 0 {
			return nil, false
		}
		return out, true
	case []any:
		out := make([]any, 0, len(node))
		for _, item := range node {
			if resolved, ok := resolveExtraBodyValue(item, sessionID); ok {
				out = append(out, resolved)
			}
		}
		return out, true
	default:
		return v, true
	}
}

func isRawMissingOrEmpty(raw json.RawMessage, exists bool) bool {
	if !exists {
		return true
	}
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" {
		return true
	}
	var s string
	if json.Unmarshal(trimmed, &s) == nil {
		return strings.TrimSpace(s) == ""
	}
	return false
}

// isValidMistralMetadataValue reports whether raw is a non-empty JSON string (used for Vibe telemetry metadata).
func isValidMistralMetadataValue(raw json.RawMessage) bool {
	var s string
	if json.Unmarshal(bytes.TrimSpace(raw), &s) != nil {
		return false
	}
	return strings.TrimSpace(s) != ""
}

func stringifyMetadataScalar(v any) (string, bool) {
	switch x := v.(type) {
	case string:
		if strings.TrimSpace(x) == "" {
			return "", false
		}
		return x, true
	case int:
		return strconv.Itoa(x), true
	case int64:
		return strconv.FormatInt(x, 10), true
	case float64:
		return strconv.FormatFloat(x, 'f', -1, 64), true
	case bool:
		return strconv.FormatBool(x), true
	default:
		return "", false
	}
}

// applyDefaultExtraBody merges default extra fields into root without overwriting existing non-empty values.
// Nested objects (such as metadata) are recursively default-merged. For "metadata", Mistral's live API
// strictly requires non-empty string values (returning HTTP 422 on int/float/bool/list/dict/empty/null),
// so non-string client entries are pruned and scalar extra_body.metadata defaults are stringified.
func applyDefaultExtraBody(root map[string]json.RawMessage, extra map[string]any, sessionID string) bool {
	changed := false
	for key, defVal := range extra {
		if defMap, isObj := defVal.(map[string]any); isObj {
			var existing map[string]json.RawMessage
			rawExisting, hasExisting := root[key]
			wasValidObj := hasExisting && string(bytes.TrimSpace(rawExisting)) != "null" &&
				json.Unmarshal(rawExisting, &existing) == nil && existing != nil
			if !wasValidObj {
				existing = make(map[string]json.RawMessage, len(defMap))
			}
			objChanged := false
			if key == "metadata" {
				if wasValidObj {
					for mk, mv := range existing {
						if !isValidMistralMetadataValue(mv) {
							delete(existing, mk)
							objChanged = true
						}
					}
				}
				coercedMeta := make(map[string]any, len(defMap))
				for mk, mv := range defMap {
					if s, ok := stringifyMetadataScalar(mv); ok {
						coercedMeta[mk] = s
					}
				}
				defMap = coercedMeta
			}
			if applyDefaultExtraBody(existing, defMap, sessionID) {
				objChanged = true
			}
			if len(existing) == 0 {
				if hasExisting {
					delete(root, key)
					changed = true
				}
				continue
			}
			if objChanged || !wasValidObj {
				if enc, err := marshalNoEscape(existing); err == nil {
					root[key] = enc
					changed = true
				}
			}
			continue
		}

		existingRaw, exists := root[key]
		if !isRawMissingOrEmpty(existingRaw, exists) {
			continue
		}
		resolved, ok := resolveExtraBodyValue(defVal, sessionID)
		if !ok || resolved == nil {
			continue
		}
		if s, isStr := resolved.(string); isStr && strings.TrimSpace(s) == "" {
			continue
		}
		if enc, err := marshalNoEscape(resolved); err == nil {
			root[key] = enc
			changed = true
		}
	}
	return changed
}

func isMeaningfulReasoningText(s string) bool {
	t := strings.TrimSpace(s)
	return t != "" && t != "[reasoning unavailable]"
}

func extractMessageReasoning(m map[string]json.RawMessage) string {
	for _, f := range messageTextReasoningFields {
		if raw, ok := m[f]; ok {
			var s string
			if json.Unmarshal(raw, &s) == nil && isMeaningfulReasoningText(s) {
				return s
			}
		}
	}
	if raw, ok := m[messageReasoningDetailsField]; ok {
		var details []struct {
			Text    string `json:"text"`
			Summary string `json:"summary"`
		}
		if json.Unmarshal(raw, &details) == nil {
			var b strings.Builder
			for _, d := range details {
				if d.Text != "" {
					b.WriteString(d.Text)
				} else if d.Summary != "" {
					b.WriteString(d.Summary)
				}
			}
			if out := b.String(); isMeaningfulReasoningText(out) {
				return out
			}
		}
	}
	return ""
}

func inferMIMETypeFromFilename(filename, data string) string {
	name := strings.ToLower(strings.TrimSpace(filename))
	clean := strings.SplitN(strings.SplitN(name, "?", 2)[0], "#", 2)[0]
	switch path.Ext(clean) {
	case ".pdf":
		return "application/pdf"
	case ".txt", ".md", ".log":
		return "text/plain"
	case ".csv":
		return "text/csv"
	case ".json":
		return "application/json"
	case ".html", ".htm":
		return "text/html"
	case ".docx":
		return "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
	case ".pptx":
		return "application/vnd.openxmlformats-officedocument.presentationml.presentation"
	case ".xlsx":
		return "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
	case ".png":
		return "image/png"
	case ".jpg", ".jpeg":
		return "image/jpeg"
	case ".webp":
		return "image/webp"
	case ".gif":
		return "image/gif"
	case ".bmp":
		return "image/bmp"
	case ".tiff", ".tif":
		return "image/tiff"
	}
	trimmed := strings.TrimSpace(data)
	switch {
	case strings.HasPrefix(trimmed, "JVBERi"):
		return "application/pdf"
	case strings.HasPrefix(trimmed, "iVBORw0KGgo"):
		return "image/png"
	case strings.HasPrefix(trimmed, "/9j/"):
		return "image/jpeg"
	case strings.HasPrefix(trimmed, "UklGR"):
		return "image/webp"
	case strings.HasPrefix(trimmed, "R0lGOD"):
		return "image/gif"
	}
	return "application/octet-stream"
}

func hasPrefixFoldASCII(s, prefix string) bool {
	return len(s) >= len(prefix) && strings.EqualFold(s[:len(prefix)], prefix)
}

func normalizeFilePartDataURL(val, filename string) string {
	trimmed := strings.TrimSpace(val)
	if hasPrefixFoldASCII(trimmed, "http://") || hasPrefixFoldASCII(trimmed, "https://") || hasPrefixFoldASCII(trimmed, "data:") {
		return trimmed
	}
	mime := inferMIMETypeFromFilename(filename, trimmed)
	return "data:" + mime + ";base64," + trimmed
}

var imageFileExtensions = []string{".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}

func hasImageExtension(s string) bool {
	clean := strings.ToLower(strings.SplitN(strings.SplitN(s, "?", 2)[0], "#", 2)[0])
	for _, ext := range imageFileExtensions {
		if strings.HasSuffix(clean, ext) {
			return true
		}
	}
	return false
}

func isImageFilePart(urlOrData, filename string) bool {
	trimmed := strings.TrimSpace(urlOrData)
	if hasPrefixFoldASCII(trimmed, "data:image/") {
		return true
	}
	if !hasPrefixFoldASCII(trimmed, "data:") && hasImageExtension(trimmed) {
		return true
	}
	if fn := strings.TrimSpace(filename); fn != "" && hasImageExtension(fn) {
		return true
	}
	return false
}

// sanitizeContentPartsInspect sanitizes content array blocks and optionally returns the parsed
// parts slice plus image_url part indices so image budget enforcement can avoid re-decoding JSON.
func sanitizeContentPartsInspect(raw json.RawMessage, trackImages bool) (json.RawMessage, bool, []map[string]json.RawMessage, []int) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return raw, false, nil, nil
	}
	var parts []map[string]json.RawMessage
	if json.Unmarshal(trimmed, &parts) != nil {
		return raw, false, nil, nil
	}
	changed := false
	var imageIndices []int
	for i, p := range parts {
		if _, hasCC := p["cache_control"]; hasCC {
			delete(p, "cache_control")
			changed = true
		}
		typ := jsonStringValue(p["type"])
		switch typ {
		case "input_text", "output_text":
			p["type"] = json.RawMessage(`"text"`)
			changed = true
		case "image_url":
			if trackImages {
				imageIndices = append(imageIndices, i)
			}
		case "file":
			var fileObj struct {
				Filename string `json:"filename"`
				FileData string `json:"file_data"`
				FileURL  string `json:"file_url"`
			}
			if fRaw, ok := p["file"]; ok {
				_ = json.Unmarshal(fRaw, &fileObj)
			}
			docURL := strings.TrimSpace(fileObj.FileData)
			if docURL == "" {
				docURL = strings.TrimSpace(fileObj.FileURL)
			}
			if docURL == "" {
				var topData, topURL string
				_ = json.Unmarshal(p["file_data"], &topData)
				_ = json.Unmarshal(p["file_url"], &topURL)
				docURL = strings.TrimSpace(topData)
				if docURL == "" {
					docURL = strings.TrimSpace(topURL)
				}
			}
			if docURL != "" {
				docURL = normalizeFilePartDataURL(docURL, fileObj.Filename)
				if isImageFilePart(docURL, fileObj.Filename) {
					p["type"] = json.RawMessage(`"image_url"`)
					p["image_url"], _ = marshalNoEscape(map[string]string{"url": docURL})
					if trackImages {
						imageIndices = append(imageIndices, i)
					}
				} else {
					p["type"] = json.RawMessage(`"document_url"`)
					p["document_url"], _ = marshalNoEscape(docURL)
					if name := strings.TrimSpace(fileObj.Filename); name != "" {
						p["document_name"], _ = marshalNoEscape(name)
					}
				}
				delete(p, "file")
				delete(p, "file_data")
				delete(p, "file_url")
				changed = true
			} else {
				// Mistral rejects type:"file" with 422; downgrade empty file parts to a text placeholder.
				placeholder := "[File]"
				if name := strings.TrimSpace(fileObj.Filename); name != "" {
					placeholder = "[File: " + name + "]"
				}
				p["type"] = json.RawMessage(`"text"`)
				p["text"], _ = marshalNoEscape(placeholder)
				delete(p, "file")
				delete(p, "file_data")
				delete(p, "file_url")
				changed = true
			}
		}
	}
	if !changed {
		if trackImages && len(imageIndices) > 0 {
			return raw, false, parts, imageIndices
		}
		return raw, false, nil, nil
	}
	// When trackImages is active and images exist, defer marshaling if caller may still mutate parts;
	// return parts+imageIndices alongside marshaled content only if needed later.
	if trackImages && len(imageIndices) > 0 {
		return raw, true, parts, imageIndices
	}
	out, err := marshalNoEscape(parts)
	if err != nil {
		return raw, false, nil, nil
	}
	return out, true, nil, nil
}

func contentPartsHaveThinkingBlock(parts []json.RawMessage) bool {
	for _, p := range parts {
		var meta struct {
			Type string `json:"type"`
		}
		if json.Unmarshal(p, &meta) == nil && strings.EqualFold(strings.TrimSpace(meta.Type), "thinking") {
			return true
		}
	}
	return false
}

func isEmptyAssistantContent(raw json.RawMessage) bool {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || string(trimmed) == "null" || string(trimmed) == `""` || string(trimmed) == "[]" {
		return true
	}
	var s string
	if json.Unmarshal(trimmed, &s) == nil {
		return strings.TrimSpace(s) == ""
	}
	return false
}

// isCleanSimpleMessageFast checks whether a single serialized JSON message object is already
// strictly Mistral-compliant (only {"role":"system"|"user"|"assistant", "content":"<non-empty-string>"}
// with no extra keys, no non-string content, no tool_calls, no reasoning, no prefix).
// For non-trailing messages, returning true lets transformMessages skip full JSON unmarshal/remarshal.
func isCleanSimpleMessageFast(raw []byte, isLast bool) bool {
	s := bytes.TrimSpace(raw)
	n := len(s)
	if n < 24 || s[0] != '{' || s[n-1] != '}' {
		return false
	}
	i := 1
	seenRole := false
	seenContent := false
	isAssistant := false
	var contentVal []byte

	skipWS := func() {
		for i < n && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n') {
			i++
		}
	}
	scanString := func() (start, end int, ok bool) {
		if i >= n || s[i] != '"' {
			return 0, 0, false
		}
		i++
		start = i
		for i < n {
			c := s[i]
			if c == '\\' {
				i += 2
				continue
			}
			if c == '"' {
				end = i
				i++
				return start, end, true
			}
			i++
		}
		return 0, 0, false
	}

	for {
		skipWS()
		if i < n && s[i] == '}' {
			i++
			break
		}
		ks, ke, ok := scanString()
		if !ok {
			return false
		}
		key := s[ks:ke]
		skipWS()
		if i >= n || s[i] != ':' {
			return false
		}
		i++
		skipWS()
		vs, ve, ok := scanString()
		if !ok {
			// Value is not a JSON string (array, null, object, bool, etc.) -> slow path.
			return false
		}
		val := s[vs:ve]
		if bytes.Equal(key, []byte("role")) {
			if seenRole {
				return false
			}
			seenRole = true
			switch {
			case bytes.Equal(val, []byte("system")), bytes.Equal(val, []byte("user")):
			case bytes.Equal(val, []byte("assistant")):
				isAssistant = true
				if isLast {
					// Trailing assistant message needs prefix:true handling.
					return false
				}
			default:
				return false
			}
		} else if bytes.Equal(key, []byte("content")) {
			if seenContent {
				return false
			}
			seenContent = true
			contentVal = val
		} else {
			// Any other field (name, tool_calls, prefix, reasoning_content, etc.) -> slow path.
			return false
		}
		skipWS()
		if i < n && s[i] == ',' {
			i++
			continue
		}
		if i < n && s[i] == '}' {
			i++
			break
		}
		return false
	}
	if !seenRole || !seenContent {
		return false
	}
	if isAssistant && (len(contentVal) == 0 || isJSONStringWhitespaceOnly(contentVal)) {
		return false
	}
	return i == n
}

func isJSONStringWhitespaceOnly(val []byte) bool {
	for i := 0; i < len(val); {
		c := val[i]
		if c == ' ' || c == '\t' || c == '\r' || c == '\n' {
			i++
			continue
		}
		if c == '\\' && i+1 < len(val) {
			next := val[i+1]
			if next == 'n' || next == 'r' || next == 't' || next == 'f' {
				i += 2
				continue
			}
			if next == 'u' && i+5 < len(val) {
				if code, err := strconv.ParseUint(string(val[i+2:i+6]), 16, 32); err == nil {
					if unicode.IsSpace(rune(code)) {
						i += 6
						continue
					}
				}
			}
			return false
		}
		if c >= 0x80 {
			r, size := utf8.DecodeRune(val[i:])
			if r != utf8.RuneError && unicode.IsSpace(r) {
				i += size
				continue
			}
		}
		return false
	}
	return true
}

func stripThinkingBlocksFromContentArray(raw json.RawMessage) (json.RawMessage, bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' || !bytes.Contains(trimmed, []byte(`"thinking"`)) {
		return raw, false
	}
	var parts []map[string]json.RawMessage
	if json.Unmarshal(trimmed, &parts) != nil {
		return raw, false
	}
	kept := make([]map[string]json.RawMessage, 0, len(parts))
	removed := false
	for _, p := range parts {
		if jsonStringValue(p["type"]) == "thinking" {
			removed = true
			continue
		}
		kept = append(kept, p)
	}
	if !removed {
		return raw, false
	}
	if len(kept) == 0 {
		return json.RawMessage(`""`), true
	}
	if out, err := marshalNoEscape(kept); err == nil {
		return out, true
	}
	return raw, false
}

func transformMessagesForModel(rawMsgs []json.RawMessage, targetModel string, cfg Config) (bool, []json.RawMessage) {
	if len(rawMsgs) == 0 {
		return false, rawMsgs
	}

	maxImages := maxAllowedImagesForModel(targetModel)
	trackImages := maxImages >= 0

	// Fast classification: skip full JSON unmarshal/remarshal for already-clean plain text messages.
	type msgSlot struct {
		raw              json.RawMessage
		m                map[string]json.RawMessage
		contentParts     []map[string]json.RawMessage
		imagePartIndices []int
		contentDirty     bool
		cleanFast        bool
		passthrough      bool
		modified         bool
	}
	slots := make([]msgSlot, 0, len(rawMsgs))
	anySlow := false
	usedIDs := map[string]bool{}
	idMap := map[string]string{}

	lastIdx := len(rawMsgs) - 1
	for idx, rm := range rawMsgs {
		if isCleanSimpleMessageFast(rm, idx == lastIdx) {
			slots = append(slots, msgSlot{raw: rm, cleanFast: true})
			continue
		}
		var m map[string]json.RawMessage
		if json.Unmarshal(rm, &m) != nil || m == nil {
			anySlow = true
			slots = append(slots, msgSlot{raw: rm, passthrough: true})
			continue
		}
		anySlow = true
		slots = append(slots, msgSlot{raw: rm, m: m})
		if !cfg.NormalizeToolCallIDs {
			continue
		}
		if tcRaw, ok := m["tool_calls"]; ok && len(tcRaw) > 2 {
			var tcList []map[string]json.RawMessage
			if json.Unmarshal(tcRaw, &tcList) == nil {
				for _, tc := range tcList {
					var id string
					_ = json.Unmarshal(tc["id"], &id)
					if validMistralToolID.MatchString(id) {
						usedIDs[id] = true
					}
				}
			}
		}
		if tcidRaw, ok := m["tool_call_id"]; ok && len(tcidRaw) > 2 {
			var tcid string
			if json.Unmarshal(tcidRaw, &tcid) == nil && validMistralToolID.MatchString(tcid) {
				usedIDs[tcid] = true
			}
		}
	}

	if !anySlow {
		return false, rawMsgs
	}

	normalizeID := func(id string, fallbackSeed string) string {
		if !cfg.NormalizeToolCallIDs {
			return id
		}
		if validMistralToolID.MatchString(id) {
			return id
		}
		key := id
		if key == "" {
			key = fallbackSeed
		}
		if mapped, ok := idMap[key]; ok {
			return mapped
		}
		attempt := 0
		candidate := HashMistralToolID(key)
		for usedIDs[candidate] {
			attempt++
			candidate = HashMistralToolID(key + ":" + strconv.Itoa(attempt))
		}
		usedIDs[candidate] = true
		idMap[key] = candidate
		return candidate
	}

	changed := false
	kept := make([]*msgSlot, 0, len(slots))
	totalImages := 0

	for idx := range slots {
		slot := &slots[idx]
		if slot.cleanFast || slot.passthrough {
			kept = append(kept, slot)
			continue
		}
		m := slot.m
		var role string
		_ = json.Unmarshal(m["role"], &role)

		if role == "developer" {
			role = "system"
			m["role"] = json.RawMessage(`"system"`)
			slot.modified = true
			changed = true
		}

		if cRaw, ok := m["content"]; ok {
			cleanC, cChanged, parsedParts, imgIdx := sanitizeContentPartsInspect(cRaw, trackImages)
			if len(imgIdx) > 0 {
				slot.contentParts = parsedParts
				slot.imagePartIndices = imgIdx
				if cChanged {
					slot.contentDirty = true
					slot.modified = true
					changed = true
				}
			} else if cChanged {
				m["content"] = cleanC
				slot.modified = true
				changed = true
			}
		}

		flushDeferredContent := func() {
			if slot.contentDirty && slot.contentParts != nil {
				if enc, err := marshalNoEscape(slot.contentParts); err == nil {
					m["content"] = enc
				}
				slot.contentDirty = false
			}
		}

		switch role {
		case "system":
			if _, hasContent := m["content"]; !hasContent || string(bytes.TrimSpace(m["content"])) == "null" {
				m["content"] = json.RawMessage(`""`)
				slot.modified = true
				changed = true
			}
			for k := range m {
				if k != "role" && k != "content" {
					delete(m, k)
					slot.modified = true
					changed = true
				}
			}
			totalImages += len(slot.imagePartIndices)
			kept = append(kept, slot)

		case "user":
			if _, hasContent := m["content"]; !hasContent || string(bytes.TrimSpace(m["content"])) == "null" {
				m["content"] = json.RawMessage(`""`)
				slot.modified = true
				changed = true
			}
			for k := range m {
				if k != "role" && k != "content" {
					delete(m, k)
					slot.modified = true
					changed = true
				}
			}
			totalImages += len(slot.imagePartIndices)
			kept = append(kept, slot)

		case "assistant":
			flushDeferredContent()
			nonReasoning := isKnownNonReasoningModel(targetModel)
			if nonReasoning {
				if strippedC, sChg := stripThinkingBlocksFromContentArray(m["content"]); sChg {
					m["content"] = strippedC
					slot.contentParts = nil
					slot.imagePartIndices = nil
					slot.modified = true
					changed = true
				}
			}
			hadReasoningField := false
			for _, rf := range messageReasoningFields {
				if _, ok := m[rf]; ok {
					hadReasoningField = true
				}
			}
			if hadReasoningField {
				think := extractMessageReasoning(m)
				for _, rf := range messageReasoningFields {
					delete(m, rf)
				}
				slot.modified = true
				changed = true
				if cfg.ConvertThinkingHistory && !nonReasoning && strings.TrimSpace(think) != "" {
					cTrim := bytes.TrimSpace(m["content"])
					var existingList []json.RawMessage
					var existingStr string
					if len(cTrim) > 0 && cTrim[0] == '[' && json.Unmarshal(cTrim, &existingList) == nil {
						if !contentPartsHaveThinkingBlock(existingList) {
							thinkChunk, _ := marshalNoEscape(map[string]any{
								"type":   "thinking",
								"closed": true,
								"thinking": []map[string]string{
									{"type": "text", "text": think},
								},
							})
							parts := append([]json.RawMessage{thinkChunk}, existingList...)
							m["content"], _ = marshalNoEscape(parts)
							slot.contentParts = nil
							slot.imagePartIndices = nil
						}
					} else {
						thinkChunk, _ := marshalNoEscape(map[string]any{
							"type":   "thinking",
							"closed": true,
							"thinking": []map[string]string{
								{"type": "text", "text": think},
							},
						})
						parts := []json.RawMessage{thinkChunk}
						if json.Unmarshal(cTrim, &existingStr) == nil && existingStr != "" {
							textChunk, _ := marshalNoEscape(map[string]string{"type": "text", "text": existingStr})
							parts = append(parts, textChunk)
						}
						m["content"], _ = marshalNoEscape(parts)
					}
				}
			}

			hasToolCalls := false
			if tcRaw, ok := m["tool_calls"]; ok && string(bytes.TrimSpace(tcRaw)) != "null" {
				var tcList []map[string]json.RawMessage
				if json.Unmarshal(tcRaw, &tcList) == nil {
					if len(tcList) == 0 {
						delete(m, "tool_calls")
						slot.modified = true
						changed = true
					} else {
						hasToolCalls = true
						tcModified := false
						for tcIdx, tc := range tcList {
							var origID string
							_ = json.Unmarshal(tc["id"], &origID)
							normID := normalizeID(origID, "tc_"+strconv.Itoa(idx)+"_"+strconv.Itoa(tcIdx))
							if normID != origID {
								tc["id"], _ = marshalNoEscape(normID)
								tcModified = true
							}
							for k := range tc {
								if k != "id" && k != "type" && k != "function" && k != "index" {
									delete(tc, k)
									tcModified = true
								}
							}
						}
						if tcModified {
							m["tool_calls"], _ = marshalNoEscape(tcList)
							slot.modified = true
							changed = true
						}
					}
				}
			}

			for k := range m {
				if k != "role" && k != "content" && k != "tool_calls" && k != "prefix" {
					delete(m, k)
					slot.modified = true
					changed = true
				}
			}

			if _, hasContent := m["content"]; !hasContent {
				m["content"] = json.RawMessage(`""`)
				slot.modified = true
				changed = true
			}

			if idx < len(slots)-1 && !hasToolCalls && isEmptyAssistantContent(m["content"]) {
				changed = true
				continue
			}

			totalImages += len(slot.imagePartIndices)
			kept = append(kept, slot)

		case "tool":
			var origID string
			_ = json.Unmarshal(m["tool_call_id"], &origID)
			normID := normalizeID(origID, "tool_"+strconv.Itoa(idx))
			if normID != origID {
				m["tool_call_id"], _ = marshalNoEscape(normID)
				slot.modified = true
				changed = true
			}
			if _, hasContent := m["content"]; !hasContent || string(bytes.TrimSpace(m["content"])) == "null" {
				m["content"] = json.RawMessage(`""`)
				slot.modified = true
				changed = true
			}
			for k := range m {
				if k != "role" && k != "content" && k != "tool_call_id" && k != "name" {
					delete(m, k)
					slot.modified = true
					changed = true
				}
			}
			totalImages += len(slot.imagePartIndices)
			kept = append(kept, slot)

		default:
			totalImages += len(slot.imagePartIndices)
			kept = append(kept, slot)
		}
	}

	for i, slot := range kept {
		if slot.passthrough {
			continue
		}
		if slot.cleanFast {
			// A cleanFast assistant message could become the trailing message only if later messages were dropped.
			if i == len(kept)-1 && bytes.Contains(slot.raw, []byte(`"assistant"`)) {
				var m map[string]json.RawMessage
				if json.Unmarshal(slot.raw, &m) == nil && jsonStringValue(m["role"]) == "assistant" {
					m["prefix"] = json.RawMessage(`true`)
					slot.m = m
					slot.cleanFast = false
					slot.modified = true
					changed = true
				}
			}
			continue
		}
		m := slot.m
		var role string
		_ = json.Unmarshal(m["role"], &role)
		if role != "assistant" {
			continue
		}
		isLast := i == len(kept)-1
		if !isLast {
			if _, hasPrefix := m["prefix"]; hasPrefix {
				delete(m, "prefix")
				slot.modified = true
				changed = true
			}
		} else {
			_, hasTC := m["tool_calls"]
			if !hasTC || string(bytes.TrimSpace(m["tool_calls"])) == "null" {
				var pfx bool
				if json.Unmarshal(m["prefix"], &pfx) != nil || !pfx {
					m["prefix"] = json.RawMessage(`true`)
					slot.modified = true
					changed = true
				}
			} else if _, hasPrefix := m["prefix"]; hasPrefix {
				delete(m, "prefix")
				slot.modified = true
				changed = true
			}
		}
	}

	// Apply image budget directly on already-parsed content parts without re-decoding JSON.
	// When totalImages <= maxImages (within quota), this loop is skipped with zero allocations.
	if trackImages && totalImages > maxImages {
		replacementText := droppedImageNotice
		if maxImages == 0 {
			replacementText = nonVisionImageNotice
		}
		replacementTextRaw, _ := marshalNoEscape(replacementText)
		keptImages := 0
		for i := len(kept) - 1; i >= 0; i-- {
			slot := kept[i]
			if len(slot.imagePartIndices) == 0 {
				continue
			}
			for j := len(slot.imagePartIndices) - 1; j >= 0; j-- {
				if keptImages < maxImages {
					keptImages++
					continue
				}
				pIdx := slot.imagePartIndices[j]
				slot.contentParts[pIdx] = map[string]json.RawMessage{
					"type": json.RawMessage(`"text"`),
					"text": replacementTextRaw,
				}
				slot.contentDirty = true
				slot.modified = true
				changed = true
			}
		}
	}

	if !changed {
		return false, rawMsgs
	}
	res := make([]json.RawMessage, 0, len(kept))
	for _, slot := range kept {
		if !slot.modified {
			res = append(res, slot.raw)
			continue
		}
		if slot.contentDirty && slot.contentParts != nil {
			if enc, err := marshalNoEscape(slot.contentParts); err == nil {
				slot.m["content"] = enc
			}
			slot.contentDirty = false
		}
		if b, err := marshalNoEscape(slot.m); err == nil {
			res = append(res, b)
		}
	}
	return true, res
}

var geminiSchemaTypes = map[string]string{
	"OBJECT":  "object",
	"STRING":  "string",
	"NUMBER":  "number",
	"INTEGER": "integer",
	"BOOLEAN": "boolean",
	"ARRAY":   "array",
	"NULL":    "null",
}

func normalizeSchemaMapEntries(m map[string]any) bool {
	changed := false
	for pk, pv := range m {
		if nv, chg := normalizeSchemaNode(pv); chg {
			m[pk] = nv
			changed = true
		}
	}
	return changed
}

func normalizeSchemaList(list []any) bool {
	changed := false
	for i, item := range list {
		if nv, chg := normalizeSchemaNode(item); chg {
			list[i] = nv
			changed = true
		}
	}
	return changed
}

// normalizeSchemaNode normalizes only genuine JSON Schema nodes (type casing & OpenAPI nullable),
// avoiding data keywords like enum, const, default, and examples so literal user values are never mutated.
func normalizeSchemaNode(v any) (any, bool) {
	node, ok := v.(map[string]any)
	if !ok || node == nil {
		return v, false
	}
	changed := false
	if rawType, ok := node["type"].(string); ok {
		if mapped, isUpper := geminiSchemaTypes[strings.ToUpper(strings.TrimSpace(rawType))]; isUpper && mapped != rawType {
			node["type"] = mapped
			changed = true
		}
	} else if typeArr, ok := node["type"].([]any); ok {
		for i, elem := range typeArr {
			if es, isStr := elem.(string); isStr {
				if mapped, isUpper := geminiSchemaTypes[strings.ToUpper(strings.TrimSpace(es))]; isUpper && mapped != es {
					typeArr[i] = mapped
					changed = true
				}
			}
		}
	}
	if nullable, ok := node["nullable"].(bool); ok {
		delete(node, "nullable")
		changed = true
		if nullable {
			if tStr, isStr := node["type"].(string); isStr && tStr != "null" {
				node["type"] = []any{tStr, "null"}
			}
		}
	}
	for k, child := range node {
		switch k {
		case "properties", "patternProperties", "$defs", "definitions", "dependentSchemas":
			if subMap, isMap := child.(map[string]any); isMap {
				if normalizeSchemaMapEntries(subMap) {
					changed = true
				}
			}
		case "dependencies":
			if deps, isMap := child.(map[string]any); isMap {
				for dk, dv := range deps {
					if _, isSubSchema := dv.(map[string]any); isSubSchema {
						if nv, chg := normalizeSchemaNode(dv); chg {
							deps[dk] = nv
							changed = true
						}
					}
				}
			}
		case "anyOf", "oneOf", "allOf", "prefixItems":
			if list, isList := child.([]any); isList {
				if normalizeSchemaList(list) {
					changed = true
				}
			}
		case "items":
			switch c := child.(type) {
			case map[string]any:
				if nv, chg := normalizeSchemaNode(c); chg {
					node[k] = nv
					changed = true
				}
			case []any:
				if normalizeSchemaList(c) {
					changed = true
				}
			}
		case "additionalProperties", "additionalItems", "contains", "not", "if", "then", "else",
			"propertyNames", "unevaluatedProperties", "unevaluatedItems", "contentSchema":
			if subObj, isObj := child.(map[string]any); isObj {
				if nv, chg := normalizeSchemaNode(subObj); chg {
					node[k] = nv
					changed = true
				}
			}
		}
	}
	return node, changed
}

func normalizeToolParametersSchema(raw json.RawMessage) (json.RawMessage, bool) {
	if len(raw) == 0 {
		return raw, false
	}
	// Fast pre-check: skip decoding clean lowercase schemas that have no uppercase Gemini types or "nullable".
	if !bytes.Contains(raw, []byte(`"nullable"`)) &&
		!bytes.Contains(raw, []byte(`"OBJECT"`)) &&
		!bytes.Contains(raw, []byte(`"STRING"`)) &&
		!bytes.Contains(raw, []byte(`"NUMBER"`)) &&
		!bytes.Contains(raw, []byte(`"INTEGER"`)) &&
		!bytes.Contains(raw, []byte(`"BOOLEAN"`)) &&
		!bytes.Contains(raw, []byte(`"ARRAY"`)) &&
		!bytes.Contains(raw, []byte(`"NULL"`)) {
		// Still handle mixed-case Gemini types if any uppercase letter appears after "type".
		hasTypeUpper := false
		for i := bytes.Index(raw, []byte(`"type"`)); i >= 0; {
			rest := raw[i+6:]
			j := skipJSONSpace(rest, 0)
			if j < len(rest) && rest[j] == ':' {
				j = skipJSONSpace(rest, j+1)
				for k := j; k < len(rest) && k < j+40; k++ {
					c := rest[k]
					if c == '}' || c == ',' {
						break
					}
					if c >= 'A' && c <= 'Z' {
						hasTypeUpper = true
						break
					}
				}
			}
			if hasTypeUpper {
				break
			}
			next := bytes.Index(rest, []byte(`"type"`))
			if next < 0 {
				break
			}
			i += 6 + next
		}
		if !hasTypeUpper {
			return raw, false
		}
	}
	dec := json.NewDecoder(bytes.NewReader(raw))
	dec.UseNumber()
	var parsed any
	if err := dec.Decode(&parsed); err != nil {
		return raw, false
	}
	normalized, changed := normalizeSchemaNode(parsed)
	if !changed {
		return raw, false
	}
	out, err := marshalNoEscape(normalized)
	if err != nil {
		return raw, false
	}
	return out, true
}

// extractTypedContentParts extracts plain text and thinking text from Mistral's polymorphic content array.
func extractTypedContentParts(raw json.RawMessage) (text string, think string, hasThinking bool, isArray bool) {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || trimmed[0] != '[' {
		return "", "", false, false
	}
	var parts []struct {
		Type     string          `json:"type"`
		Text     string          `json:"text"`
		Thinking json.RawMessage `json:"thinking"`
	}
	if err := json.Unmarshal(trimmed, &parts); err != nil {
		return "", "", false, false
	}
	var tb, kb strings.Builder
	for _, p := range parts {
		switch p.Type {
		case "text":
			tb.WriteString(p.Text)
		case "thinking":
			hasThinking = true
			var s string
			if json.Unmarshal(p.Thinking, &s) == nil {
				kb.WriteString(s)
				continue
			}
			var inner []struct {
				Text string `json:"text"`
			}
			if json.Unmarshal(p.Thinking, &inner) == nil {
				for _, in := range inner {
					kb.WriteString(in.Text)
				}
			}
		default:
			// Preserve multimodal/unknown blocks (e.g. image_url, audio, refusal) untouched.
			return "", "", false, false
		}
	}
	return tb.String(), kb.String(), hasThinking, true
}

func hasNonEmptyToolCalls(m map[string]json.RawMessage) bool {
	raw, ok := m["tool_calls"]
	if !ok {
		return false
	}
	trimmed := bytes.TrimSpace(raw)
	return len(trimmed) > 0 && !bytes.Equal(trimmed, []byte("null")) && !bytes.Equal(trimmed, []byte("[]"))
}

func skipJSONSpace(b []byte, i int) int {
	for i < len(b) && (b[i] == ' ' || b[i] == '\t' || b[i] == '\n' || b[i] == '\r') {
		i++
	}
	return i
}

// mayNeedMistralResponseChange performs a zero-allocation byte scan so normal
// string-content chunks can skip JSON decoding altogether.
func mayNeedMistralResponseChange(body []byte) bool {
	if bytes.Contains(body, []byte(`"model_length"`)) || bytes.Contains(body, []byte(`"response_error"`)) {
		return true
	}
	key := []byte(`"content"`)
	rest := body
	for {
		i := bytes.Index(rest, key)
		if i < 0 {
			return false
		}
		rest = rest[i+len(key):]
		j := skipJSONSpace(rest, 0)
		if j < len(rest) && rest[j] == ':' {
			j = skipJSONSpace(rest, j+1)
			if j < len(rest) && rest[j] == '[' {
				return true
			}
		}
	}
}

func flattenMsgOrDelta(m map[string]json.RawMessage, isWholeMessage, allowTextOnlyFlatten bool) bool {
	if m == nil {
		return false
	}
	text, think, hasThinking, isArr := extractTypedContentParts(m["content"])
	if !isArr || (!hasThinking && !allowTextOnlyFlatten) {
		return false
	}
	switch {
	case text != "":
		m["content"], _ = marshalNoEscape(text)
	case !isWholeMessage:
		delete(m, "content")
	case hasNonEmptyToolCalls(m):
		m["content"] = json.RawMessage("null")
	default:
		m["content"] = json.RawMessage(`""`)
	}
	if think != "" {
		var existing string
		_ = json.Unmarshal(m["reasoning_content"], &existing)
		m["reasoning_content"], _ = marshalNoEscape(existing + think)
	}
	return true
}

func transformSingleJSONResponse(raw []byte, allowTextOnlyFlatten bool, prechecked bool) ([]byte, bool) {
	if !prechecked && !mayNeedMistralResponseChange(raw) {
		return raw, false
	}
	var obj map[string]json.RawMessage
	if err := json.Unmarshal(raw, &obj); err != nil || obj == nil {
		return raw, false
	}
	var choices []map[string]json.RawMessage
	if err := json.Unmarshal(obj["choices"], &choices); err != nil || len(choices) == 0 {
		return raw, false
	}
	changed := false
	for _, c := range choices {
		var fr string
		if json.Unmarshal(c["finish_reason"], &fr) == nil && fr == "model_length" {
			c["finish_reason"] = json.RawMessage(`"length"`)
			changed = true
		}
		if _, hasRespErr := c["response_error"]; hasRespErr {
			delete(c, "response_error")
			changed = true
		}
		if msgRaw, ok := c["message"]; ok && string(bytes.TrimSpace(msgRaw)) != "null" {
			var msg map[string]json.RawMessage
			if json.Unmarshal(msgRaw, &msg) == nil && flattenMsgOrDelta(msg, true, allowTextOnlyFlatten) {
				c["message"], _ = marshalNoEscape(msg)
				changed = true
			}
		}
		if deltaRaw, ok := c["delta"]; ok && string(bytes.TrimSpace(deltaRaw)) != "null" {
			var delta map[string]json.RawMessage
			if json.Unmarshal(deltaRaw, &delta) == nil && flattenMsgOrDelta(delta, false, allowTextOnlyFlatten) {
				c["delta"], _ = marshalNoEscape(delta)
				changed = true
			}
		}
	}
	if !changed {
		return raw, false
	}
	obj["choices"], _ = marshalNoEscape(choices)
	out, err := marshalNoEscape(obj)
	if err != nil {
		return raw, false
	}
	return out, true
}

func transformMistralResponseWithScope(body []byte, scope responseNormalizationScope) ([]byte, bool) {
	if scope == responseScopeNone {
		return body, false
	}
	return transformMistralResponseCore(body, scope == responseScopeFullMistral)
}

// TransformMistralResponse converts Mistral streaming SSE chunks or non-streaming JSON responses
// with typed thinking content arrays into standard OpenAI reasoning_content + string content.
func TransformMistralResponse(body []byte) ([]byte, bool) {
	return transformMistralResponseCore(body, true)
}

// TransformMistralResponseScoped behaves like TransformMistralResponse, except text-only
// content chunk lists (without any thinking chunk) are flattened only when allowTextOnlyFlatten is true.
func TransformMistralResponseScoped(body []byte, allowTextOnlyFlatten bool) ([]byte, bool) {
	return transformMistralResponseCore(body, allowTextOnlyFlatten)
}

func transformMistralResponseCore(body []byte, allowTextOnlyFlatten bool) ([]byte, bool) {
	if len(body) == 0 || !mayNeedMistralResponseChange(body) {
		return body, false
	}

	trimmed := bytes.TrimSpace(body)
	if len(trimmed) > 0 && trimmed[0] == '{' {
		return transformSingleJSONResponse(body, allowTextOnlyFlatten, true)
	}

	// Zero-allocation line scan over SSE chunks; allocate output buffer only if a line actually changes.
	var out bytes.Buffer
	anyChanged := false
	copiedUpTo := 0
	pos := 0
	for pos <= len(body) {
		nl := bytes.IndexByte(body[pos:], '\n')
		lineEnd := len(body)
		nextPos := len(body) + 1
		if nl >= 0 {
			lineEnd = pos + nl
			nextPos = lineEnd + 1
		}
		line := body[pos:lineEnd]
		cr := len(line) > 0 && line[len(line)-1] == '\r'
		clean := line
		if cr {
			clean = line[:len(line)-1]
		}
		trimmedLeft := bytes.TrimLeft(clean, " \t")
		if bytes.HasPrefix(trimmedLeft, []byte("data:")) {
			payload := bytes.TrimSpace(trimmedLeft[len("data:"):])
			if len(payload) > 0 && !bytes.Equal(payload, []byte("[DONE]")) && payload[0] == '{' {
				if newPayload, chg := transformSingleJSONResponse(payload, allowTextOnlyFlatten, false); chg {
					if !anyChanged {
						out.Grow(len(body) + 64)
						anyChanged = true
					}
					out.Write(body[copiedUpTo:pos])
					out.WriteString("data: ")
					out.Write(newPayload)
					if cr {
						out.WriteByte('\r')
					}
					copiedUpTo = lineEnd
				}
			}
		}
		pos = nextPos
	}
	if !anyChanged {
		return body, false
	}
	out.Write(body[copiedUpTo:])
	return out.Bytes(), true
}
