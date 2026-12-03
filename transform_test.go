package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"testing"
)

func TestTransformMistralChatRequest_PureWireFormat(t *testing.T) {
	cfg := DefaultConfig()
	raw := []byte(`{
		"model": "mistral-large-4",
		"store": false,
		"seed": 12345,
		"user": "user_99",
		"verbosity": "medium",
		"reasoning_effort": "medium",
		"prompt_mode": "reasoning",
		"stream_options": {"include_usage": true, "include_obfuscation": true},
		"messages": [
			{"role": "developer", "content": "You are a helpful assistant.", "name": "dev"},
			{"role": "user", "name": "alice", "content": [{"type": "text", "text": "What is 1+1?", "cache_control": {"type": "ephemeral"}}]},
			{
				"role": "assistant",
				"content": "",
				"reasoning_content": "Let me call the calc tool.",
				"prefix": true,
				"tool_calls": [
					{
						"id": "call_abc_123456_long_id",
						"type": "function",
						"function": {"name": "calc", "arguments": "{\"expr\":\"1+1\"}"},
						"extra_content": {"google": {"thought_signature": "sig"}}
					}
				]
			},
			{"role": "tool", "tool_call_id": "call_abc_123456_long_id", "name": "calc", "content": "2"},
			{"role": "assistant", "content": "The answer is "}
		],
		"tools": [
			{
				"type": "function",
				"cache_control": {"type": "ephemeral"},
				"function": {
					"name": "calc",
					"description": "calculator",
					"parameters": {"type": "OBJECT", "properties": {"expr": {"type": "STRING", "nullable": true}}},
					"strict": false,
					"extra_field": 1
				}
			},
			{
				"type": "web_search_preview"
			}
		]
	}`)

	out, changed := TransformMistralChatRequest(raw, "", cfg)
	if !changed {
		t.Fatal("expected request to be changed")
	}

	var m map[string]any
	if err := json.Unmarshal(out, &m); err != nil {
		t.Fatalf("unmarshal output: %v", err)
	}

	for _, forbidden := range []string{"store", "seed", "user", "verbosity", "prompt_mode"} {
		if _, exists := m[forbidden]; exists {
			t.Fatalf("forbidden field %q still exists in output: %s", forbidden, out)
		}
	}
	if m["random_seed"] != float64(12345) {
		t.Fatalf("random_seed = %v, want 12345", m["random_seed"])
	}
	// reasoning_effort MUST remain untouched ("medium")!
	if m["reasoning_effort"] != "medium" {
		t.Fatalf("reasoning_effort = %v, want untouched 'medium'", m["reasoning_effort"])
	}

	// Verify Gemini uppercase schema normalization
	fnParams := m["tools"].([]any)[0].(map[string]any)["function"].(map[string]any)["parameters"].(map[string]any)
	if fnParams["type"] != "object" {
		t.Fatalf("parameters.type = %v, want object", fnParams["type"])
	}

	msgs := m["messages"].([]any)
	if len(msgs) != 5 {
		t.Fatalf("messages len = %d, want 5", len(msgs))
	}
	if msgs[0].(map[string]any)["role"] != "system" {
		t.Fatalf("msg0 role = %v, want system", msgs[0].(map[string]any)["role"])
	}
	msg2 := msgs[2].(map[string]any)
	if _, hasRC := msg2["reasoning_content"]; hasRC {
		t.Fatal("msg2 still has reasoning_content")
	}
	tcID := msg2["tool_calls"].([]any)[0].(map[string]any)["id"].(string)
	if !validMistralToolID.MatchString(tcID) {
		t.Fatalf("tool_call id = %q, want 9-char alphanumeric", tcID)
	}
	if msgs[3].(map[string]any)["tool_call_id"] != tcID {
		t.Fatal("tool_call_id mismatch")
	}
	if msgs[4].(map[string]any)["prefix"] != true {
		t.Fatal("trailing assistant missing prefix: true")
	}
}

func TestTransformMistralChatRequest_UnsupportedReasoningEffortUsesUpstreamDefault(t *testing.T) {
	tests := []struct {
		name          string
		model         string
		envelopeModel string
		effort        string
		wantPresent   bool
	}{
		{name: "DeepSeek medium falls back to model default", model: "deepseek-v4-1-flash-1017", effort: "medium", wantPresent: false},
		{name: "DeepSeek auto also falls back instead of sending invalid wire value", model: "deepseek-v4.1-flash", effort: "auto", wantPresent: false},
		{name: "DeepSeek supported high stays untouched", model: "deepseek-v4-1-flash-1017", effort: "high", wantPresent: true},
		{name: "DeepSeek supported xhigh stays untouched", model: "deepseek-v4-1-flash-1017", effort: "xhigh", wantPresent: true},
		{name: "GLM 5.3 supported max stays untouched", model: "zai-glm-5-3", effort: "max", wantPresent: true},
		{name: "GLM 5.3 supported low stays untouched", model: "glm-5.3", effort: "low", wantPresent: true},
		{name: "GLM 5.3 none is unsupported and falls back", model: "zai-glm-5-3", effort: "none", wantPresent: false},
		{name: "GLM 5.3 medium is unsupported and falls back", model: "glm-5.3-flash", effort: "medium", wantPresent: false},
		{name: "GLM 5.3 Flash supported low stays untouched", model: "zai-glm-5-3-flash", effort: "low", wantPresent: true},
		{name: "GLM 5.3 Flash supported max stays untouched", model: "zai-glm-5-3-flash", effort: "max", wantPresent: true},
		{name: "GLM 5.3 Flash none is unsupported and falls back", model: "zai-glm-5-3-flash", effort: "none", wantPresent: false},
		{name: "GLM 5.2 zai-id supported none stays untouched", model: "zai-glm-5-2", effort: "none", wantPresent: true},
		{name: "GLM 5.2 zai-id supported high stays untouched", model: "zai-glm-5-2", effort: "high", wantPresent: true},
		{name: "GLM 5.2 zai-id supported max stays untouched", model: "zai-glm-5-2", effort: "max", wantPresent: true},
		{name: "GLM 5.2 zai-id low is now supported and kept", model: "zai-glm-5-2", effort: "low", wantPresent: true},
		{name: "GLM 5.2 zai-id medium is now supported and kept", model: "zai-glm-5-2", effort: "medium", wantPresent: true},
		{name: "GLM 5.2 alias-id supported none stays untouched", model: "glm-5-2", effort: "none", wantPresent: true},
		{name: "GLM 5.2 alias-id low is now supported and kept", model: "glm-5-2", effort: "low", wantPresent: true},
		{name: "GLM 5.2 dot-alias supported high stays untouched", model: "glm-5.2", effort: "high", wantPresent: true},
		{name: "GLM latest alias supported low stays untouched", model: "zai-glm-latest", effort: "low", wantPresent: true},
		{name: "GLM latest alias none is unsupported and falls back", model: "zai-glm-latest", effort: "none", wantPresent: false},
		{name: "GLM 5 alias supported high stays untouched", model: "zai-glm-5", effort: "high", wantPresent: true},
		{name: "Mistral Large 4 supported medium stays untouched", model: "mistral-large-4", effort: "medium", wantPresent: true},
		{name: "Mistral Large latest maps to Large 4 and keeps medium", model: "mistral-large-latest", effort: "medium", wantPresent: true},
		{name: "Legacy Mistral Large 2512 drops any effort", model: "mistral-large-2512", effort: "high", wantPresent: false},
		{name: "Legacy Mistral Large 2411 drops any effort", model: "mistral-large-2411", effort: "low", wantPresent: false},
		{name: "Mistral Small 4 supported high stays untouched", model: "mistral-small-2603", effort: "high", wantPresent: true},
		{name: "Mistral Medium 3.5 unsupported medium falls back", model: "mistral-medium-3-5", effort: "medium", wantPresent: false},
		{name: "unknown model capabilities stay untouched", model: "future-model", effort: "medium", wantPresent: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw, err := json.Marshal(map[string]any{
				"model": tt.model, "reasoning_effort": tt.effort,
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			})
			if err != nil {
				t.Fatal(err)
			}
			wireCfg := DefaultConfig()
			wireCfg.EmulateVibeClient = false
			wireCfg.ExtraBody = nil
			out, changed := TransformMistralChatRequest(raw, tt.envelopeModel, wireCfg)
			var got map[string]any
			if err := json.Unmarshal(out, &got); err != nil {
				t.Fatalf("unmarshal output: %v", err)
			}
			value, present := got["reasoning_effort"]
			if present != tt.wantPresent {
				t.Fatalf("reasoning_effort presence = %v (value %v), want %v; output: %s", present, value, tt.wantPresent, out)
			}
			if present && value != tt.effort {
				t.Fatalf("reasoning_effort = %v, want untouched %q", value, tt.effort)
			}
			if changed == tt.wantPresent {
				t.Fatalf("changed = %v, want %v", changed, !tt.wantPresent)
			}
		})
	}
}

func TestTransformMistralChatRequest_AliasFallsBackToEnvelopeModel(t *testing.T) {
	tests := []struct {
		name          string
		bodyModel     string
		envelopeModel string
		effort        string
		wantPresent   bool
	}{
		{name: "custom alias + GLM 5.3 upstream: none should drop", bodyModel: "my-custom-glm", envelopeModel: "zai-glm-5-3", effort: "none", wantPresent: false},
		{name: "custom alias + GLM 5.3 upstream: low should keep", bodyModel: "my-custom-glm", envelopeModel: "zai-glm-5-3", effort: "low", wantPresent: true},
		{name: "custom alias + GLM 5.2 upstream: auto should drop", bodyModel: "vibe-glm", envelopeModel: "zai-glm-5-2", effort: "auto", wantPresent: false},
		{name: "custom alias + GLM 5.2 upstream: none should keep", bodyModel: "vibe-glm", envelopeModel: "zai-glm-5-2", effort: "none", wantPresent: true},
		{name: "custom alias + DeepSeek upstream: medium should drop", bodyModel: "ds-flash", envelopeModel: "deepseek-v4-1-flash-1017", effort: "medium", wantPresent: false},
		{name: "custom alias + DeepSeek upstream: xhigh should keep", bodyModel: "ds-flash", envelopeModel: "deepseek-v4-1-flash-1017", effort: "xhigh", wantPresent: true},
		{name: "custom alias + legacy Mistral Large 2512: any effort should drop", bodyModel: "big-model", envelopeModel: "mistral-large-2512", effort: "high", wantPresent: false},
		{name: "body model matches pattern: envelope model ignored", bodyModel: "zai-glm-5-3", envelopeModel: "some-other-model", effort: "none", wantPresent: false},
		{name: "both models unknown: pass-through", bodyModel: "custom-a", envelopeModel: "custom-b", effort: "medium", wantPresent: true},
		{name: "empty envelope model: body model only", bodyModel: "zai-glm-5-3", envelopeModel: "", effort: "none", wantPresent: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw, err := json.Marshal(map[string]any{
				"model": tt.bodyModel, "reasoning_effort": tt.effort,
				"messages": []any{map[string]any{"role": "user", "content": "hi"}},
			})
			if err != nil {
				t.Fatal(err)
			}
			out, changed := TransformMistralChatRequest(raw, tt.envelopeModel, DefaultConfig())
			var got map[string]any
			if err := json.Unmarshal(out, &got); err != nil {
				t.Fatalf("unmarshal output: %v", err)
			}
			value, present := got["reasoning_effort"]
			if present != tt.wantPresent {
				t.Fatalf("reasoning_effort presence = %v (value %v), want %v; output: %s", present, value, tt.wantPresent, out)
			}
			if present && value != tt.effort {
				t.Fatalf("reasoning_effort = %v, want untouched %q", value, tt.effort)
			}
			_ = changed
		})
	}
}

func TestTransformMistralResponse_StreamAndNonStream(t *testing.T) {
	nonStream := []byte(`{
		"id": "cmpl-1",
		"object": "chat.completion",
		"choices": [{
			"index": 0,
			"finish_reason": "model_length",
			"message": {
				"role": "assistant",
				"content": [
					{"type": "thinking", "thinking": [{"type": "text", "text": "Step 1. "}, {"type": "text", "text": "Step 2."}], "closed": true},
					{"type": "text", "text": "Final answer."}
				]
			}
		}]
	}`)
	out, chg := TransformMistralResponse(nonStream)
	if !chg {
		t.Fatal("expected non-stream response to change")
	}
	var parsed map[string]any
	_ = json.Unmarshal(out, &parsed)
	choice := parsed["choices"].([]any)[0].(map[string]any)
	if choice["finish_reason"] != "length" {
		t.Fatalf("finish_reason = %v, want length", choice["finish_reason"])
	}
	msg := choice["message"].(map[string]any)
	if msg["content"] != "Final answer." || msg["reasoning_content"] != "Step 1. Step 2." {
		t.Fatalf("unexpected message: %#v", msg)
	}

	sseThinkOnly := []byte("data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"thinking chunk\"}]}]},\"finish_reason\":null}]}\n\n")
	outSSE, chgSSE := TransformMistralResponse(sseThinkOnly)
	if !chgSSE || !bytes.HasPrefix(outSSE, []byte("data: ")) {
		t.Fatalf("unexpected SSE output: %s", outSSE)
	}
}

func TestTransformMistralChatRequest_EnvelopeModelOverridesConflictingAlias(t *testing.T) {
	// Client aliases GLM 5.3 (supports low/high/max, NOT none) as "glm-5.2" (which allows none).
	// Upstream envelope model MUST take priority over client alias.
	raw := []byte(`{"model":"glm-5.2","reasoning_effort":"none","messages":[{"role":"user","content":"hi"}]}`)
	out, changed := TransformMistralChatRequest(raw, "zai-glm-5-3", DefaultConfig())
	if !changed {
		t.Fatal("expected request to be changed")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if _, hasRE := got["reasoning_effort"]; hasRE {
		t.Fatalf("expected none reasoning_effort to be stripped for zai-glm-5-3, got %s", out)
	}
}

func TestStripUnsupportedSourceThinking(t *testing.T) {
	tests := []struct {
		name           string
		sourceFormat   string
		model          string
		requestedModel string
		body           string
		wantChanged    bool
		check          func(t *testing.T, got map[string]any)
	}{
		{
			name:         "responses unsupported medium stripped",
			sourceFormat: "openai-response",
			model:        "zai-glm-5-3",
			body:         `{"model":"glm-5.3","reasoning":{"effort":"medium","summary":"auto"},"input":"hi"}`,
			wantChanged:  true,
			check: func(t *testing.T, got map[string]any) {
				r, _ := got["reasoning"].(map[string]any)
				if _, hasEffort := r["effort"]; hasEffort {
					t.Fatalf("expected reasoning.effort to be stripped: %#v", got)
				}
				if r["summary"] != "auto" {
					t.Fatalf("expected reasoning.summary preserved: %#v", r)
				}
			},
		},
		{
			name:         "responses supported high preserved",
			sourceFormat: "openai-response",
			model:        "zai-glm-5-3",
			body:         `{"model":"glm-5.3","reasoning":{"effort":"high"},"input":"hi"}`,
			wantChanged:  false,
			check: func(t *testing.T, got map[string]any) {
				r, _ := got["reasoning"].(map[string]any)
				if r["effort"] != "high" {
					t.Fatalf("expected reasoning.effort=high preserved: %#v", got)
				}
			},
		},
		{
			name:         "claude budget 8192 maps to unsupported medium and is stripped on glm-5.3",
			sourceFormat: "claude",
			model:        "zai-glm-5-3",
			body:         `{"model":"glm-5.3","thinking":{"type":"enabled","budget_tokens":8192},"messages":[]}`,
			wantChanged:  true,
			check: func(t *testing.T, got map[string]any) {
				if _, has := got["thinking"]; has {
					t.Fatalf("expected thinking stripped: %#v", got)
				}
			},
		},
		{
			name:         "claude disabled maps to none which is unsupported on glm-5.3",
			sourceFormat: "claude",
			model:        "zai-glm-5-3",
			body:         `{"model":"glm-5.3","thinking":{"type":"disabled"},"messages":[]}`,
			wantChanged:  true,
			check: func(t *testing.T, got map[string]any) {
				if _, has := got["thinking"]; has {
					t.Fatalf("expected thinking stripped: %#v", got)
				}
			},
		},
		{
			name:         "claude disabled is preserved on glm-5.2",
			sourceFormat: "claude",
			model:        "zai-glm-5-2",
			body:         `{"model":"glm-5.2","thinking":{"type":"disabled"},"messages":[]}`,
			wantChanged:  false,
			check: func(t *testing.T, got map[string]any) {
				th, _ := got["thinking"].(map[string]any)
				if th["type"] != "disabled" {
					t.Fatalf("expected thinking.type=disabled preserved: %#v", got)
				}
			},
		},
		{
			name:         "gemini unsupported medium thinkingLevel stripped on glm-5.3",
			sourceFormat: "gemini",
			model:        "zai-glm-5-3",
			body:         `{"generationConfig":{"thinkingConfig":{"thinkingLevel":"medium","includeThoughts":true}},"contents":[]}`,
			wantChanged:  true,
			check: func(t *testing.T, got map[string]any) {
				gc, _ := got["generationConfig"].(map[string]any)
				tc, _ := gc["thinkingConfig"].(map[string]any)
				if _, has := tc["thinkingLevel"]; has {
					t.Fatalf("expected thinkingLevel stripped: %#v", got)
				}
				if tc["includeThoughts"] != true {
					t.Fatalf("expected includeThoughts preserved: %#v", tc)
				}
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			out, changed := StripUnsupportedSourceThinking([]byte(tt.body), tt.sourceFormat, tt.model, tt.requestedModel)
			if changed != tt.wantChanged {
				t.Fatalf("changed = %v, want %v; out=%s", changed, tt.wantChanged, out)
			}
			var got map[string]any
			if err := json.Unmarshal(out, &got); err != nil {
				t.Fatalf("unmarshal: %v", err)
			}
			tt.check(t, got)
		})
	}
}

func TestTransformMistralResponse_PreservesUnknownMultimodalParts(t *testing.T) {
	nonMistral := []byte(`{
		"id": "cmpl-2",
		"object": "chat.completion",
		"choices": [{
			"index": 0,
			"finish_reason": "stop",
			"message": {
				"role": "assistant",
				"content": [
					{"type": "text", "text": "Here is the image:"},
					{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
				]
			}
		}]
	}`)
	out, changed := TransformMistralResponse(nonMistral)
	if changed {
		t.Fatalf("expected non-Mistral multimodal response to stay untouched, got: %s", out)
	}
}

func TestStripUnsupportedSourceThinking_FallsBackToBodyModelWhenArgsEmpty(t *testing.T) {
	body := []byte(`{"model":"zai-glm-5-3","reasoning":{"effort":"medium"},"input":"hi"}`)
	out, changed := StripUnsupportedSourceThinking(body, "openai-response", "", "")
	if !changed {
		t.Fatalf("expected effort stripped using body.model fallback, got unchanged: %s", out)
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	if _, hasR := got["reasoning"]; hasR {
		t.Fatalf("expected reasoning stripped, got: %s", out)
	}
}

func TestTransformMistralChatRequest_CaseInsensitiveSupportedReasoningEffort(t *testing.T) {
	raw := []byte(`{"model":"zai-glm-5-3","reasoning_effort":" High ","messages":[{"role":"user","content":"hi"}]}`)
	out, changed := TransformMistralChatRequest(raw, "zai-glm-5-3", DefaultConfig())
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	if got["reasoning_effort"] != "high" {
		t.Fatalf("expected normalized supported effort 'high', got %v (changed=%v, out=%s)", got["reasoning_effort"], changed, out)
	}
}

func TestTransformMistralChatRequest_DoesNotDuplicateExistingThinkingBlockInContentArray(t *testing.T) {
	raw := []byte(`{
		"model": "zai-glm-5-3",
		"messages": [
			{
				"role": "assistant",
				"reasoning_content": "Step 1.",
				"content": [
					{"type": "thinking", "closed": true, "thinking": [{"type": "text", "text": "Step 1."}]},
					{"type": "text", "text": "Answer"}
				]
			},
			{"role": "user", "content": "Next?"}
		]
	}`)
	out, changed := TransformMistralChatRequest(raw, "zai-glm-5-3", DefaultConfig())
	if !changed {
		t.Fatal("expected request to change (reasoning_content removed)")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	msg0 := got["messages"].([]any)[0].(map[string]any)
	parts := msg0["content"].([]any)
	thinkingCount := 0
	for _, p := range parts {
		if pm, ok := p.(map[string]any); ok && pm["type"] == "thinking" {
			thinkingCount++
		}
	}
	if thinkingCount != 1 {
		t.Fatalf("expected exactly 1 thinking block, got %d: %s", thinkingCount, out)
	}
}

func TestTransformMistralChatRequest_MistralCatalogEffortCoverage(t *testing.T) {
	cases := []struct {
		name       string
		model      string
		effort     string
		wantKept   bool
		wantEffort string
	}{
		// GLM 5.2 now supports none/minimal/low/medium/high/xhigh/max, only rejects auto.
		{"GLM 5.2 low kept", "zai-glm-5-2", "low", true, "low"},
		{"GLM 5.2 medium kept", "glm-5-2", "medium", true, "medium"},
		{"GLM 5.2 xhigh kept", "zai-glm-5-2", "xhigh", true, "xhigh"},
		{"GLM 5.2 auto dropped", "zai-glm-5-2", "auto", false, ""},
		// Mistral Medium 3.5 (dot & dash) & latest & Magistral & Vibe: none / high only.
		{"Mistral Medium 3.5 dot medium dropped", "mistral-medium-3.5", "medium", false, ""},
		{"Mistral Medium 3.5 dot high kept", "mistral-medium-3.5", "high", true, "high"},
		{"Mistral Medium latest low dropped", "mistral-medium-latest", "low", false, ""},
		{"Mistral Medium 2604 none kept", "mistral-medium-2604", "none", true, "none"},
		{"Mistral Small latest medium dropped", "mistral-small-latest", "medium", false, ""},
		{"Magistral Medium latest medium dropped", "magistral-medium-latest", "medium", false, ""},
		{"Magistral Small latest high kept", "magistral-small-latest", "high", true, "high"},
		{"Mistral Vibe CLI fast low dropped", "mistral-vibe-cli-fast", "low", false, ""},
		// Codestral / Ministral / Mistral-Code: reasoning_effort disabled.
		{"Codestral high dropped", "codestral-latest", "high", false, ""},
		{"Ministral 14b medium dropped", "ministral-14b-latest", "medium", false, ""},
		{"Mistral Code none dropped", "mistral-code-latest", "none", false, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			raw := []byte(fmt.Sprintf(`{"model":%q,"reasoning_effort":%q,"messages":[{"role":"user","content":"hi"}]}`, tc.model, tc.effort))
			out, _ := TransformMistralChatRequest(raw, tc.model, DefaultConfig())
			var got map[string]any
			if err := json.Unmarshal(out, &got); err != nil {
				t.Fatal(err)
			}
			val, exists := got["reasoning_effort"]
			if tc.wantKept {
				if !exists || val != tc.wantEffort {
					t.Fatalf("expected reasoning_effort=%q kept, got exists=%v val=%v out=%s", tc.wantEffort, exists, val, out)
				}
			} else if exists {
				t.Fatalf("expected reasoning_effort stripped, got %v out=%s", val, out)
			}
		})
	}
}

func TestTransformMistralChatRequest_SanitizesRealWorld422Hazards(t *testing.T) {
	raw := []byte(`{
		"model": "zai-glm-5-3",
		"max_tokens": 32,
		"max_completion_tokens": null,
		"stream_options": null,
		"response_format": null,
		"parallel_tool_calls": null,
		"tool_choice": null,
		"service_tier": "default",
		"truncation": "auto",
		"background": false,
		"previous_response_id": "resp_123",
		"max_output_tokens": 64,
		"instructions": "be brief",
		"include": ["reasoning.encrypted_content"],
		"conversation": "conv_1",
		"prompt": {"id": "p1"},
		"input": "hi",
		"text": {"format": {"type": "text"}},
		"audio": {"voice": "alloy", "format": "wav"},
		"modalities": ["text"],
		"tools": [{
			"type": "function",
			"function": {
				"name": "ping",
				"description": null,
				"strict": null,
				"parameters": null
			}
		}],
		"messages": [
			{"role": "system", "content": null},
			{"role": "user", "content": [{"type": "input_text", "text": "hello"}]}
		]
	}`)
	out, changed := TransformMistralChatRequest(raw, "zai-glm-5-3", DefaultConfig())
	if !changed {
		t.Fatal("expected request to be sanitized")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	for _, mustDrop := range []string{
		"max_completion_tokens", "stream_options", "response_format",
		"tool_choice", "service_tier", "truncation", "background", "previous_response_id",
		"max_output_tokens", "instructions", "include", "conversation", "prompt", "input", "text",
	} {
		if _, exists := got[mustDrop]; exists {
			t.Fatalf("expected %q removed, out=%s", mustDrop, out)
		}
	}
	// With default EmulateVibeClient=true and non-empty tools, parallel_tool_calls:null is replaced with true.
	if got["parallel_tool_calls"] != true {
		t.Fatalf("expected parallel_tool_calls coerced to true when tools exist under Vibe emulation, out=%s", out)
	}
	// With EmulateVibeClient=false, parallel_tool_calls:null must be dropped completely.
	noEmu := DefaultConfig()
	noEmu.EmulateVibeClient = false
	outNoEmu, _ := TransformMistralChatRequest(raw, "zai-glm-5-3", noEmu)
	var gotNoEmu map[string]any
	_ = json.Unmarshal(outNoEmu, &gotNoEmu)
	if _, exists := gotNoEmu["parallel_tool_calls"]; exists {
		t.Fatalf("expected parallel_tool_calls:null removed when EmulateVibeClient=false, out=%s", outNoEmu)
	}
	if _, hasAudio := got["audio"]; !hasAudio {
		t.Fatalf("expected valid Mistral audio field preserved, out=%s", out)
	}
	if _, hasMod := got["modalities"]; !hasMod {
		t.Fatalf("expected valid Mistral modalities field preserved, out=%s", out)
	}
	tools := got["tools"].([]any)
	fn := tools[0].(map[string]any)["function"].(map[string]any)
	if _, hasDesc := fn["description"]; hasDesc {
		t.Fatalf("expected null description removed: %s", out)
	}
	if _, hasStrict := fn["strict"]; hasStrict {
		t.Fatalf("expected null strict removed: %s", out)
	}
	if _, hasParams := fn["parameters"].(map[string]any); !hasParams {
		t.Fatalf("expected default parameters object synthesized when null/missing: %s", out)
	}
	msgs := got["messages"].([]any)
	if msgs[0].(map[string]any)["content"] != "" {
		t.Fatalf("expected system null content coerced to empty string: %s", out)
	}
	uParts := msgs[1].(map[string]any)["content"].([]any)
	if uParts[0].(map[string]any)["type"] != "text" {
		t.Fatalf("expected input_text normalized to text: %s", out)
	}
}

func TestStripUnsupportedSourceThinking_GeminiSnakeCaseAndClaudeMixedEffort(t *testing.T) {
	// 1. Gemini snake_case generation_config.thinking_config
	gBody := []byte(`{"generation_config":{"thinking_config":{"thinking_level":"medium"}},"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`)
	gOut, gChg := StripUnsupportedSourceThinking(gBody, "gemini", "zai-glm-5-3", "m-glm53")
	if !gChg {
		t.Fatalf("expected snake_case gemini thinking_level stripped: %s", gOut)
	}
	var gMap map[string]any
	_ = json.Unmarshal(gOut, &gMap)
	gc := gMap["generation_config"].(map[string]any)
	if _, ok := gc["thinking_config"]; ok {
		t.Fatalf("expected thinking_config removed: %s", gOut)
	}

	// 2. Claude with supported thinking budget (16000 -> high) but unsupported output_config.effort ("medium")
	cBody := []byte(`{"thinking":{"type":"enabled","budget_tokens":16000},"output_config":{"effort":"medium"},"messages":[{"role":"user","content":"hi"}]}`)
	cOut, cChg := StripUnsupportedSourceThinking(cBody, "claude", "zai-glm-5-3", "m-glm53")
	if !cChg {
		t.Fatalf("expected unsupported output_config.effort stripped while keeping supported thinking: %s", cOut)
	}
	var cMap map[string]any
	_ = json.Unmarshal(cOut, &cMap)
	if _, hasOC := cMap["output_config"]; hasOC {
		t.Fatalf("expected unsupported output_config removed: %s", cOut)
	}
	if _, hasThinking := cMap["thinking"]; !hasThinking {
		t.Fatalf("expected supported thinking preserved: %s", cOut)
	}
}

func TestTransformMistralResponse_PrettyPrintedMultilineJSON(t *testing.T) {
	raw := []byte("{\n  \"id\": \"1\",\n  \"choices\": [\n    {\n      \"index\": 0,\n      \"finish_reason\": \"stop\",\n      \"message\": {\n        \"role\": \"assistant\",\n        \"content\":\n        [\n          {\"type\": \"thinking\", \"thinking\": [{\"type\": \"text\", \"text\": \"step\"}]},\n          {\"type\": \"text\", \"text\": \"done\"}\n        ]\n      }\n    }\n  ]\n}")
	out, chg := TransformMistralResponse(raw)
	if !chg {
		t.Fatalf("expected multiline pretty-printed content array to be transformed")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	msg := got["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	if msg["content"] != "done" || msg["reasoning_content"] != "step" {
		t.Fatalf("unexpected message: %s", out)
	}
}

func TestTransformMistralChatRequest_StructuredOutputSchemaAndFileToDocumentURL(t *testing.T) {
	raw := []byte(`{
		"model": "mistral-large-4",
		"response_format": {
			"type": "json_schema",
			"json_schema": {
				"name": "answer",
				"strict": null,
				"schema": {
					"type": "OBJECT",
					"properties": {
						"ok": {"type": "BOOLEAN"},
						"note": {"type": "STRING", "nullable": true}
					},
					"required": ["ok"]
				}
			}
		},
		"messages": [
			{
				"role": "user",
				"content": [
					{"type": "text", "text": "Read this PDF"},
					{"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64,JVBERi0xLjQK"}},
					{"type": "file", "file": {"file_url": "https://example.com/a.pdf"}}
				]
			}
		]
	}`)
	out, changed := TransformMistralChatRequest(raw, "mistral-large-4", DefaultConfig())
	if !changed {
		t.Fatal("expected request to be changed")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	js := got["response_format"].(map[string]any)["json_schema"].(map[string]any)
	if _, hasStrict := js["strict"]; hasStrict {
		t.Fatalf("expected null strict removed from response_format.json_schema: %s", out)
	}
	schema := js["schema"].(map[string]any)
	if schema["type"] != "object" {
		t.Fatalf("expected uppercase schema.type normalized to 'object', got %v", schema["type"])
	}
	props := schema["properties"].(map[string]any)
	if props["ok"].(map[string]any)["type"] != "boolean" {
		t.Fatalf("expected ok.type='boolean', got %v", props["ok"])
	}
	noteTypes, ok := props["note"].(map[string]any)["type"].([]any)
	if !ok || len(noteTypes) != 2 || noteTypes[0] != "string" || noteTypes[1] != "null" {
		t.Fatalf("expected nullable note normalized to [string null], got %v", props["note"])
	}

	parts := got["messages"].([]any)[0].(map[string]any)["content"].([]any)
	p1 := parts[1].(map[string]any)
	if p1["type"] != "document_url" || p1["document_url"] != "data:application/pdf;base64,JVBERi0xLjQK" || p1["document_name"] != "doc.pdf" {
		t.Fatalf("expected file part converted to document_url with document_name, got %v", p1)
	}
	if _, hasFile := p1["file"]; hasFile {
		t.Fatalf("expected legacy file key removed: %v", p1)
	}
	p2 := parts[2].(map[string]any)
	if p2["type"] != "document_url" || p2["document_url"] != "https://example.com/a.pdf" {
		t.Fatalf("expected file_url part converted to document_url, got %v", p2)
	}
}

func TestTransformMistralChatRequest_ImageInFilePartConvertsToImageURLAndNormalImageUntouched(t *testing.T) {
	raw := []byte(`{
		"model": "mistral-large-4",
		"messages": [
			{
				"role": "user",
				"content": [
					{"type": "text", "text": "Inspect both images"},
					{"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA="}},
					{"type": "file", "file": {"filename": "shot.png", "file_data": "data:image/png;base64,BBB="}},
					{"type": "file", "file": {"filename": "doc.pdf", "file_data": "data:application/pdf;base64,JVBERi0="}}
				]
			}
		]
	}`)
	out, changed := TransformMistralChatRequest(raw, "mistral-large-4", DefaultConfig())
	if !changed {
		t.Fatal("expected request to change")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	parts := got["messages"].([]any)[0].(map[string]any)["content"].([]any)
	// 1. Existing image_url untouched
	p1 := parts[1].(map[string]any)
	if p1["type"] != "image_url" || p1["image_url"].(map[string]any)["url"] != "data:image/png;base64,AAA=" {
		t.Fatalf("existing image_url mutated unexpectedly: %v", p1)
	}
	// 2. image/png wrapped in file part -> image_url (NOT document_url)
	p2 := parts[2].(map[string]any)
	if p2["type"] != "image_url" || p2["image_url"].(map[string]any)["url"] != "data:image/png;base64,BBB=" {
		t.Fatalf("expected image file part converted to image_url, got %v", p2)
	}
	if _, hasDoc := p2["document_url"]; hasDoc {
		t.Fatalf("image must not become document_url: %v", p2)
	}
	// 3. PDF file part -> document_url
	p3 := parts[3].(map[string]any)
	if p3["type"] != "document_url" || p3["document_url"] != "data:application/pdf;base64,JVBERi0=" || p3["document_name"] != "doc.pdf" {
		t.Fatalf("expected pdf file part converted to document_url, got %v", p3)
	}
}

func TestTransformMistralChatRequest_BareBase64InFilePartGetsDataURLPrefix(t *testing.T) {
	raw := []byte(`{
		"model": "mistral-large-4",
		"messages": [{
			"role": "user",
			"content": [
				{"type": "file", "file": {"filename": "document.pdf", "file_data": "JVBERi0xLjQK"}},
				{"type": "file", "file": {"filename": "note.txt", "file_data": "SGVsbG8="}},
				{"type": "file", "file": {"filename": "img.png", "file_data": "iVBORw0KGgo="}}
			]
		}]
	}`)
	out, changed := TransformMistralChatRequest(raw, "mistral-large-4", DefaultConfig())
	if !changed {
		t.Fatal("expected request to change")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	parts := got["messages"].([]any)[0].(map[string]any)["content"].([]any)
	if parts[0].(map[string]any)["document_url"] != "data:application/pdf;base64,JVBERi0xLjQK" {
		t.Fatalf("expected application/pdf data URL prefix, got %v", parts[0])
	}
	if parts[1].(map[string]any)["document_url"] != "data:text/plain;base64,SGVsbG8=" {
		t.Fatalf("expected text/plain data URL prefix, got %v", parts[1])
	}
	p2 := parts[2].(map[string]any)
	if p2["type"] != "image_url" || p2["image_url"].(map[string]any)["url"] != "data:image/png;base64,iVBORw0KGgo=" {
		t.Fatalf("expected bare base64 png converted to image_url with data:image/png prefix, got %v", p2)
	}
}

func TestTransformMistralResponse_ToolCallsThinkingOnlySetsNullContent(t *testing.T) {
	raw := []byte(`{"id":"1","choices":[{"index":0,"finish_reason":"tool_calls","message":{"role":"assistant","tool_calls":[{"id":"call12345","type":"function","function":{"name":"ping","arguments":"{}"}}],"content":[{"type":"thinking","thinking":[{"type":"text","text":"need tool"}],"closed":true}]}}]}`)
	out, chg := TransformMistralResponse(raw)
	if !chg {
		t.Fatal("expected rewrite")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	msg := got["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	val, exists := msg["content"]
	if !exists || val != nil {
		t.Fatalf("expected content: null when thinking-only + tool_calls, got exists=%v val=%#v out=%s", exists, val, out)
	}
	if msg["reasoning_content"] != "need tool" {
		t.Fatalf("reasoning_content = %v, want 'need tool'", msg["reasoning_content"])
	}
}

func TestTransformMistralResponse_StripsResponseErrorAndNoHTMLEscape(t *testing.T) {
	// 1. Plain-string content chunk carrying non-standard Mistral response_error
	plainWithErr := []byte(`data: {"id":"1","choices":[{"index":0,"delta":{"content":"a<b && c>d"},"finish_reason":"stop","response_error":{"format_error":null,"extra_tags":[]}}]}`)
	out, chg := TransformMistralResponse(plainWithErr)
	if !chg {
		t.Fatal("expected response_error to be stripped")
	}
	if bytes.Contains(out, []byte(`"response_error"`)) {
		t.Fatalf("response_error still present: %s", out)
	}
	if !bytes.Contains(out, []byte(`"a<b && c>d"`)) {
		t.Fatalf("HTML chars were unexpectedly escaped in plain chunk: %s", out)
	}
	// 2. HTML characters in both response and request outputs must NOT be escaped to < / > / &
	arrWithHTML := []byte(`{"choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"x<y && y>z"}]},{"type":"text","text":"a<b & c>d"}]}}]}`)
	out2, chg2 := TransformMistralResponse(arrWithHTML)
	if !chg2 {
		t.Fatal("expected rewrite")
	}
	if !bytes.Contains(out2, []byte(`"a<b & c>d"`)) || !bytes.Contains(out2, []byte(`"x<y && y>z"`)) {
		t.Fatalf("HTML chars were unexpectedly escaped in response: %s", out2)
	}
	reqHTML := []byte(`{"model":"mistral-large-4","store":false,"messages":[{"role":"user","content":"a<b & c>d"}]}`)
	outReq, chgReq := TransformMistralChatRequest(reqHTML, "mistral-large-4", DefaultConfig())
	if !chgReq {
		t.Fatal("expected request rewrite")
	}
	if !bytes.Contains(outReq, []byte(`"a<b & c>d"`)) {
		t.Fatalf("HTML chars were unexpectedly escaped in request: %s", outReq)
	}
}

func TestTransformMistralChatRequest_OutputTextEmptyToolsAndDisabledPromptMode(t *testing.T) {
	// 1. output_text -> text, empty tools[] + tool_choice -> dropped, disabled reasoning model drops prompt_mode
	raw := []byte(`{
		"model": "codestral-latest",
		"prompt_mode": "reasoning",
		"tools": [],
		"tool_choice": "auto",
		"messages": [
			{"role": "assistant", "content": [{"type": "output_text", "text": "done"}]},
			{"role": "user", "content": "next"}
		]
	}`)
	out, chg := TransformMistralChatRequest(raw, "codestral-latest", DefaultConfig())
	if !chg {
		t.Fatal("expected request to be sanitized")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	if _, hasPM := got["prompt_mode"]; hasPM {
		t.Fatalf("expected prompt_mode stripped on non-reasoning model codestral-latest: %s", out)
	}
	if _, hasTools := got["tools"]; hasTools {
		t.Fatalf("expected empty tools[] removed: %s", out)
	}
	if _, hasTC := got["tool_choice"]; hasTC {
		t.Fatalf("expected orphaned tool_choice removed when tools is empty: %s", out)
	}
	msg0 := got["messages"].([]any)[0].(map[string]any)
	part0 := msg0["content"].([]any)[0].(map[string]any)
	if part0["type"] != "text" {
		t.Fatalf("expected output_text normalized to text, got %v", part0["type"])
	}

	// 2. Reasoning-capable model without reasoning_effort keeps prompt_mode
	wireCfg := DefaultConfig()
	wireCfg.EmulateVibeClient = false
	wireCfg.ExtraBody = nil
	raw2 := []byte(`{"model":"mistral-large-4","prompt_mode":"reasoning","messages":[{"role":"user","content":"hi"}]}`)
	out2, chg2 := TransformMistralChatRequest(raw2, "mistral-large-4", wireCfg)
	if chg2 {
		t.Fatalf("expected reasoning model without reasoning_effort to preserve prompt_mode, got %s", out2)
	}
}

func TestTransformMistralChatRequest_DropsNullToolsAndServiceTier(t *testing.T) {
	raw := []byte(`{"model":"mistral-large-4","tools":null,"service_tier":null,"messages":[{"role":"user","content":"hi"}]}`)
	out, chg := TransformMistralChatRequest(raw, "mistral-large-4", DefaultConfig())
	if !chg {
		t.Fatal("expected null tools and service_tier to be stripped")
	}
	var got map[string]any
	if err := json.Unmarshal(out, &got); err != nil {
		t.Fatal(err)
	}
	if _, exists := got["tools"]; exists {
		t.Fatalf("tools:null survived: %s", out)
	}
	if _, exists := got["service_tier"]; exists {
		t.Fatalf("service_tier:null survived: %s", out)
	}
}

func TestTransformMistralChatRequest_DefaultExtraBodyMergeAndSessionFallback(t *testing.T) {
	cfg := DefaultConfig()

	// 1. Default injection without explicit sessionId derives a deterministic UUID from conversation root,
	// stable across multi-turn appends.
	turn1 := []byte(`{"model":"mistral-large-4","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Hello world"}]}`)
	turn2 := []byte(`{"model":"mistral-large-4","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Hello world"},{"role":"assistant","content":"Hi!"},{"role":"user","content":"Next question"}]}`)
	otherConv := []byte(`{"model":"mistral-large-4","messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Different task"}]}`)

	out1, chg1 := TransformMistralChatRequest(turn1, "mistral-large-4", cfg)
	out2, chg2 := TransformMistralChatRequest(turn2, "mistral-large-4", cfg)
	outOther, _ := TransformMistralChatRequest(otherConv, "mistral-large-4", cfg)
	if !chg1 || !chg2 {
		t.Fatalf("expected default extra_body applied on both turns: chg1=%v chg2=%v", chg1, chg2)
	}
	var m1, m2, mOther map[string]any
	_ = json.Unmarshal(out1, &m1)
	_ = json.Unmarshal(out2, &m2)
	_ = json.Unmarshal(outOther, &mOther)

	meta1, _ := m1["metadata"].(map[string]any)
	meta2, _ := m2["metadata"].(map[string]any)
	metaOther, _ := mOther["metadata"].(map[string]any)
	if meta1["call_source"] != "vibe_code" {
		t.Fatalf("turn1 missing metadata.call_source=vibe_code: %s", out1)
	}
	if _, hasPCK := m1["prompt_cache_key"]; hasPCK {
		t.Fatalf("plugin must not auto-inject prompt_cache_key (managed by CPA host), got: %s", out1)
	}
	k1, _ := meta1["session_id"].(string)
	k2, _ := meta2["session_id"].(string)
	kOther, _ := metaOther["session_id"].(string)
	if k1 == "" || k1 == "${sessionId}" || len(k1) != 36 {
		t.Fatalf("unexpected fallback metadata.session_id: %q", k1)
	}
	if k1 != k2 {
		t.Fatalf("multi-turn fallback metadata.session_id drifted: %q vs %q", k1, k2)
	}
	if k1 == kOther {
		t.Fatalf("different conversations collided on metadata.session_id: %q", k1)
	}

	// 2a. With EmulateVibeClient=false and default (nil) ExtraBody: NEVER injects call_source or prompt_cache_key,
	//     while still preserving custom metadata keys and pruning empty/null values (Mistral 422 hazard).
	noEmuCfg := DefaultConfig()
	noEmuCfg.EmulateVibeClient = false
	withExisting := []byte(`{
		"model":"mistral-large-4",
		"prompt_cache_key":"client-key-99",
		"metadata":{"user_tag":"keep-me","empty_str":"","null_val":null},
		"messages":[{"role":"user","content":"hi"}]
	}`)
	outExisting, chgExisting := TransformMistralChatRequestWithContext(withExisting, "mistral-large-4", noEmuCfg, RequestContext{SessionID: "host-session-ignored"})
	if !chgExisting {
		t.Fatal("expected empty/null metadata pruning to change body")
	}
	var mExisting map[string]any
	_ = json.Unmarshal(outExisting, &mExisting)
	if mExisting["prompt_cache_key"] != "client-key-99" {
		t.Fatalf("explicit prompt_cache_key was overwritten: %v", mExisting["prompt_cache_key"])
	}
	metaExisting := mExisting["metadata"].(map[string]any)
	if _, hasCallSource := metaExisting["call_source"]; hasCallSource {
		t.Fatalf("did not expect call_source injected when EmulateVibeClient=false and ExtraBody is empty: %#v", metaExisting)
	}
	if metaExisting["user_tag"] != "keep-me" {
		t.Fatalf("custom metadata key was lost: %#v", metaExisting)
	}
	if _, hasEmpty := metaExisting["empty_str"]; hasEmpty {
		t.Fatalf("empty string metadata value was not pruned: %#v", metaExisting)
	}
	if _, hasNull := metaExisting["null_val"]; hasNull {
		t.Fatalf("null metadata value was not pruned: %#v", metaExisting)
	}

	// 2b. With EmulateVibeClient=false and explicit ExtraBody: merges extra_body without overwriting existing keys.
	noEmuExtraCfg := noEmuCfg
	noEmuExtraCfg.ExtraBody = map[string]any{
		"metadata":         map[string]any{"call_source": "custom_tag"},
		"prompt_cache_key": "${sessionId}",
	}
	outExtra, chgExtra := TransformMistralChatRequestWithContext(withExisting, "mistral-large-4", noEmuExtraCfg, RequestContext{SessionID: "host-session-ignored"})
	if !chgExtra {
		t.Fatal("expected explicit extra_body merge + empty-value pruning to change body")
	}
	var mExtra map[string]any
	_ = json.Unmarshal(outExtra, &mExtra)
	if mExtra["prompt_cache_key"] != "client-key-99" {
		t.Fatalf("explicit prompt_cache_key was overwritten by extra_body: %v", mExtra["prompt_cache_key"])
	}
	metaExtra := mExtra["metadata"].(map[string]any)
	if metaExtra["call_source"] != "custom_tag" || metaExtra["user_tag"] != "keep-me" {
		t.Fatalf("unexpected merged metadata with explicit extra_body: %#v", metaExtra)
	}

	// 3. Idempotent when request already satisfies defaults.
	outAgain, chgAgain := TransformMistralChatRequestWithContext(outExtra, "mistral-large-4", noEmuExtraCfg, RequestContext{SessionID: "host-session-ignored"})
	if chgAgain {
		t.Fatalf("expected second pass to be idempotent, got changed=%v out=%s", chgAgain, outAgain)
	}

	// 4. Empty messages + no sessionId MUST omit prompt_cache_key instead of emitting literal "${sessionId}" or "".
	emptyMsgs := []byte(`{"model":"mistral-large-4","messages":[]}`)
	outEmpty, chgEmpty := TransformMistralChatRequest(emptyMsgs, "mistral-large-4", cfg)
	if !chgEmpty {
		t.Fatal("expected metadata.call_source still injected when messages empty")
	}
	var mEmpty map[string]any
	_ = json.Unmarshal(outEmpty, &mEmpty)
	if _, hasPCK := mEmpty["prompt_cache_key"]; hasPCK {
		t.Fatalf("expected prompt_cache_key omitted when sessionId unresolved, got: %s", outEmpty)
	}
	if mEmpty["metadata"].(map[string]any)["call_source"] != "vibe_code" {
		t.Fatalf("expected metadata.call_source=vibe_code, got: %s", outEmpty)
	}
}

func TestExtractSessionIDFromRequest_PriorityAndPrefixStripping(t *testing.T) {
	// 1. Claude metadata.user_id JSON format
	sid := extractSessionIDFromRequest(nil, nil, []byte(`{"metadata":{"user_id":"{\"session_id\":\"claude-json-sess-1\"}"}}`))
	if sid != "claude-json-sess-1" {
		t.Fatalf("got %q, want claude-json-sess-1", sid)
	}
	// 2. Claude metadata.user_id legacy format
	sid = extractSessionIDFromRequest(nil, nil, []byte(`{"metadata":{"user_id":"user_deadbeef_account_1_session_550e8400-e29b-41d4-a716-446655440000"}}`))
	if sid != "550e8400-e29b-41d4-a716-446655440000" {
		t.Fatalf("got %q, want legacy claude uuid", sid)
	}
	// 3. derived_session_id wins over lcp: canonical_session_id, and chained prefixes are stripped.
	sid = extractSessionIDFromRequest(nil, map[string]any{
		"canonical_session_id": "lcp:v1:ephemeral-lcp-hash",
		"derived_session_id":   "derived:ctx:v1:stable-root-42",
	}, nil)
	if sid != "stable-root-42" {
		t.Fatalf("got %q, want stable-root-42", sid)
	}
	// 4. execution_session_id wins over canonical_session_id
	sid = extractSessionIDFromRequest(nil, map[string]any{
		"execution_session_id": "execution:exec-sess-9",
		"canonical_session_id": "claude:other-sess",
	}, nil)
	if sid != "exec-sess-9" {
		t.Fatalf("got %q, want exec-sess-9", sid)
	}
	// 5. Explicit client header preserves user-chosen prefixes verbatim
	sid = extractSessionIDFromRequest(map[string][]string{"X-Session-Id": {"task:build-42"}}, nil, nil)
	if sid != "task:build-42" {
		t.Fatalf("got %q, want task:build-42 verbatim", sid)
	}
}

func TestTransformMistralChatRequest_OfficialVibeEmulation(t *testing.T) {
	cfg := DefaultConfig()

	// 1. User prompt turn -> main_call, full Vibe metadata, Claude metadata.user_id scrubbed, parallel_tool_calls defaulted to true.
	turn1 := []byte(`{
		"model": "mistral-large-4",
		"metadata": {
			"user_id": "{\"device_id\":\"dev1\",\"session_id\":\"claude-sess-1\"}",
			"empty_field": ""
		},
		"tools": [{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{}}}}],
		"messages": [
			{"role":"system","content":"You are a coding assistant."},
			{"role":"user","content":"Inspect main.go"}
		]
	}`)
	out1, chg1 := TransformMistralChatRequestWithContext(turn1, "mistral-large-4", cfg, RequestContext{
		SessionID:       "claude-sess-1",
		ParentSessionID: "root-sess-0",
	})
	if !chg1 {
		t.Fatal("expected Vibe emulation changes on turn1")
	}
	var m1 map[string]any
	if err := json.Unmarshal(out1, &m1); err != nil {
		t.Fatal(err)
	}
	if m1["parallel_tool_calls"] != true {
		t.Fatalf("expected parallel_tool_calls=true when tools present, got %v", m1["parallel_tool_calls"])
	}
	wantSessionUUID := NormalizeToVibeUUID("claude-sess-1")
	wantParentUUID := NormalizeToVibeUUID("root-sess-0")
	if len(wantSessionUUID) != 36 || len(wantParentUUID) != 36 || wantSessionUUID == wantParentUUID {
		t.Fatalf("unexpected Vibe UUID normalization: sess=%q parent=%q", wantSessionUUID, wantParentUUID)
	}
	if _, hasPCK := m1["prompt_cache_key"]; hasPCK {
		t.Fatalf("expected prompt_cache_key left unset for CPA host management, got %v", m1["prompt_cache_key"])
	}
	meta1, _ := m1["metadata"].(map[string]any)
	if _, leaked := meta1["user_id"]; leaked {
		t.Fatalf("leaked Claude metadata.user_id was not scrubbed: %#v", meta1)
	}
	if _, leaked := meta1["empty_field"]; leaked {
		t.Fatalf("empty_field was not scrubbed: %#v", meta1)
	}
	wantStatic := map[string]string{
		"call_source":       "vibe_code",
		"call_type":         "main_call",
		"host_kind":         "local",
		"agent_entrypoint":  "cli",
		"agent_version":     "3.1.5",
		"client_name":       "vibe_rs",
		"client_version":    "3.1.5",
		"version":           "3.1.5",
		"os":                "linux",
		"arch":              "x86_64",
		"os_version":        "24.04",
		"session_id":        wantSessionUUID,
		"parent_session_id": wantParentUUID,
	}
	for k, want := range wantStatic {
		if meta1[k] != want {
			t.Fatalf("metadata.%s = %v, want %q (all=%#v)", k, meta1[k], want, meta1)
		}
	}
	msgID1, _ := meta1["message_id"].(string)
	if len(msgID1) != 36 {
		t.Fatalf("expected 36-char UUID message_id, got %q", msgID1)
	}

	// Idempotent on second pass.
	if outAgain, chgAgain := TransformMistralChatRequestWithContext(out1, "mistral-large-4", cfg, RequestContext{
		SessionID:       "claude-sess-1",
		ParentSessionID: "root-sess-0",
	}); chgAgain {
		t.Fatalf("expected second pass to be idempotent, got: %s", outAgain)
	}

	// 2. Tool-loop follow-up in the same user turn -> secondary_call, SAME message_id, preserves explicit parallel_tool_calls=false.
	toolFollowup := []byte(`{
		"model": "mistral-large-4",
		"parallel_tool_calls": false,
		"tools": [{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{}}}}],
		"messages": [
			{"role":"system","content":"You are a coding assistant."},
			{"role":"user","content":"Inspect main.go"},
			{"role":"assistant","content":"","tool_calls":[{"id":"abc123456","type":"function","function":{"name":"bash","arguments":"{}"}}]},
			{"role":"tool","tool_call_id":"abc123456","content":"ok"}
		]
	}`)
	outTool, _ := TransformMistralChatRequestWithContext(toolFollowup, "mistral-large-4", cfg, RequestContext{SessionID: "claude-sess-1"})
	var mTool map[string]any
	_ = json.Unmarshal(outTool, &mTool)
	if mTool["parallel_tool_calls"] != false {
		t.Fatalf("explicit parallel_tool_calls=false was overwritten: %v", mTool["parallel_tool_calls"])
	}
	metaTool := mTool["metadata"].(map[string]any)
	if metaTool["call_type"] != "secondary_call" {
		t.Fatalf("tool follow-up call_type = %v, want secondary_call", metaTool["call_type"])
	}
	if metaTool["message_id"] != msgID1 {
		t.Fatalf("tool follow-up message_id drifted: %v vs %q", metaTool["message_id"], msgID1)
	}

	// 3. Next user turn -> back to main_call with a NEW message_id, no tools -> no parallel_tool_calls.
	turn2 := []byte(`{
		"model": "mistral-large-4",
		"messages": [
			{"role":"system","content":"You are a coding assistant."},
			{"role":"user","content":"Inspect main.go"},
			{"role":"assistant","content":"Done."},
			{"role":"user","content":"Now run tests"}
		]
	}`)
	outTurn2, _ := TransformMistralChatRequestWithContext(turn2, "mistral-large-4", cfg, RequestContext{SessionID: "claude-sess-1"})
	var mTurn2 map[string]any
	_ = json.Unmarshal(outTurn2, &mTurn2)
	if _, hasPTC := mTurn2["parallel_tool_calls"]; hasPTC {
		t.Fatalf("expected no parallel_tool_calls without tools, got %v", mTurn2["parallel_tool_calls"])
	}
	metaTurn2 := mTurn2["metadata"].(map[string]any)
	if metaTurn2["call_type"] != "main_call" {
		t.Fatalf("next user turn call_type = %v, want main_call", metaTurn2["call_type"])
	}
	if metaTurn2["message_id"] == msgID1 || len(metaTurn2["message_id"].(string)) != 36 {
		t.Fatalf("expected fresh 36-char UUID message_id on turn2, got %v (turn1=%q)", metaTurn2["message_id"], msgID1)
	}
}

func TestNormalizeToVibeUUID_AndFastMessagePathEdgeCases(t *testing.T) {
	// Real UUID preserved & lowercased.
	if got := NormalizeToVibeUUID("550E8400-E29B-41D4-A716-446655440000"); got != "550e8400-e29b-41d4-a716-446655440000" {
		t.Fatalf("real UUID changed: %q", got)
	}
	// 64-hex hash projected to deterministic 36-char UUID.
	hex64 := "bf79a66749caf5b6041fb247a9fae05c657c779212c30ddaddbec554bff4630a"
	u1 := NormalizeToVibeUUID(hex64)
	u2 := NormalizeToVibeUUID(hex64)
	if !canonicalUUIDRe.MatchString(u1) || u1 != u2 {
		t.Fatalf("expected deterministic 36-char UUID for 64-hex, got %q / %q", u1, u2)
	}

	// Fast-path transformMessages edge case:
	// 1) content key before role key on empty assistant -> must still be dropped (not misclassified as cleanFast).
	// 2) clean assistant before a dropped empty trailing/non-trailing assistant -> still preserves prefix/drop semantics.
	cfg := DefaultConfig()
	cfg.EmulateVibeClient = false
	cfg.ExtraBody = nil
	raw := []byte(`{"model":"mistral-large-4","messages":[
		{"role":"system","content":"sys"},
		{"role":"user","content":"u1"},
		{"content":"   ","role":"assistant"},
		{"role":"assistant","content":"real answer"},
		{"role":"user","content":"u2"}
	]}`)
	out, chg := TransformMistralChatRequest(raw, "mistral-large-4", cfg)
	if !chg {
		t.Fatal("expected whitespace-only assistant with content-before-role to be dropped")
	}
	var m map[string]any
	_ = json.Unmarshal(out, &m)
	msgs := m["messages"].([]any)
	if len(msgs) != 4 {
		t.Fatalf("expected 4 messages after dropping whitespace assistant, got %d: %s", len(msgs), out)
	}
	if msgs[2].(map[string]any)["content"] != "real answer" {
		t.Fatalf("unexpected msg[2]: %#v", msgs[2])
	}
}

func TestAudit_NonReasoningThinkingGuard_ImageBudgets_MetadataTypes_AndToolChoice(t *testing.T) {
	// 1. Switching from a reasoning model to a non-reasoning model (codestral-latest, mistral-large-2512, voxtral-small-latest, ministral-8b-2512)
	for _, nonReasonModel := range []string{"codestral-latest", "mistral-large-2512", "voxtral-small-latest", "ministral-8b-2512"} {
		body := []byte(`{
			"model": "` + nonReasonModel + `",
			"reasoning_effort": "low",
			"logprobs": true,
			"top_logprobs": 3,
			"messages": [
				{"role": "user", "content": "1+1?"},
				{
					"role": "assistant",
					"reasoning_content": "Let me calculate 1+1",
					"content": [
						{"type": "thinking", "closed": true, "thinking": [{"type": "text", "text": "prior thinking"}]},
						{"type": "text", "text": "2"}
					]
				},
				{"role": "user", "content": "Next"}
			]
		}`)
		out, chg := TransformMistralChatRequest(body, nonReasonModel, DefaultConfig())
		if !chg {
			t.Fatalf("%s: expected transformation", nonReasonModel)
		}
		if bytes.Contains(out, []byte(`"thinking"`)) || bytes.Contains(out, []byte(`"reasoning_effort"`)) || bytes.Contains(out, []byte(`"logprobs"`)) || bytes.Contains(out, []byte(`"top_logprobs"`)) {
			t.Fatalf("%s: leaked forbidden reasoning/logprobs fields: %s", nonReasonModel, out)
		}
	}

	// 2. Placeholder reasoning "[reasoning unavailable]" from CPA Responses translator must NOT become a fake thinking block
	respPlaceholder := []byte(`{
		"model": "mistral-large-4",
		"messages": [
			{"role": "user", "content": "hi"},
			{"role": "assistant", "content": "hello", "reasoning_content": "[reasoning unavailable]"},
			{"role": "user", "content": "again"}
		]
	}`)
	outPH, _ := TransformMistralChatRequest(respPlaceholder, "mistral-large-4", DefaultConfig())
	if bytes.Contains(outPH, []byte(`"thinking"`)) || bytes.Contains(outPH, []byte(`reasoning unavailable`)) {
		t.Fatalf("expected [reasoning unavailable] placeholder dropped, got: %s", outPH)
	}

	// 3. glm-5-latest restricted effort levels: medium/none stripped, low/high/max preserved
	for _, eff := range []string{"none", "minimal", "medium", "xhigh", "auto"} {
		in := []byte(`{"model":"glm-5-latest","reasoning_effort":"` + eff + `","messages":[{"role":"user","content":"hi"}]}`)
		out, _ := TransformMistralChatRequest(in, "glm-5-latest", DefaultConfig())
		if bytes.Contains(out, []byte(`"reasoning_effort"`)) {
			t.Fatalf("glm-5-latest should strip unsupported effort %q: %s", eff, out)
		}
	}
	for _, eff := range []string{"low", "high", "max"} {
		in := []byte(`{"model":"glm-5-latest","reasoning_effort":"` + eff + `","messages":[{"role":"user","content":"hi"}]}`)
		out, _ := TransformMistralChatRequest(in, "glm-5-latest", DefaultConfig())
		if !bytes.Contains(out, []byte(`"reasoning_effort":"`+eff+`"`)) {
			t.Fatalf("glm-5-latest should keep supported effort %q: %s", eff, out)
		}
	}

	// 4. Image budget enforcement:
	//    a) Text-only model (zai-glm-5-3, glm-5-latest, codestral-latest, voxtral-small-latest): all image_url -> [Image]
	pngData := "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
	imgReq := []byte(`{
		"model": "zai-glm-5-3",
		"messages": [{
			"role": "user",
			"content": [
				{"type": "text", "text": "look"},
				{"type": "image_url", "image_url": {"url": "` + pngData + `"}}
			]
		}]
	}`)
	outNoVis, _ := TransformMistralChatRequest(imgReq, "zai-glm-5-3", DefaultConfig())
	if bytes.Contains(outNoVis, []byte(`"image_url"`)) || !bytes.Contains(outNoVis, []byte(`"[Image]"`)) {
		t.Fatalf("zai-glm-5-3 should replace image_url with [Image]: %s", outNoVis)
	}

	//    a2) GLM 5.4 (zai-glm-5-4, glm-5.4): vision-capable, preserves image_url parts untouched
	for _, m := range []string{"zai-glm-5-4", "glm-5.4"} {
		glm54Req := []byte(`{"model":"` + m + `","messages":[{"role":"user","content":[{"type":"text","text":"describe"},{"type":"image_url","image_url":{"url":"https://example.com/a.png"}}]}]}`)
		outGLM54, _ := TransformMistralChatRequest(glm54Req, m, DefaultConfig())
		if !strings.Contains(string(outGLM54), `"type":"image_url"`) || strings.Contains(string(outGLM54), `[Image]`) {
			t.Fatalf("%s should preserve image_url input, got: %s", m, outGLM54)
		}
	}

	//    b) 8-image capped models (mistral-small-2603, zai-glm-5-3-flash): 10 images -> 2 oldest replaced, 8 newest kept
	var tenParts []string
	for i := 0; i < 10; i++ {
		tenParts = append(tenParts, `{"type":"image_url","image_url":{"url":"data:image/png;base64,IMG`+strconv.Itoa(i)+`"}}`)
	}
	tenImgReq := []byte(`{"model":"mistral-small-2603","messages":[{"role":"user","content":[` + strings.Join(tenParts, ",") + `]}]}`)
	outCap8, _ := TransformMistralChatRequest(tenImgReq, "mistral-small-2603", DefaultConfig())
	if bytes.Count(outCap8, []byte(`"type":"image_url"`)) != 8 {
		t.Fatalf("expected 8 images kept on mistral-small-2603, got %d: %s", bytes.Count(outCap8, []byte(`"type":"image_url"`)), outCap8)
	}
	if bytes.Contains(outCap8, []byte(`IMG0`)) || bytes.Contains(outCap8, []byte(`IMG1`)) || !bytes.Contains(outCap8, []byte(`IMG2`)) || !bytes.Contains(outCap8, []byte(`IMG9`)) {
		t.Fatalf("expected oldest IMG0 & IMG1 replaced and IMG2..IMG9 kept: %s", outCap8)
	}
	outGLMFlash, _ := TransformMistralChatRequest(tenImgReq, "zai-glm-5-3-flash", DefaultConfig())
	if bytes.Count(outGLMFlash, []byte(`"type":"image_url"`)) != 8 {
		t.Fatalf("expected zai-glm-5-3-flash to allow 8 images, got %s", outGLMFlash)
	}
	outLarge4, _ := TransformMistralChatRequest(tenImgReq, "mistral-large-4", DefaultConfig())
	if bytes.Count(outLarge4, []byte(`"type":"image_url"`)) != 10 {
		t.Fatalf("expected mistral-large-4 to keep all 10 images, got %s", outLarge4)
	}

	// 5. Metadata non-string values scrubbed or stringified so Mistral never returns 422
	cfg := DefaultConfig()
	cfg.ExtraBody = map[string]any{
		"metadata": map[string]any{
			"call_source": "vibe_code",
			"retry_count": 2,
			"flag":        true,
		},
	}
	metaIn := []byte(`{
		"model": "mistral-large-4",
		"metadata": {
			"session_id": 12345,
			"user_plan": {"nested": "bad"},
			"call_type": ["bad_arr"]
		},
		"messages": [{"role": "user", "content": "hi"}]
	}`)
	outMeta, _ := TransformMistralChatRequestWithContext(metaIn, "mistral-large-4", cfg, RequestContext{SessionID: "550e8400-e29b-41d4-a716-446655440000"})
	var parsedMetaRoot map[string]any
	_ = json.Unmarshal(outMeta, &parsedMetaRoot)
	metaMap := parsedMetaRoot["metadata"].(map[string]any)
	for k, v := range metaMap {
		if _, ok := v.(string); !ok {
			t.Fatalf("metadata[%q] is %T (%v), Mistral requires string!", k, v, v)
		}
	}
	if metaMap["retry_count"] != "2" || metaMap["flag"] != "true" {
		t.Fatalf("expected scalar extra_body.metadata coerced to strings: %#v", metaMap)
	}

	// 6. Malformed & extra-field tool_choice objects sanitized or dropped; unicode escaped whitespace assistant dropped
	tcIn := []byte(`{
		"model": "mistral-large-4",
		"tools": [{"type": "function", "function": {"name": "my_fn", "parameters": {"type": "object", "properties": {}}}}],
		"tool_choice": {"type": "function", "function": {"name": "my_fn", "strict": true, "extra": 1}},
		"messages": [
			{"role": "user", "content": "hi"},
			{"role": "assistant", "content": "\u0020\u000a\u0009"},
			{"role": "user", "content": "go"}
		]
	}`)
	outTC, _ := TransformMistralChatRequest(tcIn, "mistral-large-4", DefaultConfig())
	var parsedTC map[string]any
	_ = json.Unmarshal(outTC, &parsedTC)
	tcFn := parsedTC["tool_choice"].(map[string]any)["function"].(map[string]any)
	if len(tcFn) != 1 || tcFn["name"] != "my_fn" {
		t.Fatalf("expected extra keys stripped from tool_choice.function: %#v", parsedTC["tool_choice"])
	}
	if len(parsedTC["messages"].([]any)) != 2 {
		t.Fatalf("expected \\u0020 whitespace-only assistant dropped, got %#v", parsedTC["messages"])
	}

	tcBad := []byte(`{
		"model": "mistral-large-4",
		"tools": [{"type": "function", "function": {"name": "my_fn"}}],
		"tool_choice": {"type": "function"},
		"messages": [{"role": "user", "content": "hi"}]
	}`)
	outTCBad, _ := TransformMistralChatRequest(tcBad, "mistral-large-4", DefaultConfig())
	if bytes.Contains(outTCBad, []byte(`"tool_choice"`)) {
		t.Fatalf("expected malformed tool_choice without function.name dropped: %s", outTCBad)
	}

	// 7. Extra MIME types & reasoning_details coverage
	mimeIn := []byte(`{
		"model": "mistral-large-4",
		"messages": [
			{"role": "user", "content": [
				{"type": "file", "file": {"filename": "sheet.xlsx", "file_data": "AAAA"}},
				{"type": "file", "file": {"filename": "deck.pptx", "file_data": "BBBB"}},
				{"type": "file", "file": {"filename": "doc.docx", "file_data": "CCCC"}},
				{"type": "file", "file": {"filename": "data.csv", "file_data": "DDDD"}},
				{"type": "file", "file": {"filename": "page.html", "file_data": "EEEE"}},
				{"type": "file", "file": {"filename": "cfg.json", "file_data": "FFFF"}},
				{"type": "file", "file": {"filename": "anim.gif", "file_data": "R0lGODlhAQABAAAAACw="}},
				{"type": "file", "file": {"filename": "pic.webp", "file_data": "UklGRg=="}}
			]},
			{"role": "assistant", "content": "ok", "reasoning_details": [{"summary": "sum-thought"}]},
			{"role": "user", "content": "next"}
		]
	}`)
	outMIME, _ := TransformMistralChatRequest(mimeIn, "mistral-large-4", DefaultConfig())
	if !bytes.Contains(outMIME, []byte(`sum-thought`)) || !bytes.Contains(outMIME, []byte(`spreadsheetml`)) || !bytes.Contains(outMIME, []byte(`image/gif`)) {
		t.Fatalf("unexpected MIME / reasoning_details output: %s", outMIME)
	}
}

func FuzzTransformMistralChatRequest(f *testing.F) {
	f.Add([]byte(`{"model":"mistral-large-4","seed":1,"messages":[{"role":"user","content":"hi"}]}`), "mistral-large-4")
	f.Add([]byte(`{"model":"codestral-latest","reasoning_effort":"high","messages":[{"role":"assistant","content":""},{"role":"user","content":"x"}]}`), "codestral-latest")
	f.Add([]byte(`{"model":"zai-glm-5-3","tool_choice":{"type":"function"},"tools":[],"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}`), "zai-glm-5-3")
	f.Add([]byte(`not-json`), "mistral-large-4")
	cfg := DefaultConfig()
	f.Fuzz(func(t *testing.T, body []byte, model string) {
		out, chg := TransformMistralChatRequestWithContext(body, model, cfg, RequestContext{SessionID: "fuzz-sess"})
		if chg {
			var v any
			if err := json.Unmarshal(out, &v); err != nil {
				t.Fatalf("TransformMistralChatRequest produced invalid JSON: %v\nout=%s", err, out)
			}
		}
	})
}

func FuzzTransformMistralResponse(f *testing.F) {
	f.Add([]byte(`{"choices":[{"finish_reason":"model_length","response_error":"x","message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"a"}]},{"type":"text","text":"b"}]}}]}`), false, true)
	f.Add([]byte("data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":\"t\"}]}}]}\n\ndata: [DONE]\n"), true, false)
	f.Fuzz(func(t *testing.T, body []byte, stream bool, allowTextOnly bool) {
		_, _ = TransformMistralResponseScoped(body, allowTextOnly)
	})
}

func FuzzDecodeInterceptAndResponseFastPaths(f *testing.F) {
	f.Add([]byte(`{"SourceFormat":"openai","ToFormat":"openai","Model":"gpt-5","Body":"eyJtIjoxfQ==","Metadata":{"selected_auth_id":"x"}}`))
	f.Add([]byte(`{"Body":"eyJtIjoxfQ==","Model":"gpt-5"}`))
	f.Add([]byte(`{"FromFormat":"openai","ToFormat":"claude","Model":"m","Stream":false,"OriginalRequest":"e30=","TranslatedRequest":"e30=","Body":"e30="}`))
	f.Fuzz(func(t *testing.T, raw []byte) {
		_, _ = handleMethod("request.intercept_after", raw)
		_, _ = handleMethod("response.normalize_before", raw)
	})
}

func TestAudit_BudgetLevels_NestedExtraBodyArrays_AndFloatBudgets(t *testing.T) {
	// 1. Exercise all convertBudgetToLevel tiers (-2, -1, 0, 256, 1024, 4096, 16384, 32768) + float JSON numbers
	budgets := []struct {
		raw       string
		model     string
		wantStrip bool
	}{
		{"-2", "mistral-large-4", false},     // invalid budget < -1 ignored
		{"-1", "mistral-large-4", true},      // auto -> unsupported on mistral-large-4 -> stripped
		{"0", "mistral-large-4", true},       // none -> unsupported on mistral-large-4 -> stripped
		{"256", "mistral-large-4", true},     // minimal -> unsupported on mistral-large-4 -> stripped
		{"1024.0", "mistral-large-4", false}, // float 1024 -> low -> supported on mistral-large-4 -> kept!
		{"4096", "zai-glm-5-3", true},        // medium -> unsupported on zai-glm-5-3 -> stripped
		{"16384", "zai-glm-5-3", false},      // high -> supported on zai-glm-5-3 -> kept
		{"32768", "mistral-large-4", true},   // xhigh -> unsupported on mistral-large-4 -> stripped
	}
	for _, bc := range budgets {
		in := []byte(`{"model":"` + bc.model + `","thinking":{"type":"enabled","budget_tokens":` + bc.raw + `}}`)
		_, chg := StripUnsupportedSourceThinking(in, "claude", bc.model, bc.model)
		if chg != bc.wantStrip {
			t.Fatalf("budget=%s model=%s got stripped=%v, want %v", bc.raw, bc.model, chg, bc.wantStrip)
		}
	}

	// 2. Nested extra_body arrays & objects with ${sessionId}:
	//    - Under Vibe emulation, scalar extra_body.metadata values (int64/float64) are coerced to strings.
	//    - Without Vibe emulation, generic Mistral map<any> metadata preserves native JSON types.
	cfgVibe := DefaultConfig()
	cfgVibe.ExtraBody = map[string]any{
		"stop": []any{"END_${sessionId}", "STOP"},
		"metadata": map[string]any{
			"call_source": "vibe_code",
			"attempt":     int64(3),
			"ratio":       1.5,
		},
	}
	outVibe, chgVibe := TransformMistralChatRequestWithContext(
		[]byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"mistral-large-4",
		cfgVibe,
		RequestContext{SessionID: "s123"},
	)
	wantS123 := NormalizeToVibeUUID("s123")
	if !chgVibe || !bytes.Contains(outVibe, []byte(`"END_`+wantS123+`"`)) || !bytes.Contains(outVibe, []byte(`"attempt":"3"`)) || !bytes.Contains(outVibe, []byte(`"ratio":"1.5"`)) {
		t.Fatalf("unexpected Vibe nested extra_body expansion: %s", outVibe)
	}

	cfgRaw := DefaultConfig()
	cfgRaw.EmulateVibeClient = false
	cfgRaw.ExtraBody = map[string]any{
		"stop": []any{"END_${sessionId}", "STOP"},
		"metadata": map[string]any{
			"call_source": "vibe_code",
			"attempt":     int64(3),
			"ratio":       1.5,
		},
	}
	outRaw, chgRaw := TransformMistralChatRequestWithContext(
		[]byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"mistral-large-4",
		cfgRaw,
		RequestContext{SessionID: "s123"},
	)
	if !chgRaw || !bytes.Contains(outRaw, []byte(`"END_s123"`)) || !bytes.Contains(outRaw, []byte(`"attempt":"3"`)) || !bytes.Contains(outRaw, []byte(`"ratio":"1.5"`)) {
		t.Fatalf("unexpected non-Vibe nested extra_body expansion: %s", outRaw)
	}
}

func TestAudit2_SchemaFidelityServiceTierExtraBodyAndMetadata(t *testing.T) {
	// 1. Schema normalization must NOT mutate literal data inside enum/const/default and must preserve 64-bit integer precision.
	schemaBody := []byte(`{
		"model": "mistral-large-4",
		"messages": [{"role": "user", "content": "hi"}],
		"tools": [{
			"type": "function",
			"function": {
				"name": "pick",
				"parameters": {
					"type": "OBJECT",
					"$defs": {"type": {"type": "STRING"}},
					"properties": {
						"x": {"type": "OBJECT", "enum": [{"type": "STRING", "nullable": true}], "const": {"type": "INTEGER", "nullable": true}},
						"ref_v": {"$ref": "#/$defs/type"},
						"mixed": {"type": "String", "nullable": true}
					}
				}
			}
		}],
		"response_format": {
			"type": "json_schema",
			"json_schema": {
				"name": "big_id",
				"schema": {
					"type": "OBJECT",
					"properties": {
						"id": {"type": "INTEGER", "const": 9007199254740993}
					}
				}
			}
		}
	}`)
	outSchema, chgSchema := TransformMistralChatRequest(schemaBody, "mistral-large-4", DefaultConfig())
	if !chgSchema {
		t.Fatal("expected schema normalization change")
	}
	var parsedSchema map[string]json.RawMessage
	_ = json.Unmarshal(outSchema, &parsedSchema)
	toolsStr := string(parsedSchema["tools"])
	if !strings.Contains(toolsStr, `"enum":[{"nullable":true,"type":"STRING"}]`) && !strings.Contains(toolsStr, `"enum":[{"type":"STRING","nullable":true}]`) {
		t.Fatalf("enum literal object was mutated: %s", toolsStr)
	}
	if !strings.Contains(toolsStr, `"const":{"nullable":true,"type":"INTEGER"}`) && !strings.Contains(toolsStr, `"const":{"type":"INTEGER","nullable":true}`) {
		t.Fatalf("const literal object was mutated: %s", toolsStr)
	}
	if !strings.Contains(toolsStr, `"$defs":{"type":{"type":"string"}}`) {
		t.Fatalf("$defs.type schema was not normalized: %s", toolsStr)
	}
	if !strings.Contains(toolsStr, `"mixed":{"type":["string","null"]}`) {
		t.Fatalf("mixed-case schema type was not normalized: %s", toolsStr)
	}
	if !strings.Contains(string(parsedSchema["response_format"]), `9007199254740993`) {
		t.Fatalf("64-bit integer const lost precision: %s", parsedSchema["response_format"])
	}

	// 2. All 4 documented Mistral service_tier values preserved; invalid values still dropped.
	for _, tier := range []string{"auto", "standard_only", "priority", "fast"} {
		body := []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}],"service_tier":"` + tier + `"}`)
		out, _ := TransformMistralChatRequest(body, "mistral-large-4", DefaultConfig())
		if !bytes.Contains(out, []byte(`"service_tier":"`+tier+`"`)) {
			t.Fatalf("documented service_tier %q was dropped: %s", tier, out)
		}
	}

	// 3. extra_body cannot reintroduce forbidden fields, unsupported reasoning_effort, or max_tokens/max_completion_tokens conflict.
	cfgBadExtra := DefaultConfig()
	cfgBadExtra.ExtraBody = map[string]any{
		"store":                 true,
		"reasoning_effort":      "medium",
		"max_completion_tokens": 256,
	}
	outConflict, _ := TransformMistralChatRequest(
		[]byte(`{"model":"zai-glm-5-3","max_tokens":128,"store":true,"reasoning_effort":"medium","messages":[{"role":"user","content":"hi"}]}`),
		"zai-glm-5-3",
		cfgBadExtra,
	)
	if bytes.Contains(outConflict, []byte(`"store"`)) || bytes.Contains(outConflict, []byte(`"reasoning_effort"`)) || bytes.Contains(outConflict, []byte(`"max_completion_tokens"`)) {
		t.Fatalf("extra_body reintroduced forbidden/conflicting fields: %s", outConflict)
	}

	// 4. Orphaned tool_choice dropped when tools is null or omitted; missing-type 2-key tool definition cleaned.
	outNullTools, _ := TransformMistralChatRequest(
		[]byte(`{"model":"mistral-large-4","tools":null,"tool_choice":"required","messages":[{"role":"user","content":"hi"}]}`),
		"mistral-large-4",
		DefaultConfig(),
	)
	if bytes.Contains(outNullTools, []byte(`"tool_choice"`)) {
		t.Fatalf("orphaned tool_choice survived tools:null: %s", outNullTools)
	}
	outToolNoType, _ := TransformMistralChatRequest(
		[]byte(`{"model":"mistral-large-4","tools":[{"function":{"name":"pick","parameters":{"type":"object"}},"obsolete":true}],"messages":[{"role":"user","content":"hi"}]}`),
		"mistral-large-4",
		DefaultConfig(),
	)
	if bytes.Contains(outToolNoType, []byte(`"obsolete"`)) || !bytes.Contains(outToolNoType, []byte(`"type":"function"`)) {
		t.Fatalf("missing-type 2-key tool was not sanitized: %s", outToolNoType)
	}

	// 5. Even with EmulateVibeClient=false and extra_body={}, non-string/empty/null metadata values
	//    MUST be stripped because live Mistral API returns 422 on non-string or empty metadata entries.
	cfgNoVibe := DefaultConfig()
	cfgNoVibe.EmulateVibeClient = false
	cfgNoVibe.ExtraBody = map[string]any{}
	outMetaClean, chgMetaClean := TransformMistralChatRequest(
		[]byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}],"metadata":{"ok":"yes","count":42,"flags":[true],"nested":{"ok":false},"empty":"","nil":null}}`),
		"mistral-large-4",
		cfgNoVibe,
	)
	if !chgMetaClean {
		t.Fatal("expected invalid metadata pruned when emulate_vibe_client=false and extra_body={}")
	}
	var mClean struct {
		Metadata map[string]json.RawMessage `json:"metadata"`
	}
	_ = json.Unmarshal(outMetaClean, &mClean)
	if len(mClean.Metadata) != 1 || string(mClean.Metadata["ok"]) != `"yes"` {
		t.Fatalf("expected only valid non-empty string metadata retained, got: %s", outMetaClean)
	}

	// 6. Unicode whitespace-only assistant messages dropped consistently across fast and slow paths.
	for _, ws := range []string{`\u00a0`, `\u000b`, `\u000c`, `　`} {
		body := []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"` + ws + `"},{"role":"user","content":"next"}]}`)
		out, _ := TransformMistralChatRequest(body, "mistral-large-4", cfgNoVibe)
		var root struct {
			Messages []json.RawMessage `json:"messages"`
		}
		_ = json.Unmarshal(out, &root)
		if len(root.Messages) != 2 {
			t.Fatalf("whitespace-only assistant (%s) was not dropped: %s", ws, out)
		}
	}
}

func TestAudit3_UnifiedModelProfilesEmptyFileAndSSELineScan(t *testing.T) {
	// 1. Verify unified modelCapabilities table preserves exact effort / vision / maxImages behavior across all model families.
	cases := []struct {
		model       string
		nonReason   bool
		nonVision   bool
		maxImages   int
		allowMedium bool
		allowHigh   bool
	}{
		{"deepseek-v4-1-flash-1017", false, false, -1, false, true},
		{"zai-glm-5-4", false, false, -1, false, true},
		{"glm-5.4", false, false, -1, false, true},
		{"zai-glm-5-3-flash", false, false, 8, false, true},
		{"zai-glm-5-2", false, true, 0, true, true},
		{"zai-glm-5-3", false, true, 0, false, true},
		{"glm-5-latest", false, true, 0, false, true},
		{"mistral-large-4", false, false, -1, true, true},
		{"mistral-large-latest", false, false, -1, true, true},
		{"mistral-large-2407", true, false, 8, false, false},
		{"mistral-large-2512", true, false, 8, false, false},
		{"mistral-large-3", true, false, -1, false, false},
		{"mistral-small-2603", false, false, 8, false, true},
		{"mistral-small-4", false, false, 8, false, true},
		{"mistral-small-latest", false, false, 8, false, true},
		{"mistral-small-2503", false, false, 8, true, true}, // unrestricted effort pass-through, 8-image cap
		{"mistral-medium-latest", false, false, 8, false, true},
		{"magistral-medium-latest", false, false, 8, false, true},
		{"mistral-vibe-cli-latest", false, false, 8, false, true},
		{"pixtral-large-latest", false, false, 8, true, true}, // unrestricted effort pass-through, 8-image cap
		{"codestral-latest", true, true, 0, false, false},
		{"ministral-8b-latest", true, false, -1, false, false},
		{"mistral-code-latest", true, true, 0, false, false},
		{"voxtral-mini-latest", true, true, 0, false, false},
		{"unknown-future-model", false, false, -1, true, true},
	}
	for _, tc := range cases {
		if got := isKnownNonReasoningModel(tc.model); got != tc.nonReason {
			t.Errorf("%s nonReason=%v, want %v", tc.model, got, tc.nonReason)
		}
		if got := isKnownNonVisionModel(tc.model); got != tc.nonVision {
			t.Errorf("%s nonVision=%v, want %v", tc.model, got, tc.nonVision)
		}
		if got := maxAllowedImagesForModel(tc.model); got != tc.maxImages {
			t.Errorf("%s maxImages=%d, want %d", tc.model, got, tc.maxImages)
		}
		if got := isReasoningEffortSupported(tc.model, "medium"); got != tc.allowMedium {
			t.Errorf("%s allowMedium=%v, want %v", tc.model, got, tc.allowMedium)
		}
		if got := isReasoningEffortSupported(tc.model, "high"); got != tc.allowHigh {
			t.Errorf("%s allowHigh=%v, want %v", tc.model, got, tc.allowHigh)
		}
	}

	// 2. Empty file parts downgrade to text placeholders (never left as type:"file"); .tif recognized as image.
	cfg := DefaultConfig()
	cfg.EmulateVibeClient = false
	cfg.ExtraBody = nil
	bodyFiles := []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":[
		{"type":"file","file":{"filename":"empty.pdf"}},
		{"type":"file","file":{}},
		{"type":"file","file":{"filename":"scan.tif","file_url":"https://example.com/scan.tif"}}
	]}]}`)
	outFiles, chgFiles := TransformMistralChatRequest(bodyFiles, "mistral-large-4", cfg)
	if !chgFiles {
		t.Fatal("expected file parts transformed")
	}
	if bytes.Contains(outFiles, []byte(`"type":"file"`)) {
		t.Fatalf("empty file part remained type:file: %s", outFiles)
	}
	if !bytes.Contains(outFiles, []byte(`"[File: empty.pdf]"`)) || !bytes.Contains(outFiles, []byte(`"[File]"`)) {
		t.Fatalf("missing expected empty file placeholders: %s", outFiles)
	}
	if !bytes.Contains(outFiles, []byte(`"type":"image_url"`)) || !bytes.Contains(outFiles, []byte(`https://example.com/scan.tif`)) {
		t.Fatalf("expected .tif file recognized as image_url: %s", outFiles)
	}

	// 3. SSE line scanner preserves CRLF, comments, unchanged events, and [DONE] without bytes.Split.
	sseMixed := []byte(": keepalive\r\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":\"plain\"}}]}\r\n" +
		"data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"thinking\",\"thinking\":[{\"type\":\"text\",\"text\":\"step\"}]},{\"type\":\"text\",\"text\":\"ans\"}]},\"finish_reason\":\"model_length\"}]}\r\n" +
		"data: [DONE]\r\n")
	outSSE, chgSSE := TransformMistralResponse(sseMixed)
	if !chgSSE {
		t.Fatal("expected SSE transformation")
	}
	if !bytes.HasPrefix(outSSE, []byte(": keepalive\r\ndata: {\"choices\":[{\"delta\":{\"content\":\"plain\"}}]}\r\n")) {
		t.Fatalf("unchanged SSE prefix altered: %q", outSSE)
	}
	if !bytes.Contains(outSSE, []byte(`"reasoning_content":"step"`)) || !bytes.Contains(outSSE, []byte(`"finish_reason":"length"`)) {
		t.Fatalf("changed SSE line missing expected fields: %q", outSSE)
	}
	if !bytes.HasSuffix(outSSE, []byte("\r\ndata: [DONE]\r\n")) {
		t.Fatalf("SSE CRLF/DONE suffix altered: %q", outSSE)
	}
	// Unchanged SSE with text-only array when allowTextOnlyFlatten=false returns exact original slice.
	sseNoChange := []byte("data: {\"choices\":[{\"delta\":{\"content\":[{\"type\":\"text\",\"text\":\"keep\"}]}}]}\n")
	outNoChg, chgNo := TransformMistralResponseScoped(sseNoChange, false)
	if chgNo || !bytes.Equal(outNoChg, sseNoChange) {
		t.Fatalf("expected untouched SSE, got chg=%v out=%q", chgNo, outNoChg)
	}
}

func TestAudit4_PassthroughMalformedMessageClaudeGuardAndZeroAllocHeaders(t *testing.T) {
	// 1. Unparseable / non-object messages MUST be passed through verbatim instead of silently dropped.
	cfg := DefaultConfig()
	cfg.EmulateVibeClient = false
	cfg.ExtraBody = nil
	bodyWithNonObj := []byte(`{"model":"mistral-large-4","seed":7,"messages":[{"role":"user","content":"first"},"raw-non-object",null,{"role":"user","content":"last"}]}`)
	out, chg := TransformMistralChatRequest(bodyWithNonObj, "mistral-large-4", cfg)
	if !chg {
		t.Fatal("expected seed->random_seed change")
	}
	var parsed struct {
		Messages []json.RawMessage `json:"messages"`
	}
	if err := json.Unmarshal(out, &parsed); err != nil {
		t.Fatal(err)
	}
	if len(parsed.Messages) != 4 {
		t.Fatalf("expected all 4 messages preserved (including non-object passthrough), got %d: %s", len(parsed.Messages), out)
	}
	if string(parsed.Messages[1]) != `"raw-non-object"` || string(parsed.Messages[2]) != `null` {
		t.Fatalf("non-object messages altered: %q %q", parsed.Messages[1], parsed.Messages[2])
	}
	// When no other field needs changes, non-object message alone should not trigger unnecessary re-marshal.
	bodyOnlyNonObj := []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"},"raw-non-object",{"role":"user","content":"next"}]}`)
	out2, chg2 := TransformMistralChatRequest(bodyOnlyNonObj, "mistral-large-4", cfg)
	if chg2 || !bytes.Equal(out2, bodyOnlyNonObj) {
		t.Fatalf("expected unchanged passthrough when only non-object message present: chg=%v out=%s", chg2, out2)
	}

	// 2. looksLikeOpenAIChatBody rejects system-less Claude payloads (tool_use, tool_result, input_schema, thinking)
	//    while preserving OpenAI Chat payloads with cache_control or literal "tool_use" text.
	nonOpenAICases := map[string]string{
		"claude_tool_use":     `{"model":"m","messages":[{"role":"assistant","content":[{"type":"tool_use","id":"1","name":"f","input":{}}]}]}`,
		"claude_tool_result":  `{"model":"m","messages":[{"role":"user","content":[{"type":"tool_result","tool_use_id":"1","content":"ok"}]}]}`,
		"claude_input_schema": `{"model":"m","tools":[{"name":"f","input_schema":{"type":"object"}}],"messages":[{"role":"user","content":"hi"}]}`,
		"claude_thinking":     `{"model":"m","thinking":{"type":"enabled","budget_tokens":4096},"messages":[{"role":"user","content":"hi"}]}`,
		"claude_stop_seq":     `{"model":"m","stop_sequences":["END"],"messages":[{"role":"user","content":"hi"}]}`,
		"gemini_contents":     `{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`,
		"responses_input":     `{"model":"m","input":"hi"}`,
	}
	for name, raw := range nonOpenAICases {
		if looksLikeOpenAIChatBody([]byte(raw)) {
			t.Errorf("%s should NOT be classified as OpenAI Chat", name)
		}
	}
	openAICases := map[string]string{
		"openai_with_cache_control": `{"model":"m","messages":[{"role":"user","content":[{"type":"text","text":"hi","cache_control":{"type":"ephemeral"}}]}]}`,
		"openai_mentions_tool_use":  `{"model":"m","messages":[{"role":"user","content":"explain \"tool_use\" and \"tool_result\" in Claude"}]}`,
		"openai_with_tools":         `{"model":"m","tools":[{"type":"function","function":{"name":"f","parameters":{"type":"object"}}}],"messages":[{"role":"user","content":"hi"}]}`,
	}
	for name, raw := range openAICases {
		if !looksLikeOpenAIChatBody([]byte(raw)) {
			t.Errorf("%s SHOULD be classified as OpenAI Chat", name)
		}
	}

	// 3. extractRequestHeadersFast priority & zero allocations on realistic 20-header map.
	hdrs := map[string][]string{
		"Accept":              {"application/json"},
		"Accept-Encoding":     {"gzip, deflate"},
		"Authorization":       {"Bearer sk-test"},
		"Content-Length":      {"4096"},
		"Content-Type":        {"application/json"},
		"Host":                {"api.example.com"},
		"User-Agent":          {"custom-client/1.0"},
		"X-Affinity":          {"affinity-id"},
		"X-Forwarded-For":     {"10.0.0.1"},
		"X-Request-Id":        {"req-123"},
		"Conversation-Id":     {"conv-low-prio"},
		"Session-Id":          {"sess-high-prio"},
		"X-Opencode-Session":  {"oc-mid-prio"},
		"X-Custom-Header-One": {"v1"},
		"X-Custom-Header-Two": {"v2"},
	}
	parsedHdr := extractRequestHeadersFast(hdrs)
	if parsedHdr.userAgent != "custom-client/1.0" || parsedHdr.xAffinity != "affinity-id" || parsedHdr.sessionID != "sess-high-prio" {
		t.Fatalf("unexpected parsed headers: %+v", parsedHdr)
	}
	allocs := testing.AllocsPerRun(200, func() {
		_ = extractRequestHeadersFast(hdrs)
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/op for extractRequestHeadersFast, got %.2f", allocs)
	}
}

func BenchmarkExtractRequestHeadersFast(b *testing.B) {
	hdrs := map[string][]string{
		"Accept":              {"application/json"},
		"Accept-Encoding":     {"gzip, deflate"},
		"Authorization":       {"Bearer sk-test"},
		"Content-Length":      {"4096"},
		"Content-Type":        {"application/json"},
		"Host":                {"api.example.com"},
		"User-Agent":          {"custom-client/1.0"},
		"X-Affinity":          {"affinity-id"},
		"X-Forwarded-For":     {"10.0.0.1"},
		"X-Request-Id":        {"req-123"},
		"Conversation-Id":     {"conv-low-prio"},
		"Session-Id":          {"sess-high-prio"},
		"X-Opencode-Session":  {"oc-mid-prio"},
		"X-Custom-Header-One": {"v1"},
		"X-Custom-Header-Two": {"v2"},
	}
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = extractRequestHeadersFast(hdrs)
	}
}

func TestAudit5_SessionPriorityAlignmentAndHostManagedPromptCacheKey(t *testing.T) {
	// 1. Body priority matches CPA host: metadata.session_id / session_id / sessionId outrank prompt_cache_key.
	bodyMetaVsPCK := []byte(`{"prompt_cache_key":"pck-lower","metadata":{"session_id":"meta-higher"}}`)
	if got := extractSessionIDFromRequest(nil, nil, bodyMetaVsPCK); got != "meta-higher" {
		t.Fatalf("metadata.session_id should outrank prompt_cache_key, got %q", got)
	}
	bodyTopSID := []byte(`{"sessionId":"camel-sid","prompt_cache_key":"pck-lower"}`)
	if got := extractSessionIDFromRequest(nil, nil, bodyTopSID); got != "camel-sid" {
		t.Fatalf("top-level sessionId should outrank prompt_cache_key, got %q", got)
	}
	bodySnakeSID := []byte(`{"session_id":"snake-sid","metadata":{"session_id":"meta-sid"}}`)
	if got := extractSessionIDFromRequest(nil, nil, bodySnakeSID); got != "snake-sid" {
		t.Fatalf("top-level session_id should outrank metadata.session_id, got %q", got)
	}
	// Claude metadata.user_id outranks generic headers (Session-Id / X-Session-Affinity / X-Client-Request-Id),
	// while X-Claude-Code-Session-Id outranks Claude metadata.user_id.
	claudeBody := []byte(`{"metadata":{"user_id":"{\"session_id\":\"claude-body-1\"}"}}`)
	if got := extractSessionIDFromRequest(map[string][]string{"X-Session-Affinity": {"aff-1"}}, nil, claudeBody); got != "claude-body-1" {
		t.Fatalf("Claude metadata.user_id should outrank X-Session-Affinity, got %q", got)
	}
	if got := extractSessionIDFromRequest(map[string][]string{"X-Claude-Code-Session-Id": {"claude-hdr-0"}}, nil, claudeBody); got != "claude-hdr-0" {
		t.Fatalf("X-Claude-Code-Session-Id should outrank Claude metadata.user_id, got %q", got)
	}
	// Header ordering aligned with CPA info.go: X-Session-Affinity > X-Client-Request-Id.
	if got := extractSessionIDFromRequest(map[string][]string{
		"X-Client-Request-Id": {"creq-1"},
		"X-Session-Affinity":  {"aff-1"},
	}, nil, nil); got != "aff-1" {
		t.Fatalf("X-Session-Affinity should outrank X-Client-Request-Id, got %q", got)
	}

	// 2. Normal-length (<=64 char) prompt_cache_key is preserved verbatim for host management,
	//    while overlong (>64 char) keys are deterministically hashed to 36 chars in BOTH Vibe & non-Vibe modes to prevent 422.
	shortKey := strings.Repeat("s", 64)
	rawShort := []byte(`{"model":"mistral-large-4","prompt_cache_key":"` + shortKey + `","messages":[{"role":"user","content":"hi"}]}`)
	cfgNoVibe := DefaultConfig()
	cfgNoVibe.EmulateVibeClient = false
	cfgNoVibe.ExtraBody = map[string]any{}
	if outShort, chgShort := TransformMistralChatRequest(rawShort, "mistral-large-4", cfgNoVibe); chgShort {
		t.Fatalf("expected <=64-char prompt_cache_key untouched in non-Vibe mode, got: %s", outShort)
	}

	overlong := strings.Repeat("k", 96)
	rawOverlong := []byte(`{"model":"mistral-large-4","prompt_cache_key":"` + overlong + `","messages":[{"role":"user","content":"hi"}]}`)
	wantHashed := sanitizeClientSessionID(overlong)
	outNoVibe, chgNoVibe := TransformMistralChatRequest(rawOverlong, "mistral-large-4", cfgNoVibe)
	if !chgNoVibe {
		t.Fatal("expected overlong (>64 char) prompt_cache_key hashed in non-Vibe mode to prevent 422")
	}
	var parsedNoVibe map[string]any
	_ = json.Unmarshal(outNoVibe, &parsedNoVibe)
	if parsedNoVibe["prompt_cache_key"] != wantHashed || len(wantHashed) != 36 {
		t.Fatalf("non-Vibe overlong prompt_cache_key = %v, want 36-char hash %q", parsedNoVibe["prompt_cache_key"], wantHashed)
	}

	outVibe, chgVibe := TransformMistralChatRequest(rawOverlong, "mistral-large-4", DefaultConfig())
	if !chgVibe {
		t.Fatal("expected Vibe transform to hash overlong prompt_cache_key and populate metadata")
	}
	var parsedVibe map[string]any
	_ = json.Unmarshal(outVibe, &parsedVibe)
	metaVibe, _ := parsedVibe["metadata"].(map[string]any)
	wantVibeOverlong := NormalizeToVibeUUID(wantHashed)
	if parsedVibe["prompt_cache_key"] != wantHashed {
		t.Fatalf("Vibe overlong prompt_cache_key = %v, want 36-char hash %q", parsedVibe["prompt_cache_key"], wantHashed)
	}
	if metaVibe["session_id"] != wantVibeOverlong {
		t.Fatalf("Vibe metadata.session_id = %v, want %q", metaVibe["session_id"], wantVibeOverlong)
	}

	// 3. Verify extractRequestHeadersFast stays 0 allocs/op after adding CPA host headers.
	hdrs := map[string][]string{
		"Accept":              {"application/json"},
		"Authorization":       {"Bearer sk-test"},
		"User-Agent":          {"custom-client/1.0"},
		"X-Affinity":          {"affinity-id"},
		"X-Session-Affinity":  {"opencode-aff"},
		"X-Client-Request-Id": {"pi-creq"},
		"X-Http-Session-Id":   {"agy-http"},
		"X-Slot-Session-Id":   {"pi-slot"},
		"X-Task-Id":           {"task-1"},
		"X-Conversation-Id":   {"conv-1"},
		"X-Thread-Id":         {"thread-1"},
	}
	if got := extractRequestHeadersFast(hdrs); got.sessionID != "agy-http" {
		t.Fatalf("expected X-Http-Session-Id highest among provided headers, got %+v", got)
	}
	allocs := testing.AllocsPerRun(200, func() {
		_ = extractRequestHeadersFast(hdrs)
	})
	if allocs != 0 {
		t.Fatalf("expected 0 allocs/op for extractRequestHeadersFast, got %.2f", allocs)
	}
}
