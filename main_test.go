package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

func resetPluginStateForTest() {
	defCfg := DefaultConfig()
	configGen.Add(1)
	activeCfg.Store(&defCfg)

	credMu.Lock()
	mistralCredIDs = map[string]bool{}
	knownCredIDs = map[string]bool{}
	unknownCredCache = map[string]time.Time{}
	lastDiscovery = time.Now()
	discoveryBackoffUntil = time.Time{}
	credMu.Unlock()

	respModelMu.Lock()
	mistralResponseModels = map[string]bool{}
	nonMistralResponseModels = map[string]bool{}
	observedMistralRespModels = map[string]bool{}
	observedNonMistralRespModels = map[string]bool{}
	invalidateRespScopeCache()
	respModelMu.Unlock()

	crossProtoMu.Lock()
	crossProtoMistralTargets = map[string][]crossProtoTargetInfo{}
	crossProtoBaseCount = map[string]int{}
	crossProtoMu.Unlock()
}

func callPluginMethodForTest(t *testing.T, method string, req any) envelope {
	t.Helper()
	var reqBytes []byte
	if req != nil {
		var err error
		reqBytes, err = json.Marshal(req)
		if err != nil {
			t.Fatalf("marshal %s req: %v", method, err)
		}
	}
	raw, err := handleMethod(method, reqBytes)
	if err != nil {
		t.Fatalf("handleMethod(%s) error = %v", method, err)
	}
	var env envelope
	if err := json.Unmarshal(raw, &env); err != nil {
		t.Fatalf("unmarshal %s envelope: %v", method, err)
	}
	if !env.OK {
		t.Fatalf("handleMethod(%s) not OK: %+v", method, env.Error)
	}
	return env
}

func TestRequestInterceptAfter_CredentialIsolationAndAliasNormalization(t *testing.T) {
	resetPluginStateForTest()
	credMu.Lock()
	mistralCredIDs["openai-compatibility:mistral:aaa"] = true
	mistralCredIDs["idx-mistral"] = true
	knownCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["idx-mistral"] = true
	knownCredIDs["openai-compatibility:cline-pass:bbb"] = true
	knownCredIDs["idx-cline"] = true
	credMu.Unlock()

	// 1. Check registration disables OmitBodyAfter so intercept_after receives Body.
	regEnv := callPluginMethodForTest(t, "plugin.register", nil)
	var reg registrationResponse
	if err := json.Unmarshal(regEnv.Result, &reg); err != nil {
		t.Fatalf("unmarshal reg: %v", err)
	}
	if !reg.Capabilities.RequestInterceptorOmitBodyBefore {
		t.Fatal("expected RequestInterceptorOmitBodyBefore=true")
	}
	if reg.Capabilities.RequestInterceptorOmitBodyAfter {
		t.Fatal("expected RequestInterceptorOmitBodyAfter=false so request.intercept_after receives Body")
	}

	// 2. Non-Mistral credential (cline-pass) with shared model/name MUST be completely untouched.
	clineBody := []byte(`{"model":"glm-5.3","store":true,"reasoning_effort":"medium","messages":[{"role":"developer","content":"sys"}]}`)
	clineEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "glm-5.3",
		"RequestedModel": "glm-5.3",
		"Body":           clineBody,
		"Metadata": map[string]any{
			"selected_auth_id":    "openai-compatibility:cline-pass:bbb",
			"selected_auth_index": "idx-cline",
		},
	})
	var clineResp requestInterceptResp
	if err := json.Unmarshal(clineEnv.Result, &clineResp); err != nil {
		t.Fatalf("unmarshal clineResp: %v", err)
	}
	if len(clineResp.Body) != 0 {
		t.Fatalf("expected non-Mistral credential to remain untouched, got body: %s", clineResp.Body)
	}

	// 3. Mistral credential with custom alias + upstream zai-glm-5-3 + store + unsupported medium effort:
	// MUST strip store, convert developer->system, and drop medium in intercept_after.
	mistralBody := []byte(`{"model":"custom-alias","store":true,"reasoning_effort":"medium","messages":[{"role":"developer","content":"sys"},{"role":"user","content":"hi"}]}`)
	mistralEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "zai-glm-5-3",
		"RequestedModel": "custom-alias",
		"Body":           mistralBody,
		"Metadata": map[string]any{
			"selected_auth_id":    "openai-compatibility:mistral:aaa",
			"selected_auth_index": "idx-mistral",
		},
	})
	var mistralResp requestInterceptResp
	if err := json.Unmarshal(mistralEnv.Result, &mistralResp); err != nil {
		t.Fatalf("unmarshal mistralResp: %v", err)
	}
	if len(mistralResp.Body) == 0 {
		t.Fatal("expected Mistral credential request body to be normalized in intercept_after")
	}
	var got map[string]any
	if err := json.Unmarshal(mistralResp.Body, &got); err != nil {
		t.Fatalf("unmarshal normalized body: %v", err)
	}
	if _, hasStore := got["store"]; hasStore {
		t.Fatalf("store should be stripped: %s", mistralResp.Body)
	}
	if _, hasRE := got["reasoning_effort"]; hasRE {
		t.Fatalf("unsupported medium reasoning_effort should be dropped for zai-glm-5-3: %s", mistralResp.Body)
	}
	msgs := got["messages"].([]any)
	if msgs[0].(map[string]any)["role"] != "system" {
		t.Fatalf("developer role should convert to system: %s", mistralResp.Body)
	}

	// 4. Cross-protocol (claude -> openai): intercept_after strips bad thinking & marks target,
	// then request.normalize finishes Wire-Format normalization ONLY for that cross-protocol Mistral target.
	claudeBody := []byte(`{"model":"custom-alias","system":"sys","thinking":{"type":"enabled","budget_tokens":8192},"messages":[{"role":"user","content":"hi"}]}`)
	claudeAfterEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "zai-glm-5-3",
		"RequestedModel": "custom-alias",
		"Body":           claudeBody,
		"Metadata": map[string]any{
			"selected_auth_id":    "openai-compatibility:mistral:aaa",
			"selected_auth_index": "idx-mistral",
		},
	})
	var claudeAfterResp requestInterceptResp
	_ = json.Unmarshal(claudeAfterEnv.Result, &claudeAfterResp)
	if len(claudeAfterResp.Body) == 0 {
		t.Fatal("expected unsupported Claude thinking budget_tokens=8192 (medium) stripped in intercept_after")
	}
	var strippedClaude map[string]any
	_ = json.Unmarshal(claudeAfterResp.Body, &strippedClaude)
	if _, hasThinking := strippedClaude["thinking"]; hasThinking {
		t.Fatalf("expected thinking stripped from Claude body: %s", claudeAfterResp.Body)
	}

	// Subsequent request.normalize after CPA translation (FromFormat="claude", ToFormat="openai", Model="zai-glm-5-3"):
	translatedOpenAI := []byte(`{"model":"zai-glm-5-3","store":true,"messages":[{"role":"developer","content":"sys"},{"role":"user","content":"hi"}]}`)
	normMistralEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude",
		"ToFormat":   "openai",
		"Model":      "zai-glm-5-3",
		"Body":       translatedOpenAI,
	})
	var normMistralResp payloadResp
	_ = json.Unmarshal(normMistralEnv.Result, &normMistralResp)
	if len(normMistralResp.Body) == 0 {
		t.Fatal("expected cross-protocol request.normalize to normalize confirmed Mistral model")
	}

	// Cross-protocol for non-Mistral credential (cline-pass) MUST NOT trigger request.normalize:
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "deepseek-v4.1-flash",
		"RequestedModel": "deepseek-v4.1-flash",
		"Body":           []byte(`{"model":"deepseek-v4.1-flash","messages":[]}`),
		"Metadata": map[string]any{
			"selected_auth_id":    "openai-compatibility:cline-pass:bbb",
			"selected_auth_index": "idx-cline",
		},
	})
	normClineEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude",
		"ToFormat":   "openai",
		"Model":      "deepseek-v4.1-flash",
		"Body":       []byte(`{"model":"deepseek-v4.1-flash","store":true,"messages":[{"role":"developer","content":"sys"}]}`),
	})
	var normClineResp payloadResp
	_ = json.Unmarshal(normClineEnv.Result, &normClineResp)
	if len(normClineResp.Body) != 0 {
		t.Fatalf("expected non-Mistral cross-protocol request untouched, got: %s", normClineResp.Body)
	}
}

func TestRefreshCredentials_HotReloadsUnseenAuthID(t *testing.T) {
	resetPluginStateForTest()
	origCaller := hostAPICaller
	defer func() { hostAPICaller = origCaller }()

	var modelsCallCount atomic.Int32
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		switch method {
		case "host.auth.list":
			return []byte(`{"files":[]}`), true
		case "host.auth.models":
			if modelsCallCount.Add(1) == 1 {
				return []byte(`{"credentials":[{"id":"openai-compatibility:cline-pass:bbb","auth_index":"idx-cline","provider":"openai-compatible-cline-pass","models":["glm-5.3"]}]}`), true
			}
			// Hot-added Mistral credential appears on second refresh.
			return []byte(`{"credentials":[
				{"id":"openai-compatibility:cline-pass:bbb","auth_index":"idx-cline","provider":"openai-compatible-cline-pass","models":["glm-5.3"]},
				{"id":"openai-compatibility:mistral:new","auth_index":"idx-new","provider":"openai-compatible-mistral","models":["my-alias"]}
			]}`), true
		}
		return nil, false
	}

	// First request warms discovery (only cline-pass known).
	_ = callPluginMethodForTest(t, "request.intercept_before", map[string]any{
		"host_callback_id": "cb-1",
	})

	// Second request within 15s targets a brand-new unseen Mistral auth_id -> MUST force refresh and normalize!
	env := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "zai-glm-5-3",
		"RequestedModel": "my-alias",
		"Body":           []byte(`{"model":"my-alias","store":true,"reasoning_effort":"medium","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata": map[string]any{
			"selected_auth_id":    "openai-compatibility:mistral:new",
			"selected_auth_index": "idx-new",
		},
		"host_callback_id": "cb-2",
	})
	var resp requestInterceptResp
	if err := json.Unmarshal(env.Result, &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Body) == 0 {
		t.Fatalf("expected hot-added Mistral credential to be recognized immediately and normalized")
	}
	var got map[string]any
	if err := json.Unmarshal(resp.Body, &got); err != nil {
		t.Fatal(err)
	}
	if _, hasStore := got["store"]; hasStore {
		t.Fatalf("store should be stripped: %s", resp.Body)
	}
	if _, hasRE := got["reasoning_effort"]; hasRE {
		t.Fatalf("medium effort should be stripped for zai-glm-5-3: %s", resp.Body)
	}
}

func TestRefreshCredentials_ConcurrentSingleFlight(t *testing.T) {
	resetPluginStateForTest()
	credMu.Lock()
	lastDiscovery = time.Time{} // force stale
	credMu.Unlock()

	origCaller := hostAPICaller
	defer func() { hostAPICaller = origCaller }()

	var listCalls atomic.Int32
	var modelsCalls atomic.Int32
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		time.Sleep(15 * time.Millisecond)
		switch method {
		case "host.auth.list":
			listCalls.Add(1)
			return []byte(`{"files":[{"id":"auth-1","auth_index":"idx-1","provider":"openai-compatible-mistral","base_url":"https://api.mistral.ai/v1"}]}`), true
		case "host.auth.models":
			modelsCalls.Add(1)
			return []byte(`{"credentials":[{"id":"auth-1","auth_index":"idx-1","provider":"openai-compatible-mistral","models":["zai-glm-5-3"]}]}`), true
		}
		return nil, false
	}

	cfg := DefaultConfig()
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			refreshCredentials("cb-sf", "auth-1", "idx-1", cfg)
		}()
	}
	wg.Wait()

	if got := listCalls.Load(); got != 1 {
		t.Fatalf("expected single-flight host.auth.list calls = 1, got %d", got)
	}
	if got := modelsCalls.Load(); got != 1 {
		t.Fatalf("expected single-flight host.auth.models calls = 1, got %d", got)
	}
	if !isMistralCredential("auth-1", "idx-1") {
		t.Fatal("expected auth-1/idx-1 to be registered as Mistral credential")
	}
}

func TestBuildRegistration_OmitsRedundantResponseInterceptors(t *testing.T) {
	resetPluginStateForTest()
	regEnv := callPluginMethodForTest(t, "plugin.register", nil)
	var reg map[string]any
	if err := json.Unmarshal(regEnv.Result, &reg); err != nil {
		t.Fatalf("unmarshal reg: %v", err)
	}
	caps, _ := reg["capabilities"].(map[string]any)
	if caps["response_before_translator"] != true {
		t.Fatalf("expected response_before_translator=true, got %#v", caps)
	}
	if v, exists := caps["response_interceptor"]; exists && v == true {
		t.Fatalf("expected response_interceptor omitted/false, got %#v", v)
	}
	if v, exists := caps["response_stream_interceptor"]; exists && v == true {
		t.Fatalf("expected response_stream_interceptor omitted/false, got %#v", v)
	}
}

func TestHandleMethod_ResponseNormalizeBefore_FromFormatAndLargeRequests(t *testing.T) {
	resetPluginStateForTest()
	bigReq := bytes.Repeat([]byte(`{"role":"user","content":"padding"},`), 4000)

	// 1. Non-OpenAI upstream format (e.g. claude) MUST pass through untouched
	nonOpenAIEnv := callPluginMethodForTest(t, "response.normalize_before", map[string]any{
		"FromFormat":        "claude",
		"ToFormat":          "claude",
		"Model":             "claude-sonnet-4",
		"Stream":            true,
		"OriginalRequest":   bigReq,
		"TranslatedRequest": bigReq,
		"Body":              []byte(`data: {"choices":[{"index":0,"delta":{"content":[{"type":"text","text":"x"}]},"response_error":{"x":1}}]}`),
	})
	var nonOpenAIResp payloadResp
	if err := json.Unmarshal(nonOpenAIEnv.Result, &nonOpenAIResp); err != nil {
		t.Fatal(err)
	}
	if len(nonOpenAIResp.Body) != 0 {
		t.Fatalf("expected non-openai FromFormat untouched, got: %s", nonOpenAIResp.Body)
	}

	// 2. OpenAI upstream with large request bodies + Mistral thinking chunk -> normalized
	mistralEnv := callPluginMethodForTest(t, "response.normalize_before", map[string]any{
		"FromFormat":        "openai",
		"ToFormat":          "openai-response",
		"Model":             "mistral-large-4",
		"Stream":            true,
		"OriginalRequest":   bigReq,
		"TranslatedRequest": bigReq,
		"Body":              []byte(`data: {"id":"1","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"step"}]},{"type":"text","text":"ok"}]},"response_error":{"format_error":null}}]}`),
	})
	var mistralResp payloadResp
	if err := json.Unmarshal(mistralEnv.Result, &mistralResp); err != nil {
		t.Fatal(err)
	}
	if len(mistralResp.Body) == 0 || bytes.Contains(mistralResp.Body, []byte("response_error")) {
		t.Fatalf("expected Mistral response normalized without response_error, got: %s", mistralResp.Body)
	}

	// 3. Reordered JSON fields fallback (Body before OriginalRequest) still works
	reorderedRaw, _ := json.Marshal(struct {
		Body            []byte `json:"Body"`
		FromFormat      string `json:"FromFormat"`
		OriginalRequest []byte `json:"OriginalRequest"`
		Stream          bool   `json:"Stream"`
	}{
		Body:            []byte(`{"choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"thinking","thinking":"ok"},{"type":"text","text":"42"}]}}]}`),
		FromFormat:      "openai",
		OriginalRequest: []byte(`{}`),
		Stream:          false,
	})
	rawOut, err := handleMethod("response.normalize_before", reorderedRaw)
	if err != nil {
		t.Fatal(err)
	}
	var env envelope
	_ = json.Unmarshal(rawOut, &env)
	var reorderedResp payloadResp
	_ = json.Unmarshal(env.Result, &reorderedResp)
	if !bytes.Contains(reorderedResp.Body, []byte(`"reasoning_content":"ok"`)) {
		t.Fatalf("reordered fallback failed: %s", reorderedResp.Body)
	}
}

func TestPluginReconfigure_InvalidYAMLPreservesPreviousConfig(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)

	// Apply valid custom config first (including comma-separated provider list)
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("enabled: true\nproviders:\n  - custom-mistral\nnormalize_tool_call_ids: false\n"),
	})
	cfg := getConfig()
	if cfg.NormalizeToolCallIDs {
		t.Fatal("expected normalize_tool_call_ids=false after valid reconfigure")
	}

	// Send malformed YAML -> must return an error and keep previous custom config intact
	badReq, _ := json.Marshal(map[string]any{
		"config_yaml": []byte("enabled: [broken"),
	})
	rawOut, err := handleMethod("plugin.reconfigure", badReq)
	if err == nil {
		var env envelope
		_ = json.Unmarshal(rawOut, &env)
		if env.OK {
			t.Fatalf("expected invalid YAML reconfigure to fail, got OK: %s", rawOut)
		}
	}
	after := getConfig()
	if after.NormalizeToolCallIDs {
		t.Fatal("previous config was wiped after failed reconfigure")
	}
	foundCustom := false
	for _, p := range after.Providers {
		if p == "custom-mistral" {
			foundCustom = true
			break
		}
	}
	if !foundCustom {
		t.Fatalf("expected custom-mistral provider preserved, got %#v", after.Providers)
	}
}

type benchHostResponseTransformReq struct {
	FromFormat        string
	ToFormat          string
	Model             string
	Stream            bool
	OriginalRequest   []byte
	TranslatedRequest []byte
	Body              []byte
}

func BenchmarkResponseNormalizeBefore_UnrelatedLargeConv(b *testing.B) {
	resetPluginStateForTest()
	big := bytes.Repeat([]byte(`{"role":"user","content":"lorem ipsum dolor sit amet"},`), 5000)
	req, _ := json.Marshal(benchHostResponseTransformReq{
		FromFormat:        "openai",
		ToFormat:          "openai-response",
		Model:             "gpt-5",
		Stream:            true,
		OriginalRequest:   big,
		TranslatedRequest: big,
		Body:              []byte(`data: {"id":"1","choices":[{"index":0,"delta":{"content":"hello world"},"finish_reason":null}]}`),
	})
	b.SetBytes(int64(len(req)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = handleMethod("response.normalize_before", req)
	}
}

func BenchmarkResponseNormalizeBefore_TransitionChunk(b *testing.B) {
	resetPluginStateForTest()
	big := bytes.Repeat([]byte(`{"role":"user","content":"lorem ipsum dolor sit amet"},`), 5000)
	req, _ := json.Marshal(benchHostResponseTransformReq{
		FromFormat:        "openai",
		ToFormat:          "openai-response",
		Model:             "mistral-large-4",
		Stream:            true,
		OriginalRequest:   big,
		TranslatedRequest: big,
		Body:              []byte(`data: {"id":"1","choices":[{"index":0,"delta":{"content":[{"type":"thinking","thinking":[{"type":"text","text":"reason"}]},{"type":"text","text":"ans"}]},"finish_reason":"stop","response_error":{"format_error":null}}]}`),
	})
	b.SetBytes(int64(len(req)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_, _ = handleMethod("response.normalize_before", req)
	}
}

func TestResponseNormalizeBefore_ModelScopingAndTextArrayProtection(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)

	// 1. Non-Mistral model (gpt-5) with plain text content array MUST remain untouched.
	gptBody := []byte(`{"choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"text","text":"hello"}]}}]}`)
	gptEnv := callPluginMethodForTest(t, "response.normalize_before", map[string]any{
		"FromFormat": "openai",
		"ToFormat":   "openai",
		"Model":      "gpt-5",
		"Stream":     false,
		"Body":       gptBody,
	})
	var gptResp payloadResp
	if err := json.Unmarshal(gptEnv.Result, &gptResp); err != nil {
		t.Fatal(err)
	}
	if len(gptResp.Body) != 0 {
		t.Fatalf("expected non-Mistral text-only content array untouched, got: %s", gptResp.Body)
	}

	// 2. Mistral-family model with plain text content array MUST still be flattened.
	misTextBody := []byte(`{"choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"text","text":"hello"}]}}]}`)
	misEnv := callPluginMethodForTest(t, "response.normalize_before", map[string]any{
		"FromFormat": "openai",
		"ToFormat":   "openai",
		"Model":      "mistral-small-latest",
		"Stream":     false,
		"Body":       misTextBody,
	})
	var misResp payloadResp
	if err := json.Unmarshal(misEnv.Result, &misResp); err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(misResp.Body, []byte(`"content":"hello"`)) {
		t.Fatalf("expected Mistral text-only content array flattened, got: %s", misResp.Body)
	}

	// 3. Unknown/alias model on a confirmed Mistral credential with text-only content array MUST be flattened.
	credMu.Lock()
	mistralCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:mistral:aaa"] = true
	credMu.Unlock()
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "zai-glm-5-3",
		"RequestedModel": "zai-glm-5-3",
		"Body":           []byte(`{"model":"zai-glm-5-3","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	glmEnv := callPluginMethodForTest(t, "response.normalize_before", map[string]any{
		"FromFormat": "openai",
		"ToFormat":   "openai",
		"Model":      "zai-glm-5-3",
		"Stream":     false,
		"Body":       misTextBody,
	})
	var glmResp payloadResp
	if err := json.Unmarshal(glmEnv.Result, &glmResp); err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(glmResp.Body, []byte(`"content":"hello"`)) {
		t.Fatalf("expected credential-confirmed zai-glm-5-3 text-only array flattened, got: %s", glmResp.Body)
	}

	// 4. Mistral thinking array on non-pattern model (e.g. deepseek-v4-1-flash-1017 without prior intercept) MUST still flatten.
	dsThinkBody := []byte(`{"choices":[{"index":0,"message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"step"}]},{"type":"text","text":"ans"}]}}]}`)
	dsEnv := callPluginMethodForTest(t, "response.normalize_before", map[string]any{
		"FromFormat": "openai",
		"ToFormat":   "openai",
		"Model":      "deepseek-v4-1-flash-1017",
		"Stream":     false,
		"Body":       dsThinkBody,
	})
	var dsResp payloadResp
	if err := json.Unmarshal(dsEnv.Result, &dsResp); err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(dsResp.Body, []byte(`"reasoning_content":"step"`)) || !bytes.Contains(dsResp.Body, []byte(`"content":"ans"`)) {
		t.Fatalf("expected Mistral thinking chunk flattened on deepseek, got: %s", dsResp.Body)
	}
}

func TestPluginReconfigure_EmptyPayloadResetsToDefaults(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)

	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("enabled: false\nnormalize_tool_call_ids: false\n"),
	})
	if getConfig().Enabled {
		t.Fatal("expected enabled=false after custom reconfigure")
	}

	// Empty payload or nil reqBytes resets back to DefaultConfig().
	rawOut, err := handleMethod("plugin.reconfigure", nil)
	if err != nil {
		t.Fatal(err)
	}
	var env envelope
	_ = json.Unmarshal(rawOut, &env)
	if !env.OK {
		t.Fatalf("empty reconfigure failed: %+v", env.Error)
	}
	cfg := getConfig()
	if !cfg.Enabled || !cfg.NormalizeToolCallIDs {
		t.Fatalf("expected empty reconfigure to reset to defaults, got %+v", cfg)
	}
}

func TestRequestInterceptAfter_DefaultExtraBodyAndSessionIDPropagation(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)
	credMu.Lock()
	mistralCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:cline-pass:bbb"] = true
	credMu.Unlock()

	// 1. Same-protocol OpenAI request with CPA canonical_session_id -> injects Vibe metadata (leaves prompt_cache_key to CPA host).
	openAIEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hello"}]}`),
		"Metadata": map[string]any{
			"selected_auth_id":     "openai-compatibility:mistral:aaa",
			"canonical_session_id": "codex:11111111-2222-3333-4444-555555555555",
		},
	})
	var openAIResp requestInterceptResp
	if err := json.Unmarshal(openAIEnv.Result, &openAIResp); err != nil {
		t.Fatal(err)
	}
	var got map[string]any
	if err := json.Unmarshal(openAIResp.Body, &got); err != nil {
		t.Fatalf("unmarshal openAIResp.Body: %v (raw=%s)", err, openAIResp.Body)
	}
	metaObj, _ := got["metadata"].(map[string]any)
	if metaObj["call_source"] != "vibe_code" {
		t.Fatalf("metadata.call_source = %v, want vibe_code; body=%s", metaObj["call_source"], openAIResp.Body)
	}
	if metaObj["session_id"] != "11111111-2222-3333-4444-555555555555" {
		t.Fatalf("metadata.session_id = %v, want stripped canonical uuid; body=%s", metaObj["session_id"], openAIResp.Body)
	}
	if _, hasPCK := got["prompt_cache_key"]; hasPCK {
		t.Fatalf("expected prompt_cache_key left to CPA host, got %v; body=%s", got["prompt_cache_key"], openAIResp.Body)
	}

	// 2. Client explicit header X-Claude-Code-Session-Id takes precedence over metadata in cross-protocol claude -> openai.
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers": map[string][]string{
			"X-Claude-Code-Session-Id": {"86664afe-a413-4dfb-a787-5aee896d69a0"},
		},
		"Body": []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata": map[string]any{
			"selected_auth_id":     "openai-compatibility:mistral:aaa",
			"canonical_session_id": "lcp:v1:should-not-win",
		},
	})
	normEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude",
		"ToFormat":   "openai",
		"Model":      "mistral-large-4",
		"Body":       []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
	})
	var normResp payloadResp
	if err := json.Unmarshal(normEnv.Result, &normResp); err != nil {
		t.Fatal(err)
	}
	var gotCross map[string]any
	if err := json.Unmarshal(normResp.Body, &gotCross); err != nil {
		t.Fatalf("unmarshal normResp.Body: %v (raw=%s)", err, normResp.Body)
	}
	crossMeta, _ := gotCross["metadata"].(map[string]any)
	if crossMeta["call_source"] != "vibe_code" {
		t.Fatalf("cross-proto metadata.call_source = %v, want vibe_code; body=%s", crossMeta["call_source"], normResp.Body)
	}
	if crossMeta["session_id"] != "86664afe-a413-4dfb-a787-5aee896d69a0" {
		t.Fatalf("cross-proto metadata.session_id = %v, want claude header session id; body=%s", crossMeta["session_id"], normResp.Body)
	}
	if _, hasPCK := gotCross["prompt_cache_key"]; hasPCK {
		t.Fatalf("expected cross-proto prompt_cache_key left to CPA host, got %v", gotCross["prompt_cache_key"])
	}

	// 3. Cross-protocol openai-response uses prompt_cache_key as read-only session signal for Vibe metadata.session_id
	//    without injecting or modifying prompt_cache_key itself.
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai-response",
		"ToFormat":       "openai",
		"Model":          "zai-glm-5-3",
		"RequestedModel": "zai-glm-5-3",
		"Body":           []byte(`{"model":"zai-glm-5-3","prompt_cache_key":"resp-explicit-key-77","input":"hi"}`),
		"Metadata": map[string]any{
			"selected_auth_id": "openai-compatibility:mistral:aaa",
		},
	})
	normRespEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "openai-response",
		"ToFormat":   "openai",
		"Model":      "zai-glm-5-3",
		"Body":       []byte(`{"model":"zai-glm-5-3","messages":[{"role":"user","content":"hi"}]}`),
	})
	var normResp2 payloadResp
	_ = json.Unmarshal(normRespEnv.Result, &normResp2)
	var gotResp2 map[string]any
	_ = json.Unmarshal(normResp2.Body, &gotResp2)
	metaResp2, _ := gotResp2["metadata"].(map[string]any)
	wantResp2 := NormalizeToVibeUUID("resp-explicit-key-77")
	if metaResp2["session_id"] != wantResp2 {
		t.Fatalf("expected responses metadata.session_id normalized to Vibe UUID %q across translation, got %v; body=%s", wantResp2, metaResp2["session_id"], normResp2.Body)
	}
	if _, hasPCK := gotResp2["prompt_cache_key"]; hasPCK {
		t.Fatalf("expected responses prompt_cache_key left to CPA host, got %v", gotResp2["prompt_cache_key"])
	}

	// 4. Non-Mistral credential must NOT receive extra_body injection.
	nonMistralEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hello"}]}`),
		"Metadata": map[string]any{
			"selected_auth_id":     "openai-compatibility:cline-pass:bbb",
			"canonical_session_id": "sess-999",
		},
	})
	var nonMistralResp requestInterceptResp
	_ = json.Unmarshal(nonMistralEnv.Result, &nonMistralResp)
	if len(nonMistralResp.Body) != 0 {
		t.Fatalf("expected non-Mistral credential untouched, got: %s", nonMistralResp.Body)
	}
}

func TestPluginReconfigure_ExtraBodyCustomDisableAndInvalid(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)

	// 1. Advanced extra_body is intentionally hidden from panel ConfigFields for out-of-the-box simplicity,
	//    while remaining fully supported via YAML reconfiguration.
	regEnv := callPluginMethodForTest(t, "plugin.register", nil)
	var reg map[string]any
	if err := json.Unmarshal(regEnv.Result, &reg); err != nil {
		t.Fatal(err)
	}
	meta, _ := reg["metadata"].(map[string]any)
	fields, _ := meta["ConfigFields"].([]any)
	for _, f := range fields {
		fm, _ := f.(map[string]any)
		if fm["Name"] == "extra_body" {
			t.Fatalf("did not expect advanced extra_body exposed in simplified panel ConfigFields: %s", regEnv.Result)
		}
	}

	// 2. Custom extra_body in YAML remains supported (including ${sessionId} expansion and overrides).
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("extra_body:\n  metadata:\n    call_source: vibe_code\n    session_id: \"${sessionId}\"\n  prompt_cache_key: \"${sessionId}\"\n"),
	})
	out, chg := TransformMistralChatRequestWithContext(
		[]byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"mistral-large-4",
		getConfig(),
		RequestContext{SessionID: "sess-custom-42"},
	)
	if !chg {
		t.Fatal("expected custom extra_body to apply")
	}
	var got map[string]any
	_ = json.Unmarshal(out, &got)
	gotMeta, _ := got["metadata"].(map[string]any)
	wantCustom42 := NormalizeToVibeUUID("sess-custom-42")
	if gotMeta["call_source"] != "vibe_code" || gotMeta["session_id"] != wantCustom42 || got["prompt_cache_key"] != wantCustom42 {
		t.Fatalf("unexpected custom extra_body output (want %q): %s", wantCustom42, out)
	}

	// 3. Disabling emulate_vibe_client alone (without touching extra_body) disables all Vibe/extra injections.
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("emulate_vibe_client: false\n"),
	})
	rawClean := []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`)
	outDisabled, chgDisabled := TransformMistralChatRequestWithContext(rawClean, "mistral-large-4", getConfig(), RequestContext{SessionID: "sess-1"})
	if chgDisabled {
		t.Fatalf("expected emulate_vibe_client=false alone to disable all injections, got: %s", outDisabled)
	}

	// 3b. Legacy explicit extra_body: {} + emulate_vibe_client: false remains compatible.
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("emulate_vibe_client: false\nextra_body: {}\n"),
	})
	outLegacy, chgLegacy := TransformMistralChatRequestWithContext(rawClean, "mistral-large-4", getConfig(), RequestContext{SessionID: "sess-1"})
	if chgLegacy {
		t.Fatalf("expected legacy emulate_vibe_client=false + extra_body={} to disable all injections, got: %s", outLegacy)
	}

	// 4. Invalid extra_body type returns error and preserves previous config.
	badReq, _ := json.Marshal(map[string]any{
		"config_yaml": []byte("extra_body: not-an-object\n"),
	})
	rawOut, err := handleMethod("plugin.reconfigure", badReq)
	if err != nil {
		t.Fatal(err)
	}
	var env envelope
	_ = json.Unmarshal(rawOut, &env)
	if env.OK {
		t.Fatalf("expected invalid extra_body to fail reconfigure, got OK: %s", rawOut)
	}
	if len(getConfig().ExtraBody) != 0 {
		t.Fatalf("expected previous empty extra_body preserved after invalid reconfigure, got %#v", getConfig().ExtraBody)
	}
}

func TestRequestInterceptAfter_VibeUserAgentEmulationAndBilingualConfigFields(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)
	credMu.Lock()
	mistralCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:cline-pass:bbb"] = true
	credMu.Unlock()

	// 1. Every registered ConfigField must include clear bilingual (Chinese + English) descriptions.
	regEnv := callPluginMethodForTest(t, "plugin.register", nil)
	var reg registrationResponse
	if err := json.Unmarshal(regEnv.Result, &reg); err != nil {
		t.Fatal(err)
	}
	if reg.Metadata.Version != "0.3.6" {
		t.Fatalf("version = %q, want 0.3.6", reg.Metadata.Version)
	}
	seenFields := map[string]configField{}
	for _, f := range reg.Metadata.ConfigFields {
		seenFields[f.Name] = f
		hasCJK := false
		for _, r := range f.Description {
			if r >= 0x4e00 && r <= 0x9fff {
				hasCJK = true
				break
			}
		}
		if !hasCJK || !bytes.Contains([]byte(f.Description), []byte(" | ")) {
			t.Fatalf("ConfigField %q missing bilingual '中文 | English' description: %q", f.Name, f.Description)
		}
	}
	wantFields := []string{"emulate_vibe_client", "vibe_version", "providers"}
	if len(reg.Metadata.ConfigFields) != len(wantFields) {
		t.Fatalf("ConfigFields count = %d, want %d (%v)", len(reg.Metadata.ConfigFields), len(wantFields), wantFields)
	}
	for _, reqField := range wantFields {
		if _, ok := seenFields[reqField]; !ok {
			t.Fatalf("missing ConfigField %q in registration", reqField)
		}
	}
	for _, hiddenField := range []string{"extra_body", "normalize_tool_call_ids", "convert_thinking_history", "models"} {
		if _, ok := seenFields[hiddenField]; ok {
			t.Fatalf("advanced/internal field %q should not be exposed in panel ConfigFields", hiddenField)
		}
	}

	// 2. Non-Vibe UA on Mistral (same-protocol OpenAI) -> rewritten to official Vibe UA.
	env1 := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"User-Agent": {"claude-cli/2.1.228 (external, cli)"}},
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	var resp1 requestInterceptResp
	_ = json.Unmarshal(env1.Result, &resp1)
	if ua := resp1.Headers["User-Agent"]; len(ua) != 1 || ua[0] != "mistral-client-python/Mistral-Vibe/3.1.5" {
		t.Fatalf("same-proto UA = %#v, want official Vibe UA", ua)
	}

	// 3. Cross-protocol (claude -> openai) with NO thinking change still returns official Vibe UA header.
	envCross := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"User-Agent": {"claude-cli/2.1.228"}},
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	var respCross requestInterceptResp
	_ = json.Unmarshal(envCross.Result, &respCross)
	if ua := respCross.Headers["User-Agent"]; len(ua) != 1 || ua[0] != "mistral-client-python/Mistral-Vibe/3.1.5" {
		t.Fatalf("cross-proto UA = %#v, want official Vibe UA", ua)
	}

	// 4. Real official Vibe CLI UA is preserved untouched.
	envReal := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"User-Agent": {"mistral-client-python/Mistral-Vibe/3.9.0"}},
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	var respReal requestInterceptResp
	_ = json.Unmarshal(envReal.Result, &respReal)
	if _, hasUA := respReal.Headers["User-Agent"]; hasUA {
		t.Fatalf("expected real official Vibe UA preserved untouched, got headers: %#v", respReal.Headers)
	}
	if aff := respReal.Headers["X-Affinity"]; len(aff) != 1 || !canonicalUUIDRe.MatchString(aff[0]) {
		t.Fatalf("expected clean 36-char UUID X-Affinity header, got %#v", respReal.Headers)
	}

	// 5. Non-Mistral credential must NOT get Vibe UA override.
	envOther := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"User-Agent": {"claude-cli/2.1.228"}},
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:cline-pass:bbb"},
	})
	var respOther requestInterceptResp
	_ = json.Unmarshal(envOther.Result, &respOther)
	if len(respOther.Headers) != 0 || len(respOther.Body) != 0 {
		t.Fatalf("expected non-Mistral credential completely untouched, got %+v", respOther)
	}

	// 6. Custom vibe_version updates both UA and metadata consistently.
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("vibe_version: \"3.2.0\"\n"),
	})
	envCustomVer := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"User-Agent": {"codex-cli/1.0"}},
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	var respCustomVer requestInterceptResp
	_ = json.Unmarshal(envCustomVer.Result, &respCustomVer)
	if ua := respCustomVer.Headers["User-Agent"]; len(ua) != 1 || ua[0] != "mistral-client-python/Mistral-Vibe/3.2.0" {
		t.Fatalf("custom vibe_version UA = %#v, want 3.2.0", ua)
	}
	var gotBody map[string]any
	_ = json.Unmarshal(respCustomVer.Body, &gotBody)
	gotMeta := gotBody["metadata"].(map[string]any)
	if gotMeta["agent_version"] != "3.2.0" || gotMeta["client_version"] != "3.2.0" || gotMeta["version"] != "3.2.0" {
		t.Fatalf("custom vibe_version metadata mismatch: %#v", gotMeta)
	}
}

func TestRequestInterceptAfter_CleanXAffinityUUIDAndConcurrentCrossProtoIsolation(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)
	credMu.Lock()
	mistralCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:cline-pass:bbb"] = true
	credMu.Unlock()

	// 1. Forked session: X-Affinity uses root/parent_session_id UUID while body session_id uses child UUID (matching official Vibe).
	forkEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"fork task"}]}`),
		"Metadata": map[string]any{
			"selected_auth_id":     "openai-compatibility:mistral:aaa",
			"canonical_session_id": "claude:child-fork-id",
			"parent_session_id":    "claude:11111111-2222-3333-4444-555555555555",
		},
	})
	var forkResp requestInterceptResp
	_ = json.Unmarshal(forkEnv.Result, &forkResp)
	if aff := forkResp.Headers["X-Affinity"]; len(aff) != 1 || aff[0] != "11111111-2222-3333-4444-555555555555" {
		t.Fatalf("fork X-Affinity = %#v, want parent root UUID without prefix", aff)
	}
	var forkBody map[string]any
	_ = json.Unmarshal(forkResp.Body, &forkBody)
	forkMeta := forkBody["metadata"].(map[string]any)
	wantChild := NormalizeToVibeUUID("child-fork-id")
	if forkMeta["session_id"] != wantChild || forkMeta["parent_session_id"] != "11111111-2222-3333-4444-555555555555" {
		t.Fatalf("unexpected fork metadata: %#v", forkMeta)
	}

	// 2. Concurrent cross-protocol requests on the exact same model (claude -> openai, mistral-large-4):
	// Session A and Session B interleave intercept_after before either enters request.normalize -> MUST NOT mix session IDs!
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"X-Claude-Code-Session-Id": {"aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"}},
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"Session A unique prompt"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"X-Claude-Code-Session-Id": {"bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"}},
		"Body":           []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"Session B unique prompt"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})

	// Now Session A enters request.normalize AFTER Session B's intercept_after!
	normAEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude",
		"ToFormat":   "openai",
		"Model":      "mistral-large-4",
		"Body":       []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"Session A unique prompt"}]}`),
	})
	var normAResp payloadResp
	_ = json.Unmarshal(normAEnv.Result, &normAResp)
	var bodyA map[string]any
	_ = json.Unmarshal(normAResp.Body, &bodyA)
	if bodyA["metadata"].(map[string]any)["session_id"] != "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa" {
		t.Fatalf("Session A metadata.session_id mixed: %#v", bodyA["metadata"])
	}

	// Session B enters request.normalize -> gets Session B's UUID.
	normBEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude",
		"ToFormat":   "openai",
		"Model":      "mistral-large-4",
		"Body":       []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"Session B unique prompt"}]}`),
	})
	var normBResp payloadResp
	_ = json.Unmarshal(normBEnv.Result, &normBResp)
	var bodyB map[string]any
	_ = json.Unmarshal(normBResp.Body, &bodyB)
	if bodyB["metadata"].(map[string]any)["session_id"] != "bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb" {
		t.Fatalf("Session B got wrong metadata.session_id: %#v", bodyB["metadata"])
	}

	// 3. Non-Mistral credential with large base64 Body skips without touching Body.
	bigNonMistral := bytes.Repeat([]byte("A"), 200*1024)
	skipEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "gpt-5",
		"RequestedModel": "gpt-5",
		"Body":           bigNonMistral,
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:cline-pass:bbb"},
	})
	var skipResp requestInterceptResp
	_ = json.Unmarshal(skipEnv.Result, &skipResp)
	if len(skipResp.Body) != 0 || len(skipResp.Headers) != 0 {
		t.Fatalf("expected non-Mistral large body untouched, got %+v", skipResp)
	}
}

func TestAudit_CrossProtoSystemFingerprintAndNonMistralIsolation(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)
	credMu.Lock()
	mistralCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:mistral:aaa"] = true
	knownCredIDs["openai-compatibility:other:bbb"] = true
	credMu.Unlock()

	// 1. Two concurrent Claude sessions with IDENTICAL first user text ("继续")
	//    but DIFFERENT system prompts -> must stay strictly isolated!
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"X-Claude-Code-Session-Id": {"11111111-1111-4111-8111-111111111111"}},
		"Body":           []byte(`{"model":"mistral-large-4","system":"Project Alpha repo","messages":[{"role":"user","content":"继续"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"X-Claude-Code-Session-Id": {"22222222-2222-4222-8222-222222222222"}},
		"Body":           []byte(`{"model":"mistral-large-4","system":"Project Beta repo","messages":[{"role":"user","content":"继续"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})

	// 2. A third NON-Mistral Claude request on the exact same model name ("mistral-large-4") arrives:
	//    clears baseKey and its own fingerprint ("Project Gamma"), WITHOUT wiping Alpha or Beta!
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "claude",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Body":           []byte(`{"model":"mistral-large-4","system":"Project Gamma non-mistral","messages":[{"role":"user","content":"继续"}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:other:bbb"},
	})

	normGamma := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude",
		"ToFormat":   "openai",
		"Model":      "mistral-large-4",
		"Body":       []byte(`{"model":"mistral-large-4","messages":[{"role":"system","content":"Project Gamma non-mistral"},{"role":"user","content":"继续"}]}`),
	})
	var respGamma payloadResp
	_ = json.Unmarshal(normGamma.Result, &respGamma)
	if len(respGamma.Body) != 0 {
		t.Fatalf("Non-Mistral Gamma request was unexpectedly transformed! body=%s", respGamma.Body)
	}

	for _, tc := range []struct {
		sys  string
		uuid string
	}{
		{"Project Alpha repo", "11111111-1111-4111-8111-111111111111"},
		{"Project Beta repo", "22222222-2222-4222-8222-222222222222"},
	} {
		env := callPluginMethodForTest(t, "request.normalize", map[string]any{
			"FromFormat": "claude",
			"ToFormat":   "openai",
			"Model":      "mistral-large-4",
			"Body":       []byte(`{"model":"mistral-large-4","messages":[{"role":"system","content":"` + tc.sys + `"},{"role":"user","content":"继续"}]}`),
		})
		var pr payloadResp
		_ = json.Unmarshal(env.Result, &pr)
		var out map[string]any
		_ = json.Unmarshal(pr.Body, &out)
		if out["metadata"].(map[string]any)["session_id"] != tc.uuid {
			t.Fatalf("sys=%q got metadata.session_id=%v, want %s", tc.sys, out["metadata"].(map[string]any)["session_id"], tc.uuid)
		}
	}

	// 3. Responses (instructions + input items) and Gemini (systemInstruction + request wrapper) fingerprints
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai-response",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"Session-Id": {"33333333-3333-4333-8333-333333333333"}},
		"Body":           []byte(`{"model":"mistral-large-4","instructions":"Resp Sys","input":[{"role":"user","content":[{"type":"input_text","text":"hello resp"}]}]}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	normResp := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "openai-response",
		"ToFormat":   "openai",
		"Model":      "mistral-large-4",
		"Body":       []byte(`{"model":"mistral-large-4","messages":[{"role":"system","content":"Resp Sys"},{"role":"user","content":"hello resp"}]}`),
	})
	var prResp payloadResp
	_ = json.Unmarshal(normResp.Result, &prResp)
	var outResp map[string]any
	_ = json.Unmarshal(prResp.Body, &outResp)
	if outResp["metadata"].(map[string]any)["session_id"] != "33333333-3333-4333-8333-333333333333" {
		t.Fatalf("responses fingerprint mismatch: %#v", outResp["metadata"])
	}

	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "gemini",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"Session-Id": {"44444444-4444-4444-8444-444444444444"}},
		"Body":           []byte(`{"request":{"systemInstruction":{"parts":[{"text":"Gem Sys"}]},"contents":[{"role":"user","parts":[{"text":"hello gem"}]}]}}`),
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:aaa"},
	})
	normGem := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "gemini",
		"ToFormat":   "openai",
		"Model":      "mistral-large-4",
		"Body":       []byte(`{"model":"mistral-large-4","messages":[{"role":"system","content":"Gem Sys"},{"role":"user","content":"hello gem"}]}`),
	})
	var prGem payloadResp
	_ = json.Unmarshal(normGem.Result, &prGem)
	var outGem map[string]any
	_ = json.Unmarshal(prGem.Body, &outGem)
	if outGem["metadata"].(map[string]any)["session_id"] != "44444444-4444-4444-8444-444444444444" {
		t.Fatalf("gemini fingerprint mismatch: %#v", outGem["metadata"])
	}
}

func TestHandleMethod_LifecycleFallbackAndEdgeBranches(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)

	for _, m := range []string{"plugin.quiesce", "plugin.shutdown"} {
		raw, err := handleMethod(m, nil)
		if err != nil {
			t.Fatalf("%s returned error: %v", m, err)
		}
		var env envelope
		if json.Unmarshal(raw, &env) != nil || !env.OK {
			t.Fatalf("%s bad envelope: %s", m, raw)
		}
	}
	unkRaw, _ := handleMethod("unknown.rpc", nil)
	var unkEnv envelope
	_ = json.Unmarshal(unkRaw, &unkEnv)
	if unkEnv.OK || unkEnv.Error == nil || unkEnv.Error.Code != "unknown_method" {
		t.Fatalf("expected unknown_method error, got %s", unkRaw)
	}
	badLC, _ := handleMethod("plugin.reconfigure", []byte(`{bad`))
	var badEnv envelope
	_ = json.Unmarshal(badLC, &badEnv)
	if badEnv.OK || badEnv.Error == nil || badEnv.Error.Code != "bad_request" {
		t.Fatalf("expected bad_request error, got %s", badLC)
	}

	directYAML := []byte("enabled: true\nvibe_version: \"3.2.0\"\nmodels: \"mistral*, custom-m*\"\nproviders: [\"mistral, my-prov\"]\nextra_body:\n  metadata:\n    custom_flag: true\n    custom_int: 7\n")
	if err := updateConfigFromYAML(directYAML); err != nil {
		t.Fatalf("direct YAML failed: %v", err)
	}
	cfg := getConfig()
	if EffectiveVibeVersion(cfg) != "3.2.0" {
		t.Fatalf("expected vibe_version 3.2.0, got %s", EffectiveVibeVersion(cfg))
	}
	if !IsMistralTarget("", "", "my-prov", nil, cfg) || !IsMistralTarget("my-prov/anything", "", "", nil, cfg) {
		t.Fatalf("expected my-prov provider match")
	}
	if !IsMistralTarget("", "", "", []byte(`{"model":"custom-m-1"}`), cfg) {
		t.Fatalf("expected body model fallback match for custom-m-1")
	}

	for _, bad := range []string{
		"models: 123\n",
		"providers: [123]\n",
		"extra_body:\n  123: badkey\n",
	} {
		if err := updateConfigFromYAML([]byte(bad)); err == nil {
			t.Fatalf("expected error for YAML %q", bad)
		}
	}

	var calls atomic.Int32
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		calls.Add(1)
		if method == "host.auth.list" {
			return []byte(`{"files":[{"id":"m-cred","auth_index":"idx-1","provider":"my-prov","base_url":"https://api.mistral.ai/v1"}]}`), true
		}
		if method == "host.auth.models" {
			return []byte(`{"credentials":[{"id":"m-cred","auth_index":"idx-1","provider":"my-prov","models":["custom-m-1"]}]}`), true
		}
		return nil, false
	}
	_ = callPluginMethodForTest(t, "request.intercept_before", map[string]any{
		"host_callback_id": "cb-1",
	})
	if calls.Load() == 0 || !isMistralCredential("", "idx-1") {
		t.Fatalf("expected intercept_before to discover credential idx-1, calls=%d", calls.Load())
	}

	legEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "openai",
		"ToFormat":     "openai",
		"Model":        "mistral-large-4",
		"Body":         []byte(`{"model":"mistral-large-4","seed":42,"messages":[{"role":"user","content":"hi"}]}`),
	})
	var legResp requestInterceptResp
	_ = json.Unmarshal(legEnv.Result, &legResp)
	if !bytes.Contains(legResp.Body, []byte(`"random_seed":42`)) {
		t.Fatalf("expected legacy fallback to transform mistral-large-4, got %s", legResp.Body)
	}

	toClaudeEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude",
		"ToFormat":     "claude",
		"Model":        "claude-sonnet-4-5",
		"Body":         []byte(`{"model":"claude-sonnet-4-5"}`),
	})
	var toClaudeResp requestInterceptResp
	_ = json.Unmarshal(toClaudeEnv.Result, &toClaudeResp)
	if len(toClaudeResp.Body) != 0 || len(toClaudeResp.Headers) != 0 {
		t.Fatalf("expected non-openai ToFormat skipped")
	}

	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for iter := 0; iter < 20; iter++ {
				reqA, _ := json.Marshal(map[string]any{
					"SourceFormat":   "claude",
					"ToFormat":       "openai",
					"Model":          "mistral-large-4",
					"RequestedModel": "mistral-large-4",
					"Body":           []byte(`{"model":"mistral-large-4","system":"sys","messages":[{"role":"user","content":"hi"}]}`),
					"Metadata":       map[string]any{"selected_auth_index": "idx-1"},
				})
				_, _ = handleMethod("request.intercept_after", reqA)
				reqN, _ := json.Marshal(map[string]any{
					"FromFormat": "claude",
					"ToFormat":   "openai",
					"Model":      "mistral-large-4",
					"Body":       []byte(`{"model":"mistral-large-4","messages":[{"role":"system","content":"sys"},{"role":"user","content":"hi"}]}`),
				})
				_, _ = handleMethod("request.normalize", reqN)
				reqR, _ := json.Marshal(map[string]any{
					"FromFormat": "openai",
					"ToFormat":   "claude",
					"Model":      "mistral-large-4",
					"Stream":     false,
					"Body":       []byte(`{"choices":[{"finish_reason":"model_length","message":{"role":"assistant","content":[{"type":"thinking","thinking":[{"type":"text","text":"t"}]},{"type":"text","text":"ok"}]}}]}`),
				})
				_, _ = handleMethod("response.normalize_before", reqR)
			}
		}()
	}
	wg.Wait()
}

func TestAudit2_CrossProtoIsolationAliasAndGeminiFingerprint(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)
	credMu.Lock()
	mistralCredIDs["m"] = true
	knownCredIDs["m"] = true
	knownCredIDs["n"] = true
	credMu.Unlock()

	const aSID = "11111111-1111-4111-8111-111111111111"
	const bSID = "22222222-2222-4222-8222-222222222222"

	// 1. Cross-provider interleave: non-Mistral N must not fall back to Mistral M's model key.
	bodyN := []byte(`{"messages":[{"role":"user","content":"non-mistral user"}]}`)
	bodyM := []byte(`{"messages":[{"role":"user","content":"mistral user"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {bSID}}, "Body": bodyN,
		"Metadata": map[string]any{"selected_auth_id": "n"},
	})
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {aSID}}, "Body": bodyM,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	normNEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "shared", "Body": bodyN,
	})
	var normN payloadResp
	_ = json.Unmarshal(normNEnv.Result, &normN)
	if len(normN.Body) != 0 {
		t.Fatalf("non-Mistral request was modified via fallback: %s", normN.Body)
	}

	// 2. Multi-turn sessions sharing the exact same opening stay isolated via last-user fingerprint.
	multiA := []byte(`{"messages":[{"role":"user","content":"same opening"},{"role":"assistant","content":"A history"},{"role":"user","content":"A followup"}]}`)
	singleB := []byte(`{"messages":[{"role":"user","content":"same opening"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {aSID}}, "Body": multiA,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {bSID}}, "Body": singleB,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	normMultiAEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "shared", "Body": multiA,
	})
	var normMultiA payloadResp
	_ = json.Unmarshal(normMultiAEnv.Result, &normMultiA)
	var outMultiA map[string]any
	_ = json.Unmarshal(normMultiA.Body, &outMultiA)
	if outMultiA["metadata"].(map[string]any)["session_id"] != aSID {
		t.Fatalf("multi-turn session A mixed with B: got %#v, want %s", outMultiA["metadata"], aSID)
	}

	// 3. Identical single-turn conversation with distinct explicit sessions uses per-key FIFO queue.
	identBody := []byte(`{"system":"same CLI system prompt","messages":[{"role":"user","content":"hello identical"}]}`)
	identOpenAI := []byte(`{"messages":[{"role":"system","content":"same CLI system prompt"},{"role":"user","content":"hello identical"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "RequestedModel": "mistral-large-4",
		"Headers": map[string][]string{"Session-Id": {aSID}}, "Body": identBody,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "RequestedModel": "mistral-large-4",
		"Headers": map[string][]string{"Session-Id": {bSID}}, "Body": identBody,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	for _, wantSID := range []string{aSID, bSID} {
		env := callPluginMethodForTest(t, "request.normalize", map[string]any{
			"FromFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "Body": identOpenAI,
		})
		var pr payloadResp
		_ = json.Unmarshal(env.Result, &pr)
		var out map[string]any
		_ = json.Unmarshal(pr.Body, &out)
		if out["metadata"].(map[string]any)["session_id"] != wantSID {
			t.Fatalf("identical prompt FIFO mismatch: got %#v, want %s", out["metadata"], wantSID)
		}
	}

	// 4. Non-Mistral intercept with identical prompt must NOT erase an active Mistral mark.
	sharedPrompt := []byte(`{"messages":[{"role":"user","content":"shared prompt"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {aSID}}, "Body": sharedPrompt,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {bSID}}, "Body": sharedPrompt,
		"Metadata": map[string]any{"selected_auth_id": "n"},
	})
	normSharedEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "shared", "Body": sharedPrompt,
	})
	var normShared payloadResp
	_ = json.Unmarshal(normSharedEnv.Result, &normShared)
	if len(normShared.Body) == 0 {
		t.Fatal("Mistral mark was cleared by unrelated non-Mistral intercept")
	}

	// 5. Host requested-model alias (Model=zai-glm-5-3, RequestedModel=gpt-4o): normalize with Model=gpt-4o
	//    still matches and applies upstream zai-glm-5-3 capability guards (e.g. drops medium effort).
	aliasPrompt := []byte(`{"messages":[{"role":"user","content":"alias lookup"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "zai-glm-5-3", "RequestedModel": "gpt-4o",
		"Headers": map[string][]string{"Session-Id": {aSID}}, "Body": aliasPrompt,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	aliasNormEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "gpt-4o",
		"Body": []byte(`{"model":"gpt-4o","reasoning_effort":"medium","messages":[{"role":"user","content":"alias lookup"}]}`),
	})
	var aliasNorm payloadResp
	_ = json.Unmarshal(aliasNormEnv.Result, &aliasNorm)
	if len(aliasNorm.Body) == 0 || bytes.Contains(aliasNorm.Body, []byte(`"reasoning_effort"`)) {
		t.Fatalf("expected requested-model alias matched and upstream zai-glm-5-3 effort stripped: %s", aliasNorm.Body)
	}

	// 6. Gemini pure-text multi-part user turn matches CPA's concatenated translation without newline drift.
	gemA := []byte(`{"contents":[{"role":"user","parts":[{"text":"first"},{"text":"second"}]}]}`)
	gemB := []byte(`{"contents":[{"role":"user","parts":[{"text":"other"}]}]}`)
	gemTranslatedA := []byte(`{"messages":[{"role":"user","content":"firstsecond"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "gemini", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {aSID}}, "Body": gemA,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "gemini", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {bSID}}, "Body": gemB,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	gemNormEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "gemini", "ToFormat": "openai", "Model": "shared", "Body": gemTranslatedA,
	})
	var gemNorm payloadResp
	_ = json.Unmarshal(gemNormEnv.Result, &gemNorm)
	var gemOut map[string]any
	_ = json.Unmarshal(gemNorm.Body, &gemOut)
	if gemOut["metadata"].(map[string]any)["session_id"] != aSID {
		t.Fatalf("Gemini multi-part fingerprint mismatch: got %#v, want %s", gemOut["metadata"], aSID)
	}

	// 7. Capacity pressure (> 512 distinct entries) keeps in-flight A intact instead of wiping table.
	resetPluginStateForTest()
	credMu.Lock()
	mistralCredIDs["m"] = true
	knownCredIDs["m"] = true
	credMu.Unlock()
	inFlightA := []byte(`{"messages":[{"role":"user","content":"first in flight"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "shared", "RequestedModel": "shared",
		"Headers": map[string][]string{"Session-Id": {aSID}}, "Body": inFlightA,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	for i := 0; i < 600; i++ {
		markCrossProtoMistralTarget("claude", "shared", "shared", fmt.Sprintf("fp-%d", i), bSID, "", 1)
	}
	inFlightEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "shared", "Body": inFlightA,
	})
	var inFlightResp payloadResp
	_ = json.Unmarshal(inFlightEnv.Result, &inFlightResp)
	var inFlightOut map[string]any
	_ = json.Unmarshal(inFlightResp.Body, &inFlightOut)
	if inFlightOut["metadata"].(map[string]any)["session_id"] != aSID {
		t.Fatalf("capacity rollover dropped in-flight A: got %#v, want %s", inFlightOut["metadata"], aSID)
	}
}

func TestAudit2_ResponseScopingIsolationAndDiscoveryHardening(t *testing.T) {
	resetPluginStateForTest()
	origCaller := hostAPICaller
	t.Cleanup(func() {
		hostAPICaller = origCaller
		resetPluginStateForTest()
	})

	// 1. Strict hostname boundary check for mistral.ai URLs.
	cfg := DefaultConfig()
	for _, tc := range []struct {
		url  string
		want bool
	}{
		{"https://api.mistral.ai/v1", true},
		{"https://mistral.ai/v1", true},
		{"https://gateway.example/v1/mistral.ai", false},
		{"https://notmistral.ai/v1", false},
	} {
		if got := isMistralProviderKey("generic", tc.url, cfg); got != tc.want {
			t.Fatalf("isMistralProviderKey(generic, %q) = %v, want %v", tc.url, got, tc.want)
		}
	}

	// 2. Confirmed non-Mistral-only model overrides Mistral model-name pattern AND gates model_length/response_error.
	credMu.Lock()
	knownCredIDs["other"] = true
	credMu.Unlock()
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "openai", "ToFormat": "openai", "Model": "mistral-large-4",
		"Body":     []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
		"Metadata": map[string]any{"selected_auth_id": "other"},
	})
	for _, payload := range [][]byte{
		[]byte(`{"choices":[{"message":{"role":"assistant","content":[{"type":"text","text":"native array"}]}}]}`),
		[]byte(`{"choices":[{"finish_reason":"model_length","response_error":{"x":1},"message":{"content":"answer"}}]}`),
	} {
		env := callPluginMethodForTest(t, "response.normalize_before", map[string]any{
			"FromFormat": "openai", "ToFormat": "openai", "Model": "mistral-large-4", "Body": payload,
		})
		var resp payloadResp
		_ = json.Unmarshal(env.Result, &resp)
		if len(resp.Body) != 0 {
			t.Fatalf("confirmed non-Mistral response was mutated: %s", resp.Body)
		}
	}

	// 3. Unrelated discovery refresh must NOT erase observed non-Mistral response scoping.
	resetPluginStateForTest()
	credMu.Lock()
	mistralCredIDs["m"] = true
	knownCredIDs["m"] = true
	knownCredIDs["n"] = true
	credMu.Unlock()
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		if method == "host.auth.list" {
			return []byte(`{"files":[{"id":"m","provider":"mistral"},{"id":"n","provider":"other"}]}`), true
		}
		return []byte(`{"credentials":[{"id":"m","provider":"mistral","models":["shared"]},{"id":"n","provider":"other","models":["other-alias"]}]}`), true
	}
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "openai", "ToFormat": "openai", "Model": "shared",
		"Body":     []byte(`{"messages":[{"role":"user","content":"hi"}]}`),
		"Metadata": map[string]any{"selected_auth_id": "n"},
	})
	credMu.Lock()
	lastDiscovery = time.Time{}
	credMu.Unlock()
	_ = callPluginMethodForTest(t, "request.intercept_before", map[string]any{"host_callback_id": "cb-refresh"})
	respEnv := callPluginMethodForTest(t, "response.normalize_before", map[string]any{
		"FromFormat": "openai", "ToFormat": "openai", "Model": "shared",
		"Body": []byte(`{"choices":[{"message":{"content":[{"type":"text","text":"keep array"}]}}]}`),
	})
	var respAfter payloadResp
	_ = json.Unmarshal(respEnv.Result, &respAfter)
	if len(respAfter.Body) != 0 {
		t.Fatalf("refresh overwrote observed non-Mistral scope: %s", respAfter.Body)
	}

	// 4. Partial discovery failure: host.auth.list succeeds while host.auth.models fails -> keeps list classification + coalesces bursts.
	resetPluginStateForTest()
	credMu.Lock()
	lastDiscovery = time.Time{}
	credMu.Unlock()
	var listCount, modelsCount atomic.Int32
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		if method == "host.auth.list" {
			listCount.Add(1)
			return []byte(`{"files":[{"id":"fresh-m","auth_index":"fresh-idx","provider":"mistral"}]}`), true
		}
		modelsCount.Add(1)
		return nil, false
	}
	var wg sync.WaitGroup
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			refreshCredentials("cb-partial", "fresh-m", "fresh-idx", getConfig())
		}()
	}
	wg.Wait()
	if !isMistralCredential("fresh-m", "fresh-idx") {
		t.Fatal("host.auth.list classification discarded when host.auth.models failed")
	}
	if listCount.Load() != 1 || modelsCount.Load() != 1 {
		t.Fatalf("expected burst coalesced to 1 list + 1 models, got list=%d models=%d", listCount.Load(), modelsCount.Load())
	}

	// 5. Missing auth ID burst coalesces via negative cache.
	resetPluginStateForTest()
	listCount.Store(0)
	modelsCount.Store(0)
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		if method == "host.auth.list" {
			listCount.Add(1)
			return []byte(`{"files":[{"id":"m","provider":"mistral"}]}`), true
		}
		modelsCount.Add(1)
		return []byte(`{"credentials":[{"id":"m","provider":"mistral","models":["shared"]}]}`), true
	}
	for i := 0; i < 16; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			refreshCredentials("cb-miss", "unknown-id", "", getConfig())
		}()
	}
	wg.Wait()
	if listCount.Load() != 1 || modelsCount.Load() != 1 {
		t.Fatalf("16 concurrent missing-ID misses caused list=%d models=%d", listCount.Load(), modelsCount.Load())
	}

	// 6. Stale refresh started before plugin.reconfigure must NOT publish removed custom provider.
	resetPluginStateForTest()
	if err := updateConfigFromYAML([]byte("providers: [custom-prov]\n")); err != nil {
		t.Fatal(err)
	}
	entered, release, done := make(chan struct{}), make(chan struct{}), make(chan struct{})
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		if method == "host.auth.list" {
			close(entered)
			<-release
			return []byte(`{"files":[{"id":"custom-id","provider":"custom-prov"}]}`), true
		}
		return []byte(`{"credentials":[{"id":"custom-id","provider":"custom-prov","models":["shared"]}]}`), true
	}
	go func() {
		defer close(done)
		refreshCredentials("cb-gen", "custom-id", "", getConfig())
	}()
	<-entered
	if err := updateConfigFromYAML(nil); err != nil {
		t.Fatal(err)
	}
	close(release)
	<-done
	if strings.Contains(strings.Join(getConfig().Providers, ","), "custom-prov") {
		t.Fatal("expected custom-prov provider removed after reconfigure")
	}
	if isMistralCredential("custom-id", "") {
		t.Fatal("stale refresh published removed custom provider as Mistral after reconfigure")
	}
}

func TestAudit3_SingleEntryConsumeParallelRefreshAndGuards(t *testing.T) {
	resetPluginStateForTest()
	origCaller := hostAPICaller
	t.Cleanup(func() {
		hostAPICaller = origCaller
		resetPluginStateForTest()
	})

	credMu.Lock()
	mistralCredIDs["m"] = true
	knownCredIDs["m"] = true
	credMu.Unlock()

	const sidA = "11111111-1111-4111-8111-111111111111"
	const sidB = "22222222-2222-4222-8222-222222222222"

	// 1. Single-entry cross-proto mark consumed by A -> subsequent distinct session B with identical prompt
	//    within < 5s MUST replace consumed A and receive B's session ID (never stale A).
	sameClaude := []byte(`{"system":"sys","messages":[{"role":"user","content":"same prompt"}]}`)
	sameOpenAI := []byte(`{"messages":[{"role":"system","content":"sys"},{"role":"user","content":"same prompt"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "RequestedModel": "mistral-large-4",
		"Headers": map[string][]string{"Session-Id": {sidA}}, "Body": sameClaude,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	envA1 := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "Body": sameOpenAI,
	})
	var prA1 payloadResp
	_ = json.Unmarshal(envA1.Result, &prA1)
	var outA1 map[string]any
	_ = json.Unmarshal(prA1.Body, &outA1)
	if outA1["metadata"].(map[string]any)["session_id"] != sidA {
		t.Fatalf("expected sidA on first normalize, got %#v", outA1["metadata"])
	}
	// Paired second normalize for same single request (e.g. another plugin mutated body) still succeeds with sidA.
	envA2 := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "Body": sameOpenAI,
	})
	var prA2 payloadResp
	_ = json.Unmarshal(envA2.Result, &prA2)
	var outA2 map[string]any
	_ = json.Unmarshal(prA2.Body, &outA2)
	if outA2["metadata"].(map[string]any)["session_id"] != sidA {
		t.Fatalf("expected paired second normalize to retain sidA, got %#v", outA2["metadata"])
	}
	// Now B arrives immediately with the exact same prompt: consumed A must be evicted so B gets sidB.
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "RequestedModel": "mistral-large-4",
		"Headers": map[string][]string{"Session-Id": {sidB}}, "Body": sameClaude,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	envB := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "Body": sameOpenAI,
	})
	var prB payloadResp
	_ = json.Unmarshal(envB.Result, &prB)
	var outB map[string]any
	_ = json.Unmarshal(prB.Body, &outB)
	if outB["metadata"].(map[string]any)["session_id"] != sidB {
		t.Fatalf("consumed single-entry A leaked into subsequent session B: got %#v, want %s", outB["metadata"], sidB)
	}

	// 1b. Interleaved window: A's first normalize consumes remaining (1->0), B (identical prompt) arrives
	//     and evicts A, then A's paired second normalize arrives carrying A's body session hint:
	//     A MUST NOT hijack B's session_id or consume B's queued slot, and B's subsequent normalize still gets sidB.
	sameClaudeWithBodyA := []byte(`{"system":"sys","metadata":{"user_id":"{\"session_id\":\"` + sidA + `\"}"},"messages":[{"role":"user","content":"interleaved prompt"}]}`)
	sameOpenAIWithBodyA := []byte(`{"metadata":{"user_id":"{\"session_id\":\"` + sidA + `\"}"},"messages":[{"role":"system","content":"sys"},{"role":"user","content":"interleaved prompt"}]}`)
	sameClaudeWithBodyB := []byte(`{"system":"sys","metadata":{"user_id":"{\"session_id\":\"` + sidB + `\"}"},"messages":[{"role":"user","content":"interleaved prompt"}]}`)
	sameOpenAIWithBodyB := []byte(`{"metadata":{"user_id":"{\"session_id\":\"` + sidB + `\"}"},"messages":[{"role":"system","content":"sys"},{"role":"user","content":"interleaved prompt"}]}`)
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "RequestedModel": "mistral-large-4",
		"Body": sameClaudeWithBodyA, "Metadata": map[string]any{"selected_auth_id": "m"},
	})
	_ = callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "Body": sameOpenAIWithBodyA,
	})
	// B arrives before A's paired second normalize and replaces A in the single-entry queue.
	_ = callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "RequestedModel": "mistral-large-4",
		"Body": sameClaudeWithBodyB, "Metadata": map[string]any{"selected_auth_id": "m"},
	})
	// A's paired second normalize arrives: must retain sidA (never sidB) and leave B's slot unconsumed.
	envA2Late := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "Body": sameOpenAIWithBodyA,
	})
	var prA2Late payloadResp
	_ = json.Unmarshal(envA2Late.Result, &prA2Late)
	var outA2Late map[string]any
	_ = json.Unmarshal(prA2Late.Body, &outA2Late)
	if outA2Late["metadata"].(map[string]any)["session_id"] != sidA {
		t.Fatalf("interleaved paired normalize A hijacked B's session_id: got %#v, want %s", outA2Late["metadata"], sidA)
	}
	// B's own normalize must still succeed and get sidB.
	envBLate := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "Body": sameOpenAIWithBodyB,
	})
	var prBLate payloadResp
	_ = json.Unmarshal(envBLate.Result, &prBLate)
	var outBLate map[string]any
	_ = json.Unmarshal(prBLate.Body, &outBLate)
	if outBLate["metadata"].(map[string]any)["session_id"] != sidB {
		t.Fatalf("B's normalize after interleaved A lost sidB: got %#v, want %s", outBLate["metadata"], sidB)
	}
	// Now B's single entry is at remaining==0 (RLock fast path): a late normalize for A carrying sidA
	// MUST STILL keep sidA instead of inheriting B's consumed entry.
	envA3FastPath := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "claude", "ToFormat": "openai", "Model": "mistral-large-4", "Body": sameOpenAIWithBodyA,
	})
	var prA3Fast payloadResp
	_ = json.Unmarshal(envA3FastPath.Result, &prA3Fast)
	var outA3Fast map[string]any
	_ = json.Unmarshal(prA3Fast.Body, &outA3Fast)
	if outA3Fast["metadata"].(map[string]any)["session_id"] != sidA {
		t.Fatalf("RLock fast path returned B's consumed session_id for A: got %#v, want %s", outA3Fast["metadata"], sidA)
	}

	// 2. Empty SourceFormat must NOT destructively rewrite non-OpenAI payloads (Claude/Gemini/Responses).
	for name, nonOpenAI := range map[string][]byte{
		"claude":    []byte(`{"model":"mistral-large-4","system":"keep","messages":[{"role":"user","content":"hi"}]}`),
		"gemini":    []byte(`{"contents":[{"role":"user","parts":[{"text":"hi"}]}]}`),
		"responses": []byte(`{"model":"mistral-large-4","input":"hi"}`),
	} {
		env := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
			"SourceFormat": "", "ToFormat": "openai", "Model": "mistral-large-4",
			"Body": nonOpenAI, "Metadata": map[string]any{"selected_auth_id": "m"},
		})
		var ir requestInterceptResp
		_ = json.Unmarshal(env.Result, &ir)
		if len(ir.Body) != 0 {
			t.Fatalf("empty SourceFormat mutated non-OpenAI %s payload: %s", name, ir.Body)
		}
	}

	// 3. Parallel host.auth.list + host.auth.models execution inside refreshCredentials.
	resetPluginStateForTest()
	credMu.Lock()
	lastDiscovery = time.Time{}
	credMu.Unlock()
	var inFlight, maxConcurrent atomic.Int32
	listReady := make(chan struct{})
	modelsReady := make(chan struct{})
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		cur := inFlight.Add(1)
		for {
			prev := maxConcurrent.Load()
			if cur <= prev || maxConcurrent.CompareAndSwap(prev, cur) {
				break
			}
		}
		defer inFlight.Add(-1)
		if method == "host.auth.list" {
			close(listReady)
			select {
			case <-modelsReady:
			case <-time.After(200 * time.Millisecond):
			}
			return []byte(`{"files":[{"id":"par-m","provider":"mistral"}]}`), true
		}
		close(modelsReady)
		select {
		case <-listReady:
		case <-time.After(200 * time.Millisecond):
		}
		return []byte(`{"credentials":[{"id":"par-m","provider":"mistral","models":["par-model"]}]}`), true
	}
	refreshCredentials("cb-par", "par-m", "", getConfig())
	if maxConcurrent.Load() < 2 {
		t.Fatalf("expected host.auth.list and host.auth.models to run concurrently, maxConcurrent=%d", maxConcurrent.Load())
	}
	if !isMistralCredential("par-m", "") {
		t.Fatal("parallel refresh did not record par-m")
	}

	// 4. respScopeCache invalidates cleanly on observation & reconfigure.
	if sc := resolveResponseNormalizationScope("custom-cache-model", getConfig()); sc != responseScopeThinkingOnly {
		t.Fatalf("expected ThinkingOnly for unobserved model, got %v", sc)
	}
	// Cached hit
	if sc := resolveResponseNormalizationScope("custom-cache-model", getConfig()); sc != responseScopeThinkingOnly {
		t.Fatalf("expected cached ThinkingOnly, got %v", sc)
	}
	noteObservedResponseModel("custom-cache-model", false)
	if sc := resolveResponseNormalizationScope("custom-cache-model", getConfig()); sc != responseScopeNone {
		t.Fatalf("expected scope invalidated to None after non-Mistral observation, got %v", sc)
	}

	// 5. max_request_bytes validation and clamping + buildRegistration defaults parity.
	if err := updateConfigFromYAML([]byte("max_request_bytes: 0\n")); err == nil {
		t.Fatal("expected error for non-positive max_request_bytes")
	}
	if err := updateConfigFromYAML([]byte("max_request_bytes: 1048576\n")); err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if got := getConfig().MaxRequestBytes; got != 1048576 {
		t.Fatalf("MaxRequestBytes = %d, want 1048576", got)
	}
	if err := updateConfigFromYAML([]byte("max_request_bytes: 999999999999\n")); err != nil {
		t.Fatalf("unexpected error for large max_request_bytes: %v", err)
	}
	if got := getConfig().MaxRequestBytes; got != hardMaxRequestBytes {
		t.Fatalf("expected clamped hardMaxRequestBytes (%d), got %d", hardMaxRequestBytes, got)
	}

	regBytes, err := buildRegistration()
	if err != nil {
		t.Fatal(err)
	}
	var envReg envelope
	_ = json.Unmarshal(regBytes, &envReg)
	var reg registrationResponse
	_ = json.Unmarshal(envReg.Result, &reg)
	defCfg := DefaultConfig()
	for _, f := range reg.Metadata.ConfigFields {
		switch f.Name {
		case "emulate_vibe_client":
			if f.Default != defCfg.EmulateVibeClient {
				t.Fatalf("emulate_vibe_client default mismatch: %v", f.Default)
			}
		case "vibe_version":
			if f.Default != defCfg.VibeVersion {
				t.Fatalf("vibe_version default mismatch: %v", f.Default)
			}
		case "providers":
			arr, ok := f.Default.([]any)
			if !ok || len(arr) != 0 {
				t.Fatalf("providers default = %#v, want empty array []", f.Default)
			}
		}
	}
}

func TestAudit4_GoroutinePanicRecoveryCacheEvictionAndRLockFastPath(t *testing.T) {
	resetPluginStateForTest()
	origCaller := hostAPICaller
	t.Cleanup(func() {
		hostAPICaller = origCaller
		resetPluginStateForTest()
	})

	// 1. Panic inside refreshCredentials goroutines MUST be recovered instead of crashing host process.
	credMu.Lock()
	lastDiscovery = time.Time{}
	credMu.Unlock()
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		if method == "host.auth.list" {
			panic("simulated host callback panic in list")
		}
		return []byte(`{"credentials":[{"id":"survive-m","provider":"mistral","models":["survive-model"]}]}`), true
	}
	refreshCredentials("cb-panic", "survive-m", "", getConfig())
	if !isMistralCredential("survive-m", "") {
		t.Fatal("expected sibling host.auth.models result preserved after host.auth.list goroutine panic")
	}

	// Both goroutines panicking must still return cleanly and set negative backoff.
	resetPluginStateForTest()
	credMu.Lock()
	lastDiscovery = time.Time{}
	credMu.Unlock()
	hostAPICaller = func(method string, payload []byte) ([]byte, bool) {
		panic("simulated double panic")
	}
	refreshCredentials("cb-double-panic", "x", "", getConfig())
	credMu.RLock()
	hasBackoff := !discoveryBackoffUntil.IsZero()
	credMu.RUnlock()
	if !hasBackoff {
		t.Fatal("expected negative backoff armed after both refresh goroutines panicked")
	}

	// 2. respScopeCache at capacity (512) must evict only 1 entry instead of wiping the whole cache.
	resetPluginStateForTest()
	cfg := getConfig()
	for i := 0; i < 512; i++ {
		_ = resolveResponseNormalizationScope(fmt.Sprintf("model-%03d", i), cfg)
	}
	snapBefore := respScopeCache.Load()
	if snapBefore == nil || len(snapBefore.items) != 512 {
		t.Fatalf("expected 512 cached entries before overflow, got %v", snapBefore)
	}
	_ = resolveResponseNormalizationScope("model-overflow-513", cfg)
	snapAfter := respScopeCache.Load()
	if snapAfter == nil || len(snapAfter.items) != 512 {
		t.Fatalf("expected cache to stay at 512 entries after overflow (single-key eviction), got %d", len(snapAfter.items))
	}
	if _, hasNew := snapAfter.items["model-overflow-513"]; !hasNew {
		t.Fatal("new model missing from respScopeCache after overflow")
	}

	// 3. getCrossProtoMistralTarget RLock fast path for consumed single-entry reads under concurrency.
	resetPluginStateForTest()
	markCrossProtoMistralTarget("claude", "mistral-large-4", "mistral-large-4", "fp-fast", "sid-fast", "", 1)
	// First call consumes remaining (1 -> 0) under write lock.
	info1, ok1 := getCrossProtoMistralTarget("claude", "mistral-large-4", "fp-fast", "")
	if !ok1 || info1.sessionID != "sid-fast" {
		t.Fatalf("first getCrossProtoMistralTarget failed: ok=%v info=%+v", ok1, info1)
	}
	// Subsequent concurrent calls hit the RLock fast path safely.
	var wg sync.WaitGroup
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for i := 0; i < 50; i++ {
				info, ok := getCrossProtoMistralTarget("claude", "mistral-large-4", "fp-fast", "")
				if !ok || info.sessionID != "sid-fast" {
					t.Errorf("fast-path mismatch: ok=%v info=%+v", ok, info)
					return
				}
			}
		}()
	}
	wg.Wait()
}

func TestAudit5_HostManagedPromptCacheKeyAndSessionPriority(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)
	credMu.Lock()
	mistralCredIDs["m"] = true
	knownCredIDs["m"] = true
	credMu.Unlock()

	// 1. Responses cross-protocol request with client prompt_cache_key:
	//    request.intercept_after MUST leave source Body untouched for CPA host support-prompt-cache-key,
	//    while still aligning X-Affinity and request.normalize's Vibe metadata.session_id.
	respSrc := []byte(`{"model":"zai-glm-5-3","prompt_cache_key":"resp-explicit-key-77","input":"hi sync"}`)
	wantUUID := NormalizeToVibeUUID("resp-explicit-key-77")
	iaEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai-response",
		"ToFormat":       "openai",
		"Model":          "zai-glm-5-3",
		"RequestedModel": "zai-glm-5-3",
		"Body":           respSrc,
		"Metadata":       map[string]any{"selected_auth_id": "m"},
	})
	var iaResp requestInterceptResp
	_ = json.Unmarshal(iaEnv.Result, &iaResp)
	if len(iaResp.Body) != 0 {
		t.Fatalf("expected intercept_after to leave Responses source prompt_cache_key untouched, got body: %s", iaResp.Body)
	}
	if len(iaResp.Headers["X-Affinity"]) == 0 || iaResp.Headers["X-Affinity"][0] != wantUUID {
		t.Fatalf("X-Affinity = %v, want %q", iaResp.Headers["X-Affinity"], wantUUID)
	}
	translated := []byte(`{"model":"zai-glm-5-3","messages":[{"role":"user","content":"hi sync"}]}`)
	normEnv := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "openai-response", "ToFormat": "openai", "Model": "zai-glm-5-3", "Body": translated,
	})
	var pr payloadResp
	_ = json.Unmarshal(normEnv.Result, &pr)
	var out map[string]any
	_ = json.Unmarshal(pr.Body, &out)
	meta, _ := out["metadata"].(map[string]any)
	if meta["session_id"] != wantUUID || meta["call_source"] != "vibe_code" {
		t.Fatalf("cross-proto Vibe metadata mismatch: %#v (want session_id=%q)", meta, wantUUID)
	}
	if _, hasPCK := out["prompt_cache_key"]; hasPCK {
		t.Fatalf("expected plugin not to inject prompt_cache_key in request.normalize, got %v", out["prompt_cache_key"])
	}

	// 2. Same-protocol OpenAI with client prompt_cache_key under Vibe emulation:
	//    prompt_cache_key is preserved verbatim for CPA host, while X-Affinity & metadata.session_id use Vibe UUID.
	sameBody := []byte(`{"model":"mistral-large-4","prompt_cache_key":"client-key-99","messages":[{"role":"user","content":"hi"}]}`)
	wantSameUUID := NormalizeToVibeUUID("client-key-99")
	sameEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Body":           sameBody,
		"Metadata":       map[string]any{"selected_auth_id": "m"},
	})
	var sameResp requestInterceptResp
	_ = json.Unmarshal(sameEnv.Result, &sameResp)
	var sameOut map[string]any
	_ = json.Unmarshal(sameResp.Body, &sameOut)
	sameMeta, _ := sameOut["metadata"].(map[string]any)
	if sameOut["prompt_cache_key"] != "client-key-99" || sameMeta["session_id"] != wantSameUUID ||
		len(sameResp.Headers["X-Affinity"]) == 0 || sameResp.Headers["X-Affinity"][0] != wantSameUUID {
		t.Fatalf("same-protocol Vibe / host prompt_cache_key mismatch: pck=%v meta.sid=%v x-aff=%v wantUUID=%q",
			sameOut["prompt_cache_key"], sameMeta["session_id"], sameResp.Headers["X-Affinity"], wantSameUUID)
	}

	// 3. Same-protocol OpenAI with X-Session-Affinity & X-Client-Request-Id (aligned with CPA host headers).
	for hdrName, hdrVal := range map[string]string{
		"X-Session-Affinity":  "opencode-aff-123",
		"X-Client-Request-Id": "pi-req-456",
		"X-Http-Session-Id":   "agy-http-789",
	} {
		want := NormalizeToVibeUUID(hdrVal)
		env := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
			"SourceFormat": "openai", "ToFormat": "openai", "Model": "mistral-large-4",
			"Headers":  map[string][]string{hdrName: {hdrVal}},
			"Body":     []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hi"}]}`),
			"Metadata": map[string]any{"selected_auth_id": "m"},
		})
		var ir requestInterceptResp
		_ = json.Unmarshal(env.Result, &ir)
		var out map[string]any
		_ = json.Unmarshal(ir.Body, &out)
		m, _ := out["metadata"].(map[string]any)
		if m["session_id"] != want || len(ir.Headers["X-Affinity"]) == 0 || ir.Headers["X-Affinity"][0] != want {
			t.Fatalf("header %s=%s not aligned: meta.sid=%v x-aff=%v want=%q", hdrName, hdrVal, m["session_id"], ir.Headers["X-Affinity"], want)
		}
		if _, hasPCK := out["prompt_cache_key"]; hasPCK {
			t.Fatalf("expected no auto-injected prompt_cache_key for header %s, got %v", hdrName, out["prompt_cache_key"])
		}
	}

	// 4. Same-protocol Claude metadata.user_id outranks generic headers (e.g. X-Client-Request-Id),
	//    matching CPA sdk/cliproxy/session/info.go priority.
	claudeMetaBody := []byte(`{"model":"mistral-large-4","metadata":{"user_id":"{\"session_id\":\"claude-meta-wins\"}"},"messages":[{"role":"user","content":"hi"}]}`)
	wantClaude := NormalizeToVibeUUID("claude-meta-wins")
	envC := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "openai", "ToFormat": "openai", "Model": "mistral-large-4",
		"Headers":  map[string][]string{"X-Client-Request-Id": {"generic-loses"}},
		"Body":     claudeMetaBody,
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	var irC requestInterceptResp
	_ = json.Unmarshal(envC.Result, &irC)
	var outC map[string]any
	_ = json.Unmarshal(irC.Body, &outC)
	metaC, _ := outC["metadata"].(map[string]any)
	if metaC["session_id"] != wantClaude || len(irC.Headers["X-Affinity"]) == 0 || irC.Headers["X-Affinity"][0] != wantClaude {
		t.Fatalf("Claude metadata.user_id did not outrank generic header: meta.sid=%v x-aff=%v want=%q", metaC["session_id"], irC.Headers["X-Affinity"], wantClaude)
	}

	// 5. Responses with BOTH X-Session-Affinity AND lower-priority prompt_cache_key:
	//    source Body stays untouched for CPA host, while X-Affinity and Vibe metadata.session_id use higher-priority header.
	wantAff := NormalizeToVibeUUID("opencode-session-priority")
	iaEnv5 := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "openai-response", "ToFormat": "openai", "Model": "zai-glm-5-3", "RequestedModel": "zai-glm-5-3",
		"Headers":  map[string][]string{"X-Session-Affinity": {"opencode-session-priority"}},
		"Body":     []byte(`{"model":"zai-glm-5-3","prompt_cache_key":"lower-pck","input":"priority sync"}`),
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	var iaResp5 requestInterceptResp
	_ = json.Unmarshal(iaEnv5.Result, &iaResp5)
	if len(iaResp5.Body) != 0 {
		t.Fatalf("expected Responses source Body untouched, got: %s", iaResp5.Body)
	}
	if len(iaResp5.Headers["X-Affinity"]) == 0 || iaResp5.Headers["X-Affinity"][0] != wantAff {
		t.Fatalf("Responses X-Affinity = %v, want %q", iaResp5.Headers["X-Affinity"], wantAff)
	}
	norm5Env := callPluginMethodForTest(t, "request.normalize", map[string]any{
		"FromFormat": "openai-response", "ToFormat": "openai", "Model": "zai-glm-5-3",
		"Body": []byte(`{"model":"zai-glm-5-3","messages":[{"role":"user","content":"priority sync"}]}`),
	})
	var pr5 payloadResp
	_ = json.Unmarshal(norm5Env.Result, &pr5)
	var out5 map[string]any
	_ = json.Unmarshal(pr5.Body, &out5)
	if out5["metadata"].(map[string]any)["session_id"] != wantAff {
		t.Fatalf("Responses metadata.session_id = %v, want %q", out5["metadata"].(map[string]any)["session_id"], wantAff)
	}

	// 6. Cross-protocol Responses with overlong (>64 char) prompt_cache_key:
	//    request.intercept_after hashes source prompt_cache_key to 36 chars to prevent 422 when host forwards it.
	overlongPCK := strings.Repeat("r", 80)
	wantHashedPCK := sanitizeClientSessionID(overlongPCK)
	iaEnv6 := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat": "openai-response", "ToFormat": "openai", "Model": "zai-glm-5-4", "RequestedModel": "zai-glm-5-4",
		"Body":     []byte(`{"model":"zai-glm-5-4","prompt_cache_key":"` + overlongPCK + `","input":"overlong pck"}`),
		"Metadata": map[string]any{"selected_auth_id": "m"},
	})
	var iaResp6 requestInterceptResp
	_ = json.Unmarshal(iaEnv6.Result, &iaResp6)
	if len(iaResp6.Body) == 0 {
		t.Fatal("expected intercept_after to hash overlong (>64 char) Responses source prompt_cache_key")
	}
	var src6 map[string]any
	_ = json.Unmarshal(iaResp6.Body, &src6)
	if src6["prompt_cache_key"] != wantHashedPCK || len(wantHashedPCK) != 36 {
		t.Fatalf("Responses overlong prompt_cache_key = %v, want 36-char hash %q", src6["prompt_cache_key"], wantHashedPCK)
	}
}

func TestOutOfBoxConfigSimplification(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)

	// 1. Out-of-the-box DefaultConfig: empty Providers/Models/ExtraBody, yet built-in recognition works.
	defCfg := DefaultConfig()
	if len(defCfg.Providers) != 0 || len(defCfg.Models) != 0 || len(defCfg.ExtraBody) != 0 {
		t.Fatalf("expected clean out-of-box DefaultConfig without redundant defaults, got %+v", defCfg)
	}
	if !isMistralProviderKey("la-plateforme", "", defCfg) || !isMistralProviderKey("openai-compatible-la-plateforme", "", defCfg) {
		t.Fatal("expected built-in la-plateforme provider recognized with zero config")
	}
	if !IsMistralTarget("mistral-large-4", "", "", nil, defCfg) || !IsMistralTarget("la-plateforme/custom-model", "", "", nil, defCfg) {
		t.Fatal("expected built-in fallback models/providers recognized with zero config")
	}

	// 2. Out-of-the-box Vibe emulation populates full Vibe request body (metadata & parallel_tool_calls)
	//    while leaving prompt_cache_key to CPA host management.
	raw := []byte(`{"model":"mistral-large-4","messages":[{"role":"user","content":"hello"}]}`)
	outDefault, chgDefault := TransformMistralChatRequestWithContext(raw, "mistral-large-4", defCfg, RequestContext{SessionID: "sess-oob-1"})
	if !chgDefault {
		t.Fatal("expected default Vibe emulation to populate Vibe metadata")
	}
	var gotDefault map[string]any
	_ = json.Unmarshal(outDefault, &gotDefault)
	wantUUID := NormalizeToVibeUUID("sess-oob-1")
	if _, hasPCK := gotDefault["prompt_cache_key"]; hasPCK {
		t.Fatalf("expected prompt_cache_key left to CPA host, got %v", gotDefault["prompt_cache_key"])
	}
	metaDefault, _ := gotDefault["metadata"].(map[string]any)
	if metaDefault["call_source"] != "vibe_code" || metaDefault["session_id"] != wantUUID {
		t.Fatalf("unexpected default Vibe metadata: %#v", metaDefault)
	}

	// 3. Turning off emulate_vibe_client alone suppresses UA spoofing, X-Affinity, metadata, and prompt_cache_key.
	credMu.Lock()
	mistralCredIDs["openai-compatibility:mistral:oob"] = true
	knownCredIDs["openai-compatibility:mistral:oob"] = true
	credMu.Unlock()
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("emulate_vibe_client: false\n"),
	})
	noEmuEnv := callPluginMethodForTest(t, "request.intercept_after", map[string]any{
		"SourceFormat":   "openai",
		"ToFormat":       "openai",
		"Model":          "mistral-large-4",
		"RequestedModel": "mistral-large-4",
		"Headers":        map[string][]string{"User-Agent": {"custom-agent/1.0"}},
		"Body":           raw,
		"Metadata":       map[string]any{"selected_auth_id": "openai-compatibility:mistral:oob", "canonical_session_id": "codex:11111111-2222-3333-4444-555555555555"},
	})
	var noEmuResp requestInterceptResp
	_ = json.Unmarshal(noEmuEnv.Result, &noEmuResp)
	if len(noEmuResp.Headers) != 0 || len(noEmuResp.Body) != 0 {
		t.Fatalf("expected emulate_vibe_client=false on clean OpenAI body to pass through untouched, got %+v", noEmuResp)
	}

	// 4. Advanced YAML extra_body remains supported for custom overrides under emulate_vibe_client=true.
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("extra_body:\n  prompt_cache_key: \"custom-fixed-key\"\n  metadata:\n    call_source: custom_source\n"),
	})
	outOverride, _ := TransformMistralChatRequestWithContext(raw, "mistral-large-4", getConfig(), RequestContext{SessionID: "sess-oob-2"})
	var gotOverride map[string]any
	_ = json.Unmarshal(outOverride, &gotOverride)
	if gotOverride["prompt_cache_key"] != "custom-fixed-key" {
		t.Fatalf("expected extra_body.prompt_cache_key override, got %v", gotOverride["prompt_cache_key"])
	}
	if metaOvr, _ := gotOverride["metadata"].(map[string]any); metaOvr["call_source"] != "custom_source" {
		t.Fatalf("expected extra_body.metadata.call_source override, got %#v", metaOvr)
	}

	// 5. providers/models deduplication & legacy hidden YAML fields remain backward-compatible.
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("providers: [\"my-proxy\", \"MY-PROXY, alt-proxy\"]\nmodels: \"foo*, FOO*, bar*\"\nnormalize_tool_call_ids: false\nconvert_thinking_history: false\nextra_body: {}\n"),
	})
	cfg := getConfig()
	if len(cfg.Providers) != 2 || cfg.Providers[0] != "my-proxy" || cfg.Providers[1] != "alt-proxy" {
		t.Fatalf("expected deduplicated providers [my-proxy alt-proxy], got %#v", cfg.Providers)
	}
	if len(cfg.Models) != 2 || cfg.Models[0] != "foo*" || cfg.Models[1] != "bar*" {
		t.Fatalf("expected deduplicated models [foo* bar*], got %#v", cfg.Models)
	}
	if cfg.NormalizeToolCallIDs || cfg.ConvertThinkingHistory {
		t.Fatalf("expected hidden legacy YAML flags honored, got %+v", cfg)
	}

	// 6. vibe_version validation rejects control characters/whitespace and preserves previous config; empty falls back to default.
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("vibe_version: \"3.4.0\"\n"),
	})
	for _, badVer := range []string{
		"vibe_version: \"3.4.0\\r\\nX-Injected: 1\"\n",
		"vibe_version: \"3.4.0\\n\"\n",
		"vibe_version: \"3.4.0 bad\"\n",
		"vibe_version: \"3.4.0中文\"\n",
	} {
		badReq, _ := json.Marshal(map[string]any{"config_yaml": []byte(badVer)})
		rawResp, err := handleMethod("plugin.reconfigure", badReq)
		if err != nil {
			t.Fatal(err)
		}
		var env envelope
		_ = json.Unmarshal(rawResp, &env)
		if env.OK || env.Error == nil || env.Error.Code != "invalid_config" {
			t.Fatalf("expected invalid_config for %q, got %s", badVer, rawResp)
		}
		if got := getConfig().VibeVersion; got != "3.4.0" {
			t.Fatalf("expected previous vibe_version 3.4.0 preserved, got %q", got)
		}
	}
	callPluginMethodForTest(t, "plugin.reconfigure", map[string]any{
		"config_yaml": []byte("vibe_version: \"   \"\n"),
	})
	if got := EffectiveVibeVersion(getConfig()); got != defaultVibeVersion {
		t.Fatalf("expected blank vibe_version to fall back to %q, got %q", defaultVibeVersion, got)
	}
}
