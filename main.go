package main

/*
#include "cpa_bridge.h"
*/
import "C"

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math"
	"net/url"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unsafe"

	"gopkg.in/yaml.v3"
)

const (
	abiVersion             uint32 = 1
	schemaVersion          uint32 = 7
	pluginName                    = "cpa-mistral-compat"
	pluginVersion                 = "0.3.6"
	defaultMaxRequestBytes        = 64 << 20  // 64 MiB default inbound request cap
	hardMaxRequestBytes           = 256 << 20 // 256 MiB hard ceiling (safe for C.int & OOM guard)
	maxHostResponseBytes          = 64 << 20  // 64 MiB cap on host callback responses (safe for C.int)
)

type envelope struct {
	OK     bool            `json:"ok"`
	Result json.RawMessage `json:"result,omitempty"`
	Error  *envelopeError  `json:"error,omitempty"`
}

type envelopeError struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type lifecycleRequest struct {
	ConfigYAML []byte `json:"config_yaml"`
}

type configField struct {
	Name        string   `json:"Name"`
	Type        string   `json:"Type"`
	Default     any      `json:"Default"`
	EnumValues  []string `json:"EnumValues,omitempty"`
	Description string   `json:"Description,omitempty"`
}

type metadata struct {
	Name             string        `json:"Name"`
	Version          string        `json:"Version"`
	Author           string        `json:"Author"`
	GitHubRepository string        `json:"GitHubRepository"`
	Logo             string        `json:"Logo,omitempty"`
	ConfigFields     []configField `json:"ConfigFields"`
}

type capabilities struct {
	RequestNormalizer                bool `json:"request_normalizer"`
	RequestInterceptor               bool `json:"request_interceptor"`
	RequestInterceptorOmitBodyBefore bool `json:"request_interceptor_omit_body_before,omitempty"`
	RequestInterceptorOmitBodyAfter  bool `json:"request_interceptor_omit_body_after,omitempty"`
	ResponseBeforeTranslator         bool `json:"response_before_translator"`
}

type registrationResponse struct {
	SchemaVersion uint32       `json:"schema_version"`
	Metadata      metadata     `json:"metadata"`
	Capabilities  capabilities `json:"capabilities"`
}

type crossProtoTargetInfo struct {
	ts              time.Time
	sessionID       string
	parentSessionID string
	upstreamModel   string
	remaining       int
}

const (
	discoveryFreshTTL        = 15 * time.Second
	discoveryNegativeTTL     = 2 * time.Second
	crossProtoTargetTTL      = 60 * time.Second
	crossProtoQueueOrphanTTL = 5 * time.Second
	maxCrossProtoTargets     = 4096
	maxCrossProtoQueuePerKey = 8
)

type respScopeCacheSnapshot struct {
	epoch uint64
	items map[string]responseNormalizationScope
}

var (
	activeCfg atomic.Pointer[Config]
	configGen atomic.Uint64

	refreshMu sync.Mutex

	// Credential discovery state (isolated from response & cross-proto locks).
	credMu                sync.RWMutex
	mistralCredIDs        = map[string]bool{}
	knownCredIDs          = map[string]bool{}
	unknownCredCache      = map[string]time.Time{}
	lastDiscovery         time.Time
	discoveryBackoffUntil time.Time

	// Response model scoping state + lock-free per-model scope cache.
	respModelMu                  sync.RWMutex
	mistralResponseModels        = map[string]bool{}
	nonMistralResponseModels     = map[string]bool{}
	observedMistralRespModels    = map[string]bool{}
	observedNonMistralRespModels = map[string]bool{}
	respScopeEpoch               atomic.Uint64
	respScopeCache               atomic.Pointer[respScopeCacheSnapshot]

	// Cross-protocol correlation state.
	// Keyed by exact (SourceFormat|model|fingerprint) with a 60s TTL because CPA's
	// RequestTransformRequest carries no RequestID. Per-key FIFO queue keeps concurrent
	// identical-prompt sessions isolated when delivered in order; unmatched requests pass through.
	crossProtoMu             sync.RWMutex
	crossProtoMistralTargets = map[string][]crossProtoTargetInfo{}
	crossProtoBaseCount      = map[string]int{}

	hostAPICaller = callHostAPI
)

var (
	emptyPayloadEnvelope   []byte
	emptyInterceptEnvelope []byte
)

func init() {
	def := DefaultConfig()
	activeCfg.Store(&def)
	emptyPayloadEnvelope, _ = okEnvelope(payloadResp{})
	emptyInterceptEnvelope, _ = okEnvelope(requestInterceptResp{})
}

func main() {}

//export cliproxy_plugin_init
func cliproxy_plugin_init(host *C.cliproxy_host_api, plugin *C.cliproxy_plugin_api) (rc C.int) {
	defer func() {
		if recover() != nil {
			rc = 1
		}
	}()
	if plugin == nil {
		return 1
	}
	if host != nil && uint32(host.abi_version) != abiVersion {
		return 1
	}
	C.cpa_store_host_api(host)
	plugin.abi_version = C.uint32_t(abiVersion)
	plugin.call = C.cliproxy_plugin_call_fn(C.cliproxyPluginCall)
	plugin.free_buffer = C.cliproxy_plugin_free_fn(C.cliproxyPluginFree)
	plugin.shutdown = C.cliproxy_plugin_shutdown_fn(C.cliproxyPluginShutdown)
	return 0
}

//export cliproxyPluginCall
func cliproxyPluginCall(method *C.char, request *C.uint8_t, requestLen C.size_t, response *C.cliproxy_buffer) (rc C.int) {
	defer func() {
		if recover() != nil {
			rc = 1
			func() {
				defer func() { _ = recover() }()
				writeResponse(response, errorEnvelope("internal_error", "internal plugin panic"))
			}()
		}
	}()
	if response != nil {
		response.ptr = nil
		response.len = 0
	}
	if method == nil {
		writeResponse(response, errorEnvelope("invalid_method", "method is required"))
		return 1
	}
	limit := uint64(getConfig().MaxRequestBytes)
	if limit == 0 {
		limit = defaultMaxRequestBytes
	}
	if uint64(requestLen) > limit {
		writeResponse(response, errorEnvelope("request_too_large", "request exceeds maximum size"))
		return 1
	}
	var reqBytes []byte
	if request != nil && requestLen > 0 {
		// Read-only view valid only for the duration of this synchronous call.
		reqBytes = unsafe.Slice((*byte)(unsafe.Pointer(request)), int(requestLen))
	}
	raw, err := handleMethod(C.GoString(method), reqBytes)
	if err != nil {
		writeResponse(response, errorEnvelope("plugin_error", err.Error()))
		return 1
	}
	if !writeResponse(response, raw) && len(raw) > 0 {
		return 1
	}
	return 0
}

//export cliproxyPluginFree
func cliproxyPluginFree(ptr unsafe.Pointer, length C.size_t) {
	defer func() { _ = recover() }()
	if ptr != nil {
		C.free(ptr)
	}
	_ = length
}

//export cliproxyPluginShutdown
func cliproxyPluginShutdown() {
	defer func() { _ = recover() }()
	C.cpa_store_host_api(nil)
}

func getConfig() Config {
	if ptr := activeCfg.Load(); ptr != nil {
		return *ptr
	}
	return DefaultConfig()
}

type pluginConfigYAML struct {
	Enabled              *bool   `yaml:"enabled"`
	EmulateVibeClient    *bool   `yaml:"emulate_vibe_client"`
	VibeVersion          *string `yaml:"vibe_version"`
	Models               any     `yaml:"models"`
	Providers            any     `yaml:"providers"`
	NormalizeToolCallIDs *bool   `yaml:"normalize_tool_call_ids"`
	ConvertThinking      *bool   `yaml:"convert_thinking_history"`
	ExtraBody            any     `yaml:"extra_body"`
	MaxRequestBytes      *int64  `yaml:"max_request_bytes"`
}

func normalizeYAMLObjectValue(fieldName string, raw any) (any, error) {
	switch v := raw.(type) {
	case map[string]any:
		out := make(map[string]any, len(v))
		for k, val := range v {
			nv, err := normalizeYAMLObjectValue(fieldName+"."+k, val)
			if err != nil {
				return nil, err
			}
			out[k] = nv
		}
		return out, nil
	case map[any]any:
		out := make(map[string]any, len(v))
		for k, val := range v {
			ks, ok := k.(string)
			if !ok {
				return nil, fmt.Errorf("%s: object keys must be strings", fieldName)
			}
			nv, err := normalizeYAMLObjectValue(fieldName+"."+ks, val)
			if err != nil {
				return nil, err
			}
			out[ks] = nv
		}
		return out, nil
	case []any:
		out := make([]any, len(v))
		for i, item := range v {
			nv, err := normalizeYAMLObjectValue(fieldName, item)
			if err != nil {
				return nil, err
			}
			out[i] = nv
		}
		return out, nil
	default:
		return v, nil
	}
}

func parseExtraBodyField(raw any) (map[string]any, bool, error) {
	if raw == nil {
		return nil, false, nil
	}
	norm, err := normalizeYAMLObjectValue("extra_body", raw)
	if err != nil {
		return nil, false, err
	}
	obj, ok := norm.(map[string]any)
	if !ok {
		return nil, false, fmt.Errorf("extra_body: expected a YAML object/mapping")
	}
	return obj, true, nil
}

func appendUniqueStrings(dst []string, seen map[string]struct{}, raw string) []string {
	for _, part := range strings.Split(raw, ",") {
		s := strings.TrimSpace(part)
		if s == "" {
			continue
		}
		key := strings.ToLower(s)
		if _, dup := seen[key]; dup {
			continue
		}
		seen[key] = struct{}{}
		dst = append(dst, s)
	}
	return dst
}

func parseStringListField(fieldName string, raw any) ([]string, error) {
	seen := make(map[string]struct{})
	switch v := raw.(type) {
	case nil:
		return nil, nil
	case string:
		return appendUniqueStrings(nil, seen, v), nil
	case []any:
		var out []string
		for _, item := range v {
			s, ok := item.(string)
			if !ok {
				return nil, fmt.Errorf("%s: every entry must be a string", fieldName)
			}
			out = appendUniqueStrings(out, seen, s)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("%s: expected a list of strings or a comma-separated string", fieldName)
	}
}

func validateVibeVersion(raw string) (string, error) {
	if strings.ContainsAny(raw, "\r\n\x00") {
		return "", fmt.Errorf("vibe_version: must not contain control characters")
	}
	trimmed := strings.TrimSpace(raw)
	if trimmed == "" {
		return "", nil
	}
	for _, r := range trimmed {
		if r < 0x21 || r >= 0x7f {
			return "", fmt.Errorf("vibe_version: must contain only printable ASCII characters without whitespace")
		}
	}
	return trimmed, nil
}

func applyPluginConfigStruct(cfg *Config, pc pluginConfigYAML) error {
	if pc.Enabled != nil {
		cfg.Enabled = *pc.Enabled
	}
	if pc.EmulateVibeClient != nil {
		cfg.EmulateVibeClient = *pc.EmulateVibeClient
	}
	if pc.VibeVersion != nil {
		ver, err := validateVibeVersion(*pc.VibeVersion)
		if err != nil {
			return err
		}
		if ver != "" {
			cfg.VibeVersion = ver
		}
	}
	models, err := parseStringListField("models", pc.Models)
	if err != nil {
		return err
	}
	if len(models) > 0 {
		cfg.Models = models
	}
	providers, err := parseStringListField("providers", pc.Providers)
	if err != nil {
		return err
	}
	if len(providers) > 0 {
		cfg.Providers = providers
	}
	if pc.NormalizeToolCallIDs != nil {
		cfg.NormalizeToolCallIDs = *pc.NormalizeToolCallIDs
	}
	if pc.ConvertThinking != nil {
		cfg.ConvertThinkingHistory = *pc.ConvertThinking
	}
	extraBody, hasExtraBody, err := parseExtraBodyField(pc.ExtraBody)
	if err != nil {
		return err
	}
	if hasExtraBody {
		cfg.ExtraBody = extraBody
	}
	if pc.MaxRequestBytes != nil {
		if *pc.MaxRequestBytes <= 0 {
			return fmt.Errorf("max_request_bytes: must be a positive integer")
		}
		if *pc.MaxRequestBytes > hardMaxRequestBytes {
			cfg.MaxRequestBytes = hardMaxRequestBytes
		} else {
			cfg.MaxRequestBytes = int(*pc.MaxRequestBytes)
		}
	}
	return nil
}

func updateConfigFromYAML(raw []byte) error {
	cfg := DefaultConfig()
	if len(bytes.TrimSpace(raw)) > 0 {
		var root struct {
			Plugins *struct {
				Configs map[string]pluginConfigYAML `yaml:"configs"`
			} `yaml:"plugins"`
		}
		if err := yaml.Unmarshal(raw, &root); err != nil {
			return fmt.Errorf("invalid config yaml: %w", err)
		}
		if root.Plugins != nil {
			if pc, ok := root.Plugins.Configs[pluginName]; ok {
				if err := applyPluginConfigStruct(&cfg, pc); err != nil {
					return err
				}
			}
		} else {
			var direct pluginConfigYAML
			if err := yaml.Unmarshal(raw, &direct); err != nil {
				return fmt.Errorf("invalid config yaml: %w", err)
			}
			if err := applyPluginConfigStruct(&cfg, direct); err != nil {
				return err
			}
		}
	}
	configGen.Add(1)
	activeCfg.Store(&cfg)
	invalidateRespScopeCache()

	credMu.Lock()
	lastDiscovery = time.Time{}
	discoveryBackoffUntil = time.Time{}
	clear(unknownCredCache)
	credMu.Unlock()
	return nil
}

func buildRegistration() ([]byte, error) {
	defCfg := DefaultConfig()
	reg := registrationResponse{
		SchemaVersion: schemaVersion,
		Metadata: metadata{
			Name:             pluginName,
			Version:          pluginVersion,
			Author:           "xiaoxing",
			GitHubRepository: "https://github.com/xiaoxing-nya/cpa-mistral-compat",
			ConfigFields: []configField{
				{
					Name:        "emulate_vibe_client",
					Type:        "boolean",
					Default:     defCfg.EmulateVibeClient,
					Description: "开启官方 Vibe 客户端模拟（开箱即用）：自动伪装官方 User-Agent、补全完整 Vibe metadata、写入 36 位 UUID X-Affinity 会话头，并在有工具时默认开启 parallel_tool_calls（prompt_cache_key 交由 CPA 宿主渠道管理，插件仅对超长 >64 字符的键做 36 位确定性哈希防 422）。关闭后仅做 Mistral 协议格式兼容。 | Emulate official Mistral Vibe CLI (out-of-the-box): spoof official User-Agent, populate full Vibe metadata, set 36-char UUID X-Affinity header, and default parallel_tool_calls: true when tools exist (prompt_cache_key remains managed by the CPA host; only overlong >64-char keys are hashed to 36 chars to prevent 422). Turn off for wire-format compatibility only.",
				},
				{
					Name:        "vibe_version",
					Type:        "string",
					Default:     defCfg.VibeVersion,
					Description: "模拟的官方 Vibe 版本号：同步用于 User-Agent 和 metadata 版本字段，留空默认 3.1.5。 | Official Mistral Vibe version to emulate (applied consistently to both User-Agent and request metadata). Defaults to 3.1.5.",
				},
				{
					Name:        "providers",
					Type:        "array",
					Default:     []string{},
					Description: "额外按 Mistral 处理的自定义渠道名：地址为 *.mistral.ai 或渠道名含 mistral / la-plateforme 会自动识别，仅自建反代改名渠道需要填写。 | Extra custom provider names treated as Mistral. Channels using *.mistral.ai or named *mistral* / la-plateforme match automatically; only add renamed proxy channels here.",
				},
			},
		},
		Capabilities: capabilities{
			RequestNormalizer:                true,
			RequestInterceptor:               true,
			RequestInterceptorOmitBodyBefore: true,
			RequestInterceptorOmitBodyAfter:  false,
			ResponseBeforeTranslator:         true,
		},
	}
	return okEnvelope(reg)
}

type requestTransformReq struct {
	FromFormat string          `json:"FromFormat"`
	ToFormat   string          `json:"ToFormat"`
	Model      string          `json:"Model"`
	RawBody    json.RawMessage `json:"Body"`
}

type responseTransformReq struct {
	FromFormat string `json:"FromFormat"`
	ToFormat   string `json:"ToFormat"`
	Model      string `json:"Model"`
	Body       []byte `json:"Body"`
}

type payloadResp struct {
	Body []byte `json:"Body,omitempty"`
}

type requestInterceptReq struct {
	SourceFormat   string              `json:"SourceFormat"`
	ToFormat       string              `json:"ToFormat"`
	Model          string              `json:"Model"`
	RequestedModel string              `json:"RequestedModel"`
	Headers        map[string][]string `json:"Headers"`
	RawBody        json.RawMessage     `json:"Body"`
	Metadata       map[string]any      `json:"Metadata"`
	HostCallbackID string              `json:"host_callback_id"`
}

func decodeInterceptBody(raw json.RawMessage) []byte {
	if len(raw) == 0 || string(bytes.TrimSpace(raw)) == "null" {
		return nil
	}
	var b []byte
	if json.Unmarshal(raw, &b) != nil {
		return nil
	}
	return b
}

var (
	markBodyFirst = []byte(`{"Body":`)
)

// decodeInterceptRequestMeta parses request.intercept_after metadata without Base64-decoding Body.
// When the JSON object contains a large "Body":"..." string (either at the start like map[string]any
// alphabetical order or after a comma like CPA's struct order), we slice past it directly so
// encoding/json never validates hundreds of KB of Base64 for non-Mistral traffic.
// splitEnvelopeBodyString slices out a top-level Base64 "Body":"..." field without decoding it,
// returning a lightweight copy of the JSON object with "Body":null and the raw quoted string slice.
func splitEnvelopeBodyString(trimmed []byte) (light []byte, rawBody json.RawMessage, ok bool) {
	headLen := -1
	if bytes.HasPrefix(trimmed, markBodyFirst) {
		headLen = len(markBodyFirst)
	} else if idx := bytes.Index(trimmed, markBody); idx > 0 {
		headLen = idx + len(markBody)
	}
	if headLen <= 0 {
		return nil, nil, false
	}
	valStart := headLen
	for valStart < len(trimmed) && (trimmed[valStart] == ' ' || trimmed[valStart] == '\t') {
		valStart++
	}
	if valStart >= len(trimmed) || trimmed[valStart] != '"' {
		return nil, nil, false
	}
	// Base64 strings never contain quotes or backslashes; find closing quote directly.
	closeRel := bytes.IndexByte(trimmed[valStart+1:], '"')
	if closeRel < 0 {
		return nil, nil, false
	}
	valEnd := valStart + 1 + closeRel + 1
	if bytes.IndexByte(trimmed[valStart+1:valEnd-1], '\\') >= 0 {
		return nil, nil, false
	}
	tail := trimmed[valEnd:]
	light = make([]byte, 0, headLen+4+len(tail))
	light = append(light, trimmed[:headLen]...)
	light = append(light, "null"...)
	light = append(light, tail...)
	return light, trimmed[valStart:valEnd], true
}

// decodeInterceptRequestMeta parses request.intercept_after metadata without Base64-decoding Body.
func decodeInterceptRequestMeta(request []byte) (requestInterceptReq, error) {
	var req requestInterceptReq
	trimmed := bytes.TrimSpace(request)
	if light, rawBody, ok := splitEnvelopeBodyString(trimmed); ok {
		if json.Unmarshal(light, &req) == nil {
			req.RawBody = rawBody
			return req, nil
		}
	}
	err := json.Unmarshal(request, &req)
	return req, err
}

// decodeRequestTransformMeta parses request.normalize metadata without Base64-decoding Body
// so same-protocol or unmatched cross-protocol traffic skips allocating and decoding large payloads.
func decodeRequestTransformMeta(request []byte) (requestTransformReq, error) {
	var req requestTransformReq
	trimmed := bytes.TrimSpace(request)
	if light, rawBody, ok := splitEnvelopeBodyString(trimmed); ok {
		if json.Unmarshal(light, &req) == nil {
			req.RawBody = rawBody
			return req, nil
		}
	}
	err := json.Unmarshal(request, &req)
	return req, err
}

type requestInterceptResp struct {
	Headers map[string][]string `json:"Headers,omitempty"`
	Body    []byte              `json:"Body,omitempty"`
}

var (
	markOriginal = []byte(`,"OriginalRequest":`)
	markBody     = []byte(`,"Body":`)
)

// decodeResponseTransformRequest extracts header fields and trailing Body
// without scanning large OriginalRequest / TranslatedRequest base64 payloads.
// Falls back to full json.Unmarshal if field order differs from the host encoder.
func decodeResponseTransformRequest(request []byte) (responseTransformReq, error) {
	var req responseTransformReq
	trimmed := bytes.TrimSpace(request)
	i := bytes.Index(trimmed, markOriginal)
	j := bytes.LastIndex(trimmed, markBody)
	if i > 0 && j > i && bytes.HasSuffix(trimmed, []byte("}")) {
		header := make([]byte, 0, i+1)
		header = append(header, trimmed[:i]...)
		header = append(header, '}')
		var head struct {
			FromFormat string `json:"FromFormat"`
			ToFormat   string `json:"ToFormat"`
			Model      string `json:"Model"`
		}
		if json.Unmarshal(header, &head) == nil {
			req.FromFormat = head.FromFormat
			req.ToFormat = head.ToFormat
			req.Model = head.Model
			fromFmt := strings.ToLower(strings.TrimSpace(head.FromFormat))
			if fromFmt != "" && fromFmt != "openai" {
				return req, nil
			}
			var body []byte
			if json.Unmarshal(trimmed[j+len(markBody):len(trimmed)-1], &body) == nil {
				req.Body = body
				return req, nil
			}
		}
	}
	err := json.Unmarshal(request, &req)
	return req, err
}

func stringFromMetadata(meta map[string]any, key string) string {
	if len(meta) == 0 {
		return ""
	}
	if v, ok := meta[key].(string); ok {
		return strings.TrimSpace(v)
	}
	return ""
}

func crossProtoTargetKey(fromFmt, model string) string {
	m := strings.ToLower(strings.TrimSpace(stripThinkingSuffix(model)))
	if fromFmt == "" || m == "" {
		return ""
	}
	return strings.ToLower(strings.TrimSpace(fromFmt)) + "|" + m
}

func crossProtoTargetKeyWithFP(fromFmt, model, fp string) string {
	base := crossProtoTargetKey(fromFmt, model)
	if base == "" || fp == "" {
		return ""
	}
	return base + "|" + fp
}

func crossProtoBaseOfKey(k string) string {
	first := strings.IndexByte(k, '|')
	if first < 0 {
		return k
	}
	rest := k[first+1:]
	second := strings.IndexByte(rest, '|')
	if second < 0 {
		return k
	}
	return k[:first+1+second]
}

func deleteCrossProtoTargetLocked(key string) {
	if _, exists := crossProtoMistralTargets[key]; !exists {
		return
	}
	delete(crossProtoMistralTargets, key)
	base := crossProtoBaseOfKey(key)
	if n := crossProtoBaseCount[base]; n <= 1 {
		delete(crossProtoBaseCount, base)
	} else {
		crossProtoBaseCount[base] = n - 1
	}
}

func markCrossProtoMistralTarget(fromFmt, model, upstreamModel, fp, sessionID, parentSessionID string, expectedNormalizeCalls int) {
	baseKey := crossProtoTargetKey(fromFmt, model)
	if baseKey == "" || fp == "" {
		return
	}
	fpKey := crossProtoTargetKeyWithFP(fromFmt, model, fp)
	if fpKey == "" {
		return
	}
	if expectedNormalizeCalls < 1 {
		expectedNormalizeCalls = 1
	}
	now := time.Now()
	entry := crossProtoTargetInfo{
		ts:              now,
		sessionID:       sessionID,
		parentSessionID: parentSessionID,
		upstreamModel:   upstreamModel,
		remaining:       expectedNormalizeCalls,
	}
	crossProtoMu.Lock()
	if len(crossProtoMistralTargets) >= maxCrossProtoTargets {
		for oldKey, queue := range crossProtoMistralTargets {
			if len(queue) == 0 || now.Sub(queue[len(queue)-1].ts) > crossProtoTargetTTL {
				deleteCrossProtoTargetLocked(oldKey)
			}
		}
		if len(crossProtoMistralTargets) >= maxCrossProtoTargets {
			var oldestKey string
			var oldestTS time.Time
			for k, queue := range crossProtoMistralTargets {
				if len(queue) == 0 {
					oldestKey = k
					break
				}
				ts := queue[len(queue)-1].ts
				if oldestKey == "" || ts.Before(oldestTS) {
					oldestKey = k
					oldestTS = ts
				}
			}
			if oldestKey != "" {
				deleteCrossProtoTargetLocked(oldestKey)
			}
		}
	}
	queue, existed := crossProtoMistralTargets[fpKey]
	if !existed {
		crossProtoBaseCount[baseKey]++
		crossProtoMistralTargets[fpKey] = []crossProtoTargetInfo{entry}
		crossProtoMu.Unlock()
		return
	}
	// Drop already-consumed entries (remaining <= 0) and stale unconsumed orphans before enqueuing.
	live := queue[:0]
	for _, item := range queue {
		if item.remaining > 0 && now.Sub(item.ts) <= crossProtoQueueOrphanTTL {
			live = append(live, item)
		}
	}
	// Refresh in-place if the tail matches the exact same session; otherwise enqueue for FIFO matching.
	if n := len(live); n > 0 && live[n-1].sessionID == sessionID && live[n-1].parentSessionID == parentSessionID && live[n-1].upstreamModel == upstreamModel {
		live[n-1] = entry
	} else {
		if len(live) >= maxCrossProtoQueuePerKey {
			live = append(live[:0], live[len(live)-maxCrossProtoQueuePerKey+1:]...)
		}
		live = append(live, entry)
	}
	crossProtoMistralTargets[fpKey] = live
	crossProtoMu.Unlock()
}

func hasAnyCrossProtoMistralTarget(fromFmt, model string) bool {
	baseKey := crossProtoTargetKey(fromFmt, model)
	if baseKey == "" {
		return false
	}
	crossProtoMu.RLock()
	if crossProtoBaseCount[baseKey] > 0 {
		crossProtoMu.RUnlock()
		return true
	}
	if len(crossProtoMistralTargets) == 0 || len(crossProtoBaseCount) > 0 {
		crossProtoMu.RUnlock()
		return false
	}
	// Slow fallback only if a test populated crossProtoMistralTargets directly without markCrossProtoMistralTarget.
	now := time.Now()
	prefix := baseKey + "|"
	for k, queue := range crossProtoMistralTargets {
		if (k == baseKey || strings.HasPrefix(k, prefix)) && len(queue) > 0 && now.Sub(queue[len(queue)-1].ts) <= crossProtoTargetTTL {
			crossProtoMu.RUnlock()
			return true
		}
	}
	crossProtoMu.RUnlock()
	return false
}

func crossProtoSessionMatches(entrySID, wantSID string) bool {
	if wantSID == "" || entrySID == "" {
		return true
	}
	if entrySID == wantSID {
		return true
	}
	return NormalizeToVibeUUID(entrySID) == NormalizeToVibeUUID(wantSID)
}

func extractBodySessionHintForCrossProto(body []byte) string {
	// Cheap pre-scan: avoid full JSON unmarshal on translated OpenAI bodies that carry no session hint.
	if len(body) == 0 || (!bytes.Contains(body, []byte(`"session`)) &&
		!bytes.Contains(body, []byte(`"thread_id"`)) &&
		!bytes.Contains(body, []byte(`"threadId"`)) &&
		!bytes.Contains(body, []byte(`"task_id"`)) &&
		!bytes.Contains(body, []byte(`"taskId"`)) &&
		!bytes.Contains(body, []byte(`"prompt_cache_key"`)) &&
		!bytes.Contains(body, []byte(`"promptCacheKey"`)) &&
		!bytes.Contains(body, []byte(`"conversation`)) &&
		!bytes.Contains(body, []byte(`"chat_id"`)) &&
		!bytes.Contains(body, []byte(`"user_id"`))) {
		return ""
	}
	claudeSID, bodySID := extractBodySessionIDs(body)
	if claudeSID != "" {
		return sanitizeClientSessionID(claudeSID)
	}
	return sanitizeClientSessionID(bodySID)
}

func getCrossProtoMistralTarget(fromFmt, model, fp, wantSessionID string) (crossProtoTargetInfo, bool) {
	fpKey := crossProtoTargetKeyWithFP(fromFmt, model, fp)
	if fpKey == "" {
		return crossProtoTargetInfo{}, false
	}
	now := time.Now()
	// Fast path: already-consumed single live entry (e.g. paired second normalize) is read-only under RLock.
	// When the translated body still carries an explicit session hint, cross-check it before reusing or
	// consuming an interleaved session's entry.
	crossProtoMu.RLock()
	if queue, ok := crossProtoMistralTargets[fpKey]; ok && len(queue) == 1 &&
		queue[0].remaining == 0 && now.Sub(queue[0].ts) <= crossProtoTargetTTL {
		entry := queue[0]
		crossProtoMu.RUnlock()
		if !crossProtoSessionMatches(entry.sessionID, wantSessionID) {
			return crossProtoTargetInfo{upstreamModel: entry.upstreamModel, sessionID: wantSessionID}, true
		}
		return entry, true
	}
	crossProtoMu.RUnlock()

	crossProtoMu.Lock()
	defer crossProtoMu.Unlock()

	queue, ok := crossProtoMistralTargets[fpKey]
	if !ok || len(queue) == 0 {
		return crossProtoTargetInfo{}, false
	}
	idx := 0
	for idx < len(queue) && now.Sub(queue[idx].ts) > crossProtoTargetTTL {
		idx++
	}
	if idx >= len(queue) {
		deleteCrossProtoTargetLocked(fpKey)
		return crossProtoTargetInfo{}, false
	}
	if idx > 0 {
		queue = queue[idx:]
	}
	pickIdx := 0
	if wantSessionID != "" {
		matched := -1
		for i := range queue {
			if crossProtoSessionMatches(queue[i].sessionID, wantSessionID) {
				matched = i
				break
			}
		}
		if matched < 0 {
			// Translated body carries an explicit session ID that disagrees with every queued entry
			// (e.g. A's paired second normalize arrived after B evicted A): do NOT consume B's slot
			// or hijack B's session_id; keep upstreamModel target and honor A's own body session ID.
			return crossProtoTargetInfo{upstreamModel: queue[0].upstreamModel, sessionID: wantSessionID}, true
		}
		pickIdx = matched
	}
	entry := queue[pickIdx]
	if len(queue) > 1 {
		if entry.remaining > 1 {
			queue[pickIdx].remaining--
			crossProtoMistralTargets[fpKey] = queue
		} else {
			queue = append(queue[:pickIdx], queue[pickIdx+1:]...)
			crossProtoMistralTargets[fpKey] = queue
		}
	} else {
		// Single-entry queue: decrement remaining to 0 so the next distinct session with the same
		// fingerprint replaces it immediately on markCrossProtoMistralTarget, while still allowing
		// an immediate paired working-payload request.normalize if another plugin mutated Body.
		if queue[0].remaining > 0 {
			queue[0].remaining--
		}
		crossProtoMistralTargets[fpKey] = queue
	}
	return entry, true
}

func normResponseModelKey(model string) string {
	return strings.ToLower(strings.TrimSpace(stripThinkingSuffix(model)))
}

func invalidateRespScopeCache() {
	respScopeEpoch.Add(1)
	respScopeCache.Store(nil)
}

func noteObservedResponseModel(model string, isMistral bool) {
	k := normResponseModelKey(model)
	if k == "" {
		return
	}
	// Fast path: steady-state traffic hits already-recorded models under a shared read lock.
	respModelMu.RLock()
	if isMistral {
		if observedMistralRespModels[k] {
			respModelMu.RUnlock()
			return
		}
	} else {
		if observedNonMistralRespModels[k] {
			respModelMu.RUnlock()
			return
		}
	}
	respModelMu.RUnlock()

	respModelMu.Lock()
	changed := false
	if isMistral {
		if !observedMistralRespModels[k] {
			if len(observedMistralRespModels) >= 512 {
				clear(observedMistralRespModels)
			}
			observedMistralRespModels[k] = true
			changed = true
		}
	} else {
		if !observedNonMistralRespModels[k] {
			if len(observedNonMistralRespModels) >= 512 {
				clear(observedNonMistralRespModels)
			}
			observedNonMistralRespModels[k] = true
			changed = true
		}
	}
	if changed {
		invalidateRespScopeCache()
	}
	respModelMu.Unlock()
}

type responseNormalizationScope uint8

const (
	responseScopeNone         responseNormalizationScope = iota // Confirmed non-Mistral-only model: pass through completely untouched.
	responseScopeThinkingOnly                                   // Unknown/ambiguous model: only flatten unambiguous Mistral thinking blocks.
	responseScopeFullMistral                                    // Confirmed Mistral-only model: full normalization including text-only array flattening.
)

func computeResponseNormalizationScopeLocked(model string, cfg Config) responseNormalizationScope {
	k := normResponseModelKey(model)
	if k == "" {
		return responseScopeThinkingOnly
	}
	isMistral := observedMistralRespModels[k] || mistralResponseModels[k]
	isNonMistral := observedNonMistralRespModels[k] || nonMistralResponseModels[k]

	// Confirmed non-Mistral-only model (never observed or registered on Mistral):
	// override even Mistral model-name patterns so another provider serving e.g. "mistral-large-4" stays untouched.
	if isNonMistral && !isMistral {
		return responseScopeNone
	}
	// Ambiguous shared model served by both Mistral and non-Mistral credentials:
	// only flatten unambiguous Mistral thinking blocks; keep text-only arrays untouched.
	if isNonMistral && isMistral {
		return responseScopeThinkingOnly
	}
	// Confirmed Mistral-only model via observation or credential catalog.
	if isMistral {
		return responseScopeFullMistral
	}
	// Unobserved model: fall back to configured Mistral model patterns.
	if IsMistralTarget(model, "", "", nil, cfg) {
		return responseScopeFullMistral
	}
	return responseScopeThinkingOnly
}

func resolveResponseNormalizationScope(model string, cfg Config) responseNormalizationScope {
	epoch := respScopeEpoch.Load()
	if snap := respScopeCache.Load(); snap != nil && snap.epoch == epoch {
		if scope, ok := snap.items[model]; ok {
			return scope
		}
	}

	respModelMu.Lock()
	defer respModelMu.Unlock()

	epoch = respScopeEpoch.Load()
	snap := respScopeCache.Load()
	if snap != nil && snap.epoch == epoch {
		if scope, ok := snap.items[model]; ok {
			return scope
		}
	}
	scope := computeResponseNormalizationScopeLocked(model, cfg)
	var nextItems map[string]responseNormalizationScope
	if snap != nil && snap.epoch == epoch {
		if len(snap.items) < 512 {
			nextItems = make(map[string]responseNormalizationScope, len(snap.items)+1)
			for k, v := range snap.items {
				nextItems[k] = v
			}
		} else {
			// At capacity (512): evict one arbitrary existing entry instead of wiping the whole cache.
			nextItems = make(map[string]responseNormalizationScope, len(snap.items))
			evicted := false
			for k, v := range snap.items {
				if !evicted && k != model {
					evicted = true
					continue
				}
				nextItems[k] = v
			}
		}
	} else {
		nextItems = make(map[string]responseNormalizationScope, 1)
	}
	nextItems[model] = scope
	respScopeCache.Store(&respScopeCacheSnapshot{epoch: epoch, items: nextItems})
	return scope
}

func handleMethod(method string, reqBytes []byte) ([]byte, error) {
	switch method {
	case "plugin.register", "plugin.reconfigure":
		var lr lifecycleRequest
		if len(reqBytes) > 0 {
			if err := json.Unmarshal(reqBytes, &lr); err != nil {
				return errorEnvelope("bad_request", "decode lifecycle request"), nil
			}
		}
		if err := updateConfigFromYAML(lr.ConfigYAML); err != nil {
			return errorEnvelope("invalid_config", err.Error()), nil
		}
		return buildRegistration()

	case "plugin.quiesce", "plugin.shutdown":
		return okEnvelope(struct{}{})

	case "request.intercept_before":
		// Lightweight metadata-only hook (omit_body_before=true) to warm credential discovery.
		var req requestInterceptReq
		if json.Unmarshal(reqBytes, &req) == nil {
			cfg := getConfig()
			if cfg.Enabled && req.HostCallbackID != "" {
				refreshCredentials(req.HostCallbackID, "", "", cfg)
			}
		}
		return emptyInterceptEnvelope, nil

	case "request.intercept_after":
		cfg := getConfig()
		if !cfg.Enabled {
			return emptyInterceptEnvelope, nil
		}
		req, err := decodeInterceptRequestMeta(reqBytes)
		if err != nil {
			return emptyInterceptEnvelope, nil
		}
		toFmt := strings.ToLower(strings.TrimSpace(req.ToFormat))
		if toFmt != "" && toFmt != "openai" {
			return emptyInterceptEnvelope, nil
		}

		authID := stringFromMetadata(req.Metadata, "selected_auth_id")
		authIndex := stringFromMetadata(req.Metadata, "selected_auth_index")
		if req.HostCallbackID != "" {
			refreshCredentials(req.HostCallbackID, authID, authIndex, cfg)
		}

		var reqBody []byte
		var isMistral bool
		if authID != "" || authIndex != "" {
			isMistral = isMistralCredential(authID, authIndex)
		} else {
			// Legacy fallback when host omits selected_auth_* metadata.
			reqBody = decodeInterceptBody(req.RawBody)
			isMistral = IsMistralTarget(req.Model, req.RequestedModel, "", reqBody, cfg)
		}

		srcFmt := strings.ToLower(strings.TrimSpace(req.SourceFormat))
		if req.Model != "" {
			noteObservedResponseModel(req.Model, isMistral)
		}
		if !isMistral {
			return emptyInterceptEnvelope, nil
		}

		if reqBody == nil {
			reqBody = decodeInterceptBody(req.RawBody)
		}

		parsedHdrs := extractRequestHeadersFast(req.Headers)
		var respHeaders map[string][]string
		setRespHeader := func(k, v string) {
			if respHeaders == nil {
				respHeaders = make(map[string][]string, 2)
			}
			respHeaders[k] = []string{v}
		}
		if cfg.EmulateVibeClient {
			if ShouldOverrideUserAgent(parsedHdrs.userAgent) {
				setRespHeader("User-Agent", EffectiveVibeUserAgent(cfg))
			}
		}

		// Guard empty SourceFormat: avoid mutating non-OpenAI payloads (e.g. Claude/Gemini/Responses)
		// if a host ever omits SourceFormat.
		if srcFmt == "" && len(reqBody) > 0 && !looksLikeOpenAIChatBody(reqBody) {
			if len(respHeaders) > 0 {
				return okEnvelope(requestInterceptResp{Headers: respHeaders})
			}
			return emptyInterceptEnvelope, nil
		}

		if srcFmt == "" || srcFmt == "openai" {
			headerSID := parsedHdrs.sessionID
			metaSID := extractSessionIDFromHostMetadata(req.Metadata)
			parentSessionID := extractParentSessionIDFromRequest(req.Metadata, headerSID)

			var outBody []byte
			resolvedSessionID := headerSID
			if len(reqBody) > 0 {
				model := req.Model
				if model == "" {
					model = req.RequestedModel
				}
				out, changed, derivedSID := transformMistralChatRequestDetailed(reqBody, model, cfg, RequestContext{
					SessionID:           headerSID,
					SessionFromClaudeID: parsedHdrs.sessionFromClaudeID,
					FallbackSessionID:   metaSID,
					ParentSessionID:     parentSessionID,
				})
				if changed {
					outBody = out
				}
				if derivedSID != "" {
					resolvedSessionID = derivedSID
				}
			} else if resolvedSessionID == "" {
				resolvedSessionID = metaSID
			}
			if cfg.EmulateVibeClient {
				affinitySeed := extractParentSessionIDFromRequest(req.Metadata, resolvedSessionID)
				if affinitySeed == "" {
					affinitySeed = resolvedSessionID
				}
				if affinityUUID := NormalizeToVibeUUID(affinitySeed); affinityUUID != "" {
					if !strings.EqualFold(parsedHdrs.xAffinity, affinityUUID) {
						setRespHeader("X-Affinity", affinityUUID)
					}
				}
			}
			if len(outBody) > 0 || len(respHeaders) > 0 {
				return okEnvelope(requestInterceptResp{Headers: respHeaders, Body: outBody})
			}
			return emptyInterceptEnvelope, nil
		}

		// Cross-protocol request (claude / openai-response / gemini -> openai):
		// extract session/fingerprint aligned with CPA host priority, strip unsupported source thinking,
		// emulate Vibe headers, and record exact target for request.normalize (leaving prompt_cache_key to CPA host).
		sessionID := ""
		if parsedHdrs.sessionFromClaudeID && parsedHdrs.sessionID != "" {
			sessionID = parsedHdrs.sessionID
		} else {
			claudeSID, bodySID := extractBodySessionIDs(reqBody)
			if claudeSID != "" {
				sessionID = sanitizeClientSessionID(claudeSID)
			} else if parsedHdrs.sessionID != "" {
				sessionID = parsedHdrs.sessionID
			} else if bodySID != "" {
				sessionID = sanitizeClientSessionID(bodySID)
			}
		}
		if sessionID == "" {
			sessionID = extractSessionIDFromHostMetadata(req.Metadata)
		}
		parentSessionID := extractParentSessionIDFromRequest(req.Metadata, sessionID)
		if cfg.EmulateVibeClient {
			affinitySeed := parentSessionID
			if affinitySeed == "" {
				affinitySeed = sessionID
			}
			if affinityUUID := NormalizeToVibeUUID(affinitySeed); affinityUUID != "" {
				if !strings.EqualFold(parsedHdrs.xAffinity, affinityUUID) {
					setRespHeader("X-Affinity", affinityUUID)
				}
			}
		}
		fp, rootFP := extractCrossProtoFingerprintsFromSourceBody(srcFmt, reqBody)
		if cfg.EmulateVibeClient && respHeaders["X-Affinity"] == nil && parsedHdrs.xAffinity == "" && rootFP != "" {
			// Synthesize a stable root-session UUID from the conversation-root fingerprint so X-Affinity
			// stays sticky across turns and matches request.normalize's metadata.session_id.
			rootUUID := formatDeterministicUUID("cpa-mistral-compat:cross-root:v1", srcFmt+"|"+strings.ToLower(strings.TrimSpace(stripThinkingSuffix(req.Model)))+"|"+rootFP)
			sessionID = rootUUID
			setRespHeader("X-Affinity", rootUUID)
		}
		var outBody []byte
		workingBody := reqBody
		if len(workingBody) > 0 {
			if out, changed := StripUnsupportedSourceThinking(workingBody, srcFmt, req.Model, req.RequestedModel); changed {
				workingBody = out
				outBody = out
			}
			if out, changed := sanitizeOverlongSourcePromptCacheKey(workingBody); changed {
				workingBody = out
				outBody = out
			}
		}
		expectedNormCalls := 1
		if len(outBody) > 0 {
			// When intercept_after mutates Body, CPA's TranslateRequestPair invokes request.normalize
			// for both originalPayload and working requestPayload.
			expectedNormCalls = 2
		}
		markCrossProtoMistralTarget(srcFmt, req.Model, req.Model, fp, sessionID, parentSessionID, expectedNormCalls)
		if req.RequestedModel != "" && !strings.EqualFold(strings.TrimSpace(stripThinkingSuffix(req.RequestedModel)), strings.TrimSpace(stripThinkingSuffix(req.Model))) {
			markCrossProtoMistralTarget(srcFmt, req.RequestedModel, req.Model, fp, sessionID, parentSessionID, expectedNormCalls)
		}
		if len(outBody) > 0 || len(respHeaders) > 0 {
			return okEnvelope(requestInterceptResp{Headers: respHeaders, Body: outBody})
		}
		return emptyInterceptEnvelope, nil

	case "request.normalize":
		cfg := getConfig()
		if !cfg.Enabled {
			return emptyPayloadEnvelope, nil
		}
		req, err := decodeRequestTransformMeta(reqBytes)
		if err != nil {
			return emptyPayloadEnvelope, nil
		}
		toFmt := strings.ToLower(strings.TrimSpace(req.ToFormat))
		if toFmt != "" && toFmt != "openai" {
			return emptyPayloadEnvelope, nil
		}
		fromFmt := strings.ToLower(strings.TrimSpace(req.FromFormat))
		// Same-protocol OpenAI requests are already gated by selected_auth_id and normalized in request.intercept_after.
		if fromFmt == "" || fromFmt == "openai" {
			return emptyPayloadEnvelope, nil
		}
		if !hasAnyCrossProtoMistralTarget(fromFmt, req.Model) {
			return emptyPayloadEnvelope, nil
		}
		reqBody := decodeInterceptBody(req.RawBody)
		if len(reqBody) == 0 {
			return emptyPayloadEnvelope, nil
		}
		fp := extractCrossProtoFingerprintFromOpenAIBody(reqBody)
		bodySessionHint := extractBodySessionHintForCrossProto(reqBody)
		targetInfo, ok := getCrossProtoMistralTarget(fromFmt, req.Model, fp, bodySessionHint)
		if !ok {
			return emptyPayloadEnvelope, nil
		}
		effectiveModel := targetInfo.upstreamModel
		if effectiveModel == "" {
			effectiveModel = req.Model
		}
		if out, changed := TransformMistralChatRequestWithContext(reqBody, effectiveModel, cfg, RequestContext{
			SessionID:       targetInfo.sessionID,
			ParentSessionID: targetInfo.parentSessionID,
		}); changed {
			return okEnvelope(payloadResp{Body: out})
		}
		return emptyPayloadEnvelope, nil

	case "response.normalize_before":
		cfg := getConfig()
		if !cfg.Enabled {
			return emptyPayloadEnvelope, nil
		}
		req, err := decodeResponseTransformRequest(reqBytes)
		if err != nil || len(req.Body) == 0 {
			return emptyPayloadEnvelope, nil
		}
		fromFmt := strings.ToLower(strings.TrimSpace(req.FromFormat))
		if fromFmt != "" && fromFmt != "openai" {
			return emptyPayloadEnvelope, nil
		}
		scope := resolveResponseNormalizationScope(req.Model, cfg)
		if scope == responseScopeNone {
			return emptyPayloadEnvelope, nil
		}
		if out, changed := transformMistralResponseWithScope(req.Body, scope); changed {
			return okEnvelope(payloadResp{Body: out})
		}
		return emptyPayloadEnvelope, nil

	default:
		return errorEnvelope("unknown_method", "unknown method: "+method), nil
	}
}

func callHostAPI(method string, payload []byte) ([]byte, bool) {
	cMethod := C.CString(method)
	defer C.free(unsafe.Pointer(cMethod))
	var resp C.cliproxy_buffer
	var reqPtr *C.uint8_t
	if len(payload) > 0 {
		reqPtr = (*C.uint8_t)(C.cpa_copy_out(unsafe.Pointer(&payload[0]), C.size_t(len(payload))))
		if reqPtr == nil {
			return nil, false
		}
		defer C.free(unsafe.Pointer(reqPtr))
	}
	rc := C.cpa_call_host_api(cMethod, reqPtr, C.size_t(len(payload)), &resp)
	if resp.ptr != nil {
		defer C.cpa_free_host_buffer(resp.ptr, resp.len)
	}
	if rc != 0 || resp.ptr == nil || uint64(resp.len) > maxHostResponseBytes || uint64(resp.len) > math.MaxInt32 {
		return nil, false
	}
	out := C.GoBytes(resp.ptr, C.int(resp.len))
	var env envelope
	if json.Unmarshal(out, &env) != nil || !env.OK {
		return nil, false
	}
	return env.Result, true
}

func isMistralBaseURL(baseURL string) bool {
	b := strings.TrimSpace(baseURL)
	if b == "" {
		return false
	}
	if !strings.Contains(b, "://") {
		b = "https://" + b
	}
	u, err := url.Parse(b)
	if err != nil {
		return false
	}
	host := strings.ToLower(strings.TrimSuffix(u.Hostname(), "."))
	return host == "mistral.ai" || strings.HasSuffix(host, ".mistral.ai")
}

func isMistralProviderKey(provider, baseURL string, cfg Config) bool {
	p := strings.ToLower(strings.TrimSpace(provider))
	if isMistralBaseURL(baseURL) || strings.Contains(p, "mistral") {
		return true
	}
	for _, list := range [][]string{builtinMistralProviders, cfg.Providers} {
		for _, cp := range list {
			cpLow := strings.ToLower(strings.TrimSpace(cp))
			if cpLow != "" && (p == cpLow || p == "openai-compatible-"+cpLow) {
				return true
			}
		}
	}
	return false
}

func isMistralCredential(authID, authIndex string) bool {
	credMu.RLock()
	defer credMu.RUnlock()
	if authID != "" && mistralCredIDs[authID] {
		return true
	}
	if authIndex != "" && mistralCredIDs[authIndex] {
		return true
	}
	return false
}

func isIDResolvedLocked(id string, now time.Time) bool {
	if id == "" || knownCredIDs[id] {
		return true
	}
	if exp, ok := unknownCredCache[id]; ok && now.Before(exp) {
		return true
	}
	return false
}

func isCredentialsFreshLocked(unseenID1, unseenID2 string) bool {
	now := time.Now()
	if !discoveryBackoffUntil.IsZero() && now.Before(discoveryBackoffUntil) {
		// Short backoff after a failed or empty discovery snapshot coalesces concurrent bursts.
		return true
	}
	fresh := !lastDiscovery.IsZero() && now.Sub(lastDiscovery) < discoveryFreshTTL && len(knownCredIDs) > 0
	if fresh && !isIDResolvedLocked(unseenID1, now) {
		fresh = false
	}
	if fresh && !isIDResolvedLocked(unseenID2, now) {
		fresh = false
	}
	return fresh
}

func refreshCredentials(callbackID, unseenID1, unseenID2 string, cfg Config) {
	if callbackID == "" {
		return
	}
	credMu.RLock()
	fresh := isCredentialsFreshLocked(unseenID1, unseenID2)
	credMu.RUnlock()
	if fresh {
		return
	}

	refreshMu.Lock()
	defer refreshMu.Unlock()

	credMu.RLock()
	fresh = isCredentialsFreshLocked(unseenID1, unseenID2)
	credMu.RUnlock()
	if fresh {
		return
	}

	startGen := configGen.Load()
	reqBody, _ := json.Marshal(map[string]string{"host_callback_id": callbackID})
	caller := hostAPICaller

	// Issue host.auth.list and host.auth.models concurrently inside the active callback window
	// so expiration pays one RTT instead of two sequential C ABI round-trips.
	var (
		listRaw, modelsRaw []byte
		listCallOK         bool
		modelsCallOK       bool
		wg                 sync.WaitGroup
	)
	wg.Add(2)
	go func() {
		defer wg.Done()
		defer func() { _ = recover() }()
		listRaw, listCallOK = caller("host.auth.list", reqBody)
	}()
	go func() {
		defer wg.Done()
		defer func() { _ = recover() }()
		modelsRaw, modelsCallOK = caller("host.auth.models", reqBody)
	}()
	wg.Wait()

	nextMistral := map[string]bool{}
	nextKnown := map[string]bool{}
	listOK := false

	if listCallOK {
		var listResp struct {
			Files []struct {
				ID        string `json:"id"`
				AuthIndex string `json:"auth_index"`
				Provider  string `json:"provider"`
				BaseURL   string `json:"base_url"`
			} `json:"files"`
		}
		if json.Unmarshal(listRaw, &listResp) == nil {
			listOK = true
			for _, f := range listResp.Files {
				if f.ID != "" {
					nextKnown[f.ID] = true
				}
				if f.AuthIndex != "" {
					nextKnown[f.AuthIndex] = true
				}
				if isMistralProviderKey(f.Provider, f.BaseURL, cfg) {
					if f.ID != "" {
						nextMistral[f.ID] = true
					}
					if f.AuthIndex != "" {
						nextMistral[f.AuthIndex] = true
					}
				}
			}
		}
	}

	modelsOK := false
	nextMistralModels := map[string]bool{}
	nextNonMistralModels := map[string]bool{}
	if modelsCallOK {
		var modelsResp struct {
			Credentials []struct {
				ID        string   `json:"id"`
				AuthIndex string   `json:"auth_index"`
				Provider  string   `json:"provider"`
				Models    []string `json:"models"`
			} `json:"credentials"`
		}
		if json.Unmarshal(modelsRaw, &modelsResp) == nil {
			modelsOK = true
			for _, c := range modelsResp.Credentials {
				if c.ID != "" {
					nextKnown[c.ID] = true
				}
				if c.AuthIndex != "" {
					nextKnown[c.AuthIndex] = true
				}
				if nextMistral[c.ID] || nextMistral[c.AuthIndex] || isMistralProviderKey(c.Provider, "", cfg) {
					if c.ID != "" {
						nextMistral[c.ID] = true
					}
					if c.AuthIndex != "" {
						nextMistral[c.AuthIndex] = true
					}
				}
			}
			for _, c := range modelsResp.Credentials {
				isM := nextMistral[c.ID] || nextMistral[c.AuthIndex] || isMistralProviderKey(c.Provider, "", cfg)
				for _, m := range c.Models {
					k := normResponseModelKey(m)
					if k == "" {
						continue
					}
					if isM {
						nextMistralModels[k] = true
					} else {
						nextNonMistralModels[k] = true
					}
				}
			}
		}
	}

	now := time.Now()
	if configGen.Load() != startGen {
		return
	}

	credMu.Lock()
	if configGen.Load() != startGen {
		credMu.Unlock()
		return
	}
	if !listOK && !modelsOK {
		discoveryBackoffUntil = now.Add(discoveryNegativeTTL)
		credMu.Unlock()
		return
	}
	if len(nextKnown) > 0 || (listOK && modelsOK) {
		mistralCredIDs = nextMistral
		knownCredIDs = nextKnown
	}
	if listOK || modelsOK {
		lastDiscovery = now
	}
	if len(knownCredIDs) == 0 || !modelsOK {
		discoveryBackoffUntil = now.Add(discoveryNegativeTTL)
	} else {
		discoveryBackoffUntil = time.Time{}
	}

	// Cache missing auth IDs briefly so concurrent bursts for an unknown ID coalesce onto one refresh.
	if len(unknownCredCache) >= 512 {
		clear(unknownCredCache)
	}
	for _, id := range []string{unseenID1, unseenID2} {
		if id != "" && !knownCredIDs[id] {
			unknownCredCache[id] = now.Add(discoveryNegativeTTL)
		} else if id != "" {
			delete(unknownCredCache, id)
		}
	}
	credMu.Unlock()

	if modelsOK {
		respModelMu.Lock()
		if configGen.Load() == startGen {
			mistralResponseModels = nextMistralModels
			nonMistralResponseModels = nextNonMistralModels
			invalidateRespScopeCache()
		}
		respModelMu.Unlock()
	}
}

func okEnvelope(v any) ([]byte, error) {
	raw, err := marshalNoEscape(v)
	if err != nil {
		return nil, err
	}
	return marshalNoEscape(envelope{OK: true, Result: raw})
}

func errorEnvelope(code, message string) []byte {
	raw, _ := marshalNoEscape(envelope{OK: false, Error: &envelopeError{Code: code, Message: message}})
	return raw
}

func writeResponse(response *C.cliproxy_buffer, raw []byte) bool {
	if response == nil || len(raw) == 0 {
		return false
	}
	ptr := C.cpa_copy_out(unsafe.Pointer(&raw[0]), C.size_t(len(raw)))
	if ptr == nil {
		return false
	}
	response.ptr = ptr
	response.len = C.size_t(len(raw))
	return true
}
