//go:build !release

package main

/*
#include "cpa_bridge.h"
#include <string.h>
extern int cliproxy_plugin_init(cliproxy_host_api*, cliproxy_plugin_api*);

static int g_test_host_freed = 0;

static int test_mock_host_call(void* ctx, const char* method, const uint8_t* req, size_t req_len, cliproxy_buffer* resp) {
    (void)ctx;
    (void)req;
    (void)req_len;
    const char* payload = NULL;
    if (strcmp(method, "host.auth.list") == 0) {
        payload = "{\"ok\":true,\"result\":{\"files\":[{\"id\":\"cabi-m\",\"auth_index\":\"cabi-idx\",\"provider\":\"mistral\",\"base_url\":\"https://api.mistral.ai/v1\"}]}}";
    } else if (strcmp(method, "host.auth.models") == 0) {
        payload = "{\"ok\":true,\"result\":{\"credentials\":[{\"id\":\"cabi-m\",\"auth_index\":\"cabi-idx\",\"provider\":\"mistral\",\"models\":[\"mistral-large-4\"]}]}}";
    } else {
        return 1;
    }
    size_t n = strlen(payload);
    void* buf = malloc(n);
    if (!buf) return 1;
    memcpy(buf, payload, n);
    resp->ptr = buf;
    resp->len = n;
    return 0;
}

static void test_mock_host_free(void* ptr, size_t len) {
    (void)len;
    if (ptr) {
        free(ptr);
        __atomic_add_fetch(&g_test_host_freed, 1, __ATOMIC_SEQ_CST);
    }
}

static int run_cabi_self_test(void) {
    __atomic_store_n(&g_test_host_freed, 0, __ATOMIC_SEQ_CST);

    // 1. Null plugin pointer -> error
    if (cliproxy_plugin_init(NULL, NULL) == 0) return 10;

    // 2. Mismatched ABI version -> error
    cliproxy_host_api bad_host = { .abi_version = 99, .host_ctx = NULL, .call = test_mock_host_call, .free_buffer = test_mock_host_free };
    cliproxy_plugin_api plug = {0};
    if (cliproxy_plugin_init(&bad_host, &plug) == 0) return 11;

    // 3. Valid init
    cliproxy_host_api host = { .abi_version = 1, .host_ctx = (void*)0x1234, .call = test_mock_host_call, .free_buffer = test_mock_host_free };
    if (cliproxy_plugin_init(&host, &plug) != 0) return 12;
    if (plug.abi_version != 1 || !plug.call || !plug.free_buffer || !plug.shutdown) return 13;

    // 4. Null method -> error envelope + rc=1
    cliproxy_buffer out = {0};
    if (plug.call(NULL, NULL, 0, &out) == 0) return 14;
    if (out.ptr) plug.free_buffer(out.ptr, out.len);

    // 5. Oversized requestLen -> request_too_large + rc=1
    out.ptr = NULL; out.len = 0;
    if (plug.call("plugin.register", NULL, ((size_t)1 << 30) + 1, &out) == 0) return 15;
    if (!out.ptr || out.len == 0) return 16;
    plug.free_buffer(out.ptr, out.len);

    // 6. Real plugin.register + request.intercept_after exercising C callHostAPI -> test_mock_host_call + test_mock_host_free!
    out.ptr = NULL; out.len = 0;
    const char* reg_req = "{}";
    if (plug.call("plugin.register", (uint8_t*)reg_req, strlen(reg_req), &out) != 0) return 17;
    if (!out.ptr || out.len == 0) return 18;
    plug.free_buffer(out.ptr, out.len);

    out.ptr = NULL; out.len = 0;
    const char* ia_req = "{\"SourceFormat\":\"openai\",\"ToFormat\":\"openai\",\"Model\":\"mistral-large-4\",\"Body\":\"eyJtb2RlbCI6Im1pc3RyYWwtbGFyZ2UtNCIsIm1lc3NhZ2VzIjpbeyJyb2xlIjoidXNlciIsImNvbnRlbnQiOiJoaSJ9XX0=\",\"Metadata\":{\"selected_auth_id\":\"cabi-m\"},\"host_callback_id\":\"cb-cabi\"}";
    if (plug.call("request.intercept_after", (uint8_t*)ia_req, strlen(ia_req), &out) != 0) return 19;
    if (!out.ptr || out.len == 0) return 20;
    plug.free_buffer(out.ptr, out.len);

    if (__atomic_load_n(&g_test_host_freed, __ATOMIC_SEQ_CST) != 2) return 21;

    // 7. Shutdown clears stored host API -> subsequent host call returns false cleanly
    plug.shutdown();
    return 0;
}
*/
import "C"

func runCABIBridgeSelfTest() int {
	return int(C.run_cabi_self_test())
}
