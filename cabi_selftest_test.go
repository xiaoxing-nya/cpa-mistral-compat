//go:build !release

package main

import "testing"

func TestCABIBridgeEndToEnd(t *testing.T) {
	resetPluginStateForTest()
	t.Cleanup(resetPluginStateForTest)

	if rc := runCABIBridgeSelfTest(); rc != 0 {
		t.Fatalf("C ABI self-test failed with code %d", rc)
	}
	// Also verify callHostAPI returns false cleanly when host API was cleared by shutdown
	if _, ok := callHostAPI("host.auth.list", []byte(`{"host_callback_id":"x"}`)); ok {
		t.Fatal("expected callHostAPI to return false after cliproxyPluginShutdown")
	}
}
