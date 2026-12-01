PLUGIN_NAME := cpa-mistral-compat
HOST_ARCH   := $(shell uname -m)

ifndef CC_AMD64
ifneq ($(wildcard /tmp/zig/zig),)
CC_AMD64 := /tmp/zig/zig cc -target x86_64-linux-gnu.2.17
else ifeq ($(HOST_ARCH),x86_64)
CC_AMD64 := gcc
else ifneq ($(shell command -v x86_64-linux-gnu-gcc 2>/dev/null),)
CC_AMD64 := x86_64-linux-gnu-gcc
endif
endif

ifndef CC_ARM64
ifneq ($(wildcard /tmp/zig/zig),)
CC_ARM64 := /tmp/zig/zig cc -target aarch64-linux-gnu.2.17
else ifeq ($(HOST_ARCH),aarch64)
CC_ARM64 := gcc
else ifneq ($(shell command -v aarch64-linux-gnu-gcc 2>/dev/null),)
CC_ARM64 := aarch64-linux-gnu-gcc
endif
endif

.PHONY: test build-amd64 build-arm64 build clean

test:
	go vet ./...
	go test -race -v ./...

build-amd64:
	@test -n "$(CC_AMD64)" || { echo "amd64 compiler not found; set CC_AMD64" >&2; exit 1; }
	mkdir -p dist
	CC="$(CC_AMD64)" CGO_ENABLED=1 GOOS=linux GOARCH=amd64 go build -trimpath -ldflags="-s -w" -tags release -buildmode=c-shared -o dist/$(PLUGIN_NAME)-linux-amd64.so .
	rm -f dist/*.h

build-arm64:
	@test -n "$(CC_ARM64)" || { echo "arm64 cross-compiler not found; set CC_ARM64 (e.g. aarch64-linux-gnu-gcc)" >&2; exit 1; }
	mkdir -p dist
	CC="$(CC_ARM64)" CGO_ENABLED=1 GOOS=linux GOARCH=arm64 go build -trimpath -ldflags="-s -w" -tags release -buildmode=c-shared -o dist/$(PLUGIN_NAME)-linux-arm64.so .
	rm -f dist/*.h

build: build-amd64 build-arm64

clean:
	rm -rf dist/
