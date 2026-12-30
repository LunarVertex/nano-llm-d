package worker

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"strings"
	"testing"
	"time"
)

func TestPrefixCacheHitMissAndEviction(t *testing.T) {
	sharedPrefix := strings.Repeat("A", BlockSize*3) // 3 full 64B blocks
	promptA := []byte(sharedPrefix + strings.Repeat("B", BlockSize))
	promptB := []byte(sharedPrefix + strings.Repeat("C", BlockSize))

	cache := NewPrefixCache(5)

	// Cold access: 0 hits out of 4 blocks.
	hits, total := cache.MatchAndPopulate(HashPrefixBlocks(promptA))
	if hits != 0 || total != 4 {
		t.Fatalf("cold access: got hits=%d total=%d, want 0/4", hits, total)
	}

	// Warm shared prefix: first 3 blocks hit, 4th diverged block misses.
	hits, total = cache.MatchAndPopulate(HashPrefixBlocks(promptB))
	if hits != 3 || total != 4 {
		t.Fatalf("shared prefix access: got hits=%d total=%d, want 3/4", hits, total)
	}

	// Capacity is 5 blocks; inserting 5 completely new blocks must evict prior blocks.
	promptEvict := []byte(strings.Repeat("Z", BlockSize*5))
	hits, total = cache.MatchAndPopulate(HashPrefixBlocks(promptEvict))
	if hits != 0 || total != 5 {
		t.Fatalf("evict insert: got hits=%d total=%d, want 0/5", hits, total)
	}

	// Original prefix should now miss after LRU eviction.
	hits, _ = cache.MatchAndPopulate(HashPrefixBlocks(promptA))
	if hits != 0 {
		t.Fatalf("expected 0 hits after full LRU eviction, got %d", hits)
	}

	stats := cache.Stats()
	if stats.Entries != 5 || stats.HitBlocks != 3 {
		t.Fatalf("unexpected cache stats: %+v", stats)
	}
}

func TestWorkerSSEStreamingAndCacheSpeedup(t *testing.T) {
	w := New(Config{
		ID:                  "test-w0",
		CacheCapacityBlocks: 32,
		MaxConcurrency:      2,
		PrefillPerBlock:     12 * time.Millisecond,
		CachedBlockCost:     1 * time.Millisecond,
		TPOT:                3 * time.Millisecond,
	})
	url, shutdown, err := w.StartServer("127.0.0.1:0")
	if err != nil {
		t.Fatalf("StartServer: %v", err)
	}
	defer func() { _ = shutdown(context.Background()) }()

	body, _ := json.Marshal(ChatRequest{
		Model:     "nano-llm-8b",
		MaxTokens: 4,
		Stream:    true,
		Messages: []ChatMessage{
			{Role: "system", Content: strings.Repeat("System prompt block content! ", 15)},
			{Role: "user", Content: "Hello"},
		},
	})

	// 1. Cold request
	t0 := time.Now()
	resp1, err := http.Post(url+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("cold post: %v", err)
	}
	raw1, _ := io.ReadAll(resp1.Body)
	_ = resp1.Body.Close()
	coldDur := time.Since(t0)

	if resp1.Header.Get("X-Prefix-Cache-Hits") != "0" {
		t.Fatalf("expected 0 cache hits on cold request, got %s", resp1.Header.Get("X-Prefix-Cache-Hits"))
	}
	if !strings.Contains(string(raw1), "data: [DONE]") {
		t.Fatalf("missing SSE [DONE] trailer")
	}

	// 2. Warm request with identical prompt must hit 100% of blocks and finish much faster.
	t1 := time.Now()
	resp2, err := http.Post(url+"/v1/chat/completions", "application/json", bytes.NewReader(body))
	if err != nil {
		t.Fatalf("warm post: %v", err)
	}
	_, _ = io.ReadAll(resp2.Body)
	_ = resp2.Body.Close()
	warmDur := time.Since(t1)

	if resp2.Header.Get("X-Prefix-Cache-Hits") != resp2.Header.Get("X-Prefix-Cache-Total") {
		t.Fatalf("expected full cache hit, got %s/%s",
			resp2.Header.Get("X-Prefix-Cache-Hits"), resp2.Header.Get("X-Prefix-Cache-Total"))
	}
	if warmDur >= coldDur {
		t.Fatalf("expected warm request (%v) to be faster than cold request (%v)", warmDur, coldDur)
	}
}

func TestWorkerAcceptsArrayAndNullContent(t *testing.T) {
	w := New(Config{ID: "test-parts", CacheCapacityBlocks: 32, MaxConcurrency: 2})
	url, shutdown, err := w.StartServer("127.0.0.1:0")
	if err != nil {
		t.Fatalf("StartServer: %v", err)
	}
	defer func() { _ = shutdown(context.Background()) }()
	body := `{"model":"m","max_tokens":2,"stream":false,"messages":[` +
		`{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}}]},` +
		`{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.invalid/x.png"},"text":123},{"type":"text","text":"hello"}]}]}`
	resp, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		raw, _ := io.ReadAll(resp.Body)
		t.Fatalf("status = %d, want 200: %s", resp.StatusCode, raw)
	}
}

func TestChatMessageUnmarshalFlattensTextParts(t *testing.T) {
	var msg ChatMessage
	err := json.Unmarshal([]byte(`{"role":"user","content":[{"type":"text","text":"hel"},{"type":"image_url","image_url":{"url":"u"}},{"type":"text","text":"lo"}]}`), &msg)
	if err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if msg.Content != "hello" {
		t.Fatalf("Content = %q, want %q", msg.Content, "hello")
	}
}
