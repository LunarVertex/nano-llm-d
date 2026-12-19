package pd

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/LunarVertex/nano-llm-d/router"
	"github.com/LunarVertex/nano-llm-d/worker"
)

func TestPDOrchestratorEndToEnd(t *testing.T) {
	pw := worker.New(worker.Config{
		ID: "prefill-0", CacheCapacityBlocks: 16, MaxConcurrency: 2,
		PrefillPerBlock: 2 * time.Millisecond, CachedBlockCost: 200 * time.Microsecond, TPOT: 2 * time.Millisecond,
	})
	dw := worker.New(worker.Config{
		ID: "decode-0", CacheCapacityBlocks: 16, MaxConcurrency: 4, TPOT: 2 * time.Millisecond,
	})

	pURL, pStop, err := pw.StartServer("127.0.0.1:0")
	if err != nil {
		t.Fatalf("prefill server: %v", err)
	}
	defer func() { _ = pStop(context.Background()) }()

	dURL, dStop, err := dw.StartServer("127.0.0.1:0")
	if err != nil {
		t.Fatalf("decode server: %v", err)
	}
	defer func() { _ = dStop(context.Background()) }()

	pEP, _ := router.NewEndpointState("prefill-0", pURL)
	dEP, _ := router.NewEndpointState("decode-0", dURL)

	orch := NewOrchestrator(DefaultConfig(), []*router.EndpointState{pEP}, []*router.EndpointState{dEP})
	gw := httptest.NewServer(orch)
	defer gw.Close()

	payload, _ := json.Marshal(worker.ChatRequest{
		Model:     "nano-llm-8b",
		MaxTokens: 5,
		Stream:    true,
		Messages:  []worker.ChatMessage{{Role: "user", Content: strings.Repeat("PD test block ", 10)}},
	})

	resp, err := http.Post(gw.URL+"/v1/chat/completions", "application/json", bytes.NewReader(payload))
	if err != nil {
		t.Fatalf("PD post: %v", err)
	}
	raw, _ := io.ReadAll(resp.Body)
	_ = resp.Body.Close()

	if resp.Header.Get("X-PD-Prefill-Worker") != "prefill-0" {
		t.Fatalf("missing prefill worker header: %v", resp.Header)
	}
	// Count emitted token SSE lines (excluding [DONE]): must equal MaxTokens (5).
	tokenEvents := 0
	for _, line := range strings.Split(string(raw), "\n") {
		if strings.HasPrefix(line, "data:") && !strings.Contains(line, "[DONE]") {
			tokenEvents++
		}
	}
	if tokenEvents != 5 {
		t.Fatalf("expected 5 total tokens across Prefill(1)+Decode(4), got %d:\n%s", tokenEvents, string(raw))
	}
}

func TestBlockHashParityWorkerAndRouter(t *testing.T) {
	samples := [][]byte{
		{},
		[]byte("short"),
		[]byte(strings.Repeat("A", worker.BlockSize)),
		[]byte(strings.Repeat("B", worker.BlockSize*3+17)),
	}
	for i, s := range samples {
		wh := worker.HashPrefixBlocks(s)
		rh := router.HashPromptBytes(s)
		if len(wh) != len(rh) {
			t.Fatalf("sample %d: length mismatch worker=%d router=%d", i, len(wh), len(rh))
		}
		for j := range wh {
			if wh[j] != rh[j] {
				t.Fatalf("sample %d block %d: worker=%#x router=%#x", i, j, wh[j], rh[j])
			}
		}
	}
}

func TestPDOrchestratorUpstreamError(t *testing.T) {
	bad := httptest.NewServer(http.HandlerFunc(func(rw http.ResponseWriter, _ *http.Request) {
		http.Error(rw, "boom", http.StatusInternalServerError)
	}))
	defer bad.Close()

	ep, _ := router.NewEndpointState("bad-0", bad.URL)
	orch := NewOrchestrator(DefaultConfig(), []*router.EndpointState{ep}, []*router.EndpointState{ep})
	gw := httptest.NewServer(orch)
	defer gw.Close()

	resp, err := http.Post(gw.URL+"/v1/chat/completions", "application/json", strings.NewReader(`{"model":"m","stream":true,"messages":[{"role":"user","content":"hi"}]}`))
	if err != nil {
		t.Fatalf("post: %v", err)
	}
	_ = resp.Body.Close()
	if resp.StatusCode != http.StatusInternalServerError {
		t.Fatalf("expected status 500 from failing prefill worker, got %d", resp.StatusCode)
	}
}
