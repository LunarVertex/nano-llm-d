package router

import (
	"bytes"
	"context"
	"io"
	"net/http"
	"strings"
	"testing"
)

func TestKVAwareScoringAffinityAndSpillover(t *testing.T) {
	ep0, _ := NewEndpointState("w0", "http://127.0.0.1:9000")
	ep1, _ := NewEndpointState("w1", "http://127.0.0.1:9001")
	endpoints := []*EndpointState{ep0, ep1}

	picker := NewKVAwarePicker(KVAwareConfig{
		WorkerCacheBlocks: 16,
		CacheWeight:       0.80,
		LoadWeight:        0.25,
		SaturationLoad:    4.0,
	})

	sysPrefix := strings.Repeat("SharedSystemContext_", 16) // 320B = 5 blocks
	hashesA := HashPromptBytes([]byte(sysPrefix + "UserTurn_1____"))
	hashesB := HashPromptBytes([]byte(sysPrefix + "UserTurn_2____"))

	reqA := &InferenceRequest{BlockHashes: hashesA}
	reqB := &InferenceRequest{BlockHashes: hashesB}

	// 1. Initial cold pick populates prefix index on chosen worker.
	first, err := picker.Pick(context.Background(), reqA, endpoints)
	if err != nil {
		t.Fatalf("Pick failed: %v", err)
	}

	// 2. Subsequent request sharing prefix must prefer the warm worker even under moderate load.
	first.SetLoad(2)
	second, err := picker.Pick(context.Background(), reqB, endpoints)
	if err != nil {
		t.Fatalf("Pick 2 failed: %v", err)
	}
	if second.ID != first.ID {
		t.Fatalf("expected KVAware to stick to warm worker %s, got %s", first.ID, second.ID)
	}

	// 3. When the warm worker becomes severely overloaded, load penalty outweighs cache score -> spillover.
	first.SetLoad(16) // loadPenalty = 0.25 * (16/4) = 1.0 > max cache score 0.80
	third, err := picker.Pick(context.Background(), reqB, endpoints)
	if err != nil {
		t.Fatalf("Pick 3 failed: %v", err)
	}
	if third.ID == first.ID {
		t.Fatalf("expected overload spillover away from %s under queue depth 16", first.ID)
	}
}

func TestInspectRequestLargeBodyStitching(t *testing.T) {
	bp := NewBufferPool()
	// Build a body larger than MaxPrefixInspectBytes (16KB) to verify zero byte loss on stitch.
	largePayload := `{"model":"nano","stream":true,"messages":[{"role":"user","content":"` +
		strings.Repeat("X", MaxPrefixInspectBytes+4096) + `"}]}`

	httpReq, err := http.NewRequest(http.MethodPost, "http://localhost/v1/chat/completions", strings.NewReader(largePayload))
	if err != nil {
		t.Fatalf("NewRequest: %v", err)
	}

	infReq, err := InspectRequest(httpReq, bp)
	if err != nil {
		t.Fatalf("InspectRequest: %v", err)
	}
	if len(infReq.BlockHashes) == 0 {
		t.Fatalf("expected non-empty block hashes from prefix inspection")
	}

	restored, err := io.ReadAll(httpReq.Body)
	if err != nil {
		t.Fatalf("reading stitched body: %v", err)
	}
	if !bytes.Equal(restored, []byte(largePayload)) {
		t.Fatalf("stitched body mismatch: got %d bytes, want %d bytes", len(restored), len(largePayload))
	}
}
