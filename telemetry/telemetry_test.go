package telemetry

import (
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestSSETelemetryTimingAccuracy(t *testing.T) {
	col := NewCollector("KVAware")

	// Simulate an SSE upstream with 45ms TTFT and 3 intervals of 20ms TPOT (4 tokens total),
	// intentionally splitting one SSE line across two Write calls.
	upstream := http.HandlerFunc(func(rw http.ResponseWriter, _ *http.Request) {
		rw.Header().Set("Content-Type", "text/event-stream")
		rw.Header().Set("X-Prefix-Cache-Hits", "8")
		rw.Header().Set("X-Prefix-Cache-Total", "10")
		rw.WriteHeader(http.StatusOK)

		time.Sleep(45 * time.Millisecond)
		_, _ = rw.Write([]byte("data: {\"tok\":1}\n\n")) // Token 1 (TTFT)

		time.Sleep(20 * time.Millisecond)
		_, _ = rw.Write([]byte("dat"))
		_, _ = rw.Write([]byte("a: {\"tok\":2}\n\n")) // Token 2 (split write)

		time.Sleep(20 * time.Millisecond)
		_, _ = rw.Write([]byte("data: {\"tok\":3}\n\n")) // Token 3

		time.Sleep(20 * time.Millisecond)
		_, _ = rw.Write([]byte("data: {\"tok\":4}\n\ndata: [DONE]\n\n")) // Token 4 + [DONE]
	})

	srv := httptest.NewServer(col.Wrap(upstream))
	defer srv.Close()

	resp, err := http.Get(srv.URL)
	if err != nil {
		t.Fatalf("GET: %v", err)
	}
	if _, err := io.Copy(io.Discard, resp.Body); err != nil {
		t.Fatalf("read stream: %v", err)
	}
	_ = resp.Body.Close()

	sum := col.Snapshot()
	if sum.Requests != 1 || sum.TotalTokens != 4 {
		t.Fatalf("got requests=%d tokens=%d, want 1 and 4", sum.Requests, sum.TotalTokens)
	}
	if sum.CacheHitRatePct != 80.0 {
		t.Fatalf("got cache hit rate %.1f%%, want 80.0%%", sum.CacheHitRatePct)
	}
	if sum.P50TTFT < 35*time.Millisecond || sum.P50TTFT > 90*time.Millisecond {
		t.Fatalf("TTFT out of expected ~45ms window: %v", sum.P50TTFT)
	}
	if sum.AvgTPOT < 14*time.Millisecond || sum.AvgTPOT > 40*time.Millisecond {
		t.Fatalf("AvgTPOT out of expected ~20ms window: %v", sum.AvgTPOT)
	}

	table := FormatComparisonTable([]Summary{sum})
	if !strings.Contains(table, "KVAware") || !strings.Contains(table, "80.0%") {
		t.Fatalf("unexpected formatted table:\n%s", table)
	}
}
