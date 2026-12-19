package telemetry

import (
	"bytes"
	"fmt"
	"math"
	"net/http"
	"sort"
	"strconv"
	"strings"
	"sync"
	"time"
)

type RequestRecord struct {
	TTFT, TPOT, E2E         time.Duration
	Tokens, CacheHits       int
	CacheBlocks, StatusCode int
}

type Summary struct {
	Strategy                 string
	Requests, TotalTokens    int
	P50TTFT, P99TTFT         time.Duration
	AvgTTFT, AvgTPOT, AvgE2E time.Duration
	WallTime                 time.Duration
	CacheHitRatePct          float64
	ThroughputTokS           float64
}

// Collector gathers streaming SSE request telemetry thread-safely.
type Collector struct {
	mu                   sync.Mutex
	strategy             string
	startedAt, lastEndAt time.Time
	records              []RequestRecord
}

func NewCollector(strategy string) *Collector {
	return &Collector{strategy: strategy, records: make([]RequestRecord, 0, 64)}
}

// Wrap intercepts SSE token chunks on the fly with immediate first-token flush and zero buffering.
func (c *Collector) Wrap(next http.Handler) http.Handler {
	return http.HandlerFunc(func(rw http.ResponseWriter, r *http.Request) {
		start := time.Now()
		rec := &streamRecorder{ResponseWriter: rw, statusCode: http.StatusOK}
		next.ServeHTTP(rec, r)
		end := time.Now()

		ttft := end.Sub(start)
		var tpot time.Duration
		if !rec.firstTokenAt.IsZero() {
			ttft = rec.firstTokenAt.Sub(start)
			if rec.tokens > 1 && !rec.lastTokenAt.IsZero() {
				tpot = rec.lastTokenAt.Sub(rec.firstTokenAt) / time.Duration(rec.tokens-1)
			}
		}
		hits, _ := strconv.Atoi(rw.Header().Get("X-Prefix-Cache-Hits"))
		total, _ := strconv.Atoi(rw.Header().Get("X-Prefix-Cache-Total"))

		c.mu.Lock()
		if c.startedAt.IsZero() || start.Before(c.startedAt) {
			c.startedAt = start
		}
		if end.After(c.lastEndAt) {
			c.lastEndAt = end
		}
		c.records = append(c.records, RequestRecord{
			TTFT: ttft, TPOT: tpot, E2E: end.Sub(start),
			Tokens: rec.tokens, CacheHits: hits, CacheBlocks: total, StatusCode: rec.statusCode,
		})
		c.mu.Unlock()
	})
}

func (c *Collector) Snapshot() Summary {
	c.mu.Lock()
	recs := append([]RequestRecord(nil), c.records...)
	wall := c.lastEndAt.Sub(c.startedAt)
	c.mu.Unlock()

	s := Summary{Strategy: c.strategy, Requests: len(recs), WallTime: wall}
	if len(recs) == 0 {
		return s
	}
	ttfts := make([]time.Duration, 0, len(recs))
	var sumTTFT, sumTPOT, sumE2E time.Duration
	var tpotCount, hitSum, blockSum int
	for _, r := range recs {
		ttfts = append(ttfts, r.TTFT)
		sumTTFT += r.TTFT
		sumE2E += r.E2E
		if r.TPOT > 0 {
			sumTPOT += r.TPOT
			tpotCount++
		}
		s.TotalTokens += r.Tokens
		hitSum += r.CacheHits
		blockSum += r.CacheBlocks
	}
	sort.Slice(ttfts, func(i, j int) bool { return ttfts[i] < ttfts[j] })
	s.P50TTFT = percentile(ttfts, 0.50)
	s.P99TTFT = percentile(ttfts, 0.99)
	s.AvgTTFT = sumTTFT / time.Duration(len(recs))
	s.AvgE2E = sumE2E / time.Duration(len(recs))
	if tpotCount > 0 {
		s.AvgTPOT = sumTPOT / time.Duration(tpotCount)
	}
	if blockSum > 0 {
		s.CacheHitRatePct = 100.0 * float64(hitSum) / float64(blockSum)
	}
	if wall > 0 {
		s.ThroughputTokS = float64(s.TotalTokens) / wall.Seconds()
	}
	return s
}

func percentile(sorted []time.Duration, p float64) time.Duration {
	idx := max(0, min(len(sorted)-1, int(math.Ceil(p*float64(len(sorted))))-1))
	return sorted[idx]
}

var (
	sseDataPrefix = []byte("data:")
	sseDoneMarker = []byte("[DONE]")
)

type streamRecorder struct {
	http.ResponseWriter
	statusCode                int
	tokens                    int
	firstTokenAt, lastTokenAt time.Time
	lineHead                  [32]byte
	lineLen                   int
}

func (sr *streamRecorder) Unwrap() http.ResponseWriter { return sr.ResponseWriter }
func (sr *streamRecorder) WriteHeader(code int) {
	sr.statusCode = code
	sr.ResponseWriter.WriteHeader(code)
}

func (sr *streamRecorder) Write(p []byte) (int, error) {
	now := time.Now()
	for _, b := range p {
		if b == '\n' {
			if head := sr.lineHead[:sr.lineLen]; bytes.HasPrefix(head, sseDataPrefix) {
				payload := bytes.TrimSpace(head[len(sseDataPrefix):])
				if len(payload) > 0 && !bytes.HasPrefix(payload, sseDoneMarker) {
					sr.tokens++
					if sr.tokens == 1 {
						sr.firstTokenAt = now
					}
					sr.lastTokenAt = now
				}
			}
			sr.lineLen = 0
		} else if b != '\r' && sr.lineLen < len(sr.lineHead) {
			sr.lineHead[sr.lineLen] = b
			sr.lineLen++
		}
	}
	n, err := sr.ResponseWriter.Write(p)
	if sr.tokens == 1 {
		sr.Flush()
	}
	return n, err
}

func (sr *streamRecorder) Flush() {
	if f, ok := sr.ResponseWriter.(http.Flusher); ok {
		f.Flush()
	}
}

// FormatComparisonTable renders a Markdown/ASCII benchmark report comparing strategies.
func FormatComparisonTable(results []Summary) string {
	if len(results) == 0 {
		return ""
	}
	baseTTFT := results[0].P50TTFT
	for _, r := range results {
		if strings.EqualFold(r.Strategy, "RoundRobin") && r.P50TTFT > 0 {
			baseTTFT = r.P50TTFT
			break
		}
	}
	var b strings.Builder
	b.WriteString("| Strategy           | Reqs | P50 TTFT | P99 TTFT | Avg TPOT | Cache Hit % | Throughput  | TTFT Speedup |\n")
	b.WriteString("|--------------------|------|----------|----------|----------|-------------|-------------|--------------|\n")
	for _, r := range results {
		speedup := "1.00x (base)"
		if baseTTFT > 0 && r.P50TTFT > 0 && !strings.EqualFold(r.Strategy, "RoundRobin") {
			speedup = fmt.Sprintf("%.2fx", float64(baseTTFT)/float64(r.P50TTFT))
		}
		fmt.Fprintf(&b, "| %-18s | %4d | %8s | %8s | %8s | %10.1f%% | %7.1f t/s | %-12s |\n",
			r.Strategy, r.Requests, fmtMs(r.P50TTFT), fmtMs(r.P99TTFT), fmtMs(r.AvgTPOT),
			r.CacheHitRatePct, r.ThroughputTokS, speedup)
	}
	return b.String()
}

func fmtMs(d time.Duration) string {
	return fmt.Sprintf("%.1fms", float64(d.Microseconds())/1000.0)
}
