package worker

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"net"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// Config tunes simulated GPU execution slots, KV-cache capacity, and latency physics.
type Config struct {
	ID                  string
	CacheCapacityBlocks int           // Max 64B KV blocks stored in worker VRAM
	MaxConcurrency      int           // Concurrent GPU execution slots before queuing
	PrefillPerBlock     time.Duration // Compute time per uncached 64B block
	CachedBlockCost     time.Duration // Residual attention cost per cached block (~10% of uncached)
	TPOT                time.Duration // Base Time Per Output Token during decode
	PrefillInterference time.Duration // Extra TPOT stall per concurrent co-located prefill
}

func DefaultConfig(id string) Config {
	return Config{
		ID:                  id,
		CacheCapacityBlocks: 40,
		MaxConcurrency:      2,
		PrefillPerBlock:     6 * time.Millisecond,
		CachedBlockCost:     600 * time.Microsecond,
		TPOT:                5 * time.Millisecond,
		PrefillInterference: 4 * time.Millisecond,
	}
}

type ChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// UnmarshalJSON accepts OpenAI content as a plain string, null (assistant
// tool-call turns), or an array of content parts, flattening text parts so
// the canonical prompt matches the router's prefix hashing.
func (m *ChatMessage) UnmarshalJSON(data []byte) error {
	var raw struct {
		Role    string          `json:"role"`
		Content json.RawMessage `json:"content"`
	}
	if err := json.Unmarshal(data, &raw); err != nil {
		return err
	}
	m.Role = raw.Role
	m.Content = ""
	if len(raw.Content) == 0 || string(raw.Content) == "null" {
		return nil
	}
	if err := json.Unmarshal(raw.Content, &m.Content); err == nil {
		return nil
	}
	var parts []struct {
		Type string          `json:"type"`
		Text json.RawMessage `json:"text"`
	}
	if err := json.Unmarshal(raw.Content, &parts); err != nil {
		return err
	}
	var sb strings.Builder
	for _, part := range parts {
		switch part.Type {
		case "", "text", "input_text", "output_text":
			var text string
			if err := json.Unmarshal(part.Text, &text); err != nil {
				return err
			}
			sb.WriteString(text)
		}
	}
	m.Content = sb.String()
	return nil
}

type ChatRequest struct {
	Model     string        `json:"model"`
	Messages  []ChatMessage `json:"messages"`
	Prompt    string        `json:"prompt"`
	MaxTokens int           `json:"max_tokens"`
	Stream    bool          `json:"stream"`
}

type Metrics struct {
	WorkerID       string     `json:"worker_id"`
	QueueDepth     int64      `json:"queue_depth"`
	ActiveRequests int64      `json:"active_requests"`
	ActivePrefills int64      `json:"active_prefills"`
	ActiveDecodes  int64      `json:"active_decodes"`
	Cache          CacheStats `json:"cache"`
}

// Worker simulates an OpenAI-compatible LLM inference engine with block-level LRU KV cache.
type Worker struct {
	cfg            Config
	cache          *PrefixCache
	slots          chan struct{}
	queueDepth     atomic.Int64
	activeRequests atomic.Int64
	activePrefills atomic.Int64
	activeDecodes  atomic.Int64
	reqSeq         atomic.Uint64
	mux            *http.ServeMux
}

func New(cfg Config) *Worker {
	cfg.MaxConcurrency = max(cfg.MaxConcurrency, 1)
	cfg.CacheCapacityBlocks = max(cfg.CacheCapacityBlocks, 1)
	w := &Worker{
		cfg:   cfg,
		cache: NewPrefixCache(cfg.CacheCapacityBlocks),
		slots: make(chan struct{}, cfg.MaxConcurrency),
		mux:   http.NewServeMux(),
	}
	w.mux.HandleFunc("/v1/chat/completions", w.handleChatCompletions)
	w.mux.HandleFunc("/metrics", w.handleMetrics)
	return w
}

func (w *Worker) ServeHTTP(rw http.ResponseWriter, r *http.Request) { w.mux.ServeHTTP(rw, r) }

func (w *Worker) StartServer(addr string) (string, func(context.Context) error, error) {
	ln, err := net.Listen("tcp", addr)
	if err != nil {
		return "", nil, err
	}
	srv := &http.Server{Handler: w}
	go func() { _ = srv.Serve(ln) }()
	return "http://" + ln.Addr().String(), srv.Shutdown, nil
}

func (w *Worker) MetricsSnapshot() Metrics {
	return Metrics{
		WorkerID:       w.cfg.ID,
		QueueDepth:     w.queueDepth.Load(),
		ActiveRequests: w.activeRequests.Load(),
		ActivePrefills: w.activePrefills.Load(),
		ActiveDecodes:  w.activeDecodes.Load(),
		Cache:          w.cache.Stats(),
	}
}

func (w *Worker) handleMetrics(rw http.ResponseWriter, _ *http.Request) {
	rw.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(rw).Encode(w.MetricsSnapshot())
}

func (w *Worker) handleChatCompletions(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req ChatRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(rw, "invalid json payload", http.StatusBadRequest)
		return
	}
	if req.Model == "" {
		req.Model = "nano-llm-8b"
	}
	if req.MaxTokens <= 0 {
		req.MaxTokens = 16
	}

	phase, ctx := r.Header.Get("X-PD-Phase"), r.Context()
	w.queueDepth.Add(1)
	select {
	case w.slots <- struct{}{}:
		w.queueDepth.Add(-1)
	case <-ctx.Done():
		w.queueDepth.Add(-1)
		return
	}
	w.activeRequests.Add(1)
	defer func() {
		w.activeRequests.Add(-1)
		<-w.slots
	}()

	var hits, total int
	if phase != "decode" {
		hits, total = w.cache.MatchAndPopulate(HashPrefixBlocks(canonicalPrompt(req.Messages, req.Prompt)))
		uncached := total - hits
		prefillDur := time.Duration(uncached)*w.cfg.PrefillPerBlock + time.Duration(hits)*w.cfg.CachedBlockCost
		if uncached > 0 {
			w.activePrefills.Add(1)
		}
		ok := sleepCtx(ctx, prefillDur)
		if uncached > 0 {
			w.activePrefills.Add(-1)
		}
		if !ok {
			return
		}
	}

	seq := w.reqSeq.Add(1)
	reqID := fmt.Sprintf("chatcmpl-%s-%d", w.cfg.ID, seq)
	rw.Header().Set("X-Worker-ID", w.cfg.ID)
	if phase != "decode" {
		rw.Header().Set("X-Prefix-Cache-Hits", strconv.Itoa(hits))
		rw.Header().Set("X-Prefix-Cache-Total", strconv.Itoa(total))
		rw.Header().Set("X-KV-Blocks", strconv.Itoa(total))
		rw.Header().Set("X-KV-Handle", fmt.Sprintf("kv-%s-%d", w.cfg.ID, seq))
	}
	if !req.Stream {
		rw.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprintf(rw, `{"id":%q,"object":"chat.completion","model":%q,"choices":[{"index":0,"message":{"role":"assistant","content":"ok"}}]}`, reqID, req.Model)
		return
	}

	flusher, ok := rw.(http.Flusher)
	if !ok {
		http.Error(rw, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	rw.Header().Set("Content-Type", "text/event-stream")
	rw.Header().Set("Cache-Control", "no-cache")
	rw.WriteHeader(http.StatusOK)

	if phase != "decode" {
		writeSSEToken(rw, flusher, reqID, req.Model, "tok0")
		if phase == "prefill" {
			_, _ = rw.Write([]byte("data: [DONE]\n\n"))
			flusher.Flush()
			return
		}
	}
	if rem := req.MaxTokens - 1; rem > 0 {
		w.activeDecodes.Add(1)
		defer w.activeDecodes.Add(-1)
		for i := 0; i < rem; i++ {
			jitter := time.Duration(w.activePrefills.Load()) * w.cfg.PrefillInterference
			if !sleepCtx(ctx, w.cfg.TPOT+jitter) {
				return
			}
			writeSSEToken(rw, flusher, reqID, req.Model, " tok")
		}
	}
	_, _ = rw.Write([]byte("data: [DONE]\n\n"))
	flusher.Flush()
}

func canonicalPrompt(msgs []ChatMessage, prompt string) []byte {
	var buf bytes.Buffer
	for _, m := range msgs {
		buf.WriteString(m.Role)
		buf.WriteByte(':')
		buf.WriteString(m.Content)
		buf.WriteByte('\n')
	}
	buf.WriteString(prompt)
	return buf.Bytes()
}

func writeSSEToken(rw http.ResponseWriter, flusher http.Flusher, id, model, tok string) {
	_, _ = fmt.Fprintf(rw, "data: {\"id\":%q,\"object\":\"chat.completion.chunk\",\"model\":%q,\"choices\":[{\"index\":0,\"delta\":{\"content\":%q}}]}\n\n", id, model, tok)
	flusher.Flush()
}

func sleepCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-t.C:
		return true
	case <-ctx.Done():
		return false
	}
}
