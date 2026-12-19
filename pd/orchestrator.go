package pd

import (
	"bufio"
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"time"

	"github.com/LunarVertex/nano-llm-d/router"
)

// Config defines KV-Cache interconnect parameters and pool routing policies.
type Config struct {
	// InterconnectBWGBps models RDMA/RoCEv2 or NVLink transfer bandwidth in GB/s.
	InterconnectBWGBps float64
	// KVBytesPerBlock models FP16 KV state size per 16-token (64B) block
	// (e.g., Llama-3-8B: 32 layers * 8 KV heads * 128 dim * 2 * 2B * 16 tok = 2 MiB).
	KVBytesPerBlock int64
	// HandshakeOverhead models fixed P2P RDMA control-plane setup time.
	HandshakeOverhead time.Duration
	PrefillPicker     router.EndpointPicker
	DecodePicker      router.EndpointPicker
}

// DefaultConfig returns realistic 25 GB/s (200 Gbps RoCEv2) PD transfer settings.
func DefaultConfig() Config {
	return Config{
		InterconnectBWGBps: 25.0,
		KVBytesPerBlock:    2 * 1024 * 1024, // 2 MiB per 16-token block
		HandshakeOverhead:  250 * time.Microsecond,
		PrefillPicker:      router.NewKVAwarePicker(router.DefaultKVAwareConfig()),
		DecodePicker:       router.NewLeastQueuePicker(),
	}
}

// Orchestrator splits LLM serving into a compute-bound Prefill Pool and a
// bandwidth-bound Decode Pool, transferring KV handles across a simulated fabric.
type Orchestrator struct {
	cfg         Config
	prefillPool []*router.EndpointState
	decodePool  []*router.EndpointState
	bufPool     *router.BufferPool
	client      *http.Client
}

// NewOrchestrator creates a Prefill-Decode disaggregation handler.
func NewOrchestrator(cfg Config, prefillPool, decodePool []*router.EndpointState) *Orchestrator {
	if cfg.InterconnectBWGBps <= 0 {
		cfg.InterconnectBWGBps = 25.0
	}
	if cfg.KVBytesPerBlock <= 0 {
		cfg.KVBytesPerBlock = 2 * 1024 * 1024
	}
	if cfg.PrefillPicker == nil {
		cfg.PrefillPicker = router.NewKVAwarePicker(router.DefaultKVAwareConfig())
	}
	if cfg.DecodePicker == nil {
		cfg.DecodePicker = router.NewLeastQueuePicker()
	}
	return &Orchestrator{
		cfg:         cfg,
		prefillPool: prefillPool,
		decodePool:  decodePool,
		bufPool:     router.NewBufferPool(),
		client:      &http.Client{Transport: router.NewStreamingTransport()},
	}
}

// TransferDuration computes KV-Cache P2P transfer latency for numBlocks.
func (o *Orchestrator) TransferDuration(numBlocks int) time.Duration {
	if numBlocks <= 0 {
		numBlocks = 1
	}
	totalBytes := float64(int64(numBlocks) * o.cfg.KVBytesPerBlock)
	seconds := totalBytes / (o.cfg.InterconnectBWGBps * 1e9)
	return o.cfg.HandshakeOverhead + time.Duration(seconds*float64(time.Second))
}

// ServeHTTP executes Stage 1 (Prefill), simulates KV RDMA transfer, and streams Stage 2 (Decode).
func (o *Orchestrator) ServeHTTP(rw http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(rw, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	flusher, ok := rw.(http.Flusher)
	if !ok {
		http.Error(rw, "streaming unsupported", http.StatusInternalServerError)
		return
	}

	bodyBytes, err := io.ReadAll(r.Body)
	_ = r.Body.Close()
	if err != nil {
		http.Error(rw, "failed reading body", http.StatusBadRequest)
		return
	}

	r.Body = io.NopCloser(bytes.NewReader(bodyBytes))
	infReq, err := router.InspectRequest(r, o.bufPool)
	if err != nil {
		http.Error(rw, "failed inspecting prompt", http.StatusBadRequest)
		return
	}
	ctx := r.Context()

	// 1. Route to Prefill Pool (KV-Aware affinity avoids redundant prefill compute).
	prefillEP, err := o.cfg.PrefillPicker.Pick(ctx, infReq, o.prefillPool)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusServiceUnavailable)
		return
	}
	firstChunk, kvBlocks, kvHandle, hitsHdr, totalHdr, status, err := o.runPrefill(ctx, r.URL.Path, bodyBytes, prefillEP)
	if err != nil {
		http.Error(rw, err.Error(), status)
		return
	}

	// Immediately flush response headers and Token #1 as soon as Prefill completes.
	rw.Header().Set("Content-Type", "text/event-stream")
	rw.Header().Set("Cache-Control", "no-cache")
	rw.Header().Set("Connection", "keep-alive")
	rw.Header().Set("X-Router-Strategy", "PD")
	rw.Header().Set("X-PD-Prefill-Worker", prefillEP.ID)
	if hitsHdr != "" {
		rw.Header().Set("X-Prefix-Cache-Hits", hitsHdr)
		rw.Header().Set("X-Prefix-Cache-Total", totalHdr)
	}
	if kvBlocks <= 0 {
		kvBlocks = len(infReq.BlockHashes)
	}
	transferDur := o.TransferDuration(kvBlocks)
	rw.Header().Set("X-PD-Transfer-Us", strconv.FormatInt(transferDur.Microseconds(), 10))
	rw.WriteHeader(http.StatusOK)

	if len(firstChunk) > 0 {
		_, _ = rw.Write(firstChunk)
		flusher.Flush()
	}
	if infReq.MaxTokens <= 1 {
		_, _ = rw.Write([]byte("data: [DONE]\n\n"))
		flusher.Flush()
		return
	}

	// 2. Simulate P2P KV-Cache transfer from Prefill VRAM to Decode VRAM.
	if !sleepTransfer(ctx, transferDur) {
		return
	}

	// 3. Late-bind to least-loaded Decode Pool worker and stream remaining tokens.
	decodeEP, err := o.cfg.DecodePicker.Pick(ctx, infReq, o.decodePool)
	if err != nil {
		_, _ = rw.Write([]byte("data: [DONE]\n\n"))
		flusher.Flush()
		return
	}
	o.streamDecode(ctx, r.URL.Path, bodyBytes, kvHandle, decodeEP, rw, flusher)
}

func (o *Orchestrator) runPrefill(ctx context.Context, path string, body []byte, ep *router.EndpointState) (
	firstEvent []byte, kvBlocks int, kvHandle, hitsHdr, totalHdr string, status int, err error,
) {
	ep.Acquire()
	defer ep.Release()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ep.URL.String()+path, bytes.NewReader(body))
	if err != nil {
		return nil, 0, "", "", "", http.StatusInternalServerError, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-PD-Phase", "prefill")

	resp, err := o.client.Do(req)
	if err != nil {
		return nil, 0, "", "", "", http.StatusBadGateway, err
	}
	defer resp.Body.Close()
	if resp.StatusCode >= http.StatusBadRequest {
		return nil, 0, "", "", "", resp.StatusCode, fmt.Errorf("prefill worker returned status %d", resp.StatusCode)
	}

	hitsHdr = resp.Header.Get("X-Prefix-Cache-Hits")
	totalHdr = resp.Header.Get("X-Prefix-Cache-Total")
	kvHandle = resp.Header.Get("X-KV-Handle")
	kvBlocks, _ = strconv.Atoi(resp.Header.Get("X-KV-Blocks"))

	var firstBuf bytes.Buffer
	scanner := bufio.NewScanner(resp.Body)
	for scanner.Scan() {
		line := scanner.Text()
		if strings.HasPrefix(line, "data:") && !strings.Contains(line, "[DONE]") {
			firstBuf.WriteString(line)
			firstBuf.WriteString("\n\n")
			break
		}
	}
	return firstBuf.Bytes(), kvBlocks, kvHandle, hitsHdr, totalHdr, resp.StatusCode, nil
}

func (o *Orchestrator) streamDecode(
	ctx context.Context, path string, body []byte, kvHandle string,
	ep *router.EndpointState, rw http.ResponseWriter, flusher http.Flusher,
) {
	ep.Acquire()
	defer ep.Release()

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, ep.URL.String()+path, bytes.NewReader(body))
	if err != nil {
		return
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("X-PD-Phase", "decode")
	if kvHandle != "" {
		req.Header.Set("X-KV-Handle", kvHandle)
	}

	resp, err := o.client.Do(req)
	if err != nil || resp.StatusCode >= http.StatusBadRequest {
		if resp != nil {
			_ = resp.Body.Close()
		}
		_, _ = rw.Write([]byte("data: [DONE]\n\n"))
		flusher.Flush()
		return
	}
	defer resp.Body.Close()

	buf := o.bufPool.Get()
	defer o.bufPool.Put(buf)

	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			_, _ = rw.Write(buf[:n])
			flusher.Flush()
		}
		if rerr != nil {
			return
		}
	}
}

func sleepTransfer(ctx context.Context, d time.Duration) bool {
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
