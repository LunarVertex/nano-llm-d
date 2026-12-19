package router

import (
	"bytes"
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httputil"
	"sync"
	"time"
)

const (
	// PoolBufferSize is 32KB to eliminate heap churn and GC Mark Assist jitter during SSE streaming.
	PoolBufferSize        = 32 * 1024
	MaxPrefixInspectBytes = 16 * 1024
)

// BufferPool implements httputil.BufferPool backed by a sync.Pool of 32KB byte arrays.
type BufferPool struct{ pool sync.Pool }

func NewBufferPool() *BufferPool {
	return &BufferPool{
		pool: sync.Pool{New: func() any { return new([PoolBufferSize]byte) }},
	}
}

func (bp *BufferPool) Get() []byte { return bp.pool.Get().(*[PoolBufferSize]byte)[:] }

func (bp *BufferPool) Put(b []byte) {
	if cap(b) >= PoolBufferSize {
		bp.pool.Put((*[PoolBufferSize]byte)(b[:PoolBufferSize]))
	}
}

type stitchedBody struct {
	io.Reader
	io.Closer
}

// InspectRequest peeks up to MaxPrefixInspectBytes using a pooled scratch buffer,
// hashes the prompt prefix blocks, and stitches the unread body stream back without full copies.
func InspectRequest(r *http.Request, bp *BufferPool) (*InferenceRequest, error) {
	if r.Body == nil || r.Method != http.MethodPost {
		return &InferenceRequest{}, nil
	}
	scratch := bp.Get()
	defer bp.Put(scratch)

	n, err := io.ReadFull(r.Body, scratch[:MaxPrefixInspectBytes])
	if err != nil && err != io.EOF && err != io.ErrUnexpectedEOF {
		return nil, err
	}
	reqMeta := parsePrefixPayload(scratch[:n])
	head := make([]byte, n)
	copy(head, scratch[:n])

	orig := r.Body
	if err == io.EOF || err == io.ErrUnexpectedEOF {
		_ = orig.Close()
		r.Body = io.NopCloser(bytes.NewReader(head))
		r.ContentLength = int64(n)
	} else {
		r.Body = &stitchedBody{Reader: io.MultiReader(bytes.NewReader(head), orig), Closer: orig}
	}
	return reqMeta, nil
}

type targetCtxKey struct{}

func NewStreamingTransport() *http.Transport {
	return &http.Transport{
		MaxIdleConns:          512,
		MaxIdleConnsPerHost:   128,
		IdleConnTimeout:       90 * time.Second,
		ResponseHeaderTimeout: 30 * time.Second,
		DisableCompression:    true,
	}
}

// Gateway routes OpenAI-compatible inference traffic using an EndpointPicker and pooled ReverseProxy.
type Gateway struct {
	picker    EndpointPicker
	endpoints []*EndpointState
	bufPool   *BufferPool
	proxy     *httputil.ReverseProxy
}

func NewGateway(picker EndpointPicker, endpoints []*EndpointState) *Gateway {
	bp := NewBufferPool()
	g := &Gateway{picker: picker, endpoints: endpoints, bufPool: bp}
	g.proxy = &httputil.ReverseProxy{
		Transport:     NewStreamingTransport(),
		BufferPool:    bp,
		FlushInterval: -1, // Immediate SSE token flush
		Rewrite: func(pr *httputil.ProxyRequest) {
			target := pr.In.Context().Value(targetCtxKey{}).(*EndpointState)
			pr.SetURL(target.URL)
			pr.Out.Host = target.URL.Host
		},
	}
	return g
}

func (g *Gateway) ServeHTTP(rw http.ResponseWriter, r *http.Request) {
	infReq, err := InspectRequest(r, g.bufPool)
	if err != nil {
		http.Error(rw, "failed reading request prefix", http.StatusBadRequest)
		return
	}
	target, err := g.picker.Pick(r.Context(), infReq, g.endpoints)
	if err != nil {
		http.Error(rw, err.Error(), http.StatusServiceUnavailable)
		return
	}
	target.Acquire()
	defer target.Release()

	rw.Header().Set("X-Routed-Endpoint", target.ID)
	rw.Header().Set("X-Router-Strategy", g.picker.Name())
	g.proxy.ServeHTTP(rw, r.WithContext(context.WithValue(r.Context(), targetCtxKey{}, target)))
}

// StartMetricsPoller periodically syncs backend /metrics queue depths for external workers.
func (g *Gateway) StartMetricsPoller(ctx context.Context, interval time.Duration) {
	client := &http.Client{Timeout: interval}
	go func() {
		t := time.NewTicker(interval)
		defer t.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-t.C:
				for _, ep := range g.endpoints {
					resp, err := client.Get(ep.URL.String() + "/metrics")
					if err != nil {
						continue
					}
					var m struct {
						QueueDepth     int64 `json:"queue_depth"`
						ActiveRequests int64 `json:"active_requests"`
					}
					if json.NewDecoder(resp.Body).Decode(&m) == nil {
						ep.SetLoad(m.QueueDepth + m.ActiveRequests)
					}
					_ = resp.Body.Close()
				}
			}
		}
	}()
}
