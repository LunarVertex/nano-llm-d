package router

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"sync"
	"sync/atomic"
)

var ErrNoEndpoints = errors.New("router: no healthy endpoints available")

// InferenceRequest carries parsed prompt metadata and chained KV block hashes for routing.
type InferenceRequest struct {
	Model       string
	PromptBytes int
	BlockHashes []uint64
	MaxTokens   int
	Stream      bool
}

// EndpointState tracks live load and addressing for a single inference worker.
type EndpointState struct {
	ID         string
	URL        *url.URL
	inFlight   atomic.Int64
	remoteLoad atomic.Int64
}

func NewEndpointState(id, rawURL string) (*EndpointState, error) {
	u, err := url.Parse(rawURL)
	if err != nil {
		return nil, fmt.Errorf("invalid endpoint url %q: %w", rawURL, err)
	}
	return &EndpointState{ID: id, URL: u}, nil
}

func (e *EndpointState) Acquire()        { e.inFlight.Add(1) }
func (e *EndpointState) Release()        { e.inFlight.Add(-1) }
func (e *EndpointState) SetLoad(n int64) { e.remoteLoad.Store(n) }
func (e *EndpointState) EffectiveLoad() int64 {
	return max(e.inFlight.Load(), e.remoteLoad.Load())
}

// EndpointPicker selects the optimal worker for an incoming request (llm-d EPP contract).
type EndpointPicker interface {
	Name() string
	Pick(ctx context.Context, req *InferenceRequest, endpoints []*EndpointState) (*EndpointState, error)
}

// RoundRobinPicker cycles sequentially through available workers.
type RoundRobinPicker struct{ cursor atomic.Uint64 }

func NewRoundRobinPicker() *RoundRobinPicker { return &RoundRobinPicker{} }
func (p *RoundRobinPicker) Name() string     { return "RoundRobin" }

func (p *RoundRobinPicker) Pick(_ context.Context, _ *InferenceRequest, endpoints []*EndpointState) (*EndpointState, error) {
	if len(endpoints) == 0 {
		return nil, ErrNoEndpoints
	}
	return endpoints[(p.cursor.Add(1)-1)%uint64(len(endpoints))], nil
}

// LeastQueuePicker routes to the worker with fewest active + queued requests.
type LeastQueuePicker struct{ tieBreaker atomic.Uint64 }

func NewLeastQueuePicker() *LeastQueuePicker { return &LeastQueuePicker{} }
func (p *LeastQueuePicker) Name() string     { return "LeastQueue" }

func (p *LeastQueuePicker) Pick(_ context.Context, _ *InferenceRequest, endpoints []*EndpointState) (*EndpointState, error) {
	n := len(endpoints)
	if n == 0 {
		return nil, ErrNoEndpoints
	}
	off := int((p.tieBreaker.Add(1) - 1) % uint64(n))
	best, bestLoad := endpoints[off], endpoints[off].EffectiveLoad()
	for i := 1; i < n; i++ {
		if cand := endpoints[(off+i)%n]; cand.EffectiveLoad() < bestLoad {
			best, bestLoad = cand, cand.EffectiveLoad()
		}
	}
	return best, nil
}

// KVAwareConfig configures the weighted prefix-affinity vs. queue-load scorer.
type KVAwareConfig struct {
	WorkerCacheBlocks int     // Estimated KV block capacity per worker
	CacheWeight       float64 // Weight applied to prefix hit ratio [0..1]
	LoadWeight        float64 // Penalty weight applied to normalized queue depth
	SaturationLoad    float64 // Queue scale where load penalty reaches LoadWeight
}

func DefaultKVAwareConfig() KVAwareConfig {
	return KVAwareConfig{
		WorkerCacheBlocks: 40,
		CacheWeight:       0.75,
		LoadWeight:        0.30,
		SaturationLoad:    4.0,
	}
}

// KVAwarePicker combines Radix prefix-cache affinity with live queue load penalties.
type KVAwarePicker struct {
	mu         sync.Mutex
	cfg        KVAwareConfig
	index      *RadixPrefixIndex
	tieBreaker atomic.Uint64
}

func NewKVAwarePicker(cfg KVAwareConfig) *KVAwarePicker {
	if cfg.SaturationLoad <= 0 {
		cfg.SaturationLoad = 4.0
	}
	return &KVAwarePicker{cfg: cfg, index: NewRadixPrefixIndex(cfg.WorkerCacheBlocks)}
}

func (p *KVAwarePicker) Name() string             { return "KVAware" }
func (p *KVAwarePicker) Index() *RadixPrefixIndex { return p.index }

// Score computes: CacheWeight * (MatchedBlocks / TotalBlocks) - LoadWeight * (Load / SaturationLoad).
func (p *KVAwarePicker) Score(req *InferenceRequest, ep *EndpointState) (score, hitRatio float64) {
	if req != nil && len(req.BlockHashes) > 0 {
		hitRatio = float64(p.index.MatchDepth(req.BlockHashes, ep.ID)) / float64(len(req.BlockHashes))
	}
	loadRatio := float64(ep.EffectiveLoad()) / p.cfg.SaturationLoad
	return (p.cfg.CacheWeight * hitRatio) - (p.cfg.LoadWeight * loadRatio), hitRatio
}

func (p *KVAwarePicker) Pick(_ context.Context, req *InferenceRequest, endpoints []*EndpointState) (*EndpointState, error) {
	n := len(endpoints)
	if n == 0 {
		return nil, ErrNoEndpoints
	}
	p.mu.Lock()
	defer p.mu.Unlock()

	off := int((p.tieBreaker.Add(1) - 1) % uint64(n))
	best := endpoints[off]
	bestScore, _ := p.Score(req, best)
	for i := 1; i < n; i++ {
		cand := endpoints[(off+i)%n]
		if s, _ := p.Score(req, cand); s > bestScore {
			best, bestScore = cand, s
		}
	}
	if req != nil && len(req.BlockHashes) > 0 {
		p.index.Record(req.BlockHashes, best.ID)
	}
	return best, nil
}
