package router

import (
	"container/list"
	"encoding/json"
	"sync"
)

const (
	// BlockSize matches the 64-byte (~16-token) KV-cache block granularity.
	BlockSize   = 64
	fnvOffset64 = 14695981039346656037
	fnvPrime64  = 1099511628211
)

// blockHasher streams prompt bytes through a fixed 64B stack window to produce
// cumulative FNV-1a block hashes without allocating a concatenated prompt buffer.
type blockHasher struct {
	window [BlockSize]byte
	pos    int
	chain  uint64
	hashes []uint64
}

func newBlockHasher() blockHasher {
	return blockHasher{chain: fnvOffset64, hashes: make([]uint64, 0, 24)}
}

func (bh *blockHasher) writeString(s string) {
	for i := 0; i < len(s); i++ {
		bh.writeByte(s[i])
	}
}

func (bh *blockHasher) writeByte(b byte) {
	bh.window[bh.pos] = b
	bh.pos++
	if bh.pos == BlockSize {
		bh.flush()
	}
}

func (bh *blockHasher) flush() {
	if bh.pos == 0 {
		return
	}
	h := bh.chain
	for i := 0; i < bh.pos; i++ {
		h = (h ^ uint64(bh.window[i])) * fnvPrime64
	}
	h = (h ^ uint64(bh.pos)) * fnvPrime64
	bh.chain = h
	bh.hashes = append(bh.hashes, h)
	bh.pos = 0
}

func (bh *blockHasher) finish() []uint64 {
	bh.flush()
	return bh.hashes
}

// HashPromptBytes hashes canonical prompt bytes into 64B chained block hashes.
func HashPromptBytes(prompt []byte) []uint64 {
	if len(prompt) == 0 {
		return nil
	}
	bh := newBlockHasher()
	for _, b := range prompt {
		bh.writeByte(b)
	}
	return bh.finish()
}

// parsePrefixPayload extracts routing metadata and prompt block hashes from a
// bounded request prefix slice without requiring the full HTTP body in memory.
func parsePrefixPayload(prefix []byte) *InferenceRequest {
	req := &InferenceRequest{MaxTokens: 16, Stream: true}
	var payload struct {
		Model     string `json:"model"`
		Prompt    string `json:"prompt"`
		MaxTokens int    `json:"max_tokens"`
		Stream    *bool  `json:"stream"`
		Messages  []struct {
			Role    string `json:"role"`
			Content string `json:"content"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(prefix, &payload); err == nil {
		req.Model = payload.Model
		if payload.MaxTokens > 0 {
			req.MaxTokens = payload.MaxTokens
		}
		if payload.Stream != nil {
			req.Stream = *payload.Stream
		}
		bh := newBlockHasher()
		for _, m := range payload.Messages {
			bh.writeString(m.Role)
			bh.writeByte(':')
			bh.writeString(m.Content)
			bh.writeByte('\n')
		}
		bh.writeString(payload.Prompt)
		req.BlockHashes = bh.finish()
	} else if len(prefix) > 0 {
		// Truncated large body (>MaxPrefixInspectBytes): hash raw prefix chunks directly.
		req.BlockHashes = HashPromptBytes(prefix)
	}
	req.PromptBytes = len(prefix)
	return req
}

type radixNode struct {
	children map[uint64]*radixNode
	workers  map[string]struct{}
}

func newRadixNode() *radixNode {
	return &radixNode{children: make(map[uint64]*radixNode), workers: make(map[string]struct{})}
}

type workerBlockRef struct {
	node *radixNode
	prev *radixNode
	hash uint64
}

// RadixPrefixIndex maintains a global Radix prefix-tree mapping chained KV-block
// hashes to workers, bounded by an estimated per-worker LRU block capacity.
type RadixPrefixIndex struct {
	mu             sync.RWMutex
	root           *radixNode
	workerCapacity int
	workerLRUs     map[string]*list.List
	workerEntries  map[string]map[*radixNode]*list.Element
}

func NewRadixPrefixIndex(workerCapacity int) *RadixPrefixIndex {
	if workerCapacity < 1 {
		workerCapacity = 40
	}
	return &RadixPrefixIndex{
		root:           newRadixNode(),
		workerCapacity: workerCapacity,
		workerLRUs:     make(map[string]*list.List),
		workerEntries:  make(map[string]map[*radixNode]*list.Element),
	}
}

// MatchDepth returns how many contiguous leading prefix blocks workerID currently caches.
func (idx *RadixPrefixIndex) MatchDepth(hashes []uint64, workerID string) int {
	idx.mu.RLock()
	defer idx.mu.RUnlock()

	cur, depth := idx.root, 0
	for _, h := range hashes {
		next, ok := cur.children[h]
		if !ok {
			break
		}
		if _, cached := next.workers[workerID]; !cached {
			break
		}
		depth++
		cur = next
	}
	return depth
}

// Record inserts hashes along the radix path for workerID with per-worker LRU eviction.
func (idx *RadixPrefixIndex) Record(hashes []uint64, workerID string) {
	if len(hashes) == 0 || workerID == "" {
		return
	}
	idx.mu.Lock()
	defer idx.mu.Unlock()

	lru, ok := idx.workerLRUs[workerID]
	if !ok {
		lru = list.New()
		idx.workerLRUs[workerID] = lru
		idx.workerEntries[workerID] = make(map[*radixNode]*list.Element, idx.workerCapacity)
	}
	entries := idx.workerEntries[workerID]

	cur := idx.root
	for _, h := range hashes {
		next, exists := cur.children[h]
		if !exists {
			next = newRadixNode()
			cur.children[h] = next
		}
		if elem, present := entries[next]; present {
			lru.MoveToFront(elem)
		} else {
			if lru.Len() >= idx.workerCapacity {
				oldest := lru.Back()
				ref := oldest.Value.(workerBlockRef)
				lru.Remove(oldest)
				delete(entries, ref.node)
				delete(ref.node.workers, workerID)
				if len(ref.node.workers) == 0 && len(ref.node.children) == 0 {
					delete(ref.prev.children, ref.hash)
				}
			}
			next.workers[workerID] = struct{}{}
			entries[next] = lru.PushFront(workerBlockRef{node: next, prev: cur, hash: h})
		}
		cur = next
	}
}
