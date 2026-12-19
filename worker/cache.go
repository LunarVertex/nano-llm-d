package worker

import (
	"container/list"
	"sync"
)

const (
	// BlockSize is the byte granularity per KV-cache block (~16 tokens, matching vLLM).
	BlockSize   = 64
	fnvOffset64 = 14695981039346656037
	fnvPrime64  = 1099511628211
)

// HashPrefixBlocks computes cumulative chained FNV-1a 64-bit hashes for 64B prompt chunks.
// Chaining ensures block i hits in cache if and only if blocks 0..i-1 also match.
func HashPrefixBlocks(prompt []byte) []uint64 {
	if len(prompt) == 0 {
		return nil
	}
	hashes := make([]uint64, 0, (len(prompt)+BlockSize-1)/BlockSize)
	h := uint64(fnvOffset64)
	for off := 0; off < len(prompt); off += BlockSize {
		chunk := prompt[off:min(off+BlockSize, len(prompt))]
		for _, b := range chunk {
			h = (h ^ uint64(b)) * fnvPrime64
		}
		h = (h ^ uint64(len(chunk))) * fnvPrime64
		hashes = append(hashes, h)
	}
	return hashes
}

// CacheStats reports point-in-time prefix cache occupancy and hit ratios.
type CacheStats struct {
	Entries     int     `json:"entries"`
	Capacity    int     `json:"capacity"`
	HitBlocks   uint64  `json:"hit_blocks"`
	TotalBlocks uint64  `json:"total_blocks"`
	HitRate     float64 `json:"hit_rate"`
}

// PrefixCache is a thread-safe, block-level LRU KV-Cache simulator.
type PrefixCache struct {
	mu          sync.Mutex
	capacity    int
	ll          *list.List
	items       map[uint64]*list.Element
	hitBlocks   uint64
	totalBlocks uint64
}

func NewPrefixCache(capacity int) *PrefixCache {
	capacity = max(capacity, 1)
	return &PrefixCache{
		capacity: capacity,
		ll:       list.New(),
		items:    make(map[uint64]*list.Element, capacity),
	}
}

// MatchAndPopulate counts contiguous prefix hits from block 0, promotes hits to MRU,
// and populates missing blocks with LRU eviction.
func (c *PrefixCache) MatchAndPopulate(hashes []uint64) (hits, total int) {
	if len(hashes) == 0 {
		return 0, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	missed := false
	for _, h := range hashes {
		if elem, ok := c.items[h]; ok {
			c.ll.MoveToFront(elem)
			if !missed {
				hits++
			}
			continue
		}
		missed = true
		if c.ll.Len() >= c.capacity {
			oldest := c.ll.Back()
			c.ll.Remove(oldest)
			delete(c.items, oldest.Value.(uint64))
		}
		c.items[h] = c.ll.PushFront(h)
	}
	c.hitBlocks += uint64(hits)
	c.totalBlocks += uint64(len(hashes))
	return hits, len(hashes)
}

func (c *PrefixCache) Stats() CacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()
	var rate float64
	if c.totalBlocks > 0 {
		rate = float64(c.hitBlocks) / float64(c.totalBlocks)
	}
	return CacheStats{
		Entries: c.ll.Len(), Capacity: c.capacity,
		HitBlocks: c.hitBlocks, TotalBlocks: c.totalBlocks, HitRate: rate,
	}
}
