package main

import (
	"bytes"
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync"
	"syscall"
	"time"

	"github.com/LunarVertex/nano-llm-d/pd"
	"github.com/LunarVertex/nano-llm-d/router"
	"github.com/LunarVertex/nano-llm-d/telemetry"
	"github.com/LunarVertex/nano-llm-d/worker"
)

func main() {
	mode := flag.String("mode", "gateway", "Execution mode: gateway | demo")
	demo := flag.Bool("demo", false, "Run self-contained 4-strategy benchmark and exit")
	strategy := flag.String("strategy", "kv-aware", "Routing strategy: rr | least-queue | kv-aware | pd")
	listen := flag.String("listen", ":8080", "Gateway listen address")
	backends := flag.String("backends", "", "Comma-separated worker URLs (spawns 4 local mock workers if empty)")
	bwGBps := flag.Float64("bandwidth-gbps", 25.0, "Simulated KV-Cache transfer bandwidth (GB/s) for PD mode")
	flag.Parse()

	if *demo || strings.EqualFold(*mode, "demo") {
		if err := runDemo(*bwGBps); err != nil {
			log.Fatalf("demo failed: %v", err)
		}
		return
	}
	if err := runGateway(*listen, *strategy, *backends, *bwGBps); err != nil {
		log.Fatalf("gateway error: %v", err)
	}
}

func runGateway(listen, strategy, backendsFlag string, bwGBps float64) error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	urls := splitCSV(backendsFlag)
	hasExternal := len(urls) > 0
	if strings.EqualFold(strategy, "pd") && hasExternal {
		return fmt.Errorf("strategy=pd only supports the built-in mock workers (it relies on the simulated X-PD-Phase header)")
	}
	var shutdowns []func(context.Context) error
	defer func() { shutdownAll(shutdowns) }()

	if !hasExternal {
		for i := 0; i < 4; i++ {
			u, sd, err := worker.New(worker.DefaultConfig(fmt.Sprintf("mock-worker-%d", i))).StartServer("127.0.0.1:0")
			if err != nil {
				return err
			}
			urls, shutdowns = append(urls, u), append(shutdowns, sd)
		}
		log.Printf("[nano-llm-d] spawned 4 local mock workers: %s", strings.Join(urls, ", "))
	}

	col := telemetry.NewCollector(strategy)
	h, err := buildStrategyHandler(ctx, strategy, urls, nil, nil, bwGBps, 40)
	if err != nil {
		return err
	}
	mux := http.NewServeMux()
	mux.Handle("/v1/", col.Wrap(h))
	mux.HandleFunc("/stats", func(rw http.ResponseWriter, _ *http.Request) {
		_, _ = io.WriteString(rw, telemetry.FormatComparisonTable([]telemetry.Summary{col.Snapshot()}))
	})

	srv := &http.Server{Addr: listen, Handler: mux}
	go func() { <-ctx.Done(); _ = srv.Shutdown(context.Background()) }()
	log.Printf("[nano-llm-d] gateway listening on %s (strategy=%s)", listen, strategy)
	if err := srv.ListenAndServe(); err != nil && err != http.ErrServerClosed {
		return err
	}
	return nil
}

func buildStrategyHandler(ctx context.Context, strategy string, urls, prefillURLs, decodeURLs []string, bwGBps float64, cacheBlocks int) (http.Handler, error) {
	kvCfg := router.DefaultKVAwareConfig()
	kvCfg.WorkerCacheBlocks = cacheBlocks

	if strings.EqualFold(strategy, "pd") {
		if len(prefillURLs) == 0 || len(decodeURLs) == 0 {
			if len(urls) < 2 {
				return nil, fmt.Errorf("pd requires >=2 workers to split into prefill/decode pools")
			}
			prefillURLs, decodeURLs = urls[:len(urls)/2], urls[len(urls)/2:]
		}
		pEps, err := parseEndpoints("prefill", prefillURLs)
		if err != nil {
			return nil, err
		}
		dEps, err := parseEndpoints("decode", decodeURLs)
		if err != nil {
			return nil, err
		}
		cfg := pd.DefaultConfig()
		cfg.InterconnectBWGBps, cfg.PrefillPicker = bwGBps, router.NewKVAwarePicker(kvCfg)
		return pd.NewOrchestrator(cfg, pEps, dEps), nil
	}

	eps, err := parseEndpoints("worker", urls)
	if err != nil {
		return nil, err
	}
	var picker router.EndpointPicker
	switch strings.ToLower(strategy) {
	case "rr", "round-robin":
		picker = router.NewRoundRobinPicker()
	case "least-queue", "lq":
		picker = router.NewLeastQueuePicker()
	case "kv-aware", "kv":
		picker = router.NewKVAwarePicker(kvCfg)
	default:
		return nil, fmt.Errorf("unknown strategy %q", strategy)
	}
	gw := router.NewGateway(picker, eps)
	gw.StartMetricsPoller(ctx, 250*time.Millisecond)
	return gw, nil
}

func runDemo(bwGBps float64) error {
	const totalReqs, concurrency, numGroups = 54, 12, 6
	fmt.Printf("nano-llm-d | Self-Contained LLM Routing & PD Disaggregation Benchmark\n")
	fmt.Printf("Workload   : %d concurrent SSE requests (max_inflight=%d) across %d shared prefix groups\n", totalReqs, concurrency, numGroups)
	fmt.Printf("Cluster    : 4 mock workers (PD: 2 prefill + 2 decode, different configs - see README; %.0f GB/s simulated transfer)\n\n", bwGBps)

	workload := buildDemoWorkload(totalReqs, numGroups)
	runs := []struct{ label, key string }{
		{"RoundRobin", "rr"},
		{"LeastQueue", "least-queue"},
		{"KVAware", "kv-aware"},
		{"PD Disaggregation", "pd"},
	}
	results := make([]telemetry.Summary, 0, len(runs))
	startAll := time.Now()
	for _, r := range runs {
		fmt.Printf("  -> Benchmarking %-18s ... ", r.label)
		sum, err := executeDemoRun(r.label, r.key, workload, concurrency, bwGBps)
		if err != nil {
			return err
		}
		fmt.Printf("done in %5s (P50 TTFT: %6.1fms, Cache Hit: %4.1f%%)\n",
			sum.WallTime.Round(time.Millisecond), float64(sum.P50TTFT.Microseconds())/1000.0, sum.CacheHitRatePct)
		results = append(results, sum)
	}
	fmt.Printf("\n%s\nCompleted in %s.\n", telemetry.FormatComparisonTable(results), time.Since(startAll).Round(time.Millisecond))
	return nil
}

func executeDemoRun(label, strategy string, payloads [][]byte, concurrency int, bwGBps float64) (telemetry.Summary, error) {
	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	var urls, prefillURLs, decodeURLs []string
	var shutdowns []func(context.Context) error
	defer func() { shutdownAll(shutdowns) }()

	spawn := func(cfg worker.Config) (string, error) {
		u, sd, err := worker.New(cfg).StartServer("127.0.0.1:0")
		if err == nil {
			shutdowns = append(shutdowns, sd)
		}
		return u, err
	}

	cacheBlocks := 52
	if strategy == "pd" {
		cacheBlocks = 80 // Prefill-only nodes hold deeper prefix caches (no decode KV growth)
		for i := 0; i < 2; i++ {
			u, err := spawn(worker.Config{
				ID: fmt.Sprintf("prefill-%d", i), CacheCapacityBlocks: cacheBlocks, MaxConcurrency: 3,
				PrefillPerBlock: 8 * time.Millisecond, CachedBlockCost: 800 * time.Microsecond, TPOT: 5 * time.Millisecond,
			})
			if err != nil {
				return telemetry.Summary{}, err
			}
			prefillURLs = append(prefillURLs, u)
		}
		for i := 0; i < 2; i++ {
			u, err := spawn(worker.Config{
				ID: fmt.Sprintf("decode-%d", i), CacheCapacityBlocks: 16, MaxConcurrency: 8, TPOT: 5 * time.Millisecond,
			})
			if err != nil {
				return telemetry.Summary{}, err
			}
			decodeURLs = append(decodeURLs, u)
		}
	} else {
		for i := 0; i < 4; i++ {
			u, err := spawn(worker.Config{
				ID: fmt.Sprintf("worker-%d", i), CacheCapacityBlocks: cacheBlocks, MaxConcurrency: 3,
				PrefillPerBlock: 8 * time.Millisecond, CachedBlockCost: 800 * time.Microsecond,
				TPOT: 5 * time.Millisecond, PrefillInterference: 4 * time.Millisecond,
			})
			if err != nil {
				return telemetry.Summary{}, err
			}
			urls = append(urls, u)
		}
	}

	col := telemetry.NewCollector(label)
	h, err := buildStrategyHandler(ctx, strategy, urls, prefillURLs, decodeURLs, bwGBps, cacheBlocks)
	if err != nil {
		return telemetry.Summary{}, err
	}
	ln, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		return telemetry.Summary{}, err
	}
	srv := &http.Server{Handler: col.Wrap(h)}
	go func() { _ = srv.Serve(ln) }()
	defer func() { _ = srv.Shutdown(context.Background()) }()

	gwURL := "http://" + ln.Addr().String() + "/v1/chat/completions"
	client := &http.Client{Transport: router.NewStreamingTransport()}
	sem := make(chan struct{}, concurrency)
	var wg sync.WaitGroup
	for idx, body := range payloads {
		if idx > 0 {
			time.Sleep(26 * time.Millisecond)
		}
		sem <- struct{}{}
		wg.Add(1)
		go func(b []byte) {
			defer func() { <-sem; wg.Done() }()
			if resp, err := client.Post(gwURL, "application/json", bytes.NewReader(b)); err == nil {
				_, _ = io.Copy(io.Discard, resp.Body)
				_ = resp.Body.Close()
			}
		}(body)
	}
	wg.Wait()
	return col.Snapshot(), nil
}

func buildDemoWorkload(total, groups int) [][]byte {
	prefixes := make([]string, groups)
	for g := 0; g < groups; g++ {
		// ~1,536 bytes (~24 KV blocks of shared RAG/system prompt context) per prefix group.
		prefixes[g] = fmt.Sprintf("[Group-%d RAG System Prompt] %s", g,
			strings.Repeat(fmt.Sprintf("Context-Block-%d: reuse causal KV blocks & isolate decode TPOT. ", g), 24))
	}
	out := make([][]byte, total)
	for i := 0; i < total; i++ {
		maxTok := 8
		if i%4 == 0 {
			maxTok = 46 // Skewed decode bursts create head-of-line modulo hot-spots under RoundRobin
		} else if i%4 == 1 {
			maxTok = 32
		}
		out[i], _ = json.Marshal(worker.ChatRequest{
			Model: "nano-llm-8b", MaxTokens: maxTok, Stream: true,
			Messages: []worker.ChatMessage{
				{Role: "system", Content: prefixes[(i*7+3)%groups]},
				{Role: "user", Content: fmt.Sprintf("Turn-%02d: evaluate latency.", i)},
			},
		})
	}
	return out
}

func parseEndpoints(prefix string, urls []string) ([]*router.EndpointState, error) {
	eps := make([]*router.EndpointState, 0, len(urls))
	for i, u := range urls {
		ep, err := router.NewEndpointState(fmt.Sprintf("%s-%d", prefix, i), u)
		if err != nil {
			return nil, err
		}
		eps = append(eps, ep)
	}
	return eps, nil
}

func splitCSV(s string) []string {
	var out []string
	for _, p := range strings.Split(s, ",") {
		if t := strings.TrimSpace(p); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func shutdownAll(fns []func(context.Context) error) {
	for _, fn := range fns {
		_ = fn(context.Background())
	}
}
