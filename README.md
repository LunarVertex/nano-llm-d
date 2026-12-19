# nano-llm-d

English | [简体中文](./README_zh.md)

A tiny LLM inference router in Go, inspired by [llm-d](https://github.com/llm-d/llm-d). About 1,600 lines, standard library only.

llm-d spreads its routing logic across Envoy, an ext_proc scheduler, Kubernetes controllers and vLLM. This repo keeps the two parts I find most interesting, prefix-cache-aware routing and a (simulated) prefill/decode split, and drops the rest. Everything runs in one process on a laptop, no GPU needed.

## Quick start

```bash
go run . --demo
```

Needs Go 1.22+. The demo starts 4 mock workers in-process and sends the same 54 streaming requests through each routing strategy. One run (Windows, Go 1.25):

```text
| Strategy           | Reqs | P50 TTFT | P99 TTFT | Avg TPOT | Cache Hit % | Throughput  | TTFT Speedup |
|--------------------|------|----------|----------|----------|-------------|-------------|--------------|
| RoundRobin         |   54 |  201.1ms |  679.7ms |    8.5ms |        0.0% |   487.7 t/s | 1.00x (base) |
| LeastQueue         |   54 |  200.6ms |  599.8ms |    7.9ms |       26.7% |   639.3 t/s | 1.00x        |
| KVAware            |   54 |   27.8ms |  203.4ms |    6.0ms |       85.3% |   793.0 t/s | 7.23x        |
| PD Disaggregation  |   54 |   28.7ms |  203.1ms |    5.7ms |       85.3% |   787.8 t/s | 7.01x        |
```

The mock workers just `time.Sleep`, so treat this as a demo of the mechanism, not a benchmark:

- An uncached prefix block costs 8ms, a cached one 0.8ms. That 10x is where the TTFT gap comes from.
- The workload is built to make round-robin look bad. 6 prompt prefixes over 4 workers means each worker cycles through 3 prefixes but only has cache room for about 2, so it never gets a hit. Every 4th request is also a long one, and round-robin sends all of those to the same worker.
- PD mode doesn't use the same worker settings as the others (bigger cache on prefill nodes, more decode slots, no prefill interference on decode nodes). Its lower TPOT comes from those settings. See `executeDemoRun` in `main.go`.
- LeastQueue numbers change between runs; I've seen hit rates anywhere from about 18% to 28%.

## Using it as a gateway

It speaks the OpenAI `/v1/chat/completions` API, so you can put it in front of vLLM, SGLang or Ollama:

```bash
go build .
./nano-llm-d --strategy=kv-aware --backends=http://127.0.0.1:8000,http://127.0.0.1:8001
curl http://127.0.0.1:8080/stats
```

Strategies are `rr`, `least-queue`, `kv-aware` and `pd`. Without `--backends` it starts 4 mock workers, which is also the only way to try `pd`.

## How it works

**Prefix-aware routing.** Each prompt is cut into 64-byte blocks, and each block's hash is chained to the one before it (`h[i] = fnv(h[i-1], block[i])`), so two prompts share block `i` only if they share everything up to it. The router keeps a trie of these hashes and remembers which worker should still have each block cached, with a per-worker LRU so it forgets blocks the worker would have evicted. This is the router's own guess; workers never report what they actually hold.

`kv-aware` then scores every worker:

```
score = 0.75 * matched_blocks / total_blocks - 0.30 * queue_len / 4
```

A warm worker wins until its queue grows long enough to cancel out the cache benefit, then traffic spills to other workers.

**Prefill/decode split.**

```
client -> orchestrator -> prefill worker   (kv-aware pick, returns token 1)
               |
               |  sleep(kv_blocks * 2 MiB / bandwidth)
               v
          decode worker                    (least-queue pick, streams tokens 2..N)
```

The KV transfer is fake. The orchestrator sleeps for as long as it would take to move 2 MiB per block (Llama-3-8B, fp16, 16 tokens) at `--bandwidth-gbps` (default 25), then asks a decode worker to continue via an `X-PD-Phase: decode` header.

**Code layout.**

```
main.go                  CLI, gateway setup, demo workload
router/picker.go         RoundRobin, LeastQueue, KVAware
router/prefix_index.go   block hashing, prefix trie
router/proxy.go          reverse proxy, request body peeking
pd/orchestrator.go       prefill -> transfer -> decode
worker/                  mock OpenAI-compatible worker with an LRU prefix cache
telemetry/telemetry.go   TTFT / TPOT measured from the SSE stream
```

## Limitations

- `pd` only works with the built-in mock workers. Real servers don't know the `X-PD-Phase` header, so the gateway refuses to run `pd` with `--backends`.
- Load polling expects JSON at `/metrics`. vLLM serves Prometheus text and Ollama has no `/metrics`, so with those the router only sees its own in-flight counts.
- Only the first 16 KiB of a request body is inspected. Larger requests get hashed as raw JSON, which doesn't line up with how smaller ones are hashed, so prefix affinity breaks for long prompts.
- It hashes bytes, not tokens, so block boundaries don't match what vLLM actually caches.
- The prefix index is a plain trie without path compression, and hash collisions are not checked.

## TODO

- Parse vLLM's Prometheus metrics (`vllm:num_requests_waiting`, `vllm:num_requests_running`)
- Stream-parse large request bodies instead of cutting off at 16 KiB

## Tests

```bash
go test -race ./...
```

## License

MIT
