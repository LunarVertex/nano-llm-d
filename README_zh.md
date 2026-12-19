# nano-llm-d

[English](./README.md) | 简体中文

一个用 Go 写的迷你 LLM 推理路由，参考 [llm-d](https://github.com/llm-d/llm-d)。大约 1600 行，只用标准库。

llm-d 的路由逻辑分散在 Envoy、ext_proc 调度器、K8s 控制器和 vLLM 之间，读起来很费劲。这个仓库只保留了我觉得最有意思的两块：前缀缓存感知路由，和（模拟的）Prefill/Decode 分离，其余全部去掉。整个东西跑在一个进程里，笔记本上就能跑，不需要 GPU。

## 快速开始

```bash
go run . --demo
```

需要 Go 1.22+。demo 会在进程内起 4 个 mock worker，把同样的 54 个流式请求分别用每种策略跑一遍。某次运行结果（Windows，Go 1.25）：

```text
| Strategy           | Reqs | P50 TTFT | P99 TTFT | Avg TPOT | Cache Hit % | Throughput  | TTFT Speedup |
|--------------------|------|----------|----------|----------|-------------|-------------|--------------|
| RoundRobin         |   54 |  201.1ms |  679.7ms |    8.5ms |        0.0% |   487.7 t/s | 1.00x (base) |
| LeastQueue         |   54 |  200.6ms |  599.8ms |    7.9ms |       26.7% |   639.3 t/s | 1.00x        |
| KVAware            |   54 |   27.8ms |  203.4ms |    6.0ms |       85.3% |   793.0 t/s | 7.23x        |
| PD Disaggregation  |   54 |   28.7ms |  203.1ms |    5.7ms |       85.3% |   787.8 t/s | 7.01x        |
```

mock worker 里只是 `time.Sleep`，所以这只是演示机制，不是压测：

- 未命中的前缀块耗时 8ms，命中的 0.8ms，TTFT 差距就来自这个 10 倍。
- 负载是故意让轮询吃亏的：6 组前缀分给 4 个 worker，每个 worker 要轮流处理 3 组，但缓存只放得下大约 2 组，所以一次都命中不了。另外每 4 个请求里有一个长输出，轮询会把它们全发到同一个 worker 上。
- PD 模式的 worker 配置和其他模式不一样（prefill 节点缓存更大、decode 槽位更多、decode 节点没有 prefill 干扰），TPOT 更低是这些参数带来的，具体看 `main.go` 里的 `executeDemoRun`。
- LeastQueue 每次跑结果都不一样，命中率大约在 18% 到 28% 之间浮动。

## 当网关用

它实现的是 OpenAI 的 `/v1/chat/completions` 接口，可以直接挡在 vLLM、SGLang 或 Ollama 前面：

```bash
go build .
./nano-llm-d --strategy=kv-aware --backends=http://127.0.0.1:8000,http://127.0.0.1:8001
curl http://127.0.0.1:8080/stats
```

策略可选 `rr`、`least-queue`、`kv-aware`、`pd`。不传 `--backends` 会自动起 4 个 mock worker，想试 `pd` 也只能这样。

## 实现思路

**前缀感知路由。** prompt 按 64 字节切块，每块的哈希都链上前一块（`h[i] = fnv(h[i-1], block[i])`），所以两个 prompt 的第 `i` 块相同，当且仅当前面所有内容都相同。路由端维护一棵哈希 trie，记录每个块"应该"还缓存在哪个 worker 上，并按 worker 做 LRU，把 worker 那边该被淘汰的块也忘掉。这完全是路由端自己的估计，worker 并不会上报实际缓存了什么。

`kv-aware` 给每个 worker 打分：

```
score = 0.75 * matched_blocks / total_blocks - 0.30 * queue_len / 4
```

缓存热的 worker 优先，直到它排队长到抵消掉缓存收益，流量才会溢出到别的 worker。

**Prefill/Decode 分离。**

```
client -> orchestrator -> prefill worker   (kv-aware 选点，返回第 1 个 token)
               |
               |  sleep(kv_blocks * 2 MiB / bandwidth)
               v
          decode worker                    (least-queue 选点，流式返回 2..N)
```

KV 传输是假的：orchestrator 按每块 2 MiB（Llama-3-8B，fp16，16 token）和 `--bandwidth-gbps`（默认 25）算出传输时间并 sleep，然后通过 `X-PD-Phase: decode` 请求头让 decode worker 接着生成。

**代码结构。**

```
main.go                  命令行、网关启动、demo 负载
router/picker.go         RoundRobin、LeastQueue、KVAware
router/prefix_index.go   块哈希、前缀 trie
router/proxy.go          反向代理、请求体窥探
pd/orchestrator.go       prefill -> 传输 -> decode
worker/                  带 LRU 前缀缓存的 mock OpenAI worker
telemetry/telemetry.go   从 SSE 流里测 TTFT / TPOT
```

## 局限

- `pd` 只能配内置 mock worker。真实服务不认 `X-PD-Phase` 头，所以传了 `--backends` 时网关会拒绝启动 `pd`。
- 负载轮询要求 `/metrics` 返回 JSON。vLLM 返回的是 Prometheus 文本，Ollama 没有 `/metrics`，接这两个时路由只能看到自己记录的在途请求数。
- 只看请求体的前 16 KiB。更大的请求会直接对原始 JSON 做哈希，和小请求的哈希方式对不上，长 prompt 的前缀亲和会失效。
- 按字节而不是 token 切块，块边界和 vLLM 实际缓存的对不上。
- 前缀索引是没有路径压缩的普通 trie，也不处理哈希碰撞。

## TODO

- 解析 vLLM 的 Prometheus 指标（`vllm:num_requests_waiting`、`vllm:num_requests_running`）
- 对大请求体做流式解析，不再截断在 16 KiB

## 测试

```bash
go test -race ./...
```

## License

MIT
