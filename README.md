# Muse Glimmer 1.5 (30B) on RTX 4090

Optimized `llama.cpp` (CUDA `sm_89`) recipe for serving Meta's
[Muse-Glimmer-1.5-30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) on a single **NVIDIA RTX 4090 (24 GB)**
with **DFlash-2 speculative decoding**, a **655K-token unified KV pool**, **1–4 concurrent sessions**, tool calling,
`reasoning_effort`, and optional vision input behind an OpenAI-compatible API.

This repository contains no model weights—only the build script, four pinned `llama.cpp` patches, server launcher,
smoke tests, and benchmark harness.

| Metric (RTX 4090 24 GB, 400 W power cap, ~2.4 GB desktop VRAM) | Measured |
| --- | --- |
| Single-stream decode (1,500 tok, coding prompts) | **190–222 tok/s** |
| 2 concurrent sessions (aggregate / per stream) | **287–339 tok/s** (163–176/stream) |
| 4 concurrent sessions (aggregate / per stream) | **486–534 tok/s** (133–140/stream) |
| Unified context pool (shared across 1–4 slots) | **655,360 tokens** (~23.1 / 24.5 GB VRAM) |
| Long-context decode at 100K tokens (follow-up) | **146.6 tok/s** (0.34 s cached TTFT) |
| Long-context decode at 400K tokens (follow-up) | **78–118 tok/s** (0.63 s cached TTFT, needle recall verified) |
| 4 × 50K simultaneous context (200K active) | **27.4 tok/s/stream**, 2,740 tok/s first-slot prefill |

## Why `llama.cpp` + these patches on RTX 4090?

- **Why not vLLM / SGLang?** Their initial Muse Glimmer 1.5 support targets the ModelOpt `NVFP4` checkpoint and `nvfp4`
  KV cache, which require Blackwell (`sm_100`/`sm_120`) FP4 Tensor Cores and `flashinfer-cubin`. On Ada (`sm_89`),
  Meta's QAD INT4 checkpoint (`Q4_K` GGUF) runs directly on the 4090's **INT8 Tensor Cores** via `llama.cpp` MMQ
  (~213 TFLOPS measured on `pp512`, above the 4090's 165 TFLOPS FP16 ceiling).
- **Why not `muse-inference` (ExecuTorch)?** In testing on this card, `muse-inference` decoded at ~156 tok/s
  single-stream and allocates every slot to max length, running out of memory between 200K and 300K tokens.
- **Why these patches?** Stock `llama.cpp` had two major bottlenecks on Muse Glimmer 1.5 (`D=128`, `GQA=16`, 13 global
  `Q4_1` KV layers, 202,048-token vocab):
  1. **Unfused `Q4_1` FlashAttention KV dequantization:** every verify step dequantized `Q4_1` K/V into a ~512 MiB FP16
     scratch buffer (including idle unified-KV slots), choking long-context decode and wasting half a gigabyte of VRAM.
  2. **Single-threaded CPU verification sampling:** every verified token copied 202,048 floats into `llama_token_data`
     structs (~2.4 MB) and ran `std::partial_sort` on CPU (~270 µs/sample, ~5.5 ms/step at 4 sessions), plus
     `server-context.cpp` cloned that 2.4 MB vector per slot per step even when KV-cache rollback is used.

### Measured gains (same hardware, before vs. after patches)

| Benchmark | Stock `llama.cpp` + PR #35154 | This recipe | Improvement |
| --- | --- | --- | --- |
| VRAM at 524K context | 22,926 MiB | **22,396 MiB** | **−530 MiB** (enables 655K default, 786K max) |
| 4-session decode (6,000 tok) | 445–474 tok/s | **486–534 tok/s** | **+10–13%** |
| 4 × 50K simultaneous context | 19.8 tok/s/stream (925 tok/s prefill) | **27.4 tok/s/stream (2,740 tok/s prefill)** | **+38.4% decode, 2.96× prefill** |
| 100K context follow-up decode | ~85 tok/s | **146.6 tok/s** | **+72%** |
| 400K context follow-up decode | 60–75 tok/s | **78–118 tok/s** | **+57% peak** |
| CPU verify sampling per token | ~270 µs | **~57 µs** | **4.7× faster** (100% bit-exact) |

## Requirements

- NVIDIA RTX 4090 (24 GB VRAM, Ada `sm_89`; other Ampere/Ada/Blackwell 24 GB+ GPUs work by setting `CUDA_ARCH`).
- Linux x86-64 with an NVIDIA driver supporting CUDA 13.2+ (or build natively with your host `nvcc`).
- Either **Docker** (used automatically by `build_llama.sh` when `nvcc` is not installed on the host) or a local CUDA
  toolkit (`nvcc`, `cmake`, `g++`).
- ~20 GB free disk for the GGUF weights (~18.0 GiB with vision, ~16.4 GiB without) plus ~2 GB for the `llama.cpp` build.
- Python 3.10+ (standard library only for `bench.py` and `smoke.py`; `huggingface_hub` for `download_gguf.py`).

## Quick start

```bash
git clone https://github.com/lucataco/Muse-Glimmer-1.5-RTX-4090 && cd Muse-Glimmer-1.5-RTX-4090

# 1. Build optimized llama-server & llama-bench (uses native nvcc if found, else Docker CUDA 13.2)
./build_llama.sh

# 2. Download official GGUF weights + DFlash-2 drafter + mmproj (~18 GiB) into ./weights
uv run --with huggingface_hub download_gguf.py
# (or: pip install huggingface_hub && python3 download_gguf.py)
# pass --no-vision to skip the 1.6 GiB mmproj file

# 3. Start the server (default: http://127.0.0.1:8888/v1, 655K unified context, 4 slots)
./glimmer.sh start

# 4. Verify health, arithmetic, streaming, reasoning_effort, and tool calling
./glimmer.sh smoke

# 5. Benchmark 1, 2, and 4 concurrent sessions
./glimmer.sh bench --sessions 1,2,4 --max-tokens 1500 --repeat 2
```

Manage the server with:

```bash
./glimmer.sh start | stop | restart | status | logs | smoke | bench [options]
```

## Configuration

All settings are optional environment variables passed to `./glimmer.sh`:

| Variable | Default | Notes |
| --- | --- | --- |
| `HOST` | `127.0.0.1` | Set `0.0.0.0` (or a Tailscale IP) to expose on the network |
| `PORT` | `8888` | Listen port |
| `API_KEY` | *(empty)* | Require `Authorization: Bearer <key>` (strongly recommended if exposing beyond localhost) |
| `CTX` | `655360` | Total unified KV cache tokens shared across all slots (`524288` leaves ~2.2 GB free; `786432` fits at ~23.7 GB) |
| `SLOTS` | `4` | Concurrent sessions (`1–4`; extra requests queue cleanly) |
| `EFFORT` | *(unset)* | Default `reasoning_effort` (`low`, `medium`, `high`, `xhigh`; unset uses the model's `xhigh` default) |
| `VISION` | `0` | `1` = GPU image encoder (2–6 s/image, `CTX` defaults to `196608`); `cpu` = CPU encoder (12–120 s/image, full `CTX`) |

Example exposing on LAN/Tailscale with a bearer token and `high` default reasoning effort:

```bash
HOST=0.0.0.0 PORT=8888 API_KEY="$(openssl rand -hex 32)" EFFORT=high ./glimmer.sh restart
```

### Example API call

```bash
curl -s http://127.0.0.1:8888/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5",
    "messages": [{"role": "user", "content": "Explain FlashAttention in three sentences."}],
    "reasoning_effort": "low",
    "max_tokens": 512
  }'
```

## What's in `patches/`

All four patches apply cleanly in order to `ggml-org/llama.cpp` @ `e922afc6e`:

1. [`0001-pr35154-swa-kv-cache-types.patch`](patches/0001-pr35154-swa-kv-cache-types.patch) — Upstream
   [PR #35154](https://github.com/ggml-org/llama.cpp/pull/35154): adds `--cache-type-k-swa` / `--cache-type-v-swa` so
   Muse Glimmer's 13 global layers use `Q4_1` (matching Meta's QAD training) while the 39 sliding-window layers stay FP16.
2. [`0002-pr31802-fused-mma-kv-dequant.patch`](patches/0002-pr31802-fused-mma-kv-dequant.patch) — Upstream
   [PR #31802](https://github.com/ggml-org/llama.cpp/pull/31802): fuses quantized KV dequantization (`Q8_0`, `Q4_0`,
   `F8_E4M3`) directly into `fattn-mma-f16` with `kv_rows` indirection, eliminating the FP16 scratch buffer.
3. [`0003-pr35113-q41-kv-rows-fallback.patch`](patches/0003-pr35113-q41-kv-rows-fallback.patch) — Upstream
   [PR #35113](https://github.com/ggml-org/llama.cpp/pull/35113): adds per-row FP16 conversion for `Q4_1`/`Q5`/`BF16` as
   a clean fallback for any non-fused path.
4. [`0004-rtx4090-q41-fused-and-avx2-topk.patch`](patches/0004-rtx4090-q41-fused-and-avx2-topk.patch) — Custom additions:
   - **`FATTN_MMA_FUSED_Q4_1`**: extends PR #31802 to `GGML_TYPE_Q4_1`. Because a `block_q4_1` is 20 bytes (`half2 dm` +
     16-byte `qs`), every 128-dim head row is **80 bytes (16-byte aligned)**—using full `cp.async.cg 16` transfers and
     4-byte-aligned in-kernel `__hfma2` dequantization with zero funnel shifts.
   - **AVX2 direct Top-K fast path**: scans raw FP32 logits with `_mm256_cmp_ps` directly into a min-heap of size `k`
     when `top_k` is the first active filter (no grammar/penalties/logit bias), avoiding the 2.4 MB per-token allocation
     and full-vocab sort.
   - **Threshold-guarded min-heap** in `llama_token_data_array_partial_sort_inplace` for small `k <= 128` (accelerates
     grammar/tool-call requests too).
   - **Skip redundant `common_sampler_clone`** in `server-context.cpp` when KV-cache rollback (`!use_ckpt_tgt`) is active.

## Benchmarking long context and cache reuse

```bash
# 100K-token needle-in-a-haystack + second turn measuring KV cache reuse
./glimmer.sh bench --sessions 1 --prompt-tokens 100000 --max-tokens 400 --followup

# 400K-token prompt + follow-up
./glimmer.sh bench --sessions 1 --prompt-tokens 400000 --max-tokens 300 --followup

# 4 concurrent 50K-token sessions (200K active in the unified pool)
./glimmer.sh bench --sessions 4 --prompt-tokens 50000 --max-tokens 300
```

> **Note on power limits:** Benchmarks above were measured with the RTX 4090 capped at 400 W (`nvidia-smi -pl 400`).
> Running at the stock 450–480 W power limit leaves additional headroom on 4-session runs and long prefills.

## Layout

```
.
├── build_llama.sh      # Reproducible CUDA sm_89 build (Docker or native nvcc)
├── download_gguf.py    # Downloads meta-models/Muse-Glimmer-1.5-30B-GGUF into weights/
├── glimmer.sh          # start | stop | restart | status | logs | smoke | bench
├── smoke.py            # End-to-end verification (health, math, streaming, tools)
├── bench.py            # Concurrency, long-context prefill/decode, and cache-reuse benchmark
├── patches/            # 4 numbered patches against ggml-org/llama.cpp @ e922afc6e
├── LICENSE             # MIT
└── NOTICE              # Upstream attributions & licenses
```

## Credits

- **Model & GGUF/DFlash-2 weights:** Meta Superintelligence Labs ([Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF), Apache 2.0).
- **Inference engine:** [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) and the authors of PRs
  [#35153](https://github.com/ggml-org/llama.cpp/pull/35153),
  [#35154](https://github.com/ggml-org/llama.cpp/pull/35154),
  [#31802](https://github.com/ggml-org/llama.cpp/pull/31802), and
  [#35113](https://github.com/ggml-org/llama.cpp/pull/35113).

See [NOTICE](NOTICE) for full license details.
