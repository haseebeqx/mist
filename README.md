# mist

[![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-black?logo=apple)](https://github.com/haseebeqx/mist)
[![Metal](https://img.shields.io/badge/GPU-Direct%20Metal%203-blue)](https://github.com/haseebeqx/mist)
[![Rust](https://img.shields.io/badge/built%20with-Rust-orange?logo=rust)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-support-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/haseeb)

Strictly lossless **Rust + Direct Metal 3** local inference engine and OpenAI-compatible HTTP server for official unmodified MXFP4 Mistral models (`mistralai/NemoChonk-Nano-95B-A7B-Preview`) on Apple Silicon.

`mist` ships as a single self-contained ~5.2 MiB native binary with embedded Metal Shading Language (MSL) kernels, zero Python/runtime dependencies, zero weight conversion, and full **1,048,576-token (1M)** context support on 32–128+ GiB Macs.

> If you find `mist` useful and want to support the project, you can [buy me a coffee](https://buymeacoffee.com/haseeb).

---

## Key Capabilities

- **Zero-Conversion Lossless Execution:** Loads official `params.json`, `tekken.json`, and BF16 + MXFP4 `safetensors` directly with strict IEEE-754 GPU math (`fastMathEnabled = NO`) and pure F32 Metal KV caches by default (with optional `--kv-bf16` for 2× deeper in-RAM KV).
- **Direct Metal 3 GPU Stack:** `MTLResidencySet`, `MTLFunctionConstantValues`, Steel-style `64×64` BF16 & `32×64` MXFP4 GEMM tiling, single-launch pointer-table indirect MoE gather, on-GPU Metal Gated DeltaProduct (GDP) prefill, batched GPU exact radix Top-K, Split-Tiered Super-Slab PagedAttention KV (`256`-token pages), and fused FlashSampling LM-head.
- **Automatic RAM + NVMe MoE Streaming:** Live 16 KiB compressor-aware auto-headroom calibrated to `MTLDevice.recommendedMaxWorkingSetSize`, 1-blob APFS-aligned expert cache (`~/.cache/mist/experts_<fp>.blob`, built once automatically), zero-alloc UMA slab recycling, `F_NOCACHE` pread, and a live macOS memory-pressure watchdog.
- **Up to 1M Context Window (`NoPE`):** Keeps the 32 $O(1)$-state GDP layers (`30.2 MiB` fixed) and compact Lightning Indexer keys (`idx_k`, F32) in unified memory while tiering cold DSA `K+V` pages to APFS NVMe (`MIST_KV_RAM_BUDGET`).
- **Native MTP-3 Speculative Decoding:** `FR-Spec` Top-32K draft head + per-step confidence-gated `Bayes-SVIP` (`L-Exact` deterministic greedy and `L-Dist` exact residual rejection sampling).
- **BLAKE3 Paged Radix Prefix Cache (`HiState v3`):** Automatic exact and branching partial-prefix reuse across turns and HTTP requests with bit-exact `SplitZip` F32 KV compression and bounded LRU disk quota.
- **Multimodal Vision & Structured I/O:** On-demand Pixtral ViT vision tower (`3.11 GiB`, loaded on demand and freed immediately after image encoding so zero RAM is taken from MoE experts), native tool calling (`tools`/`tool_calls`), `reasoning_content` & `reasoning_effort`, JSON Schema (`response_format`), and Fill-In-The-Middle (FIM).
- **Pure CPU Fallback:** `--cpu` runs on Apple Silicon P-cores (`SpinPool` NEON + Apple AMX) when GPU execution is not desired.

---

## Requirements

| Requirement | Minimum | Recommended |
| :--- | :--- | :--- |
| **Hardware** | Apple Silicon Mac (`arm64` — M1/M2/M3/M4; M5 experimental/unverified) | M1/M2/M3/M4 Max or Ultra |
| **Unified Memory** | **32 GiB** (full 1M context via split-tiered KV + NVMe MoE streaming) | **64 GiB+** (~83% MoE experts resident in RAM; 96–128+ GiB holds 100% in RAM) |
| **OS** | macOS on Apple Silicon (Metal 3+) | macOS 15+ |
| **Disk Space (APFS SSD)** | ~110 GiB free | ~150 GiB free (~60 GiB HF checkpoint + 46.2 GiB expert blob + prefix cache) |
| **Build Tools** *(source builds only)* | Xcode Command Line Tools (`xcode-select --install`) + Rust stable | — |

---

## Installation

### Option 1: One-Line `curl` Installer (Recommended)

```bash
curl -fsSL https://raw.githubusercontent.com/haseebeqx/mist/main/install.sh | sh
```

By default, `install.sh`:
1. Verifies macOS on native Apple Silicon (`arm64`, warning if invoked under Rosetta 2).
2. Downloads the latest prebuilt `aarch64-apple-darwin` release archive from GitHub Releases and verifies its SHA-256 checksum.
3. Automatically falls back to building from source with `cargo` if no prebuilt release exists yet for the requested version.
4. Installs `mist` to `~/.local/bin/mist` and clears any macOS quarantine attribute.

**Installer options:**

```bash
# Install a specific release tag
MIST_VERSION=v0.1.0 curl -fsSL https://raw.githubusercontent.com/haseebeqx/mist/main/install.sh | sh

# Install into a custom directory (e.g. /usr/local/bin)
MIST_INSTALL_DIR=/usr/local/bin curl -fsSL https://raw.githubusercontent.com/haseebeqx/mist/main/install.sh | sh

# Force compiling from source
MIST_FROM_SOURCE=1 curl -fsSL https://raw.githubusercontent.com/haseebeqx/mist/main/install.sh | sh
```

### Option 2: Build from Source

```bash
git clone https://github.com/haseebeqx/mist.git
cd mist
cargo build --release
# Optional: install into ~/.cargo/bin
cargo install --path .
```

### Uninstall

```bash
rm -f ~/.local/bin/mist
# Optional: remove cached expert blob and prefix cache
rm -rf ~/.cache/mist
```

---

## Downloading the Model

`mist` loads official unmodified MXFP4 Mistral checkpoints directly without GGUF/MLX conversion. Download `mistralai/NemoChonk-Nano-95B-A7B-Preview` (~60 GiB across 4 safetensors shards) using the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview
```

`mist` automatically discovers the checkpoint by checking `HF_HUB_CACHE`, `HF_HOME/hub`, and `~/.cache/huggingface/hub`. You can also pass an explicit local directory with `--model /path/to/checkpoint`.

> **First-run note:** On your very first launch with a new checkpoint, `mist` builds a one-time 16 KiB APFS-aligned contiguous expert blob at `~/.cache/mist/experts_<fingerprint>.blob` (`46.2 GiB`) so subsequent startups take **< 1 second** and NVMe misses stream with single direct `pread` calls.

---

## Usage

### 1. OpenAI-Compatible HTTP Server

```bash
mist serve
# Custom bind address, explicit model path, or BF16 KV cache:
mist serve --host 0.0.0.0 --port 8080 --model /path/to/checkpoint
mist serve --kv-bf16
```

**Endpoints:**

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Liveness status, loaded model, backend, `max_context`, vision/MTP flags, and live memory telemetry |
| `GET /v1/models` | OpenAI model list with `max_model_len` |
| `POST /v1/chat/completions` | Streaming SSE & non-streaming JSON chat: `reasoning_effort` (`low`/`high`/`max`/`none`), `reasoning_content`, `tools`/`tool_calls`, `response_format` (`json_schema` / `json_object`), multimodal `image_url` (base64 data URI), `stream_options.include_usage`, `temperature`, `top_p`, `min_p`, `top_k`, `seed`, `stop` |
| `POST /v1/completions` | Raw text completions and Fill-In-The-Middle (FIM) via `suffix` |

**Streaming chat (`curl`):**

```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Write a concise Rust binary search."}],
    "max_tokens": 512,
    "temperature": 0.0,
    "reasoning_effort": "low",
    "stream": true
  }'
```

**Python `openai` SDK:**

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")
stream = client.chat.completions.create(
    model="mistralai/NemoChonk-Nano-95B-A7B-Preview",
    messages=[{"role": "user", "content": "Explain Apple Silicon unified memory in 3 bullets."}],
    temperature=0.0,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if delta.content:
        print(delta.content, end="", flush=True)
```

**Tool calling & JSON Schema:**

```bash
# Structured JSON Schema output
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Return JSON with name=mist, language=Rust, lossless=true."}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "project_info",
        "schema": {
          "type": "object",
          "properties": {
            "name": {"type": "string"},
            "language": {"type": "string"},
            "lossless": {"type": "boolean"}
          },
          "required": ["name", "language", "lossless"]
        }
      }
    },
    "temperature": 0.0
  }'

# Fill-In-The-Middle (FIM) completion
curl -s http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "fn fibonacci(n: u64) -> u64 {\n    match n {\n",
    "suffix": "\n    }\n}\n",
    "max_tokens": 64,
    "temperature": 0.0
  }'
```

### 2. One-Shot CLI

```bash
mist run "Explain Apple Silicon unified memory in 3 bullet points."
mist run --stats --max-tokens 512 --reasoning-effort low "Write a thread-safe LRU cache in Rust."
mist run --image photo.png "Describe this image concisely." --stats
mist run --hide-thinking "Summarize the difference between TCP and UDP."
```

### 3. Interactive Chat REPL

```bash
mist chat --stats
# Inside chat:
#   /image photo.png Describe this image
#   /reset
#   /quit
```

---

## Performance on Apple M1 Max (64 GiB)

All measurements below were recorded directly with the production `mist 0.1.0` release binary (`5.24 MiB`) running unmodified `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95B total / 7B active MXFP4+BF16, 28 MoE layers × 512 experts = 14,336 routed experts) with default settings (`--headroom auto`, F32 `L-Exact` KV cache, MTP-3 + Bayes-SVIP enabled).

### Testbed

| Property | Measured Device |
| :--- | :--- |
| **Machine** | MacBook Pro 16-inch (`MacBookPro18,2`) |
| **SoC** | Apple M1 Max — 10-core CPU (8P + 2E), 32-core GPU |
| **Memory** | 64 GiB Unified Memory (~400 GB/s peak DRAM bandwidth) |
| **Storage** | Internal Apple APFS NVMe SSD |
| **OS / Metal** | macOS 27.3 · Direct Metal 3 engine (`fastMathEnabled = NO`) |
| **Startup & Placement** | **`0.65 s`** load · `8.07 GiB` trunk · `36.88 GiB` MoE experts (**`11,847 / 14,336` = `82.6%` in RAM**) · `17.2 GiB` auto-headroom · **`1,048,576` max context** |

### Short-Context Throughput & Backends

| Workload | Backend / Sampling | Prompt → Output | TTFT | Decode Speed | MTP-3 Accept | Expert RAM Hit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Warm Coding (Sampled)** | Metal 3 · `temp=0.6`, `top_p=0.95` (`Bayes-SVIP L-Dist`) | 37 → 256 tok | **0.44 s** | **26.3 tok/s** | 65% | 99.9% |
| **Warm Coding (Greedy)** | Metal 3 · `temp=0.0` (`L-Exact`) | 39 → 512 tok | **0.48 s** | **24.9 tok/s** | 64% | 99.8% |
| **Cold Coding (First Request)** | Metal 3 · `temp=0.0` (cold expert cache) | 29 → 256 tok | 2.21 s | **24.6–25.0 tok/s** | 83–87% | 95.3% |
| **Warm Technical Prose** | Metal 3 · `temp=0.0` (`L-Exact`) | 36 → 256 tok | **0.57 s** | **23.8 tok/s** | 54% | 99.6% |
| **Multimodal Vision (`384×384` PNG)** | Metal 3 · Pixtral ViT (`196` img tok, freed post-encode) | 224 → 96 tok | 3.37 s *(+0.46 s tower load, 1.76 s ViT)* | **22.1 tok/s** | 69% | 83.2% |
| **Pure CPU Fallback (`--cpu`)** | 8P `SpinPool` NEON + Apple AMX (MTP off) | 29 → 256 tok | 2.81 s | **6.9 tok/s** | — | 95.7% |

### Context-Length Scaling & KV Precision

Because 32 of 40 layers are $O(1)$-state Gated DeltaProduct linear mixers (`30.2 MiB` total at any context length) and only 8 layers use DeepSeek Sparse Attention (`topk = 2,048`), decode throughput stays nearly flat across a **750×** increase in prompt length while maintaining **100% exact needle-in-a-haystack retrieval**:

| Prompt Length | KV Mode | Prefill Speed | TTFT | Decode Speed | MTP-3 Accept | Expert RAM Hit | Needle Recall |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **39 tok** | F32 (`L-Exact`) | 80.8 tok/s | 0.48 s | **24.9 tok/s** | 64% | 99.8% | — |
| **3,800 tok** (~4K) | F32 (`L-Exact`) | **297.7 tok/s** | 12.8 s | **24.0 tok/s** | 81% | 80.5% | Exact |
| **14,860 tok** (~15K) | F32 (`L-Exact`) | **338.6 tok/s** | 43.9 s | **23.8 tok/s** | 80% | 89.2% | Exact |
| **29,566 tok** (~30K) | F32 (`L-Exact`) | **342.6 tok/s** | 86.3 s | **23.4 tok/s** | 79% | 87.1% | Exact |
| **29,572 tok** (~30K) | `--kv-bf16` *(cold server)* | **332.8 tok/s** | 88.9 s | **20.8 tok/s** | 73% | 77.5% | Exact |

*`--kv-bf16` halves `K+V` storage (`256 KiB` vs `512 KiB` per 256-token page) while keeping Lightning Indexer `idx_k` strictly F32, doubling in-RAM KV depth before NVMe spill on 32–64 GiB Macs.*

### `HiState v3` Radix Prefix Cache Impact

Reusing a shared 3,072-token document prefix across requests (`3,796` total prompt tokens, `80.9%` prefix hit):

| Request | Cached Tokens | TTFT | Speedup | Decode Speed | Expert RAM Hit |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cold Prefix** | `0 / 3,800` | 12.8 s | 1.0× | 24.0 tok/s | 80.5% |
| **Warm `HiState v3` Hit** | **`3,072 / 3,796`** | **2.72 s** | **4.7× faster TTFT** | 23.1 tok/s | 99.2% |

### Apple Silicon Memory Tier Scaling

`mist` auto-calibrates headroom and split-tiered KV budgets (`idx_k` always in UMA RAM, cold `K+V` pages spilled to APFS NVMe on 32–64 GiB Macs) so the full **1,048,576-token** context window works across all Apple Silicon RAM tiers:

| Unified Memory | Default `K+V` RAM Tier (`auto`) | In-RAM KV Depth (F32 / `--kv-bf16`) | Resident MoE Experts (Short Context) | Max Context |
| :---: | :---: | :---: | :---: | :---: |
| **32 GiB** | `1.5 GiB` + NVMe spill | ~87K / ~174K tok in RAM | ~10–15% (+ NVMe streaming) | **1,048,576** |
| **48 GiB** | `3.0 GiB` + NVMe spill | ~174K / ~349K tok in RAM | ~48–55% (+ NVMe streaming) | **1,048,576** |
| **64 GiB** | `6.0 GiB` + NVMe spill | ~349K / ~699K tok in RAM | **~82.6%** (`36.9 GiB`) | **1,048,576** |
| **96 GiB+** | Unlimited (all-RAM) | **1,048,576 tok** (100% RAM) | **100%** (`44.6 GiB`, zero SSD reads) | **1,048,576** |

---

## CLI Flags & Environment Variables

### Shared Engine Flags (`serve`, `run`, `chat`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <PATH>` | Auto-detected | Path to official MXFP4 Mistral checkpoint directory |
| `--headroom <SIZE>` | `auto` | RAM reserved for macOS & other apps (`auto`, or e.g. `12G`, `16G`, `24G`) |
| `--prefix-cache <DIR>` | `~/.cache/mist/prefix-cache` | Directory for `HiState v3` prefix cache (`none` to disable) |
| `--kv-bf16` | Off (`F32`) | Store DSA `K+V` in BF16 (2× deeper in-RAM KV; Lightning Indexer `idx_k` remains F32) |
| `--cpu` | Off (Metal 3) | Force pure CPU backend (`SpinPool` NEON + Apple AMX) |

### Subcommand Flags

- **`mist serve`:** `--host <ADDR>` (default `127.0.0.1`), `--port <PORT>` (default `8080`).
- **`mist run <PROMPT>`:** `-i, --image <PATH>` (repeatable, file path or data URI; interleave with `<image>`), `--system <TEXT>`, `-n, --max-tokens <N>` (default `1024`), `--temp <F32>` (default `0.0`), `--reasoning-effort <low|high|max|none>` (default `low`), `--hide-thinking`, `--stats`.
- **`mist chat`:** `--system <TEXT>`, `-n, --max-tokens <N>`, `--temp <F32>`, `--reasoning-effort <low|high|max|none>`, `--hide-thinking`, `--stats`.

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HF_HUB_CACHE` / `HF_HOME` | `~/.cache/huggingface/hub` | Hugging Face cache location searched during checkpoint auto-detection |
| `MIST_KV_RAM_BUDGET` | `auto` | Tier-1 RAM cap for DSA `K+V` pages before NVMe spill (e.g. `4G`, `8G`, or `unlimited`) |
| `MIST_PREFIX_CACHE_MAX_GB` | `64` | Maximum disk quota (GiB) for `HiState v3` prefix cache before mtime-LRU eviction |
| `MIST_IDLE_RELEASE_SECS` | `600` | Seconds of server idleness before releasing reclaimable caches back to macOS (`0` disables) |
| `MIST_PREFILL_CHUNK` | `auto` | Override prefill chunk size (default up to `8192` on Metal, `256` on CPU) |
| `MIST_FULL_EMBEDDINGS` | Unset | Keep full uncompressed BF16 token embedding table in RAM instead of tiered hot embeddings |
| `MIST_METAL_BUF_CACHE_MB` | `auto` | Cap for recycled Metal scratch buffers (MiB) |
| `MIST_MEM_LOG` | Unset | Print detailed memory reservation & pressure watchdog logs to stderr when set |
| `MIST_MEM_GUARD_MS` | `500` | Polling interval (ms) for background macOS memory-pressure watchdog |

---

## Project Layout

| Path | Responsibility |
| :--- | :--- |
| `src/engine/` | Thread-safe engine handle, worker lifecycle, prefill/decode loop (`generate.rs`) |
| `src/model/` | NemoChonk weights, loader, CPU forward, batched kernels and Metal decode/verify/prefill |
| `src/state/` | Per-sequence KV/GDP state, split-tiered Metal KV slabs, snapshots and `HiState v3` prefix cache |
| `src/weights/` | BF16/MXFP4 matrix views, scales, memory plan, safetensors indexing and 1-blob expert store |
| `src/memory/` | Central RAM accounting, reservations, pressure watchdog and fallible allocation helpers |
| `src/kernels/` | Scalar, NEON and AMX math/matrix kernels plus screened LM head |
| `src/mtp/` | Native MTP-3 expert cache, CPU draft path and Metal draft/prefill path |
| `src/server/` | Axum router, OpenAI schemas, handlers, SSE streaming, graceful Ctrl+C shutdown and logging |
| `src/vision/` | Pixtral preprocessing, image decoding, token grid and Metal/CPU ViT encoder |
| `src/tokenizer/` | Tekken v15 BPE tokenizer, parallel pretokenizer, UTF-8 stream decoder and prompt formatting |
| `src/metal/` | Rust wrapper for Metal buffers, FFI declarations and scratch-buffer pool |
| `csrc/mist_apple.m` | macOS QoS, 16 KiB RAM/pressure probes, AMX GEMM wrappers and ImageIO decoding |
| `csrc/mist_metal.m` | Objective-C Metal 3 engine: pipelines, command buffers, residency sets and kernel encoders |
| `csrc/mist_shaders.metal` | Metal Shading Language kernel source (embedded at build time) |
| `install.sh` | Zero-dependency `curl \| sh` installer for Apple Silicon macOS |

---

## Development & Releases

```bash
# Run the full unit and integration test suite (58 tests)
cargo test --release

# Lint with zero warnings allowed
cargo clippy --release --all-targets -- -D warnings

# Syntax-check the installer
sh -n install.sh
```

Tagging a release (e.g. `git tag v0.1.0 && git push origin v0.1.0`) triggers `.github/workflows/release.yml` on an Apple Silicon runner to run all tests, compile `aarch64-apple-darwin`, package `mist-<tag>-aarch64-apple-darwin.tar.gz` + `.sha256`, and publish a GitHub Release consumed automatically by `install.sh`.

---

## License

MIT — see [LICENSE](LICENSE).
