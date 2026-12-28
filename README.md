# mist

[![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-black?logo=apple)](https://github.com/haseebeqx/mist)
[![Metal](https://img.shields.io/badge/GPU-Direct%20Metal%203%20%7C%204-blue)](https://github.com/haseebeqx/mist)
[![Rust](https://img.shields.io/badge/built%20with-Rust-orange?logo=rust)](https://www.rust-lang.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-support-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/haseeb)

Strictly lossless **Rust + Direct Metal 3** local inference engine and OpenAI- & Anthropic-compatible HTTP server for official unmodified MXFP4 Mistral models (**`mistralai/NemoChonk-Nano-95B-A7B-Preview`** and **`mistralai/NemoChonk-Flash-422B-A24B-Preview`**) on Apple Silicon.

`mist` ships as a single self-contained ~5.3 MiB native binary with embedded Metal Shading Language (MSL) kernels, zero Python/runtime dependencies, zero weight conversion, and full **1,048,576-token (1M)** context support on 32–128+ GiB Macs.

> If you find `mist` useful and want to support the project, you can [buy me a coffee](https://buymeacoffee.com/haseeb).

---

## Key Capabilities

- **Zero-Conversion Lossless Execution:** Loads official `params.json`, `tekken.json`, and BF16 + MXFP4 `safetensors` directly with strict IEEE-754 GPU math (`fastMathEnabled = NO`) and pure F32 Metal KV caches by default (with optional `--kv-bf16` for 2× deeper in-RAM KV).
- **Direct Metal 3 GPU Stack (with Experimental Metal 4 on M5):** `MTLResidencySet`, compile-time `MTLFunctionConstantValues` head specialization (`FC_GDP_HEADS`, `FC_DSA_Q_HEADS`, `FC_DSA_IDX_HEADS` — zero runtime overhead across Nano-95B `24/16/4` and Flash-422B `40/32/8`), Steel-style `64×64` BF16 & `32×64` MXFP4 GEMM tiling, single-launch pointer-table indirect MoE gather, on-GPU Metal Gated DeltaProduct (GDP) prefill, 100% on-GPU MoE gather & deterministic $O(K)$ gather-accumulate, register-shared multi-token Lightning Indexer, single-dispatch batched GPU exact radix Top-K, Split-Tiered Super-Slab PagedAttention KV (`256`-token pages) with Split-K batched FlashDecoding for MTP verify, fused FlashSampling LM-head, and experimental `MTL4` dispatch on Apple M5 / macOS 26+.
- **Automatic RAM + NVMe MoE Streaming:** Live 16 KiB compressor-aware auto-headroom calibrated to `MTLDevice.recommendedMaxWorkingSetSize`, regime-driven expert I/O (1-blob APFS-aligned expert cache `~/.cache/mist/experts_<fp>.blob` for `< 8 MiB` experts like Nano-95B; direct 4-pread-shards for `>= 8 MiB` experts like Flash-422B to saturate NVMe without duplicating `200+ GiB` on disk), pre-mixer exact shortcut routing with adaptive Wave-256 mixer/NVMe overlap, lossless speculative next-layer router lookahead prefetching (`MIST_NO_LOOKAHEAD=1` to disable), fair per-layer hot-expert retention, zero-alloc UMA slab recycling, `F_NOCACHE` pread, and a live macOS memory-pressure watchdog.
- **Up to 1M Context Window (`NoPE`):** Keeps all $O(1)$-state GDP layers (`30.2 MiB` on Nano-95B / `62.9 MiB` on Flash-422B) and compact Lightning Indexer keys (`idx_k`, F32) in unified memory while tiering cold DSA `K+V` pages to APFS NVMe (`MIST_KV_RAM_BUDGET`).
- **Native MTP-3 Speculative Decoding:** Supports both shortcut-MoE MTP-3 (Nano-95B) and post-attention MTP-3 (Flash-422B) with `FR-Spec` Top-32K draft head, per-step confidence-gated `Bayes-SVIP` (`L-Exact` deterministic greedy and `L-Dist` exact residual rejection sampling), optional bounded MTP expert LRU (`MIST_MTP_EXPERT_BUDGET`), and automatic Deep-NVMe-Streaming disable when `<15%` expert residency makes RAM better spent on the main expert cache (override via `MIST_FORCE_MTP=1`).
- **BLAKE3 Paged Radix Prefix Cache (`HiState v3`):** Automatic exact and branching partial-prefix reuse across turns and HTTP requests with bit-exact `SplitZip` F32 KV compression and bounded LRU disk quota.
- **Multimodal Vision & Structured I/O:** On-demand Pixtral ViT vision tower (`3.11 GiB`, loaded on demand and freed immediately after image encoding so zero RAM is taken from MoE experts), native tool calling (`tools`/`tool_calls`), `reasoning_content` & `reasoning_effort`, JSON Schema (`response_format`), and Fill-In-The-Middle (FIM).
- **Pure CPU Fallback:** `--cpu` runs on Apple Silicon P-cores (`SpinPool` NEON + Apple AMX) when GPU execution is not desired.

---

## Requirements

| Requirement | Minimum | Recommended |
| :--- | :--- | :--- |
| **Hardware** | Apple Silicon Mac (`arm64` — M1/M2/M3/M4; M5 experimental/unverified) | M1/M2/M3/M4 Max or Ultra |
| **Unified Memory** | **32 GiB** (Nano-95B, 1M ctx) / **64 GiB** (Flash-422B, Deep-NVMe streaming) | **64–128 GiB** (Nano-95B) / **128–256+ GiB** (Flash-422B) |
| **OS** | macOS on Apple Silicon (Metal 3+) | macOS 15+ |
| **Disk Space (APFS SSD)** | ~110 GiB (Nano-95B) / ~260 GiB (Flash-422B, no 1-blob duplication) | ~150 GiB (Nano-95B) / ~300 GiB (Flash-422B) |
| **Build Tools** *(source builds only)* | Xcode Command Line Tools (`xcode-select --install`) + Rust stable | — |

### Supported Official MXFP4 Mistral Models

| Model | Total / Active | Checkpoint | Architecture (`GDP` / `DSA` / `MoE`) | Expert Size | Default Storage & MTP on 64 GiB |
| :--- | :---: | :---: | :--- | :---: | :--- |
| **`mistralai/NemoChonk-Nano-95B-A7B-Preview`** | 95B / 7B | `58.9 GiB` (4 shards) | 40 blocks: `32 GDP×24h`, `8 DSA×16Q/4idx`, `28 MoE×512`, `4 Dense` | `3.19 MiB` | 1-blob APFS (`46.2 GiB`) + `MTP-3+Bayes-SVIP` |
| **`mistralai/NemoChonk-Flash-422B-A24B-Preview`** | 422B / 24B | `240.5 GiB` (13 shards) | 52 blocks: `40 GDP×40h`, `12 DSA×32Q/8idx`, `36 MoE×512`, `4 Dense` | `11.16 MiB` | Direct `4-pread-shards` (no 206 GiB copy) + auto `mtp=off` *(auto ON on 128+ GiB)* |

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
MIST_VERSION=v0.2.0 curl -fsSL https://raw.githubusercontent.com/haseebeqx/mist/main/install.sh | sh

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

## Downloading a Model

`mist` loads official unmodified MXFP4 Mistral checkpoints directly without GGUF/MLX conversion. Download either model using the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
# NemoChonk-Nano-95B-A7B-Preview (~60 GiB across 4 safetensors shards)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview

# NemoChonk-Flash-422B-A24B-Preview (~241 GiB across 13 safetensors shards)
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview
```

`mist` automatically discovers cached checkpoints under `HF_HUB_CACHE`, `HF_HOME/hub`, and `~/.cache/huggingface/hub` (preferring Nano-95B if both are installed, falling back to Flash-422B). Pass `--model /path/to/snapshot` to select a specific checkpoint.

> **First-run note:** For Nano-95B (`3.19 MiB`/expert), `mist` builds a one-time 16 KiB APFS-aligned expert blob at `~/.cache/mist/experts_<fingerprint>.blob` (`46.2 GiB`) so subsequent startups take **< 1 second**. For Flash-422B (`11.16 MiB`/expert), `mist` automatically streams directly from the official safetensors shards (`4-pread-shards`), saturating Apple Silicon NVMe without duplicating `206 GiB` on disk (`MIST_FORCE_BLOB=1` overrides).

---

## Usage

### 1. OpenAI- & Anthropic-Compatible HTTP Server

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
| `POST /v1/chat/completions` | OpenAI streaming SSE & non-streaming JSON chat: `reasoning_effort` (`low`/`high`/`max`/`none`), `reasoning_content`, `tools`/`tool_calls`, `response_format` (`json_schema` / `json_object`), multimodal `image_url` (base64 data URI), `stream_options.include_usage`, `temperature`, `top_p`, `min_p`, `top_k`, `seed`, `stop` |
| `POST /v1/completions` | Raw text completions and Fill-In-The-Middle (FIM) via `suffix` |
| `POST /v1/messages` | Anthropic Messages API (streaming SSE & non-streaming JSON): `system` (string or text blocks), extended `thinking` (`enabled`/`adaptive`/`disabled`), `output_config` (`effort`, `format.json_schema`), `tools`/`tool_choice`/`tool_use`/`tool_result`, multimodal base64 `image` blocks, `stop_sequences`, and prefix-cache `cache_read_input_tokens` |
| `POST /v1/messages/count_tokens` | Anthropic exact prompt token counting (`{"input_tokens": N}`) |

**Anthropic Messages API & Claude Code:**

```bash
# Direct Anthropic Messages API request
curl -N http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "mistralai/NemoChonk-Nano-95B-A7B-Preview",
    "max_tokens": 512,
    "messages": [{"role": "user", "content": "Write a concise Rust binary search."}],
    "stream": true
  }'

# Point Claude Code at local mist
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=mist \
  claude --model mistralai/NemoChonk-Nano-95B-A7B-Preview
```

**Mistral Vibe CLI:**

[Mistral Vibe](https://github.com/mistralai/mistral-vibe) can use `mist` as a local OpenAI-compatible provider (no API key required). First install Vibe and start the `mist` server:

```bash
curl -LsSf https://mistral.ai/vibe/install.sh | bash

# In another terminal (add --model "$FLASH_MODEL" for Flash-422B)
mist serve
```

Add a provider and model preset to `~/.vibe/config.toml` (or `.vibe/config.toml` for a single project). Keep `active_model` above the first `[[...]]` table:

```toml
active_model = "mist-nano"
agent_max_output_tokens = 8192

[[providers]]
name = "mist"
api_base = "http://127.0.0.1:8080/v1"
api_style = "openai"
backend = "generic"

# Use whatever model ID mist serves; keep `temperature` low for coding.
[[models]]
name = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
provider = "mist"
alias = "mist-nano"
display_name = "NemoChonk Nano 95B (mist)"
temperature = 0.2
max_context_length = 1048576
max_output_tokens = 8192
thinking = "low"
thinking_levels = ["off", "low", "high", "max"]
supports_images = true

# Optional: switch to Flash-422B inside Vibe with /model
[[models]]
name = "mistralai/NemoChonk-Flash-422B-A24B-Preview"
provider = "mist"
alias = "mist-flash"
display_name = "NemoChonk Flash 422B (mist)"
temperature = 0.2
max_context_length = 1048576
max_output_tokens = 8192
thinking = "low"
thinking_levels = ["off", "low", "high", "max"]
supports_images = true
```

Start Vibe from your project directory:

```bash
vibe
```

Inside Vibe, use `/model` to switch between `mist-nano` and `mist-flash`, `/thinking` to choose `off`, `low`, `high`, or `max` reasoning effort, and `@path/to/image.png` to attach images. If `mist serve` uses a different host or port, update `api_base` to match.

To keep Vibe fully offline with a local `mist` model, add these keys above the first table as well:

```toml
enable_telemetry = false
enable_update_checks = false
```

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

### 4. Context-Frontier Benchmarking (`mist bench`)

Measure instantaneous prefill (`[d, d + pp)`) and decode (`tg` tokens at `d + pp`) across context frontiers using a single monotonic KV/GDP state (with sub-2ms O(1) GDP rollbacks after each decode probe) — ideal for community Apple Silicon M1–M5 regression tracking:

```bash
# Default sweep: frontiers 0, 2K, 4K, 8K, 16K, 32K (pp=1024, tg=64)
mist bench

# Save a baseline JSON report and emit paste-ready GitHub Markdown
mist bench --format markdown --json-out m1max-baseline.json

# Compare a new build against a saved baseline (prints per-frontier % deltas)
mist bench --compare m1max-baseline.json

# Long-context sweep across KV RAM/NVMe tiers with BF16 KV & custom probe sizes
mist bench --kv-bf16 --frontiers 0,2k,8k,32k,64k,128k --pp 2048 --tg 128

# Cold-start sweep (disable warmup) or multi-rep decode median
mist bench --warmup 0 --reps 3

# Full-context 1M sweep across the entire power-of-two ladder (0, 2K, 4K, ..., 512K, ~1M)
mist bench --1m
mist bench --1m --kv-bf16 --json-out m1max-1m.json
```

### 5. Running Flash-422B

If Flash-422B is the only downloaded model, `mist serve`, `mist run`, and `mist chat` pick it up automatically. If Nano-95B is also cached, pass `--model` with the Flash-422B snapshot directory:

```bash
FLASH_MODEL=$(ls -d ~/.cache/huggingface/hub/models--mistralai--NemoChonk-Flash-422B-A24B-Preview/snapshots/* | head -n 1)

mist serve --model "$FLASH_MODEL"
mist run --model "$FLASH_MODEL" "Explain Apple Silicon unified memory in 3 bullets."
mist chat --model "$FLASH_MODEL"
```

On 64 GiB Macs, MTP-3 is auto-disabled to maximize expert cache (override with `MIST_FORCE_MTP=1 MIST_MTP_EXPERT_BUDGET=1G`); on 128+ GiB Macs, MTP-3 is enabled automatically.

---

## Performance on Apple M1 Max (64 GiB)

All measurements below were recorded directly with the production `mist 0.2.0` release binary (`5.3 MiB`) running unmodified `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95B total / 7B active MXFP4+BF16, 28 MoE layers × 512 experts = 14,336 routed experts) with default settings (`--headroom auto`, F32 `L-Exact` KV cache, MTP-3 + Bayes-SVIP enabled).

### Testbed

| Property | Measured Device |
| :--- | :--- |
| **Machine** | MacBook Pro 16-inch (`MacBookPro18,2`) |
| **SoC** | Apple M1 Max — 10-core CPU (8P + 2E), 32-core GPU |
| **Memory** | 64 GiB Unified Memory (~400 GB/s peak DRAM bandwidth) |
| **Storage** | Internal Apple APFS NVMe SSD |
| **OS / Metal** | macOS 27.3 · Direct Metal 3 engine (`fastMathEnabled = NO`) |
| **Startup & Placement** | **`0.66 s`** load · `8.07 GiB` trunk · `36.88 GiB` MoE experts (**`11,847 / 14,336` = `82.6%` in RAM**) · `17.2 GiB` auto-headroom · **`1,048,576` max context** |

### Short-Context Throughput & Backends

| Workload | Backend / Sampling | Prompt → Output | TTFT | Decode Speed | MTP-3 Accept | Expert RAM Hit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Warm Coding (Sampled)** | Metal 3 · `temp=0.6`, `top_p=0.95` (`Bayes-SVIP L-Dist`) | 37 → 256 tok | **0.44 s** | **26.3 tok/s** | 65% | 99.9% |
| **Warm Coding (Greedy, Server)** | Metal 3 · `temp=0.0` (`L-Exact`) | 35 → 256 tok | **0.51–0.59 s** | **24.8–25.4 tok/s** | 60–62% | 99.4–99.9% |
| **Cold Coding (First Request)** | Metal 3 · `temp=0.0` (cold expert cache) | 29–35 → 256 tok | 2.21–2.41 s | **22.6–25.0 tok/s** | 62–87% | 95.1–95.3% |
| **Warm Technical Prose** | Metal 3 · `temp=0.0` (`L-Exact`) | 36 → 256 tok | **0.57 s** | **23.8 tok/s** | 54% | 99.6% |
| **Multimodal Vision (`384×384` PNG)** | Metal 3 · Pixtral ViT (`196` img tok, freed post-encode) | 224 → 96 tok | 3.37 s *(+0.46 s tower load, 1.76 s ViT)* | **22.1 tok/s** | 69% | 83.2% |
| **Pure CPU Fallback (`--cpu`)** | 8P `SpinPool` NEON + Apple AMX (MTP off) | 29 → 256 tok | 2.81 s | **6.9 tok/s** | — | 95.7% |

### Context-Length Scaling & KV Precision

Because 32 of 40 layers are $O(1)$-state Gated DeltaProduct linear mixers (`30.2 MiB` total at any context length) and only 8 layers use DeepSeek Sparse Attention (`topk = 2,048`) with Split-K batched FlashDecoding and a register-shared Lightning Indexer, decode throughput stays nearly flat across long contexts while maintaining **100% exact retrieval** and **>325–354 tok/s cold prefill**:

| Prompt Length | KV Mode | Prefill Speed | TTFT | Decode Speed | MTP-3 Accept | Expert RAM Hit | Needle Recall |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **35 tok** *(warm server)* | F32 (`L-Exact`) | 75.7 tok/s | 0.51 s | **25.4 tok/s** | 62% | 99.9% | — |
| **3,539 tok** (~3.5K, cold code) | F32 (`L-Exact`) | **325.7 tok/s** | **10.9 s** | **23.5 tok/s** | 56% | 87.2% | Exact |
| **13,740 tok** (~14K, cold code) | F32 (`L-Exact`) | **354.2 tok/s** | **38.8 s** | **22.6–23.1 tok/s** | 52–56% | 80.3–85.9% | Exact |
| **29,566 tok** (~30K) | F32 (`L-Exact`) | **342.6 tok/s** | 86.3 s | **23.4 tok/s** | 79% | 87.1% | Exact |
| **29,572 tok** (~30K) | `--kv-bf16` *(cold server)* | **332.8 tok/s** | 88.9 s | **20.8 tok/s** | 73% | 77.5% | Exact |

*`--kv-bf16` halves `K+V` storage (`256 KiB` vs `512 KiB` per 256-token page) while keeping Lightning Indexer `idx_k` strictly F32, doubling in-RAM KV depth before NVMe spill on 32–64 GiB Macs.*

### `HiState v3` Radix Prefix Cache Impact

Reusing a shared 3,072-token code prefix across HTTP server requests (`3,549` total prompt tokens, `86.6%` prefix hit, `256` generated tokens):

| Request | Cached Tokens | TTFT | Speedup | Decode Speed | Total Time | Expert RAM Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cold Prefix** | `0 / 3,547` | 11.71 s | 1.0× | 23.5 tok/s | 22.55 s | 87.2% |
| **Warm `HiState v3` Hit** | **`3,072 / 3,549`** | **2.12 s** | **5.5× faster TTFT** | **23.9 tok/s** | **12.81 s** | **99.5%** |

### `NemoChonk-Flash-422B-A24B-Preview` on M1 Max (64 GiB)

`mist` runs the full unmodified `240.5 GiB` 422B-A24B checkpoint directly on a 64 GiB M1 Max (`27.93 GiB` trunk + `18.68 GiB` MoE expert cache = `9.3%` of `18,432` routed experts, direct `4-pread-shards`, zero 206 GiB blob copy) with **0% regression** on Nano-95B (`20.99 tok/s` `DEC-128`, `278.3 tok/s` `PF-4.65K`, `L-Exact`):

| Workload / Mode | Config | Throughput | MTP-3 Accept | Expert RAM Hit | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Default Decode (`DEC-128`)** | Metal 3 · `temp=0.0` · auto `mtp=off` | **2.31–3.29 tok/s** | — | 93.4% | `3.29 tok/s` cool SSD; `2.31 tok/s` sustained warm SSD |
| **Forced MTP-3 (`DEC-32`)** | `MIST_FORCE_MTP=1 MIST_MTP_EXPERT_BUDGET=1G` | **1.94–3.17 tok/s** | **84.7–100%** | 76.1–89.0% | Post-attention MTP-3 (`L-Exact`); auto-enabled on 128–256+ GiB Macs |
| **Long Prefill (`PF-3K`, `3,008 tok`)** | Metal 3 · Multi-TG `32Q` DSA · `4-pread-shards` | **45.61 tok/s** | — | — | Sustains **`5.25 GiB/s`** direct NVMe (~96% M1 Max SSD peak) |

### Apple Silicon Memory Tier Scaling

`mist` auto-calibrates headroom and split-tiered KV budgets (`idx_k` always in UMA RAM, cold `K+V` pages spilled to APFS NVMe on 32–64 GiB Macs) so the full **1,048,576-token** context window works across all Apple Silicon RAM tiers:

| Unified Memory | Default `K+V` RAM Tier (`auto`) | In-RAM KV Depth (F32 / `--kv-bf16`) | Resident MoE Experts (Nano-95B, Short Context) | Max Context |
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
- **`mist bench`:** `--frontiers <LIST>` (default `0,2k,4k,8k,16k,32k`, supports `K`/`M` binary suffixes), `--1m` / `--full-context` (sweeps the full power-of-two ladder `0, 2K, 4K, ..., 512K, ~1M` up to `max_context`), `--pp <N>` (default `1024`), `--tg <N>` (default `64`), `--warmup <N>` (default `512`, `0` = cold), `--reps <N>` (default `1`), `--temp <F32>` (default `0.0`), `--seed <U64>` (default `42`), `--prompt-file <PATH>`, `--format <table|markdown|json>` (default `table`), `--json-out <PATH>`, `--compare <BASELINE.json>`.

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
| `MIST_FORCE_MTP` / `MIST_NO_MTP` | `auto` | Force MTP-3 speculative decoding on (`MIST_FORCE_MTP=1`) or off (`MIST_NO_MTP=1`), overriding the `<15%` residency Deep-NVMe auto-policy |
| `MIST_MTP_EXPERT_BUDGET` | Unset (all 512) | Cap resident MTP routed experts with an LRU budget (e.g. `1G`, `2G`), useful when forcing MTP-3 on 64 GiB Flash-422B |
| `MIST_FORCE_BLOB` | Unset | Force building the 1-blob APFS expert cache even for `>= 8 MiB` experts (such as Flash-422B) |
| `MIST_NO_LOOKAHEAD` | Unset | Disable speculative next-layer router lookahead prefetching during prefill (`100%` lossless cache warming) |
| `MIST_MEM_LOG` | Unset | Print detailed memory reservation & pressure watchdog logs to stderr when set |
| `MIST_MEM_GUARD_MS` | `500` | Polling interval (ms) for background macOS memory-pressure watchdog |

---

## Project Layout

| Path | Responsibility |
| :--- | :--- |
| `src/bench/` | Context-frontier benchmark types, hardware fingerprint, deterministic corpus, and table/Markdown/JSON/diff formatters |
| `src/engine/` | Thread-safe engine handle, worker lifecycle, prefill/decode loop (`generate.rs`), and frontier bench runner (`bench.rs`) |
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
# Run the full unit and integration test suite (60 tests)
cargo test --release

# Lint with zero warnings allowed
cargo clippy --release --all-targets -- -D warnings

# Syntax-check the installer
sh -n install.sh
```

Tagging a release (e.g. `git tag v0.2.0 && git push origin v0.2.0`) triggers `.github/workflows/release.yml` on an Apple Silicon runner to run all tests, compile `aarch64-apple-darwin` (targeting macOS 13+ with weak-linked macOS 15/26 Metal APIs), package `mist-<tag>-aarch64-apple-darwin.tar.gz` + `.sha256`, and publish a GitHub Release consumed automatically by `install.sh`. See [CHANGELOG.md](CHANGELOG.md) for release history.

---

## License

MIT — see [LICENSE](LICENSE).
