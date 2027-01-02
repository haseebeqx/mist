# mist

[![Platform](https://img.shields.io/badge/platform-macOS%20Apple%20Silicon-black?logo=apple)](https://github.com/haseebeqx/mist)
[![Release](https://img.shields.io/github/v/release/haseebeqx/mist?color=success)](https://github.com/haseebeqx/mist/releases)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-support-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/haseeb)

![mist: Run official Mistral 5. Bit-Exact on Your Mac.](docs/assets/mist-banner.png)

`mist` runs Mistral's official Mistral 5 checkpoints locally on Apple Silicon. It is a Rust + Direct Metal 3/4 inference engine with an OpenAI- and Anthropic-compatible HTTP server, shipped as one ~9.7 MiB native binary with no Python or runtime dependencies.

It supports two models:

- **Mistral 5 Nano:** `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95B total, 7B active)
- **Mistral 5 Flash:** `mistralai/NemoChonk-Flash-422B-A24B-Preview` (422B total, 24B active)

Both load the official BF16 + MXFP4 `safetensors` directly with no conversion and no re-quantization, keeping output bit-exact and deterministic across single-session decode, MTP-3 verification, and concurrent multi-session batching with up to 1,048,576 tokens (1M) of context. NemoChonk GGUF checkpoints that preserve native `MXFP4` routed experts (single or sharded, such as `MXFP4_MOE` or Unsloth `UD-Q4_K_XL`/`UD-Q8_K_XL`) are also supported directly without re-quantizing experts.

## Quick start

```bash
# 1. Install the prebuilt binary (SHA-256 verified; falls back to cargo)
curl -fsSL https://raw.githubusercontent.com/haseebeqx/mist/main/install.sh | sh

# 2. Download the official Mistral 5 Nano checkpoint (~60 GiB)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview

# 3. Serve it locally (OpenAI + Anthropic compatible APIs)
mist serve

# 4. Configure your coding tool once (pi, vibe, opencode, codex, hermes, openclaw, claude)
mist setup pi

# Or point Claude Code directly at mist via environment variables
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=mist \
  claude --model mistralai/NemoChonk-Nano-95B-A7B-Preview
```

Other entry points:

- Configure coding tools (non-destructive, never launches tools): `mist setup` / `mist setup pi`
- One-shot CLI: `mist run --stats --reasoning-effort low "Write a thread-safe LRU cache in Rust."`
- Interactive REPL: `mist chat --stats`
- Native LoRA fine-tuning: `mist train --dataset train.jsonl --output-dir ./adapters/my-lora` *(see [docs/lora.md](docs/lora.md))*
- Benchmarks: `mist bench --format markdown --json-out mymac.json`

> If you find `mist` useful and want to support the project, you can [buy me a coffee](https://buymeacoffee.com/haseeb).

---

## Why mist?

- **The actual official checkpoint, bit-exact.** BF16 dense weights and MXFP4 experts are loaded straight from `params.json`, `tekken.json`, and `safetensors`. Strict IEEE-754 GPU math, F32 KV caches, deterministic radix Top-K with no atomics, and output-neutral `MTP-3 + SAM` keep single-session decode, MTP verification, and concurrent batching identical bit-for-bit. There's no quantization step and no conversion.
- **Runs official weights across 32–256+ GiB Macs.** Nano-95B starts at 32 GiB minimum (with NVMe expert streaming and NVMe KV tiering for 1M context) and 64 GiB is recommended. Flash-422B runs on a 64 GiB Mac by streaming experts directly from NVMe in 4-pread shards; expect 2.3–3.3 tok/s there (fine for batch or feasibility work, with 128–256+ GiB recommended for interactive speeds).
- **A complete local server in one ~9.7 MiB binary.** OpenAI Chat/Completions/Responses and Anthropic Messages APIs, SSE streaming, tools, extended thinking, token-level constrained JSON Schema & tool decoding, runtime LoRA/multi-LoRA adapters, FIM, multimodal vision, an optional encrypted BLAKE3 paged prefix cache, and concurrent sessions. No Python or other runtime dependencies.

## What's new in v0.7.0

- **Native Direct Metal 3/4 LoRA training (`mist train`):** Zero-dependency Unsloth-style PEFT LoRA fine-tuning directly on official unmodified MXFP4 Mistral 5 checkpoints (`NemoChonk-Nano-95B` and `NemoChonk-Flash-422B`) via lazily compiled `csrc/mist_shaders_train.metal` (zero inference startup overhead), strict IEEE-754 F32 zero-atomic backward passes, chunk-checkpointed GDP BPTT, Chunked Cut Cross-Entropy (`64 MiB` peak logit tile vs `4.0 GiB` full-sequence logits), fused GPU F32 AdamW, JSONL chat/completion/Alpaca/text dataset packing, Ctrl-C checkpoint/resume, and standard PEFT `adapter_model.safetensors` export directly loadable by `mist serve --lora` (see [docs/lora.md](docs/lora.md)).
- **Zero-copy CoW shared prefix KV & concurrent batched speculative verification (`mtp_batch`):** Concurrent sessions sharing a system prompt or document prefix now bind directly to shared immutable `256`-token Metal KV slabs (`MIST_NO_COW_KV=1` opt-out) with in-RAM `1,024`-token CoW radix checkpoints (`-48%` per-session state RAM, `4.4×` faster max TTFT, `2.45×` E2E tok/s at `B=4` on 64 GiB M1 Max), paired with concurrent batched greedy `MTP-3 + SAM` verification (`MIST_NO_BATCH_MTP=1` opt-out) preserving 100% bit-exact parity with `B == 1`, plus `mist bench --concurrency <N> --shared-prefix <TOKENS>`.
- **Stochastic `L-Dist`, grammar-aware, $O(1)$ 4-gram `SAM` drafter:** Upgraded `SamDrafter` to an $O(1)$ 4-gram index over a `16,384`-token window supporting penalized, logprobs, grammar-constrained, and exact `L-Dist` stochastic drafting (`temp <= 0.75`, adaptive acceptance gating, `MIST_NO_STOCHASTIC_SAM=1` opt-out), with fast-greedy `tool_choice: auto` parity protection and persistent solo `MTP-3` sync during interleaved concurrent prefill.
- **Bit-exact Metal 3/4 verify, LM-head, DSA indexer & Flash-422B GDP optimizations:** 4-row/SG `bfloat4` batched FlashSampling LM head (`2.30×` faster at `T=4`), shape-adaptive 4-row/SG batched BF16 verify GEMM, dedicated 12 KiB 4-head DSA Lightning Indexer (`+27.1%` on Nano-95B), and 40-head Flash-422B GDP recurrence tuning (`+9.3%`) — pushing 64 GiB M1 Max Nano-95B `0 → 32K` decode from `29.7 / 34.2 / 38.1` to **33.8–41.1 tok/s** *(med 37.5, `+9.6%`)* with identical greedy token digest `3166074dbf09f184`. See [CHANGELOG.md](CHANGELOG.md) for the full list.

**Got a Mac with the checkpoint?** Run `mist bench --format markdown --reps 3 --json-out mymac.json` and share the output through the [benchmark issue template](https://github.com/haseebeqx/mist/issues/new?template=benchmark.md) — see [BENCHMARKS.md](BENCHMARKS.md) for the live community ledger (including the first M5 Max 128 GiB run in [#2](https://github.com/haseebeqx/mist/issues/2)).

---

## Capabilities in depth

- **Lossless, zero-conversion execution.** Loads official `params.json`, `tekken.json`, and BF16 + MXFP4 `safetensors` directly, using strict IEEE-754 GPU math (`MTLMathModeSafe` and `MTLMathFloatingPointFunctionsPrecise` on macOS 15+, `fastMathEnabled = NO` on macOS 13–14), lossless F32 Metal KV caches, deterministic zero-atomic GPU radix Top-K, and bit-exact parity across single-session decode, MTP-3 verification, and continuous multi-session batching. One caveat: prefill uses F32 hardware `simdgroup_float8x8` MMA / Apple AMX, which can differ by a few ULPs from serial dot-product reduction order because of floating-point associativity.
- **Metal 3 GPU stack (experimental Metal 4 + M5 NAX).** `MTLResidencySet`; compile-time `MTLFunctionConstantValues` head specialization (`FC_GDP_HEADS`, `FC_DSA_Q_HEADS`, `FC_DSA_IDX_HEADS`, with zero runtime overhead across Nano-95B `24/16/4` and Flash-422B `40/32/8`); `64×64×16` (`8 KiB`, 4× occupancy) BF16 GEMM and 4-tier adaptive single-launch grouped MXFP4 prefill GEMMs (`64`/`32`/`16`/`8`-row tiles with branchless E2M1 bit-decode, plus Apple M5 / Apple10 `mpp::tensor_ops::matmul2d` Neural Accelerator `NAX` prefill kernels with lossless F32 accumulation and in-register `FC_HAS_RELU` fusion); 4-lane/block branchless MXFP4 decode/verify gather GEMVs; 128-thread parallel SIMD MoE router Top-K; full Mixer ‖ Shortcut-MoE concurrent overlap; Metal 3 UMA atomic sentinel spin-wait (`MIST_NO_SPIN=1` opt-out); zero-barrier 2-pass on-GPU Metal Gated DeltaProduct (GDP) prefill with concurrent `Q ‖ K ‖ V` Conv1D; strict-F32 `simdgroup_float8x8` Flash-MQA prefill attention; fully on-GPU MoE gather and deterministic $O(K)$ gather-accumulate; register-shared multi-token Lightning Indexer; single-dispatch batched GPU exact radix Top-K; Split-Tiered Super-Slab PagedAttention KV (`256`-token pages) with Split-K batched FlashDecoding for MTP verify; fused FlashSampling LM-head; and experimental `MTL4` dispatch on Apple M5 / macOS 26+.
- **Automatic RAM and NVMe MoE streaming.** Live 16 KiB compressor-aware auto-headroom calibrated to `MTLDevice.recommendedMaxWorkingSetSize`; regime-driven expert I/O (a 1-blob APFS-aligned expert cache at `~/.cache/mist/experts_<fp>.blob` for experts under 8 MiB like Nano-95B, or direct 4-pread-shards for 8 MiB+ experts like Flash-422B so it doesn't duplicate 200+ GiB on disk); exact shortcut routing before the mixer; adaptive Wave-256 mixer/NVMe overlap; lossless speculative next-layer router lookahead prefetching (`MIST_NO_LOOKAHEAD=1` disables it); fair per-layer hot-expert retention; zero-allocation UMA slab recycling; `F_NOCACHE` pread; and a live macOS memory-pressure watchdog.
- **1M context window (`NoPE`).** All $O(1)$-state GDP layers (`30.2 MiB` on Nano-95B, `62.9 MiB` on Flash-422B) and compact Lightning Indexer keys (`idx_k`, F32) stay in unified memory, while cold DSA `K+V` pages are tiered to APFS NVMe (`MIST_KV_RAM_BUDGET` controls the RAM cap).
- **Native MTP-3 + SAM speculative decoding (solo & concurrent `mtp_batch`).** Supports both shortcut-MoE MTP-3 (Nano-95B) and post-attention MTP-3 (Flash-422B), with an `FR-Spec` Top-32K draft head, per-step confidence-gated `Bayes-SVIP` (`L-Exact` for deterministic greedy and `L-Dist` for exact residual rejection sampling), and an $O(1)$ 4-gram-indexed (`16,384`-token window, `min_match >= 5` greedy / `>= 6` stochastic) output-neutral `SAM` exact suffix drafter (`MIST_NO_SAM=1` opt-out) ahead of MTP-3 across greedy, penalized, grammar-constrained, and stochastic `L-Dist` (`temp <= 0.75`, adaptive acceptance gating against MTP-3's baseline, `MIST_NO_STOCHASTIC_SAM=1` opt-out) decoding. Continuous multi-session batching (`B >= 2`) also runs unified batched greedy speculative verification (`mtp_batch`, default `B <= 2` / `T_total <= 4` to stay within a single BF16/FlashLM 4-token tile; `MIST_NO_BATCH_MTP=1` opt-out, `MIST_BATCH_MTP_MAX_SESSIONS`, `MIST_BATCH_MTP_MAX_DEPTH`) alongside zero-CPU-sync `GpuFullLayer` MoE dispatch and Mixer ‖ Shortcut-MoE overlap while maintaining bit-exact parity with `B == 1`. An optional bounded MTP expert LRU is available via `MIST_MTP_EXPERT_BUDGET`. Deep-NVMe streaming is disabled automatically when expert residency is below 15%, since RAM is better spent on the main expert cache (`MIST_FORCE_MTP=1` overrides).
- **BLAKE3 paged radix prefix cache (`HiState v3`) & Zero-Copy CoW Shared KV Pages.** Automatic model-fingerprinted exact and branching partial-prefix reuse across turns and HTTP requests, with **zero-copy Copy-on-Write (`CoW`) shared GPU KV pages** (`256`-token `SharedMetalDsaPages`, `MIST_NO_COW_KV=1` opt-out) and in-RAM `1,024`-token CoW radix checkpoints so concurrent sessions sharing a system prompt or document prefix reuse the exact same physical Metal KV slabs without duplicating memory or writing to SSD. Also includes bit-exact `SplitZip` F32 KV compression, optional **`XChaCha20-Poly1305` AEAD SSD encryption** (`--prefix-cache-encrypt` / `--prefix-cache-key` supporting ephemeral OS-CSPRNG keys with automatic shutdown cleanup, macOS Keychain, `file:<PATH>`, `env:<VAR>`, `hex:<64-HEX>`, and hardened passphrases, key-isolated filenames, `0600` permissions, and AAD file-swap protection), RAM-first `write-back` / `selective` SSD write policies, a rolling 24-hour SSD write budget (`--max-cache-disk-writes`), free-space-aware LRU disk quota (`--max-cache-disk`), 14-day TTL expiry, and live SSD write telemetry in `/health` and `--stats`.
- **Multimodal vision and structured I/O.** The Pixtral ViT vision tower (`3.11 GiB`) loads on demand and is freed right after image encoding, so it doesn't take RAM from MoE experts. Also supports native tool calling (`tools`/`tool_calls`), `reasoning_content` and `reasoning_effort`, token-level constrained decoding via pure-Rust `llguidance` (layered on top of `[MODEL_SETTINGS]` for `response_format`/`text.format`/`output_config.format` JSON Schema and Mistral 5 native `[TOOL_CALLS]`/`[ARGS]` schemas with bit-exact MTP-3 speculative rollback and zero overhead when inactive or during prose in `tool_choice: auto`), and Fill-In-The-Middle (FIM).
- **Runtime LoRA / multi-LoRA adapters (zero base-weight duplication).** Load PEFT/Mistral `safetensors` (`adapter_config.json` + `*.safetensors`, including `use_rslora`, `alpha_pattern`, `fan_in_fan_out`, and F32/BF16/F16) or GGUF LoRA (`*.gguf`) adapters on top of shared immutable 60–240 GiB base weights via `--lora [NAME=]PATH[@SCALE]` or hot-load/unload over HTTP (`/v1/load_lora_adapter`, `/v1/unload_lora_adapter`, `/v1/loras`). Supports all BF16 trunk projections (GDP, DSA, Dense FFN, MoE gate/latent/shared), embeddings, and LM head, with single-launch heterogeneous multi-LoRA continuous batching (`B >= 2`) bit-exact to single-session decode and adapter-scoped `HiState v3` prefix caching.
- **Optional GGUF support for MXFP4-expert NemoChonk checkpoints.** Accepts standalone or multi-shard `.gguf` files (`general.architecture = "nemochonk"`) and Hugging Face GGUF cache handles via a clean `WeightSource` backend enum—leaving `SafetensorsStore` and strict official checkpoint validation completely untouched. Routed MoE experts **must** be native `GGML_TYPE_MXFP4` and are de-interleaved bit-exactly (zero floating-point math, zero lossy re-quantization) into `mist`'s native MXFP4 pipeline; non-MXFP4 expert GGUFs are rejected upfront. Quantized trunk tensors (`Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, `IQ4_NL`/`IQ4_XS`, `F16`, `F32`) are expanded to BF16 at load time with a clear startup notice, and embedded Tekken vocabularies are read from GGUF metadata when no sibling `tekken.json` is present.

---

## Requirements

| Requirement | Minimum | Recommended |
| :--- | :--- | :--- |
| **Hardware** | Apple Silicon Mac (`arm64` — M1/M2/M3/M4; M5/Metal 4 experimental, first community M5 Max run in [#2](https://github.com/haseebeqx/mist/issues/2), [more reports wanted](https://github.com/haseebeqx/mist/issues/new?template=benchmark.md)) | M1/M2/M3/M4/M5 Max or Ultra |
| **Unified Memory** | **32 GiB** (Nano-95B, 1M ctx) / **64 GiB** (Flash-422B, Deep-NVMe streaming) | **64–128 GiB** (Nano-95B) / **128–256+ GiB** (Flash-422B) |
| **OS** | macOS 13+ on Apple Silicon (Metal 3+) | macOS 15+ |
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

1. Checks that you're on macOS on Apple Silicon (`arm64`, with a warning if running under Rosetta 2).
2. Downloads the latest prebuilt `aarch64-apple-darwin` release archive from GitHub Releases and verifies its SHA-256 checksum.
3. Falls back to building from source with `cargo` if there's no prebuilt release for the requested version yet.
4. Installs `mist` to `~/.local/bin/mist` and clears any macOS quarantine attribute.

**Installer options:**

```bash
# Install a specific release tag
MIST_VERSION=v0.7.0 curl -fsSL https://raw.githubusercontent.com/haseebeqx/mist/main/install.sh | sh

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

`mist` loads official unmodified MXFP4 Mistral checkpoints directly, so there's no conversion or re-quantization step. Download either model with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli):

```bash
# NemoChonk-Nano-95B-A7B-Preview (~60 GiB across 4 safetensors shards)
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview

# NemoChonk-Flash-422B-A24B-Preview (~241 GiB across 13 safetensors shards)
hf download mistralai/NemoChonk-Flash-422B-A24B-Preview
```

`mist` automatically discovers cached checkpoints under `HF_HUB_CACHE`, `HF_HOME/hub`, `XDG_CACHE_HOME/huggingface/hub`, and `~/.cache/huggingface/hub` (preferring Nano-95B if both are installed, otherwise falling back to Flash-422B). Pass `--model <org/model>` (optionally `org/model@revision`, resolved from the Hugging Face cache) or `--model /path/to/checkpoint` to select a specific model.

### Using MXFP4-Expert NemoChonk GGUFs (Optional)

If you have a NemoChonk GGUF whose routed experts are native `MXFP4` (single file or sharded `*-00001-of-0000N.gguf`, such as `MXFP4_MOE` or Unsloth `UD-Q4_K_XL` / `UD-Q8_K_XL`), pass its path or Hugging Face handle directly to `--model`:

```bash
# Single or sharded local GGUF file (reads config & Tekken vocab from GGUF metadata)
mist serve --model /path/to/NemoChonk-Nano-95B-UD-Q4_K_XL.gguf

# Hugging Face cached GGUF directory (when a single model / shard set is present)
mist run --model unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF "Hello!"
```

Only NemoChonk GGUFs with native `MXFP4` routed experts are accepted: other GGUF architectures and non-MXFP4 expert quantizations (such as `Q4_K_M` or `IQ2_XXS` experts) are rejected cleanly at startup rather than lossily re-quantized. Routed `MXFP4` experts unpack bit-exactly with zero overhead on the official path; if the GGUF's dense trunk tensors are quantized (e.g. `Q8_0` or `Q4_K`), they are expanded to `BF16` at load time and logged on startup.

Sidecar **vision** (`mmproj-*.gguf`, Pixtral) and **MTP-3** (`mtp-*.gguf` or `mtp/*.gguf` with native `MXFP4` routed experts) files placed beside the model or in the parent repo root (matching Unsloth's `UD-Q4_K_XL/` + root `mmproj-BF16.gguf` / `mtp/` layout) are discovered and loaded automatically, or can be overridden explicitly with `--mmproj <PATH>` and `--mtp-model <PATH>`. If either vision or MTP weights are missing, `mist` prints a red startup warning with the download command.

> **First run:** For Nano-95B (`3.19 MiB`/expert), `mist` builds a one-time 16 KiB APFS-aligned expert blob at `~/.cache/mist/experts_<fingerprint>.blob` (`46.2 GiB`) so later startups take under a second. For Flash-422B (`11.16 MiB`/expert), `mist` streams directly from the official safetensors shards (`4-pread-shards`), saturating Apple Silicon NVMe without duplicating `206 GiB` on disk (`MIST_FORCE_BLOB=1` overrides).

---

## Usage

### 1. OpenAI- & Anthropic-Compatible HTTP Server

```bash
mist serve
# Select a cached Hugging Face model handle or explicit checkpoint path:
mist serve --host 0.0.0.0 --port 8080 --model mistralai/NemoChonk-Flash-422B-A24B-Preview
mist serve --model /path/to/checkpoint
```

**Endpoints:**

| Method & Path | Description |
| :--- | :--- |
| `GET /health` | Liveness status, loaded model, backend, `max_context`, vision/MTP flags, active `loras`, `model_aliases`, and live memory/storage telemetry (unauthenticated) |
| `GET /v1/models` | OpenAI model list with `max_model_len` (includes loaded runtime LoRA adapters and configured `--model-alias` entries with `alias_for`) |
| `GET /v1/models/{id}` | Retrieve a single OpenAI model, LoRA adapter, or configured model alias object by ID (supports `<base>`, `<adapter>`, `<base>:<adapter>`, and aliases with unencoded `/` or `%2F`; returns 404 `model_not_found` for unknown IDs) |
| `GET /v1/loras` | List all loaded runtime LoRA adapters with rank, format, scale, module count, memory footprint, and content fingerprint |
| `POST /v1/load_lora_adapter` / `POST /v1/loras` | Hot-load a PEFT `safetensors` or GGUF LoRA adapter (`{"lora_name": "sql", "lora_path": "/path/to/adapter", "scale": 1.0}`) with zero base-weight duplication |
| `POST /v1/unload_lora_adapter` / `DELETE /v1/loras/{name}` | Hot-unload a LoRA adapter safely (in-flight requests finish cleanly and Metal memory releases automatically on drop) |
| `POST /v1/chat/completions` | OpenAI streaming SSE & non-streaming JSON chat: `reasoning_effort` (`low`/`medium`/`high`/`max`/`none`), `reasoning_content`, `tools`/`tool_calls`, `tool_choice` (`none`/`auto`/`required`/named function/`allowed_tools`), `response_format` (`json_schema` / `json_object`), multimodal `image_url` (base64 data URI), `logprobs`/`top_logprobs`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `stream_options.include_usage`, `temperature`, `top_p`, `min_p`, `top_k`, `seed`, `stop` |
| `POST /v1/completions` | Raw text completions and Fill-In-The-Middle (FIM) via `suffix`, plus `logprobs` (`0–5`) and `presence_penalty`/`frequency_penalty`/`repetition_penalty` |
| `POST /v1/responses` | OpenAI Responses API (streaming SSE & non-streaming JSON): string or item-array `input` (`message`, `function_call`, `function_call_output`, `reasoning`), `instructions`, `previous_response_id` (bounded in-memory store; `store: false` opts out), flattened function `tools` + `tool_choice`, `reasoning.effort`, `text.format` (`text`/`json_object`/`json_schema`), `top_logprobs`/`include: ["message.output_text.logprobs"]`, repetition penalties, and `metadata` |
| `GET /v1/responses/{id}` | Retrieve a stored OpenAI response by ID |
| `POST /v1/messages` | Anthropic Messages API (streaming SSE & non-streaming JSON): `system` (string or text blocks), extended `thinking` (`enabled`/`adaptive`/`disabled`), `output_config` (`effort`, `format.json_schema`), `tools`/`tool_choice`/`tool_use`/`tool_result`, multimodal base64 `image` blocks, `stop_sequences`, and prefix-cache `cache_read_input_tokens` |
| `POST /v1/messages/count_tokens` | Anthropic exact prompt token counting (`{"input_tokens": N}`) |
| `POST /v1/memory/release` | On-demand reclamation of evictable caches (expert LRU, MTP experts, prefix RAM, idle Metal scratch, and free macOS allocator pages), returning `freed_bytes` and `before`/`after` memory snapshots |

**Automatic Tool Setup (`mist setup`):**

`mist setup` writes `mist` provider and model entries directly into your coding tool's native configuration file so you can select `mist` regularly without manual editing. Unlike launcher wrappers, `mist setup` **never** spawns or opens external tools—it only merges or removes `mist`'s entries atomically while preserving your existing providers, settings, and comments.

| Tool | Command | Config File (default) | Notes |
| :--- | :--- | :--- | :--- |
| **Pi** | `mist setup pi` | `~/.pi/agent/models.json` *(or `$PI_CODING_AGENT_DIR`)* | Adds `providers.mist` (`openai-completions`, reasoning, vision, 1M context); pick via `/model` |
| **Mistral Vibe** | `mist setup vibe` | `~/.vibe/config.toml` *(or `$VIBE_HOME`)* | Merges `[[providers]]` & `[[models]]` (`mist-nano`, `mist-flash`), preserving TOML comments |
| **OpenCode** | `mist setup opencode` | `~/.config/opencode/opencode.json` | Adds `provider.mist` (`@ai-sdk/openai-compatible`); pick via `/models` |
| **Codex CLI** | `mist setup codex` | `~/.codex/config.toml` *(or `$CODEX_HOME`)* | Adds `[model_providers.mist]` (`wire_api = "responses"`) + `[profiles.mist]`; run `codex --profile mist` |
| **Hermes Agent** | `mist setup hermes` | `~/.hermes/config.yaml` *(or `$HERMES_HOME`)* | Merges `providers.mist` (and `model:` on new config or `--default`), preserving YAML comments |
| **OpenClaw** | `mist setup openclaw` | `~/.openclaw/openclaw.json` *(or `$OPENCLAW_STATE_DIR`)* | Adds `models.providers.mist` (`openai-completions`, 1M context) |
| **Claude Code** | `mist setup claude` | `~/.claude/settings.json` *(or `$CLAUDE_CONFIG_DIR`)* | Sets `env.ANTHROPIC_BASE_URL` (no `/v1`); pass `--config .claude/settings.local.json` for per-project setup |

```bash
# List all supported tools and their current status (or pick interactively in a TTY)
mist setup

# Add mist to Pi (and/or multiple tools at once)
mist setup pi
mist setup pi vibe opencode

# Preview changes without modifying disk
mist setup pi --dry-run

# Custom server URL, specific model(s) / aliases, or API key
mist setup pi --url http://127.0.0.1:9000 --model nano --model my-lora --api-key '$MIST_API_KEY'

# Also set mist as the default model (supported by vibe, opencode, codex, hermes, openclaw)
mist setup codex --default

# Cleanly remove mist's entries while preserving all other providers & settings
mist setup pi --remove
```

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

# Point Claude Code at local mist (or use --model-alias claude-sonnet-4-5 for clients that validate model names)
mist serve --model-alias claude-sonnet-4-5 --model-alias gpt-4o --cors-origin http://localhost:3000 --prefix-cache-encrypt

ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=mist \
  claude --model claude-sonnet-4-5
```

**Mistral Vibe CLI:**

[Mistral Vibe](https://github.com/mistralai/mistral-vibe) can use `mist` as a local OpenAI-compatible provider (no API key required). Install Vibe and start the `mist` server first:

```bash
curl -LsSf https://mistral.ai/vibe/install.sh | bash

# In another terminal (add --model mistralai/NemoChonk-Flash-422B-A24B-Preview for Flash-422B)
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

**Runtime LoRA / Multi-LoRA Adapters** *(see [docs/lora.md](docs/lora.md) for full training & serving guide)*:

```bash
# Preload adapters at startup (NAME= is optional and inferred from folder/file name; optional @SCALE)
mist serve --lora ./adapters/sql --lora coder=/path/to/coder.gguf@0.8

# Select an adapter per request via `model` (`"<adapter>"` or `"<base>:<adapter>"`) on any endpoint
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "sql", "messages": [{"role": "user", "content": "List top 5 orders by revenue."}]}'

# Hot-load and hot-unload adapters at runtime without reloading the 60–240 GiB base checkpoint
curl -s -X POST http://127.0.0.1:8080/v1/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "docs", "lora_path": "/path/to/docs-lora", "scale": 1.0}'

curl -s -X POST http://127.0.0.1:8080/v1/unload_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "docs"}'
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
#   /lora <NAME|base>
#   /reset
#   /quit
```

### 4. Context-Frontier Benchmarking (`mist bench`)

Measure instantaneous prefill (`[d, d + pp)`) and decode (`tg` tokens at `d + pp`) across context frontiers using a single monotonic KV/GDP state. Each decode probe rolls back the O(1) GDP state in under 2 ms, which makes this handy for tracking regressions across Apple Silicon M1–M5 chips.

Share your numbers via the [benchmark issue template](https://github.com/haseebeqx/mist/issues/new?template=benchmark.md).

```bash
# Default sweep: frontiers 0, 2K, 4K, 8K, 16K, 32K (pp=1024, tg=64)
mist bench

# Save a baseline JSON report and emit paste-ready GitHub Markdown
mist bench --format markdown --json-out m1max-baseline.json

# Compare a new build against a saved baseline (prints per-frontier % deltas)
mist bench --compare m1max-baseline.json

# Long-context sweep across KV RAM/NVMe tiers with custom probe sizes
mist bench --frontiers 0,2k,8k,32k,64k,128k --pp 2048 --tg 128

# Cold-start sweep (disable warmup) or multi-rep decode median
mist bench --warmup 0 --reps 3

# Full-context 1M sweep across the entire power-of-two ladder (0, 2K, 4K, ..., 512K, ~1M)
mist bench --1m
mist bench --1m --json-out m1max-1m.json
```

### 5. Running Flash-422B

If Flash-422B is the only downloaded model, `mist serve`, `mist run`, and `mist chat` pick it up automatically. If Nano-95B is also cached, pass its Hugging Face handle (or a full checkpoint directory path) to `--model`:

```bash
mist serve --model mistralai/NemoChonk-Flash-422B-A24B-Preview
mist run --model mistralai/NemoChonk-Flash-422B-A24B-Preview "Explain Apple Silicon unified memory in 3 bullets."
mist chat --model mistralai/NemoChonk-Flash-422B-A24B-Preview
```

On 64 GiB Macs, MTP-3 is disabled automatically to maximize expert cache (override with `MIST_FORCE_MTP=1 MIST_MTP_EXPERT_BUDGET=1G`). On 128+ GiB Macs it is enabled automatically.

---

## Performance & Community Benchmarks

All owner-measured M1 Max `0 → 32K` sweep figures below were recorded with `mist bench` (`v0.7.0`) running unmodified `mistralai/NemoChonk-Nano-95B-A7B-Preview` (95B total / 7B active MXFP4+BF16, 28 MoE layers × 512 experts = 14,336 routed experts) with default settings (`--headroom auto`, strict IEEE-754 F32 `L-Exact` KV cache, MTP-3 + Bayes-SVIP + SAM enabled).

See **[BENCHMARKS.md](BENCHMARKS.md)** for the full community hardware ledger and hardware gaps wanted (`0 → 32K`, `pp=1024`, `tg=64`, `warmup=512`, `reps=3`, official unmodified Nano-95B):

| Machine / SoC | Backend | Measured Version | Prefill (med / max) | Decode (med / max) | Provenance & Credit |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Apple M5 Max** (128 GiB, `Mac17,7`) | `metal4` (experimental) | `v0.4.2` | **694.5** / 746.8 tok/s | **60.9** / 63.4 tok/s | `community-submitted` · [@hokreb](https://github.com/hokreb) ([#2](https://github.com/haseebeqx/mist/issues/2)) |
| **Apple M1 Max** (64 GiB, `MacBookPro18,2`) | `metal3` | `v0.7.0` | **377.0** / 387.2 tok/s | **37.5** / 41.1 tok/s | `owner-measured` · [@haseebeqx](https://github.com/haseebeqx) |

*Note: The M5 Max submission above was measured on `v0.4.2`, prior to `v0.6.0`–`v0.7.0`'s Metal 3/4 decode/verify kernel upgrades, M5 NAX prefill kernels, and `SAM` drafter. Fresh `v0.7.0` M5 and high-RAM submissions are tracked in [BENCHMARKS.md](BENCHMARKS.md).*

### Like-for-like comparisons & weight classes

Raw `tok/s` numbers are only comparable when the checkpoint class, math precision, context depth, and speculative decoding settings match. Every benchmark reported in this README and [BENCHMARKS.md](BENCHMARKS.md) is measured directly on the **official unmodified checkpoint** via reproducible `mist bench` sweeps rather than mixing second-hand third-party numbers across different harnesses.

| Weight / Precision Class | Footprint (Nano-95B / Flash-422B) | What Changes | `mist` Support |
| :--- | :---: | :--- | :--- |
| **Official unmodified** (`BF16` dense trunk + `MXFP4` experts, `F32` KV) | `58.9 GiB` / `240.5 GiB` | Zero conversion, strict IEEE-754 math, bit-exact `L-Exact` / `L-Dist` parity | **Primary default** *(all numbers below & in [BENCHMARKS.md](BENCHMARKS.md))* |
| **MXFP4-expert GGUF** (quantized trunk + native `MXFP4` experts) | Varies by trunk quant (e.g. `UD-Q4_K_XL`, `UD-Q8_K_XL`) | Dense trunk quantized; `mist` expands trunk to `BF16` at load while keeping `MXFP4` experts bit-exact | Supported via `--model` *(not used in benchmark tables)* |
| **Quantized / pruned conversions** (e.g. 4-bit trunk MLX, quantized KV, compact/pruned packs) | Smaller RAM footprint, lower bytes/token | Higher raw `tok/s` on the same chip, but different weights and output distributions than the official checkpoint | Not supported *(outside `mist`'s lossless scope)* |

If you benchmark `mist` side-by-side against another engine on the same Mac, keep four variables aligned for a fair apples-to-apples test:

1. **Checkpoint & weight precision:** Compare official unmodified `BF16 + MXFP4` weights against official unmodified weights (shrinking the dense trunk to 4-bit or pruning channels substantially reduces memory bandwidth per token).
2. **Math & KV cache precision:** `mist` uses strict IEEE-754 GPU math (`MTLMathModeSafe` + `Precise`, no fast-math) and lossless `F32` KV caches.
3. **Prompt corpus & speculative decoding:** `mist` enables output-neutral `MTP-3 + SAM` by default (verifying bit-exact greedy token digests). Because `SAM` and `MTP-3` acceptance depend on prompt structure, use identical prompts, context depth, and temperature — and set `MIST_NO_SAM=1` (or `MIST_NO_MTP=1`) when isolating MTP-only or raw autoregressive throughput.
4. **Memory tier & expert residency:** Note whether routed experts are `100%` resident in unified memory (`96–128+ GiB` for Nano-95B) or partially streamed from NVMe (`82.6%` resident on 64 GiB Nano-95B; `9.3%` Deep-NVMe streaming on 64 GiB Flash-422B).

### Testbed

| Property | Measured Device |
| :--- | :--- |
| **Machine** | MacBook Pro 16-inch (`MacBookPro18,2`) |
| **SoC** | Apple M1 Max — 10-core CPU (8P + 2E), 32-core GPU |
| **Memory** | 64 GiB Unified Memory (~400 GB/s peak DRAM bandwidth) |
| **Storage** | Internal Apple APFS NVMe SSD |
| **OS / Metal** | macOS 27.3 (`26C62`) · Direct Metal 3 (`MTLMathModeSafe` + `Precise`) |
| **Measured Version** | `mist v0.7.0` (`dac5c27821`) |
| **Startup & Placement** | **`1.50 s`** load · `8.07 GiB` trunk · `36.88 GiB` MoE experts (**`11,847 / 14,336` = `82.6%` in RAM**) · `17.2 GiB` auto-headroom · **`1,048,576` max context** |

### Context-Length Scaling (`0 → 32K`, `mist bench --reps 3`)

Of the 40 layers, 32 are $O(1)$-state Gated DeltaProduct linear mixers (`30.2 MiB` total at any context length) and only 8 use DeepSeek Sparse Attention (`topk = 2,048`) with strict-F32 Flash-MQA prefill, Split-K batched FlashDecoding, and a register-shared Lightning Indexer. Measured on `mist v0.7.0` with `mist bench --format markdown --reps 3` (`pp=1024`, `tg=64`, `temp=0.0`, `warmup=512`, `digest=3166074dbf09f184`):

| Context | Instant Prefill | Instant Decode | ms/tok | MTP Acc | PF Hit | DC Hit | SSD (PF / DC) | State | Footprint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | **371.6 tok/s** | **36.7 tok/s** | 27.2 | 68.6% | 93.0% | 100.0% | 2.51 / 0.33 GiB | 80 MiB | 45.6 GiB |
| `2K` | **357.8 tok/s** | **33.8 tok/s** | 29.6 | 56.4% | 93.2% | 100.0% | 2.38 / 0.04 GiB | 125 MiB | 45.6 GiB |
| `4K` | **387.2 tok/s** | **40.6 tok/s** | 24.6 | 67.9% | 92.8% | 100.0% | 2.51 / 0.00 GiB | 215 MiB | 45.6 GiB |
| `8K` | **373.2 tok/s** | **41.1 tok/s** | 24.3 | 73.5% | 93.4% | 100.0% | 2.25 / 0.25 GiB | 395 MiB | 45.6 GiB |
| `16K` | **383.9 tok/s** | **38.3 tok/s** | 26.1 | 64.2% | 93.6% | 100.0% | 2.11 / 0.00 GiB | 755 MiB | 45.6 GiB |
| `32K` | **380.7 tok/s** | **35.0 tok/s** | 28.6 | 79.4% | 95.0% | 100.0% | 1.59 / 0.00 GiB | 1.09 GiB | 45.6 GiB |

*Summary: Prefill min/med/max **357.8 / 377.0 / 387.2 tok/s** (sustained **452.0 tok/s** during `16K → 32K` chunk fill) · Decode min/med/max **33.8 / 37.5 / 41.1 tok/s** (`+9.6%` median vs `v0.6.0`) · 100.0% decode expert RAM hit across every frontier.*

### Workload Breakdown & Feature Reference (`v0.2.0` M1 Max Baseline)

Historical workload-specific reference numbers from the original `v0.2.0` M1 Max 64 GiB suite (recorded prior to `v0.6.0`–`v0.7.0`'s Metal 3/4 kernel and `SAM` speedups) covering workloads outside `mist bench`: sampled `Bayes-SVIP L-Dist`, cold first-request latency, prose, Pixtral ViT vision, and `HiState v3` prefix-cache reuse:

| Workload | Backend / Sampling | Prompt → Output | TTFT | Decode Speed | MTP-3 Accept | Expert RAM Hit |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Warm Coding (Sampled)** | Metal 3 · `temp=0.6`, `top_p=0.95` (`Bayes-SVIP L-Dist`) | 37 → 256 tok | **0.44 s** | **26.3 tok/s** | 65% | 99.9% |
| **Warm Coding (Greedy, Server)** | Metal 3 · `temp=0.0` (`L-Exact`) | 35 → 256 tok | **0.51–0.59 s** | **24.8–25.4 tok/s** | 60–62% | 99.4–99.9% |
| **Cold Coding (First Request)** | Metal 3 · `temp=0.0` (cold expert cache) | 29–35 → 256 tok | 2.21–2.41 s | **22.6–25.0 tok/s** | 62–87% | 95.1–95.3% |
| **Warm Technical Prose** | Metal 3 · `temp=0.0` (`L-Exact`) | 36 → 256 tok | **0.57 s** | **23.8 tok/s** | 54% | 99.6% |
| **Multimodal Vision (`384×384` PNG)** | Metal 3 · Pixtral ViT (`196` img tok, freed post-encode) | 224 → 96 tok | 3.37 s *(+0.46 s tower load, 1.76 s ViT)* | **22.1 tok/s** | 69% | 83.2% |

### `HiState v3` Radix Prefix Cache Impact (`v0.2.0` Baseline)

Reusing a shared 3,072-token code prefix across HTTP server requests (`3,549` total prompt tokens, `86.6%` prefix hit, `256` generated tokens; measured on `mist v0.2.0`):

| Request | Cached Tokens | TTFT | Speedup | Decode Speed | Total Time | Expert RAM Hit |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Cold Prefix** | `0 / 3,547` | 11.71 s | 1.0× | 23.5 tok/s | 22.55 s | 87.2% |
| **Warm `HiState v3` Hit** | **`3,072 / 3,549`** | **2.12 s** | **5.5× faster TTFT** | **23.9 tok/s** | **12.81 s** | **99.5%** |

### `NemoChonk-Flash-422B-A24B-Preview` on M1 Max (64 GiB)

Measured on `mist v0.2.0`: on a 64 GiB M1 Max, `mist` runs the full unmodified `240.5 GiB` 422B-A24B checkpoint with a `27.93 GiB` trunk and an `18.68 GiB` MoE expert cache (`9.3%` of `18,432` routed experts), streaming via direct `4-pread-shards` with no 206 GiB blob copy. Treat this as a feasibility and privacy path for 64 GiB machines; for interactive use, plan on a 128–256+ GiB Mac:

| Workload / Mode | Config | Throughput | MTP-3 Accept | Expert RAM Hit | Notes |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Default Decode (`DEC-128`)** | Metal 3 · `temp=0.0` · auto `mtp=off` | **2.31–3.29 tok/s** | — | 93.4% | `3.29 tok/s` cool SSD; `2.31 tok/s` sustained warm SSD |
| **Forced MTP-3 (`DEC-32`)** | `MIST_FORCE_MTP=1 MIST_MTP_EXPERT_BUDGET=1G` | **1.94–3.17 tok/s** | **84.7–100%** | 76.1–89.0% | Post-attention MTP-3 (`L-Exact`); auto-enabled on 128–256+ GiB Macs |
| **Long Prefill (`PF-3K`, `3,008 tok`)** | Metal 3 · Multi-TG `32Q` DSA · `4-pread-shards` | **45.61 tok/s** | — | — | Sustains **`5.25 GiB/s`** direct NVMe (~96% M1 Max SSD peak) |

### Apple Silicon Memory Tier Scaling

`mist` auto-calibrates headroom and split-tiered KV budgets (`idx_k` always in UMA RAM, cold `K+V` pages spilled to APFS NVMe on 32–64 GiB Macs) so the full **1,048,576-token** context window works across all Apple Silicon RAM tiers:

| Unified Memory | Default `K+V` RAM Tier (`auto`) | In-RAM F32 KV Depth | Resident MoE Experts (Nano-95B, Short Context) | Max Context |
| :---: | :---: | :---: | :---: | :---: |
| **32 GiB** | `1.5 GiB` + NVMe spill | ~87K tok in RAM | ~10–15% (+ NVMe streaming) | **1,048,576** |
| **48 GiB** | `3.0 GiB` + NVMe spill | ~174K tok in RAM | ~48–55% (+ NVMe streaming) | **1,048,576** |
| **64 GiB** | `6.0 GiB` + NVMe spill | ~349K tok in RAM | **~82.6%** (`36.9 GiB`) | **1,048,576** |
| **96 GiB+** | Unlimited (all-RAM) | **1,048,576 tok** (100% RAM) | **100%** (`44.6 GiB`, zero SSD reads) | **1,048,576** |

---

## CLI Flags & Environment Variables

### Shared Engine Flags (`serve`, `run`, `chat`)

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <MODEL_OR_PATH>` | Auto-detected | Hugging Face handle (`org/model` or `org/model@revision`, resolved from local HF cache), official MXFP4 Mistral checkpoint directory, or path to a NemoChonk `.gguf` file with native `MXFP4` experts (single or sharded) |
| `--mmproj <PATH>` | Auto-discovered | Optional Pixtral vision sidecar (`mmproj-*.gguf`) for GGUF checkpoints |
| `--mtp-model <PATH>` | Auto-discovered | Optional NemoChonk MTP-3 sidecar (`mtp-*.gguf`) for GGUF checkpoints |
| `--headroom <SIZE>` | `auto` | RAM reserved for macOS & other apps (`auto`, or e.g. `12G`, `16G`, `24G`) |
| `--prefix-cache <DIR>` | `~/.cache/mist/prefix-cache` | Directory for `HiState v3` prefix cache (`none` disables disk writes while keeping RAM cache) |
| `--max-cache-disk <SIZE>` | `auto` | Max SSD quota for `HiState v3` (`auto` = `min(64 GiB, 25% of free space)`, `0`/`none` = RAM-only, or e.g. `16G`, `32G`) |
| `--max-cache-disk-writes <SIZE>` | `auto` | Rolling 24-hour SSD write budget for `HiState v3` (`auto` = `25–200 GiB` by drive capacity, `0`/`none` = RAM-only, `unlimited`, or e.g. `25G`, `50G`) |
| `--prefix-cache-policy <POLICY>` | `write-back` | Disk write policy: `write-back` (RAM-first exact snapshots, flush only if reused), `selective` (write radix pages only on 2nd hit), or `write-through` |
| `--prefix-cache-encrypt` | Off | Encrypt `HiState v3` SSD cache files with `XChaCha20-Poly1305` AEAD (defaults to an ephemeral OS-CSPRNG key unless `--prefix-cache-key` or `MIST_PREFIX_CACHE_KEY` is set) |
| `--prefix-cache-key <SPEC>` | Unset | Encryption key source for `HiState v3` SSD cache (`ephemeral`, `keychain[:ACCOUNT]`, `file:<PATH>`, `env:<VAR>`, `hex:<64-HEX>`, or `passphrase:<TEXT>`; implies `--prefix-cache-encrypt`) |
| `--lora <SPEC>` | Unset | Runtime LoRA adapter(s) (`[NAME=]PATH[@SCALE]`, PEFT safetensors or GGUF) loaded without duplicating base weights; repeatable on `serve`, `run`, `chat` (single adapter also supported on `bench`) |

### Subcommand Flags

- **`mist serve`:** `--host <ADDR>` (default `127.0.0.1`), `--port <PORT>` (default `8080`), `--api-key <KEY>` (optional auth key required on `/v1/*` via `Authorization: Bearer <KEY>` or `x-api-key: <KEY>`; falls back to `MIST_API_KEY`), `--cors-origin <ORIGIN>` (repeatable/comma-separated CORS allowlist: `http(s)://...`, desktop/extension schemes such as `tauri://localhost` or `chrome-extension://...`, `*`, or `none`/`off`; unlisted origins are actively rejected with `403 Forbidden`; falls back to `MIST_CORS_ORIGIN`, default `*`), `--allowed-host <HOST>` (repeatable/comma-separated `Host` allowlist for DNS-rebinding protection, or `*`; defaults to loopback-only when bound to `127.0.0.1`/`::1`/`localhost`; falls back to `MIST_ALLOWED_HOSTS`), `--model-alias <ALIAS[=TARGET]>` (repeatable/comma-separated model aliases exposed on `/v1/models` and routed on `/v1/*`, targeting the base model or a loaded LoRA; falls back to `MIST_MODEL_ALIASES`), `--max-sessions <N>`.
- **`mist run <PROMPT>`:** `-i, --image <PATH>` (repeatable, file path or data URI; interleave with `<image>`), `--system <TEXT>`, `-n, --max-tokens <N>` (default `1024`), `--temp <F32>` (default `0.0`), `--reasoning-effort <low|high|max|none>` (default `low`), `--hide-thinking`, `--stats`.
- **`mist chat`:** `--system <TEXT>`, `-n, --max-tokens <N>`, `--temp <F32>`, `--reasoning-effort <low|high|max|none>`, `--hide-thinking`, `--stats`.
- **`mist bench`:** `--lora <SPEC>`, `--frontiers <LIST>` (default `0,2k,4k,8k,16k,32k`, supports `K`/`M` binary suffixes), `--1m` / `--full-context` (sweeps the full power-of-two ladder `0, 2K, 4K, ..., 512K, ~1M` up to `max_context`), `--pp <N>` (default `1024`), `--tg <N>` (default `64`), `--warmup <N>` (default `512`, `0` = cold), `--reps <N>` (default `1`), `--temp <F32>` (default `0.0`), `--seed <U64>` (default `42`), `--prompt-file <PATH>`, `--concurrency <N>` (default `1`; `>= 2` benchmarks concurrent continuous batching / `mtp_batch` / CoW shared prefix with automatic `B == 1` bit-exact parity checking), `--shared-prefix <TOKENS>` (default `0`; shared prefix length for `--concurrency >= 2`), `--no-parity` (skip `B == 1` parity reference run when `--concurrency >= 2`), `--format <table|markdown|json>` (default `table`), `--json-out <PATH>`, `--compare <BASELINE.json>`.
- **`mist train`:** Native Unsloth-style Direct Metal 3/4 PEFT LoRA fine-tuning on official MXFP4 checkpoints (zero Python/PyTorch/MLX dependencies): `--model <MODEL_OR_PATH>`, `--headroom <SIZE>`, `--dataset <PATH>` (JSONL: `messages`, `prompt`+`completion`, `instruction`+`output`, or `text`), `--eval-dataset <PATH>`, `-o, --output-dir <DIR>`, `--resume-from <DIR>`, `--rank <N>` (default `16`), `--alpha <F32>` (default `2 * rank`), `--rslora`, `--target-modules <all-trunk|attn-only|moe-trunk|CSV>` (default `all-trunk`), `--train-lm-head`, `--seq-len <N>` (default `2048`, v1 `<= 2048`), `--pack <bool>` (default `true`, `doc_id`-isolated packing in GDP & DSA), `--train-on-inputs` (default: assistant-only loss masking), `--activation-dtype <f32|bf16>` (default `f32`), `--epochs <N>` (default `3`), `--max-steps <N>`, `--grad-accum <N>` (default `4`), `--lr <F32>` (default `2e-4`), `--min-lr <F32>`, `--warmup-ratio <F32>` (default `0.05`), `--weight-decay <F32>` (default `0.01`), `--max-grad-norm <F32>` (default `1.0`), `--save-steps <N>` (default `100`), `--eval-steps <N>` (default `50`), `--log-steps <N>`, `--seed <U64>`. Exports standard PEFT `adapter_model.safetensors` + `adapter_config.json` directly loadable with `mist serve --lora`.

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `HF_HUB_CACHE` / `HF_HOME` | `~/.cache/huggingface/hub` | Hugging Face cache location searched during checkpoint auto-detection |
| `MIST_KV_RAM_BUDGET` | `auto` | Tier-1 RAM cap for DSA `K+V` pages before NVMe spill (e.g. `4G`, `8G`, or `unlimited`) |
| `MIST_MAX_CACHE_DISK` / `MIST_PREFIX_CACHE_MAX_GB` | `auto` | Maximum disk quota for `HiState v3` prefix cache before mtime-LRU eviction (`auto` = `min(64 GiB, 25% free space)`) |
| `MIST_MAX_CACHE_DISK_WRITES` | `auto` | Rolling 24-hour SSD write budget for `HiState v3` prefix cache (`auto` = `25–200 GiB` by volume size, `0` = RAM-only, `unlimited` disables cap) |
| `MIST_PREFIX_CACHE_POLICY` | `write-back` | Disk write policy for `HiState v3` (`write-back`, `selective`, or `write-through`) |
| `MIST_PREFIX_CACHE_TTL_DAYS` | `14` | Auto-expire `HiState v3` prefix cache files untouched for longer than `N` days (`0` disables) |
| `MIST_PREFIX_CACHE_ENCRYPT` | Unset | Set to `1`/`true` to enable `HiState v3` SSD cache and Tier-2 NVMe KV spill encryption (`ephemeral` key when `MIST_PREFIX_CACHE_KEY` is unset) |
| `MIST_PREFIX_CACHE_KEY` | Unset | Fallback key source for encrypted `HiState v3` SSD cache (`ephemeral`, `keychain[:ACCOUNT]`, `file:<PATH>`, `env:<VAR>`, `hex:<64-HEX>`, or passphrase); also enables Tier-2 NVMe KV spill encryption |
| `MIST_KV_SPILL_ENCRYPT` | Unset | Set to `1`/`true` to encrypt Tier-2 NVMe KV spill files (`kv_spill_*.bin`) with per-file ephemeral `ChaCha20` even when `HiState v3` prefix-cache encryption is off |
| `MIST_API_KEY` | Unset | Optional fallback API key for `mist serve` when `--api-key` is omitted (enforced on `/v1/*`, `/health` exempt) |
| `MIST_CORS_ORIGIN` | `*` | Fallback CORS origin policy for `mist serve` when `--cors-origin` is omitted (`*`, `none`/`off`, or comma-separated `http(s)://...` / desktop-webview / extension origins) |
| `MIST_ALLOWED_HOSTS` | Loopback on loopback bind | Fallback `Host` allowlist for DNS-rebinding protection (`*` or comma-separated hostnames/`host:port`) |
| `MIST_MODEL_ALIASES` | Unset | Fallback comma-separated `ALIAS[=TARGET]` model aliases for `mist serve` when `--model-alias` is omitted |
| `MIST_IDLE_RELEASE_SECS` | `600` | Seconds of server idleness before releasing reclaimable caches back to macOS (`0` disables) |
| `MIST_PREFILL_CHUNK` | `auto` | Override prefill chunk size (default up to `8192`) |
| `MIST_FULL_EMBEDDINGS` | Unset | Keep full uncompressed BF16 token embedding table in RAM instead of tiered hot embeddings |
| `MIST_METAL_BUF_CACHE_MB` | `auto` | Cap for recycled Metal scratch buffers (MiB) |
| `MIST_FORCE_MTP` / `MIST_NO_MTP` | `auto` | Force MTP-3 speculative decoding on (`MIST_FORCE_MTP=1`) or off (`MIST_NO_MTP=1`), overriding the `<15%` residency Deep-NVMe auto-policy |
| `MIST_MTP_EXPERT_BUDGET` | Unset (all 512) | Cap resident MTP routed experts with an LRU budget (e.g. `1G`, `2G`), useful when forcing MTP-3 on 64 GiB Flash-422B |
| `MIST_FORCE_BLOB` | Unset | Force building the 1-blob APFS expert cache even for `>= 8 MiB` experts (such as Flash-422B) |
| `MIST_NO_LOOKAHEAD` | Unset | Disable speculative next-layer router lookahead prefetching during prefill (`100%` lossless cache warming) |
| `MIST_NO_SPIN` | Unset | Set to `1` to disable the Metal 3 UMA atomic sentinel spin-wait and fall back to `[cb waitUntilCompleted]` |
| `MIST_NO_SAM` | Unset | Set to `1` to disable the output-neutral `SAM` exact suffix drafter ahead of MTP-3 |
| `MIST_NO_STOCHASTIC_SAM` | Unset | Set to `1` to disable `L-Dist` stochastic `SAM` suffix drafting (`temp <= 0.75`) while keeping greedy `SAM` active |
| `MIST_NO_COW_KV` | Unset | Set to `1` to disable zero-copy Copy-on-Write (`CoW`) shared GPU KV prefix pages across concurrent sessions |
| `MIST_NO_BATCH_MTP` | Unset | Set to `1` to disable concurrent batched speculative verification (`mtp_batch`) and run pure continuous batched decode for `B >= 2` |
| `MIST_BATCH_MTP_MAX_SESSIONS` | `2` | Maximum concurrent greedy decoding sessions eligible for `mtp_batch` (`0` disables, up to `8`; default `2` keeps `T_total <= 4` in one 4-token tile) |
| `MIST_BATCH_MTP_MAX_DEPTH` | `1` | Maximum speculative draft depth per session (`MTP` and `SAM`) during `B >= 2` `mtp_batch` (`1..=3`) |
| `MIST_NO_METAL4` | Unset | Set to `1` on Apple M5 / macOS 26+ to bypass experimental Metal 4 (`MTL4`) and run Direct Metal 3 (useful for A/B benchmarking) |
| `MIST_NO_NAX` | Unset | Set to `1` on Apple M5 / Apple10 to disable Metal 4 `mpp::tensor_ops` NAX prefill kernels while keeping `MTL4` active (useful for A/B benchmarking) |
| `MIST_MEM_LOG` | Unset | Print detailed memory reservation & pressure watchdog logs to stderr when set |
| `MIST_MEM_GUARD_MS` | `500` | Polling interval (ms) for background macOS memory-pressure watchdog |

---

## Project Layout

| Path | Responsibility |
| :--- | :--- |
| `src/bench/` | Context-frontier benchmark types, hardware fingerprint, deterministic corpus, and table/Markdown/JSON/diff formatters |
| `src/constrained/` | Pure-Rust `llguidance` Tekken v15 `TokEnv` adapter, JSON Schema & Mistral 5 tool-call grammars, and speculative rollback |
| `src/engine/` | Thread-safe engine handle, worker lifecycle, prefill/decode loop (`generate.rs`), and frontier bench runner (`bench.rs`) |
| `src/model/` | NemoChonk weights, loader, and Direct Metal 3/4 decode/verify/prefill/batch engines |
| `src/state/` | Per-sequence KV/GDP state, split-tiered Metal KV slabs, snapshots and `HiState v3` prefix cache |
| `src/weights/` | `WeightSource` enum, untouched `SafetensorsStore`, MXFP4-expert GGUF v2/v3 loader, BF16/MXFP4 views, scales, memory plan, and 1-blob expert store |
| `src/memory/` | Central RAM accounting, reservations, pressure watchdog and fallible allocation helpers |
| `src/kernels/` | Scalar/NEON math helpers, exact Top-K, and AMX BF16 GEMM (vision `patch_conv`) |
| `src/lora/` | Runtime PEFT safetensors & GGUF LoRA loader, multi-LoRA Metal dispatch, and adapter registry |
| `src/train/` | Native Direct Metal 3/4 LoRA trainer (`mist train`): checkpointed forward/backward, Cut Cross-Entropy, F32 AdamW, JSONL dataset/packing, and PEFT export/resume |
| `src/mtp/` | Native MTP-3 expert cache and Direct Metal 3/4 draft/prefill path |
| `src/server/` | Axum router, OpenAI Chat/Completions/Responses & Anthropic Messages handlers, LoRA endpoints, auth/CORS/Host middleware, and SSE streaming |
| `src/vision/` | Pixtral preprocessing, image decoding, token grid and Direct Metal 3/4 ViT encoder |
| `src/tokenizer/` | Tekken v15 BPE tokenizer, parallel pretokenizer, UTF-8 stream decoder and prompt formatting |
| `src/metal/` | Rust wrapper for Metal buffers, FFI declarations and scratch-buffer pool |
| `csrc/mist_apple.m` | macOS QoS, 16 KiB RAM/pressure probes, AMX GEMM wrappers and ImageIO decoding |
| `csrc/mist_metal.m` | Objective-C Metal 3/4 engine: pipelines, command buffers, residency sets, NAX/MTL4 dispatch, and kernel encoders |
| `csrc/mist_shaders.metal` | Metal Shading Language inference kernel source (embedded at build time) |
| `csrc/mist_shaders_train.metal` | Lazily compiled Metal Shading Language LoRA training & backward kernels (strict IEEE-754 F32, zero atomics) |
| `install.sh` | Zero-dependency `curl \| sh` installer for Apple Silicon macOS |
| `docs/lora.md` | Complete native LoRA training (`mist train`) and runtime multi-LoRA serving guide |
| `docs/assets/` | README hero banner (`mist-banner.png`) |

---

## Development & Releases

```bash
# Run the full unit and integration test suite (170 tests)
cargo test --release

# Lint with zero warnings allowed
cargo clippy --release --all-targets -- -D warnings

# Syntax-check the installer
sh -n install.sh
```

Tagging a release (for example `git tag v0.7.0 && git push origin v0.7.0`) triggers `.github/workflows/release.yml` on an Apple Silicon runner. The workflow runs all tests, compiles `aarch64-apple-darwin` (targeting macOS 13+ with weak-linked macOS 15/26 Metal APIs), packages `mist-<tag>-aarch64-apple-darwin.tar.gz` plus its `.sha256`, and publishes a GitHub Release that `install.sh` picks up automatically. See [CHANGELOG.md](CHANGELOG.md) for release history.

---

## License

MIT — see [LICENSE](LICENSE).
