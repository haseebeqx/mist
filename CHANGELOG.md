# Changelog

All notable changes to `mist` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **Encrypted `HiState v3` SSD prefix cache (`XChaCha20-Poly1305` AEAD) & Tier-2 NVMe KV spill (`ChaCha20`):** Added zero-dependency, constant-time `XChaCha20-Poly1305` (`MISTENC1`) authenticated encryption for all on-disk `HiState v3` prefix cache files (exact snapshots, 1,024-token radix KV pages, and GDP boundary checkpoints) via `--prefix-cache-encrypt` / `--prefix-cache-key <SPEC>` (with `MIST_PREFIX_CACHE_ENCRYPT` / `MIST_PREFIX_CACHE_KEY` env fallbacks). Supports `ephemeral` (OS-CSPRNG RAM-only key with automatic session file cleanup and key zeroization on shutdown), macOS `keychain[:ACCOUNT]` (via `Security.framework`), `file:<PATH>`, `env:<VAR>`, `hex:<64-HEX>`, and 65,536-round BLAKE3-hardened passphrases; isolates filenames per key via a key-derived scope salt, writes files with `0600` permissions, binds container headers and lookup keys into Poly1305 AAD to prevent file-swap/kind-confusion/tampering attacks, rejects plaintext fallback when enabled, automatically encrypts unlinked `0600` Tier-2 NVMe KV spill files (`kv_spill_*.bin`, also toggleable via `MIST_KV_SPILL_ENCRYPT=1`) in place using per-file ephemeral seekable `ChaCha20` with zero APFS alignment or IOPS overhead, and reports encryption status (`disk_cache_encrypted`, `kv_spill_encrypted`, `encryption_mode`) in `/health` and the startup banner.
- **Active CORS origin enforcement (`--cors-origin`) & DNS-rebinding protection (`--allowed-host`):** Added repeatable/comma-separated `--cors-origin <ORIGIN>` (`MIST_CORS_ORIGIN` fallback) supporting `http(s)://...`, desktop/extension webview schemes (`tauri://`, `app://`, `capacitor://`, `ionic://`, `wails://`, `vscode-webview://`, `chrome-extension://`, `moz-extension://`, `safari-web-extension://`, `safari-extension://`), `none`/`off`, or `*` (default); when restricted or disabled, unlisted browser `Origin` requests are actively rejected with `403 Forbidden` before handler execution (with actionable refusal logging, silent for `Origin: null`). Added `--allowed-host <HOST>` (`MIST_ALLOWED_HOSTS` fallback) defaulting automatically to loopback-only (`localhost`, `127.0.0.1`, `::1`) when bound to a loopback address to block DNS-rebinding attacks with `403 Forbidden`.
- **Drop-in model aliases (`--model-alias` / `MIST_MODEL_ALIASES`):** Added repeatable/comma-separated `--model-alias <ALIAS[=TARGET]>` on `mist serve` (e.g., `--model-alias claude-sonnet-4-5 --model-alias gpt-4o` or `--model-alias claude-opus-4-5=coder`) exposing configured aliases on `GET /v1/models`, `GET /v1/models/{id}` (including `/` and `%2F` IDs), and `GET /health`, routing `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, and `/v1/messages` to the base model or targeted runtime LoRA while echoing the requested alias name, and preventing alias/LoRA name collisions.
- **Runtime LoRA / multi-LoRA adapters (zero base-weight duplication):** Load one or many PEFT/Mistral `safetensors` (`adapter_config.json` + `*.safetensors`, supporting F32/BF16/F16, `use_rslora`, `alpha_pattern`, `fan_in_fan_out`, native Mistral & HF PEFT module names) or GGUF LoRA (`*.gguf`, with automatic GDP `(r, h, sub) -> (h, r, sub)` un-reordering) adapters on top of shared immutable 60–240 GiB base checkpoints. Covers all BF16 trunk projections (GDP `wq`/`wk`/`wv`/`w_beta`/`w_decay`/`wo_gate`/`wo`, DSA `wq`/`wk`/`wv`/`wo`/`indexer.*`, Dense FFN `w1`/`w2`, MoE `gate`/`routed_expert_down_proj`/`routed_expert_up_proj`/`shared_experts.w1`/`w2`), token embeddings, and LM head (`output`) via deterministic strict-IEEE-754 Metal kernels (`lora_a_proj_k`, `lora_b_add_k`, `lora_a_proj_multi_k`, `lora_b_add_multi_k`) with bit-exact parity across single-session decode, MTP-3 verification, batched prefill, and heterogeneous multi-session continuous batching (`B >= 2`). Includes adapter-scoped `HiState v3` RAM/SSD prefix caching and single-flight coalescing, repeatable `--lora [NAME=]PATH[@SCALE]` CLI flags (`serve`, `run`, `chat`, `bench`), live `/lora <NAME|base>` switching in `mist chat`, and runtime HTTP management endpoints (`GET /v1/loras`, `POST /v1/loras`, `POST /v1/load_lora_adapter`, `POST /v1/unload_lora_adapter`, `DELETE /v1/loras/{name}`, plus `/v1/models` discovery and per-request routing via `model: "<adapter>"` or `"<base>:<adapter>"`).
- **OpenAI Responses API (`POST /v1/responses`, `GET /v1/responses/{id}`):** Full non-streaming JSON and streaming SSE (`response.created`, `response.in_progress`, `response.output_item.*`, `response.reasoning_summary_*`, `response.output_text.*`, `response.function_call_arguments.*`, `response.completed` / `response.incomplete`) support for coding agents, including string and structured-item `input` (`message`, `function_call`, `function_call_output`, `reasoning`), `instructions`, flattened function `tools` + `tool_choice`, `reasoning.effort`, `text.format` (`json_object`/`json_schema`), `top_logprobs`/`include: ["message.output_text.logprobs"]`, repetition penalties, and bounded in-memory `previous_response_id` chaining (`store: false` opts out).
- **OpenAI `tool_choice` enforcement:** Supports `"none"`, `"auto"`, `"required"`, named function (`{"type": "function", "function": {"name": "..."}}` and flattened `{"type": "function", "name": "..."}`), and `allowed_tools` across `/v1/chat/completions` and `/v1/responses` (plus shared deterministic constraint enforcement on `/v1/messages`), preserving optional `[THINK]...[/THINK]` before forcing `[TOOL_CALLS]` and resuming MTP-3 immediately after the tool prefix.
- **Exact `logprobs` and repetition penalties:** Added `presence_penalty` (`[-2.0, 2.0]`), `frequency_penalty` (`[-2.0, 2.0]`), `repetition_penalty` (`(0.0, 100.0]`), and exact `f64`-accumulated `logprobs` / `top_logprobs` across `/v1/chat/completions`, `/v1/completions`, and `/v1/responses` (both non-streaming and streaming SSE), maintaining bit-exact parity across single-session decode, MTP-3 verification, and multi-session batching while keeping zero overhead on the default greedy FlashSampling fast path.
- **Server auth & management endpoints:** Added `--api-key <KEY>` (and `MIST_API_KEY` env fallback) enforcing constant-time `Authorization: Bearer` / `x-api-key` auth on `/v1/*` with OpenAI/Anthropic-native 401 envelopes (exempting `/health` and CORS `OPTIONS`), `GET /v1/models/{id}` supporting both unencoded `/` and `%2F` model IDs with 404 `model_not_found`, and `POST /v1/memory/release` for on-demand cache reclamation with `before`/`after` memory snapshots.

## [0.4.2] - 2026-12-29

### Added
- **GGUF sidecar vision (`mmproj`) & MTP-3 (`mtp`) loading + red missing-weight warnings:** Automatically discovers and loads adjacent Pixtral `mmproj-*.gguf` vision towers and NemoChonk `mtp-*.gguf` / `mtp/*.gguf` MTP-3 draft layers (supporting both flat directories and Unsloth quant-subdirectory layouts, preferring higher-precision `BF16` sidecars), adds explicit `--mmproj <PATH>` and `--mtp-model <PATH>` CLI flags, and emits bold red startup warnings with download hints whenever vision or MTP weights are unavailable.

## [0.4.1] - 2026-12-29

### Fixed
- **4D-padded GGUF tensor shapes (`llama-gguf-split` / Unsloth sharded GGUFs):** Strip GGML's trailing unit padding dimensions (`ne[i] == 1`) when parsing GGUF tensor headers and ignore leading unit outer dimensions during shape checks, fixing load errors such as `blk.3.ffn_up_exps.weight shape [1, 512, 4096, 768] != [512, 4096, 768]` on Unsloth `UD-Q4_K_XL` and `UD-Q8_K_XL` checkpoints.

### Removed
- **Pure CPU (`--cpu`) inference backend:** Removed the `--cpu` CLI flag and the unused CPU-only forward pass (`src/model/cpu.rs`, `src/model/batch.rs`), `SpinPool`, `ScreenedLmHead`, CPU MTP/vision fallbacks, and CPU-only ZSTD scale compression modes (`AsyncZstd3`/`SyncZstd12`), streamlining `mist` around Direct Metal 3/4 on Apple Silicon and eliminating duplicate host-side weight buffers.

## [0.4.0] - 2026-12-29

### Added
- **MXFP4-expert NemoChonk GGUF support via `WeightSource` backend enum:** `--model` now accepts standalone or multi-shard NemoChonk `.gguf` files (`general.architecture = "nemochonk"`) and HF GGUF cache handles whose routed experts are native `GGML_TYPE_MXFP4` (e.g., `MXFP4_MOE`, Unsloth `UD-Q4_K_XL`/`UD-Q8_K_XL`). `SafetensorsStore` and strict official checkpoint validation remain untouched; GGUF `MXFP4` experts de-interleave bit-exactly with zero re-quantization, non-MXFP4 expert GGUFs are rejected upfront, quantized trunk tensors (`Q4_0`–`Q8_0`, `Q2_K`–`Q6_K`, `IQ4_NL`/`IQ4_XS`, `F16`, `F32`) expand to BF16 at load time with a startup notice, and embedded Tekken vocabularies are decoded directly from GGUF metadata.
- **Hugging Face handle resolution in `--model`:** `--model` across `serve`, `run`, `chat`, and `bench` now accepts Hugging Face repository handles (`org/model` and `org/model@revision`, e.g., `--model mistralai/NemoChonk-Flash-422B-A24B-Preview`), resolving them automatically from the local Hugging Face Hub cache (`HF_HUB_CACHE`, `HF_HOME/hub`, `XDG_CACHE_HOME/huggingface/hub`, and `~/.cache/huggingface/hub`, honoring `refs/main` / requested revisions), while continuing to use explicit local/full paths directly.
- **SSD endurance protection & write telemetry for `HiState v3` and NVMe KV Tiering:**
  - RAM-first **`write-back`** default policy (`--prefix-cache-policy` / `MIST_PREFIX_CACHE_POLICY`): keeps `< ~10K` exact snapshots in the `256 MiB` RAM LRU and only flushes them to SSD on eviction/shutdown if actually reused (`hits >= 1`), plus **`selective`** mode (persists 1,024-token radix pages only on 2nd observation, yielding zero SSD writes for unique batch prompts) and **`write-through`**.
  - Rolling 24-hour SSD write budget (**`--max-cache-disk-writes`** / `MIST_MAX_CACHE_DISK_WRITES`, auto-calibrated `25–200 GiB/24h` by volume capacity with lightweight persisted ledger `.write_budget_v1`); falls back cleanly to RAM-only caching once exhausted until the rolling window refills.
  - Free-space-aware disk quota (**`--max-cache-disk`** / `MIST_MAX_CACHE_DISK`, auto-capped to `min(64 GiB, 25% of available APFS space)` with an `8 GiB` minimum free-space write pause guard), 14-day TTL expiry (`MIST_PREFIX_CACHE_TTL_DAYS`), startup orphan `.tmp` cleanup, and quota pruning on exact-snapshot writes.
  - Live SSD write & cache telemetry (`storage` object in `/health`, `ssd_write_bytes` in `GenerateStats`, `ssd_w` in `--stats`, and startup cache/write-budget banner line) covering both `HiState v3` writes and Tier-2 NVMe KV spill writes.

### Changed
- HTTP server startup log now includes the `mist` version alongside the model and backend (e.g., `[mist v0.4.0] HTTP server listening on ...`).
- CI now runs the full check suite on macOS 26 (arm64) only.

## [0.3.0] - 2026-12-28

### Added
- **Anthropic Messages API compatibility & Claude Code support:** Added streaming SSE and non-streaming JSON `POST /v1/messages` (`system` string/blocks, extended `thinking` `enabled`/`adaptive`/`disabled`, `output_config` effort and JSON Schema, `tools`/`tool_choice`/`tool_use`/`tool_result`, multimodal base64 `image` blocks, `stop_sequences`, and prefix-cache `cache_read_input_tokens`) plus exact `POST /v1/messages/count_tokens`.
- **Concurrent multi-session serving:** Iteration-level continuous batching scheduler with auto-calibrated `--max-sessions` (overrideable), zero-regression `B == 1` fast path with native MTP-3, unified `B >= 2` batched Metal decode, chunked radix-aligned prefill interleaved with active decode steps, single-flight shared-prefix coalescing via `HiState v3`, and strict `MemoryManager` admission control / idle slot release.
- **Context-frontier benchmarking (`mist bench`):** Single-monotonic-state prefill/decode sweeps across `--frontiers` or `--1m`, O(1) GDP rollbacks, cold-start and multi-rep modes, `table`/`markdown`/`json` output, `--json-out` reports, and `--compare` baseline regression deltas.
- **Lossless prefill overlap & routing optimizations:** Pre-mixer exact shortcut routing with adaptive Wave-256 mixer/NVMe overlap, speculative next-layer router lookahead prefetching (`MIST_NO_LOOKAHEAD=1` to disable), deterministic `O(K)` gather-accumulate, register-shared multi-token Lightning Indexer, Split-K batched FlashDecoding, and fair per-layer hot-expert retention.
- **Editor/agent & client documentation:** Added `AGENTS.md` contributor guidance and Mistral Vibe configuration instructions.

### Changed
- **Strictly lossless F32 KV caches:** Removed the lossy `--kv-bf16` mode; all DSA `K+V` caches are now F32 across Metal, CPU, and `HiState v3` snapshots (legacy BF16 snapshots are rejected on load), with model-fingerprinted prefix caches.
- **Bit-exact parity across execution paths:** Unified GPU `moe_router_topk_k`, exact router-rank MoE accumulation order, unified DSA Split-K / online softmax, and pinned batched BF16/MXFP4 decode kernels so single-session decode, MTP-3 verification, and concurrent batching match bit-for-bit.
- **Zero-atomic deterministic GPU radix Top-K:** Eliminated atomic thread races in Top-K selection, normalized `-0.0`, and broke ties deterministically by lowest token index.
- **LM-head screening & sampler defaults:** Promoted `ScreenedLmHead` accumulators and bounds to `f64` with a relative FP32 summation margin, deterministic lowest-ID greedy tie-breaking, and `min_p = 0.0` default with no hidden logit truncation when `min_p == 0.0`.

### Fixed
- Propagated prefill miss-scan errors instead of silently skipping experts; fixed `gdp_conv1d_batch_k` causal indexing at `s == 1`/`2`; synchronized `mtp_dsa` on interactive `TOK_EOS` turns; returned OCP MXFP4 `NaN` for `e8m0_to_f32(255)` on Metal; and implemented exact `vision_gelu_exact_k` when `projector_gelu_tanh_approximate == false`.
- Removed confusing Python SDK instructions, fixed installer documentation typo, and applied repository-wide `cargo fmt` formatting plus `cargo doc` cleanup.

## [0.2.0] - 2026-12-27

### Added
- **NemoChonk-Flash-422B-A24B support (`mistralai/NemoChonk-Flash-422B-A24B-Preview`):** Full unmodified 422B / 24B-active MXFP4+BF16 checkpoint execution (`52` blocks: `40 GDP×40h`, `12 DSA×32Q/8idx`, `36 MoE×512`, `4 Dense`) with zero regression on Nano-95B.
- **Compile-time Metal head specialization:** `MTLFunctionConstantValues` specialization (`FC_GDP_HEADS`, `FC_DSA_Q_HEADS`, `FC_DSA_IDX_HEADS`) and multi-threadgroup `32Q` DSA kernels with zero runtime overhead across Nano-95B (`24/16/4`) and Flash-422B (`40/32/8`).
- **Post-attention MTP-3 & bounded MTP LRU:** Support for post-attention MTP-3 checkpoints (`mtp.shortcut_moe = false`), bounded MTP expert LRU via `MIST_MTP_EXPERT_BUDGET`, and regime-driven Deep-NVMe-Streaming MTP auto-disable (`<15%` expert residency; override with `MIST_FORCE_MTP=1` / `MIST_NO_MTP=1`).
- **Regime-driven expert storage:** Automatic direct `4-pread-shards` NVMe streaming for `>= 8 MiB` experts (avoiding 206 GiB blob duplication on Flash-422B; override with `MIST_FORCE_BLOB=1`) while preserving the 1-blob APFS cache for Nano-95B.
- **Experimental Metal 4 (`MTL4`) & M5 support:** Experimental `MTL4` backend for Apple10 / M5 Macs on macOS 26+ with explicit cross-command-buffer dispatch barriers, long-prefill wait loop, and automatic fallback to Direct Metal 3.
- **Checkpoint auto-discovery & memory hygiene:** Auto-discovery fallback to Flash-422B in Hugging Face cache, dynamic CPU DSA head count support, and post-load `MemoryManager::release_free_pages()` trimming.

### Fixed
- **Universal macOS 13+ release binary linking:** Built release binaries against macOS 26 SDK with `MACOSX_DEPLOYMENT_TARGET=13.0` and `libclang_rt.osx`, weak-linking `MTLResidencySetDescriptor` (macOS 15+) and `MTL4ArgumentTableDescriptor` (macOS 26+) so one binary runs cleanly on macOS 13–26+ while enabling Metal 4 on M5.
- **MTP LRU reclaimer accounting:** Kept the bounded MTP LRU resident list synchronized and updated resident byte counters atomically when memory pressure reclaims MTP expert slots.
- **Diagnostics & docs:** Reported active Metal 3 vs. Metal 4 backend accurately in vision encoder logs and resolved `cargo doc` warnings.

## [0.1.0] - 2026-12-26

### Added
- Initial release of `mist`, a strictly lossless Rust + Direct Metal 3 inference engine and OpenAI-compatible HTTP server for `mistralai/NemoChonk-Nano-95B-A7B-Preview` on Apple Silicon.
- 1,048,576-token (`NoPE`) context window with split-tiered paged Metal KV (`F32` default and `--kv-bf16`), APFS NVMe spilling, and `HiState v3` BLAKE3 paged radix prefix caching.
- Native MTP-3 speculative decoding (`FR-Spec` Top-32K + `Bayes-SVIP` `L-Exact` / `L-Dist`), on-demand Pixtral ViT multimodal vision, native tool calling, `reasoning_content` / `reasoning_effort`, JSON Schema (`response_format`), FIM, and pure CPU (`--cpu` NEON + AMX) fallback.
- OpenAI-compatible server (`mist serve`), one-shot CLI (`mist run`), interactive REPL (`mist chat`), one-line `curl | sh` installer (`install.sh`), and CI/release GitHub Actions workflows.
