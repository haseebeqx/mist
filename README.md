# mist

Strictly lossless Rust + Direct Metal 3 inference engine and OpenAI-compatible HTTP server for official unmodified MXFP4 Mistral models (`mistralai/NemoChonk-Nano-95B-A7B-Preview` / Mistral 5 Nano) on Apple Silicon.

## Key Capabilities (Out of the Box)

- **Zero-Conversion Lossless Execution:** Loads official `params.json`, `tekken.json`, and BF16 + MXFP4 `safetensors` directly with strict IEEE-754 GPU math (`fastMathEnabled = NO`) and pure F32 Metal KV caches.
- **Direct Metal 3 GPU Stack:** `MTLResidencySet`, `MTLFunctionConstantValues`, MLX Steel-style `64×64` BF16 & `32×64` MXFP4 GEMM tiling, single-launch pointer-table indirect MoE gather, on-GPU Metal GDP prefill, 32-core batched GPU exact radix Top-K, PagedAttention KV (`256`-tok pages), and fused FlashSampling LM-head.
- **Automatic RAM+SSD MoE Streaming:** Live 16 KiB compressor-aware auto-headroom, 1-blob APFS-aligned expert cache (`~/.cache/mist/experts_<fp>.blob`, built once automatically), zero-alloc UMA slab recycling, and 100% exact pre-mixer shortcut prefetching.
- **Native MTP-3 Speculative Decoding:** FR-Spec Top-32K draft head + per-step confidence-gated `Bayes-SVIP` (`L-Exact` greedy / `L-Dist` exact residual rejection sampling).
- **BLAKE3 Paged Radix Prefix Cache (`HiState v3`):** Automatic exact & branching partial-prefix reuse across turns and server requests with bit-exact `SplitZip` F32 KV compression.
- **Multimodal Vision & Structured I/O:** On-demand Pixtral ViT vision tower (freed immediately after encoding so zero RAM is taken from MoE experts), native tool calling, reasoning content, JSON Schema, and Fill-In-The-Middle (FIM).

## Project Layout

| Path | Responsibility |
| :--- | :--- |
| `src/engine/` | Thread-safe engine handle, worker lifecycle, request prefill/decode (`generate.rs`) |
| `src/model/` | NemoChonk weights, loader, CPU forward, batched kernels and Metal decode/verify/prefill |
| `src/state/` | Per-sequence KV/GDP state, Metal state buffers, snapshots and HiState v3 prefix cache |
| `src/weights/` | BF16/MXFP4 matrix views, scales, memory plan, safetensors indexing and expert stores |
| `src/memory/` | Central RAM accounting, reservations, pressure watchdog and fallible allocation helpers |
| `src/kernels/` | Scalar, NEON and AMX math/matrix kernels plus screened LM head |
| `src/mtp/` | Native MTP-3 expert cache, CPU draft path and Metal draft/prefill path |
| `src/server/` | Axum router, OpenAI schemas, handlers, SSE streaming and request logging |
| `src/vision/` | Pixtral preprocessing, image decoding, token grid and Metal/CPU ViT encoder |
| `src/tokenizer/` | Tekken v15 BPE tokenizer, pretokenizer, decoder and prompt formatting |
| `src/metal/` | Rust wrapper for Metal buffers, FFI declarations and scratch-buffer pool |
| `csrc/mist_apple.m` | macOS QoS, RAM probes, AMX GEMM wrappers and ImageIO decoding |
| `csrc/mist_metal.m` | Objective-C Metal engine: pipelines, command buffers and kernel encoders |
| `csrc/mist_shaders.metal` | Metal Shading Language kernel source (embedded at build time) |

## Build

```bash
cargo build --release
cargo test --release
```

## Usage

### 1. OpenAI-Compatible HTTP Server

```bash
./target/release/mist serve
# Custom host/port or explicit checkpoint directory:
./target/release/mist serve --host 0.0.0.0 --port 8080 --model /path/to/checkpoint
```

**Endpoints:**
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (streaming SSE, non-streaming JSON, `reasoning_content`, `tools`/`tool_calls`, `response_format` `json_schema`, `image_url`)
- `POST /v1/completions` (raw completions & FIM via `suffix`)

**Example `curl` (streaming chat):**
```bash
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "messages": [{"role": "user", "content": "Write a concise Rust binary search."}],
    "max_tokens": 512,
    "temperature": 0.0,
    "stream": true
  }'
```

### 2. One-Shot CLI

```bash
./target/release/mist run "Explain Apple Silicon unified memory in 3 bullet points."
./target/release/mist run --image photo.png "Describe this image." --stats
```

### 3. Interactive Chat

```bash
./target/release/mist chat
# Inside chat: /image photo.png Describe this | /reset | /quit
```
