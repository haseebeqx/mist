# LoRA Training & Multi-LoRA Serving Guide

`mist` supports **both** native LoRA fine-tuning (`mist train`) and zero-duplication runtime multi-LoRA serving (`mist serve`, `mist run`, `mist chat`, `mist bench`) directly on official unmodified MXFP4 Mistral 5 checkpoints (`NemoChonk-Nano-95B-A7B-Preview` and `NemoChonk-Flash-422B-A24B-Preview`) on Apple Silicon — with **no Python, PyTorch, or MLX dependencies**.

---

## Table of Contents

1. [Quick Start: Train & Serve](#1-quick-start-train--serve)
2. [How Native LoRA Training Works in `mist`](#2-how-native-lora-training-works-in-mist)
3. [Preparing Datasets (JSONL)](#3-preparing-datasets-jsonl)
4. [Target Modules, Ranks & Memory Sizing](#4-target-modules-ranks--memory-sizing)
5. [Checkpoints, Evaluation & Resuming](#5-checkpoints-evaluation--resuming)
6. [`mist train` CLI Flag Reference](#6-mist-train-cli-flag-reference)
7. [Using & Serving LoRA Adapters](#7-using--serving-lora-adapters)
   - [Adapter Spec Syntax (`[NAME=]PATH[@SCALE]`)](#adapter-spec-syntax-namepathscale)
   - [Supported Adapter Formats (PEFT & GGUF)](#supported-adapter-formats-peft--gguf)
   - [CLI Usage (`serve`, `run`, `chat`, `bench`)](#cli-usage-serve-run-chat-bench)
   - [Hot-Loading & Unloading over HTTP](#hot-loading--unloading-over-http)
   - [Per-Request Adapter Selection & Model Aliases](#per-request-adapter-selection--model-aliases)
   - [Multi-LoRA Continuous Batching & Prefix Cache Isolation](#multi-lora-continuous-batching--prefix-cache-isolation)

---

## 1. Quick Start: Train & Serve

```bash
# 1. Fine-tune a standard PEFT LoRA adapter on official MXFP4 NemoChonk-Nano-95B
mist train \
  --model mistralai/NemoChonk-Nano-95B-A7B-Preview \
  --dataset ./train.jsonl \
  --eval-dataset ./val.jsonl \
  --output-dir ./adapters/my-lora \
  --rank 16 --rslora --target-modules all-trunk \
  --seq-len 2048 --grad-accum 4 --epochs 3 --lr 2e-4

# 2. Serve the adapter immediately (zero base-weight duplication; name inferred as "my-lora")
mist serve --lora ./adapters/my-lora

# 3. Query it on any OpenAI or Anthropic endpoint using `"model": "my-lora"`
curl -s http://127.0.0.1:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "my-lora",
    "messages": [{"role": "user", "content": "Hello!"}],
    "temperature": 0.0
  }'
```

---

## 2. How Native LoRA Training Works in `mist`

`mist train` implements an Unsloth-style hand-derived backward engine natively in Rust + Direct Metal 3/4 (`csrc/mist_shaders_train.metal` + `src/train/`):

- **Strict IEEE-754 F32, zero global atomics:** Training shaders compile lazily on first `mist train` run (zero startup overhead for inference) using `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` on macOS 15+ (`fastMathEnabled = NO` on macOS 13–14).
- **On-the-fly transposed MXFP4 expert backward:** Gradients flow back through all 512 frozen MXFP4 routed experts (`dX = dY @ W_mxfp4`) by branchless E2M1-decoding `32×64` tiles into threadgroup memory on the fly — never materializing BF16 copies of the 44.6–206 GiB experts.
- **Single-pass MoE shortcut caching (`lat_acc`):** During forward, `mist` saves each MoE layer's compact latent accumulation tensor `lat_acc[T, lat]` (`168 MiB` total across all 28 Nano MoE layers at `T=2048`). In backward, every MXFP4 expert is fetched at most **once** (halving NVMe reads on 64 GiB Macs) and `W2` forward is skipped completely.
- **Chunk-checkpointed Gated DeltaProduct (GDP) reverse BPTT:** Exact reverse-time backpropagation through all 32/40 GDP layers (`k=4` Conv1D + SiLU, L2-norm, 3-step Householder delta recurrence, mamba2 gate, and output RMSNorm) with chunk state checkpoints (`C=32`) and zero numerical drift.
- **Atomic-free causal MQA FlashAttention-2 backward:** Exact backward (`dQ`, `dK`, `dV`) across all 8/12 DSA layers with `doc_id` boundary masking.
- **Chunked Cut Cross-Entropy (`B_tok = 64`):** Over the `262,144`-token Tekken vocabulary, `mist` compacts active (non-ignored) tokens into `64`-token chunks (`64 MiB` peak logit tile instead of `4.0 GiB` full-sequence logits), keeping peak memory tiny and cache-friendly across Apple Silicon unified memory tiers.
- **Fused GPU F32 AdamW:** Full-precision F32 master adapter weights and optimizer moments (`m`, `v`) with decoupled weight decay, valid-token-weighted gradient accumulation, linear warmup + open-ended cosine decay (no wasted zero-LR single/final steps), global L2 gradient clipping, and runtime NaN/Inf guards before weight updates — matching best practices for MoE LoRA stability.
- **Standard PEFT export:** Writes `adapter_config.json` and `adapter_model.safetensors` (`FusedBlock` Hugging Face PEFT naming), immediately loadable by `mist serve --lora` as well as standard PEFT tooling.

---

## 3. Preparing Datasets (JSONL)

Pass a `.jsonl` file (one JSON object per line) to `--dataset` (and optionally `--eval-dataset`). `mist train` auto-detects four standard formats and tokenizes them with the model's exact **Tekken v15** chat template:

### Format 1: OpenAI / Mistral Chat `messages` (Recommended)

Supports `system` / `developer`, `user`, `assistant`, `tool` / `tool_results`, plus optional `reasoning_content` (`[THINK]...[/THINK]`) and `tool_calls` (`[TOOL_CALLS]name[ARGS]{...}`):

```json
{"messages": [{"role": "system", "content": "You are a concise Rust assistant."}, {"role": "user", "content": "Explain Pin<T> in one sentence."}, {"role": "assistant", "content": "Pin<T> prevents a value from being moved in memory so self-referential structures remain valid."}]}
{"messages": [{"role": "user", "content": "Compute 17 * 23."}, {"role": "assistant", "reasoning_content": "17 * 20 = 340, 17 * 3 = 51, 340 + 51 = 391.", "content": "391"}]}
```

### Format 2: Prompt + Completion

```json
{"prompt": "Translate to French: Good morning.", "completion": "Bonjour."}
```

### Format 3: Alpaca (`instruction` / `input` / `output`)

```json
{"instruction": "Summarize the following error.", "input": "ECONNREFUSED 127.0.0.1:8080", "output": "Nothing is listening on local port 8080."}
```

### Format 4: Raw Text (Continued Pretraining)

```json
{"text": "fn main() { println!(\"hello mist\"); }"}
```

### Assistant-Only Masking & `doc_id` Sequence Packing

- **Assistant-only loss masking (default):** For `messages`, `prompt`+`completion`, and Alpaca formats, cross-entropy loss is computed **only on assistant/completion tokens** (including `reasoning_content`, `tool_calls`, and terminating `</s>`). System/user/tool prompt tokens are masked with `IGNORE_INDEX = -100` and skipped by Cut Cross-Entropy. Pass `--train-on-inputs` to compute loss on all tokens instead.
- **Document-isolated sequence packing (`--pack true`, default):** Multiple short examples are greedily packed into sequences up to `--seq-len` (`<= 2048` in v1) with monotonic `doc_id` tags. Both **GDP recurrence / Conv1D** and **DSA MQA attention** reset cleanly at every `doc_id` boundary, and each document's final token target is masked to `-100` so samples never bleed across boundaries. Pass `--pack false` to train one example per microbatch.

---

## 4. Target Modules, Ranks & Memory Sizing

NemoChonk wraps its 512 MXFP4 routed experts inside BF16 trunk latent projections (`down_proj`, `up_proj`) alongside BF16 `shared_w1`, `shared_w2`, all GDP/DSA projections, and Dense FFNs — allowing compact trunk LoRA adapters to adapt the entire model cleanly.

### `--target-modules` Presets & Custom Lists

| Value | Selected Projections |
| :--- | :--- |
| `all-trunk` *(default)* | All 17 differentiable BF16 trunk slots per block: GDP (`q_proj`, `k_proj`, `v_proj`, `b_proj`, `a_proj`, `g_proj`, `o_proj`), DSA (`q_proj`, `k_proj`, `v_proj`, `o_proj`), Dense FFN (`dense_w1`, `dense_w2`), and MoE trunk (`down_proj`, `up_proj`, `shared_w1`, `shared_w2`). |
| `attn-only` | Mixer projections only (GDP + DSA `q/k/v/o` + GDP `b/a/g`). |
| `moe-trunk` | FFN & MoE latent/shared projections only (`dense_w1`, `dense_w2`, `down_proj`, `up_proj`, `shared_w1`, `shared_w2`). |
| Comma-separated CSV | Any subset of `q_proj`, `k_proj`, `v_proj`, `o_proj`, `b_proj`, `a_proj`, `g_proj`, `dense_w1`, `dense_w2`, `down_proj`, `up_proj`, `shared_w1`, `shared_w2`, `lm_head`. |

Add `--train-lm-head` (or include `lm_head` in CSV) to also adapt the `262,144`-vocab output head.

> **Note:** The MoE router `gate` and DSA Lightning Indexer remain frozen in v1 for routing stability and single-pass MXFP4 backward.

### Memory Footprint & Apple Silicon Tier Expectations (`T = 2048`, `r = 16`, `all-trunk`)

`mist train` automatically disables MTP-3 and `HiState v3` prefix caching so maximum unified memory goes to MXFP4 experts:

| Model | Trainable Params (`r=16`) | LoRA + Grads + F32 AdamW | Checkpoints (`F32` / `BF16`, `T=2048`) | Total Overhead Above Inference (`T=2048`) |
| :--- | :---: | :---: | :---: | :---: |
| **Nano-95B** (`376` modules) | `35.8M` | `546 MiB` | `2.8 GiB` / `1.4 GiB` | **~4.2 GiB** (`f32`) / **~2.8 GiB** (`bf16`) |
| **Flash-422B** (`480` modules) | `80.8M` | `1.20 GiB` | `6.7 GiB` / `3.4 GiB` | **~8.9 GiB** (`f32`) / **~5.6 GiB** (`bf16`) |

- **64 GiB Macs (Nano-95B):** Fits cleanly (~73–79% of experts resident in RAM; use `--activation-dtype bf16` at `--seq-len 2048` to reclaim ~1.4 GiB for ~450 extra resident experts — checkpoint savings scale linearly with `--seq-len`, e.g., ~90 MiB at `--seq-len 128`). Remaining experts stream from NVMe automatically. For repeatable expert residency across back-to-back runs (avoiding transient macOS available-memory dips in `--headroom auto`), pass an explicit `--headroom` such as `--headroom 16G`.
- **96–128+ GiB Macs (Nano-95B):** **100% of all 14,336 MXFP4 experts stay resident in unified memory** (~58 GiB total footprint, zero SSD reads during training).
- **384–512 GiB Ultra Macs (Flash-422B):** 100% resident in unified memory.

---

## 5. Checkpoints, Evaluation & Resuming

Each saved checkpoint directory (`--output-dir` at completion, `<output-dir>/checkpoint-<step>` every `--save-steps` before the final step, and `<output-dir>/best` when `--save-best` is enabled) contains:

| File | Purpose |
| :--- | :--- |
| `adapter_config.json` | Standard Hugging Face PEFT LoRA config (`peft_type`, `r`, `lora_alpha`, `use_rslora`, `target_modules`, `base_model_name_or_path`) |
| `adapter_model.safetensors` | Standard F32 PEFT weights (`lora_A.weight`, `lora_B.weight`) — directly loadable by `mist serve --lora` |
| `trainer_optim.safetensors` | F32 AdamW first/second moments (`m`, `v`) for exact training resume |
| `trainer_state.json` | Step, epoch, sample cursor, total tokens seen, best eval loss, training/schedule config, canonical target modules, and dataset BLAKE3 fingerprint (validated upfront on `--resume-from`) |

### Graceful Interrupt, Exact Resume & Continued Training

Pressing **`Ctrl-C`** finishes the current microbatch, saves the latest completed optimizer step's PEFT adapter and optimizer state to `--output-dir` (skipping the write if interrupted before step 1), and exits cleanly.

- **Exact bit-identical resume (`--resume-from`):** Restores weights, AdamW moments, step/epoch cursor, and validates hyperparameters, target modules, and dataset BLAKE3 fingerprint upfront before loading base weights:
  ```bash
  mist train \
    --dataset ./train.jsonl \
    --output-dir ./adapters/my-lora \
    --resume-from ./adapters/my-lora/checkpoint-100 \
    --rank 16 --rslora --epochs 3
  ```
- **Weights-only continued training (`--init-from`):** Initializes LoRA weights from any finished `mist train` checkpoint or external F32 PEFT adapter directory (`adapter_config.json` + `adapter_model.safetensors`) with fresh AdamW moments and a new LR schedule — use this to extend epochs, lower `--lr`, or train on a new dataset:
  ```bash
  mist train \
    --dataset ./stage2.jsonl \
    --output-dir ./adapters/my-lora-s2 \
    --init-from ./adapters/my-lora \
    --rank 16 --rslora --epochs 2 --lr 5e-5
  ```

---

## 6. `mist train` CLI Flag Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--model <MODEL_OR_PATH>` | Auto-detected | Hugging Face handle (`org/model` or `org/model@revision`, resolved from HF cache), official MXFP4 checkpoint dir, or native-MXFP4 NemoChonk `.gguf` |
| `--headroom <SIZE>` | `auto` | Unified memory headroom reserved for macOS (`auto`, or e.g. `12G`, `16G`, `24G`; pass an explicit value for reproducible expert residency across runs) |
| `--dataset <PATH>` | *(required)* | Training JSONL file (`messages`, `prompt`+`completion`, `instruction`+`output`, or `text`) |
| `--eval-dataset <PATH>` | Unset | Optional validation JSONL file |
| `-o, --output-dir <DIR>` | *(required)* | Output directory for final PEFT adapter and periodic checkpoints |
| `--resume-from <DIR>` | Unset | Strictly resume adapter weights, AdamW moments, and step counter from a full `mist train` checkpoint dir |
| `--init-from <DIR>` | Unset | Initialize LoRA weights from any F32 PEFT adapter dir with fresh AdamW moments and schedule (mutually exclusive with `--resume-from`) |
| `--rank <N>` | `16` | LoRA rank `r` |
| `--alpha <F32>` | `2 * rank` | LoRA scaling `alpha` |
| `--rslora` | Off | Enable Rank-Stabilized LoRA scaling (`alpha / sqrt(r)` instead of `alpha / r`) |
| `--target-modules <SPEC>` | `all-trunk` | Preset (`all-trunk`, `attn-only`, `moe-trunk`) or CSV of module names |
| `--train-lm-head` | Off | Also attach a trainable LoRA adapter to the `262,144`-vocab output LM head |
| `--seq-len <N>` | `2048` | Max tokens per packed sequence (`<= 2048` in v1) |
| `--pack <true\|false>` | `true` | Greedy first-fit sequence packing with `doc_id` isolation in GDP & DSA |
| `--train-on-inputs` | Off | Include prompt/user tokens in loss (default: assistant-only masking) |
| `--activation-dtype <f32\|bf16>` | `f32` | Block-input checkpoint precision (`f32` exact, or `bf16` to save ~1.4 GiB on Nano-95B at `--seq-len 2048`; savings scale linearly with `--seq-len`) |
| `--epochs <N>` | `3` | Number of epochs |
| `--max-steps <N>` | Unset | Optional hard cap on optimizer steps |
| `--grad-accum <N>` | `4` | Microbatches accumulated per optimizer step |
| `--lr <F32>` | `2e-4` | Peak AdamW learning rate |
| `--min-lr <F32>` | `0.0` | Minimum cosine-annealed learning rate |
| `--warmup-ratio <F32>` | `0.05` | Linear warmup fraction of total steps (`0.0..0.5`) |
| `--weight-decay <F32>` | `0.01` | Decoupled AdamW weight decay |
| `--max-grad-norm <F32>` | `1.0` | Global L2 gradient clipping threshold (`0` disables) |
| `--save-steps <N>` | `100` | Save an intermediate checkpoint every N steps (`0` disables intermediate saves) |
| `--save-best` | Off | Also write `<output-dir>/best/` whenever validation loss reaches a new best (requires `--eval-dataset`) |
| `--eval-steps <N>` | `50` | Evaluate `--eval-dataset` every N steps (`0` runs final eval only) |
| `--log-steps <N>` | `1` | Print loss, grad norm, LR, and tok/s every N steps |
| `--profile` | Off | Include per-step stage timings (`fwd`, `bwd`, `cce`, `opt`, `eval`, `save`) in training logs |
| `--seed <U64>` | `42` | Deterministic seed for LoRA init and epoch shuffling |

---

## 7. Using & Serving LoRA Adapters

All runtime LoRA adapters run directly on top of the shared, immutable 60–240 GiB base weights (**zero base-weight duplication**), keeping strict IEEE-754 F32 accumulation and bit-exact parity across single-token decode (`T=1`), MTP-3 verification (`T=2..4`), batched prefill, and multi-session continuous batching (`B >= 2`).

### Adapter Spec Syntax (`[NAME=]PATH[@SCALE]`)

- **`PATH` only (recommended when folder/file name is already clean):**
  ```bash
  mist serve --lora ./adapters/my-lora
  ```
  Automatically infers the adapter name from the directory/file stem (`my-lora`).
- **Custom `NAME=` alias:** Useful when the directory name is generic (e.g. `checkpoint-300`) or when loading two checkpoints that share a basename:
  ```bash
  mist serve --lora sql=./adapters/checkpoint-300 --lora docs=./other/checkpoint-300
  ```
  *(Adapter names cannot contain whitespace or `:`.)*
- **Optional `@SCALE` strength multiplier:** Scales the adapter delta at runtime without editing weights (`0.0` = disabled, `1.0` = default, `0.5` = half strength):
  ```bash
  mist serve --lora ./adapters/my-lora@0.75
  mist serve --lora coder=./adapters/coder.gguf@0.8
  ```

### Supported Adapter Formats (PEFT & GGUF)

| Format | Details |
| :--- | :--- |
| **PEFT / Mistral `safetensors`** | Directory containing `adapter_config.json` + `adapter_model.safetensors` (single or sharded), or a direct `.safetensors` path. Supports `F32`, `BF16`, `F16`, `use_rslora`, `alpha_pattern`, `fan_in_fan_out`, and both Hugging Face `FusedBlock` (`layers.{block_idx}`) and official Mistral pattern (`layers.{layer_idx}`) naming. |
| **GGUF LoRA (`*.gguf`)** | Standalone GGUF LoRA files (`blk.{i}.*` tensors), with automatic GDP `(r, h, sub) -> (h, r, sub)` row un-reordering. |

Supports all 21 BF16 trunk projections per block (GDP, DSA, Dense FFN, MoE gate/latent/shared), `tok_embeddings`, and `output` (LM head).

### CLI Usage (`serve`, `run`, `chat`, `bench`)

```bash
# Server: preload one or more adapters at startup
mist serve --lora ./adapters/sql --lora coder=./adapters/coder.gguf@0.8

# One-shot prompt with an adapter
mist run --lora ./adapters/my-lora "Write a migration for adding a composite index."

# Interactive chat REPL with runtime switching (`/lora <NAME|base>`)
mist chat --lora ./adapters/sql --lora ./adapters/docs
# Inside chat:
#   /lora docs    -> switch to `docs` adapter
#   /lora base    -> switch back to unmodified base model

# Context-frontier benchmark with a LoRA adapter attached
mist bench --lora ./adapters/my-lora --reps 3
```

### Hot-Loading & Unloading over HTTP

Add or remove adapters while `mist serve` is running without reloading the base checkpoint. Unloading is race-free: in-flight requests finish cleanly and Metal buffers are reclaimed automatically when the last request drops.

```bash
# List loaded adapters (rank, format, scale, module count, memory footprint, fingerprint)
curl -s http://127.0.0.1:8080/v1/loras

# Hot-load (vLLM-compatible endpoint)
curl -s -X POST http://127.0.0.1:8080/v1/load_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "docs", "lora_path": "/path/to/docs-lora", "scale": 1.0}'

# Hot-load (REST endpoint — `name` is optional, inferred from `path` if omitted)
curl -s -X POST http://127.0.0.1:8080/v1/loras \
  -H "Content-Type: application/json" \
  -d '{"name": "sql", "path": "/path/to/sql-lora", "scale": 0.8}'

# Hot-unload (either vLLM or REST endpoint)
curl -s -X POST http://127.0.0.1:8080/v1/unload_lora_adapter \
  -H "Content-Type: application/json" \
  -d '{"lora_name": "docs"}'

curl -s -X DELETE http://127.0.0.1:8080/v1/loras/sql
```

### Per-Request Adapter Selection & Model Aliases

Every inference endpoint (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`) resolves the `"model"` field as:

- `"<adapter_name>"` (e.g. `"my-lora"`) → runs the adapter
- `"<base_model_id>:<adapter_name>"` (e.g. `"mistralai/NemoChonk-Nano-95B-A7B-Preview:my-lora"`) → runs the adapter
- `"<base_model_id>"` or omitted → runs the unmodified base model

All loaded adapters also appear automatically in `GET /v1/models`, `GET /v1/models/{id}`, and `GET /health`.

For clients that validate model names (such as Claude Code or OpenAI SDK presets), bind a `--model-alias` directly to a LoRA adapter:

```bash
mist serve \
  --lora ./adapters/my-coder \
  --model-alias claude-sonnet-4-5=my-coder \
  --model-alias gpt-4o=my-coder
```

### Multi-LoRA Continuous Batching & Prefix Cache Isolation

- **Heterogeneous multi-LoRA batching (`B >= 2`):** Concurrent requests targeting the base model and different LoRA adapters batch together in a single GPU dispatch (`lora_a_proj_multi_k` / `lora_b_add_multi_k`) while staying bit-exact with single-session `B == 1` decode.
- **Adapter-scoped prefix caching:** `HiState v3` prefix cache keys and zero-copy CoW shared KV pages include each adapter's BLAKE3 content fingerprint and scale, guaranteeing zero cross-adapter KV cache contamination.
