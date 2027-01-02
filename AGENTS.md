# AGENTS.md

Guidance for AI coding agents working on `mist`.

## Project Overview

`mist` is a lossless Rust + Direct Metal 3/4 inference engine, native LoRA fine-tuning runner (`mist train`), and OpenAI-/Anthropic-compatible HTTP server (`serve`, `run`, `chat`, `setup`, `train`, `bench`) for official MXFP4 Mistral 5 models on Apple Silicon. It has no Python or runtime dependencies, loads unmodified Hugging Face checkpoints (and optional MXFP4-expert NemoChonk GGUFs) directly, and ships as a single native binary with embedded Metal shaders.

- **Language:** Rust (edition 2021) + Objective-C / Metal Shading Language via `cc` in `build.rs`
- **Platform:** macOS 13+ on Apple Silicon (`arm64`); Metal 3 baseline, optional experimental Metal 4 + Apple10 NAX (`mpp::tensor_ops`) on M5 / macOS 26+
- **Native / Shader layout:**
  - `csrc/mist_apple.m`: Apple Accelerate/AMX and macOS helpers
  - `csrc/mist_metal.m`: Direct Metal 3/4 runtime, `MTLResidencySet`, and compute encoders
  - `csrc/mist_shaders.metal`: Inference Metal shaders (embedded by `build.rs`)
  - `csrc/mist_shaders_train.metal`: Native LoRA training shaders (embedded by `build.rs`, compiled lazily on first `mist train` run so inference startup pays zero overhead)
- **Rust modules (`src/`):** `bench`, `config`, `constrained` (`llguidance`), `engine`, `kernels`, `lora`, `memory`, `metal`, `model`, `mtp`, `output`, `pool`, `prompt`, `sampler`, `server`, `setup` (non-destructive tool config writer), `state` (`HiState v3`, CoW shared KV, NVMe spill), `tokenizer`, `train`, `vision`, `weights` (safetensors + MXFP4-expert GGUF)

## Build, Test, and Lint

Run these from the repository root. CI (`.github/workflows/ci.yml`) runs the same checks on `macos-26` (arm64):

```bash
sh -n install.sh
cargo fmt --check
cargo clippy --release --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo test --release
```

Build:

```bash
cargo build --release
```

Notes:

- **Formatting gates CI:** `cargo fmt --check` runs before clippy, docs, and tests. Always run `cargo fmt` and verify with `cargo fmt --check` before committing or pushing.
- **Shader embedding:** Changes to `csrc/mist_shaders.metal` and `csrc/mist_shaders_train.metal` are picked up automatically by `build.rs`; no manual codegen is needed.
- **macOS 13+ compatibility & SDK pinning:** `MACOSX_DEPLOYMENT_TARGET` defaults to `13.0` (configured in `.cargo/config.toml` and `build.rs`). Gate newer APIs (Metal 3.2 / `MTLResidencySet` on macOS 15+, Metal 4 / `MTL4` on macOS 26+) with `@available(...)` checks and weak linking. On macOS 27+ SDK hosts, `build.rs` pins the linked binary's SDK version to `26.5` (override with `MIST_ALLOW_MACOS27_SDK=1`) to avoid a runtime decode regression.
- **Release workflow checks (`.github/workflows/release.yml`):** Tag pushes (`v*`) run `cargo test --release --target aarch64-apple-darwin`, build and package the archive + SHA-256, verify `mist --version` matches the tag (`mist X.Y.Z`), inspect `LC_BUILD_VERSION`, and verify via `nm -m` that `MTL4ArgumentTableDescriptor` and `MTLResidencySetDescriptor` are **weak external** symbols. Keep `Cargo.toml` version and git tags aligned.
- **CI path filters:** `.github/workflows/ci.yml` ignores `**.md` and `LICENSE`; code or shader changes trigger CI.
- **Offline tests:** Most unit tests use synthetic tensors and do not require model weights. Full end-to-end validation needs a downloaded Mistral checkpoint and significant unified memory; do not download models unless asked to.

## Preventing CI & Metal Regressions

- **Indirect `gpuAddress` residency (CI `macos-26` Paravirtual GPU & macOS 13–14):**
  - GitHub Actions `macos-26` runners use Apple's paravirtualized GPU, where `MTLResidencySet` is unavailable (`has_residency_set() == false`), just like macOS 13–14 hosts.
  - Bare-metal Apple Silicon Macs often tolerate unresident `gpuAddress` dereferences (even with `MIST_NO_RESIDENCY=1`), which hides bugs locally that fail in CI or on macOS 13–14.
  - Every Metal dispatch that reads buffers indirectly via 64-bit `gpuAddress` pointer tables (KV/IK page tables, expert tables, LoRA tables) **must** either:
    1. Call `mist_mtl_enc_use_resource_read(buf)` / `[cur_enc useResource:buf usage:MTLResourceUsageRead]` for every backing `MTLBuffer` on the active compute encoder when `!use_metal4 && !residency_set` (as `MetalDsaState::kv_page_table_raw` / `ik_page_table_raw` and the gather encoders do), **or**
    2. Explicitly gate the indirect path (and its unit tests) on `has_residency_set()` (like `GpuFullLayer` / `mist_mtl_enc_mxfp4_gather_indexed*`).
  - Because `mist_mtl_commit_and_wait()` breaks on `MTLCommandBufferStatusError`, an unresident pointer fault can silently leave output buffers zeroed. Indirect-table GPU tests must check against a CPU or direct `setBuffer:` reference (or assert non-zero finite output) rather than only comparing two indirect GPU kernels where `0 == 0` falsely passes.
- **Verify the actual PSO / FFI path under test:** Confirm that each kernel test calls the FFI wrapper that actually selects the intended PSO (for example, `mist_mtl_enc_dsa_indexer_batch_off` dispatches `pso_dsa_indexer_batch_sg` for `T >= 16`, whereas `mist_mtl_enc_dsa_indexer_batch` always dispatches `pso_dsa_indexer_batch`).
- **Global GPU / memory test lock & head-shape state:** Tests that use Metal (`g_eng`), `ModelState`, or the global `MemoryManager` (`install_global` / `charge_global`) must hold `memory::GLOBAL_TEST_LOCK` (otherwise parallel tests race against tiny synthetic global memory limits or concurrent Metal encoders). A panic while holding the lock poisons it and cascades `PoisonError` to every subsequent locked test — always inspect the **first** failing test in CI logs. Any test that calls `configure_model_shapes(...)` for Flash-422B (`40, 32, 8`) or custom shapes must restore the default Nano-95B shapes (`configure_model_shapes(24, 16, 4)`) before returning.

## Coding Guidelines

- **Formatting:** Run `cargo fmt` before finishing; CI treats formatting, clippy, and rustdoc warnings as errors.
- **Rust style:** Match surrounding code. Error handling uses `anyhow` (and `std` errors internally); keep modules cohesive and avoid new dependencies unless necessary.
- **Metal / Objective-C:** Keep Objective-C memory management under ARC (`-fobjc-arc`). When transferring ownership of Metal buffer handles in `mist_mtl_buf_free`, use plain `id` (not protocol-qualified `id<MTLBuffer>`) for `__bridge_transfer` so ARC releases the allocation. Any new framework must be linked in `build.rs`. Shader/backend changes must preserve the project's **lossless, deterministic** guarantees (strict IEEE-754 math modes `MTLMathModeSafe` + `MTLMathFloatingPointFunctionsPrecise` / `fastMathEnabled = NO`; no fast-math, no global atomics in Top-K or training backward passes, and no non-deterministic reductions in decode/verify paths).
- **Correctness over speed:** `mist` promises bit-exact parity across single-session decode, MTP-3 + SAM verification, multi-LoRA batching, and concurrent multi-session batching. Do not relax precision or determinism semantics for convenience.
- **Memory sensitivity:** This engine operates under heavy unified-memory constraints and streams MoE experts from NVMe. Avoid unbounded allocations, retain/release leaks in Metal, or extra full-model copies.
- **Compatibility:** Changes must not regress either supported model (`NemoChonk-Nano-95B-A7B-Preview` and `NemoChonk-Flash-422B-A24B-Preview`), MXFP4-expert GGUF loading, runtime LoRA serving, or `mist train`.
- **Docs:** Update `README.md` (and `docs/lora.md` for LoRA/training changes) for user-visible CLI/API/config changes, and `CHANGELOG.md` under an appropriate section when adding notable features or fixes.
- **Commits / changes:** Keep changes focused; do not commit build artifacts (`target/`, `dist/`) and do not remove existing user work.
