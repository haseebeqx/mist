# AGENTS.md

Guidance for AI coding agents working on `mist`.

## Project Overview

`mist` is a lossless Rust + Direct Metal 3/4 inference engine and OpenAI-/Anthropic-compatible HTTP server for official MXFP4 Mistral models on Apple Silicon. It has no Python or runtime dependencies, loads unmodified Hugging Face checkpoints directly, and ships as a single native binary with embedded Metal shaders.

- **Language:** Rust (edition 2021) + Objective-C / Metal Shading Language via `cc` in `build.rs`
- **Platform:** macOS on Apple Silicon (`arm64`); Metal 3 baseline, optional Metal 4 on M5 / macOS 26+


## Build, Test, and Lint

Run these from the repository root. CI runs the same checks on macOS 15 and macOS 26:

```bash
cargo fmt --check
cargo clippy --release --all-targets -- -D warnings
RUSTDOCFLAGS="-D warnings" cargo doc --no-deps
cargo test --release
sh -n install.sh
```

Build:

```bash
cargo build --release
```

Notes:

- **Formatting gates CI:** `cargo fmt --check` is the first CI check. Any formatting diff fails the entire run and skips clippy, docs, and tests. Always run `cargo fmt` and verify with `cargo fmt --check` before committing or pushing.
- Shader changes in `csrc/mist_shaders.metal` are picked up automatically by `build.rs`; no manual codegen is needed.
- `MACOSX_DEPLOYMENT_TARGET` defaults to `13.0`. Keep macOS 13+ compatibility: gate newer APIs (Metal 3.2 / `MTLResidencySet` on 15+, Metal 4 / `MTL4` on 26+) with availability checks and weak linking.
- Most unit tests do not require model weights. Full end-to-end validation needs a downloaded Mistral checkpoint and significant unified memory; do not download models unless asked to.

## Coding Guidelines

- **Formatting:** Run `cargo fmt` before finishing; CI treats formatting and clippy warnings as errors.
- **Rust style:** Match surrounding code. Error handling uses `anyhow` (and `std` errors internally); keep modules cohesive and avoid new dependencies unless necessary.
- **Metal / Objective-C:** Keep Objective-C memory management under ARC (`-fobjc-arc`). Any new framework must be linked in `build.rs`. Shader/backend changes must preserve the project's **lossless, deterministic** guarantees (strict IEEE-754 math modes; no fast-math, atomics in Top-K, or non-deterministic reductions in decode/verify paths).
- **Correctness over speed:** `mist` promises bit-exact parity across single-session decode, MTP verification, and multi-session batching. Do not relax precision or determinism semantics for convenience.
- **Memory sensitivity:** This engine operates under heavy unified-memory constraints and streams MoE experts from NVMe. Avoid unbounded allocations, retain/release leaks in Metal, or extra full-model copies.
- **Compatibility:** Changes must not regress either supported model (`NemoChonk-Nano-95B-A7B-Preview` and `NemoChonk-Flash-422B-A24B-Preview`) or the pure CPU (`--cpu`) path.
- **Docs:** Update `README.md` for user-visible CLI/API/config changes and `CHANGELOG.md` under an appropriate section when adding notable features or fixes.
- **Commits / changes:** Keep changes focused; do not commit build artifacts (`target/`, `dist/`) and do not remove existing user work.
