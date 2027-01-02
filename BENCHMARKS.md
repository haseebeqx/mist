# Community Benchmarks (`mist`)

Public hardware ledger for `mist` running **official, unmodified MXFP4 + BF16 Mistral 5 checkpoints** on Apple Silicon. Every submitted run is listed with its exact version, backend, probe config, and provenance tier — including regressions, dips, and unverified runs.

Want to add your Mac? See [How to submit](#how-to-submit) or open a [benchmark issue](https://github.com/haseebeqx/mist/issues/new?template=benchmark.md).

## Provenance Tiers

| Badge | Meaning |
| :--- | :--- |
| `owner-measured` | Measured directly by the maintainer on local hardware |
| `community-submitted` | Submitted by a community member via GitHub issue/PR (single run; raw JSON or cross-chip parity may still be pending) |
| `community-reproduced` | Independently reproduced across 2+ submissions with raw JSON and verified deterministic token digest |

---

## Summary Ledger

### `NemoChonk-Nano-95B-A7B-Preview` (95B / 7B active, official unmodified BF16 + MXFP4)

| Mac / SoC | RAM | GPU Cores | Backend | Expert Residency | Prefill (med / max) | Decode (med / max) | Context Sweep | Measured Version | Provenance | Credit / Source |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Apple M5 Max** (`Mac17,7`, 6P+12E) | 128 GiB | *TBD* | `metal4` (Apple10, experimental) | 100.0% (`14336/14336`) | **694.5** / 746.8 tok/s | **60.9** / 63.4 tok/s | `0 → 32K` (`pp=1024, tg=64, reps=3`) | `v0.4.2` | `community-submitted` | [@hokreb](https://github.com/hokreb) · [Issue #2](https://github.com/haseebeqx/mist/issues/2) |
| **Apple M1 Max** (`MacBookPro18,2`, 8P+2E) | 64 GiB | 32 | `metal3` | 82.6% (`11847/14336`) | **377.0** / 387.2 tok/s | **37.5** / 41.1 tok/s | `0 → 32K` (`pp=1024, tg=64, reps=3`) | `v0.7.0` | `owner-measured` | [@haseebeqx](https://github.com/haseebeqx) · [Details](#apple-m1-max-64-gib-macbookpro182--nemochonk-nano-95b-a7b-preview) |

### `NemoChonk-Flash-422B-A24B-Preview` (422B / 24B active, official unmodified BF16 + MXFP4)

| Mac / SoC | RAM | GPU Cores | Backend | Expert Residency | Prefill | Decode | Notes | Measured Version | Provenance | Credit / Source |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :--- |
| **Apple M1 Max** (`MacBookPro18,2`, 8P+2E) | 64 GiB | 32 | `metal3` | 9.3% (`4-pread-shards`) | 45.6 tok/s (`PF-3K`) | **2.31–3.29 tok/s** | Deep-NVMe streaming (`mtp=off`, 5.25 GiB/s SSD) | `v0.2.0` | `owner-measured` | [@haseebeqx](https://github.com/haseebeqx) · [README](README.md#nemochonk-flash-422b-a24b-preview-on-m1-max-64-gib) |

---

## Detailed Community Submissions

### Apple M5 Max (128 GiB, `Mac17,7`) — `NemoChonk-Nano-95B-A7B-Preview`

- **Submitted by:** [@hokreb](https://github.com/hokreb) on 2026-12-30 ([Issue #2](https://github.com/haseebeqx/mist/issues/2))
- **Provenance:** `community-submitted` *(raw JSON, GPU core count, and M1↔M5 greedy output parity check pending)*
- **Measured version:** `mist v0.4.2`
- **Hardware:** Apple M5 Max (`Mac17,7`), 6P+12E CPU, 128.0 GiB RAM, macOS 27.3 (`26C62`)
- **Runtime:** `metal4(Apple M5 Max [MTL4-experimental/unverified+Apple10])` · KV `F32 (all-RAM)` · MTP `MTP-3+Bayes-SVIP` · Experts `14336/14336` (100.0%, `scales-raw`)
- **Probe:** `pp=1024` · `tg=64` · `temp=0.0` · `warmup=512` · `reps=3`

| Context | Instant Prefill | Instant Decode | ms/tok | MTP Acc | PF Hit | DC Hit | SSD (PF / DC) | State | Footprint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | **726.3 tok/s** | **63.4 tok/s** | 15.8 | 72.0% | 93.0% | 100.0% | 2.51 / 0.00 GiB | 80 MiB | 46.7 GiB |
| `2K` | **746.8 tok/s** | **54.4 tok/s** | 18.4 | 57.4% | 97.5% | 100.0% | 0.88 / 0.05 GiB | 125 MiB | 50.3 GiB |
| `4K` | **693.2 tok/s** | **63.0 tok/s** | 15.9 | 67.9% | 98.9% | 100.0% | 0.39 / 0.00 GiB | 215 MiB | 51.6 GiB |
| `8K` | **695.9 tok/s** | **63.4 tok/s** | 15.8 | 73.5% | 99.6% | 100.0% | 0.14 / 0.00 GiB | 395 MiB | 51.2 GiB |
| `16K` | **640.3 tok/s** | **58.8 tok/s** | 17.0 | 62.5% | 99.9% | 100.0% | 0.02 / 0.00 GiB | 755 MiB | 52.2 GiB |
| `32K` | **600.9 tok/s** | **46.8 tok/s** | 21.4 | 79.4% | 100.0% | 100.0% | 0.01 / 0.00 GiB | 1.09 GiB | 53.0 GiB |

*Total `73.8s` · Prefill min/med/max: **600.9 / 694.5 / 746.8 tok/s** · Decode min/med/max: **46.8 / 60.9 / 63.4 tok/s***

**Notes:**
- Recorded on `mist v0.4.2`, prior to the `v0.6.0`–`v0.7.0` Metal 3/4 kernel, M5 NAX prefill, 4-row/SG verify, and `SAM` drafter optimizations.
- First real-hardware execution of `mist`'s `MTL4` + `Apple10` path; completed all 6 frontiers with zero crashes and 100% decode expert residency.
- Decode at `32K` dropped from `63.4` to `46.8 tok/s` (`+5.6 ms/tok`) despite `79.4%` MTP acceptance and `100.0%` decode hit; `v0.6.0`–`v0.7.0` add GPU-bucketed `GpuFullLayer` MTP-3 verify, multi-TG concurrent radix Top-K, and 4-row/SG verify kernels targeting this bottleneck — a `v0.7.0` re-run (plus `MIST_NO_NAX=1` / `MIST_NO_METAL4=1` A/B) is welcome.

### Apple M1 Max (64 GiB, `MacBookPro18,2`) — `NemoChonk-Nano-95B-A7B-Preview`

- **Measured by:** [@haseebeqx](https://github.com/haseebeqx) on 2027-01-02
- **Provenance:** `owner-measured`
- **Measured version:** `mist v0.7.0` (`dac5c27821`)
- **Hardware:** Apple M1 Max (`MacBookPro18,2`), 8P+2E CPU, 32-core GPU, 64.0 GiB RAM, macOS 27.3 (`26C62`)
- **Runtime:** `metal3(Apple M1 Max)` · KV `F32 (RAM ~341K tok)` · MTP `MTP-3+Bayes-SVIP` + `SAM` · Experts `11847/14336` (82.6%, `scales-raw`)
- **Probe:** `pp=1024` · `tg=64` · `temp=0.0` · `warmup=512` · `reps=3` · Token digest: `3166074dbf09f184`

| Context | Instant Prefill | Instant Decode | ms/tok | MTP Acc | PF Hit | DC Hit | SSD (PF / DC) | State | Footprint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | **371.6 tok/s** | **36.7 tok/s** | 27.2 | 68.6% | 93.0% | 100.0% | 2.51 / 0.33 GiB | 80 MiB | 45.6 GiB |
| `2K` | **357.8 tok/s** | **33.8 tok/s** | 29.6 | 56.4% | 93.2% | 100.0% | 2.38 / 0.04 GiB | 125 MiB | 45.6 GiB |
| `4K` | **387.2 tok/s** | **40.6 tok/s** | 24.6 | 67.9% | 92.8% | 100.0% | 2.51 / 0.00 GiB | 215 MiB | 45.6 GiB |
| `8K` | **373.2 tok/s** | **41.1 tok/s** | 24.3 | 73.5% | 93.4% | 100.0% | 2.25 / 0.25 GiB | 395 MiB | 45.6 GiB |
| `16K` | **383.9 tok/s** | **38.3 tok/s** | 26.1 | 64.2% | 93.6% | 100.0% | 2.11 / 0.00 GiB | 755 MiB | 45.6 GiB |
| `32K` | **380.7 tok/s** | **35.0 tok/s** | 28.6 | 79.4% | 95.0% | 100.0% | 1.59 / 0.00 GiB | 1.09 GiB | 45.6 GiB |

*Total `117.5s` · Prefill min/med/max: **357.8 / 377.0 / 387.2 tok/s** (sustained `452.0 tok/s` during `16K → 32K` chunk fill) · Decode min/med/max: **33.8 / 37.5 / 41.1 tok/s***

**Notes:**
- Apples-to-apples probe matching the M5 Max 128 GiB submission above (`pp=1024, tg=64, warmup=512, reps=3`, strict IEEE-754 F32 math and KV).
- Compared to `v0.6.0` on the same machine (archived under [Old Benchmarks](#old-benchmarks)), median decode improved from **34.2 → 37.5 tok/s** (`+9.6%`, peak **41.1 tok/s** at `8K`), minimum decode rose from **29.7 → 33.8 tok/s** (`+13.8%`), and minimum instant prefill rose from **305.1 → 357.8 tok/s** (`+17.3%`) with identical greedy token digest `3166074dbf09f184`.
- `100.0%` decode expert cache hit rate across all 6 frontiers (`0 → 32K`) on 64 GiB unified memory.

---

## Hardware Gaps Wanted

If you own any of the tiers below, a 5–10 minute `mist bench` run fills a real gap in the matrix:

| Target Tier | Why It Matters | Suggested Command |
| :--- | :--- | :--- |
| **32 GiB M1–M5** | Minimum Nano-95B tier (NVMe expert streaming + Tier-2 KV spill) | `mist bench --format markdown --reps 3 --json-out nano-32gb.json` |
| **48 GiB M4/M5 Pro** | Tight memory tier; validates auto-headroom and zero-swap stability | `mist bench --format markdown --reps 3 --json-out nano-48gb.json` |
| **64 GiB M2/M3/M4 Max** | Same-RAM generation scaling vs M1 Max | `mist bench --format markdown --reps 3 --json-out nano-64gb.json` |
| **96–128 GiB M3/M4/M5 Max** | Full all-RAM 1M-context sweep & Metal 3 vs Metal 4 A/B on M5 | `mist bench --1m --format markdown --json-out nano-1m.json` |
| **128–512 GiB Max/Ultra (Flash-422B)** | Interactive Flash-422B throughput and auto MTP-3 acceptance | `mist bench --model mistralai/NemoChonk-Flash-422B-A24B-Preview --format markdown --reps 3 --json-out flash.json` |

---

## How to Submit

1. **Minimize confounds:** Plug in AC power, close other local LLM servers (Ollama, LM Studio, oMLX, llama.cpp) so unified memory isn't contended, and note if Low Power Mode is on.
2. **Run the sweep** (~2–10 minutes depending on chip):
   ```bash
   mist bench --format markdown --reps 3 --json-out mymac.json
   ```
3. **Open a [benchmark issue](https://github.com/haseebeqx/mist/issues/new?template=benchmark.md)** and paste the Markdown output (and drag/attach `mymac.json` if you can).
4. **M5 Metal 4 / NAX vs Metal 3 A/B (optional):** On M5 Macs, you can compare Metal 4 + NAX (default) against Metal 4 without NAX (`MIST_NO_NAX=1 mist bench --format markdown --reps 3 --json-out mymac-m4-nonax.json`) or Direct Metal 3 (`MIST_NO_METAL4=1 mist bench --format markdown --reps 3 --json-out mymac-m3.json`).

---

## Old Benchmarks

Superseded runs archived when newer versions are re-measured on the same hardware. Community submissions whose hardware has not been re-tested on the latest release remain in the active ledger above.

### Apple M1 Max (64 GiB, `MacBookPro18,2`) — `NemoChonk-Nano-95B-A7B-Preview` (`v0.6.0`)

- **Measured by:** [@haseebeqx](https://github.com/haseebeqx) on 2026-12-31
- **Provenance:** `owner-measured`
- **Measured version:** `mist v0.6.0`
- **Hardware:** Apple M1 Max (`MacBookPro18,2`), 8P+2E CPU, 32-core GPU, 64.0 GiB RAM, macOS 27.3 (`26C62`)
- **Runtime:** `metal3(Apple M1 Max)` · KV `F32 (RAM ~341K tok)` · MTP `MTP-3+Bayes-SVIP` + `SAM` · Experts `11847/14336` (82.6%, `scales-raw`)
- **Probe:** `pp=1024` · `tg=64` · `temp=0.0` · `warmup=512` · `reps=3` · Token digest: `3166074dbf09f184`

| Context | Instant Prefill | Instant Decode | ms/tok | MTP Acc | PF Hit | DC Hit | SSD (PF / DC) | State | Footprint |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `0` | **384.3 tok/s** | **38.1 tok/s** | 26.2 | 67.3% | 93.0% | 100.0% | 2.52 / 0.01 GiB | 80 MiB | 46.1 GiB |
| `2K` | **396.7 tok/s** | **32.8 tok/s** | 30.5 | 56.4% | 89.1% | 100.0% | 3.82 / 0.01 GiB | 125 MiB | 45.7 GiB |
| `4K` | **362.8 tok/s** | **33.6 tok/s** | 29.7 | 61.4% | 67.2% | 100.0% | 11.43 / 0.00 GiB | 215 MiB | 45.5 GiB |
| `8K` | **305.1 tok/s** | **34.8 tok/s** | 28.7 | 67.3% | 59.4% | 100.0% | 13.88 / 0.00 GiB | 395 MiB | 44.5 GiB |
| `16K` | **348.5 tok/s** | **29.7 tok/s** | 33.7 | 55.9% | 93.9% | 100.0% | 2.02 / 0.00 GiB | 755 MiB | 44.5 GiB |
| `32K` | **388.2 tok/s** | **35.1 tok/s** | 28.5 | 66.7% | 95.0% | 100.0% | 1.59 / 0.01 GiB | 1.09 GiB | 44.6 GiB |

*Total `119.0s` · Prefill min/med/max: **305.1 / 373.5 / 396.7 tok/s** (sustained `461.6 tok/s` during `16K → 32K` chunk fill) · Decode min/med/max: **29.7 / 34.2 / 38.1 tok/s***

**Notes:**
- Apples-to-apples probe matching the M5 Max 128 GiB submission above (`pp=1024, tg=64, warmup=512, reps=3`, strict IEEE-754 F32 math and KV).
- `100.0%` decode expert cache hit rate across all 6 frontiers (`0 → 32K`), sustaining **35.1 tok/s** decode and **388.2 tok/s** instant prefill at `32K` context on 64 GiB unified memory.
- Standalone `pp=4096` probes on the same machine (`--headroom 16G`): **390.1 tok/s** cold (`11.1%` expert hit, `39.0 GiB` SSD streamed) and **419.2 tok/s** after a 1-token warmup (`24.6%` expert hit), with identical greedy token digest `7bdceee6fd621453`.
