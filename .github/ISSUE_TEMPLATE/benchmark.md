---
name: Benchmark result
about: Share a mist bench run from your Mac
title: "[bench] <chip> <RAM>"
labels: benchmark
---

**Mac:** chip, GPU cores, RAM, macOS version
**mist version:** output of `mist --version`
**Model / flags:** Nano-95B or Flash-422B; MTP on/off, Metal 3/4, anything special

Paste the output of:

```bash
mist bench --format markdown --reps 3
```

<details>
<summary>Raw JSON (optional — drag `mymac.json` in if you can)</summary>

```json
paste or drag JSON here
```
</details>

Anything weird — swap, thermals, crashes, or a number that surprised you:
