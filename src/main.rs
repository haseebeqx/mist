//! `mist` CLI entrypoint: `serve`, `run`, `chat`, `setup`, `train`, and `bench` subcommands.

use std::io::{self, BufRead, IsTerminal, Write};
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};

use mist::bench::format::{
    format_comparison_table, format_ctx_label, format_markdown, format_table_columns,
    format_table_header, format_table_row, format_table_summary,
};
use mist::bench::{
    load_report_json, parse_frontiers, save_report_json, BenchConfig, BenchEvent, BenchReport,
    DEFAULT_FRONTIERS, DEFAULT_PP, DEFAULT_REPS, DEFAULT_SEED, DEFAULT_TG, DEFAULT_WARMUP,
    DEFAULT_WARMUP_DECODE,
};
use mist::engine::{
    default_prefix_cache_dir, EngineConfig, EngineHandle, GenerateEvent, GenerateRequest,
    GenerateStats, PromptInput, SamplingParams,
};
use mist::lora::LoraSpec;
use mist::output::OutputDelta;
use mist::prompt::{split_prompt_with_images, RawChatMessage};
use mist::server::{serve, CorsConfig, HostConfig, ModelAliasSpec, ServerConfig};
use mist::setup::{
    apply_setup, display_path_compact, inspect_all_tools, SetupOptions, SetupOutcome, SetupTool,
    DEFAULT_CONTEXT_WINDOW, DEFAULT_MAX_TOKENS, DEFAULT_SERVER_URL,
};
use mist::state::{PrefixCacheDiskConfig, PrefixCacheWritePolicy};
use mist::tokenizer::{ModelSettings, ReasoningEffort};
use mist::train::{run_lora_training, ActivationDtype, TargetModules, TrainConfig};
use mist::weights::parse_byte_size;

const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
const MIB: f64 = 1024.0 * 1024.0;

#[derive(Debug, Clone, Copy, ValueEnum)]
enum EffortArg {
    Low,
    High,
    Max,
    None,
}

impl From<EffortArg> for ReasoningEffort {
    fn from(value: EffortArg) -> Self {
        match value {
            EffortArg::Low => ReasoningEffort::Low,
            EffortArg::High => ReasoningEffort::High,
            EffortArg::Max => ReasoningEffort::Max,
            EffortArg::None => ReasoningEffort::None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum BenchFormatArg {
    Table,
    Markdown,
    Json,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum ActivationDtypeArg {
    F32,
    Bf16,
}

impl From<ActivationDtypeArg> for ActivationDtype {
    fn from(value: ActivationDtypeArg) -> Self {
        match value {
            ActivationDtypeArg::F32 => ActivationDtype::F32,
            ActivationDtypeArg::Bf16 => ActivationDtype::Bf16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
enum CachePolicyArg {
    WriteBack,
    Selective,
    WriteThrough,
}

impl From<CachePolicyArg> for PrefixCacheWritePolicy {
    fn from(value: CachePolicyArg) -> Self {
        match value {
            CachePolicyArg::WriteBack => PrefixCacheWritePolicy::WriteBack,
            CachePolicyArg::Selective => PrefixCacheWritePolicy::Selective,
            CachePolicyArg::WriteThrough => PrefixCacheWritePolicy::WriteThrough,
        }
    }
}

fn parse_optional_cache_size(flag: &str, raw: Option<&str>) -> Result<Option<u64>> {
    let Some(s) = raw.map(str::trim) else {
        return Ok(None);
    };
    if s.is_empty() || s.eq_ignore_ascii_case("auto") {
        return Ok(None);
    }
    if s.eq_ignore_ascii_case("unlimited") || s.eq_ignore_ascii_case("off") {
        return Ok(Some(u64::MAX));
    }
    if s.eq_ignore_ascii_case("none") || s == "0" {
        return Ok(Some(0));
    }
    let bytes = parse_byte_size(s).with_context(|| format!("invalid {flag} '{s}'"))?;
    Ok(Some(bytes))
}

#[derive(Args, Debug, Clone)]
struct BenchEngineArgs {
    /// Hugging Face handle (`org/model` or `org/model@revision`, resolved from HF cache) or checkpoint path (auto-detected if omitted).
    #[arg(long, value_name = "MODEL_OR_PATH")]
    model: Option<PathBuf>,

    /// Optional Pixtral vision sidecar GGUF (`mmproj-*.gguf`) for GGUF checkpoints (auto-discovered if omitted).
    #[arg(long, value_name = "PATH")]
    mmproj: Option<PathBuf>,

    /// Optional NemoChonk MTP sidecar GGUF (`mtp-*.gguf`) for GGUF checkpoints (auto-discovered if omitted).
    #[arg(long = "mtp-model", value_name = "PATH")]
    mtp_model: Option<PathBuf>,

    /// RAM headroom reserved for macOS & other apps (`auto`, or e.g. `12G`, `16G`, `24G`).
    #[arg(long, default_value = "auto")]
    headroom: String,

    /// Optional runtime LoRA adapter (`[NAME=]PATH[@SCALE]`, PEFT safetensors or GGUF) to apply during benchmarking.
    #[arg(long = "lora", value_name = "SPEC")]
    lora: Option<String>,
}

impl BenchEngineArgs {
    fn into_config(self) -> Result<(EngineConfig, Option<String>)> {
        let headroom_bytes = if self.headroom.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(
                parse_byte_size(&self.headroom)
                    .with_context(|| format!("invalid --headroom '{}'", self.headroom))?,
            )
        };
        let mut loras = Vec::new();
        let mut bench_lora_name = None;
        if let Some(ref raw) = self.lora {
            let spec = LoraSpec::parse(raw)?;
            bench_lora_name = Some(spec.resolved_name()?);
            loras.push(spec);
        }
        Ok((
            EngineConfig {
                model_dir: self.model,
                mmproj_path: self.mmproj,
                mtp_path: self.mtp_model,
                headroom_bytes,
                // Never read from or pollute the user's prefix cache during benchmarking.
                prefix_cache_dir: None,
                prefix_cache_disk: PrefixCacheDiskConfig::default(),
                max_sessions: Some(1),
                loras,
            },
            bench_lora_name,
        ))
    }
}

#[derive(Args, Debug, Clone)]
struct EngineArgs {
    /// Hugging Face handle (`org/model` or `org/model@revision`, resolved from HF cache) or checkpoint path (auto-detected if omitted).
    #[arg(long, value_name = "MODEL_OR_PATH")]
    model: Option<PathBuf>,

    /// Optional Pixtral vision sidecar GGUF (`mmproj-*.gguf`) for GGUF checkpoints (auto-discovered if omitted).
    #[arg(long, value_name = "PATH")]
    mmproj: Option<PathBuf>,

    /// Optional NemoChonk MTP sidecar GGUF (`mtp-*.gguf`) for GGUF checkpoints (auto-discovered if omitted).
    #[arg(long = "mtp-model", value_name = "PATH")]
    mtp_model: Option<PathBuf>,

    /// RAM headroom reserved for macOS & other apps (`auto`, or e.g. `12G`, `16G`, `24G`).
    #[arg(long, default_value = "auto")]
    headroom: String,

    /// Directory for BLAKE3 paged prefix cache (defaults to `~/.cache/mist/prefix-cache`; pass `none` to disable).
    #[arg(long)]
    prefix_cache: Option<String>,

    /// Maximum SSD space for `HiState v3` prefix cache (`auto` = min(64 GiB, 25% of free volume space), `0`/`none` = RAM-only, or e.g. `16G`, `32G`).
    #[arg(long)]
    max_cache_disk: Option<String>,

    /// Rolling 24-hour SSD write budget for `HiState v3` prefix cache (`auto` = 25–200 GiB by drive size, `0`/`none` = RAM-only, `unlimited`, or e.g. `25G`, `50G`).
    #[arg(long)]
    max_cache_disk_writes: Option<String>,

    /// Disk write policy for `HiState v3` prefix cache (`write-back` [default], `selective`, `write-through`).
    #[arg(long, value_enum)]
    prefix_cache_policy: Option<CachePolicyArg>,

    /// Encrypt `HiState v3` SSD cache files with `XChaCha20-Poly1305` AEAD (defaults to an ephemeral OS-CSPRNG key unless `--prefix-cache-key` or `MIST_PREFIX_CACHE_KEY` is set; env fallback `MIST_PREFIX_CACHE_ENCRYPT=1`).
    #[arg(long = "prefix-cache-encrypt")]
    prefix_cache_encrypt: bool,

    /// Encryption key source for `HiState v3` SSD cache (`ephemeral`, `keychain[:ACCOUNT]`, `file:<PATH>`, `env:<VAR>`, `hex:<64-HEX>`, or `passphrase:<TEXT>`; implies `--prefix-cache-encrypt`; falls back to `MIST_PREFIX_CACHE_KEY`).
    #[arg(long = "prefix-cache-key", value_name = "SPEC")]
    prefix_cache_key: Option<String>,

    /// Runtime LoRA adapter(s) to load without duplicating base weights (`[NAME=]PATH[@SCALE]`, PEFT safetensors or GGUF), repeatable.
    #[arg(long = "lora", value_name = "SPEC")]
    loras: Vec<String>,
}

impl EngineArgs {
    fn into_config(self) -> Result<EngineConfig> {
        let headroom_bytes = if self.headroom.eq_ignore_ascii_case("auto") {
            None
        } else {
            Some(
                parse_byte_size(&self.headroom)
                    .with_context(|| format!("invalid --headroom '{}'", self.headroom))?,
            )
        };
        let prefix_cache_dir = match self.prefix_cache.as_deref() {
            Some(s) if s.eq_ignore_ascii_case("none") || s.is_empty() => None,
            Some(s) => Some(PathBuf::from(s)),
            None => default_prefix_cache_dir(),
        };
        let max_disk =
            parse_optional_cache_size("--max-cache-disk", self.max_cache_disk.as_deref())?;
        let max_disk = match max_disk {
            Some(u64::MAX) => Some(0), // `--max-cache-disk off` disables disk cache cleanly
            other => other,
        };
        let max_writes = parse_optional_cache_size(
            "--max-cache-disk-writes",
            self.max_cache_disk_writes.as_deref(),
        )?;
        let prefix_cache_disk = PrefixCacheDiskConfig::from_env_and_overrides_with_encryption(
            max_disk,
            max_writes,
            self.prefix_cache_policy.map(Into::into),
            self.prefix_cache_encrypt,
            self.prefix_cache_key.as_deref(),
        )?;
        let mut loras = Vec::with_capacity(self.loras.len());
        for raw in &self.loras {
            loras.push(LoraSpec::parse(raw)?);
        }
        Ok(EngineConfig {
            model_dir: self.model,
            mmproj_path: self.mmproj,
            mtp_path: self.mtp_model,
            headroom_bytes,
            prefix_cache_dir,
            prefix_cache_disk,
            max_sessions: None,
            loras,
        })
    }
}

#[derive(Parser, Debug)]
#[command(
    name = "mist",
    version,
    about = "Lossless Apple Silicon inference engine & OpenAI/Anthropic-compatible HTTP server for MXFP4 Mistral"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    /// Start the OpenAI/Anthropic-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/v1/memory/release`, `/health`).
    Serve {
        #[command(flatten)]
        engine: EngineArgs,

        /// Bind address.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Bind port.
        #[arg(long, default_value_t = 8080)]
        port: u16,

        /// Optional API key required on `/v1/*` endpoints (`Authorization: Bearer <KEY>` or `x-api-key: <KEY>`); falls back to `MIST_API_KEY` env var when unset.
        #[arg(long, value_name = "KEY")]
        api_key: Option<String>,

        /// Allowed CORS origin(s) (`http(s)://...`, desktop/extension schemes like `tauri://localhost`, `*`, or `none`/`off`), repeatable or comma-separated; falls back to `MIST_CORS_ORIGIN` env var (default `*`). Unlisted origins are rejected with 403.
        #[arg(long = "cors-origin", value_name = "ORIGIN")]
        cors_origin: Vec<String>,

        /// Allowed `Host` header(s) for DNS-rebinding protection (`<HOST[:PORT]>` or `*`), repeatable or comma-separated; falls back to `MIST_ALLOWED_HOSTS` (defaults to loopback-only when bound to `127.0.0.1`/`::1`/`localhost`).
        #[arg(long = "allowed-host", value_name = "HOST")]
        allowed_host: Vec<String>,

        /// Model alias(es) exposed on `/v1/models` and routed on `/v1/*` (`ALIAS` -> base model, or `ALIAS=TARGET` -> base/LoRA), repeatable or comma-separated (e.g. `--model-alias claude-sonnet-4-5 --model-alias gpt-4o`); falls back to `MIST_MODEL_ALIASES`.
        #[arg(long = "model-alias", value_name = "ALIAS[=TARGET]")]
        model_alias: Vec<String>,

        /// Maximum concurrent active sessions (auto-calibrated by RAM & expert residency if omitted: 4 on Deep-NVMe/<=40G, 8 on 48-96G, 16 on 128G+).
        #[arg(long)]
        max_sessions: Option<usize>,
    },

    /// Run a one-shot prompt (supports text and `--image` multimodal inputs).
    Run {
        #[command(flatten)]
        engine: EngineArgs,

        /// Prompt text (use `<image>` placeholders to interleave `--image` inputs).
        prompt: String,

        /// Optional image input (local path or `data:image/...;base64,...`), repeatable.
        #[arg(short = 'i', long = "image", value_name = "PATH")]
        images: Vec<String>,

        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,

        /// Maximum tokens to generate.
        #[arg(short = 'n', long, default_value_t = 1024)]
        max_tokens: usize,

        /// Sampling temperature (`0` = deterministic greedy).
        #[arg(long, default_value_t = 0.0)]
        temp: f32,

        /// Reasoning effort level.
        #[arg(long, value_enum, default_value_t = EffortArg::Low)]
        reasoning_effort: EffortArg,

        /// Hide `[THINK]...[/THINK]` reasoning output.
        #[arg(long)]
        hide_thinking: bool,

        /// Print throughput & cache statistics to stderr.
        #[arg(long)]
        stats: bool,
    },

    /// Start an interactive multi-turn chat REPL (`/image <PATH>`, `/reset`, `/quit`).
    Chat {
        #[command(flatten)]
        engine: EngineArgs,

        /// Optional system prompt.
        #[arg(long)]
        system: Option<String>,

        /// Maximum tokens per turn.
        #[arg(short = 'n', long, default_value_t = 1024)]
        max_tokens: usize,

        /// Sampling temperature (`0` = deterministic greedy).
        #[arg(long, default_value_t = 0.0)]
        temp: f32,

        /// Reasoning effort level.
        #[arg(long, value_enum, default_value_t = EffortArg::Low)]
        reasoning_effort: EffortArg,

        /// Hide `[THINK]...[/THINK]` reasoning output.
        #[arg(long)]
        hide_thinking: bool,

        /// Print throughput & cache statistics after each turn.
        #[arg(long)]
        stats: bool,
    },

    /// Benchmark instantaneous prefill & decode across context frontiers (for M1–M5 regression tracking).
    Bench {
        #[command(flatten)]
        engine: BenchEngineArgs,

        /// Comma-separated context depths to benchmark (supports K/M suffixes, default `0,2k,4k,8k,16k,32k`).
        #[arg(long, conflicts_with = "full_context")]
        frontiers: Option<String>,

        /// Sweep the full power-of-two context ladder all the way up to 1M (`max_context`) tokens (`0, 2K, 4K, ..., 512K, ~1M`).
        #[arg(long = "1m", visible_alias = "full-context")]
        full_context: bool,

        /// Prefill probe length (tokens) measured at each frontier `[d, d + pp)`.
        #[arg(long, default_value_t = DEFAULT_PP)]
        pp: usize,

        /// Decode probe length (timed generated tokens) measured at each frontier.
        #[arg(long, default_value_t = DEFAULT_TG)]
        tg: usize,

        /// Warmup prefill tokens before frontier 0 (`0` = cold start without warmup).
        #[arg(long, default_value_t = DEFAULT_WARMUP)]
        warmup: usize,

        /// Decode probe repetitions per frontier (reports median when > 1).
        #[arg(long, default_value_t = DEFAULT_REPS)]
        reps: usize,

        /// Sampling temperature (`0` = deterministic greedy `L-Exact`).
        #[arg(long, default_value_t = 0.0)]
        temp: f32,

        /// Deterministic RNG seed.
        #[arg(long, default_value_t = DEFAULT_SEED)]
        seed: u64,

        /// Optional text file to tokenize as the benchmark prompt corpus (defaults to built-in technical corpus).
        #[arg(long)]
        prompt_file: Option<PathBuf>,

        /// Output format (`table`, `markdown`, or `json`).
        #[arg(long, value_enum, default_value_t = BenchFormatArg::Table)]
        format: BenchFormatArg,

        /// Number of concurrent sessions to benchmark (`1` = standard context-frontier sweep;
        /// `>= 2` = concurrent continuous batching / `mtp_batch` / CoW prefix benchmark).
        #[arg(long, default_value_t = 1)]
        concurrency: usize,

        /// Shared prompt prefix length in approximate tokens for `--concurrency >= 2`
        /// (`0` = independent prompts; e.g. `1024` or `2048` exercises single-flight coalescing + CoW KV).
        #[arg(long, default_value_t = 0)]
        shared_prefix: usize,

        /// Skip the `B == 1` bit-exact cross-concurrency parity check when `--concurrency >= 2` and `--temp 0`.
        #[arg(long)]
        no_parity: bool,

        /// Optional path to write the full JSON benchmark report (can be combined with any `--format`).
        #[arg(long)]
        json_out: Option<PathBuf>,

        /// Optional baseline JSON report path to compare against for regression tracking.
        #[arg(long)]
        compare: Option<PathBuf>,
    },

    /// Fine-tune a PEFT LoRA adapter natively on Apple Silicon Metal 3/4 (Unsloth-style manual backward + Cut Cross-Entropy).
    Train {
        /// Hugging Face handle (`org/model` or `org/model@revision`, resolved from HF cache) or checkpoint path (auto-detected if omitted).
        #[arg(long, value_name = "MODEL_OR_PATH")]
        model: Option<PathBuf>,

        /// RAM headroom reserved for macOS & other apps (`auto`, or e.g. `12G`, `16G`, `24G`).
        #[arg(long, default_value = "auto")]
        headroom: String,

        /// Training JSONL dataset (`messages`, `prompt`+`completion`, `instruction`+`output`, or `text`).
        #[arg(long, value_name = "PATH")]
        dataset: PathBuf,

        /// Optional validation JSONL dataset.
        #[arg(long, value_name = "PATH")]
        eval_dataset: Option<PathBuf>,

        /// Output directory for PEFT `adapter_model.safetensors`, `adapter_config.json`, and checkpoints.
        #[arg(short = 'o', long, value_name = "DIR")]
        output_dir: PathBuf,

        /// Optional checkpoint directory to strictly resume weights, AdamW moments, and step counter from.
        #[arg(long, value_name = "DIR")]
        resume_from: Option<PathBuf>,

        /// Optional PEFT adapter directory to initialize LoRA weights from with fresh AdamW moments and schedule (for continuing training, changing LR/epochs/dataset, or starting from external PEFT adapters; mutually exclusive with `--resume-from`).
        #[arg(long, value_name = "DIR")]
        init_from: Option<PathBuf>,

        /// LoRA rank `r`.
        #[arg(long, default_value_t = 16)]
        rank: usize,

        /// LoRA scaling `alpha` (defaults to `2 * rank` if omitted).
        #[arg(long)]
        alpha: Option<f32>,

        /// Use Rank-Stabilized LoRA scaling (`alpha / sqrt(r)` instead of `alpha / r`).
        #[arg(long)]
        rslora: bool,

        /// Target module preset (`all-trunk`, `attn-only`, `moe-trunk`) or comma-separated list (`q_proj,k_proj,v_proj,o_proj,b_proj,a_proj,g_proj,dense_w1,dense_w2,down_proj,up_proj,shared_w1,shared_w2,lm_head`).
        #[arg(long, default_value = "all-trunk")]
        target_modules: String,

        /// Also attach a trainable LoRA adapter to the output LM head (`262,144` vocab).
        #[arg(long)]
        train_lm_head: bool,

        /// Maximum sequence length per packed microbatch (v1 supports `<= 2048`).
        #[arg(long, default_value_t = 2048)]
        seq_len: usize,

        /// Pack multiple examples into each sequence with strict `doc_id` boundary isolation in GDP & DSA.
        #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
        pack: bool,

        /// Compute loss on prompt/user tokens in addition to assistant turns (default: assistant-only masking).
        #[arg(long)]
        train_on_inputs: bool,

        /// Precision for checkpointed block-input activations (`f32` exact, or `bf16` to save ~1.4 GiB on Nano-95B at `--seq-len 2048`; savings scale linearly with `--seq-len`).
        #[arg(long, value_enum, default_value_t = ActivationDtypeArg::F32)]
        activation_dtype: ActivationDtypeArg,

        /// Number of training epochs.
        #[arg(long, default_value_t = 3)]
        epochs: usize,

        /// Optional hard cap on optimizer steps (overrides `--epochs` if reached sooner).
        #[arg(long)]
        max_steps: Option<usize>,

        /// Gradient accumulation microbatches per optimizer step.
        #[arg(long, default_value_t = 4)]
        grad_accum: usize,

        /// Peak AdamW learning rate.
        #[arg(long, default_value_t = 2e-4)]
        lr: f32,

        /// Minimum cosine-annealed learning rate.
        #[arg(long, default_value_t = 0.0)]
        min_lr: f32,

        /// Linear warmup fraction of total steps (`0.0..0.5`).
        #[arg(long, default_value_t = 0.05)]
        warmup_ratio: f32,

        /// Decoupled AdamW weight decay.
        #[arg(long, default_value_t = 0.01)]
        weight_decay: f32,

        /// Global L2 gradient clipping threshold (`0` disables clipping).
        #[arg(long, default_value_t = 1.0)]
        max_grad_norm: f32,

        /// Save an intermediate PEFT + optimizer checkpoint every N optimizer steps (`0` disables intermediate saves).
        #[arg(long, default_value_t = 100)]
        save_steps: usize,

        /// Also save the best validation-loss checkpoint to `<output-dir>/best/` (requires `--eval-dataset`).
        #[arg(long)]
        save_best: bool,

        /// Run validation every N optimizer steps when `--eval-dataset` is provided (`0` runs final eval only).
        #[arg(long, default_value_t = 50)]
        eval_steps: usize,

        /// Log training progress every N optimizer steps.
        #[arg(long, default_value_t = 1)]
        log_steps: usize,

        /// Print per-step stage timing breakdown (`fwd`, `bwd`, `cce`, `opt`, `eval`, `save`) in training logs.
        #[arg(long)]
        profile: bool,

        /// Deterministic RNG seed for LoRA init and epoch shuffling.
        #[arg(long, default_value_t = 42)]
        seed: u64,
    },

    /// Add or remove `mist` provider configurations in external coding tools (`pi`, `vibe`, `opencode`, `codex`, `hermes`, `openclaw`, `claude`) without launching them.
    Setup {
        /// Tool(s) to configure (`pi`, `vibe`, `opencode`, `codex`, `hermes`, `openclaw`, `claude`). Omit to list status or pick interactively.
        #[arg(value_name = "TOOL")]
        tools: Vec<String>,

        /// Base URL of your `mist serve` server (normalized automatically with or without `/v1`).
        #[arg(long, default_value = DEFAULT_SERVER_URL, value_name = "URL")]
        url: String,

        /// Model ID(s) to register (`nano`, `flash`, or any HF/GGUF/LoRA/alias model ID), repeatable or comma-separated. Defaults to both official Mistral 5 models.
        #[arg(long = "model", value_name = "ID")]
        models: Vec<String>,

        /// Optional API key or `$ENV_VAR` reference (defaults to local placeholder where required).
        #[arg(long, value_name = "KEY")]
        api_key: Option<String>,

        /// Context window length to advertise to the client.
        #[arg(long, default_value_t = DEFAULT_CONTEXT_WINDOW, value_name = "TOKENS")]
        context_window: usize,

        /// Maximum output tokens to advertise to the client.
        #[arg(long, default_value_t = DEFAULT_MAX_TOKENS, value_name = "TOKENS")]
        max_tokens: usize,

        /// Override the target config file path (requires a single tool; e.g. `.claude/settings.local.json`).
        #[arg(long, value_name = "PATH")]
        config: Option<PathBuf>,

        /// Also set `mist` as the tool's default/active model where supported (`vibe`, `opencode`, `codex`, `hermes`, `openclaw`).
        #[arg(long)]
        default: bool,

        /// Preview the resulting configuration without modifying disk.
        #[arg(long)]
        dry_run: bool,

        /// Remove `mist`'s entries from the tool's config file while preserving all other settings.
        #[arg(long)]
        remove: bool,

        /// List all supported tools and their current configuration status without prompting.
        #[arg(long)]
        list: bool,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Serve {
            engine,
            host,
            port,
            api_key,
            cors_origin,
            allowed_host,
            model_alias,
            max_sessions,
        } => {
            let cors_raw = if cors_origin.is_empty() {
                std::env::var("MIST_CORS_ORIGIN")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .into_iter()
                    .collect::<Vec<_>>()
            } else {
                cors_origin
            };
            let cors = CorsConfig::parse_origins(&cors_raw)?;

            let hosts_raw = if allowed_host.is_empty() {
                std::env::var("MIST_ALLOWED_HOSTS")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .into_iter()
                    .collect::<Vec<_>>()
            } else {
                allowed_host
            };
            let allowed_hosts = HostConfig::parse_hosts(&hosts_raw, &host)?;

            let aliases_raw = if model_alias.is_empty() {
                std::env::var("MIST_MODEL_ALIASES")
                    .ok()
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .into_iter()
                    .collect::<Vec<_>>()
            } else {
                model_alias
            };
            let model_aliases = ModelAliasSpec::parse_many(&aliases_raw)?;

            let mut cfg = engine.into_config()?;
            cfg.max_sessions = max_sessions;
            let resolved_api_key = api_key
                .or_else(|| std::env::var("MIST_API_KEY").ok())
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            let handle = EngineHandle::spawn(cfg)?;
            print_startup_banner(&handle);
            let res = serve(
                handle.clone(),
                ServerConfig {
                    host,
                    port,
                    api_key: resolved_api_key,
                    cors,
                    allowed_hosts,
                    model_aliases,
                },
            )
            .await;
            handle.shutdown();
            res
        }
        Command::Run {
            engine,
            prompt,
            images,
            system,
            max_tokens,
            temp,
            reasoning_effort,
            hide_thinking,
            stats,
        } => {
            let cfg = engine.into_config()?;
            let first_lora_name = cfg.loras.first().map(|s| s.resolved_name()).transpose()?;
            let handle = EngineHandle::spawn(cfg)?;
            if stats {
                print_startup_banner(&handle);
            }
            let active_lora = first_lora_name.as_deref().and_then(|n| handle.get_lora(n));
            let parts = split_prompt_with_images(&prompt, &images)?;
            let req = GenerateRequest {
                input: PromptInput::Chat {
                    messages: vec![RawChatMessage::user(parts)],
                    system,
                    tools_json: None,
                    settings: ModelSettings {
                        reasoning_effort: reasoning_effort.into(),
                        json_schema: None,
                    },
                },
                sampling: SamplingParams {
                    max_tokens,
                    temperature: temp,
                    ..SamplingParams::default()
                },
                use_session_state: false,
                log_vision: stats,
                lora: active_lora,
            };
            let gen_stats = stream_to_stdout(&handle, req, hide_thinking).await?;
            println!();
            if stats {
                print_stats(&gen_stats);
            }
            handle.shutdown();
            Ok(())
        }
        Command::Chat {
            engine,
            system,
            max_tokens,
            temp,
            reasoning_effort,
            hide_thinking,
            stats,
        } => {
            let cfg = engine.into_config()?;
            let handle = EngineHandle::spawn(cfg)?;
            print_startup_banner(&handle);
            run_chat_repl(
                &handle,
                system,
                max_tokens,
                temp,
                reasoning_effort.into(),
                hide_thinking,
                stats,
            )
            .await?;
            handle.shutdown();
            Ok(())
        }
        Command::Train {
            model,
            headroom,
            dataset,
            eval_dataset,
            output_dir,
            resume_from,
            init_from,
            rank,
            alpha,
            rslora,
            target_modules,
            train_lm_head,
            seq_len,
            pack,
            train_on_inputs,
            activation_dtype,
            epochs,
            max_steps,
            grad_accum,
            lr,
            min_lr,
            warmup_ratio,
            weight_decay,
            max_grad_norm,
            save_steps,
            save_best,
            eval_steps,
            log_steps,
            profile,
            seed,
        } => {
            let headroom_bytes = if headroom.eq_ignore_ascii_case("auto") {
                None
            } else {
                Some(
                    parse_byte_size(&headroom)
                        .with_context(|| format!("invalid --headroom '{headroom}'"))?,
                )
            };
            let targets = TargetModules::parse(&target_modules, train_lm_head)?;
            let eff_alpha = alpha.unwrap_or((rank * 2) as f32);
            let cfg = TrainConfig {
                model_dir: model,
                headroom_bytes,
                dataset_path: dataset,
                eval_dataset_path: eval_dataset,
                output_dir,
                resume_from,
                init_from,
                rank,
                alpha: eff_alpha,
                use_rslora: rslora,
                target_modules: targets,
                seq_len,
                pack,
                train_on_inputs,
                act_dtype: activation_dtype.into(),
                epochs,
                max_steps,
                grad_accum_steps: grad_accum,
                lr,
                min_lr,
                warmup_ratio,
                weight_decay,
                max_grad_norm,
                save_steps,
                save_best,
                eval_steps,
                log_steps,
                profile,
                seed,
            };
            let cancel = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let cancel_sig = std::sync::Arc::clone(&cancel);
            tokio::spawn(async move {
                if tokio::signal::ctrl_c().await.is_ok() {
                    cancel_sig.store(true, std::sync::atomic::Ordering::Relaxed);
                }
            });
            let _report = tokio::task::spawn_blocking(move || run_lora_training(cfg, cancel))
                .await
                .context("training task panicked")??;
            Ok(())
        }
        Command::Bench {
            engine,
            frontiers,
            full_context,
            pp,
            tg,
            warmup,
            reps,
            temp,
            seed,
            prompt_file,
            format,
            concurrency,
            shared_prefix,
            no_parity,
            json_out,
            compare,
        } => {
            if concurrency == 0 {
                bail!("--concurrency must be >= 1");
            }
            if concurrency >= 2 {
                if tg == 0 {
                    bail!("--tg must be >= 1");
                }
                let (mut engine_cfg, bench_lora_name) = engine.into_config()?;
                engine_cfg.max_sessions = Some(concurrency.clamp(2, 32));
                let handle = EngineHandle::spawn(engine_cfg)?;
                let res = run_concurrent_bench_cli(
                    &handle,
                    concurrency,
                    shared_prefix,
                    tg,
                    warmup,
                    temp.max(0.0),
                    seed,
                    bench_lora_name.as_deref(),
                    !no_parity && temp <= 0.0,
                    json_out,
                )
                .await;
                handle.shutdown();
                return res;
            }
            let frontier_list = if full_context {
                Vec::new()
            } else {
                parse_frontiers(frontiers.as_deref().unwrap_or(DEFAULT_FRONTIERS))?
            };
            if pp == 0 {
                bail!("--pp must be >= 1");
            }
            if tg == 0 {
                bail!("--tg must be >= 1");
            }
            if reps == 0 {
                bail!("--reps must be >= 1");
            }
            if let Some(ref p) = prompt_file {
                if !p.exists() {
                    bail!("--prompt-file '{}' does not exist", p.display());
                }
            }
            let baseline = match compare {
                Some(ref path) => Some(load_report_json(path)?),
                None => None,
            };

            let (engine_cfg, bench_lora_name) = engine.into_config()?;
            let bench_cfg = BenchConfig {
                frontiers: frontier_list,
                full_context,
                pp,
                tg,
                warmup_tokens: warmup,
                warmup_decode: if warmup > 0 { DEFAULT_WARMUP_DECODE } else { 0 },
                temperature: temp.max(0.0),
                seed,
                reps,
                prompt_file,
                lora_name: bench_lora_name,
            };

            let handle = EngineHandle::spawn(engine_cfg)?;
            let res = run_bench_cli(&handle, bench_cfg, format, json_out, baseline).await;
            handle.shutdown();
            res
        }
        Command::Setup {
            tools,
            url,
            models,
            api_key,
            context_window,
            max_tokens,
            config,
            default,
            dry_run,
            remove,
            list,
        } => {
            let opts = SetupOptions {
                url,
                models,
                api_key,
                context_window,
                max_tokens,
                config_path: config,
                set_default: default,
                dry_run,
                remove,
            };
            run_setup_cli(&tools, &opts, list)
        }
    }
}

fn run_setup_cli(raw_tools: &[String], opts: &SetupOptions, list_only: bool) -> Result<()> {
    if list_only || raw_tools.is_empty() {
        let entries = inspect_all_tools()?;
        print_setup_status_table(&entries);
        if list_only || !io::stdin().is_terminal() {
            return Ok(());
        }

        let action = if opts.remove {
            "remove `mist` from"
        } else {
            "configure"
        };
        print!(
            "\nSelect tool(s) to {action} (number or name, comma/space-separated, Enter to quit): "
        );
        io::stdout().flush()?;

        let mut line = String::new();
        if io::stdin().lock().read_line(&mut line)? == 0 {
            return Ok(());
        }
        let tokens: Vec<&str> = line
            .split(|c: char| c.is_whitespace() || c == ',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if tokens.is_empty() {
            return Ok(());
        }

        let mut selected = Vec::new();
        for tok in tokens {
            let tool = if let Ok(idx) = tok.parse::<usize>() {
                if idx == 0 || idx > entries.len() {
                    bail!("selection '{idx}' out of range (1..={})", entries.len());
                }
                entries[idx - 1].tool
            } else {
                SetupTool::parse(tok)?
            };
            if !selected.contains(&tool) {
                selected.push(tool);
            }
        }
        return run_setup_for_tools(&selected, opts);
    }

    let mut selected = Vec::with_capacity(raw_tools.len());
    for raw in raw_tools {
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let tool = SetupTool::parse(trimmed)?;
            if !selected.contains(&tool) {
                selected.push(tool);
            }
        }
    }
    if selected.is_empty() {
        bail!("no valid tool specified");
    }
    run_setup_for_tools(&selected, opts)
}

fn run_setup_for_tools(tools: &[SetupTool], opts: &SetupOptions) -> Result<()> {
    if opts.config_path.is_some() && tools.len() > 1 {
        bail!("--config <PATH> can only be used with a single tool at a time");
    }
    for (idx, &tool) in tools.iter().enumerate() {
        if idx > 0 {
            println!();
        }
        let outcome = apply_setup(tool, opts)?;
        print_setup_outcome(&outcome, opts.remove);
    }
    Ok(())
}

fn print_setup_status_table(entries: &[mist::setup::ToolStatusEntry]) {
    println!("Supported tools (configuration only — mist never launches external tools):\n");
    println!(
        "  {:<3} {:<10} {:<14} {:<36} DESCRIPTION",
        "#", "TOOL", "STATUS", "CONFIG PATH"
    );
    println!("  {}", "-".repeat(96));
    for (i, entry) in entries.iter().enumerate() {
        let compact_path = display_path_compact(&entry.config_path);
        println!(
            "  {:<3} {:<10} {:<14} {:<36} {}",
            i + 1,
            entry.tool.id(),
            entry.status.label(),
            compact_path,
            entry.tool.summary()
        );
    }
    println!(
        "\nUsage: mist setup <tool> [--url URL] [--model nano|flash|ID] [--default] [--dry-run] [--remove]"
    );
}

fn print_setup_outcome(outcome: &SetupOutcome, is_remove: bool) {
    let path_str = display_path_compact(&outcome.config_path);
    if outcome.dry_run {
        if is_remove {
            if !outcome.removed {
                println!(
                    "[dry-run] No `mist` configuration found in {} ({path_str}).",
                    outcome.tool.display_name()
                );
                return;
            }
            println!(
                "[dry-run] Would remove `mist` from {} ({path_str}):\n",
                outcome.tool.display_name()
            );
        } else {
            println!(
                "[dry-run] Would write {} ({path_str}):\n",
                outcome.tool.display_name()
            );
        }
        if outcome.rendered.is_empty() {
            println!("(file would be empty)");
        } else {
            print!("{}", outcome.rendered);
        }
        return;
    }

    if is_remove {
        if outcome.changed {
            println!(
                "Removed `mist` configuration from {} ({path_str}).",
                outcome.tool.display_name()
            );
        } else {
            println!(
                "No `mist` configuration found in {} ({path_str}).",
                outcome.tool.display_name()
            );
        }
        return;
    }

    if !outcome.existed_before {
        println!(
            "Created {} configuration for `mist` at {path_str}.",
            outcome.tool.display_name()
        );
    } else if outcome.changed {
        println!(
            "Updated {} configuration for `mist` at {path_str}.",
            outcome.tool.display_name()
        );
    } else {
        println!(
            "{} configuration at {path_str} is already up to date.",
            outcome.tool.display_name()
        );
    }

    if !outcome.models.is_empty() {
        let ids = outcome
            .models
            .iter()
            .map(|m| m.id.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        println!("  Models: {ids}");
    }
    if !outcome.usage_hint.is_empty() {
        for line in outcome.usage_hint.lines() {
            println!("  {line}");
        }
    }
}

fn print_startup_banner(handle: &EngineHandle) {
    let info = handle.model_info();
    let pct = if info.total_experts > 0 {
        100.0 * info.est_cached_experts as f64 / info.total_experts as f64
    } else {
        100.0
    };
    eprintln!(
        "[mist] loaded {} in {:.2}s | backend={} | mtp={} | vision={} | max_sessions={}",
        info.id,
        info.load_secs,
        info.backend,
        if info.has_mtp {
            "MTP-3+Bayes-SVIP"
        } else {
            "off"
        },
        if info.has_vision { "on-demand" } else { "none" },
        info.max_sessions,
    );
    eprintln!(
        "[mist] memory: RAM={:.1} GiB, headroom={:.1} GiB | trunk={:.2} GiB | experts={:.2} GiB (~{}/{} = {:.1}%, {})",
        info.total_ram_bytes as f64 / GIB,
        info.headroom_bytes as f64 / GIB,
        info.trunk_bytes as f64 / GIB,
        info.expert_budget_bytes as f64 / GIB,
        info.est_cached_experts,
        info.total_experts,
        pct,
        info.scale_mode,
    );
    let storage = handle.storage_stats();
    if storage.disk_cache_enabled {
        let budget_str = match storage.disk_write_budget_24h_bytes {
            Some(b) => format!(
                "{:.1} GiB (24h used {:.2} GiB)",
                b as f64 / GIB,
                storage.disk_writes_24h_bytes as f64 / GIB
            ),
            None => format!(
                "unlimited (24h used {:.2} GiB)",
                storage.disk_writes_24h_bytes as f64 / GIB
            ),
        };
        let enc_str = match storage.encryption_mode.as_deref() {
            Some(mode) => format!(", encrypted: {mode}"),
            None => String::new(),
        };
        eprintln!(
            "[mist] cache:  HiState v3 ({}{enc_str}) | RAM={:.0} MiB | disk<={:.1} GiB | write_budget={budget_str}",
            storage.write_policy.as_str(),
            storage.ram_cache_cap_bytes as f64 / MIB,
            storage.disk_quota_bytes as f64 / GIB,
        );
    } else {
        eprintln!(
            "[mist] cache:  HiState v3 RAM-only ({:.0} MiB, 0 disk writes)",
            storage.ram_cache_cap_bytes as f64 / MIB,
        );
    }
}

async fn stream_to_stdout(
    handle: &EngineHandle,
    req: GenerateRequest,
    hide_thinking: bool,
) -> Result<GenerateStats> {
    let mut rx = handle.generate(req)?;
    let mut stdout = io::stdout();
    let mut in_reasoning = false;

    while let Some(ev) = rx.recv().await {
        match ev {
            GenerateEvent::Started(_) => {}
            GenerateEvent::Delta(delta) => match delta {
                OutputDelta::Reasoning(s) => {
                    if !hide_thinking {
                        if !in_reasoning {
                            print!("[THINK]");
                            in_reasoning = true;
                        }
                        print!("{s}");
                        stdout.flush()?;
                    }
                }
                OutputDelta::Content(s) | OutputDelta::ContentLogprobs { text: s, .. } => {
                    if in_reasoning && !hide_thinking {
                        print!("[/THINK]");
                        in_reasoning = false;
                    }
                    print!("{s}");
                    stdout.flush()?;
                }
                OutputDelta::ToolCall(tc) => {
                    if in_reasoning && !hide_thinking {
                        print!("[/THINK]");
                        in_reasoning = false;
                    }
                    print!("[TOOL_CALLS]{}[ARGS]{}", tc.name, tc.arguments);
                    stdout.flush()?;
                }
            },
            GenerateEvent::Done(stats) => {
                if in_reasoning && !hide_thinking {
                    print!("[/THINK]");
                    stdout.flush()?;
                }
                return Ok(stats);
            }
            GenerateEvent::Error(msg) => anyhow::bail!(msg),
        }
    }
    anyhow::bail!("engine stream terminated unexpectedly")
}

async fn run_chat_repl(
    handle: &EngineHandle,
    system: Option<String>,
    max_tokens: usize,
    temp: f32,
    effort: ReasoningEffort,
    hide_thinking: bool,
    stats: bool,
) -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut pending_images: Vec<String> = Vec::new();
    let loaded = handle.list_loras();
    let mut active_lora_name: Option<String> = loaded.first().map(|l| l.name.clone());

    if let Some(ref name) = active_lora_name {
        eprintln!(
            "[mist] interactive chat ready (active LoRA: '{name}'). Commands: /lora <NAME|base>, /image <PATH>, /reset, /quit"
        );
    } else {
        eprintln!(
            "[mist] interactive chat ready. Commands: /lora <NAME|base>, /image <PATH>, /reset, /quit"
        );
    }

    loop {
        print!("\n> ");
        stdout.flush()?;
        let mut line = String::new();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let msg = line.trim();
        if msg.is_empty() {
            continue;
        }
        if msg == "/quit" || msg == "/exit" {
            break;
        }
        if msg == "/reset" {
            handle.reset_session()?;
            pending_images.clear();
            eprintln!("[mist] session reset");
            continue;
        }
        if msg == "/lora" {
            let names: Vec<String> = handle.list_loras().into_iter().map(|l| l.name).collect();
            let cur = active_lora_name.as_deref().unwrap_or("base");
            eprintln!(
                "[mist] active LoRA: {cur} | loaded: {}",
                if names.is_empty() {
                    "(none)".to_string()
                } else {
                    names.join(", ")
                }
            );
            continue;
        }
        if let Some(rest) = msg.strip_prefix("/lora ") {
            let target = rest.trim();
            if target.eq_ignore_ascii_case("base")
                || target.eq_ignore_ascii_case("none")
                || target.eq_ignore_ascii_case("off")
            {
                active_lora_name = None;
                handle.reset_session()?;
                eprintln!("[mist] switched to base model (session reset)");
            } else if handle.get_lora(target).is_some() {
                active_lora_name = Some(target.to_string());
                handle.reset_session()?;
                eprintln!("[mist] switched to LoRA '{target}' (session reset)");
            } else {
                eprintln!("[mist] LoRA '{target}' is not loaded; pass `--lora` at startup");
            }
            continue;
        }
        let active_lora = active_lora_name.as_deref().and_then(|n| handle.get_lora(n));
        if let Some(rest) = msg.strip_prefix("/image ") {
            let rest = rest.trim();
            if rest.is_empty() {
                eprintln!("[mist] usage: /image <PATH> [optional prompt]");
                continue;
            }
            let (src, inline_prompt) = match rest.split_once(char::is_whitespace) {
                Some((p, q)) if !q.trim().is_empty() => (p.trim(), Some(q.trim())),
                _ => (rest, None),
            };
            pending_images.push(src.to_string());
            if let Some(prompt_text) = inline_prompt {
                let imgs = std::mem::take(&mut pending_images);
                let req = GenerateRequest {
                    input: PromptInput::InteractiveTurn {
                        text: prompt_text.to_string(),
                        images: imgs,
                        system: system.clone(),
                        settings: ModelSettings {
                            reasoning_effort: effort,
                            json_schema: None,
                        },
                    },
                    sampling: SamplingParams {
                        max_tokens,
                        temperature: temp,
                        ..SamplingParams::default()
                    },
                    use_session_state: true,
                    log_vision: stats,
                    lora: active_lora,
                };
                let gen_stats = stream_to_stdout(handle, req, hide_thinking).await?;
                println!();
                if stats {
                    print_stats(&gen_stats);
                }
            } else {
                eprintln!(
                    "[mist] queued image #{} ({}); enter your prompt next.",
                    pending_images.len(),
                    src
                );
            }
            continue;
        }

        let imgs = std::mem::take(&mut pending_images);
        let req = GenerateRequest {
            input: PromptInput::InteractiveTurn {
                text: msg.to_string(),
                images: imgs,
                system: system.clone(),
                settings: ModelSettings {
                    reasoning_effort: effort,
                    json_schema: None,
                },
            },
            sampling: SamplingParams {
                max_tokens,
                temperature: temp,
                ..SamplingParams::default()
            },
            use_session_state: true,
            log_vision: stats,
            lora: active_lora,
        };
        let gen_stats = stream_to_stdout(handle, req, hide_thinking).await?;
        println!();
        if stats {
            print_stats(&gen_stats);
        }
    }

    Ok(())
}

fn print_stats(s: &GenerateStats) {
    let pf_tps = s.prompt_tokens as f64 / s.prefill_secs.max(1e-9);
    let dec_steps = s.completion_tokens.saturating_sub(1);
    let dec_tps = if dec_steps > 0 {
        dec_steps as f64 / s.decode_secs.max(1e-9)
    } else {
        0.0
    };
    eprintln!("\n--- mist stats ---");
    eprintln!(
        "prefill: {} tok (cached={}) in {:.3}s ({:.2} tok/s)",
        s.prompt_tokens, s.cached_prompt_tokens, s.prefill_secs, pf_tps
    );
    if s.mtp_steps > 0 {
        let acc = 100.0 * s.mtp_accepted as f64 / s.mtp_drafted.max(1) as f64;
        eprintln!(
            "decode:  {} tok in {:.3}s ({:.2} tok/s) | MTP-3: accepted={}/{} ({:.1}%)",
            s.completion_tokens, s.decode_secs, dec_tps, s.mtp_accepted, s.mtp_drafted, acc
        );
    } else {
        eprintln!(
            "decode:  {} tok in {:.3}s ({:.2} tok/s)",
            s.completion_tokens, s.decode_secs, dec_tps
        );
    }
    eprintln!(
        "cache:   expert_hit={:.1}%, ssd_r={:.2} GiB, ssd_w={:.1} MiB, state={:.1} MiB",
        s.expert_hit_pct,
        s.ssd_read_bytes as f64 / GIB,
        s.ssd_write_bytes as f64 / MIB,
        s.state_bytes as f64 / MIB
    );
}

async fn run_bench_cli(
    handle: &EngineHandle,
    cfg: BenchConfig,
    format: BenchFormatArg,
    json_out: Option<PathBuf>,
    baseline: Option<BenchReport>,
) -> Result<()> {
    let mut rx = handle.bench(cfg)?;
    let mut stdout = io::stdout();
    let mut has_mtp = handle.model_info().has_mtp;
    let mut table_cols_printed = false;

    loop {
        let ev = tokio::select! {
            biased;
            _ = tokio::signal::ctrl_c() => {
                eprintln!("\n[mist bench] interrupted; cancelling...");
                drop(rx);
                handle.shutdown();
                return Ok(());
            }
            ev = rx.recv() => ev,
        };
        let Some(ev) = ev else {
            bail!("engine benchmark stream terminated unexpectedly");
        };

        match ev {
            BenchEvent::Started { system, config } => {
                has_mtp = system.has_mtp;
                if format == BenchFormatArg::Table {
                    writeln!(stdout, "{}", format_table_header(&system, &config))?;
                    writeln!(stdout)?;
                    stdout.flush()?;
                }
            }
            BenchEvent::WarmupStarted {
                tokens,
                decode_tokens,
            } => {
                eprintln!(
                    "[mist bench] warming up ({tokens} prefill + {decode_tokens} decode tokens)..."
                );
            }
            BenchEvent::WarmupDone { secs } => {
                eprintln!("[mist bench] warmup complete in {secs:.2}s");
                if format == BenchFormatArg::Table && !table_cols_printed {
                    writeln!(stdout, "{}", format_table_columns(has_mtp))?;
                    stdout.flush()?;
                    table_cols_printed = true;
                }
            }
            BenchEvent::Filling { from, to } => {
                if format == BenchFormatArg::Table && !table_cols_printed {
                    writeln!(stdout, "{}", format_table_columns(has_mtp))?;
                    stdout.flush()?;
                    table_cols_printed = true;
                }
                eprintln!(
                    "[mist bench] advancing context {} -> {} ({} tokens)...",
                    format_ctx_label(from),
                    format_ctx_label(to),
                    to.saturating_sub(from),
                );
            }
            BenchEvent::FillProgress {
                pos,
                target,
                chunk_tps,
            } => {
                let pct = 100.0 * pos as f64 / target.max(1) as f64;
                eprintln!(
                    "[mist bench]   fill progress: {} / {} ({:.1}%, {:.1} tok/s)",
                    format_ctx_label(pos),
                    format_ctx_label(target),
                    pct,
                    chunk_tps,
                );
            }
            BenchEvent::FrontierDone(metrics) => {
                if format == BenchFormatArg::Table {
                    if !table_cols_printed {
                        writeln!(stdout, "{}", format_table_columns(has_mtp))?;
                        table_cols_printed = true;
                    }
                    writeln!(stdout, "{}", format_table_row(&metrics, has_mtp))?;
                    stdout.flush()?;
                } else {
                    eprintln!(
                        "[mist bench] ctx={}: prefill={:.1} tok/s | decode={:.1} tok/s",
                        format_ctx_label(metrics.context_depth),
                        metrics.prefill_tps,
                        metrics.decode_tps,
                    );
                }
            }
            BenchEvent::Done(report) => {
                if let Some(ref path) = json_out {
                    save_report_json(path, &report)?;
                    eprintln!("[mist bench] wrote JSON report to {}", path.display());
                }
                match format {
                    BenchFormatArg::Table => {
                        writeln!(stdout)?;
                        writeln!(stdout, "{}", format_table_summary(&report))?;
                        if let Some(ref base) = baseline {
                            writeln!(stdout)?;
                            write!(stdout, "{}", format_comparison_table(&report, base))?;
                        }
                    }
                    BenchFormatArg::Markdown => {
                        write!(stdout, "{}", format_markdown(&report, baseline.as_ref()))?;
                    }
                    BenchFormatArg::Json => {
                        writeln!(stdout, "{}", serde_json::to_string_pretty(&*report)?)?;
                    }
                }
                stdout.flush()?;
                return Ok(());
            }
            BenchEvent::Error(msg) => bail!(msg),
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_concurrent_bench_cli(
    handle: &EngineHandle,
    concurrency: usize,
    shared_prefix: usize,
    tg: usize,
    warmup: usize,
    temp: f32,
    seed: u64,
    lora_name: Option<&str>,
    check_parity: bool,
    json_out: Option<PathBuf>,
) -> Result<()> {
    use mist::bench::hash_token_ids_hex;
    use mist::bench::sysinfo::process_footprint_bytes;

    print_startup_banner(handle);
    let active_lora = lora_name.and_then(|n| handle.get_lora(n));

    let shared_block = if shared_prefix > 0 {
        let mut s = String::with_capacity(shared_prefix * 6);
        let para = "Apple Silicon unified memory architecture allows Metal GPU shaders and CPU cores to share physical memory pages without explicit host-device copies. PagedAttention KV slabs keep strictly lossless F32 tensors aligned to 256-token pages so concurrent coding sessions share immutable system prompt pages zero-copy. ";
        let target_chars = shared_prefix.saturating_mul(52) / 10;
        let mut idx = 0usize;
        while s.len() < target_chars {
            s.push_str(&format!("[sec-{idx:04}] {para}"));
            idx += 1;
        }
        s
    } else {
        String::new()
    };

    let tasks = [
        "Implement a lock-free ring buffer in Rust with acquire-release memory ordering and unit tests.",
        "Write an iterative balanced binary search tree in Rust with insert, lookup, and in-order traversal.",
        "Implement a streaming BLAKE3 file hasher in Rust with chunked parallel hashing and CLI arguments.",
        "Design a deterministic priority work-stealing scheduler in Rust with bounded queues and cancellation.",
        "Implement a zero-copy HTTP/1.1 request parser in Rust handling chunked transfer encoding cleanly.",
        "Write a compact B-tree index in Rust supporting range scans, splits, and binary search per node.",
        "Implement an exact IEEE-754 Kahan summation and Welford variance accumulator in Rust.",
        "Write a pure-Rust LZ77 sliding-window compressor and decompressor with streaming CRC32 verification.",
    ];

    let prompts: Vec<String> = (0..concurrency)
        .map(|i| {
            let task = tasks[i % tasks.len()];
            if shared_block.is_empty() {
                format!("Task #{i}: {task}")
            } else {
                format!("{shared_block}\n\nTask #{i}: {task}")
            }
        })
        .collect();

    let make_req = |prompt: String, sess_seed: u64, max_toks: usize| GenerateRequest {
        input: PromptInput::Chat {
            messages: vec![RawChatMessage::user(vec![mist::prompt::RawPart::Text(
                prompt,
            )])],
            system: None,
            tools_json: None,
            settings: ModelSettings {
                reasoning_effort: ReasoningEffort::None,
                json_schema: None,
            },
        },
        sampling: SamplingParams {
            max_tokens: max_toks,
            temperature: temp,
            seed: Some(sess_seed),
            ..SamplingParams::default()
        },
        use_session_state: false,
        log_vision: false,
        lora: active_lora.clone(),
    };

    async fn run_one(
        handle: EngineHandle,
        req: GenerateRequest,
    ) -> Result<(String, GenerateStats)> {
        let mut rx = handle.generate(req)?;
        let mut text = String::new();
        let mut final_stats: Option<GenerateStats> = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                GenerateEvent::Started(_) => {}
                GenerateEvent::Delta(OutputDelta::Content(s))
                | GenerateEvent::Delta(OutputDelta::Reasoning(s))
                | GenerateEvent::Delta(OutputDelta::ContentLogprobs { text: s, .. }) => {
                    text.push_str(&s)
                }
                GenerateEvent::Delta(_) => {}
                GenerateEvent::Done(st) => final_stats = Some(st),
                GenerateEvent::Error(e) => bail!("{e}"),
            }
        }
        let st = final_stats.context("concurrent bench request ended without Done event")?;
        Ok((text, st))
    }

    if warmup > 0 {
        eprintln!("[mist bench] warming up engine before B={concurrency} concurrent run...");
        let _ = run_one(
            handle.clone(),
            make_req(
                "Warmup: list three benefits of strict IEEE-754 floating point arithmetic.".into(),
                seed,
                16,
            ),
        )
        .await?;
    }

    // Run the B=concurrency burst FIRST (on a fresh cold prefix cache after the unrelated
    // warmup prompt) so B=1 parity checks do not pre-populate HiState v3 / CoW prefix cache
    // and contaminate concurrent TTFT, cache-hit, and E2E throughput measurements.
    eprintln!(
        "[mist bench] running B={concurrency} concurrent sessions (shared_prefix~{shared_prefix}, tg={tg}, temp={temp:.2})..."
    );
    let t_wall = std::time::Instant::now();
    let mut join_set = Vec::with_capacity(concurrency);
    for (i, p) in prompts.iter().enumerate() {
        let h = handle.clone();
        let req = make_req(p.clone(), seed + i as u64, tg);
        join_set.push(tokio::spawn(async move { run_one(h, req).await }));
    }

    let mut texts = Vec::with_capacity(concurrency);
    let mut stats_all = Vec::with_capacity(concurrency);
    for jh in join_set {
        let (txt, st) = jh.await.context("concurrent bench task panicked")??;
        texts.push(txt);
        stats_all.push(st);
    }
    let wall_secs = t_wall.elapsed().as_secs_f64();

    let mut ref_hashes: Vec<String> = Vec::new();
    let mut ref_texts: Vec<String> = Vec::new();
    let mut solo_decode_tps = Vec::new();
    if check_parity {
        eprintln!("[mist bench] capturing B=1 reference digests for {concurrency} prompts...");
        for (i, p) in prompts.iter().enumerate() {
            let (txt, st) =
                run_one(handle.clone(), make_req(p.clone(), seed + i as u64, tg)).await?;
            let bytes_u32: Vec<u32> = txt.as_bytes().iter().map(|&b| b as u32).collect();
            ref_hashes.push(hash_token_ids_hex(&bytes_u32));
            ref_texts.push(txt);
            if st.decode_secs > 0.0 {
                solo_decode_tps.push(st.completion_tokens as f64 / st.decode_secs);
            }
        }
    }

    let total_prompt_toks: usize = stats_all.iter().map(|s| s.prompt_tokens).sum();
    let total_cached_toks: usize = stats_all.iter().map(|s| s.cached_prompt_tokens).sum();
    let total_gen_toks: usize = stats_all.iter().map(|s| s.completion_tokens).sum();
    let min_ttft = stats_all
        .iter()
        .map(|s| s.prefill_secs)
        .fold(f64::INFINITY, f64::min);
    let max_ttft = stats_all
        .iter()
        .map(|s| s.prefill_secs)
        .fold(0.0f64, f64::max);
    let max_decode_secs = stats_all
        .iter()
        .map(|s| s.decode_secs)
        .fold(0.0f64, f64::max)
        .max(1e-9);
    // True concurrent decode wall window (earliest decode start to final token completion),
    // preventing staggered TTFTs from over-reporting aggregate decode throughput.
    let decode_window_secs = (wall_secs - min_ttft).max(max_decode_secs).max(1e-9);
    let agg_decode_tps = total_gen_toks as f64 / decode_window_secs;
    let agg_e2e_tps = total_gen_toks as f64 / wall_secs.max(1e-9);
    let per_sess_tps: Vec<f64> = stats_all
        .iter()
        .map(|s| s.completion_tokens as f64 / s.decode_secs.max(1e-9))
        .collect();
    let min_sess_tps = per_sess_tps.iter().copied().fold(f64::INFINITY, f64::min);
    let max_sess_tps = per_sess_tps.iter().copied().fold(0.0f64, f64::max);
    let med_sess_tps = mist::bench::median(&per_sess_tps);
    let mtp_drafted: u64 = stats_all.iter().map(|s| s.mtp_drafted).sum();
    let mtp_accepted: u64 = stats_all.iter().map(|s| s.mtp_accepted).sum();
    let mtp_acc_pct = if mtp_drafted > 0 {
        100.0 * mtp_accepted as f64 / mtp_drafted as f64
    } else {
        0.0
    };
    let cow_shared_sum: usize = stats_all.iter().map(|s| s.cow_shared_kv_bytes).sum();
    let cow_saved_bytes = if concurrency > 1 && cow_shared_sum > 0 {
        cow_shared_sum - cow_shared_sum / concurrency
    } else {
        0
    };
    let avg_state_mib = stats_all
        .iter()
        .map(|s| s.state_bytes as f64 / MIB)
        .sum::<f64>()
        / concurrency as f64;
    let avg_hit_pct = stats_all.iter().map(|s| s.expert_hit_pct).sum::<f64>() / concurrency as f64;
    let footprint_gib = process_footprint_bytes() as f64 / GIB;

    let mut parity_exact = 0usize;
    let mut conc_hashes = Vec::with_capacity(concurrency);
    for (i, txt) in texts.iter().enumerate() {
        let bytes_u32: Vec<u32> = txt.as_bytes().iter().map(|&b| b as u32).collect();
        let h = hash_token_ids_hex(&bytes_u32);
        if check_parity && ref_hashes.get(i).is_some_and(|r| r == &h) {
            parity_exact += 1;
        }
        conc_hashes.push(h);
    }

    let batch_mtp_mode = if std::env::var("MIST_NO_BATCH_MTP").as_deref() == Ok("1") {
        "off (MIST_NO_BATCH_MTP=1)"
    } else {
        "on (MTP-3+SAM)"
    };
    let cow_mode = if std::env::var("MIST_NO_COW_KV").as_deref() == Ok("1") {
        "off (MIST_NO_COW_KV=1)"
    } else {
        "on"
    };

    println!(
        "\nConcurrent Benchmark Summary (B={concurrency}, tg={tg}, temp={temp:.2}, batch_mtp={batch_mtp_mode}, cow_kv={cow_mode})"
    );
    println!("  Prompt tokens    : {total_prompt_toks} total ({total_cached_toks} cached)");
    println!(
        "  Generated tokens : {total_gen_toks} total in {wall_secs:.2}s wall (decode window {decode_window_secs:.2}s, max sess {max_decode_secs:.2}s)"
    );
    println!("  Aggregate decode : {agg_decode_tps:.1} tok/s (e2e {agg_e2e_tps:.1} tok/s)");
    println!(
        "  Per-session dec  : min {min_sess_tps:.1} / med {med_sess_tps:.1} / max {max_sess_tps:.1} tok/s"
    );
    if !solo_decode_tps.is_empty() {
        let solo_med = mist::bench::median(&solo_decode_tps);
        println!(
            "  B=1 baseline dec : med {solo_med:.1} tok/s (concurrency scaling {:.2}x)",
            agg_decode_tps / solo_med.max(1e-9)
        );
    }
    println!("  TTFT (prefill)   : min {min_ttft:.2}s / max {max_ttft:.2}s");
    println!("  MTP/SAM spec     : {mtp_accepted}/{mtp_drafted} accepted ({mtp_acc_pct:.1}%)");
    println!(
        "  Memory & CoW KV  : avg state {avg_state_mib:.1} MiB | CoW saved {:.1} MiB | expert hit {avg_hit_pct:.1}% | footprint {footprint_gib:.2} GiB",
        cow_saved_bytes as f64 / MIB
    );
    if check_parity {
        let label = if parity_exact == concurrency {
            "EXACT"
        } else {
            "DIFF"
        };
        println!("  Parity vs B=1    : {label} ({parity_exact}/{concurrency} sessions bit-exact)");
        if parity_exact < concurrency {
            for (i, (r, c)) in ref_texts.iter().zip(texts.iter()).enumerate() {
                if r != c {
                    let common = r.chars().zip(c.chars()).take_while(|(a, b)| a == b).count();
                    let r_tail: String = r.chars().skip(common).take(40).collect();
                    let c_tail: String = c.chars().skip(common).take(40).collect();
                    eprintln!(
                        "    [diff sess {i}] diverge at char {common}: ref={r_tail:?} vs conc={c_tail:?}"
                    );
                }
            }
        }
    }

    if let Some(path) = json_out {
        let report = serde_json::json!({
            "concurrency": concurrency,
            "shared_prefix": shared_prefix,
            "tg": tg,
            "temp": temp,
            "batch_mtp": batch_mtp_mode,
            "cow_kv": cow_mode,
            "wall_secs": wall_secs,
            "max_decode_secs": max_decode_secs,
            "total_prompt_tokens": total_prompt_toks,
            "total_cached_tokens": total_cached_toks,
            "total_generated_tokens": total_gen_toks,
            "agg_decode_tps": agg_decode_tps,
            "agg_e2e_tps": agg_e2e_tps,
            "per_session_decode_tps": per_sess_tps,
            "min_ttft_secs": min_ttft,
            "max_ttft_secs": max_ttft,
            "mtp_drafted": mtp_drafted,
            "mtp_accepted": mtp_accepted,
            "mtp_accept_pct": mtp_acc_pct,
            "avg_state_mib": avg_state_mib,
            "cow_saved_bytes": cow_saved_bytes,
            "avg_expert_hit_pct": avg_hit_pct,
            "footprint_gib": footprint_gib,
            "parity_checked": check_parity,
            "parity_exact_sessions": parity_exact,
            "ref_hashes": ref_hashes,
            "concurrent_hashes": conc_hashes,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&report)?)
            .with_context(|| format!("failed to write {}", path.display()))?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_parses_bench_defaults_and_options() {
        let cli = Cli::try_parse_from(["mist", "bench"]).unwrap();
        match cli.command {
            Command::Bench {
                frontiers,
                full_context,
                pp,
                tg,
                warmup,
                reps,
                temp,
                seed,
                format,
                json_out,
                compare,
                ..
            } => {
                assert!(frontiers.is_none());
                assert!(!full_context);
                assert_eq!(pp, DEFAULT_PP);
                assert_eq!(tg, DEFAULT_TG);
                assert_eq!(warmup, DEFAULT_WARMUP);
                assert_eq!(reps, DEFAULT_REPS);
                assert_eq!(temp, 0.0);
                assert_eq!(seed, DEFAULT_SEED);
                assert_eq!(format, BenchFormatArg::Table);
                assert!(json_out.is_none());
                assert!(compare.is_none());
            }
            other => panic!("expected Bench subcommand, got {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "mist",
            "bench",
            "--frontiers",
            "0,2k,8k,32k,64k",
            "--pp",
            "2048",
            "--tg",
            "128",
            "--warmup",
            "0",
            "--reps",
            "3",
            "--format",
            "markdown",
            "--json-out",
            "/tmp/out.json",
            "--compare",
            "/tmp/base.json",
        ])
        .unwrap();
        match cli.command {
            Command::Bench {
                frontiers,
                full_context,
                pp,
                tg,
                warmup,
                reps,
                format,
                json_out,
                compare,
                ..
            } => {
                assert!(!full_context);
                assert_eq!(
                    parse_frontiers(frontiers.as_deref().unwrap()).unwrap(),
                    vec![0, 2048, 8192, 32768, 65536]
                );
                assert_eq!(pp, 2048);
                assert_eq!(tg, 128);
                assert_eq!(warmup, 0);
                assert_eq!(reps, 3);
                assert_eq!(format, BenchFormatArg::Markdown);
                assert_eq!(json_out, Some(PathBuf::from("/tmp/out.json")));
                assert_eq!(compare, Some(PathBuf::from("/tmp/base.json")));
            }
            other => panic!("expected Bench subcommand, got {other:?}"),
        }

        // `--1m` and `--full-context` enable the 1M ladder and conflict with `--frontiers`.
        for flag in ["--1m", "--full-context"] {
            let cli = Cli::try_parse_from(["mist", "bench", flag]).unwrap();
            match cli.command {
                Command::Bench {
                    frontiers,
                    full_context,
                    ..
                } => {
                    assert!(frontiers.is_none());
                    assert!(full_context);
                }
                other => panic!("expected Bench subcommand, got {other:?}"),
            }
        }
        assert!(Cli::try_parse_from(["mist", "bench", "--1m", "--frontiers", "0,4k"]).is_err());

        let cli = Cli::try_parse_from([
            "mist",
            "bench",
            "--concurrency",
            "4",
            "--shared-prefix",
            "2048",
            "--tg",
            "64",
            "--no-parity",
        ])
        .unwrap();
        match cli.command {
            Command::Bench {
                concurrency,
                shared_prefix,
                tg,
                no_parity,
                ..
            } => {
                assert_eq!(concurrency, 4);
                assert_eq!(shared_prefix, 2048);
                assert_eq!(tg, 64);
                assert!(no_parity);
            }
            other => panic!("expected Bench subcommand, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_prefix_cache_ssd_endurance_options() {
        let cli = Cli::try_parse_from([
            "mist",
            "serve",
            "--max-cache-disk",
            "16G",
            "--max-cache-disk-writes",
            "25G",
            "--prefix-cache-policy",
            "selective",
        ])
        .unwrap();
        match cli.command {
            Command::Serve { engine, .. } => {
                let cfg = engine.into_config().unwrap();
                assert_eq!(
                    cfg.prefix_cache_disk.max_disk_bytes,
                    Some(16 * 1024 * 1024 * 1024)
                );
                assert_eq!(
                    cfg.prefix_cache_disk.max_disk_writes_24h,
                    Some(25 * 1024 * 1024 * 1024)
                );
                assert_eq!(
                    cfg.prefix_cache_disk.write_policy,
                    PrefixCacheWritePolicy::Selective
                );
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "mist",
            "run",
            "hello",
            "--max-cache-disk",
            "0",
            "--max-cache-disk-writes",
            "unlimited",
            "--prefix-cache-policy",
            "write-through",
        ])
        .unwrap();
        match cli.command {
            Command::Run { engine, .. } => {
                let cfg = engine.into_config().unwrap();
                assert_eq!(cfg.prefix_cache_disk.max_disk_bytes, Some(0));
                assert_eq!(cfg.prefix_cache_disk.max_disk_writes_24h, Some(u64::MAX));
                assert_eq!(
                    cfg.prefix_cache_disk.write_policy,
                    PrefixCacheWritePolicy::WriteThrough
                );
            }
            other => panic!("expected Run subcommand, got {other:?}"),
        }
    }

    #[test]
    fn cli_accepts_hf_model_handles_and_full_paths() {
        let cli = Cli::try_parse_from([
            "mist",
            "serve",
            "--model",
            "mistralai/NemoChonk-Flash-422B-A24B-Preview",
        ])
        .unwrap();
        match cli.command {
            Command::Serve { engine, .. } => {
                assert_eq!(
                    engine.into_config().unwrap().model_dir,
                    Some(PathBuf::from("mistralai/NemoChonk-Flash-422B-A24B-Preview"))
                );
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "mist",
            "bench",
            "--model",
            "/Volumes/SSD/NemoChonk-Nano-95B-A7B-Preview",
        ])
        .unwrap();
        match cli.command {
            Command::Bench { engine, .. } => {
                let (cfg, lora) = engine.into_config().unwrap();
                assert_eq!(
                    cfg.model_dir,
                    Some(PathBuf::from("/Volumes/SSD/NemoChonk-Nano-95B-A7B-Preview"))
                );
                assert!(lora.is_none());
            }
            other => panic!("expected Bench subcommand, got {other:?}"),
        }

        let cli = Cli::try_parse_from([
            "mist",
            "serve",
            "--lora",
            "sql=/tmp/sql-lora@0.8",
            "--lora",
            "/tmp/coder.gguf",
        ])
        .unwrap();
        match cli.command {
            Command::Serve { engine, .. } => {
                let cfg = engine.into_config().unwrap();
                assert_eq!(cfg.loras.len(), 2);
                assert_eq!(cfg.loras[0].resolved_name().unwrap(), "sql");
                assert!((cfg.loras[0].scale - 0.8).abs() < 1e-6);
                assert_eq!(cfg.loras[1].resolved_name().unwrap(), "coder");
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }
    }

    #[test]
    fn cli_parses_encryption_cors_and_model_aliases() {
        let cli = Cli::try_parse_from([
            "mist",
            "serve",
            "--prefix-cache-encrypt",
            "--cors-origin",
            "http://localhost:3000",
            "--cors-origin",
            "tauri://localhost",
            "--allowed-host",
            "mac-studio.local",
            "--model-alias",
            "claude-sonnet-4-5",
            "--model-alias",
            "gpt-4o=base,claude-opus-4-5=coder",
        ])
        .unwrap();
        match cli.command {
            Command::Serve {
                engine,
                host,
                cors_origin,
                allowed_host,
                model_alias,
                ..
            } => {
                let cfg = engine.into_config().unwrap();
                assert!(cfg.prefix_cache_disk.cipher.is_some());
                assert!(cfg
                    .prefix_cache_disk
                    .cipher
                    .as_ref()
                    .unwrap()
                    .is_ephemeral());
                assert_eq!(
                    CorsConfig::parse_origins(&cors_origin).unwrap(),
                    CorsConfig::AllowList(vec![
                        "http://localhost:3000".into(),
                        "tauri://localhost".into(),
                    ])
                );
                assert_eq!(
                    HostConfig::parse_hosts(&allowed_host, &host).unwrap(),
                    HostConfig::AllowList(vec!["mac-studio.local".into()])
                );
                assert_eq!(
                    HostConfig::parse_hosts(&[], &host).unwrap(),
                    HostConfig::Loopback
                );
                let aliases = ModelAliasSpec::parse_many(&model_alias).unwrap();
                assert_eq!(aliases.len(), 3);
                assert_eq!(aliases[0].alias, "claude-sonnet-4-5");
                assert_eq!(aliases[0].target, None);
                assert_eq!(aliases[1].alias, "gpt-4o");
                assert_eq!(aliases[1].target.as_deref(), Some("base"));
                assert_eq!(aliases[2].alias, "claude-opus-4-5");
                assert_eq!(aliases[2].target.as_deref(), Some("coder"));
            }
            other => panic!("expected Serve subcommand, got {other:?}"),
        }

        // `--prefix-cache-key` implies encryption without needing `--prefix-cache-encrypt`.
        let cli = Cli::try_parse_from([
            "mist",
            "run",
            "hi",
            "--prefix-cache-key",
            &format!("hex:{}", "11".repeat(32)),
        ])
        .unwrap();
        match cli.command {
            Command::Run { engine, .. } => {
                let cfg = engine.into_config().unwrap();
                let cipher = cfg.prefix_cache_disk.cipher.as_ref().unwrap();
                assert!(!cipher.is_ephemeral());
            }
            other => panic!("expected Run subcommand, got {other:?}"),
        }

        // `mist train` CLI flags parse cleanly with expected defaults and overrides.
        let cli = Cli::try_parse_from([
            "mist",
            "train",
            "--dataset",
            "/tmp/train.jsonl",
            "--output-dir",
            "/tmp/my-lora",
            "--rank",
            "32",
            "--rslora",
            "--target-modules",
            "all-trunk",
            "--seq-len",
            "1024",
            "--activation-dtype",
            "bf16",
            "--grad-accum",
            "8",
            "--lr",
            "1e-4",
            "--max-steps",
            "50",
        ])
        .unwrap();
        match cli.command {
            Command::Train {
                dataset,
                output_dir,
                rank,
                alpha,
                rslora,
                target_modules,
                seq_len,
                pack,
                activation_dtype,
                grad_accum,
                lr,
                max_steps,
                ..
            } => {
                assert_eq!(dataset, PathBuf::from("/tmp/train.jsonl"));
                assert_eq!(output_dir, PathBuf::from("/tmp/my-lora"));
                assert_eq!(rank, 32);
                assert!(alpha.is_none());
                assert!(rslora);
                assert_eq!(target_modules, "all-trunk");
                assert_eq!(seq_len, 1024);
                assert!(pack);
                assert_eq!(activation_dtype, ActivationDtypeArg::Bf16);
                assert_eq!(grad_accum, 8);
                assert!((lr - 1e-4).abs() < 1e-8);
                assert_eq!(max_steps, Some(50));
            }
            other => panic!("expected Train subcommand, got {other:?}"),
        }
    }
}
