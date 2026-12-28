//! `mist` CLI entrypoint: `serve`, `run` and `chat` subcommands.

use std::io::{self, BufRead, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};

use mist::engine::{
    default_prefix_cache_dir, EngineConfig, EngineHandle, GenerateEvent, GenerateRequest,
    GenerateStats, PromptInput, SamplingParams,
};
use mist::output::OutputDelta;
use mist::prompt::{split_prompt_with_images, RawChatMessage};
use mist::server::{serve, ServerConfig};
use mist::tokenizer::{ModelSettings, ReasoningEffort};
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

#[derive(Args, Debug, Clone)]
struct EngineArgs {
    /// Path to official MXFP4 Mistral checkpoint directory (auto-detected from HF cache if omitted).
    #[arg(long)]
    model: Option<PathBuf>,

    /// RAM headroom reserved for macOS & other apps (`auto`, or e.g. `12G`, `16G`, `24G`).
    #[arg(long, default_value = "auto")]
    headroom: String,

    /// Directory for BLAKE3 paged prefix cache (defaults to `~/.cache/mist/prefix-cache`; pass `none` to disable).
    #[arg(long)]
    prefix_cache: Option<String>,

    /// Force pure CPU backend (NEON + AMX) instead of Direct Metal 3 GPU.
    #[arg(long)]
    cpu: bool,

    /// Store DSA K+V in BF16 (2x smaller KV & 2x deeper in-RAM context; Lightning Indexer idx_k stays F32).
    #[arg(long)]
    kv_bf16: bool,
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
        Ok(EngineConfig {
            model_dir: self.model,
            headroom_bytes,
            prefix_cache_dir,
            force_cpu: self.cpu,
            kv_bf16: self.kv_bf16,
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
    /// Start the OpenAI/Anthropic-compatible HTTP server (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/v1/messages/count_tokens`, `/v1/models`, `/health`).
    Serve {
        #[command(flatten)]
        engine: EngineArgs,

        /// Bind address.
        #[arg(long, default_value = "127.0.0.1")]
        host: String,

        /// Bind port.
        #[arg(long, default_value_t = 8080)]
        port: u16,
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
}

#[tokio::main]
async fn main() -> Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Command::Serve { engine, host, port } => {
            let cfg = engine.into_config()?;
            let handle = EngineHandle::spawn(cfg)?;
            print_startup_banner(&handle);
            let res = serve(handle.clone(), ServerConfig { host, port }).await;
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
            let handle = EngineHandle::spawn(cfg)?;
            if stats {
                print_startup_banner(&handle);
            }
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
        "[mist] loaded {} in {:.2}s | backend={} | mtp={} | vision={}",
        info.id,
        info.load_secs,
        info.backend,
        if info.has_mtp {
            "MTP-3+Bayes-SVIP"
        } else {
            "off"
        },
        if info.has_vision { "on-demand" } else { "none" },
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
                OutputDelta::Content(s) => {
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

    eprintln!("[mist] interactive chat ready. Commands: /image <PATH>, /reset, /quit");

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
        "cache:   expert_hit={:.1}%, ssd={:.2} GiB, state={:.1} MiB",
        s.expert_hit_pct,
        s.ssd_read_bytes as f64 / GIB,
        s.state_bytes as f64 / MIB
    );
}
