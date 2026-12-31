//! Dedicated high-QoS engine worker thread: model loading, memory budget lifecycle and command loop.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc as std_mpsc, Arc, RwLock};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::bench::BenchEvent;
use crate::config::{FfnKind, MistralParams, MixerKind};
use crate::lora::{LoraAdapter, LoraRegistry};
use crate::memory::{self, ClaimClass, MemoryManager};
use crate::metal;
use crate::model::{ModelLoadOptions, NemoChonkModel};
use crate::pool;
use crate::state::{HiStatePrefixCache, ModelState};
use crate::tokenizer::TekkenTokenizer;
use crate::weights::{
    detect_auto_headroom_bytes, detect_total_ram_bytes, resolve_model_dir, AnyExpertStore,
    ExpertBlobFile, LoadMode, LruExpertStore, MemoryPlan, ScaleCompressionMode, WeightSource,
};

use super::bench::execute_bench;
use super::generate::execute_generate;
use super::scheduler::{resolve_max_sessions, ConcurrentScheduler};
use super::{
    derive_max_context, infer_model_id, EngineConfig, EngineReady, GenerateEvent,
    MemoryReleaseResult, ModelInfo, WorkerCommand, FR_SPEC_VOCAB,
};

fn warn_red(msg: &str) {
    use std::io::IsTerminal;
    let use_color = std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    if use_color {
        eprintln!("\x1b[1;31m{msg}\x1b[0m");
    } else {
        eprintln!("{msg}");
    }
}

fn expand_user_path(p: &std::path::Path) -> std::path::PathBuf {
    let Some(s) = p.to_str() else {
        return p.to_path_buf();
    };
    if let Some(rest) = s.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
            return std::path::PathBuf::from(home).join(rest);
        }
    }
    p.to_path_buf()
}

fn emit_missing_component_warnings(
    store: &WeightSource,
    has_mtp: bool,
    disable_mtp: bool,
    has_vision: bool,
) {
    if let Some(gguf) = store.gguf() {
        let repo = gguf.suggested_hf_repo();
        let dl_dir = gguf
            .sidecar_download_dir()
            .map(|p| p.display().to_string())
            .unwrap_or_else(|| "<MODEL_DIR>".to_string());
        if !has_mtp && !disable_mtp {
            let hint = match repo.as_deref() {
                Some(r) => format!(
                    "       Download the MTP sidecar GGUF (or pass --mtp-model <PATH>):\n         hf download {r} --include \"mtp/*\" --include \"mtp-*.gguf\" --local-dir \"{dl_dir}\""
                ),
                None => "       Download the sidecar mtp-*.gguf next to your model or pass --mtp-model <PATH>."
                    .to_string(),
            };
            warn_red(&format!(
                "[mist] WARNING: MTP weights not found — speculative decoding (MTP-3) is disabled (~25-30% slower decode).\n{hint}"
            ));
        }
        if !has_vision {
            let hint = match repo.as_deref() {
                Some(r) => format!(
                    "       Download the mmproj sidecar GGUF (or pass --mmproj <PATH>):\n         hf download {r} --include \"mmproj-BF16.gguf\" --local-dir \"{dl_dir}\""
                ),
                None => "       Download the sidecar mmproj-*.gguf next to your model or pass --mmproj <PATH>."
                    .to_string(),
            };
            warn_red(&format!(
                "[mist] WARNING: Vision weights (mmproj) not found — image inputs are disabled.\n{hint}"
            ));
        }
    } else {
        if !has_mtp && !disable_mtp {
            warn_red(
                "[mist] WARNING: MTP weights not found in checkpoint — speculative decoding (MTP-3) is disabled. Download the full checkpoint to enable MTP-3.",
            );
        }
        if !has_vision {
            warn_red(
                "[mist] WARNING: Vision weights not found in checkpoint — image inputs are disabled. Download the full multimodal checkpoint to enable vision.",
            );
        }
    }
}

pub(super) fn run_engine_worker(
    cfg: EngineConfig,
    ready_tx: std_mpsc::SyncSender<Result<EngineReady>>,
    cmd_rx: std_mpsc::Receiver<WorkerCommand>,
    shutdown: Arc<AtomicBool>,
) {
    let init_res = (|| -> Result<_> {
        let model_dir = resolve_model_dir(cfg.model_dir.as_deref())?;

        let n_threads = pool::default_perf_threads();
        pool::set_high_qos();
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .start_handler(|_| pool::set_high_qos())
            .build_global();

        if !metal::init_metal() {
            bail!("Metal 3/4 GPU initialization failed; mist requires Apple Silicon with Metal");
        }

        let t_load = Instant::now();
        let mmproj_path = cfg.mmproj_path.as_deref().map(expand_user_path);
        let mtp_path = cfg.mtp_path.as_deref().map(expand_user_path);
        let store = WeightSource::open_with_sidecars(
            &model_dir,
            LoadMode::RamFNoCache,
            mmproj_path.as_deref(),
            mtp_path.as_deref(),
        )?;
        if let Some(gguf) = store.gguf() {
            let qtrunk = gguf.quantized_trunk_dtypes();
            if qtrunk.is_empty() {
                eprintln!(
                    "[mist] GGUF checkpoint: native bit-exact MXFP4 experts + BF16/float trunk"
                );
            } else {
                eprintln!(
                    "[mist] GGUF checkpoint: native bit-exact MXFP4 experts; quantized trunk tensors ({}) expanded to BF16 at load time",
                    qtrunk.join(", ")
                );
            }
            if let Some(p) = gguf.mtp_sidecar_path() {
                eprintln!("[mist] GGUF sidecar MTP loaded: {}", p.display());
            }
            if let Some(p) = gguf.vision_sidecar_path() {
                eprintln!("[mist] GGUF sidecar vision loaded: {}", p.display());
            }
        }
        let params = MistralParams::from_source(&store, &model_dir)?;
        if !metal::configure_model_shapes(
            params.gdp.n_qk_heads as u32,
            params.n_heads as u32,
            params.dsa.n_heads as u32,
        ) {
            bail!(
                "failed to configure Metal 3 kernels for model shapes (gdp_heads={}, n_heads={}, dsa_idx_heads={})",
                params.gdp.n_qk_heads,
                params.n_heads,
                params.dsa.n_heads
            );
        }
        let blocks_spec = params.parse_blocks()?;

        let n_gdp = blocks_spec
            .iter()
            .filter(|b| b.mixer == MixerKind::Gdp)
            .count();
        let n_dsa = blocks_spec
            .iter()
            .filter(|b| b.mixer == MixerKind::Dsa)
            .count();
        let moe_layer_indices: Vec<usize> = blocks_spec
            .iter()
            .filter(|b| b.ffn == FfnKind::Moe)
            .map(|b| b.ffn_layer_idx.unwrap())
            .collect();
        let total_experts = moe_layer_indices.len() * params.moe.num_experts;
        let expert_size_bytes = crate::weights::routed_expert_byte_size(
            params.moe.expert_latent_dim,
            params.moe.expert_hidden_dim,
        );

        let has_mtp = store.has_tensor("mtp_linear.weight");
        let force_mtp = std::env::var("MIST_FORCE_MTP").as_deref() == Ok("1");
        let disable_mtp = std::env::var("MIST_NO_MTP").as_deref() == Ok("1");
        emit_missing_component_warnings(
            &store,
            has_mtp,
            disable_mtp,
            params.vision_encoder.is_some(),
        );
        let mut use_speculative = has_mtp && !disable_mtp;

        let mut base_trunk_bytes_est =
            NemoChonkModel::<AnyExpertStore<'_>>::estimate_trunk_bytes(&params, &blocks_spec);
        if std::env::var("MIST_FULL_EMBEDDINGS").is_err() {
            let emb_raw = (params.vocab_size as u64) * (params.dim as u64) * 2;
            let emb_tiered = crate::weights::EmbeddingTable::estimated_tiered_bytes(
                params.vocab_size,
                params.dim,
            );
            base_trunk_bytes_est =
                base_trunk_bytes_est.saturating_sub(emb_raw.saturating_sub(emb_tiered));
        }
        let state_bytes_est = ModelState::estimated_bytes(&params, n_gdp, n_dsa, 2048);

        let total_ram =
            detect_total_ram_bytes().context("could not detect total physical RAM on this OS")?;
        let headroom_bytes = cfg
            .headroom_bytes
            .unwrap_or_else(|| detect_auto_headroom_bytes(total_ram));

        // Regime-driven MTP policy: in the Deep-NVMe-Streaming regime (<15% main expert residency
        // where MTP would steal >25% of the expert cache, e.g. Flash-422B on 64 GiB), auto-disable
        // MTP-3 unless MIST_FORCE_MTP=1 is set. Zero effect on Nano-95B or 128-256+ GiB Macs.
        let mtp_bytes_est = if use_speculative {
            NemoChonkModel::<AnyExpertStore<'_>>::estimate_mtp_bytes(&params, n_gdp)
        } else {
            0
        };
        if use_speculative && !force_mtp {
            let ram_budget = total_ram.saturating_sub(headroom_bytes);
            let main_exp_budget = ram_budget
                .saturating_sub(base_trunk_bytes_est)
                .saturating_sub(state_bytes_est.saturating_add(MemoryPlan::PROCESS_OVERHEAD_BYTES));
            let full_pool = (total_experts as u64).saturating_mul(expert_size_bytes);
            if full_pool > 0
                && main_exp_budget.saturating_mul(100) < full_pool.saturating_mul(15)
                && mtp_bytes_est.saturating_mul(4) > main_exp_budget
            {
                use_speculative = false;
            }
        }
        let trunk_bytes_est = if use_speculative {
            base_trunk_bytes_est + mtp_bytes_est
        } else {
            base_trunk_bytes_est
        };

        let memory_plan = MemoryPlan::compute(
            total_ram,
            headroom_bytes,
            trunk_bytes_est,
            state_bytes_est,
            params.moe.expert_latent_dim,
            params.moe.expert_hidden_dim,
            total_experts,
            ScaleCompressionMode::Auto,
        );

        let tokenizer = Arc::new(TekkenTokenizer::from_source(&store, &model_dir)?);
        // Regime-driven 1-blob policy: experts >= 8 MiB (e.g. Flash-422B: 11.16 MiB/expert,
        // 5.25 MiB weight tensors) already saturate Apple Silicon NVMe via direct 4-pread-shards
        // without duplicating >200 GiB on disk. Nano-95B (3.19 MiB/expert) keeps the 1-blob cache.
        let force_blob = std::env::var("MIST_FORCE_BLOB").as_deref() == Ok("1");
        let blob_path = if expert_size_bytes >= 8 * 1024 * 1024 && !force_blob {
            None
        } else {
            ExpertBlobFile::default_path(&store)
        };
        let blob_file = if let Some(ref p) = blob_path {
            Some(ExpertBlobFile::open_or_build(
                p,
                &store,
                &moe_layer_indices,
                params.moe.num_experts,
                params.moe.expert_latent_dim,
                params.moe.expert_hidden_dim,
                true,
            )?)
        } else {
            None
        };

        let backend = if metal::is_metal4() {
            format!("metal4({})", metal::device_name())
        } else {
            format!("metal3({})", metal::device_name())
        };

        Ok((
            model_dir,
            params,
            store,
            moe_layer_indices,
            memory_plan,
            tokenizer,
            blob_file,
            use_speculative,
            backend,
            t_load,
            n_gdp,
        ))
    })();

    let (
        model_dir,
        params,
        store,
        moe_layer_indices,
        memory_plan,
        tokenizer,
        blob_file,
        use_speculative,
        backend,
        t_load,
        n_gdp,
    ) = match init_res {
        Ok(v) => v,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };

    // Central memory budget: reserve persistent trunk weights, cap expert caches, and enable
    // cooperative reclamation when long-context KV/state growth needs RAM.
    let mtp_expert_cap = if use_speculative {
        NemoChonkModel::<AnyExpertStore<'_>>::estimate_mtp_bytes(&params, n_gdp)
    } else {
        0
    };
    let vision_cap = params
        .vision_encoder
        .as_ref()
        .map(|v| v.estimate_bytes(params.dim))
        .unwrap_or(0);
    let mem_mgr = MemoryManager::new(
        memory_plan.total_ram_bytes,
        memory_plan.headroom_bytes,
        memory_plan.trunk_bytes,
        memory_plan.expert_ram_budget_bytes,
        mtp_expert_cap,
        256 * 1024 * 1024,
        vision_cap,
    );
    mem_mgr.enable_host_checks();
    memory::install_global(Arc::clone(&mem_mgr));
    struct MemoryGlobalGuard;
    impl Drop for MemoryGlobalGuard {
        fn drop(&mut self) {
            memory::clear_global();
        }
    }
    let _mem_global_guard = MemoryGlobalGuard;

    // Background guard: keeps reclaiming caches / allocator pages whenever macOS raises memory
    // pressure or the real process footprint approaches the safe budget, even mid-request.
    let _mem_watchdog = mem_mgr.spawn_pressure_watchdog();

    let model_res = (|| -> Result<NemoChonkModel<'_, AnyExpertStore<'_>>> {
        let expert_store = AnyExpertStore::Lru(LruExpertStore::new(
            &store,
            &moe_layer_indices,
            params.moe.num_experts,
            params.moe.expert_latent_dim,
            params.moe.expert_hidden_dim,
            memory_plan.expert_ram_budget_bytes,
            memory_plan.scale_mode,
            blob_file.clone(),
        )?);
        let load_opts = ModelLoadOptions {
            compress_embeddings: false,
            load_mtp: use_speculative,
            fr_spec_vocab: FR_SPEC_VOCAB,
            blob_file,
        };
        NemoChonkModel::load(params, &store, expert_store, load_opts)
    })();

    let model = match model_res {
        Ok(m) => m,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };
    // Return temporary staging arenas from parallel trunk weight loading (e.g. fused GDP
    // projections) back to macOS so `phys_footprint` matches live allocations before serving.
    MemoryManager::release_free_pages();

    let max_context = derive_max_context(
        &model.params,
        model.n_gdp,
        model.n_dsa,
        model.mtp.is_some(),
        &memory_plan,
    );
    let max_sessions = resolve_max_sessions(
        cfg.max_sessions,
        memory_plan.total_ram_bytes,
        memory_plan.est_cached_experts,
        memory_plan.total_experts,
    );
    let info = ModelInfo {
        id: infer_model_id(&model_dir),
        model_dir: model_dir.display().to_string(),
        backend,
        vocab_size: tokenizer.vocab_size,
        max_context,
        max_sessions,
        has_vision: model.params.vision_encoder.is_some(),
        has_mtp: model.mtp.is_some(),
        total_ram_bytes: memory_plan.total_ram_bytes,
        headroom_bytes: memory_plan.headroom_bytes,
        trunk_bytes: model.trunk_memory_bytes(),
        expert_budget_bytes: memory_plan.expert_ram_budget_bytes,
        est_cached_experts: memory_plan.est_cached_experts,
        total_experts: memory_plan.total_experts,
        scale_mode: memory_plan.scale_mode.label().to_string(),
        load_secs: t_load.elapsed().as_secs_f64(),
    };

    let worker_info = info.clone();
    let params_arc = Arc::new(model.params.clone());
    let blocks_spec_arc = Arc::new(model.blocks_spec.clone());
    let mut lora_registry = LoraRegistry::new();
    for spec in &cfg.loras {
        let name = match spec.resolved_name() {
            Ok(n) => n,
            Err(e) => {
                let _ = ready_tx.send(Err(e));
                return;
            }
        };
        let adapter =
            match LoraAdapter::load(name, &spec.path, spec.scale, &params_arc, &blocks_spec_arc) {
                Ok(a) => Arc::new(a),
                Err(e) => {
                    let _ = ready_tx.send(Err(e));
                    return;
                }
            };
        eprintln!(
            "[mist] LoRA loaded: '{}' ({}, rank={}, modules={}, {:.2} MiB, scale={})",
            adapter.info.name,
            adapter.info.format,
            adapter.info.max_rank,
            adapter.info.num_modules,
            adapter.info.memory_bytes as f64 / (1024.0 * 1024.0),
            adapter.info.scale
        );
        if let Err(e) = lora_registry.insert(&worker_info.id, adapter) {
            let _ = ready_tx.send(Err(e));
            return;
        }
    }
    let loras_arc = Arc::new(RwLock::new(lora_registry));

    let kv_spill_env = std::env::var("MIST_KV_SPILL_ENCRYPT")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        });
    crate::state::set_kv_spill_encryption(cfg.prefix_cache_disk.cipher.is_some() || kv_spill_env);

    let model_fp = HiStatePrefixCache::compute_model_fingerprint(&model_dir);
    let mut prefix_cache = HiStatePrefixCache::with_config(
        cfg.prefix_cache_dir,
        HiStatePrefixCache::DEFAULT_MAX_RAM_BYTES,
        model_fp,
        cfg.prefix_cache_disk,
    );
    let storage_telemetry = prefix_cache.telemetry();
    let primary_state = match model.new_state(2048) {
        Ok(s) => s,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };
    let active_sessions = Arc::new(AtomicUsize::new(0));
    let queued_sessions = Arc::new(AtomicUsize::new(0));
    let mut scheduler = ConcurrentScheduler::new(
        primary_state,
        max_sessions,
        Arc::clone(&active_sessions),
        Arc::clone(&queued_sessions),
    );
    let mut session_started = false;
    let mut session_lora_fp: Option<[u8; 32]> = None;
    if ready_tx
        .send(Ok(EngineReady {
            info,
            params: params_arc,
            blocks_spec: blocks_spec_arc,
            tokenizer: Arc::clone(&tokenizer),
            vision_cfg: model.params.vision_encoder.clone(),
            active_sessions,
            queued_sessions,
            storage_telemetry,
            loras: Arc::clone(&loras_arc),
        }))
        .is_err()
    {
        return;
    }

    let idle_release_secs = std::env::var("MIST_IDLE_RELEASE_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(600);
    let mut last_activity = Instant::now();
    let mut idle_released = false;
    let mut deferred_cmds: std::collections::VecDeque<WorkerCommand> =
        std::collections::VecDeque::new();

    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }

        // 1. Drain any immediately available commands when busy (non-blocking) or wait when idle.
        if scheduler.has_active_or_pending() {
            loop {
                match cmd_rx.try_recv() {
                    Ok(WorkerCommand::Shutdown) => {
                        shutdown.store(true, Ordering::Release);
                        break;
                    }
                    Ok(WorkerCommand::Generate { req, tx }) if !req.use_session_state => {
                        session_started = false;
                        scheduler.enqueue(req, tx, &tokenizer);
                    }
                    Ok(WorkerCommand::ReleaseMemory { reply }) => {
                        let before = mem_mgr.snapshot();
                        let freed_bytes = mem_mgr.release_reclaimable_caches();
                        let after = mem_mgr.snapshot();
                        mem_mgr.maybe_log("api-release-busy");
                        let _ = reply.send(MemoryReleaseResult {
                            freed_bytes,
                            before: Some(before),
                            after: Some(after),
                        });
                    }
                    Ok(other) => {
                        deferred_cmds.push_back(other);
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => break,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        shutdown.store(true, Ordering::Release);
                        break;
                    }
                }
            }
            if shutdown.load(Ordering::Acquire) {
                break;
            }
            last_activity = Instant::now();
            idle_released = false;
            scheduler.step(
                &model,
                &store,
                &tokenizer,
                &mut prefix_cache,
                &mem_mgr,
                &shutdown,
            );
            continue;
        }

        // 2. Idle scheduler: handle any deferred exclusive commands first, else wait on `cmd_rx`.
        let cmd = if let Some(c) = deferred_cmds.pop_front() {
            c
        } else {
            match cmd_rx.recv_timeout(Duration::from_secs(5)) {
                Ok(cmd) => cmd,
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                    if shutdown.load(Ordering::Acquire) {
                        break;
                    }
                    mem_mgr.enforce_pressure();
                    if idle_release_secs > 0
                        && !idle_released
                        && last_activity.elapsed() >= Duration::from_secs(idle_release_secs)
                    {
                        scheduler.release_idle_scratch();
                        let freed = mem_mgr.release_reclaimable_caches();
                        idle_released = true;
                        if std::env::var_os("MIST_MEM_LOG").is_some() {
                            eprintln!("[mist-mem] idle release freed {freed} bytes");
                        }
                        mem_mgr.maybe_log("idle-release");
                    }
                    continue;
                }
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
            }
        };
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        last_activity = Instant::now();
        idle_released = false;
        match cmd {
            WorkerCommand::Shutdown => break,
            WorkerCommand::ResetSession { reply } => {
                scheduler.drain_all(
                    &model,
                    &store,
                    &tokenizer,
                    &mut prefix_cache,
                    &mem_mgr,
                    &shutdown,
                );
                if let Some(mut st) = scheduler.take_primary_state() {
                    st.reset();
                    scheduler.restore_primary_state(st);
                }
                session_started = false;
                session_lora_fp = None;
                let _ = reply.send(());
            }
            WorkerCommand::ReleaseMemory { reply } => {
                let before = mem_mgr.snapshot();
                scheduler.release_idle_scratch();
                let freed_bytes = mem_mgr.release_reclaimable_caches();
                let after = mem_mgr.snapshot();
                idle_released = true;
                mem_mgr.maybe_log("api-release");
                let _ = reply.send(MemoryReleaseResult {
                    freed_bytes,
                    before: Some(before),
                    after: Some(after),
                });
            }
            WorkerCommand::Bench { cfg: bench_cfg, tx } => {
                scheduler.drain_all(
                    &model,
                    &store,
                    &tokenizer,
                    &mut prefix_cache,
                    &mem_mgr,
                    &shutdown,
                );
                let Some(mut state) = scheduler.take_primary_state() else {
                    let _ = tx.send(BenchEvent::Error("engine primary state unavailable".into()));
                    continue;
                };
                state.reset();
                session_started = false;
                mem_mgr.enforce_pressure();
                let request_id = scheduler.alloc_request_id();
                let claim = match mem_mgr.mark_claim(ClaimClass::InService, request_id) {
                    Ok(c) => c,
                    Err(err) => {
                        mem_mgr.maybe_log("bench-denied");
                        scheduler.restore_primary_state(state);
                        let _ = tx.send(BenchEvent::Error(format!(
                            "memory reservation denied: {err:#}"
                        )));
                        continue;
                    }
                };
                mem_mgr.maybe_log("bench-start");
                let bench_lora = match bench_cfg.lora_name.as_deref() {
                    Some(name) => match loras_arc.read().ok().and_then(|r| r.get(name)) {
                        Some(a) => Some(a),
                        None => {
                            scheduler.restore_primary_state(state);
                            drop(claim);
                            let _ = tx.send(BenchEvent::Error(format!(
                                "LoRA adapter '{name}' is not loaded"
                            )));
                            continue;
                        }
                    },
                    None => None,
                };
                let res = execute_bench(
                    &model,
                    &tokenizer,
                    &worker_info,
                    &mut state,
                    &bench_cfg,
                    bench_lora.as_deref(),
                    &mem_mgr,
                    request_id,
                    &tx,
                    &shutdown,
                );
                scheduler.restore_primary_state(state);
                if shutdown.load(Ordering::Acquire) {
                    drop(claim);
                    break;
                }
                match res {
                    Ok(report) => {
                        let _ = tx.send(BenchEvent::Done(Box::new(report)));
                    }
                    Err(err) => {
                        let _ = tx.send(BenchEvent::Error(format!("{err:#}")));
                    }
                }
                mem_mgr.maybe_log("bench-end");
                drop(claim);
                last_activity = Instant::now();
            }
            WorkerCommand::Generate { req, tx } if !req.use_session_state => {
                session_started = false;
                scheduler.enqueue(req, tx, &tokenizer);
            }
            WorkerCommand::Generate { req, tx } => {
                // Interactive multi-turn (`use_session_state == true`): preserve primary `ModelState`.
                scheduler.drain_all(
                    &model,
                    &store,
                    &tokenizer,
                    &mut prefix_cache,
                    &mem_mgr,
                    &shutdown,
                );
                let Some(mut state) = scheduler.take_primary_state() else {
                    let _ = tx.send(GenerateEvent::Error(
                        "engine primary state unavailable".into(),
                    ));
                    continue;
                };
                mem_mgr.enforce_pressure();
                let request_id = scheduler.alloc_request_id();
                let claim = match mem_mgr.mark_claim(ClaimClass::InService, request_id) {
                    Ok(c) => c,
                    Err(err) => {
                        mem_mgr.maybe_log("request-denied");
                        scheduler.restore_primary_state(state);
                        let _ = tx.send(GenerateEvent::Error(format!(
                            "memory reservation denied: {err:#}"
                        )));
                        continue;
                    }
                };
                mem_mgr.maybe_log("request-start");
                let req_lora_fp = req.lora.as_ref().map(|l| l.fingerprint);
                if session_started && req_lora_fp != session_lora_fp {
                    state.reset();
                    session_started = false;
                }
                session_lora_fp = req_lora_fp;
                let res = execute_generate(
                    &model,
                    &store,
                    &tokenizer,
                    &mut state,
                    &mut prefix_cache,
                    &mut session_started,
                    &req,
                    &mem_mgr,
                    request_id,
                    &tx,
                    &shutdown,
                );
                scheduler.restore_primary_state(state);
                if shutdown.load(Ordering::Acquire) {
                    drop(claim);
                    break;
                }
                match res {
                    Ok(stats) => {
                        let _ = tx.send(GenerateEvent::Done(stats));
                    }
                    Err(err) => {
                        let _ = tx.send(GenerateEvent::Error(format!("{err:#}")));
                    }
                }
                mem_mgr.maybe_log("request-end");
                drop(claim);
                last_activity = Instant::now();
            }
        }
    }
}
