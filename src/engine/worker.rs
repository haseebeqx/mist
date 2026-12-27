//! Dedicated high-QoS engine worker thread: model loading, memory budget lifecycle and command loop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc as std_mpsc, Arc};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};

use crate::config::{FfnKind, MistralParams, MixerKind};
use crate::memory::{self, ClaimClass, MemoryManager};
use crate::metal;
use crate::model::{ModelLoadOptions, NemoChonkModel};
use crate::pool;
use crate::state::{HiStatePrefixCache, ModelState};
use crate::tokenizer::TekkenTokenizer;
use crate::weights::{
    default_model_dir, detect_auto_headroom_bytes, detect_total_ram_bytes, AnyExpertStore,
    ExpertBlobFile, LoadMode, LruExpertStore, MemoryPlan, SafetensorsStore, ScaleCompressionMode,
};

use super::generate::execute_generate;
use super::{
    derive_max_context, infer_model_id, EngineConfig, GenerateEvent, ModelInfo, WorkerCommand,
    FR_SPEC_VOCAB,
};

pub(super) fn run_engine_worker(
    cfg: EngineConfig,
    ready_tx: std_mpsc::SyncSender<Result<ModelInfo>>,
    cmd_rx: std_mpsc::Receiver<WorkerCommand>,
    shutdown: Arc<AtomicBool>,
) {
    let init_res = (|| -> Result<_> {
        let n_threads = pool::default_perf_threads();
        pool::set_high_qos();
        pool::init_global_pool(n_threads);
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(n_threads)
            .start_handler(|_| pool::set_high_qos())
            .build_global();

        let use_metal = if cfg.force_cpu {
            false
        } else {
            metal::init_metal()
        };

        let model_dir = match cfg.model_dir.clone().or_else(default_model_dir) {
            Some(p) => p,
            None => bail!(
                "could not auto-detect official MXFP4 Mistral checkpoint in ~/.cache/huggingface/hub; pass --model <PATH>"
            ),
        };

        let t_load = Instant::now();
        let params = MistralParams::from_dir(&model_dir)?;
        let store = SafetensorsStore::open(&model_dir, LoadMode::RamFNoCache)?;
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

        let has_mtp = store.has_tensor("mtp_linear.weight");
        // Empirically winning defaults: Metal -> MTP-3 + FR-Spec-32K; CPU -> Screened LM-Head
        let use_speculative = use_metal && has_mtp;
        let use_screened_lm_head = !use_metal;

        let mut trunk_bytes_est =
            NemoChonkModel::<AnyExpertStore<'_>>::estimate_trunk_bytes(&params, &blocks_spec);
        if std::env::var("MIST_FULL_EMBEDDINGS").is_err() {
            let emb_raw = (params.vocab_size as u64) * (params.dim as u64) * 2;
            let emb_tiered = crate::weights::EmbeddingTable::estimated_tiered_bytes(
                params.vocab_size,
                params.dim,
            );
            trunk_bytes_est = trunk_bytes_est.saturating_sub(emb_raw.saturating_sub(emb_tiered));
        }
        if use_speculative {
            trunk_bytes_est +=
                NemoChonkModel::<AnyExpertStore<'_>>::estimate_mtp_bytes(&params, n_gdp, use_metal);
        }
        if use_screened_lm_head {
            trunk_bytes_est += (params.vocab_size as u64) * (params.dim as u64 + 12);
        }
        let state_bytes_est = ModelState::estimated_bytes(&params, n_gdp, n_dsa, 2048);

        let total_ram =
            detect_total_ram_bytes().context("could not detect total physical RAM on this OS")?;
        let headroom_bytes = cfg
            .headroom_bytes
            .unwrap_or_else(|| detect_auto_headroom_bytes(total_ram));
        let memory_plan = MemoryPlan::compute(
            total_ram,
            headroom_bytes,
            trunk_bytes_est,
            state_bytes_est,
            params.moe.expert_latent_dim,
            params.moe.expert_hidden_dim,
            total_experts,
            ScaleCompressionMode::Auto,
            use_metal,
        );

        let tokenizer = TekkenTokenizer::from_dir(&model_dir)?;
        let blob_path = ExpertBlobFile::default_path(&store);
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

        let backend = if use_metal {
            if metal::is_metal4() {
                format!("metal4({})", metal::device_name())
            } else {
                format!("metal3({})", metal::device_name())
            }
        } else {
            format!("cpu({n_threads}P-spinpool+AMX)")
        };

        Ok((
            model_dir,
            params,
            store,
            moe_layer_indices,
            memory_plan,
            tokenizer,
            blob_file,
            use_metal,
            use_speculative,
            use_screened_lm_head,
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
        use_metal,
        use_speculative,
        use_screened_lm_head,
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
        NemoChonkModel::<AnyExpertStore<'_>>::estimate_mtp_bytes(&params, n_gdp, use_metal)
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
            use_metal,
            blob_file.clone(),
        )?);
        let load_opts = ModelLoadOptions {
            use_metal,
            compress_embeddings: false,
            build_screened_lm_head: use_screened_lm_head,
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

    let max_context = derive_max_context(
        &model.params,
        model.n_gdp,
        model.n_dsa,
        model.mtp.is_some(),
        model.metal_enabled,
        cfg.kv_bf16,
        &memory_plan,
    );
    let info = ModelInfo {
        id: infer_model_id(&model_dir),
        model_dir: model_dir.display().to_string(),
        backend,
        vocab_size: tokenizer.vocab_size,
        max_context,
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

    let mut prefix_cache = HiStatePrefixCache::new(cfg.prefix_cache_dir);
    let mut state = match model.new_state(2048, cfg.kv_bf16) {
        Ok(s) => s,
        Err(e) => {
            let _ = ready_tx.send(Err(e));
            return;
        }
    };
    let mut session_started = false;
    let mut next_request_id = 1u64;
    if ready_tx.send(Ok(info)).is_err() {
        return;
    }

    let idle_release_secs = std::env::var("MIST_IDLE_RELEASE_SECS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .unwrap_or(600);
    let mut last_activity = Instant::now();
    let mut idle_released = false;
    loop {
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        let cmd = match cmd_rx.recv_timeout(Duration::from_secs(5)) {
            Ok(cmd) => cmd,
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if shutdown.load(Ordering::Acquire) {
                    break;
                }
                // Background pressure guard even while idle, plus soft idle release of caches.
                mem_mgr.enforce_pressure();
                if idle_release_secs > 0
                    && !idle_released
                    && last_activity.elapsed() >= Duration::from_secs(idle_release_secs)
                {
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
        };
        if shutdown.load(Ordering::Acquire) {
            break;
        }
        last_activity = Instant::now();
        idle_released = false;
        match cmd {
            WorkerCommand::Shutdown => break,
            WorkerCommand::ResetSession { reply } => {
                state.reset();
                session_started = false;
                let _ = reply.send(());
            }
            WorkerCommand::Generate { req, tx } => {
                if !req.use_session_state {
                    state.reset();
                    session_started = false;
                }
                // Proactively shed reclaimable cache RAM under macOS pressure, then mark an
                // in-service claim for this request so diagnostics and budget enforcement see it.
                mem_mgr.enforce_pressure();
                let request_id = next_request_id;
                next_request_id = next_request_id.wrapping_add(1).max(1);
                let claim = match mem_mgr.mark_claim(ClaimClass::InService, request_id) {
                    Ok(c) => c,
                    Err(err) => {
                        mem_mgr.maybe_log("request-denied");
                        let _ = tx.send(GenerateEvent::Error(format!(
                            "memory reservation denied: {err:#}"
                        )));
                        continue;
                    }
                };
                mem_mgr.maybe_log("request-start");
                let res = execute_generate(
                    &model,
                    &store,
                    &tokenizer,
                    &mut state,
                    &mut prefix_cache,
                    &mut session_started,
                    &req,
                    use_metal,
                    &mem_mgr,
                    request_id,
                    &tx,
                    &shutdown,
                );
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
