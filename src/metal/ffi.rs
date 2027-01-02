//! Raw C / Objective-C FFI declarations implemented in `csrc/mist_apple.m`.

#[cfg(target_os = "macos")]
use std::ffi::c_void;

#[cfg(target_os = "macos")]
extern "C" {
    pub fn mist_amx_sgemm_nt(m: i32, n: i32, k: i32, a: *const f32, b: *const f32, c: *mut f32);
    pub fn mist_amx_sgemm_nn(m: i32, n: i32, k: i32, a: *const f32, b: *const f32, c: *mut f32);

    pub(super) fn mist_metal_init() -> i32;
    pub(super) fn mist_metal_init_ex(prefer_metal4: i32) -> i32;
    pub(super) fn mist_metal_configure_model(
        gdp_heads: u32,
        dsa_q_heads: u32,
        dsa_idx_heads: u32,
    ) -> i32;
    pub(super) fn mist_metal_is_metal4() -> i32;
    pub(super) fn mist_metal_uses_nax() -> i32;
    pub(super) fn mist_metal_has_residency_set() -> i32;
    pub(super) fn mist_metal_supports_metal4() -> i32;
    pub(super) fn mist_metal_device_name(buf: *mut std::os::raw::c_char, max_len: usize);
    pub(super) fn mist_mtl_buf_alloc(bytes: usize) -> *mut c_void;
    pub(super) fn mist_mtl_buf_from_bytes(src: *const c_void, bytes: usize) -> *mut c_void;
    pub(super) fn mist_mtl_buf_contents(handle: *mut c_void) -> *mut c_void;
    pub(super) fn mist_mtl_buf_gpu_addr(handle: *mut c_void) -> u64;
    pub(super) fn mist_mtl_buf_free(handle: *mut c_void);
    pub(super) fn mist_mtl_device_allocated_bytes() -> u64;
    pub(super) fn mist_mtl_flush_residency();

    pub fn mist_mtl_begin_batch();
    pub fn mist_mtl_flush_async();
    pub fn mist_mtl_begin_concurrent();
    pub fn mist_mtl_concurrent_barrier();
    pub fn mist_mtl_end_concurrent();
    pub fn mist_mtl_end_concurrent_fenced();
    pub fn mist_mtl_commit_and_wait();
    pub fn mist_mtl_enc_use_resource_read(buf: *mut c_void);

    pub fn mist_mtl_enc_wide_read(
        streams: *mut c_void,
        norm_w: *mut c_void,
        out: *mut c_void,
        r0: f32,
        r1: f32,
        r2: f32,
        eps: f32,
        dim: u32,
    );
    pub fn mist_mtl_enc_wide_write(
        streams: *mut c_void,
        update: *mut c_void,
        ret0: f32,
        ret1: f32,
        ret2: f32,
        w0: f32,
        w1: f32,
        w2: f32,
        dim: u32,
    );
    pub fn mist_mtl_enc_rms_norm(
        x: *mut c_void,
        w: *mut c_void,
        out: *mut c_void,
        eps: f32,
        dim: u32,
    );
    pub fn mist_mtl_enc_layer_norm(
        x: *mut c_void,
        w: *mut c_void,
        b: *mut c_void,
        out: *mut c_void,
        out_off: usize,
        eps: f32,
        dim: u32,
    );
    pub fn mist_mtl_enc_bf16_gemv(
        w: *mut c_void,
        w_off: usize,
        x: *mut c_void,
        x_off: usize,
        out: *mut c_void,
        out_off: usize,
        m: u32,
        k: u32,
    );
    pub fn mist_mtl_enc_bf16_gemm(
        w: *mut c_void,
        x: *mut c_void,
        out: *mut c_void,
        m: u32,
        k: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_clamped_sq_relu(v: *mut c_void, v_off: usize, n: u32, limit: f32);
    pub fn mist_mtl_enc_vec_add(a: *mut c_void, b: *mut c_void, dst: *mut c_void, n: u32);
    pub fn mist_mtl_enc_gdp_conv1d(
        x: *mut c_void,
        x_off: usize,
        ring: *mut c_void,
        w_t: *mut c_void,
        out: *mut c_void,
        out_off: usize,
        ch: u32,
        head: u32,
    );
    pub fn mist_mtl_enc_gdp_recurrent(
        ssm: *mut c_void,
        q_conv: *mut c_void,
        q_off: usize,
        k_conv: *mut c_void,
        k_off: usize,
        v_conv: *mut c_void,
        v_off: usize,
        beta_raw: *mut c_void,
        beta_off: usize,
        decay_raw: *mut c_void,
        decay_off: usize,
        neg_exp_a: *mut c_void,
        dt_bias: *mut c_void,
        gate_all: *mut c_void,
        gate_off: usize,
        o_norm: *mut c_void,
        out_all: *mut c_void,
        eps: f32,
        lower_bnd: f32,
    );
    pub fn mist_mtl_enc_dsa_mqa(
        q: *mut c_void,
        kv_pages: *mut c_void,
        sel_idx: *mut c_void,
        cold_kv: *mut c_void,
        out: *mut c_void,
        n_act: u32,
        use_sel: u32,
    );
    pub fn mist_mtl_enc_dsa_mqa_split(
        q: *mut c_void,
        kv_pages: *mut c_void,
        sel_idx: *mut c_void,
        cold_kv: *mut c_void,
        part_o: *mut c_void,
        part_m: *mut c_void,
        part_l: *mut c_void,
        out: *mut c_void,
        n_act: u32,
        use_sel: u32,
        n_splits: u32,
    );
    pub fn mist_mtl_enc_dsa_mqa_batch(
        q: *mut c_void,
        kv_pages: *mut c_void,
        sel_idx: *mut c_void,
        cold_kv: *mut c_void,
        out: *mut c_void,
        t: u32,
        base_pos: u32,
        topk: u32,
    );
    pub fn mist_mtl_enc_dsa_mqa_batch_off(
        q: *mut c_void,
        q_off: usize,
        kv_pages: *mut c_void,
        sel_idx: *mut c_void,
        sel_off: usize,
        cold_kv: *mut c_void,
        out: *mut c_void,
        out_off: usize,
        t: u32,
        base_pos: u32,
        topk: u32,
    );
    pub fn mist_mtl_enc_dsa_indexer(
        idx_q: *mut c_void,
        idx_w: *mut c_void,
        kv_pages: *mut c_void,
        scores: *mut c_void,
        n_kv: u32,
    );
    pub fn mist_mtl_enc_dsa_indexer_batch(
        idx_q: *mut c_void,
        idx_w: *mut c_void,
        kv_pages: *mut c_void,
        scores: *mut c_void,
        t: u32,
        base_pos: u32,
        max_n_kv: u32,
    );
    pub fn mist_mtl_enc_dsa_indexer_batch_off(
        idx_q: *mut c_void,
        iq_off: usize,
        idx_w: *mut c_void,
        iw_off: usize,
        kv_pages: *mut c_void,
        scores: *mut c_void,
        t: u32,
        base_pos: u32,
        max_n_kv: u32,
    );
    pub fn mist_mtl_enc_dsa_topk(
        scores: *mut c_void,
        scores_off: usize,
        scratch: *mut c_void,
        sel_idx: *mut c_void,
        sel_off: usize,
        n: u32,
        k: u32,
    );
    pub fn mist_mtl_enc_dsa_topk_batch_tg(
        scores: *mut c_void,
        sel_idx: *mut c_void,
        sel_off: usize,
        t: u32,
        base_pos: u32,
        stride: u32,
        k: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_dsa_topk_multi_batch(
        scores: *mut c_void,
        scratch: *mut c_void,
        sel_idx: *mut c_void,
        sel_off: usize,
        t: u32,
        base_pos: u32,
        stride: u32,
        k: u32,
    );
    pub fn mist_mtl_enc_mxfp4_gather_gemv(
        w_bufs: *const *mut c_void,
        w_offs: *const u32,
        s_bufs: *const *mut c_void,
        s_offs: *const u32,
        slots: *const u32,
        n_active: u32,
        x: *mut c_void,
        out: *mut c_void,
        m: u32,
        k: u32,
        shared_x: u32,
        relu_limit: f32,
    );
    pub fn mist_mtl_enc_mxfp4_gather_gemm_batch(
        w_bufs: *const *mut c_void,
        w_offs: *const u32,
        s_bufs: *const *mut c_void,
        s_offs: *const u32,
        start_slots: *const u32,
        cnts: *const u32,
        n_active: u32,
        x: *mut c_void,
        out: *mut c_void,
        m: u32,
        k: u32,
        relu_limit: f32,
    );
    pub fn mist_mtl_enc_moe_router_topk(
        rlogits: *mut c_void,
        biases: *mut c_void,
        top_ids: *mut c_void,
        top_wts: *mut c_void,
        ne: u32,
        topk: u32,
        scale: f32,
        flags: u32,
    );
    pub fn mist_mtl_enc_moe_router_topk_batch(
        rlogits: *mut c_void,
        biases: *mut c_void,
        top_ids: *mut c_void,
        top_wts: *mut c_void,
        ne: u32,
        topk: u32,
        scale: f32,
        flags: u32,
        t: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_mxfp4_gather_indexed_gemv(
        table: *mut c_void,
        table_off: usize,
        top_ids: *mut c_void,
        x: *mut c_void,
        out: *mut c_void,
        m: u32,
        k: u32,
        topk: u32,
        is_w1: u32,
        relu_limit: f32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_moe_verify_bucket(
        top_ids: *mut c_void,
        top_wts: *mut c_void,
        slot_tok: *mut c_void,
        tok_slots: *mut c_void,
        tok_wts: *mut c_void,
        entries: *mut c_void,
        meta: *mut c_void,
        t: u32,
        topk: u32,
        ne: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_mxfp4_gather_indexed_verify(
        table: *mut c_void,
        table_off: usize,
        entries: *mut c_void,
        meta: *mut c_void,
        x: *mut c_void,
        out: *mut c_void,
        m: u32,
        k: u32,
        max_entries: u32,
        is_w1: u32,
        relu_limit: f32,
    );
    pub fn mist_mtl_enc_mxfp4_gemv(
        w: *mut c_void,
        w_off: u32,
        s: *mut c_void,
        s_off: u32,
        x: *mut c_void,
        x_off: usize,
        out: *mut c_void,
        out_off: usize,
        m: u32,
        k: u32,
        relu_limit: f32,
    );
    pub fn mist_mtl_enc_pezzulli_mxfp4_gemv(
        w: *mut c_void,
        w_off: u32,
        s3: *mut c_void,
        row_off: *mut c_void,
        esc: *mut c_void,
        x: *mut c_void,
        x_off: usize,
        out: *mut c_void,
        out_off: usize,
        m: u32,
        k: u32,
        base_scale: u32,
        relu_limit: f32,
    );
    pub fn mist_mtl_enc_mxfp4_gemm_batch(
        w: *mut c_void,
        w_off: u32,
        s: *mut c_void,
        s_off: u32,
        x: *mut c_void,
        x_off: usize,
        out: *mut c_void,
        out_off: usize,
        m: u32,
        k: u32,
        b: u32,
        relu_limit: f32,
    );
    pub fn mist_mtl_enc_pezzulli_mxfp4_gemm_batch(
        w: *mut c_void,
        w_off: u32,
        s3: *mut c_void,
        row_off: *mut c_void,
        esc: *mut c_void,
        x: *mut c_void,
        x_off: usize,
        out: *mut c_void,
        out_off: usize,
        m: u32,
        k: u32,
        b: u32,
        base_scale: u32,
        relu_limit: f32,
    );
    pub fn mist_mtl_enc_moe_accum(
        exp_outs: *mut c_void,
        weights: *mut c_void,
        dst: *mut c_void,
        dim: u32,
        topk: u32,
    );
    pub fn mist_mtl_enc_flash_lm(
        w: *mut c_void,
        x: *mut c_void,
        blk_max: *mut c_void,
        blk_idx: *mut c_void,
        v: u32,
        k: u32,
        inv_t: f32,
        seed: u32,
    );
    pub fn mist_mtl_enc_bf16_gemm_off(
        w: *mut c_void,
        x: *mut c_void,
        x_off: usize,
        out: *mut c_void,
        out_off: usize,
        m: u32,
        k: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_bf16_gemm_decode_off(
        w: *mut c_void,
        x: *mut c_void,
        x_off: usize,
        out: *mut c_void,
        out_off: usize,
        m: u32,
        k: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_rms_norm_concat(
        e: *mut c_void,
        h: *mut c_void,
        norm_e: *mut c_void,
        norm_h: *mut c_void,
        out: *mut c_void,
        eps: f32,
        dim: u32,
        e_first: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_wide_read_batch(
        streams: *mut c_void,
        norm_w: *mut c_void,
        out: *mut c_void,
        pre_out: *mut c_void,
        r0: f32,
        r1: f32,
        r2: f32,
        eps: f32,
        dim: u32,
        write_pre: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_wide_write_batch(
        streams: *mut c_void,
        update: *mut c_void,
        ret0: f32,
        ret1: f32,
        ret2: f32,
        w0: f32,
        w1: f32,
        w2: f32,
        dim: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_rms_norm_batch(
        x: *mut c_void,
        w: *mut c_void,
        out: *mut c_void,
        eps: f32,
        dim: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_layer_norm_batch(
        x: *mut c_void,
        x_off: usize,
        w: *mut c_void,
        b: *mut c_void,
        out: *mut c_void,
        out_off: usize,
        eps: f32,
        dim: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_gdp_conv1d_batch(
        fused: *mut c_void,
        ring: *mut c_void,
        w_t: *mut c_void,
        out: *mut c_void,
        snap_ring: *mut c_void,
        ch: u32,
        head: u32,
        t: u32,
        fused_stride: u32,
        src_off: u32,
        save_snaps: u32,
    );
    pub fn mist_mtl_enc_gdp_recurrent_batch(
        ssm: *mut c_void,
        q_conv: *mut c_void,
        k_conv: *mut c_void,
        v_conv: *mut c_void,
        fused_all: *mut c_void,
        neg_exp_a: *mut c_void,
        dt_bias: *mut c_void,
        o_norm: *mut c_void,
        out_all: *mut c_void,
        snap_ssm: *mut c_void,
        t: u32,
        fused_stride: u32,
        beta_off: u32,
        decay_off: u32,
        gate_off: u32,
        eps: f32,
        lower_bnd: f32,
        save_snaps: u32,
    );
    pub fn mist_mtl_enc_gdp_recurrent_batch_split(
        ssm: *mut c_void,
        q_conv: *mut c_void,
        k_conv: *mut c_void,
        v_conv: *mut c_void,
        fused_all: *mut c_void,
        neg_exp_a: *mut c_void,
        dt_bias: *mut c_void,
        o_norm: *mut c_void,
        out_all: *mut c_void,
        snap_ssm: *mut c_void,
        t: u32,
        fused_stride: u32,
        beta_off: u32,
        decay_off: u32,
        gate_off: u32,
        eps: f32,
        lower_bnd: f32,
    );
    pub fn mist_mtl_enc_gdp_out_norm_batch(
        out_all: *mut c_void,
        o_norm: *mut c_void,
        t: u32,
        eps: f32,
    );
    pub fn mist_mtl_enc_gdp_recurrent_batch_nobarrier(
        ssm: *mut c_void,
        q_conv: *mut c_void,
        k_conv: *mut c_void,
        v_conv: *mut c_void,
        fused_all: *mut c_void,
        neg_exp_a: *mut c_void,
        dt_bias: *mut c_void,
        gb_scratch: *mut c_void,
        out_all: *mut c_void,
        t: u32,
        fused_stride: u32,
        beta_off: u32,
        decay_off: u32,
        gate_off: u32,
        lower_bnd: f32,
    );
    pub fn mist_mtl_enc_mxfp4_grouped_prefill(
        w_bufs: *const *mut c_void,
        w_offs: *const u32,
        s_bufs: *const *mut c_void,
        s_offs: *const u32,
        start_toks: *const u32,
        cnts: *const u32,
        n_experts: u32,
        x: *mut c_void,
        out: *mut c_void,
        m: u32,
        k: u32,
        relu_limit: f32,
    );
    pub fn mist_mtl_enc_copy_f32(
        src: *mut c_void,
        src_off: usize,
        dst: *mut c_void,
        dst_off: usize,
        n: u32,
    );
    pub fn mist_mtl_enc_moe_gather(
        src: *mut c_void,
        tok_idx: *mut c_void,
        dst: *mut c_void,
        dim: u32,
        total_slots: u32,
    );
    pub fn mist_mtl_enc_moe_scatter_accum(
        exp_outs: *mut c_void,
        slot_tok: *mut c_void,
        slot_wt: *mut c_void,
        dst: *mut c_void,
        dim: u32,
        total_slots: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_moe_gather_accum_topk(
        exp_outs: *mut c_void,
        tok_slots: *mut c_void,
        tok_wts: *mut c_void,
        dst: *mut c_void,
        dim: u32,
        topk: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_dsa_mqa_split_batch(
        q: *mut c_void,
        kv_pages: *mut c_void,
        sel_idx: *mut c_void,
        cold_kv: *mut c_void,
        part_o: *mut c_void,
        part_m: *mut c_void,
        part_l: *mut c_void,
        out: *mut c_void,
        t: u32,
        base_pos: u32,
        topk: u32,
        n_splits: u32,
    );
    pub fn mist_mtl_enc_flash_lm_batch(
        w: *mut c_void,
        x: *mut c_void,
        blk_max: *mut c_void,
        blk_idx: *mut c_void,
        v: u32,
        k: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_vision_rope2d(
        q: *mut c_void,
        k: *mut c_void,
        cos_tab: *mut c_void,
        sin_tab: *mut c_void,
        n_tok: u32,
        n_heads: u32,
        head_dim: u32,
    );
    pub fn mist_mtl_enc_vision_attn(
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        out: *mut c_void,
        n_tok: u32,
        n_heads: u32,
        head_dim: u32,
        scale: f32,
    );
    pub fn mist_mtl_enc_vision_swiglu(gate: *mut c_void, up: *mut c_void, dst: *mut c_void, n: u32);
    pub fn mist_mtl_enc_vision_gelu_tanh(x: *mut c_void, n: u32);
    pub fn mist_mtl_enc_vision_gelu_exact(x: *mut c_void, n: u32);
    pub fn mist_mtl_enc_gdp_recurrent_off(
        ssm: *mut c_void,
        q_conv: *mut c_void,
        q_off: usize,
        k_conv: *mut c_void,
        k_off: usize,
        v_conv: *mut c_void,
        v_off: usize,
        beta_raw: *mut c_void,
        beta_off: usize,
        decay_raw: *mut c_void,
        decay_off: usize,
        neg_exp_a: *mut c_void,
        dt_bias: *mut c_void,
        gate_all: *mut c_void,
        gate_off: usize,
        o_norm: *mut c_void,
        out_all: *mut c_void,
        out_off: usize,
        eps: f32,
        lower_bnd: f32,
    );
    pub fn mist_mtl_enc_dsa_mqa_off(
        q: *mut c_void,
        q_off: usize,
        kv_pages: *mut c_void,
        sel_idx: *mut c_void,
        sel_off: usize,
        cold_kv: *mut c_void,
        out: *mut c_void,
        out_off: usize,
        n_act: u32,
        use_sel: u32,
    );
    pub fn mist_mtl_enc_dsa_mqa_split_off(
        q: *mut c_void,
        q_off: usize,
        kv_pages: *mut c_void,
        sel_idx: *mut c_void,
        sel_off: usize,
        cold_kv: *mut c_void,
        part_o: *mut c_void,
        part_o_off: usize,
        part_m: *mut c_void,
        part_m_off: usize,
        part_l: *mut c_void,
        part_l_off: usize,
        out: *mut c_void,
        out_off: usize,
        n_act: u32,
        use_sel: u32,
        n_splits: u32,
    );
    pub fn mist_mtl_enc_dsa_indexer_off(
        idx_q: *mut c_void,
        iq_off: usize,
        idx_w: *mut c_void,
        iw_off: usize,
        kv_pages: *mut c_void,
        scores: *mut c_void,
        scores_off: usize,
        n_kv: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_gdp_conv1d_batch_off(
        fused: *mut c_void,
        fused_off: usize,
        ring: *mut c_void,
        w_t: *mut c_void,
        out: *mut c_void,
        out_off: usize,
        snap_ring: *mut c_void,
        ch: u32,
        head: u32,
        t: u32,
        fused_stride: u32,
        src_off: u32,
        save_snaps: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_gdp_recurrent_batch_off(
        ssm: *mut c_void,
        q_conv: *mut c_void,
        q_off: usize,
        k_conv: *mut c_void,
        k_off: usize,
        v_conv: *mut c_void,
        v_off: usize,
        fused_all: *mut c_void,
        fused_off: usize,
        neg_exp_a: *mut c_void,
        dt_bias: *mut c_void,
        o_norm: *mut c_void,
        out_all: *mut c_void,
        out_off: usize,
        snap_ssm: *mut c_void,
        t: u32,
        fused_stride: u32,
        beta_off: u32,
        decay_off: u32,
        gate_off: u32,
        eps: f32,
        lower_bnd: f32,
        save_snaps: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_dsa_mqa_split_batch_off(
        q: *mut c_void,
        q_off: usize,
        kv_pages: *mut c_void,
        sel_idx: *mut c_void,
        sel_off: usize,
        cold_kv: *mut c_void,
        part_o: *mut c_void,
        part_o_off: usize,
        part_m: *mut c_void,
        part_m_off: usize,
        part_l: *mut c_void,
        part_l_off: usize,
        out: *mut c_void,
        out_off: usize,
        t: u32,
        base_pos: u32,
        topk: u32,
        n_splits: u32,
    );
    pub fn mist_mtl_enc_flash_lm_batch_off(
        w: *mut c_void,
        x: *mut c_void,
        x_off: usize,
        blk_max: *mut c_void,
        blk_max_off: usize,
        blk_idx: *mut c_void,
        blk_idx_off: usize,
        v: u32,
        k: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_lora_add(
        a: *mut c_void,
        bt: *mut c_void,
        x: *mut c_void,
        x_off: usize,
        h: *mut c_void,
        y: *mut c_void,
        y_off: usize,
        m: u32,
        k: u32,
        r: u32,
        t: u32,
        x_stride: u32,
        y_stride: u32,
        y_col_off: u32,
        scale: f32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_lora_add_multi(
        a_bufs: *const *mut c_void,
        bt_bufs: *const *mut c_void,
        ranks: *const u32,
        scales: *const f32,
        b: u32,
        max_r: u32,
        x: *mut c_void,
        x_off: usize,
        h: *mut c_void,
        y: *mut c_void,
        y_off: usize,
        m: u32,
        k: u32,
        x_stride: u32,
        y_stride: u32,
        y_col_off: u32,
    );
    pub fn mist_decode_image_rgb(
        data: *const u8,
        len: usize,
        out_w: *mut u32,
        out_h: *mut u32,
        out_rgb: *mut *mut u8,
    ) -> i32;
    pub fn mist_free_bytes(ptr: *mut u8);

    // ---------- Native LoRA Training Kernels ----------
    pub(super) fn mist_metal_init_train() -> i32;
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_bf16_gemm_nt_off(
        w: *mut c_void,
        dy: *mut c_void,
        dy_off: usize,
        dx: *mut c_void,
        dx_off: usize,
        m: u32,
        k: u32,
        t: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_lora_bwd(
        a: *mut c_void,
        bt: *mut c_void,
        da: *mut c_void,
        dbt: *mut c_void,
        x: *mut c_void,
        x_off: usize,
        dy: *mut c_void,
        dy_off: usize,
        dx: *mut c_void,
        dx_off: usize,
        h_scratch: *mut c_void,
        dh_scratch: *mut c_void,
        m: u32,
        k: u32,
        r: u32,
        t: u32,
        dy_stride: u32,
        dy_col_off: u32,
        scale: f32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_mxfp4_grouped_nt(
        w_bufs: *const *mut c_void,
        w_offs: *const u32,
        s_bufs: *const *mut c_void,
        s_offs: *const u32,
        start_toks: *const u32,
        cnts: *const u32,
        n_experts: u32,
        dy: *mut c_void,
        dx: *mut c_void,
        m: u32,
        k: u32,
    );
    pub fn mist_mtl_enc_train_clamped_sq_relu_bwd(
        z: *mut c_void,
        dy: *mut c_void,
        dz: *mut c_void,
        n: u32,
        limit: f32,
    );
    pub fn mist_mtl_enc_train_rms_norm_bwd(
        x: *mut c_void,
        w: *mut c_void,
        dy: *mut c_void,
        dx: *mut c_void,
        eps: f32,
        dim: u32,
        t: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_wide_read_bwd(
        streams: *mut c_void,
        norm_w: *mut c_void,
        d_cur: *mut c_void,
        d_streams: *mut c_void,
        r0: f32,
        r1: f32,
        r2: f32,
        eps: f32,
        dim: u32,
        t: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_wide_write_bwd(
        d_streams: *mut c_void,
        d_update: *mut c_void,
        ret0: f32,
        ret1: f32,
        ret2: f32,
        w0: f32,
        w1: f32,
        w2: f32,
        dim: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_train_moe_gather_accum_bwd(
        d_lat_acc: *mut c_void,
        slot_tok: *mut c_void,
        slot_wt: *mut c_void,
        d_out_pack: *mut c_void,
        lat: u32,
        total_slots: u32,
    );
    pub fn mist_mtl_enc_train_moe_gather_bwd(
        d_x_pack: *mut c_void,
        tok_slots: *mut c_void,
        d_lat_in: *mut c_void,
        lat: u32,
        topk: u32,
        t: u32,
    );
    pub fn mist_mtl_enc_train_vec_add_inplace(dst: *mut c_void, src: *mut c_void, n: u32);
    pub fn mist_mtl_enc_train_wave_gather_pair(
        x_src: *mut c_void,
        dout_src: *mut c_void,
        slot_src: *mut c_void,
        x_dst: *mut c_void,
        dout_dst: *mut c_void,
        lat: u32,
        sub_slots: u32,
    );
    pub fn mist_mtl_enc_train_wave_scatter(
        dx_src: *mut c_void,
        slot_dst: *mut c_void,
        dx_dst: *mut c_void,
        lat: u32,
        sub_slots: u32,
    );
    pub fn mist_mtl_enc_train_f32_to_bf16(src: *mut c_void, dst: *mut c_void, n: u32);
    pub fn mist_mtl_enc_train_bf16_to_f32(src: *mut c_void, dst: *mut c_void, n: u32);
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_conv1d_fwd(
        fused: *mut c_void,
        w_t: *mut c_void,
        doc_id: *mut c_void,
        out: *mut c_void,
        ch: u32,
        t: u32,
        fused_stride: u32,
        src_off: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_conv1d_bwd(
        fused: *mut c_void,
        w_t: *mut c_void,
        doc_id: *mut c_void,
        d_out: *mut c_void,
        d_fused: *mut c_void,
        ch: u32,
        t: u32,
        fused_stride: u32,
        src_off: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_prep_fwd(
        q_conv: *mut c_void,
        k_conv: *mut c_void,
        fused_all: *mut c_void,
        neg_exp_a: *mut c_void,
        dt_bias: *mut c_void,
        q_norm: *mut c_void,
        k_norm: *mut c_void,
        inv_norms: *mut c_void,
        gb_out: *mut c_void,
        h: u32,
        t: u32,
        fused_stride: u32,
        beta_off: u32,
        decay_off: u32,
        lower_bnd: f32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_prep_bwd(
        q_norm: *mut c_void,
        k_norm: *mut c_void,
        inv_norms: *mut c_void,
        gb_in: *mut c_void,
        fused_all: *mut c_void,
        neg_exp_a: *mut c_void,
        dt_bias: *mut c_void,
        d_q_norm: *mut c_void,
        d_k_norm: *mut c_void,
        d_gb: *mut c_void,
        d_q_conv: *mut c_void,
        d_k_conv: *mut c_void,
        d_fused: *mut c_void,
        h: u32,
        t: u32,
        fused_stride: u32,
        beta_off: u32,
        decay_off: u32,
        lower_bnd: f32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_rec_fwd_ckpt(
        q_norm: *mut c_void,
        k_norm: *mut c_void,
        v_conv: *mut c_void,
        gb_in: *mut c_void,
        doc_id: *mut c_void,
        o_raw: *mut c_void,
        s_ckpt: *mut c_void,
        h: u32,
        t: u32,
        chunk_sz: u32,
        save_ck: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_gate_norm_fwd(
        o_raw: *mut c_void,
        fused_all: *mut c_void,
        o_norm: *mut c_void,
        out_all: *mut c_void,
        h: u32,
        t: u32,
        fused_stride: u32,
        gate_off: u32,
        eps: f32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_gate_norm_bwd(
        o_raw: *mut c_void,
        fused_all: *mut c_void,
        o_norm: *mut c_void,
        d_out: *mut c_void,
        d_o_raw: *mut c_void,
        d_fused: *mut c_void,
        h: u32,
        t: u32,
        fused_stride: u32,
        gate_off: u32,
        eps: f32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_chunk_replay(
        s_ckpt: *mut c_void,
        k_norm: *mut c_void,
        v_conv: *mut c_void,
        gb_in: *mut c_void,
        doc_id: *mut c_void,
        s_chunk: *mut c_void,
        h: u32,
        chunk_idx: u32,
        t_start: u32,
        t_end: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_gdp_chunk_bwd(
        ds_carry: *mut c_void,
        s_chunk: *mut c_void,
        q_norm: *mut c_void,
        k_norm: *mut c_void,
        v_conv: *mut c_void,
        gb_in: *mut c_void,
        doc_id: *mut c_void,
        d_o_raw: *mut c_void,
        d_q_norm: *mut c_void,
        d_k_norm: *mut c_void,
        d_v_conv: *mut c_void,
        d_gb: *mut c_void,
        h: u32,
        t_start: u32,
        t_end: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_dsa_mqa_fwd_lse(
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        doc_id: *mut c_void,
        o: *mut c_void,
        lse: *mut c_void,
        t: u32,
        nh: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_dsa_mqa_bwd(
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        o: *mut c_void,
        do_buf: *mut c_void,
        lse: *mut c_void,
        d_scratch: *mut c_void,
        doc_id: *mut c_void,
        dq: *mut c_void,
        dk: *mut c_void,
        dv: *mut c_void,
        t: u32,
        nh: u32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_ce_loss_grad(
        logits: *mut c_void,
        targets: *mut c_void,
        targets_off: usize,
        losses: *mut c_void,
        losses_off: usize,
        b_tok: u32,
        v: u32,
        inv_n_valid: f32,
    );
    #[allow(clippy::too_many_arguments)]
    pub fn mist_mtl_enc_train_adamw_step(
        param: *mut c_void,
        grad: *mut c_void,
        m_buf: *mut c_void,
        v_buf: *mut c_void,
        n: u32,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        wd: f32,
        bc1_inv: f32,
        bc2_inv: f32,
        grad_scale: f32,
    );
}
