// Direct Metal 3 GPU backend implementation (shaders live in `mist_shaders.metal`).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <Accelerate/Accelerate.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <pthread/qos.h>
#import <sys/sysctl.h>
#import <mach/mach.h>
#import <mach/task_info.h>
#import <malloc/malloc.h>
#import <stdatomic.h>
#import <stdint.h>
#import <stdio.h>
#import <stdlib.h>
#import <string.h>

// Shader sources generated into the build directory by `build.rs`.
#include "mist_shaders.inc"
#include "mist_shaders_train.inc"

// Compile-time SDK feature guards so `mist` builds cleanly across macOS 14 / 15 / 26+ SDKs.
#ifndef MIST_HAS_RESIDENCY_SET_SDK
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 150000
#define MIST_HAS_RESIDENCY_SET_SDK 1
#else
#define MIST_HAS_RESIDENCY_SET_SDK 0
#endif
#endif

#ifndef MIST_HAS_METAL4_SDK
#if defined(__MAC_OS_X_VERSION_MAX_ALLOWED) && __MAC_OS_X_VERSION_MAX_ALLOWED >= 260000
#define MIST_HAS_METAL4_SDK 1
#else
#define MIST_HAS_METAL4_SDK 0
#endif
#endif

// ============================================================================
// Direct Metal 3 GPU Backend (Zero-Copy UMA StorageModeShared, Batched CBs)
// Strict IEEE-754 lossless math (`fastMathEnabled = NO`).
// ============================================================================


@interface MistMetalEngine : NSObject {
@public
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLLibrary> library;
    id<MTLComputePipelineState> pso_wide_read;
    id<MTLComputePipelineState> pso_wide_write;
    id<MTLComputePipelineState> pso_rms_norm;
    id<MTLComputePipelineState> pso_layer_norm;
    id<MTLComputePipelineState> pso_bf16_gemv;
    id<MTLComputePipelineState> pso_bf16_gemv_even;
    id<MTLComputePipelineState> pso_bf16_gemm;
    id<MTLComputePipelineState> pso_bf16_gemm_b[5];    // [1..4] specialized FC_BATCH_B (2 rows/SG)
    id<MTLComputePipelineState> pso_bf16_gemm_4r;      // dynamic FC_BATCH_B (4 rows/SG for T>=3, M>=1536)
    id<MTLComputePipelineState> pso_bf16_gemm_4r_b[5]; // [3..4] specialized FC_BATCH_B (4 rows/SG)
    id<MTLComputePipelineState> pso_bf16_gemm_sg;
    id<MTLComputePipelineState> pso_bf16_gemm_sg64;
    id<MTLComputePipelineState> pso_bf16_gemm_nax;
    id<MTLComputePipelineState> pso_bf16_gemm_nax32;
    id<MTLComputePipelineState> pso_clamped_sq_relu;
    id<MTLComputePipelineState> pso_vec_add;
    id<MTLComputePipelineState> pso_gdp_conv1d;
    id<MTLComputePipelineState> pso_gdp_recurrent;
    id<MTLComputePipelineState> pso_dsa_mqa[2][2];
    id<MTLComputePipelineState> pso_dsa_mqa_split[2][2];
    id<MTLComputePipelineState> pso_dsa_mqa_merge;
    id<MTLComputePipelineState> pso_dsa_mqa_split_batch[2];
    id<MTLComputePipelineState> pso_dsa_mqa_merge_batch;
    id<MTLComputePipelineState> pso_dsa_mqa_batch[2];
    id<MTLComputePipelineState> pso_dsa_mqa_batch_sg[2];
    id<MTLComputePipelineState> pso_dsa_indexer;
    id<MTLComputePipelineState> pso_dsa_indexer_batch;
    id<MTLComputePipelineState> pso_dsa_indexer_batch_sg;
    id<MTLComputePipelineState> pso_dsa_topk_clear;
    id<MTLComputePipelineState> pso_dsa_topk_hist_hi;
    id<MTLComputePipelineState> pso_dsa_topk_find_hi;
    id<MTLComputePipelineState> pso_dsa_topk_hist_mid;
    id<MTLComputePipelineState> pso_dsa_topk_find_mid;
    id<MTLComputePipelineState> pso_dsa_topk_hist_lo;
    id<MTLComputePipelineState> pso_dsa_topk_find_lo;
    id<MTLComputePipelineState> pso_dsa_topk_count_tg;
    id<MTLComputePipelineState> pso_dsa_topk_scan_tg;
    id<MTLComputePipelineState> pso_dsa_topk_gather;
    id<MTLComputePipelineState> pso_dsa_topk_batch_tg;
    id<MTLComputePipelineState> pso_mxfp4_gemv[2][2];      // [even_m][has_relu]
    id<MTLComputePipelineState> pso_mxfp4_gather_gemv[2][2]; // [shared_x][has_relu]
    id<MTLComputePipelineState> pso_mxfp4_gather_indexed[2][2]; // [is_w1][has_relu]
    id<MTLComputePipelineState> pso_mxfp4_gather_indexed_verify[2][2]; // [is_w1][has_relu]
    id<MTLComputePipelineState> pso_mxfp4_gather_gemm_batch[2]; // [has_relu]
    id<MTLComputePipelineState> pso_moe_router_topk;
    id<MTLComputePipelineState> pso_moe_verify_bucket;
    id<MTLComputePipelineState> pso_write_sentinel;
    id<MTLBuffer> b_sentinel;
    uint32_t sent_seq;
    BOOL use_spin_wait;
    BOOL in_concurrent3;
    id<MTLComputePipelineState> pso_pezzulli_mxfp4_gemv;
    id<MTLComputePipelineState> pso_mxfp4_gemm_batch[5][2];// [B: 0=dyn, 1..4=const][has_relu]
    id<MTLComputePipelineState> pso_pezzulli_mxfp4_gemm_batch;
    id<MTLComputePipelineState> pso_mxfp4_gemm_sg;
    id<MTLComputePipelineState> pso_mxfp4_gemm_sg64[2]; // [has_relu]
    id<MTLComputePipelineState> pso_mxfp4_grouped_sg64[2]; // [has_relu]
    id<MTLComputePipelineState> pso_mxfp4_grouped_sg32[2]; // [has_relu]
    id<MTLComputePipelineState> pso_mxfp4_grouped_sg16[2]; // [has_relu]
    id<MTLComputePipelineState> pso_mxfp4_grouped_sg8[2];  // [has_relu]
    id<MTLComputePipelineState> pso_mxfp4_gemm_nax[2];  // [has_relu] (Apple10 / M5 MPP NAX)
    id<MTLComputePipelineState> pso_pezzulli_mxfp4_gemm_sg;
    id<MTLComputePipelineState> pso_moe_accum;
    id<MTLComputePipelineState> pso_flash_lm;
    id<MTLComputePipelineState> pso_rms_norm_concat;
    id<MTLComputePipelineState> pso_wide_read_batch;
    id<MTLComputePipelineState> pso_wide_write_batch;
    id<MTLComputePipelineState> pso_rms_norm_batch;
    id<MTLComputePipelineState> pso_layer_norm_batch;
    id<MTLComputePipelineState> pso_gdp_conv1d_batch;
    id<MTLComputePipelineState> pso_gdp_recurrent_batch;
    id<MTLComputePipelineState> pso_gdp_recurrent_batch_split;
    id<MTLComputePipelineState> pso_gdp_prep_batch;
    id<MTLComputePipelineState> pso_gdp_recurrent_batch_nobarrier;
    id<MTLComputePipelineState> pso_gdp_out_norm_batch;
    id<MTLComputePipelineState> pso_copy_f32;
    id<MTLComputePipelineState> pso_moe_gather;
    id<MTLComputePipelineState> pso_moe_scatter_accum;
    id<MTLComputePipelineState> pso_moe_gather_accum_topk;
    id<MTLComputePipelineState> pso_flash_lm_batch[5]; // [0]=dyn, [1..4]=const T
    id<MTLComputePipelineState> pso_vision_rope2d;
    id<MTLComputePipelineState> pso_vision_attn;
    id<MTLComputePipelineState> pso_vision_swiglu;
    id<MTLComputePipelineState> pso_vision_gelu_tanh;
    id<MTLComputePipelineState> pso_vision_gelu_exact;
    id<MTLComputePipelineState> pso_lora_a_proj;
    id<MTLComputePipelineState> pso_lora_b_add;
    id<MTLComputePipelineState> pso_lora_a_proj_multi;
    id<MTLComputePipelineState> pso_lora_b_add_multi;

    // Lazy-initialized native LoRA training library & PSOs
    id<MTLLibrary> train_library;
    id<MTLComputePipelineState> pso_train_bf16_gemm_nt;
    id<MTLComputePipelineState> pso_train_lora_bwd_dy_b;
    id<MTLComputePipelineState> pso_train_lora_bwd_dx_add;
    id<MTLComputePipelineState> pso_train_lora_bwd_grad_mat;
    id<MTLComputePipelineState> pso_train_mxfp4_grouped_nt64;
    id<MTLComputePipelineState> pso_train_mxfp4_grouped_nt32;
    id<MTLComputePipelineState> pso_train_clamped_sq_relu_bwd;
    id<MTLComputePipelineState> pso_train_rms_norm_bwd;
    id<MTLComputePipelineState> pso_train_wide_read_bwd;
    id<MTLComputePipelineState> pso_train_wide_write_bwd;
    id<MTLComputePipelineState> pso_train_moe_gather_accum_bwd;
    id<MTLComputePipelineState> pso_train_moe_gather_bwd;
    id<MTLComputePipelineState> pso_train_vec_add_inplace;
    id<MTLComputePipelineState> pso_train_wave_gather_pair;
    id<MTLComputePipelineState> pso_train_wave_scatter;
    id<MTLComputePipelineState> pso_train_f32_to_bf16;
    id<MTLComputePipelineState> pso_train_bf16_to_f32;
    id<MTLComputePipelineState> pso_train_gdp_conv1d_fwd;
    id<MTLComputePipelineState> pso_train_gdp_conv1d_bwd;
    id<MTLComputePipelineState> pso_train_gdp_prep_fwd;
    id<MTLComputePipelineState> pso_train_gdp_prep_bwd;
    id<MTLComputePipelineState> pso_train_gdp_rec_fwd_ckpt;
    id<MTLComputePipelineState> pso_train_gdp_gate_norm_fwd;
    id<MTLComputePipelineState> pso_train_gdp_gate_norm_bwd;
    id<MTLComputePipelineState> pso_train_gdp_chunk_replay;
    id<MTLComputePipelineState> pso_train_gdp_chunk_bwd;
    id<MTLComputePipelineState> pso_train_dsa_mqa_fwd_lse;
    id<MTLComputePipelineState> pso_train_dsa_mqa_bwd_pre;
    id<MTLComputePipelineState> pso_train_dsa_mqa_bwd_dq;
    id<MTLComputePipelineState> pso_train_dsa_mqa_bwd_dkv;
    id<MTLComputePipelineState> pso_train_ce_loss_grad;
    id<MTLComputePipelineState> pso_train_adamw_step;

    id<MTLCommandBuffer> cur_cb;
    id<MTLComputeCommandEncoder> cur_enc;
    id<MTLFence> enc_fence;
    NSMutableArray<id<MTLCommandBuffer>> *pending_cbs;
    uint32_t gdp_heads;
    uint32_t dsa_q_heads;
    uint32_t dsa_idx_heads;
    uint32_t mqa_q_groups;

    // ------------------------------------------------------------------------
    // EXPERIMENTAL Metal 4 (MTL4) Backend (unverified on M5 / Metal 4 hardware)
    // Uses MTL4CommandQueue + MTL4CommandAllocator + MTL4CommandBuffer +
    // MTL4ArgumentTable + MTLResidencySet + MTLSharedEvent + UMA const ring.
    // ------------------------------------------------------------------------
    BOOL use_metal4;
    BOOL has_apple10_nax;
    BOOL use_nax;
    BOOL is_experimental_m5;
    BOOL in_concurrent4;
    BOOL has_dispatched4;
    BOOL residency_dirty;
#if MIST_HAS_RESIDENCY_SET_SDK
    id<MTLResidencySet> residency_set API_AVAILABLE(macos(15.0));
#endif
#if MIST_HAS_METAL4_SDK
    id<MTL4CommandQueue> queue4 API_AVAILABLE(macos(26.0));
    id<MTL4CommandAllocator> alloc4 API_AVAILABLE(macos(26.0));
    id<MTL4CommandBuffer> cb4 API_AVAILABLE(macos(26.0));
    id<MTL4ComputeCommandEncoder> enc4 API_AVAILABLE(macos(26.0));
    id<MTL4ArgumentTable> arg_table4 API_AVAILABLE(macos(26.0));
    NSMutableArray<id<MTL4CommandBuffer>> *pending_cbs4 API_AVAILABLE(macos(26.0));
    NSMutableArray<id<MTL4CommandAllocator>> *pending_allocs4 API_AVAILABLE(macos(26.0));
    NSMutableArray<id<MTLBuffer>> *overflow_const4;
    id<MTLSharedEvent> sync_event4;
    uint64_t sync_val4;
    id<MTLBuffer> const_ring4;
    size_t const_off4;
    size_t const_cap4;
#endif
}
@end

@implementation MistMetalEngine
@end

static MistMetalEngine *g_eng = nil;

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name,
                                            BOOL *all_ok) {
    NSError *err = nil;
    id<MTLFunction> fn = [lib newFunctionWithName:name];
    if (!fn) {
        fprintf(stderr, "[mist-metal] missing kernel %s\n", [name UTF8String]);
        if (all_ok) *all_ok = NO;
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[mist-metal] PSO err %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        if (all_ok) *all_ok = NO;
    }
    return pso;
}

static id<MTLComputePipelineState> make_pso_fc(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name,
                                               BOOL even_m, uint32_t batch_b, BOOL has_relu, BOOL use_sel,
                                               BOOL *all_ok) {
    NSError *err = nil;
    MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
    bool b_even = (even_m != NO);
    uint32_t u_b = batch_b;
    bool b_relu = (has_relu != NO);
    bool b_sel = (use_sel != NO);
    [fcv setConstantValue:&b_even type:MTLDataTypeBool atIndex:0];
    [fcv setConstantValue:&u_b    type:MTLDataTypeUInt atIndex:1];
    [fcv setConstantValue:&b_relu type:MTLDataTypeBool atIndex:2];
    [fcv setConstantValue:&b_sel  type:MTLDataTypeBool atIndex:3];
    bool b_cold = false;
    [fcv setConstantValue:&b_cold type:MTLDataTypeBool atIndex:4];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) {
        fprintf(stderr, "[mist-metal] missing FC kernel %s: %s\n", [name UTF8String],
                err ? [[err localizedDescription] UTF8String] : "unknown");
        if (all_ok) *all_ok = NO;
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[mist-metal] PSO FC err %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        if (all_ok) *all_ok = NO;
    }
    return pso;
}

static id<MTLComputePipelineState> make_pso_dsa(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name,
                                                BOOL use_sel, BOOL has_cold, uint32_t q_heads,
                                                BOOL *all_ok) {
    NSError *err = nil;
    MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
    bool b_sel = (use_sel != NO);
    bool b_cold = (has_cold != NO);
    [fcv setConstantValue:&b_sel   type:MTLDataTypeBool atIndex:3];
    [fcv setConstantValue:&b_cold  type:MTLDataTypeBool atIndex:4];
    [fcv setConstantValue:&q_heads type:MTLDataTypeUInt atIndex:6];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) {
        fprintf(stderr, "[mist-metal] missing DSA FC kernel %s: %s\n", [name UTF8String],
                err ? [[err localizedDescription] UTF8String] : "unknown");
        if (all_ok) *all_ok = NO;
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[mist-metal] PSO DSA FC err %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        if (all_ok) *all_ok = NO;
    }
    return pso;
}

static id<MTLComputePipelineState> make_pso_model_fc(id<MTLDevice> dev, id<MTLLibrary> lib, NSString *name,
                                                     uint32_t gdp_heads, uint32_t q_heads,
                                                     uint32_t idx_heads, BOOL *all_ok) {
    NSError *err = nil;
    MTLFunctionConstantValues *fcv = [[MTLFunctionConstantValues alloc] init];
    [fcv setConstantValue:&gdp_heads type:MTLDataTypeUInt atIndex:5];
    [fcv setConstantValue:&q_heads   type:MTLDataTypeUInt atIndex:6];
    [fcv setConstantValue:&idx_heads type:MTLDataTypeUInt atIndex:7];
    id<MTLFunction> fn = [lib newFunctionWithName:name constantValues:fcv error:&err];
    if (!fn) {
        fprintf(stderr, "[mist-metal] missing model FC kernel %s: %s\n", [name UTF8String],
                err ? [[err localizedDescription] UTF8String] : "unknown");
        if (all_ok) *all_ok = NO;
        return nil;
    }
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        fprintf(stderr, "[mist-metal] PSO model FC err %s: %s\n", [name UTF8String], [[err localizedDescription] UTF8String]);
        if (all_ok) *all_ok = NO;
    }
    return pso;
}

static BOOL mist_compile_model_psos(MistMetalEngine *e, uint32_t gdp_heads,
                                    uint32_t dsa_q_heads, uint32_t dsa_idx_heads,
                                    BOOL *all_ok) {
    if (gdp_heads == 0 || dsa_q_heads == 0 || (dsa_q_heads % 16u) != 0u || dsa_idx_heads == 0) {
        fprintf(stderr, "[mist-metal] unsupported model head shapes: gdp=%u dsa_q=%u dsa_idx=%u\n",
                gdp_heads, dsa_q_heads, dsa_idx_heads);
        if (all_ok) *all_ok = NO;
        return NO;
    }
    uint32_t q_groups = dsa_q_heads / 16u;
    id<MTLDevice> dev = e->device;
    id<MTLLibrary> lib = e->library;
    BOOL ok = YES;
    for (int us = 0; us < 2; us++) {
        for (int hc = 0; hc < 2; hc++) {
            e->pso_dsa_mqa[us][hc]       = make_pso_dsa(dev, lib, @"dsa_mqa_attn_k", us != 0, hc != 0, dsa_q_heads, &ok);
            e->pso_dsa_mqa_split[us][hc] = make_pso_dsa(dev, lib, @"dsa_mqa_split_k", us != 0, hc != 0, dsa_q_heads, &ok);
        }
    }
    e->pso_dsa_mqa_merge            = make_pso_model_fc(dev, lib, @"dsa_mqa_merge_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_dsa_mqa_merge_batch      = make_pso_model_fc(dev, lib, @"dsa_mqa_merge_batch_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_dsa_mqa_split_batch[0]   = make_pso_dsa(dev, lib, @"dsa_mqa_split_batch_k", NO, NO, dsa_q_heads, &ok);
    e->pso_dsa_mqa_split_batch[1]   = make_pso_dsa(dev, lib, @"dsa_mqa_split_batch_k", NO, YES, dsa_q_heads, &ok);
    e->pso_dsa_mqa_batch[0]         = make_pso_model_fc(dev, lib, @"dsa_mqa_batch_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_dsa_mqa_batch[1]         = make_pso_model_fc(dev, lib, @"dsa_mqa_batch_cold_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_dsa_mqa_batch_sg[0]      = make_pso_model_fc(dev, lib, @"dsa_mqa_batch_sg_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_dsa_mqa_batch_sg[1]      = make_pso_model_fc(dev, lib, @"dsa_mqa_batch_sg_cold_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_dsa_indexer              = make_pso_model_fc(dev, lib, @"dsa_indexer_score_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_dsa_indexer_batch        = make_pso_model_fc(dev, lib, @"dsa_indexer_score_batch_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_dsa_indexer_batch_sg     = make_pso_model_fc(dev, lib,
        (dsa_idx_heads == 4u) ? @"dsa_indexer_score_batch_sg_h4_k" : @"dsa_indexer_score_batch_sg_k",
        gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_gdp_recurrent_batch      = make_pso_model_fc(dev, lib, @"gdp_recurrent_batch_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_gdp_recurrent_batch_split = make_pso_model_fc(dev, lib, @"gdp_recurrent_batch_split_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_gdp_prep_batch           = make_pso_model_fc(dev, lib, @"gdp_prep_batch_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_gdp_recurrent_batch_nobarrier = make_pso_model_fc(dev, lib, @"gdp_recurrent_batch_nobarrier_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    e->pso_gdp_out_norm_batch       = make_pso_model_fc(dev, lib, @"gdp_out_norm_batch_k", gdp_heads, dsa_q_heads, dsa_idx_heads, &ok);
    if (!ok) {
        if (all_ok) *all_ok = NO;
        return NO;
    }
    e->gdp_heads = gdp_heads;
    e->dsa_q_heads = dsa_q_heads;
    e->dsa_idx_heads = dsa_idx_heads;
    e->mqa_q_groups = q_groups;
    return YES;
}

int mist_metal_configure_model(uint32_t gdp_heads, uint32_t dsa_q_heads, uint32_t dsa_idx_heads) {
    if (!g_eng) return -1;
    if (g_eng->gdp_heads == gdp_heads &&
        g_eng->dsa_q_heads == dsa_q_heads &&
        g_eng->dsa_idx_heads == dsa_idx_heads) {
        return 0;
    }
    @autoreleasepool {
        return mist_compile_model_psos(g_eng, gdp_heads, dsa_q_heads, dsa_idx_heads, NULL) ? 0 : -2;
    }
}

static inline void mist_residency_add(id<MTLBuffer> buf) {
    if (!g_eng || !buf) return;
#if MIST_HAS_RESIDENCY_SET_SDK
    if (@available(macOS 15.0, *)) {
        if (g_eng->residency_set) {
            @synchronized(g_eng->residency_set) {
                [g_eng->residency_set addAllocation:buf];
                g_eng->residency_dirty = YES;
            }
        }
    }
#endif
}

static inline void mist_residency_remove(id<MTLBuffer> buf) {
    if (!g_eng || !buf) return;
#if MIST_HAS_RESIDENCY_SET_SDK
    if (@available(macOS 15.0, *)) {
        if (g_eng->residency_set) {
            @synchronized(g_eng->residency_set) {
                [g_eng->residency_set removeAllocation:buf];
                g_eng->residency_dirty = YES;
            }
        }
    }
#endif
}

static inline void mist_residency_commit_if_dirty(void) {
    if (!g_eng || !g_eng->residency_dirty) return;
#if MIST_HAS_RESIDENCY_SET_SDK
    if (@available(macOS 15.0, *)) {
        if (g_eng->residency_set) {
            @synchronized(g_eng->residency_set) {
                if (g_eng->residency_dirty) {
                    [g_eng->residency_set commit];
                    g_eng->residency_dirty = NO;
                }
            }
        }
    }
#endif
}

void mist_mtl_flush_residency(void) {
    if (!g_eng) return;
    @autoreleasepool {
        mist_residency_commit_if_dirty();
    }
}

void mist_mtl_enc_use_resource_read(void *buf) {
    if (!g_eng || !buf) return;
#if MIST_HAS_RESIDENCY_SET_SDK
    if (g_eng->use_metal4 || g_eng->residency_set) return;
#else
    if (g_eng->use_metal4) return;
#endif
    if (g_eng->cur_enc) {
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf;
        [g_eng->cur_enc useResource:b usage:MTLResourceUsageRead];
    }
}

static inline void mist_enc_begin(id<MTLComputePipelineState> pso) {
    if (!g_eng->use_metal4) {
        [g_eng->cur_enc setComputePipelineState:pso];
        return;
    }
#if MIST_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
        if (!g_eng->in_concurrent4 && g_eng->has_dispatched4) {
            [g_eng->enc4 barrierAfterEncoderStages:MTLStageDispatch
                               beforeEncoderStages:MTLStageDispatch
                                 visibilityOptions:MTL4VisibilityOptionDevice];
        }
        [g_eng->enc4 setComputePipelineState:pso];
    }
#endif
}

static inline void mist_enc_buf(void *buf_handle, size_t offset, NSUInteger index) {
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)buf_handle;
    if (!g_eng->use_metal4) {
        [g_eng->cur_enc setBuffer:b offset:offset atIndex:index];
        return;
    }
#if MIST_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
        [g_eng->arg_table4 setAddress:([b gpuAddress] + (uint64_t)offset) atIndex:index];
    }
#endif
}

static inline void mist_enc_bytes(const void *ptr, size_t len, NSUInteger index) {
    if (!g_eng->use_metal4) {
        [g_eng->cur_enc setBytes:ptr length:len atIndex:index];
        return;
    }
#if MIST_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
        size_t aligned = (len + 15u) & ~15u;
        if (g_eng->const_off4 + aligned > g_eng->const_cap4) {
            // Retain the exhausted ring buffer until GPU completion instead of silently overwriting
            // live in-flight GPU uniforms, and allocate a fresh ring buffer for subsequent dispatches.
            size_t new_cap = g_eng->const_cap4;
            if (aligned > new_cap) new_cap = (aligned + 4095u) & ~4095u;
            id<MTLBuffer> fresh = [g_eng->device newBufferWithLength:new_cap options:MTLResourceStorageModeShared];
            if (fresh) {
                mist_residency_add(fresh);
                [g_eng->overflow_const4 addObject:g_eng->const_ring4];
                g_eng->const_ring4 = fresh;
                g_eng->const_cap4 = new_cap;
            }
            g_eng->const_off4 = 0;
        }
        size_t off = g_eng->const_off4;
        g_eng->const_off4 += aligned;
        uint8_t *dst = (uint8_t *)[g_eng->const_ring4 contents] + off;
        memcpy(dst, ptr, len);
        [g_eng->arg_table4 setAddress:([g_eng->const_ring4 gpuAddress] + (uint64_t)off) atIndex:index];
    }
#endif
}

static inline void mist_enc_dispatch(MTLSize grid, MTLSize tg) {
    if (!g_eng->use_metal4) {
        [g_eng->cur_enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        return;
    }
#if MIST_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
        [g_eng->enc4 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        g_eng->has_dispatched4 = YES;
    }
#endif
}

int mist_metal_supports_metal4(void) {
#if MIST_HAS_METAL4_SDK
    @autoreleasepool {
        id<MTLDevice> dev = g_eng ? g_eng->device : MTLCreateSystemDefaultDevice();
        if (!dev) return 0;
        if (@available(macOS 26.0, *)) {
            return [dev supportsFamily:MTLGPUFamilyMetal4] ? 1 : 0;
        }
        return 0;
    }
#else
    return 0;
#endif
}

int mist_metal_is_metal4(void) {
    return (g_eng && g_eng->use_metal4) ? 1 : 0;
}

int mist_metal_uses_nax(void) {
    return (g_eng && g_eng->use_nax) ? 1 : 0;
}

int mist_metal_has_residency_set(void) {
#if MIST_HAS_RESIDENCY_SET_SDK
    if (@available(macOS 15.0, *)) {
        return (g_eng && g_eng->residency_set != nil) ? 1 : 0;
    }
#endif
    return 0;
}

static BOOL mist_device_is_apple10_or_m5(id<MTLDevice> dev) {
    if (!dev) return NO;
#if MIST_HAS_METAL4_SDK
    if (@available(macOS 26.0, *)) {
        if ([dev supportsFamily:MTLGPUFamilyApple10]) {
            return YES;
        }
    }
#endif
    NSString *name = [dev name];
    if (name && [name rangeOfString:@"Apple M5" options:NSCaseInsensitiveSearch].location != NSNotFound) {
        return YES;
    }
    return NO;
}

int mist_metal_init_ex(int prefer_metal4) {
    if (g_eng) {
        if (prefer_metal4 && !g_eng->use_metal4) return -3;
        return 0;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -1;

        BOOL want_m4 = (prefer_metal4 != 0);
        BOOL active_m4 = NO;
        BOOL has_apple10 = NO;
        BOOL is_m5 = mist_device_is_apple10_or_m5(dev);

#if MIST_HAS_METAL4_SDK
        if (@available(macOS 26.0, *)) {
            has_apple10 = [dev supportsFamily:MTLGPUFamilyApple10];
            if (want_m4) {
                if (![dev supportsFamily:MTLGPUFamilyMetal4]) {
                    fprintf(stderr,
                            "[mist-metal4] EXPERIMENTAL: device '%s' does not advertise MTLGPUFamilyMetal4\n",
                            [[dev name] UTF8String]);
                    return -3;
                }
                active_m4 = YES;
            }
        } else if (want_m4) {
            fprintf(stderr, "[mist-metal4] EXPERIMENTAL: macOS 26.0+ is required for Metal 4 (MTL4)\n");
            return -3;
        }
#else
        if (want_m4) {
            fprintf(stderr, "[mist-metal4] EXPERIMENTAL: this binary was built without macOS 26+ Metal 4 SDK\n");
            return -3;
        }
#endif

        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
        // Strictly lossless IEEE-754!
#if MIST_HAS_RESIDENCY_SET_SDK
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            opts.fastMathEnabled = NO;
        }
#else
        opts.fastMathEnabled = NO;
#endif
#if MIST_HAS_METAL4_SDK
        if (@available(macOS 26.0, *)) {
            if (active_m4) {
                opts.languageVersion = MTLLanguageVersion4_0;
            }
        }
#endif
        id<MTLLibrary> lib = [dev newLibraryWithSource:kMistShaders options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[mist-metal] compile error: %s\n", [[err localizedDescription] UTF8String]);
            return -2;
        }

        MistMetalEngine *e = [[MistMetalEngine alloc] init];
        e->device = dev;
        e->library = lib;
        e->use_metal4 = active_m4;
        e->has_apple10_nax = has_apple10;
        e->is_experimental_m5 = is_m5;

        if (active_m4) {
#if MIST_HAS_METAL4_SDK
            if (@available(macOS 26.0, *)) {
                e->queue4 = [dev newMTL4CommandQueue];
                e->alloc4 = [dev newCommandAllocator];
                MTL4ArgumentTableDescriptor *atd = [[MTL4ArgumentTableDescriptor alloc] init];
                atd.maxBufferBindCount = 24;
                atd.initializeBindings = YES;
                e->arg_table4 = [dev newArgumentTableWithDescriptor:atd error:&err];
                e->sync_event4 = [dev newSharedEvent];
                e->sync_val4 = 0;
                e->const_cap4 = 16u * 1024u * 1024u; // 16 MiB UMA uniform ring
                e->const_ring4 = [dev newBufferWithLength:e->const_cap4 options:MTLResourceStorageModeShared];
                e->const_off4 = 0;
                e->pending_cbs4 = [NSMutableArray array];
                e->pending_allocs4 = [NSMutableArray array];
                e->overflow_const4 = [NSMutableArray array];

                MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
                rsd.initialCapacity = 8192;
                rsd.label = @"mist.mtl4.residency";
                e->residency_set = [dev newResidencySetWithDescriptor:rsd error:&err];

                if (!e->queue4 || !e->alloc4 || !e->arg_table4 || !e->sync_event4 || !e->const_ring4 || !e->residency_set) {
                    fprintf(stderr, "[mist-metal4] EXPERIMENTAL: failed to initialize MTL4 objects: %s\n",
                            err ? [[err localizedDescription] UTF8String] : "unknown");
                    return -4;
                }
                [e->residency_set addAllocation:e->const_ring4];
                [e->residency_set commit];
                [e->residency_set requestResidency];
                [e->queue4 addResidencySet:e->residency_set];
                e->residency_dirty = NO;
            }
#endif
        } else {
            e->queue = [dev newCommandQueue];
            e->enc_fence = [dev newFence];
#if MIST_HAS_RESIDENCY_SET_SDK
            // Experiment 6: Attach MTLResidencySet to Metal 3 CommandQueue (macOS 15+)
            if (@available(macOS 15.0, *)) {
                if (!getenv("MIST_NO_RESIDENCY")) {
                    MTLResidencySetDescriptor *rsd = [[MTLResidencySetDescriptor alloc] init];
                    rsd.initialCapacity = 8192;
                    rsd.label = @"mist.mtl3.residency";
                    e->residency_set = [dev newResidencySetWithDescriptor:rsd error:&err];
                    if (e->residency_set) {
                        [e->residency_set commit];
                        [e->residency_set requestResidency];
                        [e->queue addResidencySet:e->residency_set];
                        e->residency_dirty = NO;
                    }
                }
            }
#endif
        }

        BOOL all_ok = YES;
        e->pso_wide_read           = make_pso(dev, lib, @"wide_read_rmsnorm", &all_ok);
        e->pso_wide_write          = make_pso(dev, lib, @"wide_write_fused", &all_ok);
        e->pso_rms_norm            = make_pso(dev, lib, @"rms_norm_k", &all_ok);
        e->pso_layer_norm          = make_pso(dev, lib, @"layer_norm_k", &all_ok);
        e->pso_bf16_gemv           = make_pso_fc(dev, lib, @"bf16_gemv_k", NO, 0, NO, NO, &all_ok);
        e->pso_bf16_gemv_even      = make_pso_fc(dev, lib, @"bf16_gemv_k", YES, 0, NO, NO, &all_ok);
        e->pso_bf16_gemm           = make_pso_fc(dev, lib, @"bf16_gemm_batch_k", NO, 0, NO, NO, &all_ok);
        e->pso_bf16_gemm_4r        = make_pso_fc(dev, lib, @"bf16_gemm_batch_4r_k", NO, 0, NO, NO, &all_ok);
        for (uint32_t b = 1; b <= 4; b++) {
            e->pso_bf16_gemm_b[b]  = make_pso_fc(dev, lib, @"bf16_gemm_batch_k", NO, b, NO, NO, &all_ok);
            if (b >= 3) {
                e->pso_bf16_gemm_4r_b[b] = make_pso_fc(dev, lib, @"bf16_gemm_batch_4r_k", NO, b, NO, NO, &all_ok);
            }
        }
        e->pso_bf16_gemm_sg        = make_pso(dev, lib, @"bf16_gemm_sg_k", &all_ok);
        e->pso_bf16_gemm_sg64      = make_pso(dev, lib, @"bf16_gemm_sg64_k", &all_ok);
        e->pso_clamped_sq_relu     = make_pso(dev, lib, @"clamped_sq_relu_k", &all_ok);
        e->pso_vec_add             = make_pso(dev, lib, @"vec_add_k", &all_ok);
        e->pso_gdp_conv1d          = make_pso(dev, lib, @"gdp_conv1d_ring_k", &all_ok);
        e->pso_gdp_recurrent       = make_pso(dev, lib, @"gdp_recurrent_full_k", &all_ok);
        e->pso_dsa_topk_clear      = make_pso(dev, lib, @"dsa_topk_clear_k", &all_ok);
        e->pso_dsa_topk_hist_hi    = make_pso(dev, lib, @"dsa_topk_hist_hi_k", &all_ok);
        e->pso_dsa_topk_find_hi    = make_pso(dev, lib, @"dsa_topk_find_hi_k", &all_ok);
        e->pso_dsa_topk_hist_mid   = make_pso(dev, lib, @"dsa_topk_hist_mid_k", &all_ok);
        e->pso_dsa_topk_find_mid   = make_pso(dev, lib, @"dsa_topk_find_mid_k", &all_ok);
        e->pso_dsa_topk_hist_lo    = make_pso(dev, lib, @"dsa_topk_hist_lo_k", &all_ok);
        e->pso_dsa_topk_find_lo    = make_pso(dev, lib, @"dsa_topk_find_lo_k", &all_ok);
        e->pso_dsa_topk_count_tg   = make_pso(dev, lib, @"dsa_topk_count_tg_k", &all_ok);
        e->pso_dsa_topk_scan_tg    = make_pso(dev, lib, @"dsa_topk_scan_tg_k", &all_ok);
        e->pso_dsa_topk_gather     = make_pso(dev, lib, @"dsa_topk_gather_k", &all_ok);
        e->pso_dsa_topk_batch_tg   = make_pso(dev, lib, @"dsa_topk_batch_tg_k", &all_ok);
        for (int em = 0; em < 2; em++) {
            for (int hr = 0; hr < 2; hr++) {
                e->pso_mxfp4_gemv[em][hr] = make_pso_fc(dev, lib, @"mxfp4_gemv_k", em != 0, 0, hr != 0, NO, &all_ok);
            }
        }
        for (int sx = 0; sx < 2; sx++) {
            for (int hr = 0; hr < 2; hr++) {
                e->pso_mxfp4_gather_gemv[sx][hr] = make_pso_fc(dev, lib, @"mxfp4_gather_gemv_k", YES, 0, hr != 0, sx != 0, &all_ok);
                e->pso_mxfp4_gather_indexed[sx][hr] = make_pso_fc(dev, lib, @"mxfp4_gather_indexed_gemv_k", YES, 0, hr != 0, sx != 0, &all_ok);
                e->pso_mxfp4_gather_indexed_verify[sx][hr] = make_pso_fc(dev, lib, @"mxfp4_gather_indexed_verify_k", NO, 0, hr != 0, sx != 0, &all_ok);
            }
        }
        e->pso_mxfp4_gather_gemm_batch[0] = make_pso_fc(dev, lib, @"mxfp4_gather_gemm_batch_k", NO, 0, NO, NO, &all_ok);
        e->pso_mxfp4_gather_gemm_batch[1] = make_pso_fc(dev, lib, @"mxfp4_gather_gemm_batch_k", NO, 0, YES, NO, &all_ok);
        e->pso_moe_router_topk     = make_pso(dev, lib, @"moe_router_topk_k", &all_ok);
        e->pso_moe_verify_bucket   = make_pso(dev, lib, @"moe_verify_bucket_k", &all_ok);
        e->pso_write_sentinel      = make_pso(dev, lib, @"mist_write_sentinel_k", &all_ok);
        e->b_sentinel = [dev newBufferWithLength:64 options:MTLResourceStorageModeShared];
        if (e->b_sentinel) {
            memset(e->b_sentinel.contents, 0, 64);
#if MIST_HAS_RESIDENCY_SET_SDK
            if (@available(macOS 15.0, *)) {
                if (e->residency_set) {
                    [e->residency_set addAllocation:e->b_sentinel];
                    e->residency_dirty = YES;
                }
            }
#endif
        }
        e->sent_seq = 0;
        e->in_concurrent3 = NO;
        const char *no_spin = getenv("MIST_NO_SPIN");
        e->use_spin_wait = (e->b_sentinel != nil && e->pso_write_sentinel != nil && (!no_spin || no_spin[0] == '0' || no_spin[0] == '\0'));
        e->pso_pezzulli_mxfp4_gemv = make_pso(dev, lib, @"pezzulli_mxfp4_gemv_k", &all_ok);
        for (uint32_t b = 0; b <= 4; b++) {
            for (int hr = 0; hr < 2; hr++) {
                e->pso_mxfp4_gemm_batch[b][hr] = make_pso_fc(dev, lib, @"mxfp4_gemm_batch_k", NO, b, hr != 0, NO, &all_ok);
            }
        }
        e->pso_pezzulli_mxfp4_gemm_batch = make_pso(dev, lib, @"pezzulli_mxfp4_gemm_batch_k", &all_ok);
        e->pso_mxfp4_gemm_sg       = make_pso(dev, lib, @"mxfp4_gemm_sg_k", &all_ok);
        e->pso_mxfp4_gemm_sg64[0]  = make_pso_fc(dev, lib, @"mxfp4_gemm_sg64_k", NO, 0, NO, NO, &all_ok);
        e->pso_mxfp4_gemm_sg64[1]  = make_pso_fc(dev, lib, @"mxfp4_gemm_sg64_k", NO, 0, YES, NO, &all_ok);
        e->pso_mxfp4_grouped_sg64[0] = make_pso_fc(dev, lib, @"mxfp4_grouped_sg64_k", NO, 0, NO, NO, &all_ok);
        e->pso_mxfp4_grouped_sg64[1] = make_pso_fc(dev, lib, @"mxfp4_grouped_sg64_k", NO, 0, YES, NO, &all_ok);
        e->pso_mxfp4_grouped_sg32[0] = make_pso_fc(dev, lib, @"mxfp4_grouped_sg32_k", NO, 0, NO, NO, &all_ok);
        e->pso_mxfp4_grouped_sg32[1] = make_pso_fc(dev, lib, @"mxfp4_grouped_sg32_k", NO, 0, YES, NO, &all_ok);
        e->pso_mxfp4_grouped_sg16[0] = make_pso_fc(dev, lib, @"mxfp4_grouped_sg16_k", NO, 0, NO, NO, &all_ok);
        e->pso_mxfp4_grouped_sg16[1] = make_pso_fc(dev, lib, @"mxfp4_grouped_sg16_k", NO, 0, YES, NO, &all_ok);
        e->pso_mxfp4_grouped_sg8[0]  = make_pso_fc(dev, lib, @"mxfp4_grouped_sg8_k",  NO, 0, NO, NO, &all_ok);
        e->pso_mxfp4_grouped_sg8[1]  = make_pso_fc(dev, lib, @"mxfp4_grouped_sg8_k",  NO, 0, YES, NO, &all_ok);
        e->pso_pezzulli_mxfp4_gemm_sg = make_pso(dev, lib, @"pezzulli_mxfp4_gemm_sg_k", &all_ok);
        e->pso_moe_accum           = make_pso(dev, lib, @"moe_accum_k", &all_ok);
        e->pso_flash_lm            = make_pso(dev, lib, @"flash_sampling_lm_k", &all_ok);
        e->pso_rms_norm_concat     = make_pso(dev, lib, @"rms_norm_concat_k", &all_ok);
        e->pso_wide_read_batch     = make_pso(dev, lib, @"wide_read_rmsnorm_batch_k", &all_ok);
        e->pso_wide_write_batch    = make_pso(dev, lib, @"wide_write_fused_batch_k", &all_ok);
        e->pso_rms_norm_batch      = make_pso(dev, lib, @"rms_norm_batch_k", &all_ok);
        e->pso_layer_norm_batch    = make_pso(dev, lib, @"layer_norm_batch_k", &all_ok);
        e->pso_gdp_conv1d_batch    = make_pso(dev, lib, @"gdp_conv1d_batch_k", &all_ok);
        mist_compile_model_psos(e, 24u, 16u, 4u, &all_ok);
        e->pso_copy_f32            = make_pso(dev, lib, @"copy_f32_k", &all_ok);
        e->pso_moe_gather          = make_pso(dev, lib, @"moe_gather_k", &all_ok);
        e->pso_moe_scatter_accum   = make_pso(dev, lib, @"moe_scatter_accum_k", &all_ok);
        e->pso_moe_gather_accum_topk = make_pso(dev, lib, @"moe_gather_accum_topk_k", &all_ok);
        for (uint32_t b = 0; b <= 4; b++) {
            e->pso_flash_lm_batch[b] = make_pso_fc(dev, lib, @"flash_sampling_lm_batch_k", NO, b, NO, NO, &all_ok);
        }
        e->pso_vision_rope2d       = make_pso(dev, lib, @"vision_rope2d_k", &all_ok);
        e->pso_vision_attn         = make_pso(dev, lib, @"vision_attn_k", &all_ok);
        e->pso_vision_swiglu       = make_pso(dev, lib, @"vision_swiglu_k", &all_ok);
        e->pso_vision_gelu_tanh    = make_pso(dev, lib, @"vision_gelu_tanh_k", &all_ok);
        e->pso_vision_gelu_exact   = make_pso(dev, lib, @"vision_gelu_exact_k", &all_ok);
        e->pso_lora_a_proj         = make_pso(dev, lib, @"lora_a_proj_k", &all_ok);
        e->pso_lora_b_add          = make_pso(dev, lib, @"lora_b_add_k", &all_ok);
        e->pso_lora_a_proj_multi   = make_pso(dev, lib, @"lora_a_proj_multi_k", &all_ok);
        e->pso_lora_b_add_multi    = make_pso(dev, lib, @"lora_b_add_multi_k", &all_ok);

        // Apple10 / M5 Metal 4 MPP Neural Accelerator (NAX) prefill GEMM kernels.
        // Non-fatal: if unavailable on the host OS/driver, falls back cleanly to sg64.
        e->use_nax = NO;
        if (active_m4) {
            const char *no_nax = getenv("MIST_NO_NAX");
            const char *force_nax = getenv("MIST_FORCE_NAX");
            BOOL disable_nax = (no_nax && no_nax[0] != '\0' && strcmp(no_nax, "0") != 0);
            BOOL want_force_nax = (force_nax && force_nax[0] != '\0' && strcmp(force_nax, "0") != 0);
            if (!disable_nax && (has_apple10 || want_force_nax)) {
                BOOL nax_ok = YES;
                e->pso_bf16_gemm_nax      = make_pso(dev, lib, @"bf16_gemm_nax_k", &nax_ok);
                e->pso_bf16_gemm_nax32    = make_pso(dev, lib, @"bf16_gemm_nax32_k", &nax_ok);
                e->pso_mxfp4_gemm_nax[0]  = make_pso_fc(dev, lib, @"mxfp4_gemm_nax_k", NO, 0, NO, NO, &nax_ok);
                e->pso_mxfp4_gemm_nax[1]  = make_pso_fc(dev, lib, @"mxfp4_gemm_nax_k", NO, 0, YES, NO, &nax_ok);
                if (nax_ok && e->pso_bf16_gemm_nax && e->pso_bf16_gemm_nax32 &&
                    e->pso_mxfp4_gemm_nax[0] && e->pso_mxfp4_gemm_nax[1]) {
                    e->use_nax = YES;
                } else {
                    fprintf(stderr,
                            "[mist-metal4] NAX mpp::tensor_ops PSO init unavailable, falling back to sg64\n");
                    e->pso_bf16_gemm_nax = nil;
                    e->pso_bf16_gemm_nax32 = nil;
                    e->pso_mxfp4_gemm_nax[0] = nil;
                    e->pso_mxfp4_gemm_nax[1] = nil;
                }
            }
        }

        if (!all_ok) {
#if MIST_HAS_RESIDENCY_SET_SDK
            if (@available(macOS 15.0, *)) {
                if (e->residency_set) {
                    [e->residency_set endResidency];
                }
            }
#endif
            return -5;
        }
        g_eng = e;
        return 0;
    }
}

int mist_metal_init(void) {
    if (g_eng) return 0;
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return -1;

        if (mist_device_is_apple10_or_m5(dev)) {
            const char *no_mtl4 = getenv("MIST_NO_METAL4");
            BOOL disable_mtl4 = (no_mtl4 && no_mtl4[0] != '\0' && strcmp(no_mtl4, "0") != 0);
#if MIST_HAS_METAL4_SDK
            if (!disable_mtl4) {
                if (@available(macOS 26.0, *)) {
                    if ([dev supportsFamily:MTLGPUFamilyMetal4]) {
                        int rc = mist_metal_init_ex(1);
                        if (rc == 0) {
                            fprintf(stderr,
                                    "[mist] %s: experimental unverified M5 support active (Metal 4%s)\n",
                                    [[dev name] UTF8String],
                                    g_eng->use_nax ? " + NAX" : "");
                            return 0;
                        }
                        fprintf(stderr,
                                "[mist] %s: experimental Metal 4 init failed (rc=%d), falling back to Direct Metal 3\n",
                                [[dev name] UTF8String], rc);
                    }
                }
            }
#endif
            int rc = mist_metal_init_ex(0);
            if (rc == 0) {
                if (disable_mtl4) {
                    fprintf(stderr,
                            "[mist] %s: MIST_NO_METAL4 set, using Direct Metal 3\n",
                            [[dev name] UTF8String]);
                } else {
                    fprintf(stderr,
                            "[mist] %s: experimental unverified M5 support active (Direct Metal 3)\n",
                            [[dev name] UTF8String]);
                }
            }
            return rc;
        }
    }
    return mist_metal_init_ex(0);
}

void mist_metal_device_name(char *buf, size_t max_len) {
    if (!g_eng) { snprintf(buf, max_len, "none"); return; }
    if (g_eng->use_metal4) {
        snprintf(buf, max_len, "%s [MTL4-experimental/unverified%s%s]",
                 [[g_eng->device name] UTF8String],
                 g_eng->has_apple10_nax ? "+Apple10" : "",
                 g_eng->use_nax ? "+NAX" : "");
    } else if (g_eng->is_experimental_m5) {
        snprintf(buf, max_len, "%s [experimental/unverified]",
                 [[g_eng->device name] UTF8String]);
    } else {
        snprintf(buf, max_len, "%s", [[g_eng->device name] UTF8String]);
    }
}

// Current total Metal device allocation for this process (weights, KV, scratch, cache).
uint64_t mist_mtl_device_allocated_bytes(void) {
    if (!g_eng || !g_eng->device) return 0;
    @autoreleasepool {
        return (uint64_t)[g_eng->device currentAllocatedSize];
    }
}

// Allocate an owned zero-copy UMA MTLBuffer (StorageModeShared) and return an opaque handle.
void *mist_mtl_buf_alloc(size_t bytes) {
    if (!g_eng) return NULL;
    @autoreleasepool {
        size_t len = bytes > 0 ? bytes : 16;
        id<MTLBuffer> b = [g_eng->device newBufferWithLength:len options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        mist_residency_add(b);
        return (__bridge_retained void *)b;
    }
}

void *mist_mtl_buf_from_bytes(const void *src, size_t bytes) {
    if (!g_eng) return NULL;
    @autoreleasepool {
        size_t len = bytes > 0 ? bytes : 16;
        id<MTLBuffer> b = [g_eng->device newBufferWithBytes:src length:len options:MTLResourceStorageModeShared];
        if (!b) return NULL;
        mist_residency_add(b);
        return (__bridge_retained void *)b;
    }
}

void *mist_mtl_buf_contents(void *handle) {
    if (!handle) return NULL;
    @autoreleasepool {
        // `contents` returns an NS_RETURNS_INNER_POINTER; without draining a pool here, ARC
        // can keep an extra retain on every accessed MtlBuf, preventing deallocation after
        // cache eviction. The caller still owns the buffer via the retained handle.
        id b = (__bridge id)handle;
        return [b contents];
    }
}

uint64_t mist_mtl_buf_gpu_addr(void *handle) {
    if (!handle) return 0;
    id<MTLBuffer> b = (__bridge id<MTLBuffer>)handle;
    return [b gpuAddress];
}

void mist_mtl_buf_free(void *handle) {
    if (!handle) return;
    @autoreleasepool {
        // Remove from the residency set before dropping our owning reference.
        // NOTE: transfer ownership via plain `id`, not `id<MTLBuffer>`: Clang ARC does not
        // emit the release for protocol-qualified __bridge_transfer casts, which leaked every
        // freed expert/KV/scratch MTLBuffer until macOS killed the process.
        id<MTLBuffer> b = (__bridge id<MTLBuffer>)handle;
        mist_residency_remove(b);
        id owner = (__bridge_transfer id)handle;
        (void)owner;
    }
}

// ---------- Batched Command Buffer Lifecycle (explicit @autoreleasepool prevents leaking MTLBuffers!) ----------

void mist_mtl_begin_batch(void) {
    if (!g_eng) return;
    @autoreleasepool {
#if MIST_HAS_METAL4_SDK
        if (g_eng->use_metal4) {
            if (@available(macOS 26.0, *)) {
                [g_eng->alloc4 reset];
                g_eng->const_off4 = 0;
                g_eng->cb4 = [g_eng->device newCommandBuffer];
                [g_eng->cb4 beginCommandBufferWithAllocator:g_eng->alloc4];
                g_eng->enc4 = [g_eng->cb4 computeCommandEncoder];
                [g_eng->enc4 setArgumentTable:g_eng->arg_table4];
                g_eng->in_concurrent4 = NO;
                g_eng->has_dispatched4 = NO;
            }
            return;
        }
#endif
        g_eng->cur_cb = [g_eng->queue commandBuffer];
        g_eng->cur_enc = [g_eng->cur_cb computeCommandEncoder];
        g_eng->in_concurrent3 = NO;
    }
}

void mist_mtl_flush_async(void) {
    if (!g_eng) return;
    @autoreleasepool {
#if MIST_HAS_METAL4_SDK
        if (g_eng->use_metal4) {
            if (@available(macOS 26.0, *)) {
                if (!g_eng->cb4) return;
                if (g_eng->enc4) {
                    [g_eng->enc4 endEncoding];
                    g_eng->enc4 = nil;
                }
                [g_eng->cb4 endCommandBuffer];
                mist_residency_commit_if_dirty();
                id<MTL4CommandBuffer> cbs[1] = { g_eng->cb4 };
                [g_eng->queue4 commit:cbs count:1];
                [g_eng->pending_cbs4 addObject:g_eng->cb4];
                [g_eng->pending_allocs4 addObject:g_eng->alloc4];
                // Fresh allocator for next overlapped CB (cannot reset prior allocator until GPU completes!)
                g_eng->alloc4 = [g_eng->device newCommandAllocator];
                g_eng->cb4 = [g_eng->device newCommandBuffer];
                [g_eng->cb4 beginCommandBufferWithAllocator:g_eng->alloc4];
                g_eng->enc4 = [g_eng->cb4 computeCommandEncoder];
                [g_eng->enc4 setArgumentTable:g_eng->arg_table4];
                // Metal 4 has no implicit cross-CB hazard tracking; wait for prior flushed dispatches.
                [g_eng->enc4 barrierAfterQueueStages:MTLStageDispatch
                                        beforeStages:MTLStageDispatch
                                   visibilityOptions:MTL4VisibilityOptionDevice];
                g_eng->in_concurrent4 = NO;
                g_eng->has_dispatched4 = NO;
            }
            return;
        }
#endif
        if (!g_eng->cur_cb) return;
        if (g_eng->cur_enc) {
            [g_eng->cur_enc endEncoding];
            g_eng->cur_enc = nil;
        }
        mist_residency_commit_if_dirty();
        [g_eng->cur_cb commit];
        if (!g_eng->pending_cbs) {
            g_eng->pending_cbs = [NSMutableArray array];
        }
        [g_eng->pending_cbs addObject:g_eng->cur_cb];
        g_eng->cur_cb = [g_eng->queue commandBuffer];
        g_eng->cur_enc = [g_eng->cur_cb computeCommandEncoder];
        g_eng->in_concurrent3 = NO;
    }
}

void mist_mtl_begin_concurrent(void) {
    if (!g_eng) return;
    @autoreleasepool {
#if MIST_HAS_METAL4_SDK
        if (g_eng->use_metal4) {
            if (@available(macOS 26.0, *)) {
                if (!g_eng->enc4) return;
                // Ensure prior serial dispatches are visible before concurrent fan-out
                if (g_eng->has_dispatched4) {
                    [g_eng->enc4 barrierAfterEncoderStages:MTLStageDispatch
                                       beforeEncoderStages:MTLStageDispatch
                                         visibilityOptions:MTL4VisibilityOptionDevice];
                }
                g_eng->in_concurrent4 = YES;
            }
            return;
        }
#endif
        if (!g_eng->cur_cb) return;
        if (g_eng->cur_enc) {
            [g_eng->cur_enc endEncoding];
            g_eng->cur_enc = nil;
        }
        g_eng->cur_enc = [g_eng->cur_cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        g_eng->in_concurrent3 = YES;
    }
}

void mist_mtl_concurrent_barrier(void) {
    if (!g_eng) return;
#if MIST_HAS_METAL4_SDK
    if (g_eng->use_metal4) {
        if (@available(macOS 26.0, *)) {
            if (g_eng->enc4) {
                [g_eng->enc4 barrierAfterEncoderStages:MTLStageDispatch
                                   beforeEncoderStages:MTLStageDispatch
                                     visibilityOptions:MTL4VisibilityOptionDevice];
            }
        }
        return;
    }
#endif
    if (!g_eng->cur_enc) return;
    [g_eng->cur_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

void mist_mtl_end_concurrent(void) {
    if (!g_eng) return;
    @autoreleasepool {
#if MIST_HAS_METAL4_SDK
        if (g_eng->use_metal4) {
            if (@available(macOS 26.0, *)) {
                if (g_eng->enc4) {
                    [g_eng->enc4 barrierAfterEncoderStages:MTLStageDispatch
                                       beforeEncoderStages:MTLStageDispatch
                                         visibilityOptions:MTL4VisibilityOptionDevice];
                }
                g_eng->in_concurrent4 = NO;
                g_eng->has_dispatched4 = NO;
            }
            return;
        }
#endif
        if (!g_eng->cur_cb) return;
        if (g_eng->cur_enc) {
            [g_eng->cur_enc endEncoding];
            g_eng->cur_enc = nil;
        }
        g_eng->cur_enc = [g_eng->cur_cb computeCommandEncoder];
        g_eng->in_concurrent3 = NO;
    }
}

void mist_mtl_end_concurrent_fenced(void) {
    if (!g_eng) return;
    @autoreleasepool {
#if MIST_HAS_METAL4_SDK
        if (g_eng->use_metal4) {
            if (@available(macOS 26.0, *)) {
                if (g_eng->enc4) {
                    [g_eng->enc4 barrierAfterEncoderStages:MTLStageDispatch
                                       beforeEncoderStages:MTLStageDispatch
                                         visibilityOptions:MTL4VisibilityOptionDevice];
                }
                g_eng->in_concurrent4 = NO;
                g_eng->has_dispatched4 = NO;
            }
            return;
        }
#endif
        if (!g_eng->cur_cb) return;
        if (g_eng->cur_enc) {
            if (g_eng->enc_fence) [g_eng->cur_enc updateFence:g_eng->enc_fence];
            [g_eng->cur_enc endEncoding];
            g_eng->cur_enc = nil;
        }
        g_eng->cur_enc = [g_eng->cur_cb computeCommandEncoder];
        if (g_eng->enc_fence) [g_eng->cur_enc waitForFence:g_eng->enc_fence];
        g_eng->in_concurrent3 = NO;
    }
}

void mist_mtl_commit_and_wait(void) {
    if (!g_eng) return;
    @autoreleasepool {
#if MIST_HAS_METAL4_SDK
        if (g_eng->use_metal4) {
            if (@available(macOS 26.0, *)) {
                if (!g_eng->cb4) return;
                if (g_eng->enc4) {
                    [g_eng->enc4 endEncoding];
                    g_eng->enc4 = nil;
                }
                [g_eng->cb4 endCommandBuffer];
                mist_residency_commit_if_dirty();
                id<MTL4CommandBuffer> cbs[1] = { g_eng->cb4 };
                [g_eng->queue4 commit:cbs count:1];
                uint64_t sig = ++g_eng->sync_val4;
                [g_eng->queue4 signalEvent:g_eng->sync_event4 value:sig];
                while (![g_eng->sync_event4 waitUntilSignaledValue:sig timeoutMS:60000]) {
                    // Keep waiting until GPU finishes long prefill chunks.
                }
                [g_eng->pending_cbs4 removeAllObjects];
                [g_eng->pending_allocs4 removeAllObjects];
                if ([g_eng->overflow_const4 count] > 0) {
                    for (id<MTLBuffer> ob in g_eng->overflow_const4) {
                        mist_residency_remove(ob);
                    }
                    [g_eng->overflow_const4 removeAllObjects];
                }
                g_eng->cb4 = nil;
                g_eng->const_off4 = 0;
            }
            return;
        }
#endif
        if (!g_eng->cur_cb) return;
        uint32_t target_seq = 0;
        if (g_eng->use_spin_wait && g_eng->cur_enc) {
            if (g_eng->in_concurrent3) {
                [g_eng->cur_enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
            target_seq = ++g_eng->sent_seq;
            [g_eng->cur_enc setComputePipelineState:g_eng->pso_write_sentinel];
            [g_eng->cur_enc setBuffer:g_eng->b_sentinel offset:0 atIndex:0];
            [g_eng->cur_enc setBytes:&target_seq length:4 atIndex:1];
            [g_eng->cur_enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        }
        if (g_eng->cur_enc) {
            [g_eng->cur_enc endEncoding];
            g_eng->cur_enc = nil;
        }
        g_eng->in_concurrent3 = NO;
        mist_residency_commit_if_dirty();
        [g_eng->cur_cb commit];
        if (target_seq != 0) {
            volatile _Atomic uint32_t *sent = (volatile _Atomic uint32_t *)g_eng->b_sentinel.contents;
            uint64_t spins = 0;
            while (atomic_load_explicit(sent, memory_order_acquire) < target_seq) {
                if ((++spins & 0xFFFFu) == 0u) {
                    MTLCommandBufferStatus st = [g_eng->cur_cb status];
                    if (st == MTLCommandBufferStatusCompleted || st == MTLCommandBufferStatusError) break;
                    if (spins > 200000000ULL) { [g_eng->cur_cb waitUntilCompleted]; break; }
                }
                __asm__ volatile("yield");
            }
            if (g_eng->pending_cbs && [g_eng->pending_cbs count] > 0) {
                for (id<MTLCommandBuffer> cb in g_eng->pending_cbs) {
                    if ([cb status] != MTLCommandBufferStatusCompleted) {
                        [cb waitUntilCompleted];
                    }
                }
                [g_eng->pending_cbs removeAllObjects];
            }
        } else {
            if (g_eng->pending_cbs && [g_eng->pending_cbs count] > 0) {
                for (id<MTLCommandBuffer> cb in g_eng->pending_cbs) {
                    [cb waitUntilCompleted];
                }
                [g_eng->pending_cbs removeAllObjects];
            }
            [g_eng->cur_cb waitUntilCompleted];
        }
        g_eng->cur_cb = nil;
    }
}

// ---------- Kernel Encoders (unified Metal 3 + Experimental Metal 4 dispatch!) ----------

void mist_mtl_enc_wide_read(void *streams, void *norm_w, void *out,
                            float r0, float r1, float r2, float eps, uint32_t dim) {
    mist_enc_begin(g_eng->pso_wide_read);
    mist_enc_buf(streams, 0, 0);
    mist_enc_buf(norm_w,  0, 1);
    mist_enc_buf(out,     0, 2);
    mist_enc_bytes(&r0,  4, 3);
    mist_enc_bytes(&r1,  4, 4);
    mist_enc_bytes(&r2,  4, 5);
    mist_enc_bytes(&eps, 4, 6);
    mist_enc_bytes(&dim, 4, 7);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_wide_write(void *streams, void *update,
                             float ret0, float ret1, float ret2,
                             float w0, float w1, float w2, uint32_t dim) {
    mist_enc_begin(g_eng->pso_wide_write);
    mist_enc_buf(streams, 0, 0);
    mist_enc_buf(update,  0, 1);
    mist_enc_bytes(&ret0, 4, 2);
    mist_enc_bytes(&ret1, 4, 3);
    mist_enc_bytes(&ret2, 4, 4);
    mist_enc_bytes(&w0,   4, 5);
    mist_enc_bytes(&w1,   4, 6);
    mist_enc_bytes(&w2,   4, 7);
    mist_enc_bytes(&dim,  4, 8);
    mist_enc_dispatch(MTLSizeMake((dim + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_rms_norm(void *x, void *w, void *out, float eps, uint32_t dim) {
    mist_enc_begin(g_eng->pso_rms_norm);
    mist_enc_buf(x,   0, 0);
    mist_enc_buf(w,   0, 1);
    mist_enc_buf(out, 0, 2);
    mist_enc_bytes(&eps, 4, 3);
    mist_enc_bytes(&dim, 4, 4);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_layer_norm(void *x, void *w, void *b, void *out, size_t out_off, float eps, uint32_t dim) {
    mist_enc_begin(g_eng->pso_layer_norm);
    mist_enc_buf(x,   0,       0);
    mist_enc_buf(w,   0,       1);
    mist_enc_buf(b,   0,       2);
    mist_enc_buf(out, out_off, 3);
    mist_enc_bytes(&eps, 4, 4);
    mist_enc_bytes(&dim, 4, 5);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_bf16_gemv(void *W, size_t w_off, void *x, size_t x_off, void *out, size_t out_off,
                            uint32_t M, uint32_t K) {
    mist_enc_begin((M & 1u) == 0u ? g_eng->pso_bf16_gemv_even : g_eng->pso_bf16_gemv);
    mist_enc_buf(W,   w_off,   0);
    mist_enc_buf(x,   x_off,   1);
    mist_enc_buf(out, out_off, 2);
    mist_enc_bytes(&M, 4, 3);
    mist_enc_bytes(&K, 4, 4);
    mist_enc_dispatch(MTLSizeMake((M + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_bf16_gemm(void *W, void *X, void *out, uint32_t M, uint32_t K, uint32_t T) {
    BOOL nax_ok_dim = ((uint64_t)M * (uint64_t)T <= (1ULL << 29)) &&
                      ((uint64_t)M * (uint64_t)K <= (1ULL << 30)) &&
                      ((uint64_t)T * (uint64_t)K <= (1ULL << 29));
    if (T >= 32 && M >= 64 && nax_ok_dim && g_eng->pso_bf16_gemm_nax) {
        mist_enc_begin(g_eng->pso_bf16_gemm_nax);
        mist_enc_buf(W,   0, 0);
        mist_enc_buf(X,   0, 1);
        mist_enc_buf(out, 0, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 63) / 64, (T + 63) / 64, 1), MTLSizeMake(128, 1, 1));
    } else if (T >= 16 && nax_ok_dim && g_eng->pso_bf16_gemm_nax32) {
        mist_enc_begin(g_eng->pso_bf16_gemm_nax32);
        mist_enc_buf(W,   0, 0);
        mist_enc_buf(X,   0, 1);
        mist_enc_buf(out, 0, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 31) / 32, (T + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    } else if (T >= 32 && M >= 64 && g_eng->pso_bf16_gemm_sg64) {
        mist_enc_begin(g_eng->pso_bf16_gemm_sg64);
        mist_enc_buf(W,   0, 0);
        mist_enc_buf(X,   0, 1);
        mist_enc_buf(out, 0, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 63) / 64, (T + 63) / 64, 1), MTLSizeMake(256, 1, 1));
    } else if (T >= 16 && g_eng->pso_bf16_gemm_sg) {
        mist_enc_begin(g_eng->pso_bf16_gemm_sg);
        mist_enc_buf(W,   0, 0);
        mist_enc_buf(X,   0, 1);
        mist_enc_buf(out, 0, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 31) / 32, (T + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    } else if (T >= 3 && M >= 1536 && g_eng->pso_bf16_gemm_4r) {
        id<MTLComputePipelineState> pso = (T <= 4 && g_eng->pso_bf16_gemm_4r_b[T]) ? g_eng->pso_bf16_gemm_4r_b[T] : g_eng->pso_bf16_gemm_4r;
        mist_enc_begin(pso);
        mist_enc_buf(W,   0, 0);
        mist_enc_buf(X,   0, 1);
        mist_enc_buf(out, 0, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 15) / 16, (T + 3) / 4, 1), MTLSizeMake(128, 1, 1));
    } else {
        id<MTLComputePipelineState> pso = (T >= 1 && T <= 4) ? g_eng->pso_bf16_gemm_b[T] : g_eng->pso_bf16_gemm;
        mist_enc_begin(pso);
        mist_enc_buf(W,   0, 0);
        mist_enc_buf(X,   0, 1);
        mist_enc_buf(out, 0, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 7) / 8, (T + 3) / 4, 1), MTLSizeMake(128, 1, 1));
    }
}

void mist_mtl_enc_clamped_sq_relu(void *v, size_t v_off, uint32_t n, float limit) {
    mist_enc_begin(g_eng->pso_clamped_sq_relu);
    mist_enc_buf(v, v_off, 0);
    mist_enc_bytes(&n,     4, 1);
    mist_enc_bytes(&limit, 4, 2);
    mist_enc_dispatch(MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_vec_add(void *a, void *b, void *dst, uint32_t n) {
    mist_enc_begin(g_eng->pso_vec_add);
    mist_enc_buf(a,   0, 0);
    mist_enc_buf(b,   0, 1);
    mist_enc_buf(dst, 0, 2);
    mist_enc_bytes(&n, 4, 3);
    mist_enc_dispatch(MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_gdp_conv1d(void *x, size_t x_off, void *ring, void *w_t, void *out, size_t out_off,
                             uint32_t ch, uint32_t head) {
    mist_enc_begin(g_eng->pso_gdp_conv1d);
    mist_enc_buf(x,    x_off,   0);
    mist_enc_buf(ring, 0,       1);
    mist_enc_buf(w_t,  0,       2);
    mist_enc_buf(out,  out_off, 3);
    mist_enc_bytes(&ch,   4, 4);
    mist_enc_bytes(&head, 4, 5);
    mist_enc_dispatch(MTLSizeMake((ch + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_gdp_recurrent(void *ssm, void *q_conv, size_t q_off, void *k_conv, size_t k_off,
                                void *v_conv, size_t v_off, void *beta_raw, size_t beta_off,
                                void *decay_raw, size_t decay_off, void *neg_exp_a, void *dt_bias,
                                void *gate_all, size_t gate_off, void *o_norm, void *out_all,
                                float eps, float lower_bnd) {
    mist_enc_begin(g_eng->pso_gdp_recurrent);
    mist_enc_buf(ssm,       0,         0);
    mist_enc_buf(q_conv,    q_off,     1);
    mist_enc_buf(k_conv,    k_off,     2);
    mist_enc_buf(v_conv,    v_off,     3);
    mist_enc_buf(beta_raw,  beta_off,  4);
    mist_enc_buf(decay_raw, decay_off, 5);
    mist_enc_buf(neg_exp_a, 0,         6);
    mist_enc_buf(dt_bias,   0,         7);
    mist_enc_buf(gate_all,  gate_off,  8);
    mist_enc_buf(o_norm,    0,         9);
    mist_enc_buf(out_all,   0,         10);
    mist_enc_bytes(&eps,       4, 11);
    mist_enc_bytes(&lower_bnd, 4, 12);
    mist_enc_dispatch(MTLSizeMake(g_eng->gdp_heads, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_dsa_mqa(void *Q, void *kv_pages, void *sel_idx, void *cold_kv, void *out,
                          uint32_t n_act, uint32_t use_sel) {
    mist_enc_begin(g_eng->pso_dsa_mqa[use_sel != 0 ? 1 : 0][cold_kv != NULL ? 1 : 0]);
    mist_enc_buf(Q,        0, 0);
    mist_enc_buf(kv_pages, 0, 1);
    mist_enc_buf(sel_idx ? sel_idx : Q, 0, 2);
    mist_enc_buf(out,      0, 3);
    mist_enc_bytes(&n_act,   4, 4);
    mist_enc_bytes(&use_sel, 4, 5);
    mist_enc_buf(cold_kv ? cold_kv : Q, 0, 6);
    mist_enc_dispatch(MTLSizeMake(1, g_eng->mqa_q_groups, 1), MTLSizeMake(512, 1, 1));
}

void mist_mtl_enc_dsa_mqa_split(void *Q, void *kv_pages, void *sel_idx, void *cold_kv,
                                void *part_o, void *part_m, void *part_l, void *out,
                                uint32_t n_act, uint32_t use_sel, uint32_t n_splits) {
    mist_enc_begin(g_eng->pso_dsa_mqa_split[use_sel != 0 ? 1 : 0][cold_kv != NULL ? 1 : 0]);
    mist_enc_buf(Q,        0, 0);
    mist_enc_buf(kv_pages, 0, 1);
    mist_enc_buf(sel_idx ? sel_idx : Q, 0, 2);
    mist_enc_buf(part_o,   0, 3);
    mist_enc_buf(part_m,   0, 4);
    mist_enc_buf(part_l,   0, 5);
    mist_enc_bytes(&n_act,    4, 6);
    mist_enc_bytes(&use_sel,  4, 7);
    mist_enc_bytes(&n_splits, 4, 8);
    mist_enc_buf(cold_kv ? cold_kv : Q, 0, 9);
    mist_enc_dispatch(MTLSizeMake(n_splits, g_eng->mqa_q_groups, 1), MTLSizeMake(512, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_mqa_merge);
    mist_enc_buf(part_o, 0, 0);
    mist_enc_buf(part_m, 0, 1);
    mist_enc_buf(part_l, 0, 2);
    mist_enc_buf(out,    0, 3);
    mist_enc_bytes(&n_splits, 4, 4);
    mist_enc_dispatch(MTLSizeMake(1, g_eng->mqa_q_groups, 1), MTLSizeMake(512, 1, 1));
}

void mist_mtl_enc_dsa_mqa_batch(void *Q, void *kv_pages, void *sel_idx, void *cold_kv, void *out,
                                uint32_t T, uint32_t base_pos, uint32_t topk) {
    int ci = cold_kv != NULL ? 1 : 0;
    BOOL use_sg = (T >= 16u && g_eng->pso_dsa_mqa_batch_sg[ci] != nil);
    mist_enc_begin(use_sg ? g_eng->pso_dsa_mqa_batch_sg[ci] : g_eng->pso_dsa_mqa_batch[ci]);
    mist_enc_buf(Q,        0, 0);
    mist_enc_buf(kv_pages, 0, 1);
    mist_enc_buf(sel_idx ? sel_idx : Q, 0, 2);
    mist_enc_buf(out,      0, 3);
    mist_enc_bytes(&base_pos, 4, 4);
    mist_enc_bytes(&topk,     4, 5);
    if (cold_kv != NULL) mist_enc_buf(cold_kv, 0, 6);
    mist_enc_dispatch(MTLSizeMake(T, g_eng->mqa_q_groups, 1), MTLSizeMake(use_sg ? 256 : 512, 1, 1));
}

void mist_mtl_enc_dsa_mqa_batch_off(void *Q, size_t q_off, void *kv_pages,
                                    void *sel_idx, size_t sel_off, void *cold_kv,
                                    void *out, size_t out_off,
                                    uint32_t T, uint32_t base_pos, uint32_t topk) {
    int ci = cold_kv != NULL ? 1 : 0;
    BOOL use_sg = (T >= 16u && g_eng->pso_dsa_mqa_batch_sg[ci] != nil);
    mist_enc_begin(use_sg ? g_eng->pso_dsa_mqa_batch_sg[ci] : g_eng->pso_dsa_mqa_batch[ci]);
    mist_enc_buf(Q,        q_off,   0);
    mist_enc_buf(kv_pages, 0,       1);
    mist_enc_buf(sel_idx ? sel_idx : Q, sel_idx ? sel_off : 0, 2);
    mist_enc_buf(out,      out_off, 3);
    mist_enc_bytes(&base_pos, 4, 4);
    mist_enc_bytes(&topk,     4, 5);
    if (cold_kv != NULL) mist_enc_buf(cold_kv, 0, 6);
    mist_enc_dispatch(MTLSizeMake(T, g_eng->mqa_q_groups, 1), MTLSizeMake(use_sg ? 256 : 512, 1, 1));
}

void mist_mtl_enc_dsa_indexer(void *idx_q, void *idx_w, void *kv_pages, void *scores, uint32_t N_kv) {
    mist_enc_begin(g_eng->pso_dsa_indexer);
    mist_enc_buf(idx_q,    0, 0);
    mist_enc_buf(idx_w,    0, 1);
    mist_enc_buf(kv_pages, 0, 2);
    mist_enc_buf(scores,   0, 3);
    mist_enc_bytes(&N_kv, 4, 4);
    mist_enc_dispatch(MTLSizeMake((N_kv + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_dsa_indexer_batch(void *idx_q, void *idx_w, void *kv_pages, void *scores,
                                    uint32_t T, uint32_t base_pos, uint32_t max_n_kv) {
    mist_enc_begin(g_eng->pso_dsa_indexer_batch);
    mist_enc_buf(idx_q,    0, 0);
    mist_enc_buf(idx_w,    0, 1);
    mist_enc_buf(kv_pages, 0, 2);
    mist_enc_buf(scores,   0, 3);
    mist_enc_bytes(&base_pos, 4, 4);
    mist_enc_bytes(&max_n_kv, 4, 5);
    mist_enc_bytes(&T,        4, 6);
    uint32_t grid_y = (T <= 4u) ? 1u : T;
    mist_enc_dispatch(MTLSizeMake((max_n_kv + 3) / 4, grid_y, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_dsa_indexer_batch_off(void *idx_q, size_t iq_off, void *idx_w, size_t iw_off,
                                        void *kv_pages, void *scores,
                                        uint32_t T, uint32_t base_pos, uint32_t max_n_kv) {
    if (T >= 16u && !getenv("MIST_NO_TILED_INDEXER")) {
        mist_enc_begin(g_eng->pso_dsa_indexer_batch_sg);
        mist_enc_buf(idx_q,    iq_off, 0);
        mist_enc_buf(idx_w,    iw_off, 1);
        mist_enc_buf(kv_pages, 0,      2);
        mist_enc_buf(scores,   0,      3);
        mist_enc_bytes(&T,        4, 4);
        mist_enc_bytes(&base_pos, 4, 5);
        mist_enc_bytes(&max_n_kv, 4, 6);
        mist_enc_dispatch(MTLSizeMake((max_n_kv + 63u) / 64u, (T + 31u) / 32u, 1), MTLSizeMake(256, 1, 1));
        return;
    }
    mist_enc_begin(g_eng->pso_dsa_indexer_batch);
    mist_enc_buf(idx_q,    iq_off, 0);
    mist_enc_buf(idx_w,    iw_off, 1);
    mist_enc_buf(kv_pages, 0,      2);
    mist_enc_buf(scores,   0,      3);
    mist_enc_bytes(&base_pos, 4, 4);
    mist_enc_bytes(&max_n_kv, 4, 5);
    mist_enc_bytes(&T,        4, 6);
    uint32_t grid_y = (T <= 4u) ? 1u : T;
    mist_enc_dispatch(MTLSizeMake((max_n_kv + 3) / 4, grid_y, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_dsa_topk_batch_tg(void *scores, void *sel_idx, size_t sel_off,
                                    uint32_t T, uint32_t base_pos, uint32_t stride, uint32_t K) {
    mist_enc_begin(g_eng->pso_dsa_topk_batch_tg);
    mist_enc_buf(scores,  0,       0);
    mist_enc_buf(sel_idx, sel_off, 1);
    mist_enc_bytes(&base_pos, 4, 2);
    mist_enc_bytes(&stride,   4, 3);
    mist_enc_bytes(&K,        4, 4);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

// Multi-TG batched exact radix Top-K for small-T (MTP verify T <= 4) at large context (N >= 4K).
// Runs all T tokens concurrently across each of the 10 radix stages with only 9 barriers total,
// saturating all 32-40 Apple Silicon GPU cores while matching single-token `mist_mtl_enc_dsa_topk`
// bit-for-bit! `scratch` must provide `T * 12800 * 4` bytes of disjoint per-token scratch.
void mist_mtl_enc_dsa_topk_multi_batch(void *scores, void *scratch, void *sel_idx, size_t sel_off,
                                       uint32_t T, uint32_t base_pos, uint32_t stride, uint32_t K) {
    if (T == 0u) return;
    const size_t scratch_stride = (size_t)12800u * 4u;
    uint32_t n_active = 0u;
    for (uint32_t ti = 0u; ti < T; ti++) {
        if (base_pos + ti + 1u > K) n_active++;
    }
    if (n_active == 0u) return;

    mist_mtl_begin_concurrent();

    // Stage 0: clear scratch
    for (uint32_t ti = 0u; ti < T; ti++) {
        if (base_pos + ti + 1u <= K) continue;
        mist_enc_begin(g_eng->pso_dsa_topk_clear);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride, 0);
        mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 1: hist_hi
    for (uint32_t ti = 0u; ti < T; ti++) {
        uint32_t N = base_pos + ti + 1u;
        if (N <= K) continue;
        uint32_t n_tg = (N + 1023u) / 1024u;
        if (n_tg < 1u) n_tg = 1u;
        if (n_tg > 256u) n_tg = 256u;
        mist_enc_begin(g_eng->pso_dsa_topk_hist_hi);
        mist_enc_buf(scores,  (size_t)ti * (size_t)stride * 4u, 0);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride,      1);
        mist_enc_bytes(&N, 4, 2);
        mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 2: find_hi
    for (uint32_t ti = 0u; ti < T; ti++) {
        if (base_pos + ti + 1u <= K) continue;
        mist_enc_begin(g_eng->pso_dsa_topk_find_hi);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride, 0);
        mist_enc_bytes(&K, 4, 1);
        mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 3: hist_mid
    for (uint32_t ti = 0u; ti < T; ti++) {
        uint32_t N = base_pos + ti + 1u;
        if (N <= K) continue;
        uint32_t n_tg = (N + 1023u) / 1024u;
        if (n_tg < 1u) n_tg = 1u;
        if (n_tg > 256u) n_tg = 256u;
        mist_enc_begin(g_eng->pso_dsa_topk_hist_mid);
        mist_enc_buf(scores,  (size_t)ti * (size_t)stride * 4u, 0);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride,      1);
        mist_enc_bytes(&N, 4, 2);
        mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 4: find_mid
    for (uint32_t ti = 0u; ti < T; ti++) {
        if (base_pos + ti + 1u <= K) continue;
        mist_enc_begin(g_eng->pso_dsa_topk_find_mid);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride, 0);
        mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 5: hist_lo
    for (uint32_t ti = 0u; ti < T; ti++) {
        uint32_t N = base_pos + ti + 1u;
        if (N <= K) continue;
        uint32_t n_tg = (N + 1023u) / 1024u;
        if (n_tg < 1u) n_tg = 1u;
        if (n_tg > 256u) n_tg = 256u;
        mist_enc_begin(g_eng->pso_dsa_topk_hist_lo);
        mist_enc_buf(scores,  (size_t)ti * (size_t)stride * 4u, 0);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride,      1);
        mist_enc_bytes(&N, 4, 2);
        mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 6: find_lo
    for (uint32_t ti = 0u; ti < T; ti++) {
        if (base_pos + ti + 1u <= K) continue;
        mist_enc_begin(g_eng->pso_dsa_topk_find_lo);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride, 0);
        mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 7: count_tg
    for (uint32_t ti = 0u; ti < T; ti++) {
        uint32_t N = base_pos + ti + 1u;
        if (N <= K) continue;
        uint32_t n_tg = (N + 1023u) / 1024u;
        if (n_tg < 1u) n_tg = 1u;
        if (n_tg > 256u) n_tg = 256u;
        mist_enc_begin(g_eng->pso_dsa_topk_count_tg);
        mist_enc_buf(scores,  (size_t)ti * (size_t)stride * 4u, 0);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride,      1);
        mist_enc_bytes(&N, 4, 2);
        mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 8: scan_tg
    for (uint32_t ti = 0u; ti < T; ti++) {
        uint32_t N = base_pos + ti + 1u;
        if (N <= K) continue;
        uint32_t n_tg = (N + 1023u) / 1024u;
        if (n_tg < 1u) n_tg = 1u;
        if (n_tg > 256u) n_tg = 256u;
        mist_enc_begin(g_eng->pso_dsa_topk_scan_tg);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride, 0);
        mist_enc_bytes(&n_tg, 4, 1);
        mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }
    mist_mtl_concurrent_barrier();

    // Stage 9: gather
    for (uint32_t ti = 0u; ti < T; ti++) {
        uint32_t N = base_pos + ti + 1u;
        if (N <= K) continue;
        uint32_t n_tg = (N + 1023u) / 1024u;
        if (n_tg < 1u) n_tg = 1u;
        if (n_tg > 256u) n_tg = 256u;
        mist_enc_begin(g_eng->pso_dsa_topk_gather);
        mist_enc_buf(scores,  (size_t)ti * (size_t)stride * 4u, 0);
        mist_enc_buf(scratch, (size_t)ti * scratch_stride,      1);
        mist_enc_buf(sel_idx, sel_off + (size_t)ti * (size_t)K * 4u, 2);
        mist_enc_bytes(&N, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));
    }

    mist_mtl_end_concurrent();
}

void mist_mtl_enc_dsa_topk(void *scores, size_t scores_off, void *scratch,
                           void *sel_idx, size_t sel_off, uint32_t N, uint32_t K) {
    uint32_t n_tg = (N + 1023u) / 1024u;
    if (n_tg < 1u) n_tg = 1u;
    if (n_tg > 256u) n_tg = 256u;

    mist_enc_begin(g_eng->pso_dsa_topk_clear);
    mist_enc_buf(scratch, 0, 0);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_hist_hi);
    mist_enc_buf(scores,  scores_off, 0);
    mist_enc_buf(scratch, 0,          1);
    mist_enc_bytes(&N, 4, 2);
    mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_find_hi);
    mist_enc_buf(scratch, 0, 0);
    mist_enc_bytes(&K, 4, 1);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_hist_mid);
    mist_enc_buf(scores,  scores_off, 0);
    mist_enc_buf(scratch, 0,          1);
    mist_enc_bytes(&N, 4, 2);
    mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_find_mid);
    mist_enc_buf(scratch, 0, 0);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_hist_lo);
    mist_enc_buf(scores,  scores_off, 0);
    mist_enc_buf(scratch, 0,          1);
    mist_enc_bytes(&N, 4, 2);
    mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_find_lo);
    mist_enc_buf(scratch, 0, 0);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_count_tg);
    mist_enc_buf(scores,  scores_off, 0);
    mist_enc_buf(scratch, 0,          1);
    mist_enc_bytes(&N, 4, 2);
    mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_scan_tg);
    mist_enc_buf(scratch, 0, 0);
    mist_enc_bytes(&n_tg, 4, 1);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_topk_gather);
    mist_enc_buf(scores,  scores_off, 0);
    mist_enc_buf(scratch, 0,          1);
    mist_enc_buf(sel_idx, sel_off,    2);
    mist_enc_bytes(&N, 4, 3);
    mist_enc_bytes(&K, 4, 4);
    mist_enc_dispatch(MTLSizeMake(n_tg, 1, 1), MTLSizeMake(256, 1, 1));
}

typedef struct {
    uint64_t w;
    uint64_t s;
    uint32_t slot;
    uint32_t _pad;
} MistExpertGatherEntryHost;

void mist_mtl_enc_mxfp4_gather_gemv(
    void *const *w_bufs, const uint32_t *w_offs,
    void *const *s_bufs, const uint32_t *s_offs,
    const uint32_t *slots, uint32_t n_active,
    void *x, void *out, uint32_t M, uint32_t K,
    uint32_t shared_x, float relu_limit
) {
    if (n_active == 0) return;
    MistExpertGatherEntryHost entries[64];
    uint32_t n = n_active <= 64u ? n_active : 64u;
#if MIST_HAS_RESIDENCY_SET_SDK
    BOOL need_use = (!g_eng->use_metal4 && !g_eng->residency_set);
#else
    BOOL need_use = !g_eng->use_metal4;
#endif
    for (uint32_t i = 0; i < n; i++) {
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)w_bufs[i];
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)s_bufs[i];
        entries[i].w = [wb gpuAddress] + (uint64_t)w_offs[i];
        entries[i].s = [sb gpuAddress] + (uint64_t)s_offs[i];
        entries[i].slot = slots[i];
        entries[i]._pad = 0;
        if (need_use) {
            [g_eng->cur_enc useResource:wb usage:MTLResourceUsageRead];
            if (sb != wb) {
                [g_eng->cur_enc useResource:sb usage:MTLResourceUsageRead];
            }
        }
    }
    mist_enc_begin(g_eng->pso_mxfp4_gather_gemv[shared_x != 0 ? 1 : 0][relu_limit > 0.0f ? 1 : 0]);
    mist_enc_bytes(entries, n * sizeof(MistExpertGatherEntryHost), 0);
    mist_enc_buf(x,   0, 1);
    mist_enc_buf(out, 0, 2);
    mist_enc_bytes(&M,          4, 3);
    mist_enc_bytes(&K,          4, 4);
    mist_enc_bytes(&relu_limit, 4, 5);
    mist_enc_dispatch(MTLSizeMake((M + 15) / 16, n, 1), MTLSizeMake(128, 1, 1));
}

typedef struct {
    uint64_t w;
    uint64_t s;
    uint32_t start_slot;
    uint32_t cnt;
} MistExpertBatchEntryHost;

void mist_mtl_enc_mxfp4_gather_gemm_batch(
    void *const *w_bufs, const uint32_t *w_offs,
    void *const *s_bufs, const uint32_t *s_offs,
    const uint32_t *start_slots, const uint32_t *cnts,
    uint32_t n_active,
    void *X, void *out, uint32_t M, uint32_t K, float relu_limit
) {
    if (n_active == 0) return;
    MistExpertBatchEntryHost entries[64];
    uint32_t n = n_active <= 64u ? n_active : 64u;
#if MIST_HAS_RESIDENCY_SET_SDK
    BOOL need_use = (!g_eng->use_metal4 && !g_eng->residency_set);
#else
    BOOL need_use = !g_eng->use_metal4;
#endif
    for (uint32_t i = 0; i < n; i++) {
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)w_bufs[i];
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)s_bufs[i];
        entries[i].w = [wb gpuAddress] + (uint64_t)w_offs[i];
        entries[i].s = [sb gpuAddress] + (uint64_t)s_offs[i];
        entries[i].start_slot = start_slots[i];
        entries[i].cnt = cnts[i];
        if (need_use) {
            [g_eng->cur_enc useResource:wb usage:MTLResourceUsageRead];
            if (sb != wb) {
                [g_eng->cur_enc useResource:sb usage:MTLResourceUsageRead];
            }
        }
    }
    mist_enc_begin(g_eng->pso_mxfp4_gather_gemm_batch[relu_limit > 0.0f ? 1 : 0]);
    mist_enc_bytes(entries, n * sizeof(MistExpertBatchEntryHost), 0);
    mist_enc_buf(X,   0, 1);
    mist_enc_buf(out, 0, 2);
    mist_enc_bytes(&M,          4, 3);
    mist_enc_bytes(&K,          4, 4);
    mist_enc_bytes(&relu_limit, 4, 5);
    mist_enc_dispatch(MTLSizeMake((M + 7) / 8, n, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_moe_router_topk(
    void *rlogits, void *biases, void *top_ids, void *top_wts,
    uint32_t ne, uint32_t topk, float scale, uint32_t flags
) {
    mist_enc_begin(g_eng->pso_moe_router_topk);
    mist_enc_buf(rlogits, 0, 0);
    mist_enc_buf(biases,  0, 1);
    mist_enc_buf(top_ids, 0, 2);
    mist_enc_buf(top_wts, 0, 3);
    mist_enc_bytes(&ne,    4, 4);
    mist_enc_bytes(&topk,  4, 5);
    mist_enc_bytes(&scale, 4, 6);
    mist_enc_bytes(&flags, 4, 7);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_moe_router_topk_batch(
    void *rlogits, void *biases, void *top_ids, void *top_wts,
    uint32_t ne, uint32_t topk, float scale, uint32_t flags, uint32_t T
) {
    mist_enc_begin(g_eng->pso_moe_router_topk);
    mist_enc_buf(rlogits, 0, 0);
    mist_enc_buf(biases,  0, 1);
    mist_enc_buf(top_ids, 0, 2);
    mist_enc_buf(top_wts, 0, 3);
    mist_enc_bytes(&ne,    4, 4);
    mist_enc_bytes(&topk,  4, 5);
    mist_enc_bytes(&scale, 4, 6);
    mist_enc_bytes(&flags, 4, 7);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_mxfp4_gather_indexed_gemv(
    void *table, size_t table_off, void *top_ids, void *x, void *out,
    uint32_t M, uint32_t K, uint32_t topk, uint32_t is_w1, float relu_limit
) {
    mist_enc_begin(g_eng->pso_mxfp4_gather_indexed[is_w1 != 0 ? 1 : 0][relu_limit > 0.0f ? 1 : 0]);
    mist_enc_buf(table,   table_off, 0);
    mist_enc_buf(top_ids, 0,         1);
    mist_enc_buf(x,       0,         2);
    mist_enc_buf(out,     0,         3);
    mist_enc_bytes(&M,          4, 4);
    mist_enc_bytes(&K,          4, 5);
    mist_enc_bytes(&relu_limit, 4, 6);
    mist_enc_dispatch(MTLSizeMake((M + 15) / 16, topk, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_moe_verify_bucket(
    void *top_ids, void *top_wts,
    void *slot_tok, void *tok_slots, void *tok_wts,
    void *entries, void *meta,
    uint32_t T, uint32_t topk, uint32_t ne
) {
    mist_enc_begin(g_eng->pso_moe_verify_bucket);
    mist_enc_buf(top_ids,   0, 0);
    mist_enc_buf(top_wts,   0, 1);
    mist_enc_buf(slot_tok,  0, 2);
    mist_enc_buf(tok_slots, 0, 3);
    mist_enc_buf(tok_wts,   0, 4);
    mist_enc_buf(entries,   0, 5);
    mist_enc_buf(meta,      0, 6);
    mist_enc_bytes(&T,    4, 7);
    mist_enc_bytes(&topk, 4, 8);
    mist_enc_bytes(&ne,   4, 9);
    mist_enc_dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_mxfp4_gather_indexed_verify(
    void *table, size_t table_off, void *entries, void *meta,
    void *X, void *out,
    uint32_t M, uint32_t K, uint32_t max_entries, uint32_t is_w1, float relu_limit
) {
    if (max_entries == 0u) return;
    mist_enc_begin(g_eng->pso_mxfp4_gather_indexed_verify[is_w1 != 0 ? 1 : 0][relu_limit > 0.0f ? 1 : 0]);
    mist_enc_buf(table,   table_off, 0);
    mist_enc_buf(entries, 0,         1);
    mist_enc_buf(meta,    0,         2);
    mist_enc_buf(X,       0,         3);
    mist_enc_buf(out,     0,         4);
    mist_enc_bytes(&M,          4, 5);
    mist_enc_bytes(&K,          4, 6);
    mist_enc_bytes(&relu_limit, 4, 7);
    mist_enc_dispatch(MTLSizeMake((M + 7) / 8, max_entries, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_mxfp4_gemv(void *W, uint32_t w_off, void *S, uint32_t s_off,
                             void *x, size_t x_off, void *out, size_t out_off,
                             uint32_t M, uint32_t K, float relu_limit) {
    mist_enc_begin(g_eng->pso_mxfp4_gemv[(M & 1u) == 0u ? 1 : 0][relu_limit > 0.0f ? 1 : 0]);
    mist_enc_buf(W,   0,       0);
    mist_enc_buf(S,   0,       1);
    mist_enc_buf(x,   x_off,   2);
    mist_enc_buf(out, out_off, 3);
    mist_enc_bytes(&M,          4, 4);
    mist_enc_bytes(&K,          4, 5);
    mist_enc_bytes(&w_off,      4, 6);
    mist_enc_bytes(&s_off,      4, 7);
    mist_enc_bytes(&relu_limit, 4, 8);
    mist_enc_dispatch(MTLSizeMake((M + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_mxfp4_gemm_batch(void *W, uint32_t w_off, void *S, uint32_t s_off,
                                   void *X, size_t x_off, void *out, size_t out_off,
                                   uint32_t M, uint32_t K, uint32_t B, float relu_limit) {
    if (B >= 5 && g_eng->pso_mxfp4_gemm_nax[0]) {
        mist_enc_begin(g_eng->pso_mxfp4_gemm_nax[relu_limit > 0.0f ? 1 : 0]);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(S,   0,       1);
        mist_enc_buf(X,   x_off,   2);
        mist_enc_buf(out, out_off, 3);
        mist_enc_bytes(&M,          4, 4);
        mist_enc_bytes(&K,          4, 5);
        mist_enc_bytes(&B,          4, 6);
        mist_enc_bytes(&w_off,      4, 7);
        mist_enc_bytes(&s_off,      4, 8);
        mist_enc_bytes(&relu_limit, 4, 9);
        mist_enc_dispatch(MTLSizeMake((M + 63) / 64, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    } else if (B >= 5 && M >= 64 && g_eng->pso_mxfp4_gemm_sg64[0]) {
        mist_enc_begin(g_eng->pso_mxfp4_gemm_sg64[relu_limit > 0.0f ? 1 : 0]);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(S,   0,       1);
        mist_enc_buf(X,   x_off,   2);
        mist_enc_buf(out, out_off, 3);
        mist_enc_bytes(&M,          4, 4);
        mist_enc_bytes(&K,          4, 5);
        mist_enc_bytes(&B,          4, 6);
        mist_enc_bytes(&w_off,      4, 7);
        mist_enc_bytes(&s_off,      4, 8);
        mist_enc_bytes(&relu_limit, 4, 9);
        mist_enc_dispatch(MTLSizeMake((M + 63) / 64, (B + 31) / 32, 1), MTLSizeMake(256, 1, 1));
    } else if (B >= 5 && g_eng->pso_mxfp4_gemm_sg) {
        mist_enc_begin(g_eng->pso_mxfp4_gemm_sg);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(S,   0,       1);
        mist_enc_buf(X,   x_off,   2);
        mist_enc_buf(out, out_off, 3);
        mist_enc_bytes(&M,          4, 4);
        mist_enc_bytes(&K,          4, 5);
        mist_enc_bytes(&B,          4, 6);
        mist_enc_bytes(&w_off,      4, 7);
        mist_enc_bytes(&s_off,      4, 8);
        mist_enc_bytes(&relu_limit, 4, 9);
        mist_enc_dispatch(MTLSizeMake((M + 31) / 32, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    } else {
        uint32_t bi = (B >= 1 && B <= 4) ? B : 0;
        mist_enc_begin(g_eng->pso_mxfp4_gemm_batch[bi][relu_limit > 0.0f ? 1 : 0]);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(S,   0,       1);
        mist_enc_buf(X,   x_off,   2);
        mist_enc_buf(out, out_off, 3);
        mist_enc_bytes(&M,          4, 4);
        mist_enc_bytes(&K,          4, 5);
        mist_enc_bytes(&B,          4, 6);
        mist_enc_bytes(&w_off,      4, 7);
        mist_enc_bytes(&s_off,      4, 8);
        mist_enc_bytes(&relu_limit, 4, 9);
        mist_enc_dispatch(MTLSizeMake((M + 3) / 4, (B + 3) / 4, 1), MTLSizeMake(128, 1, 1));
    }
}

typedef struct {
    uint64_t w;
    uint64_t s;
    uint32_t t_start;
    uint32_t cnt;
} MistMoePrefillTileHost;

static void dispatch_grouped_tier(id<MTLComputePipelineState> pso, uint32_t tgs,
                                  const MistMoePrefillTileHost *tiles, uint32_t n_tiles,
                                  void *X, void *out, uint32_t M, uint32_t K, float relu_limit) {
    if (n_tiles == 0) return;
    const uint32_t MAX_PER_CHUNK = 170u; // 170 * 24 = 4080 <= 4096 bytes for setBytes:
    mist_enc_begin(pso);
    mist_enc_buf(X,   0, 1);
    mist_enc_buf(out, 0, 2);
    mist_enc_bytes(&M,          4, 3);
    mist_enc_bytes(&K,          4, 4);
    mist_enc_bytes(&relu_limit, 4, 5);
    for (uint32_t off = 0; off < n_tiles; off += MAX_PER_CHUNK) {
        uint32_t chunk = (n_tiles - off > MAX_PER_CHUNK) ? MAX_PER_CHUNK : (n_tiles - off);
        mist_enc_bytes(tiles + off, chunk * sizeof(MistMoePrefillTileHost), 0);
        mist_enc_dispatch(MTLSizeMake((M + 63u) / 64u, chunk, 1), MTLSizeMake(tgs, 1, 1));
    }
}

void mist_mtl_enc_mxfp4_grouped_prefill(
    void *const *w_bufs, const uint32_t *w_offs,
    void *const *s_bufs, const uint32_t *s_offs,
    const uint32_t *start_toks, const uint32_t *cnts,
    uint32_t n_experts,
    void *X, void *out,
    uint32_t M, uint32_t K, float relu_limit
) {
    if (n_experts == 0) return;
    // On Apple10 / M5 Metal 4 NAX, route through the hardware NAX GEMM kernel.
    if (g_eng->pso_mxfp4_gemm_nax[0] != nil) {
        for (uint32_t i = 0; i < n_experts; i++) {
            uint32_t cnt = cnts[i];
            if (cnt == 0) continue;
            size_t x_off = (size_t)start_toks[i] * K * 4u;
            size_t o_off = (size_t)start_toks[i] * M * 4u;
            if (cnt == 1u) {
                mist_mtl_enc_mxfp4_gemv(w_bufs[i], w_offs[i], s_bufs[i], s_offs[i],
                                        X, x_off, out, o_off, M, K, relu_limit);
            } else {
                mist_mtl_enc_mxfp4_gemm_batch(w_bufs[i], w_offs[i], s_bufs[i], s_offs[i],
                                              X, x_off, out, o_off, M, K, cnt, relu_limit);
            }
        }
        return;
    }

    uint32_t n64 = 0, n32 = 0, n16 = 0, n8 = 0;
    for (uint32_t i = 0; i < n_experts; i++) {
        uint32_t rem = cnts[i];
        while (rem > 0u) {
            if (rem > 48u)      { n64++; rem = (rem > 64u) ? (rem - 64u) : 0u; }
            else if (rem > 16u) { n32++; rem = (rem > 32u) ? (rem - 32u) : 0u; }
            else if (rem > 8u)  { n16++; rem = 0u; }
            else                { n8++;  rem = 0u; }
        }
    }
    uint32_t total = n64 + n32 + n16 + n8;
    if (total == 0u) return;

    MistMoePrefillTileHost stack_tiles[512];
    MistMoePrefillTileHost *buf = (total <= 512u)
        ? stack_tiles
        : (MistMoePrefillTileHost *)malloc((size_t)total * sizeof(MistMoePrefillTileHost));
    if (!buf) return;

    MistMoePrefillTileHost *t64 = buf;
    MistMoePrefillTileHost *t32 = t64 + n64;
    MistMoePrefillTileHost *t16 = t32 + n32;
    MistMoePrefillTileHost *t8  = t16 + n16;
    uint32_t i64 = 0, i32 = 0, i16 = 0, i8 = 0;

#if MIST_HAS_RESIDENCY_SET_SDK
    BOOL need_use = (!g_eng->use_metal4 && !g_eng->residency_set);
#else
    BOOL need_use = !g_eng->use_metal4;
#endif
    for (uint32_t i = 0; i < n_experts; i++) {
        uint32_t rem = cnts[i];
        if (rem == 0u) continue;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)w_bufs[i];
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)s_bufs[i];
        uint64_t wa = [wb gpuAddress] + (uint64_t)w_offs[i];
        uint64_t sa = [sb gpuAddress] + (uint64_t)s_offs[i];
        if (need_use) {
            [g_eng->cur_enc useResource:wb usage:MTLResourceUsageRead];
            if (sb != wb) {
                [g_eng->cur_enc useResource:sb usage:MTLResourceUsageRead];
            }
        }
        uint32_t cur = start_toks[i];
        while (rem > 0u) {
            if (rem > 48u) {
                uint32_t tc = (rem > 64u) ? 64u : rem;
                t64[i64++] = (MistMoePrefillTileHost){ wa, sa, cur, tc };
                cur += tc; rem -= tc;
            } else if (rem > 16u) {
                uint32_t tc = (rem > 32u) ? 32u : rem;
                t32[i32++] = (MistMoePrefillTileHost){ wa, sa, cur, tc };
                cur += tc; rem -= tc;
            } else if (rem > 8u) {
                t16[i16++] = (MistMoePrefillTileHost){ wa, sa, cur, rem };
                cur += rem; rem = 0u;
            } else {
                t8[i8++]   = (MistMoePrefillTileHost){ wa, sa, cur, rem };
                cur += rem; rem = 0u;
            }
        }
    }

    int hr = (relu_limit > 0.0f) ? 1 : 0;
    dispatch_grouped_tier(g_eng->pso_mxfp4_grouped_sg64[hr], 256u, t64, n64, X, out, M, K, relu_limit);
    dispatch_grouped_tier(g_eng->pso_mxfp4_grouped_sg32[hr], 256u, t32, n32, X, out, M, K, relu_limit);
    dispatch_grouped_tier(g_eng->pso_mxfp4_grouped_sg16[hr], 128u, t16, n16, X, out, M, K, relu_limit);
    dispatch_grouped_tier(g_eng->pso_mxfp4_grouped_sg8[hr],  128u, t8,  n8,  X, out, M, K, relu_limit);

    if (buf != stack_tiles) free(buf);
}

void mist_mtl_enc_pezzulli_mxfp4_gemm_batch(void *W, uint32_t w_off, void *S3, void *row_off, void *esc,
                                            void *X, size_t x_off, void *out, size_t out_off,
                                            uint32_t M, uint32_t K, uint32_t B, uint32_t base_scale,
                                            float relu_limit) {
    if (B >= 5 && g_eng->pso_pezzulli_mxfp4_gemm_sg) {
        mist_enc_begin(g_eng->pso_pezzulli_mxfp4_gemm_sg);
        mist_enc_buf(W,       0,       0);
        mist_enc_buf(S3,      0,       1);
        mist_enc_buf(row_off, 0,       2);
        mist_enc_buf(esc ? esc : row_off, 0, 3);
        mist_enc_buf(X,       x_off,   4);
        mist_enc_buf(out,     out_off, 5);
        mist_enc_bytes(&M,          4, 6);
        mist_enc_bytes(&K,          4, 7);
        mist_enc_bytes(&B,          4, 8);
        mist_enc_bytes(&w_off,      4, 9);
        mist_enc_bytes(&base_scale, 4, 10);
        mist_enc_bytes(&relu_limit, 4, 11);
        mist_enc_dispatch(MTLSizeMake((M + 31) / 32, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    } else {
        mist_enc_begin(g_eng->pso_pezzulli_mxfp4_gemm_batch);
        mist_enc_buf(W,       0,       0);
        mist_enc_buf(S3,      0,       1);
        mist_enc_buf(row_off, 0,       2);
        mist_enc_buf(esc ? esc : row_off, 0, 3);
        mist_enc_buf(X,       x_off,   4);
        mist_enc_buf(out,     out_off, 5);
        mist_enc_bytes(&M,          4, 6);
        mist_enc_bytes(&K,          4, 7);
        mist_enc_bytes(&B,          4, 8);
        mist_enc_bytes(&w_off,      4, 9);
        mist_enc_bytes(&base_scale, 4, 10);
        mist_enc_bytes(&relu_limit, 4, 11);
        mist_enc_dispatch(MTLSizeMake((M + 3) / 4, (B + 3) / 4, 1), MTLSizeMake(128, 1, 1));
    }
}

void mist_mtl_enc_pezzulli_mxfp4_gemv(void *W, uint32_t w_off, void *S3, void *row_off, void *esc,
                                      void *x, size_t x_off, void *out, size_t out_off,
                                      uint32_t M, uint32_t K, uint32_t base_scale, float relu_limit) {
    mist_enc_begin(g_eng->pso_pezzulli_mxfp4_gemv);
    mist_enc_buf(W,       0,       0);
    mist_enc_buf(S3,      0,       1);
    mist_enc_buf(row_off, 0,       2);
    mist_enc_buf(esc ? esc : row_off, 0, 3);
    mist_enc_buf(x,       x_off,   4);
    mist_enc_buf(out,     out_off, 5);
    mist_enc_bytes(&M,          4, 6);
    mist_enc_bytes(&K,          4, 7);
    mist_enc_bytes(&w_off,      4, 8);
    mist_enc_bytes(&base_scale, 4, 9);
    mist_enc_bytes(&relu_limit, 4, 10);
    mist_enc_dispatch(MTLSizeMake((M + 7) / 8, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_moe_accum(void *exp_outs, void *weights, void *dst, uint32_t dim, uint32_t topk) {
    mist_enc_begin(g_eng->pso_moe_accum);
    mist_enc_buf(exp_outs, 0, 0);
    mist_enc_buf(weights,  0, 1);
    mist_enc_buf(dst,      0, 2);
    mist_enc_bytes(&dim,  4, 3);
    mist_enc_bytes(&topk, 4, 4);
    mist_enc_dispatch(MTLSizeMake((dim + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_flash_lm(void *W, void *x, void *blk_max, void *blk_idx,
                           uint32_t V, uint32_t K, float inv_t, uint32_t seed) {
    mist_enc_begin(g_eng->pso_flash_lm);
    mist_enc_buf(W,       0, 0);
    mist_enc_buf(x,       0, 1);
    mist_enc_buf(blk_max, 0, 2);
    mist_enc_buf(blk_idx, 0, 3);
    mist_enc_bytes(&V,     4, 4);
    mist_enc_bytes(&K,     4, 5);
    mist_enc_bytes(&inv_t, 4, 6);
    mist_enc_bytes(&seed,  4, 7);
    mist_enc_dispatch(MTLSizeMake((V + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_bf16_gemm_off(void *W, void *X, size_t x_off, void *out, size_t out_off,
                                uint32_t M, uint32_t K, uint32_t T) {
    BOOL nax_ok_dim = ((uint64_t)M * (uint64_t)T <= (1ULL << 29)) &&
                      ((uint64_t)M * (uint64_t)K <= (1ULL << 30)) &&
                      ((uint64_t)T * (uint64_t)K <= (1ULL << 29));
    if (T == 1) {
        mist_mtl_enc_bf16_gemv(W, 0, X, x_off, out, out_off, M, K);
    } else if (T >= 32 && M >= 64 && nax_ok_dim && g_eng->pso_bf16_gemm_nax) {
        mist_enc_begin(g_eng->pso_bf16_gemm_nax);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(X,   x_off,   1);
        mist_enc_buf(out, out_off, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 63) / 64, (T + 63) / 64, 1), MTLSizeMake(128, 1, 1));
    } else if (T >= 16 && nax_ok_dim && g_eng->pso_bf16_gemm_nax32) {
        mist_enc_begin(g_eng->pso_bf16_gemm_nax32);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(X,   x_off,   1);
        mist_enc_buf(out, out_off, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 31) / 32, (T + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    } else if (T >= 32 && M >= 64 && g_eng->pso_bf16_gemm_sg64) {
        mist_enc_begin(g_eng->pso_bf16_gemm_sg64);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(X,   x_off,   1);
        mist_enc_buf(out, out_off, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 63) / 64, (T + 63) / 64, 1), MTLSizeMake(256, 1, 1));
    } else if (T >= 16 && g_eng->pso_bf16_gemm_sg) {
        mist_enc_begin(g_eng->pso_bf16_gemm_sg);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(X,   x_off,   1);
        mist_enc_buf(out, out_off, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 31) / 32, (T + 31) / 32, 1), MTLSizeMake(128, 1, 1));
    } else if (T >= 3 && M >= 1536 && g_eng->pso_bf16_gemm_4r) {
        id<MTLComputePipelineState> pso = (T <= 4 && g_eng->pso_bf16_gemm_4r_b[T]) ? g_eng->pso_bf16_gemm_4r_b[T] : g_eng->pso_bf16_gemm_4r;
        mist_enc_begin(pso);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(X,   x_off,   1);
        mist_enc_buf(out, out_off, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 15) / 16, (T + 3) / 4, 1), MTLSizeMake(128, 1, 1));
    } else {
        id<MTLComputePipelineState> pso = (T >= 1 && T <= 4) ? g_eng->pso_bf16_gemm_b[T] : g_eng->pso_bf16_gemm;
        mist_enc_begin(pso);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(X,   x_off,   1);
        mist_enc_buf(out, out_off, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 7) / 8, (T + 3) / 4, 1), MTLSizeMake(128, 1, 1));
    }
}

void mist_mtl_enc_bf16_gemm_decode_off(void *W, void *X, size_t x_off, void *out, size_t out_off,
                                       uint32_t M, uint32_t K, uint32_t T) {
    if (T == 1) {
        mist_mtl_enc_bf16_gemv(W, 0, X, x_off, out, out_off, M, K);
    } else if (T >= 3 && M >= 1536 && g_eng->pso_bf16_gemm_4r) {
        id<MTLComputePipelineState> pso = (T <= 4 && g_eng->pso_bf16_gemm_4r_b[T]) ? g_eng->pso_bf16_gemm_4r_b[T] : g_eng->pso_bf16_gemm_4r;
        mist_enc_begin(pso);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(X,   x_off,   1);
        mist_enc_buf(out, out_off, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 15) / 16, (T + 3) / 4, 1), MTLSizeMake(128, 1, 1));
    } else {
        id<MTLComputePipelineState> pso = (T >= 1 && T <= 4) ? g_eng->pso_bf16_gemm_b[T] : g_eng->pso_bf16_gemm;
        mist_enc_begin(pso);
        mist_enc_buf(W,   0,       0);
        mist_enc_buf(X,   x_off,   1);
        mist_enc_buf(out, out_off, 2);
        mist_enc_bytes(&M, 4, 3);
        mist_enc_bytes(&K, 4, 4);
        mist_enc_bytes(&T, 4, 5);
        mist_enc_dispatch(MTLSizeMake((M + 7) / 8, (T + 3) / 4, 1), MTLSizeMake(128, 1, 1));
    }
}

void mist_mtl_enc_rms_norm_concat(void *e, void *h, void *norm_e, void *norm_h, void *out,
                                  float eps, uint32_t dim, uint32_t e_first, uint32_t T) {
    mist_enc_begin(g_eng->pso_rms_norm_concat);
    mist_enc_buf(e,      0, 0);
    mist_enc_buf(h,      0, 1);
    mist_enc_buf(norm_e, 0, 2);
    mist_enc_buf(norm_h, 0, 3);
    mist_enc_buf(out,    0, 4);
    mist_enc_bytes(&eps,     4, 5);
    mist_enc_bytes(&dim,     4, 6);
    mist_enc_bytes(&e_first, 4, 7);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_wide_read_batch(void *streams, void *norm_w, void *out, void *pre_out,
                                  float r0, float r1, float r2, float eps, uint32_t dim,
                                  uint32_t write_pre, uint32_t T) {
    mist_enc_begin(g_eng->pso_wide_read_batch);
    mist_enc_buf(streams, 0, 0);
    mist_enc_buf(norm_w,  0, 1);
    mist_enc_buf(out,     0, 2);
    mist_enc_buf(pre_out ? pre_out : out, 0, 3);
    mist_enc_bytes(&r0,        4, 4);
    mist_enc_bytes(&r1,        4, 5);
    mist_enc_bytes(&r2,        4, 6);
    mist_enc_bytes(&eps,       4, 7);
    mist_enc_bytes(&dim,       4, 8);
    mist_enc_bytes(&write_pre, 4, 9);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_wide_write_batch(void *streams, void *update,
                                   float ret0, float ret1, float ret2,
                                   float w0, float w1, float w2, uint32_t dim, uint32_t T) {
    mist_enc_begin(g_eng->pso_wide_write_batch);
    mist_enc_buf(streams, 0, 0);
    mist_enc_buf(update,  0, 1);
    mist_enc_bytes(&ret0, 4, 2);
    mist_enc_bytes(&ret1, 4, 3);
    mist_enc_bytes(&ret2, 4, 4);
    mist_enc_bytes(&w0,   4, 5);
    mist_enc_bytes(&w1,   4, 6);
    mist_enc_bytes(&w2,   4, 7);
    mist_enc_bytes(&dim,  4, 8);
    mist_enc_dispatch(MTLSizeMake((dim + 255) / 256, T, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_rms_norm_batch(void *x, void *w, void *out, float eps, uint32_t dim, uint32_t T) {
    mist_enc_begin(g_eng->pso_rms_norm_batch);
    mist_enc_buf(x,   0, 0);
    mist_enc_buf(w,   0, 1);
    mist_enc_buf(out, 0, 2);
    mist_enc_bytes(&eps, 4, 3);
    mist_enc_bytes(&dim, 4, 4);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_layer_norm_batch(void *x, size_t x_off, void *w, void *b, void *out, size_t out_off,
                                   float eps, uint32_t dim, uint32_t T) {
    mist_enc_begin(g_eng->pso_layer_norm_batch);
    mist_enc_buf(x,   x_off,   0);
    mist_enc_buf(w,   0,       1);
    mist_enc_buf(b,   0,       2);
    mist_enc_buf(out, out_off, 3);
    mist_enc_bytes(&eps, 4, 4);
    mist_enc_bytes(&dim, 4, 5);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_gdp_conv1d_batch(void *fused, void *ring, void *w_t, void *out, void *snap_ring,
                                   uint32_t ch, uint32_t head, uint32_t T,
                                   uint32_t fused_stride, uint32_t src_off, uint32_t save_snaps) {
    mist_enc_begin(g_eng->pso_gdp_conv1d_batch);
    mist_enc_buf(fused, 0, 0);
    mist_enc_buf(ring,  0, 1);
    mist_enc_buf(w_t,   0, 2);
    mist_enc_buf(out,   0, 3);
    mist_enc_buf(snap_ring ? snap_ring : ring, 0, 4);
    mist_enc_bytes(&ch,           4, 5);
    mist_enc_bytes(&head,         4, 6);
    mist_enc_bytes(&T,            4, 7);
    mist_enc_bytes(&fused_stride, 4, 8);
    mist_enc_bytes(&src_off,      4, 9);
    mist_enc_bytes(&save_snaps,   4, 10);
    uint32_t n_chunks = (T >= 256u) ? 8u : 1u;
    mist_enc_bytes(&n_chunks,     4, 11);
    mist_enc_dispatch(MTLSizeMake((ch + 255) / 256, n_chunks, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_gdp_recurrent_batch(void *ssm, void *q_conv, void *k_conv, void *v_conv,
                                      void *fused_all, void *neg_exp_a, void *dt_bias,
                                      void *o_norm, void *out_all, void *snap_ssm,
                                      uint32_t T, uint32_t fused_stride,
                                      uint32_t beta_off, uint32_t decay_off, uint32_t gate_off,
                                      float eps, float lower_bnd, uint32_t save_snaps) {
    mist_enc_begin(g_eng->pso_gdp_recurrent_batch);
    mist_enc_buf(ssm,       0, 0);
    mist_enc_buf(q_conv,    0, 1);
    mist_enc_buf(k_conv,    0, 2);
    mist_enc_buf(v_conv,    0, 3);
    mist_enc_buf(fused_all, 0, 4);
    mist_enc_buf(neg_exp_a, 0, 5);
    mist_enc_buf(dt_bias,   0, 6);
    mist_enc_buf(o_norm,    0, 7);
    mist_enc_buf(out_all,   0, 8);
    mist_enc_buf(snap_ssm ? snap_ssm : ssm, 0, 9);
    mist_enc_bytes(&T,            4, 10);
    mist_enc_bytes(&fused_stride, 4, 11);
    mist_enc_bytes(&beta_off,     4, 12);
    mist_enc_bytes(&decay_off,    4, 13);
    mist_enc_bytes(&gate_off,     4, 14);
    mist_enc_bytes(&eps,          4, 15);
    mist_enc_bytes(&lower_bnd,    4, 16);
    mist_enc_bytes(&save_snaps,   4, 17);
    mist_enc_dispatch(MTLSizeMake(g_eng->gdp_heads, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_gdp_recurrent_batch_split(void *ssm, void *q_conv, void *k_conv, void *v_conv,
                                            void *fused_all, void *neg_exp_a, void *dt_bias,
                                            void *o_norm, void *out_all, void *snap_ssm,
                                            uint32_t T, uint32_t fused_stride,
                                            uint32_t beta_off, uint32_t decay_off, uint32_t gate_off,
                                            float eps, float lower_bnd) {
    mist_enc_begin(g_eng->pso_gdp_recurrent_batch_split);
    mist_enc_buf(ssm,       0, 0);
    mist_enc_buf(q_conv,    0, 1);
    mist_enc_buf(k_conv,    0, 2);
    mist_enc_buf(v_conv,    0, 3);
    mist_enc_buf(fused_all, 0, 4);
    mist_enc_buf(neg_exp_a, 0, 5);
    mist_enc_buf(dt_bias,   0, 6);
    mist_enc_buf(o_norm,    0, 7);
    mist_enc_buf(out_all,   0, 8);
    mist_enc_buf(snap_ssm ? snap_ssm : ssm, 0, 9);
    mist_enc_bytes(&T,            4, 10);
    mist_enc_bytes(&fused_stride, 4, 11);
    mist_enc_bytes(&beta_off,     4, 12);
    mist_enc_bytes(&decay_off,    4, 13);
    mist_enc_bytes(&gate_off,     4, 14);
    mist_enc_bytes(&eps,          4, 15);
    mist_enc_bytes(&lower_bnd,    4, 16);
    uint32_t zero_snaps = 0u;
    mist_enc_bytes(&zero_snaps,   4, 17);
    mist_enc_dispatch(MTLSizeMake(g_eng->gdp_heads, 4, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_gdp_out_norm_batch(void *out_all, void *o_norm, uint32_t T, float eps) {
    mist_enc_begin(g_eng->pso_gdp_out_norm_batch);
    mist_enc_buf(out_all, 0, 0);
    mist_enc_buf(o_norm,  0, 1);
    mist_enc_bytes(&T,   4, 2);
    mist_enc_bytes(&eps, 4, 3);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_gdp_recurrent_batch_nobarrier(
    void *ssm, void *q_conv, void *k_conv, void *v_conv,
    void *fused_all, void *neg_exp_a, void *dt_bias,
    void *gb_scratch, void *out_all,
    uint32_t T, uint32_t fused_stride,
    uint32_t beta_off, uint32_t decay_off, uint32_t gate_off,
    float lower_bnd
) {
    // Pass 1: Precompute L2-normalized q & k in-place and decay/beta once per token
    mist_enc_begin(g_eng->pso_gdp_prep_batch);
    mist_enc_buf(q_conv,     0, 0);
    mist_enc_buf(k_conv,     0, 1);
    mist_enc_buf(fused_all,  0, 2);
    mist_enc_buf(neg_exp_a,  0, 3);
    mist_enc_buf(dt_bias,    0, 4);
    mist_enc_buf(gb_scratch, 0, 5);
    mist_enc_bytes(&T,            4, 6);
    mist_enc_bytes(&fused_stride, 4, 7);
    mist_enc_bytes(&beta_off,     4, 8);
    mist_enc_bytes(&decay_off,    4, 9);
    mist_enc_bytes(&lower_bnd,    4, 10);
    mist_enc_dispatch(MTLSizeMake(g_eng->gdp_heads, T, 1), MTLSizeMake(128, 1, 1));

    // Pass 2: Zero-barrier recurrence (8 TGs/head x 2 rows/SG for H<32; 4 TGs/head x 4 rows/SG for H>=32)
    mist_enc_begin(g_eng->pso_gdp_recurrent_batch_nobarrier);
    mist_enc_buf(ssm,        0, 0);
    mist_enc_buf(q_conv,     0, 1);
    mist_enc_buf(k_conv,     0, 2);
    mist_enc_buf(v_conv,     0, 3);
    mist_enc_buf(gb_scratch, 0, 4);
    mist_enc_buf(fused_all,  0, 5);
    mist_enc_buf(out_all,    0, 6);
    mist_enc_bytes(&T,            4, 7);
    mist_enc_bytes(&fused_stride, 4, 8);
    mist_enc_bytes(&gate_off,     4, 9);
    mist_enc_dispatch(MTLSizeMake(g_eng->gdp_heads >= 32u ? 4u : 8u, g_eng->gdp_heads, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_copy_f32(void *src, size_t src_off, void *dst, size_t dst_off, uint32_t n) {
    mist_enc_begin(g_eng->pso_copy_f32);
    mist_enc_buf(src, src_off, 0);
    mist_enc_buf(dst, dst_off, 1);
    mist_enc_bytes(&n, 4, 2);
    uint32_t n4 = (n + 3) / 4;
    mist_enc_dispatch(MTLSizeMake((n4 + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_moe_gather(void *src, void *tok_idx, void *dst, uint32_t dim, uint32_t total_slots) {
    mist_enc_begin(g_eng->pso_moe_gather);
    mist_enc_buf(src,     0, 0);
    mist_enc_buf(tok_idx, 0, 1);
    mist_enc_buf(dst,     0, 2);
    mist_enc_bytes(&dim, 4, 3);
    mist_enc_dispatch(MTLSizeMake((dim + 255) / 256, total_slots, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_moe_scatter_accum(void *exp_outs, void *slot_tok, void *slot_wt, void *dst,
                                    uint32_t dim, uint32_t total_slots, uint32_t T) {
    mist_enc_begin(g_eng->pso_moe_scatter_accum);
    mist_enc_buf(exp_outs, 0, 0);
    mist_enc_buf(slot_tok, 0, 1);
    mist_enc_buf(slot_wt,  0, 2);
    mist_enc_buf(dst,      0, 3);
    mist_enc_bytes(&dim,         4, 4);
    mist_enc_bytes(&total_slots, 4, 5);
    mist_enc_dispatch(MTLSizeMake((dim + 255) / 256, T, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_moe_gather_accum_topk(void *exp_outs, void *tok_slots, void *tok_wts, void *dst,
                                        uint32_t dim, uint32_t topk, uint32_t T) {
    mist_enc_begin(g_eng->pso_moe_gather_accum_topk);
    mist_enc_buf(exp_outs,  0, 0);
    mist_enc_buf(tok_slots, 0, 1);
    mist_enc_buf(tok_wts,   0, 2);
    mist_enc_buf(dst,       0, 3);
    mist_enc_bytes(&dim,  4, 4);
    mist_enc_bytes(&topk, 4, 5);
    uint32_t d4 = (dim + 3u) / 4u;
    mist_enc_dispatch(MTLSizeMake((d4 + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_dsa_mqa_split_batch(void *Q, void *kv_pages, void *sel_idx, void *cold_kv,
                                      void *part_o, void *part_m, void *part_l, void *out,
                                      uint32_t T, uint32_t base_pos, uint32_t topk,
                                      uint32_t n_splits) {
    id<MTLComputePipelineState> pso = g_eng->pso_dsa_mqa_split_batch[cold_kv != NULL ? 1 : 0];
    mist_enc_begin(pso);
    mist_enc_buf(Q,        0, 0);
    mist_enc_buf(kv_pages, 0, 1);
    mist_enc_buf(sel_idx ? sel_idx : Q, 0, 2);
    mist_enc_buf(part_o,   0, 3);
    mist_enc_buf(part_m,   0, 4);
    mist_enc_buf(part_l,   0, 5);
    mist_enc_bytes(&base_pos, 4, 6);
    mist_enc_bytes(&topk,     4, 7);
    mist_enc_bytes(&n_splits, 4, 8);
    mist_enc_buf(cold_kv ? cold_kv : Q, 0, 9);
    mist_enc_dispatch(MTLSizeMake(n_splits, g_eng->mqa_q_groups, T), MTLSizeMake(512, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_mqa_merge_batch);
    mist_enc_buf(part_o, 0, 0);
    mist_enc_buf(part_m, 0, 1);
    mist_enc_buf(part_l, 0, 2);
    mist_enc_buf(out,    0, 3);
    mist_enc_bytes(&n_splits, 4, 4);
    mist_enc_dispatch(MTLSizeMake(1, g_eng->mqa_q_groups, T), MTLSizeMake(512, 1, 1));
}

void mist_mtl_enc_flash_lm_batch(void *W, void *X, void *blk_max, void *blk_idx,
                                 uint32_t V, uint32_t K, uint32_t T) {
    uint32_t ti = (T >= 1 && T <= 4) ? T : 0;
    mist_enc_begin(g_eng->pso_flash_lm_batch[ti]);
    mist_enc_buf(W,       0, 0);
    mist_enc_buf(X,       0, 1);
    mist_enc_buf(blk_max, 0, 2);
    mist_enc_buf(blk_idx, 0, 3);
    mist_enc_bytes(&V, 4, 4);
    mist_enc_bytes(&K, 4, 5);
    mist_enc_bytes(&T, 4, 6);
    mist_enc_dispatch(MTLSizeMake((V + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_vision_rope2d(void *q, void *k, void *cos_tab, void *sin_tab,
                                uint32_t n_tok, uint32_t n_heads, uint32_t head_dim) {
    uint32_t total_pairs = n_heads * (head_dim >> 1);
    mist_enc_begin(g_eng->pso_vision_rope2d);
    mist_enc_buf(q,       0, 0);
    mist_enc_buf(k,       0, 1);
    mist_enc_buf(cos_tab, 0, 2);
    mist_enc_buf(sin_tab, 0, 3);
    mist_enc_bytes(&n_tok,    4, 4);
    mist_enc_bytes(&n_heads,  4, 5);
    mist_enc_bytes(&head_dim, 4, 6);
    mist_enc_dispatch(MTLSizeMake((total_pairs + 255) / 256, n_tok, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_vision_attn(void *q, void *k, void *v, void *out,
                              uint32_t n_tok, uint32_t n_heads, uint32_t head_dim, float scale) {
    mist_enc_begin(g_eng->pso_vision_attn);
    mist_enc_buf(q,   0, 0);
    mist_enc_buf(k,   0, 1);
    mist_enc_buf(v,   0, 2);
    mist_enc_buf(out, 0, 3);
    mist_enc_bytes(&n_tok,    4, 4);
    mist_enc_bytes(&n_heads,  4, 5);
    mist_enc_bytes(&head_dim, 4, 6);
    mist_enc_bytes(&scale,    4, 7);
    mist_enc_dispatch(MTLSizeMake(n_tok, n_heads, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_vision_swiglu(void *gate, void *up, void *dst, uint32_t n) {
    mist_enc_begin(g_eng->pso_vision_swiglu);
    mist_enc_buf(gate, 0, 0);
    mist_enc_buf(up,   0, 1);
    mist_enc_buf(dst,  0, 2);
    mist_enc_bytes(&n, 4, 3);
    mist_enc_dispatch(MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_vision_gelu_tanh(void *x, uint32_t n) {
    mist_enc_begin(g_eng->pso_vision_gelu_tanh);
    mist_enc_buf(x,    0, 0);
    mist_enc_bytes(&n, 4, 1);
    mist_enc_dispatch(MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_vision_gelu_exact(void *x, uint32_t n) {
    mist_enc_begin(g_eng->pso_vision_gelu_exact);
    mist_enc_buf(x,    0, 0);
    mist_enc_bytes(&n, 4, 1);
    mist_enc_dispatch(MTLSizeMake((n + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
}

// ============================================================================
// Offset-Aware Metal Encoder Wrappers for Continuous Batched Decode (B >= 2)
// ============================================================================

void mist_mtl_enc_gdp_recurrent_off(void *ssm, void *q_conv, size_t q_off, void *k_conv, size_t k_off,
                                    void *v_conv, size_t v_off, void *beta_raw, size_t beta_off,
                                    void *decay_raw, size_t decay_off, void *neg_exp_a, void *dt_bias,
                                    void *gate_all, size_t gate_off, void *o_norm,
                                    void *out_all, size_t out_off,
                                    float eps, float lower_bnd) {
    mist_enc_begin(g_eng->pso_gdp_recurrent);
    mist_enc_buf(ssm,       0,         0);
    mist_enc_buf(q_conv,    q_off,     1);
    mist_enc_buf(k_conv,    k_off,     2);
    mist_enc_buf(v_conv,    v_off,     3);
    mist_enc_buf(beta_raw,  beta_off,  4);
    mist_enc_buf(decay_raw, decay_off, 5);
    mist_enc_buf(neg_exp_a, 0,         6);
    mist_enc_buf(dt_bias,   0,         7);
    mist_enc_buf(gate_all,  gate_off,  8);
    mist_enc_buf(o_norm,    0,         9);
    mist_enc_buf(out_all,   out_off,   10);
    mist_enc_bytes(&eps,       4, 11);
    mist_enc_bytes(&lower_bnd, 4, 12);
    mist_enc_dispatch(MTLSizeMake(g_eng->gdp_heads, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_dsa_mqa_off(void *Q, size_t q_off, void *kv_pages,
                              void *sel_idx, size_t sel_off, void *cold_kv,
                              void *out, size_t out_off,
                              uint32_t n_act, uint32_t use_sel) {
    id<MTLComputePipelineState> pso = g_eng->pso_dsa_mqa[use_sel != 0 ? 1 : 0][cold_kv != NULL ? 1 : 0];
    mist_enc_begin(pso);
    mist_enc_buf(Q,        q_off,   0);
    mist_enc_buf(kv_pages, 0,       1);
    mist_enc_buf(sel_idx ? sel_idx : Q, sel_idx ? sel_off : 0, 2);
    mist_enc_buf(out,      out_off, 3);
    mist_enc_bytes(&n_act,   4, 4);
    mist_enc_bytes(&use_sel, 4, 5);
    mist_enc_buf(cold_kv ? cold_kv : Q, 0, 6);
    mist_enc_dispatch(MTLSizeMake(1, g_eng->mqa_q_groups, 1), MTLSizeMake(512, 1, 1));
}

void mist_mtl_enc_dsa_mqa_split_off(void *Q, size_t q_off, void *kv_pages,
                                    void *sel_idx, size_t sel_off, void *cold_kv,
                                    void *part_o, size_t part_o_off,
                                    void *part_m, size_t part_m_off,
                                    void *part_l, size_t part_l_off,
                                    void *out, size_t out_off,
                                    uint32_t n_act, uint32_t use_sel,
                                    uint32_t n_splits) {
    id<MTLComputePipelineState> pso = g_eng->pso_dsa_mqa_split[use_sel != 0 ? 1 : 0][cold_kv != NULL ? 1 : 0];
    mist_enc_begin(pso);
    mist_enc_buf(Q,        q_off,      0);
    mist_enc_buf(kv_pages, 0,          1);
    mist_enc_buf(sel_idx ? sel_idx : Q, sel_idx ? sel_off : 0, 2);
    mist_enc_buf(part_o,   part_o_off, 3);
    mist_enc_buf(part_m,   part_m_off, 4);
    mist_enc_buf(part_l,   part_l_off, 5);
    mist_enc_bytes(&n_act,    4, 6);
    mist_enc_bytes(&use_sel,  4, 7);
    mist_enc_bytes(&n_splits, 4, 8);
    mist_enc_buf(cold_kv ? cold_kv : Q, 0, 9);
    mist_enc_dispatch(MTLSizeMake(n_splits, g_eng->mqa_q_groups, 1), MTLSizeMake(512, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_mqa_merge);
    mist_enc_buf(part_o, part_o_off, 0);
    mist_enc_buf(part_m, part_m_off, 1);
    mist_enc_buf(part_l, part_l_off, 2);
    mist_enc_buf(out,    out_off,    3);
    mist_enc_bytes(&n_splits, 4, 4);
    mist_enc_dispatch(MTLSizeMake(1, g_eng->mqa_q_groups, 1), MTLSizeMake(512, 1, 1));
}

void mist_mtl_enc_dsa_indexer_off(void *idx_q, size_t iq_off, void *idx_w, size_t iw_off,
                                  void *kv_pages, void *scores, size_t scores_off, uint32_t N_kv) {
    mist_enc_begin(g_eng->pso_dsa_indexer);
    mist_enc_buf(idx_q,    iq_off,     0);
    mist_enc_buf(idx_w,    iw_off,     1);
    mist_enc_buf(kv_pages, 0,          2);
    mist_enc_buf(scores,   scores_off, 3);
    mist_enc_bytes(&N_kv, 4, 4);
    mist_enc_dispatch(MTLSizeMake((N_kv + 3) / 4, 1, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_gdp_conv1d_batch_off(void *fused, size_t fused_off, void *ring, void *w_t,
                                       void *out, size_t out_off, void *snap_ring,
                                       uint32_t ch, uint32_t head, uint32_t T,
                                       uint32_t fused_stride, uint32_t src_off, uint32_t save_snaps) {
    mist_enc_begin(g_eng->pso_gdp_conv1d_batch);
    mist_enc_buf(fused, fused_off, 0);
    mist_enc_buf(ring,  0,         1);
    mist_enc_buf(w_t,   0,         2);
    mist_enc_buf(out,   out_off,   3);
    mist_enc_buf(snap_ring ? snap_ring : ring, 0, 4);
    mist_enc_bytes(&ch,           4, 5);
    mist_enc_bytes(&head,         4, 6);
    mist_enc_bytes(&T,            4, 7);
    mist_enc_bytes(&fused_stride, 4, 8);
    mist_enc_bytes(&src_off,      4, 9);
    mist_enc_bytes(&save_snaps,   4, 10);
    uint32_t n_chunks = (T >= 256u) ? 8u : 1u;
    mist_enc_bytes(&n_chunks,     4, 11);
    mist_enc_dispatch(MTLSizeMake((ch + 255) / 256, n_chunks, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_gdp_recurrent_batch_off(void *ssm, void *q_conv, size_t q_off,
                                          void *k_conv, size_t k_off, void *v_conv, size_t v_off,
                                          void *fused_all, size_t fused_off,
                                          void *neg_exp_a, void *dt_bias, void *o_norm,
                                          void *out_all, size_t out_off, void *snap_ssm,
                                          uint32_t T, uint32_t fused_stride,
                                          uint32_t beta_off, uint32_t decay_off, uint32_t gate_off,
                                          float eps, float lower_bnd, uint32_t save_snaps) {
    mist_enc_begin(g_eng->pso_gdp_recurrent_batch);
    mist_enc_buf(ssm,       0,         0);
    mist_enc_buf(q_conv,    q_off,     1);
    mist_enc_buf(k_conv,    k_off,     2);
    mist_enc_buf(v_conv,    v_off,     3);
    mist_enc_buf(fused_all, fused_off, 4);
    mist_enc_buf(neg_exp_a, 0,         5);
    mist_enc_buf(dt_bias,   0,         6);
    mist_enc_buf(o_norm,    0,         7);
    mist_enc_buf(out_all,   out_off,   8);
    mist_enc_buf(snap_ssm ? snap_ssm : ssm, 0, 9);
    mist_enc_bytes(&T,            4, 10);
    mist_enc_bytes(&fused_stride, 4, 11);
    mist_enc_bytes(&beta_off,     4, 12);
    mist_enc_bytes(&decay_off,    4, 13);
    mist_enc_bytes(&gate_off,     4, 14);
    mist_enc_bytes(&eps,          4, 15);
    mist_enc_bytes(&lower_bnd,    4, 16);
    mist_enc_bytes(&save_snaps,   4, 17);
    mist_enc_dispatch(MTLSizeMake(g_eng->gdp_heads, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_dsa_mqa_split_batch_off(void *Q, size_t q_off, void *kv_pages,
                                          void *sel_idx, size_t sel_off, void *cold_kv,
                                          void *part_o, size_t part_o_off,
                                          void *part_m, size_t part_m_off,
                                          void *part_l, size_t part_l_off,
                                          void *out, size_t out_off,
                                          uint32_t T, uint32_t base_pos, uint32_t topk,
                                          uint32_t n_splits) {
    id<MTLComputePipelineState> pso = g_eng->pso_dsa_mqa_split_batch[cold_kv != NULL ? 1 : 0];
    mist_enc_begin(pso);
    mist_enc_buf(Q,        q_off,      0);
    mist_enc_buf(kv_pages, 0,          1);
    mist_enc_buf(sel_idx ? sel_idx : Q, sel_idx ? sel_off : 0, 2);
    mist_enc_buf(part_o,   part_o_off, 3);
    mist_enc_buf(part_m,   part_m_off, 4);
    mist_enc_buf(part_l,   part_l_off, 5);
    mist_enc_bytes(&base_pos, 4, 6);
    mist_enc_bytes(&topk,     4, 7);
    mist_enc_bytes(&n_splits, 4, 8);
    mist_enc_buf(cold_kv ? cold_kv : Q, 0, 9);
    mist_enc_dispatch(MTLSizeMake(n_splits, g_eng->mqa_q_groups, T), MTLSizeMake(512, 1, 1));

    mist_enc_begin(g_eng->pso_dsa_mqa_merge_batch);
    mist_enc_buf(part_o, part_o_off, 0);
    mist_enc_buf(part_m, part_m_off, 1);
    mist_enc_buf(part_l, part_l_off, 2);
    mist_enc_buf(out,    out_off,    3);
    mist_enc_bytes(&n_splits, 4, 4);
    mist_enc_dispatch(MTLSizeMake(1, g_eng->mqa_q_groups, T), MTLSizeMake(512, 1, 1));
}

void mist_mtl_enc_flash_lm_batch_off(void *W, void *X, size_t x_off,
                                     void *blk_max, size_t blk_max_off,
                                     void *blk_idx, size_t blk_idx_off,
                                     uint32_t V, uint32_t K, uint32_t T) {
    uint32_t ti = (T >= 1 && T <= 4) ? T : 0;
    mist_enc_begin(g_eng->pso_flash_lm_batch[ti]);
    mist_enc_buf(W,       0,           0);
    mist_enc_buf(X,       x_off,       1);
    mist_enc_buf(blk_max, blk_max_off, 2);
    mist_enc_buf(blk_idx, blk_idx_off, 3);
    mist_enc_bytes(&V, 4, 4);
    mist_enc_bytes(&K, 4, 5);
    mist_enc_bytes(&T, 4, 6);
    mist_enc_dispatch(MTLSizeMake((V + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1));
}

// ---------- Runtime LoRA / Multi-LoRA Dispatchers ----------

typedef struct {
    uint64_t a_addr;
    uint64_t bt_addr;
    uint32_t rank;
    float    scale;
} MistLoraMultiEntryHost;

void mist_mtl_enc_lora_add(
    void *A, void *Bt,
    void *X, size_t x_off,
    void *H,
    void *Y, size_t y_off,
    uint32_t M, uint32_t K, uint32_t R, uint32_t T,
    uint32_t x_stride, uint32_t y_stride, uint32_t y_col_off,
    float scale
) {
    if (R == 0 || T == 0 || M == 0 || K == 0) return;
    mist_enc_begin(g_eng->pso_lora_a_proj);
    mist_enc_buf(A, 0, 0);
    mist_enc_buf(X, x_off, 1);
    mist_enc_buf(H, 0, 2);
    mist_enc_bytes(&R, 4, 3);
    mist_enc_bytes(&K, 4, 4);
    mist_enc_bytes(&T, 4, 5);
    mist_enc_bytes(&x_stride, 4, 6);
    mist_enc_bytes(&scale, 4, 7);
    mist_enc_dispatch(MTLSizeMake((R + 3) / 4, T, 1), MTLSizeMake(128, 1, 1));

    mist_enc_begin(g_eng->pso_lora_b_add);
    mist_enc_buf(Bt, 0, 0);
    mist_enc_buf(H, 0, 1);
    mist_enc_buf(Y, y_off, 2);
    mist_enc_bytes(&M, 4, 3);
    mist_enc_bytes(&R, 4, 4);
    mist_enc_bytes(&T, 4, 5);
    mist_enc_bytes(&y_stride, 4, 6);
    mist_enc_bytes(&y_col_off, 4, 7);
    mist_enc_dispatch(MTLSizeMake((M + 127) / 128, T, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_lora_add_multi(
    void *const *a_bufs, void *const *bt_bufs,
    const uint32_t *ranks, const float *scales,
    uint32_t B, uint32_t max_R,
    void *X, size_t x_off,
    void *H,
    void *Y, size_t y_off,
    uint32_t M, uint32_t K,
    uint32_t x_stride, uint32_t y_stride, uint32_t y_col_off
) {
    if (B == 0 || max_R == 0 || M == 0 || K == 0) return;
    uint32_t n = B <= 32u ? B : 32u;
    MistLoraMultiEntryHost entries[32];
#if MIST_HAS_RESIDENCY_SET_SDK
    BOOL need_use = (!g_eng->use_metal4 && !g_eng->residency_set);
#else
    BOOL need_use = !g_eng->use_metal4;
#endif
    for (uint32_t i = 0; i < n; i++) {
        if (ranks[i] > 0 && a_bufs[i] != NULL && bt_bufs[i] != NULL) {
            id<MTLBuffer> ab = (__bridge id<MTLBuffer>)a_bufs[i];
            id<MTLBuffer> bb = (__bridge id<MTLBuffer>)bt_bufs[i];
            entries[i].a_addr = [ab gpuAddress];
            entries[i].bt_addr = [bb gpuAddress];
            entries[i].rank = ranks[i];
            entries[i].scale = scales[i];
            if (need_use) {
                [g_eng->cur_enc useResource:ab usage:MTLResourceUsageRead];
                [g_eng->cur_enc useResource:bb usage:MTLResourceUsageRead];
            }
        } else {
            entries[i].a_addr = 0;
            entries[i].bt_addr = 0;
            entries[i].rank = 0;
            entries[i].scale = 0.0f;
        }
    }

    mist_enc_begin(g_eng->pso_lora_a_proj_multi);
    mist_enc_bytes(entries, n * sizeof(MistLoraMultiEntryHost), 0);
    mist_enc_buf(X, x_off, 1);
    mist_enc_buf(H, 0, 2);
    mist_enc_bytes(&max_R, 4, 3);
    mist_enc_bytes(&K, 4, 4);
    mist_enc_bytes(&n, 4, 5);
    mist_enc_bytes(&x_stride, 4, 6);
    mist_enc_dispatch(MTLSizeMake((max_R + 3) / 4, n, 1), MTLSizeMake(128, 1, 1));

    mist_enc_begin(g_eng->pso_lora_b_add_multi);
    mist_enc_bytes(entries, n * sizeof(MistLoraMultiEntryHost), 0);
    mist_enc_buf(H, 0, 1);
    mist_enc_buf(Y, y_off, 2);
    mist_enc_bytes(&M, 4, 3);
    mist_enc_bytes(&max_R, 4, 4);
    mist_enc_bytes(&n, 4, 5);
    mist_enc_bytes(&y_stride, 4, 6);
    mist_enc_bytes(&y_col_off, 4, 7);
    mist_enc_dispatch(MTLSizeMake((M + 127) / 128, n, 1), MTLSizeMake(128, 1, 1));
}

// ============================================================================
// Lazy-Initialized Native LoRA Training Kernel Backend
// ============================================================================

int mist_metal_init_train(void) {
    if (!g_eng) {
        if (mist_metal_init() != 0) return -1;
    }
    if (g_eng->train_library) return 0;
    @autoreleasepool {
        NSError *err = nil;
        MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
#if MIST_HAS_RESIDENCY_SET_SDK
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeSafe;
            opts.mathFloatingPointFunctions = MTLMathFloatingPointFunctionsPrecise;
        } else {
            opts.fastMathEnabled = NO;
        }
#else
        opts.fastMathEnabled = NO;
#endif
        id<MTLLibrary> lib = [g_eng->device newLibraryWithSource:kMistTrainShaders options:opts error:&err];
        if (!lib) {
            fprintf(stderr, "[mist-train] shader compile error: %s\n", [[err localizedDescription] UTF8String]);
            return -2;
        }
        BOOL all_ok = YES;
        id<MTLDevice> dev = g_eng->device;
        g_eng->pso_train_bf16_gemm_nt       = make_pso(dev, lib, @"train_bf16_gemm_nt_sg64_k", &all_ok);
        g_eng->pso_train_lora_bwd_dy_b      = make_pso(dev, lib, @"train_lora_bwd_dy_b_k", &all_ok);
        g_eng->pso_train_lora_bwd_dx_add    = make_pso(dev, lib, @"train_lora_bwd_dx_add_k", &all_ok);
        g_eng->pso_train_lora_bwd_grad_mat  = make_pso(dev, lib, @"train_lora_bwd_grad_mat_k", &all_ok);
        g_eng->pso_train_mxfp4_grouped_nt64 = make_pso(dev, lib, @"train_mxfp4_grouped_nt_sg64_k", &all_ok);
        g_eng->pso_train_mxfp4_grouped_nt32 = make_pso(dev, lib, @"train_mxfp4_grouped_nt_sg32_k", &all_ok);
        g_eng->pso_train_clamped_sq_relu_bwd= make_pso(dev, lib, @"train_clamped_sq_relu_bwd_k", &all_ok);
        g_eng->pso_train_rms_norm_bwd       = make_pso(dev, lib, @"train_rms_norm_bwd_k", &all_ok);
        g_eng->pso_train_wide_read_bwd      = make_pso(dev, lib, @"train_wide_read_rmsnorm_bwd_k", &all_ok);
        g_eng->pso_train_wide_write_bwd     = make_pso(dev, lib, @"train_wide_write_bwd_k", &all_ok);
        g_eng->pso_train_moe_gather_accum_bwd = make_pso(dev, lib, @"train_moe_gather_accum_bwd_k", &all_ok);
        g_eng->pso_train_moe_gather_bwd     = make_pso(dev, lib, @"train_moe_gather_bwd_k", &all_ok);
        g_eng->pso_train_vec_add_inplace    = make_pso(dev, lib, @"train_vec_add_inplace_k", &all_ok);
        g_eng->pso_train_wave_gather_pair   = make_pso(dev, lib, @"train_wave_gather_pair_k", &all_ok);
        g_eng->pso_train_wave_scatter       = make_pso(dev, lib, @"train_wave_scatter_k", &all_ok);
        g_eng->pso_train_f32_to_bf16        = make_pso(dev, lib, @"train_f32_to_bf16_k", &all_ok);
        g_eng->pso_train_bf16_to_f32        = make_pso(dev, lib, @"train_bf16_to_f32_k", &all_ok);
        g_eng->pso_train_gdp_conv1d_fwd     = make_pso(dev, lib, @"train_gdp_conv1d_fwd_k", &all_ok);
        g_eng->pso_train_gdp_conv1d_bwd     = make_pso(dev, lib, @"train_gdp_conv1d_bwd_k", &all_ok);
        g_eng->pso_train_gdp_prep_fwd       = make_pso(dev, lib, @"train_gdp_prep_fwd_k", &all_ok);
        g_eng->pso_train_gdp_prep_bwd       = make_pso(dev, lib, @"train_gdp_prep_bwd_k", &all_ok);
        g_eng->pso_train_gdp_rec_fwd_ckpt   = make_pso(dev, lib, @"train_gdp_recurrent_fwd_ckpt_k", &all_ok);
        g_eng->pso_train_gdp_gate_norm_fwd  = make_pso(dev, lib, @"train_gdp_gate_norm_fwd_k", &all_ok);
        g_eng->pso_train_gdp_gate_norm_bwd  = make_pso(dev, lib, @"train_gdp_gate_norm_bwd_k", &all_ok);
        g_eng->pso_train_gdp_chunk_replay   = make_pso(dev, lib, @"train_gdp_chunk_replay_fwd_k", &all_ok);
        g_eng->pso_train_gdp_chunk_bwd      = make_pso(dev, lib, @"train_gdp_chunk_bwd_k", &all_ok);
        g_eng->pso_train_dsa_mqa_fwd_lse    = make_pso(dev, lib, @"train_dsa_mqa_fwd_lse_k", &all_ok);
        g_eng->pso_train_dsa_mqa_bwd_pre    = make_pso(dev, lib, @"train_dsa_mqa_bwd_pre_k", &all_ok);
        g_eng->pso_train_dsa_mqa_bwd_dq     = make_pso(dev, lib, @"train_dsa_mqa_bwd_dq_k", &all_ok);
        g_eng->pso_train_dsa_mqa_bwd_dkv    = make_pso(dev, lib, @"train_dsa_mqa_bwd_dkv_k", &all_ok);
        g_eng->pso_train_ce_loss_grad       = make_pso(dev, lib, @"train_ce_loss_grad_k", &all_ok);
        g_eng->pso_train_adamw_step         = make_pso(dev, lib, @"train_adamw_step_k", &all_ok);
        if (!all_ok) return -3;
        g_eng->train_library = lib;
        return 0;
    }
}

void mist_mtl_enc_train_bf16_gemm_nt_off(void *W, void *dY, size_t dy_off, void *dX, size_t dx_off,
                                         uint32_t M, uint32_t K, uint32_t T) {
    if (M == 0 || K == 0 || T == 0) return;
    mist_enc_begin(g_eng->pso_train_bf16_gemm_nt);
    mist_enc_buf(W,  0,      0);
    mist_enc_buf(dY, dy_off, 1);
    mist_enc_buf(dX, dx_off, 2);
    mist_enc_bytes(&M, 4, 3);
    mist_enc_bytes(&K, 4, 4);
    mist_enc_bytes(&T, 4, 5);
    mist_enc_dispatch(MTLSizeMake((K + 63u) / 64u, (T + 63u) / 64u, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_lora_bwd(
    void *A, void *Bt, void *dA, void *dBt,
    void *X, size_t x_off,
    void *dY, size_t dy_off,
    void *dX, size_t dx_off,
    void *H_scratch, void *dH_scratch,
    uint32_t M, uint32_t K, uint32_t R, uint32_t T,
    uint32_t dy_stride, uint32_t dy_col_off,
    float scale
) {
    if (R == 0 || T == 0 || M == 0 || K == 0) return;
    float one = 1.0f;
    // 1. Recompute H[T, R] = X[T, K] @ A[R, K]^T (unscaled)
    mist_enc_begin(g_eng->pso_lora_a_proj);
    mist_enc_buf(A, 0, 0);
    mist_enc_buf(X, x_off, 1);
    mist_enc_buf(H_scratch, 0, 2);
    mist_enc_bytes(&R, 4, 3);
    mist_enc_bytes(&K, 4, 4);
    mist_enc_bytes(&T, 4, 5);
    mist_enc_bytes(&K, 4, 6);
    mist_enc_bytes(&one, 4, 7);
    mist_enc_dispatch(MTLSizeMake((R + 3u) / 4u, T, 1), MTLSizeMake(128, 1, 1));

    // 2. dBt[R, M] += scale * (H^T @ dY_slice)
    mist_enc_begin(g_eng->pso_train_lora_bwd_grad_mat);
    mist_enc_buf(H_scratch, 0, 0);
    mist_enc_buf(dY, dy_off, 1);
    mist_enc_buf(dBt, 0, 2);
    mist_enc_bytes(&T, 4, 3);
    mist_enc_bytes(&R, 4, 4);
    mist_enc_bytes(&M, 4, 5);
    mist_enc_bytes(&dy_stride, 4, 6);
    mist_enc_bytes(&dy_col_off, 4, 7);
    mist_enc_bytes(&scale, 4, 8);
    mist_enc_dispatch(MTLSizeMake((M + 63u) / 64u, (R + 15u) / 16u, 1), MTLSizeMake(256, 1, 1));

    // 3. dH[T, R] = scale * (dY_slice @ B)
    mist_enc_begin(g_eng->pso_train_lora_bwd_dy_b);
    mist_enc_buf(dY, dy_off, 0);
    mist_enc_buf(Bt, 0, 1);
    mist_enc_buf(dH_scratch, 0, 2);
    mist_enc_bytes(&M, 4, 3);
    mist_enc_bytes(&R, 4, 4);
    mist_enc_bytes(&dy_stride, 4, 5);
    mist_enc_bytes(&dy_col_off, 4, 6);
    mist_enc_bytes(&scale, 4, 7);
    mist_enc_dispatch(MTLSizeMake(R, T, 1), MTLSizeMake(256, 1, 1));

    // 4. dA[R, K] += dH^T @ X
    uint32_t zero_col = 0u;
    mist_enc_begin(g_eng->pso_train_lora_bwd_grad_mat);
    mist_enc_buf(dH_scratch, 0, 0);
    mist_enc_buf(X, x_off, 1);
    mist_enc_buf(dA, 0, 2);
    mist_enc_bytes(&T, 4, 3);
    mist_enc_bytes(&R, 4, 4);
    mist_enc_bytes(&K, 4, 5);
    mist_enc_bytes(&K, 4, 6);
    mist_enc_bytes(&zero_col, 4, 7);
    mist_enc_bytes(&one, 4, 8);
    mist_enc_dispatch(MTLSizeMake((K + 63u) / 64u, (R + 15u) / 16u, 1), MTLSizeMake(256, 1, 1));

    // 5. dX[T, K] += dH @ A
    mist_enc_begin(g_eng->pso_train_lora_bwd_dx_add);
    mist_enc_buf(dH_scratch, 0, 0);
    mist_enc_buf(A, 0, 1);
    mist_enc_buf(dX, dx_off, 2);
    mist_enc_bytes(&K, 4, 3);
    mist_enc_bytes(&R, 4, 4);
    mist_enc_dispatch(MTLSizeMake((K + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
}

static void dispatch_grouped_nt_tier(id<MTLComputePipelineState> pso,
                                     const MistMoePrefillTileHost *tiles, uint32_t n_tiles,
                                     void *dY, void *dX, uint32_t M, uint32_t K) {
    if (n_tiles == 0) return;
    const uint32_t MAX_PER_CHUNK = 170u;
    mist_enc_begin(pso);
    mist_enc_buf(dY, 0, 1);
    mist_enc_buf(dX, 0, 2);
    mist_enc_bytes(&M, 4, 3);
    mist_enc_bytes(&K, 4, 4);
    for (uint32_t off = 0; off < n_tiles; off += MAX_PER_CHUNK) {
        uint32_t chunk = (n_tiles - off > MAX_PER_CHUNK) ? MAX_PER_CHUNK : (n_tiles - off);
        mist_enc_bytes(tiles + off, chunk * sizeof(MistMoePrefillTileHost), 0);
        mist_enc_dispatch(MTLSizeMake((K + 63u) / 64u, chunk, 1), MTLSizeMake(256, 1, 1));
    }
}

void mist_mtl_enc_train_mxfp4_grouped_nt(
    void *const *w_bufs, const uint32_t *w_offs,
    void *const *s_bufs, const uint32_t *s_offs,
    const uint32_t *start_toks, const uint32_t *cnts,
    uint32_t n_experts,
    void *dY, void *dX,
    uint32_t M, uint32_t K
) {
    if (n_experts == 0) return;
    uint32_t n64 = 0, n32 = 0;
    for (uint32_t i = 0; i < n_experts; i++) {
        uint32_t rem = cnts[i];
        while (rem > 0u) {
            if (rem > 32u) { n64++; rem = (rem > 64u) ? (rem - 64u) : 0u; }
            else           { n32++; rem = 0u; }
        }
    }
    uint32_t total = n64 + n32;
    if (total == 0u) return;

    MistMoePrefillTileHost stack_tiles[512];
    MistMoePrefillTileHost *buf = (total <= 512u)
        ? stack_tiles
        : (MistMoePrefillTileHost *)malloc((size_t)total * sizeof(MistMoePrefillTileHost));
    if (!buf) return;
    MistMoePrefillTileHost *t64 = buf;
    MistMoePrefillTileHost *t32 = t64 + n64;
    uint32_t i64 = 0, i32 = 0;

#if MIST_HAS_RESIDENCY_SET_SDK
    BOOL need_use = (!g_eng->use_metal4 && !g_eng->residency_set);
#else
    BOOL need_use = !g_eng->use_metal4;
#endif
    for (uint32_t i = 0; i < n_experts; i++) {
        uint32_t rem = cnts[i];
        if (rem == 0u) continue;
        id<MTLBuffer> wb = (__bridge id<MTLBuffer>)w_bufs[i];
        id<MTLBuffer> sb = (__bridge id<MTLBuffer>)s_bufs[i];
        uint64_t wa = [wb gpuAddress] + (uint64_t)w_offs[i];
        uint64_t sa = [sb gpuAddress] + (uint64_t)s_offs[i];
        if (need_use) {
            [g_eng->cur_enc useResource:wb usage:MTLResourceUsageRead];
            if (sb != wb) [g_eng->cur_enc useResource:sb usage:MTLResourceUsageRead];
        }
        uint32_t cur = start_toks[i];
        while (rem > 0u) {
            if (rem > 32u) {
                uint32_t tc = (rem > 64u) ? 64u : rem;
                t64[i64++] = (MistMoePrefillTileHost){ wa, sa, cur, tc };
                cur += tc;
                rem -= tc;
            } else {
                t32[i32++] = (MistMoePrefillTileHost){ wa, sa, cur, rem };
                rem = 0u;
            }
        }
    }

    dispatch_grouped_nt_tier(g_eng->pso_train_mxfp4_grouped_nt64, t64, i64, dY, dX, M, K);
    dispatch_grouped_nt_tier(g_eng->pso_train_mxfp4_grouped_nt32, t32, i32, dY, dX, M, K);
    if (buf != stack_tiles) free(buf);
}

void mist_mtl_enc_train_clamped_sq_relu_bwd(void *z, void *dy, void *dz, uint32_t n, float limit) {
    if (n == 0) return;
    mist_enc_begin(g_eng->pso_train_clamped_sq_relu_bwd);
    mist_enc_buf(z, 0, 0);
    mist_enc_buf(dy, 0, 1);
    mist_enc_buf(dz, 0, 2);
    mist_enc_bytes(&n, 4, 3);
    mist_enc_bytes(&limit, 4, 4);
    mist_enc_dispatch(MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_rms_norm_bwd(void *x, void *w, void *dy, void *dx, float eps, uint32_t dim, uint32_t T) {
    if (T == 0 || dim == 0) return;
    mist_enc_begin(g_eng->pso_train_rms_norm_bwd);
    mist_enc_buf(x, 0, 0);
    mist_enc_buf(w, 0, 1);
    mist_enc_buf(dy, 0, 2);
    mist_enc_buf(dx, 0, 3);
    mist_enc_bytes(&eps, 4, 4);
    mist_enc_bytes(&dim, 4, 5);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_wide_read_bwd(void *streams, void *norm_w, void *d_cur, void *d_streams,
                                      float r0, float r1, float r2, float eps, uint32_t dim, uint32_t T) {
    if (T == 0 || dim == 0) return;
    mist_enc_begin(g_eng->pso_train_wide_read_bwd);
    mist_enc_buf(streams, 0, 0);
    mist_enc_buf(norm_w, 0, 1);
    mist_enc_buf(d_cur, 0, 2);
    mist_enc_buf(d_streams, 0, 3);
    mist_enc_bytes(&r0, 4, 4);
    mist_enc_bytes(&r1, 4, 5);
    mist_enc_bytes(&r2, 4, 6);
    mist_enc_bytes(&eps, 4, 7);
    mist_enc_bytes(&dim, 4, 8);
    mist_enc_dispatch(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_wide_write_bwd(void *d_streams, void *d_update,
                                       float ret0, float ret1, float ret2,
                                       float w0, float w1, float w2, uint32_t dim, uint32_t T) {
    if (T == 0 || dim == 0) return;
    mist_enc_begin(g_eng->pso_train_wide_write_bwd);
    mist_enc_buf(d_streams, 0, 0);
    mist_enc_buf(d_update, 0, 1);
    mist_enc_bytes(&ret0, 4, 2);
    mist_enc_bytes(&ret1, 4, 3);
    mist_enc_bytes(&ret2, 4, 4);
    mist_enc_bytes(&w0, 4, 5);
    mist_enc_bytes(&w1, 4, 6);
    mist_enc_bytes(&w2, 4, 7);
    mist_enc_bytes(&dim, 4, 8);
    mist_enc_dispatch(MTLSizeMake((dim + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_moe_gather_accum_bwd(void *d_lat_acc, void *slot_tok, void *slot_wt,
                                             void *d_out_pack, uint32_t lat, uint32_t total_slots) {
    if (total_slots == 0 || lat == 0) return;
    mist_enc_begin(g_eng->pso_train_moe_gather_accum_bwd);
    mist_enc_buf(d_lat_acc, 0, 0);
    mist_enc_buf(slot_tok, 0, 1);
    mist_enc_buf(slot_wt, 0, 2);
    mist_enc_buf(d_out_pack, 0, 3);
    mist_enc_bytes(&lat, 4, 4);
    mist_enc_dispatch(MTLSizeMake((lat + 255u) / 256u, total_slots, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_moe_gather_bwd(void *d_x_pack, void *tok_slots, void *d_lat_in,
                                       uint32_t lat, uint32_t topk, uint32_t T) {
    if (T == 0 || lat == 0) return;
    mist_enc_begin(g_eng->pso_train_moe_gather_bwd);
    mist_enc_buf(d_x_pack, 0, 0);
    mist_enc_buf(tok_slots, 0, 1);
    mist_enc_buf(d_lat_in, 0, 2);
    mist_enc_bytes(&lat, 4, 3);
    mist_enc_bytes(&topk, 4, 4);
    mist_enc_dispatch(MTLSizeMake((lat + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_vec_add_inplace(void *dst, void *src, uint32_t n) {
    if (n == 0) return;
    mist_enc_begin(g_eng->pso_train_vec_add_inplace);
    mist_enc_buf(dst, 0, 0);
    mist_enc_buf(src, 0, 1);
    mist_enc_bytes(&n, 4, 2);
    mist_enc_dispatch(MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_wave_gather_pair(void *x_src, void *dout_src, void *slot_src,
                                         void *x_dst, void *dout_dst,
                                         uint32_t lat, uint32_t sub_slots) {
    if (sub_slots == 0 || lat == 0) return;
    mist_enc_begin(g_eng->pso_train_wave_gather_pair);
    mist_enc_buf(x_src, 0, 0);
    mist_enc_buf(dout_src, 0, 1);
    mist_enc_buf(slot_src, 0, 2);
    mist_enc_buf(x_dst, 0, 3);
    mist_enc_buf(dout_dst, 0, 4);
    mist_enc_bytes(&lat, 4, 5);
    mist_enc_dispatch(MTLSizeMake((lat + 255u) / 256u, sub_slots, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_wave_scatter(void *dx_src, void *slot_dst, void *dx_dst,
                                     uint32_t lat, uint32_t sub_slots) {
    if (sub_slots == 0 || lat == 0) return;
    mist_enc_begin(g_eng->pso_train_wave_scatter);
    mist_enc_buf(dx_src, 0, 0);
    mist_enc_buf(slot_dst, 0, 1);
    mist_enc_buf(dx_dst, 0, 2);
    mist_enc_bytes(&lat, 4, 3);
    mist_enc_dispatch(MTLSizeMake((lat + 255u) / 256u, sub_slots, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_f32_to_bf16(void *src, void *dst, uint32_t n) {
    if (n == 0) return;
    mist_enc_begin(g_eng->pso_train_f32_to_bf16);
    mist_enc_buf(src, 0, 0);
    mist_enc_buf(dst, 0, 1);
    mist_enc_bytes(&n, 4, 2);
    mist_enc_dispatch(MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_bf16_to_f32(void *src, void *dst, uint32_t n) {
    if (n == 0) return;
    mist_enc_begin(g_eng->pso_train_bf16_to_f32);
    mist_enc_buf(src, 0, 0);
    mist_enc_buf(dst, 0, 1);
    mist_enc_bytes(&n, 4, 2);
    mist_enc_dispatch(MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_gdp_conv1d_fwd(void *fused, void *w_t, void *doc_id, void *out,
                                       uint32_t ch, uint32_t T, uint32_t fused_stride, uint32_t src_off) {
    mist_enc_begin(g_eng->pso_train_gdp_conv1d_fwd);
    mist_enc_buf(fused, 0, 0);
    mist_enc_buf(w_t, 0, 1);
    mist_enc_buf(doc_id, 0, 2);
    mist_enc_buf(out, 0, 3);
    mist_enc_bytes(&ch, 4, 4);
    mist_enc_bytes(&T, 4, 5);
    mist_enc_bytes(&fused_stride, 4, 6);
    mist_enc_bytes(&src_off, 4, 7);
    mist_enc_dispatch(MTLSizeMake((ch + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_gdp_conv1d_bwd(void *fused, void *w_t, void *doc_id, void *d_out, void *d_fused,
                                       uint32_t ch, uint32_t T, uint32_t fused_stride, uint32_t src_off) {
    mist_enc_begin(g_eng->pso_train_gdp_conv1d_bwd);
    mist_enc_buf(fused, 0, 0);
    mist_enc_buf(w_t, 0, 1);
    mist_enc_buf(doc_id, 0, 2);
    mist_enc_buf(d_out, 0, 3);
    mist_enc_buf(d_fused, 0, 4);
    mist_enc_bytes(&ch, 4, 5);
    mist_enc_bytes(&T, 4, 6);
    mist_enc_bytes(&fused_stride, 4, 7);
    mist_enc_bytes(&src_off, 4, 8);
    mist_enc_dispatch(MTLSizeMake((ch + 255u) / 256u, T, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_gdp_prep_fwd(void *q_conv, void *k_conv, void *fused_all,
                                     void *neg_exp_a, void *dt_bias,
                                     void *q_norm, void *k_norm, void *inv_norms, void *gb_out,
                                     uint32_t H, uint32_t T, uint32_t fused_stride,
                                     uint32_t beta_off, uint32_t decay_off, float lower_bnd) {
    mist_enc_begin(g_eng->pso_train_gdp_prep_fwd);
    mist_enc_buf(q_conv, 0, 0);
    mist_enc_buf(k_conv, 0, 1);
    mist_enc_buf(fused_all, 0, 2);
    mist_enc_buf(neg_exp_a, 0, 3);
    mist_enc_buf(dt_bias, 0, 4);
    mist_enc_buf(q_norm, 0, 5);
    mist_enc_buf(k_norm, 0, 6);
    mist_enc_buf(inv_norms, 0, 7);
    mist_enc_buf(gb_out, 0, 8);
    mist_enc_bytes(&H, 4, 9);
    mist_enc_bytes(&T, 4, 10);
    mist_enc_bytes(&fused_stride, 4, 11);
    mist_enc_bytes(&beta_off, 4, 12);
    mist_enc_bytes(&decay_off, 4, 13);
    mist_enc_bytes(&lower_bnd, 4, 14);
    mist_enc_dispatch(MTLSizeMake(H, T, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_train_gdp_prep_bwd(void *q_norm, void *k_norm, void *inv_norms, void *gb_in,
                                     void *fused_all, void *neg_exp_a, void *dt_bias,
                                     void *d_q_norm, void *d_k_norm, void *d_gb,
                                     void *d_q_conv, void *d_k_conv, void *d_fused,
                                     uint32_t H, uint32_t T, uint32_t fused_stride,
                                     uint32_t beta_off, uint32_t decay_off, float lower_bnd) {
    mist_enc_begin(g_eng->pso_train_gdp_prep_bwd);
    mist_enc_buf(q_norm, 0, 0);
    mist_enc_buf(k_norm, 0, 1);
    mist_enc_buf(inv_norms, 0, 2);
    mist_enc_buf(gb_in, 0, 3);
    mist_enc_buf(fused_all, 0, 4);
    mist_enc_buf(neg_exp_a, 0, 5);
    mist_enc_buf(dt_bias, 0, 6);
    mist_enc_buf(d_q_norm, 0, 7);
    mist_enc_buf(d_k_norm, 0, 8);
    mist_enc_buf(d_gb, 0, 9);
    mist_enc_buf(d_q_conv, 0, 10);
    mist_enc_buf(d_k_conv, 0, 11);
    mist_enc_buf(d_fused, 0, 12);
    mist_enc_bytes(&H, 4, 13);
    mist_enc_bytes(&T, 4, 14);
    mist_enc_bytes(&fused_stride, 4, 15);
    mist_enc_bytes(&beta_off, 4, 16);
    mist_enc_bytes(&decay_off, 4, 17);
    mist_enc_bytes(&lower_bnd, 4, 18);
    mist_enc_dispatch(MTLSizeMake(H, T, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_train_gdp_rec_fwd_ckpt(void *q_norm, void *k_norm, void *v_conv, void *gb_in,
                                         void *doc_id, void *o_raw, void *s_ckpt,
                                         uint32_t H, uint32_t T, uint32_t chunk_sz, uint32_t save_ck) {
    mist_enc_begin(g_eng->pso_train_gdp_rec_fwd_ckpt);
    mist_enc_buf(q_norm, 0, 0);
    mist_enc_buf(k_norm, 0, 1);
    mist_enc_buf(v_conv, 0, 2);
    mist_enc_buf(gb_in, 0, 3);
    mist_enc_buf(doc_id, 0, 4);
    mist_enc_buf(o_raw, 0, 5);
    mist_enc_buf(s_ckpt ? s_ckpt : o_raw, 0, 6);
    mist_enc_bytes(&H, 4, 7);
    mist_enc_bytes(&T, 4, 8);
    mist_enc_bytes(&chunk_sz, 4, 9);
    mist_enc_bytes(&save_ck, 4, 10);
    mist_enc_dispatch(MTLSizeMake(8, H, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_train_gdp_gate_norm_fwd(void *o_raw, void *fused_all, void *o_norm, void *out_all,
                                          uint32_t H, uint32_t T, uint32_t fused_stride,
                                          uint32_t gate_off, float eps) {
    mist_enc_begin(g_eng->pso_train_gdp_gate_norm_fwd);
    mist_enc_buf(o_raw, 0, 0);
    mist_enc_buf(fused_all, 0, 1);
    mist_enc_buf(o_norm, 0, 2);
    mist_enc_buf(out_all, 0, 3);
    mist_enc_bytes(&H, 4, 4);
    mist_enc_bytes(&fused_stride, 4, 5);
    mist_enc_bytes(&gate_off, 4, 6);
    mist_enc_bytes(&eps, 4, 7);
    mist_enc_dispatch(MTLSizeMake(H, T, 1), MTLSizeMake(64, 1, 1));
}

void mist_mtl_enc_train_gdp_gate_norm_bwd(void *o_raw, void *fused_all, void *o_norm, void *d_out,
                                          void *d_o_raw, void *d_fused,
                                          uint32_t H, uint32_t T, uint32_t fused_stride,
                                          uint32_t gate_off, float eps) {
    mist_enc_begin(g_eng->pso_train_gdp_gate_norm_bwd);
    mist_enc_buf(o_raw, 0, 0);
    mist_enc_buf(fused_all, 0, 1);
    mist_enc_buf(o_norm, 0, 2);
    mist_enc_buf(d_out, 0, 3);
    mist_enc_buf(d_o_raw, 0, 4);
    mist_enc_buf(d_fused, 0, 5);
    mist_enc_bytes(&H, 4, 6);
    mist_enc_bytes(&fused_stride, 4, 7);
    mist_enc_bytes(&gate_off, 4, 8);
    mist_enc_bytes(&eps, 4, 9);
    mist_enc_dispatch(MTLSizeMake(H, T, 1), MTLSizeMake(64, 1, 1));
}

void mist_mtl_enc_train_gdp_chunk_replay(void *s_ckpt, void *k_norm, void *v_conv, void *gb_in,
                                         void *doc_id, void *s_chunk,
                                         uint32_t H, uint32_t chunk_idx, uint32_t t_start, uint32_t t_end) {
    mist_enc_begin(g_eng->pso_train_gdp_chunk_replay);
    mist_enc_buf(s_ckpt, 0, 0);
    mist_enc_buf(k_norm, 0, 1);
    mist_enc_buf(v_conv, 0, 2);
    mist_enc_buf(gb_in, 0, 3);
    mist_enc_buf(doc_id, 0, 4);
    mist_enc_buf(s_chunk, 0, 5);
    mist_enc_bytes(&H, 4, 6);
    mist_enc_bytes(&chunk_idx, 4, 7);
    mist_enc_bytes(&t_start, 4, 8);
    mist_enc_bytes(&t_end, 4, 9);
    mist_enc_dispatch(MTLSizeMake(8, H, 1), MTLSizeMake(128, 1, 1));
}

void mist_mtl_enc_train_gdp_chunk_bwd(void *dS_carry, void *s_chunk, void *q_norm, void *k_norm,
                                      void *v_conv, void *gb_in, void *doc_id, void *d_o_raw,
                                      void *d_q_norm, void *d_k_norm, void *d_v_conv, void *d_gb,
                                      uint32_t H, uint32_t t_start, uint32_t t_end) {
    mist_enc_begin(g_eng->pso_train_gdp_chunk_bwd);
    mist_enc_buf(dS_carry, 0, 0);
    mist_enc_buf(s_chunk, 0, 1);
    mist_enc_buf(q_norm, 0, 2);
    mist_enc_buf(k_norm, 0, 3);
    mist_enc_buf(v_conv, 0, 4);
    mist_enc_buf(gb_in, 0, 5);
    mist_enc_buf(doc_id, 0, 6);
    mist_enc_buf(d_o_raw, 0, 7);
    mist_enc_buf(d_q_norm, 0, 8);
    mist_enc_buf(d_k_norm, 0, 9);
    mist_enc_buf(d_v_conv, 0, 10);
    mist_enc_buf(d_gb, 0, 11);
    mist_enc_bytes(&H, 4, 12);
    mist_enc_bytes(&t_start, 4, 13);
    mist_enc_bytes(&t_end, 4, 14);
    mist_enc_dispatch(MTLSizeMake(H, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_dsa_mqa_fwd_lse(void *Q, void *K, void *V, void *doc_id, void *O, void *LSE,
                                        uint32_t T, uint32_t nh) {
    mist_enc_begin(g_eng->pso_train_dsa_mqa_fwd_lse);
    mist_enc_buf(Q, 0, 0);
    mist_enc_buf(K, 0, 1);
    mist_enc_buf(V, 0, 2);
    mist_enc_buf(doc_id, 0, 3);
    mist_enc_buf(O, 0, 4);
    mist_enc_buf(LSE, 0, 5);
    mist_enc_bytes(&nh, 4, 6);
    mist_enc_dispatch(MTLSizeMake(T, (nh + 15u) / 16u, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_dsa_mqa_bwd(void *Q, void *K, void *V, void *O, void *dO, void *LSE,
                                    void *D_scratch, void *doc_id, void *dQ, void *dK, void *dV,
                                    uint32_t T, uint32_t nh) {
    mist_enc_begin(g_eng->pso_train_dsa_mqa_bwd_pre);
    mist_enc_buf(O, 0, 0);
    mist_enc_buf(dO, 0, 1);
    mist_enc_buf(D_scratch, 0, 2);
    mist_enc_bytes(&nh, 4, 3);
    mist_enc_dispatch(MTLSizeMake(nh, T, 1), MTLSizeMake(32, 1, 1));

    mist_enc_begin(g_eng->pso_train_dsa_mqa_bwd_dq);
    mist_enc_buf(Q, 0, 0);
    mist_enc_buf(K, 0, 1);
    mist_enc_buf(V, 0, 2);
    mist_enc_buf(dO, 0, 3);
    mist_enc_buf(LSE, 0, 4);
    mist_enc_buf(D_scratch, 0, 5);
    mist_enc_buf(doc_id, 0, 6);
    mist_enc_buf(dQ, 0, 7);
    mist_enc_bytes(&nh, 4, 8);
    mist_enc_dispatch(MTLSizeMake(T, (nh + 15u) / 16u, 1), MTLSizeMake(256, 1, 1));

    mist_enc_begin(g_eng->pso_train_dsa_mqa_bwd_dkv);
    mist_enc_buf(Q, 0, 0);
    mist_enc_buf(K, 0, 1);
    mist_enc_buf(V, 0, 2);
    mist_enc_buf(dO, 0, 3);
    mist_enc_buf(LSE, 0, 4);
    mist_enc_buf(D_scratch, 0, 5);
    mist_enc_buf(doc_id, 0, 6);
    mist_enc_buf(dK, 0, 7);
    mist_enc_buf(dV, 0, 8);
    mist_enc_bytes(&T, 4, 9);
    mist_enc_bytes(&nh, 4, 10);
    mist_enc_dispatch(MTLSizeMake((T + 15u) / 16u, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_ce_loss_grad(void *logits, void *targets, size_t targets_off,
                                     void *losses, size_t losses_off,
                                     uint32_t B_tok, uint32_t V, float inv_n_valid) {
    if (B_tok == 0 || V == 0) return;
    mist_enc_begin(g_eng->pso_train_ce_loss_grad);
    mist_enc_buf(logits, 0, 0);
    mist_enc_buf(targets, targets_off, 1);
    mist_enc_buf(losses, losses_off, 2);
    mist_enc_bytes(&V, 4, 3);
    mist_enc_bytes(&inv_n_valid, 4, 4);
    mist_enc_dispatch(MTLSizeMake(B_tok, 1, 1), MTLSizeMake(256, 1, 1));
}

void mist_mtl_enc_train_adamw_step(void *param, void *grad, void *m_buf, void *v_buf,
                                   uint32_t n, float lr, float beta1, float beta2, float eps,
                                   float wd, float bc1_inv, float bc2_inv, float grad_scale) {
    if (n == 0) return;
    mist_enc_begin(g_eng->pso_train_adamw_step);
    mist_enc_buf(param, 0, 0);
    mist_enc_buf(grad, 0, 1);
    mist_enc_buf(m_buf, 0, 2);
    mist_enc_buf(v_buf, 0, 3);
    mist_enc_bytes(&n, 4, 4);
    mist_enc_bytes(&lr, 4, 5);
    mist_enc_bytes(&beta1, 4, 6);
    mist_enc_bytes(&beta2, 4, 7);
    mist_enc_bytes(&eps, 4, 8);
    mist_enc_bytes(&wd, 4, 9);
    mist_enc_bytes(&bc1_inv, 4, 10);
    mist_enc_bytes(&bc2_inv, 4, 11);
    mist_enc_bytes(&grad_scale, 4, 12);
    mist_enc_dispatch(MTLSizeMake((n + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
}
