#include <metal_stdlib>
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400)
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
using namespace metal;

inline float bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

inline float4 load_bf16x4_to_f32(device const ushort *p) {
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
    return float4(*(device const bfloat4 *)p);
#else
    uint2 pw = *(device const uint2 *)p;
    return float4(
        bf16_to_f32(pw.x & 0xFFFFu), bf16_to_f32(pw.x >> 16),
        bf16_to_f32(pw.y & 0xFFFFu), bf16_to_f32(pw.y >> 16)
    );
#endif
}

inline float e8m0_to_f32(uchar e) {
    if (e == 0) return as_type<float>(0x00400000u);
    if (e == 255) return as_type<float>(0x7FC00000u);
    return as_type<float>(uint(e) << 23);
}

// Strict IEEE-754 branchless E2M1 bit-decode of 8 packed nibbles -> F32 dot scaled by 2^-14.
// Every E2M1 nibble * 2^-14 is exact in FP16 and FP32 (0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6 * 2^-14).
inline float e2m1_dot8_bitf(uint v, float4 x0, float4 x1) {
    uint s0 = (v & 0x00080008u) << 12;
    uint m0 = (v & 0x00070007u) << 9;
    uint s1 = (v & 0x00800080u) << 8;
    uint m1 = (v & 0x00700070u) << 5;
    uint s2 = (v & 0x08000800u) << 4;
    uint m2 = (v & 0x07000700u) << 1;
    uint s3 = (v & 0x80008000u);
    uint m3 = (v & 0x70007000u) >> 3;
    float2 h0 = float2(as_type<half2>(s0 | m0));
    float2 h1 = float2(as_type<half2>(s1 | m1));
    float2 h2 = float2(as_type<half2>(s2 | m2));
    float2 h3 = float2(as_type<half2>(s3 | m3));
    float a = fma(h0.x, x0.x, fma(h1.x, x0.y, fma(h2.x, x0.z, h3.x * x0.w)));
    float b = fma(h0.y, x1.x, fma(h1.y, x1.y, fma(h2.y, x1.z, h3.y * x1.w)));
    return a + b;
}

// Exact OCP MXFP4 E8M0 scale * 2^14 for all e in 0..255:
//   e = 0        -> 2^-127 * 2^14 = 2^-113 = as_type<float>(14u << 23) (exact normal F32)
//   e = 1..240   -> 2^(e-127) * 2^14 = as_type<float>((e + 14u) << 23) (exact)
//   e = 241..254 -> two-step multiply avoiding exponent overflow (exact)
//   e = 255      -> qNaN (exact OCP MXFP4 NaN propagation)
inline float apply_e8m0_p14_exact(float d_p14, uchar e) {
    if (e <= 240u) {
        return d_p14 * as_type<float>((uint(e) + 14u) << 23);
    }
    return (d_p14 * 16384.0f) * e8m0_to_f32(e);
}

// Strict IEEE-754 branchless unpack of 8 packed E2M1 nibbles * E8M0 scale -> 2x float4.
// Exact bit-for-bit with E2M1_LUT[nibble] * e8m0_to_f32(e) for all e in 0..255.
inline void e2m1_unpack8_exact(uint v, uchar e, thread float4 &out_lo, thread float4 &out_hi) {
    uint s0 = (v & 0x00080008u) << 12;
    uint m0 = (v & 0x00070007u) << 9;
    uint s1 = (v & 0x00800080u) << 8;
    uint m1 = (v & 0x00700070u) << 5;
    uint s2 = (v & 0x08000800u) << 4;
    uint m2 = (v & 0x07000700u) << 1;
    uint s3 = (v & 0x80008000u);
    uint m3 = (v & 0x70007000u) >> 3;
    float2 h0 = float2(as_type<half2>(s0 | m0));
    float2 h1 = float2(as_type<half2>(s1 | m1));
    float2 h2 = float2(as_type<half2>(s2 | m2));
    float2 h3 = float2(as_type<half2>(s3 | m3));
    float4 lo = float4(h0.x, h1.x, h2.x, h3.x);
    float4 hi = float4(h0.y, h1.y, h2.y, h3.y);
    if (e <= 240u) {
        float sc = as_type<float>((uint(e) + 14u) << 23);
        out_lo = lo * sc;
        out_hi = hi * sc;
    } else {
        float sc = e8m0_to_f32(e);
        out_lo = (lo * 16384.0f) * sc;
        out_hi = (hi * 16384.0f) * sc;
    }
}

inline float clamped_relu2_f(float acc, float relu_limit) {
    if (acc <= 0.0f) return 0.0f;
    float c = relu_limit * tanh(acc / relu_limit);
    return c * c;
}

constant float E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

// Experiment 6: Compile-time Metal Function Constants for zero-branch hot loops
constant bool FC_EVEN_M        [[function_constant(0)]];
constant uint FC_BATCH_B       [[function_constant(1)]];
constant bool FC_HAS_RELU      [[function_constant(2)]];
constant bool FC_USE_SEL       [[function_constant(3)]];
constant bool FC_HAS_COLD      [[function_constant(4)]];
constant uint FC_GDP_HEADS     [[function_constant(5)]]; // 24 (Nano), 40 (Flash), ...
constant uint FC_DSA_Q_HEADS   [[function_constant(6)]]; // 16 (Nano), 32 (Flash), ...
constant uint FC_DSA_IDX_HEADS [[function_constant(7)]]; // 4 (Nano), 8 (Flash), ...

inline float sigmoid_f(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float silu_f(float x) {
    return x / (1.0f + exp(-x));
}

inline float softplus_f(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

// 1. Fused Wide-Residual Read + RMSNorm (1 threadgroup of 256 threads)
kernel void wide_read_rmsnorm(
    device const float *streams [[buffer(0)]], // [3, dim]
    device const float *norm_w  [[buffer(1)]], // [dim]
    device float       *out     [[buffer(2)]], // [dim]
    constant float     &r0      [[buffer(3)]],
    constant float     &r1      [[buffer(4)]],
    constant float     &r2      [[buffer(5)]],
    constant float     &eps     [[buffer(6)]],
    constant uint      &dim     [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = r0 * streams[d] + r1 * streams[dim + d] + r2 * streams[2 * dim + d];
        out[d] = v;
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sh[8];
    if (simd_lane == 0) sh[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += sh[i];
        sh[0] = rsqrt(tot / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];
    for (uint d = tid; d < dim; d += 256) {
        out[d] = out[d] * inv_rms * norm_w[d];
    }
}

// 2. Fused Wide-Residual Write (3 streams in 1 pass!)
kernel void wide_write_fused(
    device float       *streams [[buffer(0)]], // [3, dim]
    device const float *update  [[buffer(1)]], // [dim]
    constant float     &ret0    [[buffer(2)]],
    constant float     &ret1    [[buffer(3)]],
    constant float     &ret2    [[buffer(4)]],
    constant float     &w0      [[buffer(5)]],
    constant float     &w1      [[buffer(6)]],
    constant float     &w2      [[buffer(7)]],
    constant uint      &dim     [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    float u = update[gid];
    streams[gid]           = ret0 * streams[gid]           + w0 * u;
    streams[dim + gid]     = ret1 * streams[dim + gid]     + w1 * u;
    streams[2 * dim + gid] = ret2 * streams[2 * dim + gid] + w2 * u;
}

// 3. RMSNorm (1 threadgroup of 256 threads)
kernel void rms_norm_k(
    device const float *x      [[buffer(0)]],
    device const float *w      [[buffer(1)]],
    device float       *out    [[buffer(2)]],
    constant float     &eps    [[buffer(3)]],
    constant uint      &dim    [[buffer(4)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = x[d];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sh[8];
    if (simd_lane == 0) sh[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += sh[i];
        sh[0] = rsqrt(tot / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];
    for (uint d = tid; d < dim; d += 256) {
        out[d] = x[d] * inv_rms * w[d];
    }
}

// 4. LayerNorm (1 threadgroup of 256 threads)
kernel void layer_norm_k(
    device const float *x      [[buffer(0)]],
    device const float *w      [[buffer(1)]],
    device const float *b      [[buffer(2)]],
    device float       *out    [[buffer(3)]],
    constant float     &eps    [[buffer(4)]],
    constant uint      &dim    [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    float s = 0.0f;
    for (uint d = tid; d < dim; d += 256) s += x[d];
    s = simd_sum(s);
    threadgroup float sh[8];
    if (simd_lane == 0) sh[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += sh[i];
        sh[0] = tot / float(dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sh[0];

    float v = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float df = x[d] - mean;
        v += df * df;
    }
    v = simd_sum(v);
    threadgroup float sh2[8];
    if (simd_lane == 0) sh2[simd_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += sh2[i];
        sh2[0] = rsqrt(tot / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = sh2[0];
    for (uint d = tid; d < dim; d += 256) {
        out[d] = (x[d] - mean) * inv_std * w[d] + b[d];
    }
}

// 5. High-Bandwidth BF16 GEMV: out[M] = W[M, K] * x[K]
// 4 simdgroups (128 threads) per threadgroup, 2 output rows per simdgroup (8 rows/TG),
// 128-bit uint4 weight loads (8 BF16 elements/load) sharing x0/x1 registers across both rows!
kernel void bf16_gemv_k(
    device const ushort *W   [[buffer(0)]],
    device const float  *x   [[buffer(1)]],
    device float        *out [[buffer(2)]],
    constant uint       &M   [[buffer(3)]],
    constant uint       &K   [[buffer(4)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgid * 8 + simd_id * 2;
    if (r0 >= M) return;
    uint r1 = r0 + 1;
    bool has_r1 = FC_EVEN_M ? true : (r1 < M);
    device const ushort *w0 = W + (ulong)r0 * K;
    device const ushort *w1 = has_r1 ? (W + (ulong)r1 * K) : w0;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    uint k8 = K & ~7u;
    for (uint k = simd_lane * 8; k < k8; k += 256) {
        float4 x0 = *(device const float4 *)(x + k);
        float4 x1 = *(device const float4 *)(x + k + 4);

        uint4 p0 = *(device const uint4 *)(w0 + k);
        float4 a0 = float4(bf16_to_f32(p0.x & 0xFFFFu), bf16_to_f32(p0.x >> 16),
                           bf16_to_f32(p0.y & 0xFFFFu), bf16_to_f32(p0.y >> 16));
        float4 b0 = float4(bf16_to_f32(p0.z & 0xFFFFu), bf16_to_f32(p0.z >> 16),
                           bf16_to_f32(p0.w & 0xFFFFu), bf16_to_f32(p0.w >> 16));
        acc0 += dot(a0, x0) + dot(b0, x1);

        if (has_r1) {
            uint4 p1 = *(device const uint4 *)(w1 + k);
            float4 a1 = float4(bf16_to_f32(p1.x & 0xFFFFu), bf16_to_f32(p1.x >> 16),
                               bf16_to_f32(p1.y & 0xFFFFu), bf16_to_f32(p1.y >> 16));
            float4 b1 = float4(bf16_to_f32(p1.z & 0xFFFFu), bf16_to_f32(p1.z >> 16),
                               bf16_to_f32(p1.w & 0xFFFFu), bf16_to_f32(p1.w >> 16));
            acc1 += dot(a1, x0) + dot(b1, x1);
        }
    }
    for (uint k = k8 + simd_lane; k < K; k += 32) {
        float xv = x[k];
        acc0 += bf16_to_f32(w0[k]) * xv;
        if (has_r1) acc1 += bf16_to_f32(w1[k]) * xv;
    }
    acc0 = simd_sum(acc0);
    if (has_r1) acc1 = simd_sum(acc1);
    if (simd_lane == 0) {
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

// 6. Clamped Squared ReLU in-place: (relu(limit * tanh(x / limit)))^2
kernel void clamped_sq_relu_k(
    device float   *v     [[buffer(0)]],
    constant uint  &n     [[buffer(1)]],
    constant float &limit [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float x = v[gid];
    if (x <= 0.0f) {
        v[gid] = 0.0f;
    } else {
        float c = limit * tanh(x / limit);
        v[gid] = c * c;
    }
}

// 7. Vector Add: dst[i] = a[i] + b[i]
kernel void vec_add_k(
    device const float *a   [[buffer(0)]],
    device const float *b   [[buffer(1)]],
    device float       *dst [[buffer(2)]],
    constant uint      &n   [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    dst[gid] = a[gid] + b[gid];
}

// 8. GDP Zero-Shift Ring-Buffer Causal Conv1D (kernel=4) + SiLU
// `w_t` has shape [4, ch] (transposed for coalesced GPU loads!)
kernel void gdp_conv1d_ring_k(
    device const float *x     [[buffer(0)]], // [ch]
    device float       *ring  [[buffer(1)]], // [3, ch]
    device const float *w_t   [[buffer(2)]], // [4, ch]
    device float       *out   [[buffer(3)]], // [ch]
    constant uint      &ch    [[buffer(4)]],
    constant uint      &head  [[buffer(5)]], // oldest slot 0..2
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= ch) return;
    uint idx0 = head;
    uint idx1 = (head + 1u) % 3u;
    uint idx2 = (head + 2u) % 3u;
    float v0 = ring[idx0 * ch + gid];
    float v1 = ring[idx1 * ch + gid];
    float v2 = ring[idx2 * ch + gid];
    float v3 = x[gid];
    float acc = v0 * w_t[gid] + v1 * w_t[ch + gid] + v2 * w_t[2 * ch + gid] + v3 * w_t[3 * ch + gid];
    out[gid] = silu_f(acc);
    ring[idx0 * ch + gid] = v3;
}

// 9. Fused Single-Dispatch GDP Recurrence (24 heads, d=128, v=64, r=3 Householder)
// 1 threadgroup per head, 256 threads (8 simdgroups x 32 lanes).
// Computes L2 norms of q and k_0..2, decay, beta, 3 Householder updates in registers,
// readout + Mamba-2 SiLU gate + per-head RMSNorm + o_norm weight!
kernel void gdp_recurrent_full_k(
    device float       *ssm       [[buffer(0)]], // [24, 64, 128]
    device const float *q_conv    [[buffer(1)]], // [24, 128]
    device const float *k_conv    [[buffer(2)]], // [24, 3, 128]
    device const float *v_conv    [[buffer(3)]], // [24, 3, 64]
    device const float *beta_raw  [[buffer(4)]], // [24, 3]
    device const float *decay_raw [[buffer(5)]], // [24]
    device const float *neg_exp_a [[buffer(6)]], // [24]
    device const float *dt_bias   [[buffer(7)]], // [24]
    device const float *gate_all  [[buffer(8)]], // [24, 64]
    device const float *o_norm    [[buffer(9)]], // [24, 64]
    device float       *out_all   [[buffer(10)]],// [24, 64]
    constant float     &eps       [[buffer(11)]],
    constant float     &lower_bnd [[buffer(12)]], // >= 0 means disabled
    uint head      [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[3][128];
    threadgroup float sh_v[3][64];
    threadgroup float sh_beta[3];
    threadgroup float sh_decay;
    threadgroup float sh_out[64];
    threadgroup float sh_red[8];

    // Load & L2-normalize q (simd_id 0..3 -> 128 floats) and k[0..2]
    if (tid < 128) {
        sh_q[tid] = q_conv[head * 128 + tid];
        for (uint s = 0; s < 3; s++) {
            sh_k[s][tid] = k_conv[(head * 3 + s) * 128 + tid];
        }
    }
    if (tid < 64) {
        for (uint s = 0; s < 3; s++) {
            sh_v[s][tid] = v_conv[(head * 3 + s) * 64 + tid];
        }
    }
    if (tid < 3) {
        sh_beta[tid] = sigmoid_f(beta_raw[head * 3 + tid]);
    }
    if (tid == 0) {
        float g = neg_exp_a[head] * softplus_f(decay_raw[head] + dt_bias[head]);
        if (lower_bnd < 0.0f) g = clamp(g, lower_bnd, 0.0f);
        sh_decay = exp(g);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // L2 normalize sh_q and sh_k[0..2] (each 128 floats -> simdgroup 0..3 computes one vector each!)
    if (simd_id < 4) {
        float4 v4;
        if (simd_id == 0) v4 = *(threadgroup float4 *)(sh_q + simd_lane * 4);
        else              v4 = *(threadgroup float4 *)(sh_k[simd_id - 1] + simd_lane * 4);
        float nsq = simd_sum(dot(v4, v4));
        float inv = rsqrt(nsq + 1e-6f);
        v4 *= inv;
        if (simd_id == 0) *(threadgroup float4 *)(sh_q + simd_lane * 4) = v4;
        else              *(threadgroup float4 *)(sh_k[simd_id - 1] + simd_lane * 4) = v4;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 8 simdgroups process 64 v-rows (8 rows per simdgroup), 4 floats/lane = 128 floats in registers!
    float decay = sh_decay;
    float q_scale = rsqrt(128.0f);
    float4 qv = *(threadgroup float4 *)(sh_q + simd_lane * 4);
    float4 k0 = *(threadgroup float4 *)(sh_k[0] + simd_lane * 4);
    float4 k1 = *(threadgroup float4 *)(sh_k[1] + simd_lane * 4);
    float4 k2 = *(threadgroup float4 *)(sh_k[2] + simd_lane * 4);
    float b0 = sh_beta[0], b1 = sh_beta[1], b2 = sh_beta[2];

    for (uint j = simd_id; j < 64; j += 8) {
        device float *row = ssm + (head * 64 + j) * 128;
        float4 r = *(device float4 *)(row + simd_lane * 4);
        r *= decay;

        float pred0 = simd_sum(dot(r, k0));
        r += k0 * ((sh_v[0][j] - pred0) * b0);

        float pred1 = simd_sum(dot(r, k1));
        r += k1 * ((sh_v[1][j] - pred1) * b1);

        float pred2 = simd_sum(dot(r, k2));
        r += k2 * ((sh_v[2][j] - pred2) * b2);

        *(device float4 *)(row + simd_lane * 4) = r;

        float val = simd_sum(dot(r, qv)) * q_scale;
        if (simd_lane == 0) {
            sh_out[j] = val * silu_f(gate_all[head * 64 + j]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Per-head RMSNorm + o_norm weight (64 elements -> simdgroups 0 & 1)
    if (tid < 64) {
        float v = sh_out[tid];
        float sq = simd_sum(v * v);
        if (simd_lane == 0) sh_red[simd_id] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64) {
        float inv_rms = rsqrt((sh_red[0] + sh_red[1]) / 64.0f + eps);
        out_all[head * 64 + tid] = sh_out[tid] * inv_rms * o_norm[head * 64 + tid];
    }
}

// Experiment 9: PagedAttention Metal KV page descriptor (256 tokens/page = 640 KiB = 40 x 16 KiB pages!)
// Layout per page: [K: 256*256 f32 (off 0) | V: 256*256 f32 (off 65536) | idx_k: 256*128 f32 (off 131072)]
struct MistKvPagePtr {
    device const float *base;
};

// 10. DSA MQA Shared-KV Paged Attention (FC_DSA_Q_HEADS Q heads sharing 1 KV head, head_dim=256)
// Supports both dense (FC_USE_SEL=false, n_active=n_kv) and sparse (FC_USE_SEL=true, n_active=topk).
// Multi-TG 512 threads/TG (16 Q-heads per TG, grid.y = FC_DSA_Q_HEADS / 16): loads K_t/V_t ONCE per 16 heads!
kernel void dsa_mqa_attn_k(
    device const float         *Q        [[buffer(0)]], // [FC_DSA_Q_HEADS, 256]
    device const MistKvPagePtr *kv_pages [[buffer(1)]], // [n_pages]
    device const uint          *sel_idx  [[buffer(2)]], // optional [n_active]
    device float               *out      [[buffer(3)]], // [FC_DSA_Q_HEADS, 256]
    constant uint              &n_act    [[buffer(4)]],
    constant uint              &use_sel  [[buffer(5)]],
    device const float         *cold_kv  [[buffer(6)]], // optional [M, 512] interleaved [K(256)|V(256)]
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]] // 0..15 = local Q head
) {
    uint h = (FC_DSA_Q_HEADS == 16u) ? simd_id : (tgid.y * 16u + simd_id);
    uint tid = simd_id * 32u + simd_lane; // 0..511
    float scale = rsqrt(256.0f);

    device const float *qh = Q + h * 256;
    float4 q0 = *(device const float4 *)(qh + simd_lane * 8);
    float4 q1 = *(device const float4 *)(qh + simd_lane * 8 + 4);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    threadgroup float sh_k[256];
    threadgroup float sh_v[256];

    for (uint i = 0; i < n_act; i++) {
        uint raw_t = FC_USE_SEL ? sel_idx[i] : i;
        if (FC_HAS_COLD && (raw_t & 0x80000000u)) {
            uint slot = raw_t & 0x7FFFFFFFu;
            device const float *cbase = cold_kv + (ulong)slot * 512u;
            if (tid < 256) sh_k[tid] = cbase[tid];
            else           sh_v[tid - 256] = cbase[256u + (tid - 256)];
        } else {
            device const float *pbase = kv_pages[raw_t >> 8].base;
            uint tok = raw_t & 255u;
            if (tid < 256) sh_k[tid] = pbase[tok * 256u + tid];
            else           sh_v[tid - 256] = pbase[65536u + tok * 256u + (tid - 256)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float4 k0 = *(threadgroup float4 *)(sh_k + simd_lane * 8);
        float4 k1 = *(threadgroup float4 *)(sh_k + simd_lane * 8 + 4);
        float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;

        float4 v0 = *(threadgroup float4 *)(sh_v + simd_lane * 8);
        float4 v1 = *(threadgroup float4 *)(sh_v + simd_lane * 8 + 4);
        if (s > m) {
            float e_old = (l == 0.0f) ? 0.0f : exp(m - s);
            l = l * e_old + 1.0f;
            m = s;
            o0 = o0 * e_old + v0;
            o1 = o1 * e_old + v1;
        } else {
            float e_new = exp(s - m);
            l += e_new;
            o0 = o0 + v0 * e_new;
            o1 = o1 + v1 * e_new;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / l;
    device float *oh = out + h * 256;
    *(device float4 *)(oh + simd_lane * 8)     = o0 * inv_l;
    *(device float4 *)(oh + simd_lane * 8 + 4) = o1 * inv_l;
}

// 10b. Split-KV FlashDecoding Paged MQA Attention (8 parallel threadgroups, Exp 34 4-key vectorized!)
kernel void dsa_mqa_split_k(
    device const float         *Q        [[buffer(0)]], // [FC_DSA_Q_HEADS, 256]
    device const MistKvPagePtr *kv_pages [[buffer(1)]], // [n_pages]
    device const uint          *sel_idx  [[buffer(2)]], // optional [n_act]
    device float               *part_o   [[buffer(3)]], // [n_splits, FC_DSA_Q_HEADS, 256]
    device float               *part_m   [[buffer(4)]], // [n_splits, FC_DSA_Q_HEADS]
    device float               *part_l   [[buffer(5)]], // [n_splits, FC_DSA_Q_HEADS]
    constant uint              &n_act    [[buffer(6)]],
    constant uint              &use_sel  [[buffer(7)]],
    constant uint              &n_splits [[buffer(8)]],
    device const float         *cold_kv  [[buffer(9)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint sp = tgid.x;
    uint chunk = (n_act + n_splits - 1u) / n_splits;
    uint is = min(sp * chunk, n_act);
    uint ie = min(is + chunk, n_act);
    uint h = (FC_DSA_Q_HEADS == 16u) ? simd_id : (tgid.y * 16u + simd_id);
    uint tid = simd_id * 32u + simd_lane;
    float scale = rsqrt(256.0f);

    device const float *qh = Q + h * 256;
    float4 q0 = *(device const float4 *)(qh + simd_lane * 8);
    float4 q1 = *(device const float4 *)(qh + simd_lane * 8 + 4);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    threadgroup float4 sh_k[8][64];
    threadgroup float4 sh_v[8][64];
    uint lk = tid >> 7;
    uint is_v = (tid >> 6) & 1u;
    uint v4 = tid & 63u;

    for (uint i0 = is; i0 < ie; i0 += 8u) {
        uint cnt = min(8u, ie - i0);
        for (uint pass = 0u; pass < 2u; pass++) {
            uint kl = lk + pass * 4u;
            if (kl < cnt) {
                uint raw_t = FC_USE_SEL ? sel_idx[i0 + kl] : (i0 + kl);
                device const float *src;
                if (FC_HAS_COLD && (raw_t & 0x80000000u)) {
                    uint slot = raw_t & 0x7FFFFFFFu;
                    src = cold_kv + (ulong)slot * 512u + (is_v ? 256u : 0u);
                } else {
                    device const float *pbase = kv_pages[raw_t >> 8].base;
                    uint tok = raw_t & 255u;
                    src = pbase + (is_v ? 65536u : 0u) + tok * 256u;
                }
                float4 val = *(device const float4 *)(src + v4 * 4u);
                if (is_v == 0u) sh_k[kl][v4] = val; else sh_v[kl][v4] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < cnt; j++) {
            float4 k0 = sh_k[j][simd_lane * 2u];
            float4 k1 = sh_k[j][simd_lane * 2u + 1u];
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;

            float4 v0 = sh_v[j][simd_lane * 2u];
            float4 v1 = sh_v[j][simd_lane * 2u + 1u];
            if (s > m) {
                float e_old = (l == 0.0f) ? 0.0f : exp(m - s);
                l = l * e_old + 1.0f;
                m = s;
                o0 = o0 * e_old + v0;
                o1 = o1 * e_old + v1;
            } else {
                float e_new = exp(s - m);
                l += e_new;
                o0 = o0 + v0 * e_new;
                o1 = o1 + v1 * e_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float *oh = part_o + (sp * FC_DSA_Q_HEADS + h) * 256u;
    *(device float4 *)(oh + simd_lane * 8)     = o0;
    *(device float4 *)(oh + simd_lane * 8 + 4) = o1;
    if (simd_lane == 0) {
        part_m[sp * FC_DSA_Q_HEADS + h] = m;
        part_l[sp * FC_DSA_Q_HEADS + h] = l;
    }
}

// 10c. Split-KV FlashDecoding Merge (exact online-softmax merge for FC_DSA_Q_HEADS!)
kernel void dsa_mqa_merge_k(
    device const float *part_o  [[buffer(0)]],
    device const float *part_m  [[buffer(1)]],
    device const float *part_l  [[buffer(2)]],
    device float       *out     [[buffer(3)]],
    constant uint      &n_splits [[buffer(4)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint h = (FC_DSA_Q_HEADS == 16u) ? simd_id : (tgid.y * 16u + simd_id);
    float m_all = -INFINITY;
    for (uint sp = 0; sp < n_splits; sp++) {
        m_all = max(m_all, part_m[sp * FC_DSA_Q_HEADS + h]);
    }
    float l_all = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint sp = 0; sp < n_splits; sp++) {
        float lsp = part_l[sp * FC_DSA_Q_HEADS + h];
        if (lsp > 0.0f) {
            float wt = exp(part_m[sp * FC_DSA_Q_HEADS + h] - m_all);
            l_all += lsp * wt;
            device const float *ph = part_o + (sp * FC_DSA_Q_HEADS + h) * 256u;
            o0 += *(device const float4 *)(ph + simd_lane * 8)     * wt;
            o1 += *(device const float4 *)(ph + simd_lane * 8 + 4) * wt;
        }
    }
    float inv_l = 1.0f / l_all;
    device float *oh = out + h * 256;
    *(device float4 *)(oh + simd_lane * 8)     = o0 * inv_l;
    *(device float4 *)(oh + simd_lane * 8 + 4) = o1 * inv_l;
}

// 10c-b. Batched Split-KV FlashDecoding Paged MQA Attention for MTP Verify (T=2..4, 16-32 TGs!)
kernel void dsa_mqa_split_batch_k(
    device const float         *Q        [[buffer(0)]], // [T, FC_DSA_Q_HEADS, 256]
    device const MistKvPagePtr *kv_pages [[buffer(1)]], // [n_pages]
    device const uint          *sel_idx  [[buffer(2)]], // [T, topk]
    device float               *part_o   [[buffer(3)]], // [T, n_splits, FC_DSA_Q_HEADS, 256]
    device float               *part_m   [[buffer(4)]], // [T, n_splits, FC_DSA_Q_HEADS]
    device float               *part_l   [[buffer(5)]], // [T, n_splits, FC_DSA_Q_HEADS]
    constant uint              &base_pos [[buffer(6)]],
    constant uint              &topk     [[buffer(7)]],
    constant uint              &n_splits [[buffer(8)]],
    device const float         *cold_kv  [[buffer(9)]],
    uint3 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint sp = tgid.x;
    uint ti = tgid.z;
    uint n_kv = base_pos + ti + 1u;
    bool use_sel = (n_kv > topk);
    uint n_act = use_sel ? topk : n_kv;
    uint chunk = (n_act + n_splits - 1u) / n_splits;
    uint is = min(sp * chunk, n_act);
    uint ie = min(is + chunk, n_act);
    uint h = (FC_DSA_Q_HEADS == 16u) ? simd_id : (tgid.y * 16u + simd_id);
    uint tid = simd_id * 32u + simd_lane;
    float scale = rsqrt(256.0f);

    device const uint *my_sel = sel_idx + (ulong)ti * topk;
    device const float *qh = Q + ((ulong)ti * FC_DSA_Q_HEADS + h) * 256u;
    float4 q0 = *(device const float4 *)(qh + simd_lane * 8);
    float4 q1 = *(device const float4 *)(qh + simd_lane * 8 + 4);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    threadgroup float4 sh_k[8][64];
    threadgroup float4 sh_v[8][64];
    uint lk = tid >> 7;
    uint is_v = (tid >> 6) & 1u;
    uint v4 = tid & 63u;

    for (uint i0 = is; i0 < ie; i0 += 8u) {
        uint cnt = min(8u, ie - i0);
        for (uint pass = 0u; pass < 2u; pass++) {
            uint kl = lk + pass * 4u;
            if (kl < cnt) {
                uint raw_t = use_sel ? my_sel[i0 + kl] : (i0 + kl);
                device const float *src;
                if (FC_HAS_COLD && (raw_t & 0x80000000u)) {
                    uint slot = raw_t & 0x7FFFFFFFu;
                    src = cold_kv + (ulong)slot * 512u + (is_v ? 256u : 0u);
                } else {
                    device const float *pbase = kv_pages[raw_t >> 8].base;
                    uint tok = raw_t & 255u;
                    src = pbase + (is_v ? 65536u : 0u) + tok * 256u;
                }
                float4 val = *(device const float4 *)(src + v4 * 4u);
                if (is_v == 0u) sh_k[kl][v4] = val; else sh_v[kl][v4] = val;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < cnt; j++) {
            float4 k0 = sh_k[j][simd_lane * 2u];
            float4 k1 = sh_k[j][simd_lane * 2u + 1u];
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;

            float4 v0 = sh_v[j][simd_lane * 2u];
            float4 v1 = sh_v[j][simd_lane * 2u + 1u];
            if (s > m) {
                float e_old = (l == 0.0f) ? 0.0f : exp(m - s);
                l = l * e_old + 1.0f;
                m = s;
                o0 = o0 * e_old + v0;
                o1 = o1 * e_old + v1;
            } else {
                float e_new = exp(s - m);
                l += e_new;
                o0 = o0 + v0 * e_new;
                o1 = o1 + v1 * e_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    ulong pidx = ((ulong)ti * n_splits + sp) * FC_DSA_Q_HEADS + h;
    device float *oh = part_o + pidx * 256u;
    *(device float4 *)(oh + simd_lane * 8)     = o0;
    *(device float4 *)(oh + simd_lane * 8 + 4) = o1;
    if (simd_lane == 0) {
        part_m[pidx] = m;
        part_l[pidx] = l;
    }
}

kernel void dsa_mqa_merge_batch_k(
    device const float *part_o   [[buffer(0)]],
    device const float *part_m   [[buffer(1)]],
    device const float *part_l   [[buffer(2)]],
    device float       *out      [[buffer(3)]],
    constant uint      &n_splits [[buffer(4)]],
    uint3 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint h = (FC_DSA_Q_HEADS == 16u) ? simd_id : (tgid.y * 16u + simd_id);
    uint ti = tgid.z;
    ulong base_sp = (ulong)ti * n_splits;
    float m_all = -INFINITY;
    for (uint sp = 0; sp < n_splits; sp++) {
        m_all = max(m_all, part_m[(base_sp + sp) * FC_DSA_Q_HEADS + h]);
    }
    float l_all = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    for (uint sp = 0; sp < n_splits; sp++) {
        ulong pidx = (base_sp + sp) * FC_DSA_Q_HEADS + h;
        float lsp = part_l[pidx];
        if (lsp > 0.0f) {
            float wt = exp(part_m[pidx] - m_all);
            l_all += lsp * wt;
            device const float *ph = part_o + pidx * 256u;
            o0 += *(device const float4 *)(ph + simd_lane * 8)     * wt;
            o1 += *(device const float4 *)(ph + simd_lane * 8 + 4) * wt;
        }
    }
    float inv_l = 1.0f / l_all;
    device float *oh = out + ((ulong)ti * FC_DSA_Q_HEADS + h) * 256u;
    *(device float4 *)(oh + simd_lane * 8)     = o0 * inv_l;
    *(device float4 *)(oh + simd_lane * 8 + 4) = o1 * inv_l;
}

// 10d. Batched Causal Paged DSA MQA Attention for Metal Prefill (Exp 34 4-key vectorized, 6-buf fast path)
kernel void dsa_mqa_batch_k(
    device const float         *Q        [[buffer(0)]], // [T, FC_DSA_Q_HEADS, 256]
    device const MistKvPagePtr *kv_pages [[buffer(1)]], // [n_pages]
    device const uint          *sel_idx  [[buffer(2)]], // [T, topk]
    device float               *out      [[buffer(3)]], // [T, FC_DSA_Q_HEADS, 256]
    constant uint              &base_pos [[buffer(4)]],
    constant uint              &topk     [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.x;
    uint h = (FC_DSA_Q_HEADS == 16u) ? simd_id : (tgid.y * 16u + simd_id);
    uint tid = simd_id * 32u + simd_lane;
    uint n_kv = base_pos + ti + 1u;
    bool use_sel = (n_kv > topk);
    uint n_act = use_sel ? topk : n_kv;
    device const uint *my_sel = sel_idx + (ulong)ti * topk;
    float scale = rsqrt(256.0f);

    device const float *qh = Q + ((ulong)ti * FC_DSA_Q_HEADS + h) * 256u;
    float4 q0 = *(device const float4 *)(qh + simd_lane * 8);
    float4 q1 = *(device const float4 *)(qh + simd_lane * 8 + 4);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    threadgroup float4 sh_k[8][64];
    threadgroup float4 sh_v[8][64];
    uint lk = tid >> 6;
    uint v4 = tid & 63u;

    for (uint i0 = 0; i0 < n_act; i0 += 8u) {
        uint cnt = min(8u, n_act - i0);
        if (lk < cnt) {
            uint t = use_sel ? my_sel[i0 + lk] : (i0 + lk);
            device const float *pbase = kv_pages[t >> 8].base;
            uint tok = t & 255u;
            sh_k[lk][v4] = *(device const float4 *)(pbase + tok * 256u + v4 * 4u);
            sh_v[lk][v4] = *(device const float4 *)(pbase + 65536u + tok * 256u + v4 * 4u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < cnt; j++) {
            float4 k0 = sh_k[j][simd_lane * 2u];
            float4 k1 = sh_k[j][simd_lane * 2u + 1u];
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;

            float4 v0 = sh_v[j][simd_lane * 2u];
            float4 v1 = sh_v[j][simd_lane * 2u + 1u];
            if (s > m) {
                float e_old = (l == 0.0f) ? 0.0f : exp(m - s);
                l = l * e_old + 1.0f;
                m = s;
                o0 = o0 * e_old + v0;
                o1 = o1 * e_old + v1;
            } else {
                float e_new = exp(s - m);
                l += e_new;
                o0 = o0 + v0 * e_new;
                o1 = o1 + v1 * e_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / l;
    device float *oh = out + ((ulong)ti * FC_DSA_Q_HEADS + h) * 256u;
    *(device float4 *)(oh + simd_lane * 8)     = o0 * inv_l;
    *(device float4 *)(oh + simd_lane * 8 + 4) = o1 * inv_l;
}

// 10e. Tier-2 Cold-KV Variant of dsa_mqa_batch_k (dispatched ONLY when cold_kv != NULL!)
kernel void dsa_mqa_batch_cold_k(
    device const float         *Q        [[buffer(0)]], // [T, FC_DSA_Q_HEADS, 256]
    device const MistKvPagePtr *kv_pages [[buffer(1)]],
    device const uint          *sel_idx  [[buffer(2)]],
    device float               *out      [[buffer(3)]], // [T, FC_DSA_Q_HEADS, 256]
    constant uint              &base_pos [[buffer(4)]],
    constant uint              &topk     [[buffer(5)]],
    device const float         *cold_kv  [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.x;
    uint h = (FC_DSA_Q_HEADS == 16u) ? simd_id : (tgid.y * 16u + simd_id);
    uint tid = simd_id * 32u + simd_lane;
    uint n_kv = base_pos + ti + 1u;
    bool use_sel = (n_kv > topk);
    uint n_act = use_sel ? topk : n_kv;
    device const uint *my_sel = sel_idx + (ulong)ti * topk;
    float scale = rsqrt(256.0f);

    device const float *qh = Q + ((ulong)ti * FC_DSA_Q_HEADS + h) * 256u;
    float4 q0 = *(device const float4 *)(qh + simd_lane * 8);
    float4 q1 = *(device const float4 *)(qh + simd_lane * 8 + 4);
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    float m = -INFINITY, l = 0.0f;

    threadgroup float4 sh_k[8][64];
    threadgroup float4 sh_v[8][64];
    uint lk = tid >> 6;
    uint v4 = tid & 63u;

    for (uint i0 = 0; i0 < n_act; i0 += 8u) {
        uint cnt = min(8u, n_act - i0);
        if (lk < cnt) {
            uint raw_t = use_sel ? my_sel[i0 + lk] : (i0 + lk);
            if (raw_t & 0x80000000u) {
                uint slot = raw_t & 0x7FFFFFFFu;
                device const float *cbase = cold_kv + (ulong)slot * 512u;
                sh_k[lk][v4] = *(device const float4 *)(cbase + v4 * 4u);
                sh_v[lk][v4] = *(device const float4 *)(cbase + 256u + v4 * 4u);
            } else {
                device const float *pbase = kv_pages[raw_t >> 8].base;
                uint tok = raw_t & 255u;
                sh_k[lk][v4] = *(device const float4 *)(pbase + tok * 256u + v4 * 4u);
                sh_v[lk][v4] = *(device const float4 *)(pbase + 65536u + tok * 256u + v4 * 4u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint j = 0; j < cnt; j++) {
            float4 k0 = sh_k[j][simd_lane * 2u];
            float4 k1 = sh_k[j][simd_lane * 2u + 1u];
            float s = simd_sum(dot(q0, k0) + dot(q1, k1)) * scale;

            float4 v0 = sh_v[j][simd_lane * 2u];
            float4 v1 = sh_v[j][simd_lane * 2u + 1u];
            if (s > m) {
                float e_old = (l == 0.0f) ? 0.0f : exp(m - s);
                l = l * e_old + 1.0f;
                m = s;
                o0 = o0 * e_old + v0;
                o1 = o1 * e_old + v1;
            } else {
                float e_new = exp(s - m);
                l += e_new;
                o0 = o0 + v0 * e_new;
                o1 = o1 + v1 * e_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_l = 1.0f / l;
    device float *oh = out + ((ulong)ti * FC_DSA_Q_HEADS + h) * 256u;
    *(device float4 *)(oh + simd_lane * 8)     = o0 * inv_l;
    *(device float4 *)(oh + simd_lane * 8 + 4) = o1 * inv_l;
}

// 10f. Strict IEEE-754 F32 simdgroup_float8x8 Flash-MQA Prefill (16 Q-heads x 32 KV tokens/tile, 8 SGs = 256 thr).
// Dispatched for prefill (T >= 16); uses exact diagonal simdgroup_multiply O-rescaling and 13.6 KiB TG memory.
kernel void dsa_mqa_batch_sg_k(
    device const float         *Q        [[buffer(0)]], // [T, FC_DSA_Q_HEADS, 256]
    device const MistKvPagePtr *kv_pages [[buffer(1)]],
    device const uint          *sel_idx  [[buffer(2)]], // [T, topk]
    device float               *out      [[buffer(3)]], // [T, FC_DSA_Q_HEADS, 256]
    constant uint              &base_pos [[buffer(4)]],
    constant uint              &topk     [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.x;
    uint h_base = (FC_DSA_Q_HEADS == 16u) ? 0u : (tgid.y * 16u);
    uint n_kv = base_pos + ti + 1u;
    bool use_sel = (n_kv > topk);
    uint n_act = use_sel ? topk : n_kv;
    device const uint *my_sel = sel_idx + (ulong)ti * topk;
    float scale = rsqrt(256.0f);

    uint sg_q = simd_id >> 2;
    uint sg_k = simd_id & 3u;

    threadgroup float sh_kv[2080];     // [32][36] K-sub (1152) or [8][260] V-sub (2080)
    threadgroup float sh_q[16][36];
    threadgroup float sh_p[16][36];
    threadgroup float sh_diag[2][64];
    threadgroup float sh_m[16];
    threadgroup float sh_l[16];
    threadgroup uint  sh_tok[32];
    threadgroup uint  sh_rescale_flag[8];

    if (tid < 16u)  { sh_m[tid] = -INFINITY; sh_l[tid] = 0.0f; }
    if (tid < 128u) { sh_diag[tid >> 6][tid & 63u] = 0.0f; }

    simdgroup_float8x8 o_acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++)
        #pragma unroll
        for (uint j = 0; j < 4u; j++)
            o_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *q_base = Q + ((ulong)ti * FC_DSA_Q_HEADS + h_base) * 256u;
    uint qr = tid >> 3, qc4 = (tid & 7u) << 2;
    uint vr = tid >> 6, vc4 = (tid & 63u) << 2;

    for (uint i0 = 0; i0 < n_act; i0 += 32u) {
        uint cnt = min(32u, n_act - i0);
        if (tid < cnt) {
            sh_tok[tid] = use_sel ? my_sel[i0 + tid] : (i0 + tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float *k_row_ptr = (qr < cnt)
            ? (kv_pages[sh_tok[qr] >> 8].base + (ulong)(sh_tok[qr] & 255u) * 256u)
            : Q;

        for (uint d0 = 0; d0 < 256u; d0 += 32u) {
            if (tid < 128u) {
                *(threadgroup float4 *)(&sh_q[qr][qc4]) =
                    *(device const float4 *)(q_base + (ulong)qr * 256u + d0 + qc4);
            }
            *(threadgroup float4 *)(sh_kv + qr * 36u + qc4) = (qr < cnt)
                ? *(device const float4 *)(k_row_ptr + d0 + qc4)
                : float4(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, &sh_q[sg_q * 8u][kk], 36u);
                simdgroup_load(b, sh_kv + (sg_k * 8u) * 36u + kk, 36u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, a, b, s_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc, &sh_p[sg_q * 8u][sg_k * 8u], 36u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_r = false;
        for (uint rp = 0; rp < 2u; rp++) {
            uint r = simd_id * 2u + rp;
            float s = (simd_lane < cnt) ? (sh_p[r][simd_lane] * scale) : -INFINITY;
            float m_blk = simd_max(s);
            float m_prev = sh_m[r];
            float l_prev = sh_l[r];
            float m_new = max(m_prev, m_blk);
            float e_old = (l_prev == 0.0f) ? 0.0f : ((m_new > m_prev) ? exp(m_prev - m_new) : 1.0f);
            float p = (simd_lane < cnt) ? exp(s - m_new) : 0.0f;
            float l_blk = simd_sum(p);
            sh_p[r][simd_lane] = p;
            if (simd_lane == 0u) {
                sh_m[r] = m_new;
                sh_l[r] = l_prev * e_old + l_blk;
                sh_diag[r >> 3][(r & 7u) * 9u] = e_old;
                if (e_old != 1.0f && l_prev > 0.0f) need_r = true;
            }
        }
        if (simd_lane == 0u) sh_rescale_flag[simd_id] = need_r ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_r = sh_rescale_flag[0] | sh_rescale_flag[1] | sh_rescale_flag[2] | sh_rescale_flag[3] |
                     sh_rescale_flag[4] | sh_rescale_flag[5] | sh_rescale_flag[6] | sh_rescale_flag[7];
        if (any_r != 0u) {
            simdgroup_float8x8 d0, d1;
            simdgroup_load(d0, sh_diag[0], 8u);
            simdgroup_load(d1, sh_diag[1], 8u);
            #pragma unroll
            for (uint j = 0; j < 4u; j++) {
                simdgroup_multiply(o_acc[0][j], d0, o_acc[0][j]);
                simdgroup_multiply(o_acc[1][j], d1, o_acc[1][j]);
            }
        }

        for (uint kv = 0; kv < cnt; kv += 8u) {
            uint kvc = min(8u, cnt - kv);
            for (uint pass = 0; pass < 2u; pass++) {
                uint r = vr + pass * 4u;
                if (r < kvc) {
                    uint t = sh_tok[kv + r];
                    device const float *vbase = kv_pages[t >> 8].base + 65536u + (ulong)(t & 255u) * 256u;
                    *(threadgroup float4 *)(sh_kv + r * 260u + vc4) = *(device const float4 *)(vbase + vc4);
                } else {
                    *(threadgroup float4 *)(sh_kv + r * 260u + vc4) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 p0, p1, v0, v1, v2, v3;
            simdgroup_load(p0, &sh_p[0u][kv], 36u);
            simdgroup_load(p1, &sh_p[8u][kv], 36u);
            uint col0 = simd_id * 32u;
            simdgroup_load(v0, sh_kv + col0 + 0u,  260u);
            simdgroup_load(v1, sh_kv + col0 + 8u,  260u);
            simdgroup_load(v2, sh_kv + col0 + 16u, 260u);
            simdgroup_load(v3, sh_kv + col0 + 24u, 260u);
            simdgroup_multiply_accumulate(o_acc[0][0], p0, v0, o_acc[0][0]);
            simdgroup_multiply_accumulate(o_acc[0][1], p0, v1, o_acc[0][1]);
            simdgroup_multiply_accumulate(o_acc[0][2], p0, v2, o_acc[0][2]);
            simdgroup_multiply_accumulate(o_acc[0][3], p0, v3, o_acc[0][3]);
            simdgroup_multiply_accumulate(o_acc[1][0], p1, v0, o_acc[1][0]);
            simdgroup_multiply_accumulate(o_acc[1][1], p1, v1, o_acc[1][1]);
            simdgroup_multiply_accumulate(o_acc[1][2], p1, v2, o_acc[1][2]);
            simdgroup_multiply_accumulate(o_acc[1][3], p1, v3, o_acc[1][3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < 16u) {
        sh_diag[tid >> 3][(tid & 7u) * 9u] = 1.0f / sh_l[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv0, inv1;
    simdgroup_load(inv0, sh_diag[0], 8u);
    simdgroup_load(inv1, sh_diag[1], 8u);
    device float *oh = out + ((ulong)ti * FC_DSA_Q_HEADS + h_base) * 256u + simd_id * 32u;
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        simdgroup_multiply(o_acc[0][j], inv0, o_acc[0][j]);
        simdgroup_multiply(o_acc[1][j], inv1, o_acc[1][j]);
        simdgroup_store(o_acc[0][j], oh + j * 8u, 256u);
        simdgroup_store(o_acc[1][j], oh + 8u * 256u + j * 8u, 256u);
    }
}

// 10g. Tier-2 Cold-KV Variant of dsa_mqa_batch_sg_k (dispatched ONLY when cold_kv != NULL and T >= 16!)
kernel void dsa_mqa_batch_sg_cold_k(
    device const float         *Q        [[buffer(0)]],
    device const MistKvPagePtr *kv_pages [[buffer(1)]],
    device const uint          *sel_idx  [[buffer(2)]],
    device float               *out      [[buffer(3)]],
    constant uint              &base_pos [[buffer(4)]],
    constant uint              &topk     [[buffer(5)]],
    device const float         *cold_kv  [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.x;
    uint h_base = (FC_DSA_Q_HEADS == 16u) ? 0u : (tgid.y * 16u);
    uint n_kv = base_pos + ti + 1u;
    bool use_sel = (n_kv > topk);
    uint n_act = use_sel ? topk : n_kv;
    device const uint *my_sel = sel_idx + (ulong)ti * topk;
    float scale = rsqrt(256.0f);

    uint sg_q = simd_id >> 2;
    uint sg_k = simd_id & 3u;

    threadgroup float sh_kv[2080];
    threadgroup float sh_q[16][36];
    threadgroup float sh_p[16][36];
    threadgroup float sh_diag[2][64];
    threadgroup float sh_m[16];
    threadgroup float sh_l[16];
    threadgroup uint  sh_tok[32];
    threadgroup uint  sh_rescale_flag[8];

    if (tid < 16u)  { sh_m[tid] = -INFINITY; sh_l[tid] = 0.0f; }
    if (tid < 128u) { sh_diag[tid >> 6][tid & 63u] = 0.0f; }

    simdgroup_float8x8 o_acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++)
        #pragma unroll
        for (uint j = 0; j < 4u; j++)
            o_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *q_base = Q + ((ulong)ti * FC_DSA_Q_HEADS + h_base) * 256u;
    uint qr = tid >> 3, qc4 = (tid & 7u) << 2;
    uint vr = tid >> 6, vc4 = (tid & 63u) << 2;

    for (uint i0 = 0; i0 < n_act; i0 += 32u) {
        uint cnt = min(32u, n_act - i0);
        if (tid < cnt) {
            sh_tok[tid] = use_sel ? my_sel[i0 + tid] : (i0 + tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        device const float *k_row_ptr = Q;
        if (qr < cnt) {
            uint raw_t = sh_tok[qr];
            k_row_ptr = (raw_t & 0x80000000u)
                ? (cold_kv + (ulong)(raw_t & 0x7FFFFFFFu) * 512u)
                : (kv_pages[raw_t >> 8].base + (ulong)(raw_t & 255u) * 256u);
        }

        for (uint d0 = 0; d0 < 256u; d0 += 32u) {
            if (tid < 128u) {
                *(threadgroup float4 *)(&sh_q[qr][qc4]) =
                    *(device const float4 *)(q_base + (ulong)qr * 256u + d0 + qc4);
            }
            *(threadgroup float4 *)(sh_kv + qr * 36u + qc4) = (qr < cnt)
                ? *(device const float4 *)(k_row_ptr + d0 + qc4)
                : float4(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, &sh_q[sg_q * 8u][kk], 36u);
                simdgroup_load(b, sh_kv + (sg_k * 8u) * 36u + kk, 36u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s_acc, a, b, s_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc, &sh_p[sg_q * 8u][sg_k * 8u], 36u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool need_r = false;
        for (uint rp = 0; rp < 2u; rp++) {
            uint r = simd_id * 2u + rp;
            float s = (simd_lane < cnt) ? (sh_p[r][simd_lane] * scale) : -INFINITY;
            float m_blk = simd_max(s);
            float m_prev = sh_m[r];
            float l_prev = sh_l[r];
            float m_new = max(m_prev, m_blk);
            float e_old = (l_prev == 0.0f) ? 0.0f : ((m_new > m_prev) ? exp(m_prev - m_new) : 1.0f);
            float p = (simd_lane < cnt) ? exp(s - m_new) : 0.0f;
            float l_blk = simd_sum(p);
            sh_p[r][simd_lane] = p;
            if (simd_lane == 0u) {
                sh_m[r] = m_new;
                sh_l[r] = l_prev * e_old + l_blk;
                sh_diag[r >> 3][(r & 7u) * 9u] = e_old;
                if (e_old != 1.0f && l_prev > 0.0f) need_r = true;
            }
        }
        if (simd_lane == 0u) sh_rescale_flag[simd_id] = need_r ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint any_r = sh_rescale_flag[0] | sh_rescale_flag[1] | sh_rescale_flag[2] | sh_rescale_flag[3] |
                     sh_rescale_flag[4] | sh_rescale_flag[5] | sh_rescale_flag[6] | sh_rescale_flag[7];
        if (any_r != 0u) {
            simdgroup_float8x8 d0, d1;
            simdgroup_load(d0, sh_diag[0], 8u);
            simdgroup_load(d1, sh_diag[1], 8u);
            #pragma unroll
            for (uint j = 0; j < 4u; j++) {
                simdgroup_multiply(o_acc[0][j], d0, o_acc[0][j]);
                simdgroup_multiply(o_acc[1][j], d1, o_acc[1][j]);
            }
        }

        for (uint kv = 0; kv < cnt; kv += 8u) {
            uint kvc = min(8u, cnt - kv);
            for (uint pass = 0; pass < 2u; pass++) {
                uint r = vr + pass * 4u;
                if (r < kvc) {
                    uint raw_t = sh_tok[kv + r];
                    device const float *vbase = (raw_t & 0x80000000u)
                        ? (cold_kv + (ulong)(raw_t & 0x7FFFFFFFu) * 512u + 256u)
                        : (kv_pages[raw_t >> 8].base + 65536u + (ulong)(raw_t & 255u) * 256u);
                    *(threadgroup float4 *)(sh_kv + r * 260u + vc4) = *(device const float4 *)(vbase + vc4);
                } else {
                    *(threadgroup float4 *)(sh_kv + r * 260u + vc4) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 p0, p1, v0, v1, v2, v3;
            simdgroup_load(p0, &sh_p[0u][kv], 36u);
            simdgroup_load(p1, &sh_p[8u][kv], 36u);
            uint col0 = simd_id * 32u;
            simdgroup_load(v0, sh_kv + col0 + 0u,  260u);
            simdgroup_load(v1, sh_kv + col0 + 8u,  260u);
            simdgroup_load(v2, sh_kv + col0 + 16u, 260u);
            simdgroup_load(v3, sh_kv + col0 + 24u, 260u);
            simdgroup_multiply_accumulate(o_acc[0][0], p0, v0, o_acc[0][0]);
            simdgroup_multiply_accumulate(o_acc[0][1], p0, v1, o_acc[0][1]);
            simdgroup_multiply_accumulate(o_acc[0][2], p0, v2, o_acc[0][2]);
            simdgroup_multiply_accumulate(o_acc[0][3], p0, v3, o_acc[0][3]);
            simdgroup_multiply_accumulate(o_acc[1][0], p1, v0, o_acc[1][0]);
            simdgroup_multiply_accumulate(o_acc[1][1], p1, v1, o_acc[1][1]);
            simdgroup_multiply_accumulate(o_acc[1][2], p1, v2, o_acc[1][2]);
            simdgroup_multiply_accumulate(o_acc[1][3], p1, v3, o_acc[1][3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (tid < 16u) {
        sh_diag[tid >> 3][(tid & 7u) * 9u] = 1.0f / sh_l[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv0, inv1;
    simdgroup_load(inv0, sh_diag[0], 8u);
    simdgroup_load(inv1, sh_diag[1], 8u);
    device float *oh = out + ((ulong)ti * FC_DSA_Q_HEADS + h_base) * 256u + simd_id * 32u;
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        simdgroup_multiply(o_acc[0][j], inv0, o_acc[0][j]);
        simdgroup_multiply(o_acc[1][j], inv1, o_acc[1][j]);
        simdgroup_store(o_acc[0][j], oh + j * 8u, 256u);
        simdgroup_store(o_acc[1][j], oh + 8u * 256u + j * 8u, 256u);
    }
}

// 11. DSA Batched FC_DSA_IDX_HEADS-Head Paged Lightning Indexer Scoring (Exp 32: contiguous split ik_pages, off=0!)
kernel void dsa_indexer_score_k(
    device const float         *idx_q    [[buffer(0)]], // [FC_DSA_IDX_HEADS, 128]
    device const float         *idx_w    [[buffer(1)]], // [FC_DSA_IDX_HEADS]
    device const MistKvPagePtr *ik_pages [[buffer(2)]], // [n_pages], 256x128 f32 per page
    device float               *scores   [[buffer(3)]], // [N_kv]
    constant uint              &N_kv     [[buffer(4)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint t = tgid * 4 + simd_id;
    if (t >= N_kv) return;
    device const float *pbase = ik_pages[t >> 8].base;
    uint tok = t & 255u;
    float4 kv = *(device const float4 *)(pbase + tok * 128u + simd_lane * 4u);
    float total = 0.0f;
    float ws = rsqrt(float(FC_DSA_IDX_HEADS * 128u));
    for (uint ih = 0; ih < FC_DSA_IDX_HEADS; ih++) {
        float4 qv = *(device const float4 *)(idx_q + ih * 128 + simd_lane * 4);
        float d = max(0.0f, simd_sum(dot(qv, kv)));
        total += (idx_w[ih] * ws) * d;
    }
    if (simd_lane == 0) scores[t] = total;
}

// 11b. Multi-Token Batched FC_DSA_IDX_HEADS-Head Paged Lightning Indexer Scoring (Exp 32: contiguous split ik_pages)
// When T <= 4 (MTP verify), reads each idx_k vector ONCE from DRAM and scores all T queries
// in registers (2-4x less DRAM traffic, 100% bit-exact IEEE-754 arithmetic!).
kernel void dsa_indexer_score_batch_k(
    device const float         *idx_q    [[buffer(0)]], // [T, FC_DSA_IDX_HEADS, 128]
    device const float         *idx_w    [[buffer(1)]], // [T, FC_DSA_IDX_HEADS]
    device const MistKvPagePtr *ik_pages [[buffer(2)]], // [n_pages], 256x128 f32 per page
    device float               *scores   [[buffer(3)]], // [T, max_n_kv]
    constant uint              &base_pos [[buffer(4)]],
    constant uint              &max_n_kv [[buffer(5)]],
    constant uint              &T        [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint p = tgid.x * 4u + simd_id;
    if (p >= max_n_kv) return;
    device const float *pbase = ik_pages[p >> 8].base;
    uint tok = p & 255u;
    float4 kv = *(device const float4 *)(pbase + tok * 128u + simd_lane * 4u);
    float ws = rsqrt(float(FC_DSA_IDX_HEADS * 128u));

    if (T <= 4u) {
        for (uint ti = 0u; ti < T; ti++) {
            if (p <= base_pos + ti) {
                device const float *qt = idx_q + (ulong)ti * (FC_DSA_IDX_HEADS * 128u);
                device const float *wt = idx_w + (ulong)ti * FC_DSA_IDX_HEADS;
                float total = 0.0f;
                for (uint ih = 0; ih < FC_DSA_IDX_HEADS; ih++) {
                    float4 qv = *(device const float4 *)(qt + ih * 128u + simd_lane * 4u);
                    float d = max(0.0f, simd_sum(dot(qv, kv)));
                    total += (wt[ih] * ws) * d;
                }
                if (simd_lane == 0u) {
                    scores[(ulong)ti * max_n_kv + p] = total;
                }
            }
        }
        return;
    }

    uint ti = tgid.y;
    uint n_kv = base_pos + ti + 1u;
    if (p >= n_kv) return;
    device const float *qt = idx_q + (ulong)ti * (FC_DSA_IDX_HEADS * 128u);
    device const float *wt = idx_w + (ulong)ti * FC_DSA_IDX_HEADS;
    float total = 0.0f;
    for (uint ih = 0; ih < FC_DSA_IDX_HEADS; ih++) {
        float4 qv = *(device const float4 *)(qt + ih * 128u + simd_lane * 4u);
        float d = max(0.0f, simd_sum(dot(qv, kv)));
        total += (wt[ih] * ws) * d;
    }
    if (simd_lane == 0u) {
        scores[(ulong)ti * max_n_kv + p] = total;
    }
}

// 11b-sg. Experiment 30A + 36: Tiled 32(Q) x 64(K) x 128(D) simdgroup_float8x8 Lightning Indexer GEMM!
// Processes indexer heads in register-safe 4-head groups (collapses to 1 pass on 4-head Nano with 0% overhead!).
kernel void dsa_indexer_score_batch_sg_k(
    device const float         *idx_q    [[buffer(0)]], // [T, FC_DSA_IDX_HEADS, 128]
    device const float         *idx_w    [[buffer(1)]], // [T, FC_DSA_IDX_HEADS]
    device const MistKvPagePtr *kv_pages [[buffer(2)]],
    device float               *scores   [[buffer(3)]],
    constant uint              &T        [[buffer(4)]],
    constant uint              &base_pos [[buffer(5)]],
    constant uint              &max_n_kv [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint p0 = tgid.x * 64u;
    uint t0 = tgid.y * 32u;
    if (p0 >= max_n_kv || t0 >= T) return;

    uint t_hi = min(t0 + 31u, T - 1u);
    uint p_max_causal = base_pos + t_hi;
    if (p0 > p_max_causal) return;

    uint k_valid = min(64u, min(max_n_kv, p_max_causal + 1u) - p0);
    device const float *k_page = kv_pages[p0 >> 8].base + (ulong)(p0 & 255u) * 128u;

    uint sg_q = simd_id >> 2;
    uint sg_p = simd_id & 3u;

    threadgroup float sh_k[32][65];
    threadgroup float sh_q[32][33];

    uint q_loc = tid >> 3;
    uint q_d4  = (tid & 7u) << 2;
    uint tg_q_ld = t0 + q_loc;
    uint c  = tid & 63u;
    uint r0 = tid >> 6;
    float ws = rsqrt(float(FC_DSA_IDX_HEADS * 128u));
    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint h_base = 0u; h_base < FC_DSA_IDX_HEADS; h_base += 4u) {
        simdgroup_float8x8 acc[4][2][2];
        for (uint h = 0; h < 4u; h++) {
            acc[h][0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[h][0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[h][1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc[h][1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint d0 = 0; d0 < 128u; d0 += 32u) {
            for (uint pass = 0; pass < 2u; pass++) {
                uint vidx  = tid + pass * 256u;
                uint p_loc = vidx >> 3;
                uint d4    = (vidx & 7u) << 2;
                if (p_loc < k_valid) {
                    float4 kv = *(device const float4 *)(k_page + (ulong)p_loc * 128u + d0 + d4);
                    sh_k[d4 + 0u][p_loc] = kv.x;
                    sh_k[d4 + 1u][p_loc] = kv.y;
                    sh_k[d4 + 2u][p_loc] = kv.z;
                    sh_k[d4 + 3u][p_loc] = kv.w;
                } else {
                    sh_k[d4 + 0u][p_loc] = 0.0f;
                    sh_k[d4 + 1u][p_loc] = 0.0f;
                    sh_k[d4 + 2u][p_loc] = 0.0f;
                    sh_k[d4 + 3u][p_loc] = 0.0f;
                }
            }
            for (uint h = 0; h < 4u; h++) {
                uint hh = h_base + h;
                if (tg_q_ld < T && hh < FC_DSA_IDX_HEADS) {
                    float4 qv = *(device const float4 *)(idx_q + (ulong)tg_q_ld * (FC_DSA_IDX_HEADS * 128u) + hh * 128u + d0 + q_d4);
                    sh_q[q_loc][q_d4 + 0u] = qv.x;
                    sh_q[q_loc][q_d4 + 1u] = qv.y;
                    sh_q[q_loc][q_d4 + 2u] = qv.z;
                    sh_q[q_loc][q_d4 + 3u] = qv.w;
                } else {
                    sh_q[q_loc][q_d4 + 0u] = 0.0f;
                    sh_q[q_loc][q_d4 + 1u] = 0.0f;
                    sh_q[q_loc][q_d4 + 2u] = 0.0f;
                    sh_q[q_loc][q_d4 + 3u] = 0.0f;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (uint kk = 0; kk < 32u; kk += 8u) {
                    simdgroup_float8x8 a0, a1, b0, b1;
                    simdgroup_load(a0, &sh_q[sg_q * 16u + 0u][kk], 33u);
                    simdgroup_load(a1, &sh_q[sg_q * 16u + 8u][kk], 33u);
                    simdgroup_load(b0, &sh_k[kk][sg_p * 16u + 0u], 65u);
                    simdgroup_load(b1, &sh_k[kk][sg_p * 16u + 8u], 65u);
                    simdgroup_multiply_accumulate(acc[h][0][0], a0, b0, acc[h][0][0]);
                    simdgroup_multiply_accumulate(acc[h][0][1], a0, b1, acc[h][0][1]);
                    simdgroup_multiply_accumulate(acc[h][1][0], a1, b0, acc[h][1][0]);
                    simdgroup_multiply_accumulate(acc[h][1][1], a1, b1, acc[h][1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        if (tid < 128u) {
            uint r = tid >> 2;
            uint h = tid & 3u;
            uint hh = h_base + h;
            sh_q[r][h] = (t0 + r < T && hh < FC_DSA_IDX_HEADS)
                ? (idx_w[(ulong)(t0 + r) * FC_DSA_IDX_HEADS + hh] * ws)
                : 0.0f;
        }

        for (uint h = 0; h < 4u; h++) {
            simdgroup_store(acc[h][0][0], &sh_k[sg_q * 16u + 0u][sg_p * 16u + 0u], 65u);
            simdgroup_store(acc[h][0][1], &sh_k[sg_q * 16u + 0u][sg_p * 16u + 8u], 65u);
            simdgroup_store(acc[h][1][0], &sh_k[sg_q * 16u + 8u][sg_p * 16u + 0u], 65u);
            simdgroup_store(acc[h][1][1], &sh_k[sg_q * 16u + 8u][sg_p * 16u + 8u], 65u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint i = 0; i < 8u; i++) {
                uint r = r0 + i * 4u;
                tot[i] += sh_q[r][h] * max(0.0f, sh_k[r][c]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint pg = p0 + c;
    if (pg < max_n_kv) {
        for (uint i = 0; i < 8u; i++) {
            uint r = r0 + i * 4u;
            uint tg_q = t0 + r;
            if (tg_q < T && pg <= base_pos + tg_q) {
                scores[(ulong)tg_q * max_n_kv + pg] = tot[i];
            }
        }
    }
}

// 11b-h4. Fast 12.0 KiB (2 TGs/core, d0+=16, HW transpose) Lightning Indexer GEMM for FC_DSA_IDX_HEADS == 4.
// Cuts threadgroup barriers in half (16 vs 32) and replaces scalar K-transpose with coalesced float4 + HW transpose.
// 100% bit-exact with dsa_indexer_score_batch_sg_k!
kernel void dsa_indexer_score_batch_sg_h4_k(
    device const float         *idx_q    [[buffer(0)]], // [T, 4, 128]
    device const float         *idx_w    [[buffer(1)]], // [T, 4]
    device const MistKvPagePtr *kv_pages [[buffer(2)]],
    device float               *scores   [[buffer(3)]],
    constant uint              &T        [[buffer(4)]],
    constant uint              &base_pos [[buffer(5)]],
    constant uint              &max_n_kv [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint p0 = tgid.x * 64u;
    uint t0 = tgid.y * 32u;
    if (p0 >= max_n_kv || t0 >= T) return;

    uint t_hi = min(t0 + 31u, T - 1u);
    uint p_max_causal = base_pos + t_hi;
    if (p0 > p_max_causal) return;

    uint k_valid = min(64u, min(max_n_kv, p_max_causal + 1u) - p0);
    device const float *k_page = kv_pages[p0 >> 8].base + (ulong)(p0 & 255u) * 128u;

    uint sg_q = simd_id >> 2;
    uint sg_p = simd_id & 3u;

    threadgroup float sh_k[64][16];    // 4.0 KiB
    threadgroup float sh_q[4][32][16]; // 8.0 KiB -> 12.0 KiB total (2 TGs/core!)

    uint r_ld  = tid >> 2;             // 0..63
    uint c4    = (tid & 3u) << 2;      // 0, 4, 8, 12
    uint h_ld  = tid >> 7;             // 0..1
    uint q_loc = (tid >> 2) & 31u;     // 0..31
    uint tg_q_ld = t0 + q_loc;
    uint c  = tid & 63u;
    uint r0 = tid >> 6;
    float ws = rsqrt(512.0f);

    simdgroup_float8x8 acc[4][2][2];
    #pragma unroll
    for (uint h = 0u; h < 4u; h++) {
        acc[h][0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[h][0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[h][1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[h][1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    for (uint d0 = 0u; d0 < 128u; d0 += 16u) {
        *(threadgroup float4 *)(&sh_k[r_ld][c4]) = (r_ld < k_valid)
            ? *(device const float4 *)(k_page + (ulong)r_ld * 128u + d0 + c4)
            : float4(0.0f);
        *(threadgroup float4 *)(&sh_q[h_ld][q_loc][c4]) = (tg_q_ld < T)
            ? *(device const float4 *)(idx_q + (ulong)tg_q_ld * 512u + h_ld * 128u + d0 + c4)
            : float4(0.0f);
        *(threadgroup float4 *)(&sh_q[h_ld + 2u][q_loc][c4]) = (tg_q_ld < T)
            ? *(device const float4 *)(idx_q + (ulong)tg_q_ld * 512u + (h_ld + 2u) * 128u + d0 + c4)
            : float4(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 b0, b1;
            simdgroup_load(b0, &sh_k[sg_p * 16u + 0u][kk], 16u, ulong2(0, 0), true);
            simdgroup_load(b1, &sh_k[sg_p * 16u + 8u][kk], 16u, ulong2(0, 0), true);
            #pragma unroll
            for (uint h = 0u; h < 4u; h++) {
                simdgroup_float8x8 a0, a1;
                simdgroup_load(a0, &sh_q[h][sg_q * 16u + 0u][kk], 16u);
                simdgroup_load(a1, &sh_q[h][sg_q * 16u + 8u][kk], 16u);
                simdgroup_multiply_accumulate(acc[h][0][0], a0, b0, acc[h][0][0]);
                simdgroup_multiply_accumulate(acc[h][0][1], a0, b1, acc[h][0][1]);
                simdgroup_multiply_accumulate(acc[h][1][0], a1, b0, acc[h][1][0]);
                simdgroup_multiply_accumulate(acc[h][1][1], a1, b1, acc[h][1][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float *sc_w = &sh_k[0][0];
    if (tid < 128u) {
        uint r = tid >> 2;
        uint h = tid & 3u;
        sc_w[r * 4u + h] = (t0 + r < T) ? (idx_w[(ulong)(t0 + r) * 4u + h] * ws) : 0.0f;
    }

    float tot[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    threadgroup float *sc = &sh_q[0][0][0]; // 2048 floats = 32x64
    for (uint h = 0u; h < 4u; h++) {
        simdgroup_store(acc[h][0][0], sc + (sg_q * 16u + 0u) * 64u + sg_p * 16u + 0u, 64u);
        simdgroup_store(acc[h][0][1], sc + (sg_q * 16u + 0u) * 64u + sg_p * 16u + 8u, 64u);
        simdgroup_store(acc[h][1][0], sc + (sg_q * 16u + 8u) * 64u + sg_p * 16u + 0u, 64u);
        simdgroup_store(acc[h][1][1], sc + (sg_q * 16u + 8u) * 64u + sg_p * 16u + 8u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 8u; i++) {
            uint r = r0 + i * 4u;
            tot[i] += sc_w[r * 4u + h] * max(0.0f, sc[r * 64u + c]);
        }
        if (h < 3u) threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint pg = p0 + c;
    if (pg < max_n_kv) {
        for (uint i = 0u; i < 8u; i++) {
            uint r = r0 + i * 4u;
            uint tg_q = t0 + r;
            if (tg_q < T && pg <= base_pos + tg_q) {
                scores[(ulong)tg_q * max_n_kv + pg] = tot[i];
            }
        }
    }
}

// 11c. 100% Deterministic, Zero-Atomic, Tie-Safe 3-Pass On-GPU Metal Radix Top-K (ZERO CPU sync!)
// Produces strictly ascending `sel_idx[0] < sel_idx[1] < ... < sel_idx[K-1]` with lowest-index tie-breaking.
inline uint f32_to_ordered_u32(float f) {
    if (f == 0.0f) f = 0.0f; // normalize -0.0f -> +0.0f for deterministic tie comparison
    uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

kernel void dsa_topk_clear_k(
    device uint *scratch [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    for (uint i = tid; i < 5136u; i += 256u) {
        scratch[i] = 0u;
    }
}

kernel void dsa_topk_hist_hi_k(
    device const float *scores  [[buffer(0)]],
    device atomic_uint *scratch [[buffer(1)]],
    constant uint      &N       [[buffer(2)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint n_tg      [[threadgroups_per_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint lhist[2048];
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = n_tg * 256u;
    uint zero_cnt = 0u;
    for (uint i = tgid * 256u + tid; i < N; i += stride) {
        uint key = f32_to_ordered_u32(scores[i]);
        if (key == 0x80000000u) {
            zero_cnt++;
        } else {
            atomic_fetch_add_explicit(&lhist[key >> 21], 1u, memory_order_relaxed);
        }
    }
    zero_cnt = simd_sum(zero_cnt);
    if (simd_lane == 0u && zero_cnt != 0u) {
        atomic_fetch_add_explicit(&lhist[0x80000000u >> 21], zero_cnt, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 2048u; i += 256u) {
        uint c = atomic_load_explicit(&lhist[i], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&scratch[i], c, memory_order_relaxed);
        }
    }
}

kernel void dsa_topk_find_hi_k(
    device uint   *scratch [[buffer(0)]],
    constant uint &K       [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint acc = 0u;
    uint b_hi = 0u;
    for (int b = 2047; b >= 0; b--) {
        uint c = scratch[b];
        if (acc + c >= K) {
            b_hi = (uint)b;
            break;
        }
        acc += c;
    }
    scratch[5120] = b_hi;
    scratch[5121] = K - acc;
}

kernel void dsa_topk_hist_mid_k(
    device const float *scores  [[buffer(0)]],
    device atomic_uint *scratch [[buffer(1)]],
    constant uint      &N       [[buffer(2)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_tg     [[threadgroups_per_grid]],
    uint tid      [[thread_index_in_threadgroup]]
) {
    uint b_hi = atomic_load_explicit(&scratch[5120], memory_order_relaxed);
    threadgroup atomic_uint lhist[2048];
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = n_tg * 256u;
    for (uint i = tgid * 256u + tid; i < N; i += stride) {
        uint key = f32_to_ordered_u32(scores[i]);
        if ((key >> 21) == b_hi) {
            atomic_fetch_add_explicit(&lhist[(key >> 10) & 0x7FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 2048u; i += 256u) {
        uint c = atomic_load_explicit(&lhist[i], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&scratch[2048u + i], c, memory_order_relaxed);
        }
    }
}

kernel void dsa_topk_find_mid_k(
    device uint *scratch [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint b_hi = scratch[5120];
    uint rem_hi = scratch[5121];
    uint acc = 0u;
    uint b_mid = 0u;
    uint c_mid = 0u;
    for (int b = 2047; b >= 0; b--) {
        uint c = scratch[2048u + (uint)b];
        if (acc + c >= rem_hi) {
            b_mid = (uint)b;
            c_mid = c;
            break;
        }
        acc += c;
    }
    uint prefix22 = (b_hi << 11) | b_mid;
    uint rem_mid = rem_hi - acc;
    scratch[5122] = prefix22;
    scratch[5123] = rem_mid;
    scratch[5124] = (c_mid > rem_mid) ? 1u : 0u;
    scratch[5125] = (prefix22 << 10);
    scratch[5126] = 0xFFFFFFFFu;
}

kernel void dsa_topk_hist_lo_k(
    device const float *scores  [[buffer(0)]],
    device atomic_uint *scratch [[buffer(1)]],
    constant uint      &N       [[buffer(2)]],
    uint tgid     [[threadgroup_position_in_grid]],
    uint n_tg     [[threadgroups_per_grid]],
    uint tid      [[thread_index_in_threadgroup]]
) {
    if (atomic_load_explicit(&scratch[5124], memory_order_relaxed) == 0u) return;
    uint prefix22 = atomic_load_explicit(&scratch[5122], memory_order_relaxed);
    threadgroup atomic_uint lhist[1024];
    for (uint i = tid; i < 1024u; i += 256u) {
        atomic_store_explicit(&lhist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint stride = n_tg * 256u;
    for (uint i = tgid * 256u + tid; i < N; i += stride) {
        uint key = f32_to_ordered_u32(scores[i]);
        if ((key >> 10) == prefix22) {
            atomic_fetch_add_explicit(&lhist[key & 0x3FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < 1024u; i += 256u) {
        uint c = atomic_load_explicit(&lhist[i], memory_order_relaxed);
        if (c != 0u) {
            atomic_fetch_add_explicit(&scratch[4096u + i], c, memory_order_relaxed);
        }
    }
}

kernel void dsa_topk_find_lo_k(
    device uint *scratch [[buffer(0)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u || scratch[5124] == 0u) return;
    uint prefix22 = scratch[5122];
    uint rem_mid = scratch[5123];
    uint acc = 0u;
    uint b_lo = 0u;
    for (int b = 1023; b >= 0; b--) {
        uint c = scratch[4096u + (uint)b];
        if (acc + c >= rem_mid) {
            b_lo = (uint)b;
            break;
        }
        acc += c;
    }
    scratch[5125] = (prefix22 << 10) | b_lo;
    scratch[5126] = rem_mid - acc;
}

kernel void dsa_topk_count_tg_k(
    device const float *scores  [[buffer(0)]],
    device uint        *scratch [[buffer(1)]],
    constant uint      &N       [[buffer(2)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint n_tg      [[threadgroups_per_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint thresh_key = scratch[5125];
    uint slice = (N + n_tg - 1u) / n_tg;
    uint start = min(tgid * slice, N);
    uint end   = min(start + slice, N);

    uint c_gt = 0u;
    uint c_eq = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        uint key = f32_to_ordered_u32(scores[i]);
        c_gt += (key > thresh_key) ? 1u : 0u;
        c_eq += (key == thresh_key) ? 1u : 0u;
    }
    c_gt = simd_sum(c_gt);
    c_eq = simd_sum(c_eq);
    threadgroup uint sg_gt[8];
    threadgroup uint sg_eq[8];
    if (simd_lane == 0u) {
        sg_gt[simd_id] = c_gt;
        sg_eq[simd_id] = c_eq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        uint tot_gt = 0u;
        uint tot_eq = 0u;
        for (uint s = 0u; s < 8u; s++) {
            tot_gt += sg_gt[s];
            tot_eq += sg_eq[s];
        }
        scratch[5136u + tgid] = tot_gt;
        scratch[5392u + tgid] = tot_eq;
    }
}

kernel void dsa_topk_scan_tg_k(
    device uint   *scratch [[buffer(0)]],
    constant uint &n_tg    [[buffer(1)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint rem_eq = scratch[5126];
    uint out_acc = 0u;
    for (uint t = 0u; t < n_tg; t++) {
        uint gt_c = scratch[5136u + t];
        uint eq_c = scratch[5392u + t];
        uint take_eq = min(eq_c, rem_eq);
        scratch[5648u + t] = out_acc;
        scratch[5904u + t] = take_eq;
        out_acc += gt_c + take_eq;
        rem_eq -= take_eq;
    }
}

kernel void dsa_topk_gather_k(
    device const float *scores  [[buffer(0)]],
    device const uint  *scratch [[buffer(1)]],
    device uint        *sel_idx [[buffer(2)]],
    constant uint      &N       [[buffer(3)]],
    constant uint      &K       [[buffer(4)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint n_tg      [[threadgroups_per_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint thresh_key  = scratch[5125];
    uint out_running = scratch[5648u + tgid];
    uint eq_quota    = scratch[5904u + tgid];
    uint eq_running  = 0u;

    uint slice = (N + n_tg - 1u) / n_tg;
    uint start = min(tgid * slice, N);
    uint end   = min(start + slice, N);

    threadgroup uint sg_eq[8];
    threadgroup uint sg_tk[8];

    for (uint base = start; base < end; base += 256u) {
        uint idx = base + tid;
        uint is_gt = 0u;
        uint is_eq = 0u;
        if (idx < end) {
            uint key = f32_to_ordered_u32(scores[idx]);
            is_gt = (key > thresh_key) ? 1u : 0u;
            is_eq = (key == thresh_key) ? 1u : 0u;
        }
        uint eq_lane_pre = simd_prefix_exclusive_sum(is_eq);
        if (simd_lane == 31u) {
            sg_eq[simd_id] = eq_lane_pre + is_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint eq_sg_off = 0u;
        uint blk_eq = 0u;
        for (uint s = 0u; s < 8u; s++) {
            if (s < simd_id) eq_sg_off += sg_eq[s];
            blk_eq += sg_eq[s];
        }

        uint eq_rank = eq_running + eq_sg_off + eq_lane_pre;
        uint take_u = ((is_gt != 0u) || ((is_eq != 0u) && (eq_rank < eq_quota))) ? 1u : 0u;
        uint tk_lane_pre = simd_prefix_exclusive_sum(take_u);
        if (simd_lane == 31u) {
            sg_tk[simd_id] = tk_lane_pre + take_u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tk_sg_off = 0u;
        uint blk_tk = 0u;
        for (uint s = 0u; s < 8u; s++) {
            if (s < simd_id) tk_sg_off += sg_tk[s];
            blk_tk += sg_tk[s];
        }

        if (take_u != 0u) {
            uint pos = out_running + tk_sg_off + tk_lane_pre;
            if (pos < K) {
                sel_idx[pos] = idx;
            }
        }
        eq_running += blk_eq;
        out_running += blk_tk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 11d. Single-Launch 32-Core Batched On-GPU Deterministic 3-Pass Radix Top-K
// Grid: (T, 1, 1) — 1 threadgroup (256 threads) per token, saturating all 32 GPU cores!
// Produces strictly ascending `sel_idx[0] < ... < sel_idx[K-1]` bit-identical to `dsa_topk_gather_k`.
kernel void dsa_topk_batch_tg_k(
    device const float *scores   [[buffer(0)]],
    device uint        *sel_idx  [[buffer(1)]],
    constant uint      &base_pos [[buffer(2)]],
    constant uint      &stride   [[buffer(3)]],
    constant uint      &K        [[buffer(4)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint N = base_pos + tgid + 1u;
    if (N <= K) return;

    device const float *row = scores + (size_t)tgid * (size_t)stride;
    device uint *out_row = sel_idx + (size_t)tgid * (size_t)K;

    threadgroup atomic_uint hist[2048];
    threadgroup uint blk_sum[8];
    threadgroup uint meta[8]; // 0:b_hi, 1:rem_hi, 2:prefix22, 3:rem_mid, 4:thresh_key, 5:rem_lo, 6:need_lo
    threadgroup uint sg_eq[8];
    threadgroup uint sg_tk[8];

    // --- Pass 1: Top 11 bits (key >> 21), coalescing ReLU 0.0f bucket per simdgroup ---
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint zero_cnt = 0u;
    for (uint i = tid; i < N; i += 256u) {
        uint key = f32_to_ordered_u32(row[i]);
        if (key == 0x80000000u) {
            zero_cnt++;
        } else {
            atomic_fetch_add_explicit(&hist[key >> 21], 1u, memory_order_relaxed);
        }
    }
    zero_cnt = simd_sum(zero_cnt);
    if (simd_lane == 0u && zero_cnt != 0u) {
        atomic_fetch_add_explicit(&hist[0x80000000u >> 21], zero_cnt, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8u) {
        uint s = 0u;
        uint base = tid * 256u;
        for (uint j = 0u; j < 256u; j++) {
            s += atomic_load_explicit(&hist[base + j], memory_order_relaxed);
        }
        blk_sum[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        int blk = 7;
        for (; blk >= 0; blk--) {
            if (acc + blk_sum[blk] >= K) break;
            acc += blk_sum[blk];
        }
        if (blk < 0) blk = 0;
        uint b_hi = 0u;
        for (int b = (blk + 1) * 256 - 1; b >= blk * 256; b--) {
            uint c = atomic_load_explicit(&hist[(uint)b], memory_order_relaxed);
            if (acc + c >= K) {
                b_hi = (uint)b;
                break;
            }
            acc += c;
        }
        meta[0] = b_hi;
        meta[1] = K - acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint b_hi = meta[0];
    uint rem_hi = meta[1];

    // --- Pass 2: Middle 11 bits ((key >> 10) & 0x7FF) for (key >> 21) == b_hi ---
    for (uint i = tid; i < 2048u; i += 256u) {
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < N; i += 256u) {
        uint key = f32_to_ordered_u32(row[i]);
        if ((key >> 21) == b_hi) {
            atomic_fetch_add_explicit(&hist[(key >> 10) & 0x7FFu], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 8u) {
        uint s = 0u;
        uint base = tid * 256u;
        for (uint j = 0u; j < 256u; j++) {
            s += atomic_load_explicit(&hist[base + j], memory_order_relaxed);
        }
        blk_sum[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint acc = 0u;
        int blk = 7;
        for (; blk >= 0; blk--) {
            if (acc + blk_sum[blk] >= rem_hi) break;
            acc += blk_sum[blk];
        }
        if (blk < 0) blk = 0;
        uint b_mid = 0u;
        uint c_mid = 0u;
        for (int b = (blk + 1) * 256 - 1; b >= blk * 256; b--) {
            uint c = atomic_load_explicit(&hist[(uint)b], memory_order_relaxed);
            if (acc + c >= rem_hi) {
                b_mid = (uint)b;
                c_mid = c;
                break;
            }
            acc += c;
        }
        uint prefix22 = (b_hi << 11) | b_mid;
        uint rem_mid = rem_hi - acc;
        meta[2] = prefix22;
        meta[3] = rem_mid;
        meta[6] = (c_mid > rem_mid) ? 1u : 0u;
        meta[4] = (prefix22 << 10);
        meta[5] = 0xFFFFFFFFu;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint prefix22 = meta[2];
    uint rem_mid = meta[3];
    uint need_lo = meta[6];

    // --- Pass 3 (only if boundary bucket has > rem_mid items): Low 10 bits ---
    if (need_lo != 0u) {
        for (uint i = tid; i < 1024u; i += 256u) {
            atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint i = tid; i < N; i += 256u) {
            uint key = f32_to_ordered_u32(row[i]);
            if ((key >> 10) == prefix22) {
                atomic_fetch_add_explicit(&hist[key & 0x3FFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 4u) {
            uint s = 0u;
            uint base = tid * 256u;
            for (uint j = 0u; j < 256u; j++) {
                s += atomic_load_explicit(&hist[base + j], memory_order_relaxed);
            }
            blk_sum[tid] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint acc = 0u;
            int blk = 3;
            for (; blk >= 0; blk--) {
                if (acc + blk_sum[blk] >= rem_mid) break;
                acc += blk_sum[blk];
            }
            if (blk < 0) blk = 0;
            uint b_lo = 0u;
            for (int b = (blk + 1) * 256 - 1; b >= blk * 256; b--) {
                uint c = atomic_load_explicit(&hist[(uint)b], memory_order_relaxed);
                if (acc + c >= rem_mid) {
                    b_lo = (uint)b;
                    break;
                }
                acc += c;
            }
            meta[4] = (prefix22 << 10) | b_lo;
            meta[5] = rem_mid - acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // --- Pass 4: Zero-atomic deterministic ascending gather into out_row[0..K) ---
    uint thresh_key = meta[4];
    uint eq_quota   = meta[5];
    uint out_running = 0u;
    uint eq_running  = 0u;

    for (uint base = 0u; base < N; base += 256u) {
        uint idx = base + tid;
        uint is_gt = 0u;
        uint is_eq = 0u;
        if (idx < N) {
            uint key = f32_to_ordered_u32(row[idx]);
            is_gt = (key > thresh_key) ? 1u : 0u;
            is_eq = (key == thresh_key) ? 1u : 0u;
        }
        uint eq_lane_pre = simd_prefix_exclusive_sum(is_eq);
        if (simd_lane == 31u) {
            sg_eq[simd_id] = eq_lane_pre + is_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint eq_sg_off = 0u;
        uint blk_eq = 0u;
        for (uint s = 0u; s < 8u; s++) {
            if (s < simd_id) eq_sg_off += sg_eq[s];
            blk_eq += sg_eq[s];
        }

        uint eq_rank = eq_running + eq_sg_off + eq_lane_pre;
        uint take_u = ((is_gt != 0u) || ((is_eq != 0u) && (eq_rank < eq_quota))) ? 1u : 0u;
        uint tk_lane_pre = simd_prefix_exclusive_sum(take_u);
        if (simd_lane == 31u) {
            sg_tk[simd_id] = tk_lane_pre + take_u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint tk_sg_off = 0u;
        uint blk_tk = 0u;
        for (uint s = 0u; s < 8u; s++) {
            if (s < simd_id) tk_sg_off += sg_tk[s];
            blk_tk += sg_tk[s];
        }

        if (take_u != 0u) {
            uint pos = out_running + tk_sg_off + tk_lane_pre;
            if (pos < K) {
                out_row[pos] = idx;
            }
        }
        eq_running += blk_eq;
        out_running += blk_tk;
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Helper: dot product of 32 MXFP4 nibbles (loaded via single 128-bit uint4!) with 32 floats (8 x float4).
inline float mxfp4_block32_dot(uint4 w16, device const float *xb) {
    float sum = 0.0f;
    uint words[4] = { w16.x, w16.y, w16.z, w16.w };
    for (uint i = 0; i < 4; i++) {
        uint w = words[i];
        float4 x0 = *(device const float4 *)(xb + i * 8);
        float4 x1 = *(device const float4 *)(xb + i * 8 + 4);
        float4 v0 = float4(
            E2M1_LUT[w & 0xFu],
            E2M1_LUT[(w >> 4) & 0xFu],
            E2M1_LUT[(w >> 8) & 0xFu],
            E2M1_LUT[(w >> 12) & 0xFu]
        );
        float4 v1 = float4(
            E2M1_LUT[(w >> 16) & 0xFu],
            E2M1_LUT[(w >> 20) & 0xFu],
            E2M1_LUT[(w >> 24) & 0xFu],
            E2M1_LUT[(w >> 28) & 0xFu]
        );
        sum += dot(v0, x0) + dot(v1, x1);
    }
    return sum;
}

// Helper: dot product of TWO MXFP4 blocks (rows r0 & r1) against the SAME 32 floats (loads x ONCE!).
inline void mxfp4_block32_dot2(uint4 w0, uint4 w1, device const float *xb, thread float &s0, thread float &s1) {
    uint a[4] = { w0.x, w0.y, w0.z, w0.w };
    uint b[4] = { w1.x, w1.y, w1.z, w1.w };
    float r0 = 0.0f, r1 = 0.0f;
    for (uint i = 0; i < 4; i++) {
        float4 x0 = *(device const float4 *)(xb + i * 8);
        float4 x1 = *(device const float4 *)(xb + i * 8 + 4);
        uint wa = a[i];
        float4 va0 = float4(E2M1_LUT[wa & 0xFu], E2M1_LUT[(wa >> 4) & 0xFu],
                            E2M1_LUT[(wa >> 8) & 0xFu], E2M1_LUT[(wa >> 12) & 0xFu]);
        float4 va1 = float4(E2M1_LUT[(wa >> 16) & 0xFu], E2M1_LUT[(wa >> 20) & 0xFu],
                            E2M1_LUT[(wa >> 24) & 0xFu], E2M1_LUT[(wa >> 28) & 0xFu]);
        r0 += dot(va0, x0) + dot(va1, x1);

        uint wb = b[i];
        float4 vb0 = float4(E2M1_LUT[wb & 0xFu], E2M1_LUT[(wb >> 4) & 0xFu],
                            E2M1_LUT[(wb >> 8) & 0xFu], E2M1_LUT[(wb >> 12) & 0xFu]);
        float4 vb1 = float4(E2M1_LUT[(wb >> 16) & 0xFu], E2M1_LUT[(wb >> 20) & 0xFu],
                            E2M1_LUT[(wb >> 24) & 0xFu], E2M1_LUT[(wb >> 28) & 0xFu]);
        r1 += dot(vb0, x0) + dot(vb1, x1);
    }
    s0 = r0;
    s1 = r1;
}

// 12. High-Bandwidth Native MXFP4 GEMV (4-lanes/block zero-idle-lane + branchless strict-IEEE-754 E2M1!)
// 2 rows/simdgroup (8 rows/TG), bit-exact with all gather/verify/batch/Pezzulli MXFP4 kernels.
kernel void mxfp4_gemv_k(
    device const uchar *W   [[buffer(0)]],
    device const uchar *S   [[buffer(1)]],
    device const float *x   [[buffer(2)]],
    device float       *out [[buffer(3)]],
    constant uint      &M   [[buffer(4)]],
    constant uint      &K   [[buffer(5)]],
    constant uint      &w_off [[buffer(6)]],
    constant uint      &s_off [[buffer(7)]],
    constant float     &relu_limit [[buffer(8)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgid * 8u + simd_id * 2u;
    if (r0 >= M) return;
    uint r1 = r0 + 1u;
    bool has_r1 = FC_EVEN_M ? true : (r1 < M);
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;
    device const uchar *wr0 = W + w_off + (ulong)r0 * row_wb;
    device const uchar *sr0 = S + s_off + (ulong)r0 * n_blocks;
    device const uchar *wr1 = has_r1 ? (wr0 + row_wb) : wr0;
    device const uchar *sr1 = has_r1 ? (sr0 + n_blocks) : sr0;

    uint ib0 = simd_lane >> 2;
    uint iq  = simd_lane & 3u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint ib = ib0; ib < n_blocks; ib += 8u) {
        uint x_off = ib * 32u + iq * 8u;
        float4 x0 = *(device const float4 *)(x + x_off);
        float4 x1 = *(device const float4 *)(x + x_off + 4u);
        uint w_off_b = ib * 16u + iq * 4u;
        uint p0 = *(device const uint *)(wr0 + w_off_b);
        acc0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, x0, x1), sr0[ib]);
        if (has_r1) {
            uint p1 = *(device const uint *)(wr1 + w_off_b);
            acc1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, x0, x1), sr1[ib]);
        }
    }
    acc0 = simd_sum(acc0);
    if (has_r1) acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        if (FC_HAS_RELU) {
            acc0 = clamped_relu2_f(acc0, relu_limit);
            if (has_r1) acc1 = clamped_relu2_f(acc1, relu_limit);
        }
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

// 12b. Single-Launch Indirect Pointer-Table MXFP4 Gather GEMV (4-lanes/block, 4 rows/SG = 16 rows/TG!).
// Eliminates 25% idle SIMD lanes on K=768 (24 blocks) and constant-LUT stalls while staying bit-exact.
// Grid: ((M + 15) / 16, n_active, 1), TG: (128, 1, 1).
// Uses FC_HAS_RELU (index 2) and FC_USE_SEL (index 3, meaning shared_x = true for w1, false for w2).
struct MistExpertGatherEntry {
    device const uchar *w;
    device const uchar *s;
    uint slot;
    uint _pad;
};

kernel void mxfp4_gather_gemv_k(
    constant MistExpertGatherEntry *entries [[buffer(0)]],
    device const float *x                   [[buffer(1)]],
    device float       *out                 [[buffer(2)]],
    constant uint      &M                   [[buffer(3)]],
    constant uint      &K                   [[buffer(4)]],
    constant float     &relu_limit          [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgid.x * 16u + simd_id * 4u;
    if (r0 >= M) return;
    bool has_r1 = (r0 + 1u < M);
    bool has_r2 = (r0 + 2u < M);
    bool has_r3 = (r0 + 3u < M);
    MistExpertGatherEntry ent = entries[tgid.y];
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;
    device const uchar *wr0 = ent.w + (ulong)r0 * row_wb;
    device const uchar *sr0 = ent.s + (ulong)r0 * n_blocks;
    device const float *x_in = FC_USE_SEL ? x : (x + (ulong)ent.slot * K);
    device float *out_dst = out + (ulong)ent.slot * M;

    uint ib0 = simd_lane >> 2;
    uint iq  = simd_lane & 3u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (has_r3) {
        for (uint ib = ib0; ib < n_blocks; ib += 8u) {
            uint x_off = ib * 32u + iq * 8u;
            float4 x0 = *(device const float4 *)(x_in + x_off);
            float4 x1 = *(device const float4 *)(x_in + x_off + 4u);
            uint w_off = ib * 16u + iq * 4u;
            uint p0 = *(device const uint *)(wr0 + w_off);
            uint p1 = *(device const uint *)(wr0 + row_wb + w_off);
            uint p2 = *(device const uint *)(wr0 + 2u * row_wb + w_off);
            uint p3 = *(device const uint *)(wr0 + 3u * row_wb + w_off);
            acc0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, x0, x1), sr0[ib]);
            acc1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, x0, x1), sr0[n_blocks + ib]);
            acc2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p2, x0, x1), sr0[2u * n_blocks + ib]);
            acc3 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p3, x0, x1), sr0[3u * n_blocks + ib]);
        }
    } else {
        for (uint ib = ib0; ib < n_blocks; ib += 8u) {
            uint x_off = ib * 32u + iq * 8u;
            float4 x0 = *(device const float4 *)(x_in + x_off);
            float4 x1 = *(device const float4 *)(x_in + x_off + 4u);
            uint w_off = ib * 16u + iq * 4u;
            uint p0 = *(device const uint *)(wr0 + w_off);
            acc0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, x0, x1), sr0[ib]);
            if (has_r1) {
                uint p1 = *(device const uint *)(wr0 + row_wb + w_off);
                acc1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, x0, x1), sr0[n_blocks + ib]);
            }
            if (has_r2) {
                uint p2 = *(device const uint *)(wr0 + 2u * row_wb + w_off);
                acc2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p2, x0, x1), sr0[2u * n_blocks + ib]);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (has_r1) acc1 = simd_sum(acc1);
    if (has_r2) acc2 = simd_sum(acc2);
    if (has_r3) acc3 = simd_sum(acc3);
    if (simd_lane == 0u) {
        if (FC_HAS_RELU) {
            acc0 = clamped_relu2_f(acc0, relu_limit);
            if (has_r1) acc1 = clamped_relu2_f(acc1, relu_limit);
            if (has_r2) acc2 = clamped_relu2_f(acc2, relu_limit);
            if (has_r3) acc3 = clamped_relu2_f(acc3, relu_limit);
        }
        out_dst[r0] = acc0;
        if (has_r1) out_dst[r0 + 1u] = acc1;
        if (has_r2) out_dst[r0 + 2u] = acc2;
        if (has_r3) out_dst[r0 + 3u] = acc3;
    }
}

// 12c. Parallel 128-Thread SIMD On-GPU MoE Router Top-K (NORMALIZED_SIGMOID + router_biases + routed_scale).
// Grid: (T, 1, 1) — 1 threadgroup of 128 threads per token (zero atomics, exact lowest-index tie-breaking!).
kernel void moe_router_topk_k(
    device const float *rlogits   [[buffer(0)]], // [T, ne]
    device const float *biases    [[buffer(1)]], // [ne]
    device uint        *top_ids   [[buffer(2)]], // [T, topk]
    device float       *top_wts   [[buffer(3)]], // [T, topk]
    constant uint      &ne        [[buffer(4)]],
    constant uint      &topk      [[buffer(5)]],
    constant float     &scale     [[buffer(6)]],
    constant uint      &flags     [[buffer(7)]], // bit0: bias_on_logits, bit1: renorm
    uint tgid      [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device const float *row_logits = rlogits + (ulong)tgid * ne;
    device uint        *row_ids    = top_ids + (ulong)tgid * topk;
    device float       *row_wts    = top_wts + (ulong)tgid * topk;
    bool bias_on_logits = (flags & 1u) != 0u;
    bool renorm = (flags & 2u) != 0u;

    // Fast register-resident path for ne <= 512 (covers Nano-95B & Flash-422B: 512 experts = 4/thread)
    if (ne <= 512u) {
        float prob[4], sel[4];
        uint  idx[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; j++) {
            uint e = tid * 4u + j;
            idx[j] = e;
            if (e < ne) {
                float logit = row_logits[e];
                float p = sigmoid_f(logit);
                prob[j] = p;
                sel[j]  = (bias_on_logits ? logit : p) + biases[e];
            } else {
                prob[j] = 0.0f;
                sel[j]  = -INFINITY;
            }
        }
        threadgroup float sg_max_v[4];
        threadgroup uint  sg_max_i[4];
        threadgroup float sg_max_p[4];
        threadgroup uint  win_i[32];
        threadgroup float win_p[32];

        for (uint k = 0u; k < topk; k++) {
            float bv = sel[0]; uint bi = idx[0]; float bp = prob[0];
            #pragma unroll
            for (uint j = 1u; j < 4u; j++) {
                if (sel[j] > bv) { bv = sel[j]; bi = idx[j]; bp = prob[j]; }
            }
            float smax = simd_max(bv);
            simd_vote::vote_t eq = (simd_vote::vote_t)simd_ballot(bv == smax);
            uint wlane = ctz(uint(eq));
            uint wi = simd_broadcast(bi, wlane);
            float wp = simd_broadcast(bp, wlane);
            if (simd_lane == 0u) {
                sg_max_v[simd_id] = smax;
                sg_max_i[simd_id] = wi;
                sg_max_p[simd_id] = wp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float gv = sg_max_v[0]; uint gi = sg_max_i[0]; float gp = sg_max_p[0];
                for (uint s = 1u; s < 4u; s++) {
                    if (sg_max_v[s] > gv || (sg_max_v[s] == gv && sg_max_i[s] < gi)) {
                        gv = sg_max_v[s]; gi = sg_max_i[s]; gp = sg_max_p[s];
                    }
                }
                win_i[k] = gi;
                win_p[k] = gp;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint picked = win_i[k];
            #pragma unroll
            for (uint j = 0u; j < 4u; j++) {
                if (idx[j] == picked) sel[j] = -INFINITY;
            }
        }
        if (tid == 0u) {
            float sum = 0.0f;
            for (uint k = 0u; k < topk; k++) sum += win_p[k];
            float denom = max(sum, 6.1035156e-5f);
            for (uint k = 0u; k < topk; k++) {
                row_ids[k] = win_i[k];
                row_wts[k] = renorm ? ((win_p[k] / denom) * scale) : (win_p[k] * scale);
            }
        }
        return;
    }

    // Generic fallback for hypothetical ne > 512
    if (tid == 0u) {
        uint ids[32];
        float sels[32];
        float probs[32];
        for (uint k = 0u; k < topk; k++) {
            ids[k] = 0u; sels[k] = -INFINITY; probs[k] = 0.0f;
        }
        for (uint eid = 0u; eid < ne; eid++) {
            float logit = row_logits[eid];
            float prob = sigmoid_f(logit);
            float sel = (bias_on_logits ? logit : prob) + biases[eid];
            if (sel > sels[topk - 1u]) {
                uint pos = topk - 1u;
                while (pos > 0u && sel > sels[pos - 1u]) {
                    sels[pos] = sels[pos - 1u];
                    ids[pos] = ids[pos - 1u];
                    probs[pos] = probs[pos - 1u];
                    pos--;
                }
                sels[pos] = sel; ids[pos] = eid; probs[pos] = prob;
            }
        }
        float sum = 0.0f;
        for (uint k = 0u; k < topk; k++) sum += probs[k];
        float denom = max(sum, 6.1035156e-5f);
        for (uint k = 0u; k < topk; k++) {
            row_ids[k] = ids[k];
            row_wts[k] = renorm ? ((probs[k] / denom) * scale) : (probs[k] * scale);
        }
    }
}

// 12d. Zero-CPU-Sync Indexed GPU Gather MXFP4 GEMV (4-lanes/block, 4 rows/SG = 16 rows/TG!).
struct MistExpertFullPtr {
    device const uchar *w1_w;
    device const uchar *w1_s;
    device const uchar *w2_w;
    device const uchar *w2_s;
};

kernel void mxfp4_gather_indexed_gemv_k(
    device const MistExpertFullPtr *table   [[buffer(0)]], // [ne]
    device const uint              *top_ids [[buffer(1)]], // [topk]
    device const float             *x       [[buffer(2)]],
    device float                   *out     [[buffer(3)]],
    constant uint                  &M       [[buffer(4)]],
    constant uint                  &K       [[buffer(5)]],
    constant float                 &relu_limit [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgid.x * 16u + simd_id * 4u;
    if (r0 >= M) return;
    bool has_r1 = (r0 + 1u < M);
    bool has_r2 = (r0 + 2u < M);
    bool has_r3 = (r0 + 3u < M);
    uint slot = tgid.y;
    uint eid = top_ids[slot];
    MistExpertFullPtr ep = table[eid];
    device const uchar *W = FC_USE_SEL ? ep.w1_w : ep.w2_w;
    device const uchar *S = FC_USE_SEL ? ep.w1_s : ep.w2_s;
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;
    device const uchar *wr0 = W + (ulong)r0 * row_wb;
    device const uchar *sr0 = S + (ulong)r0 * n_blocks;
    device const float *x_in = FC_USE_SEL ? x : (x + (ulong)slot * K);
    device float *out_dst = out + (ulong)slot * M;

    uint ib0 = simd_lane >> 2;
    uint iq  = simd_lane & 3u;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    if (has_r3) {
        for (uint ib = ib0; ib < n_blocks; ib += 8u) {
            uint x_off = ib * 32u + iq * 8u;
            float4 x0 = *(device const float4 *)(x_in + x_off);
            float4 x1 = *(device const float4 *)(x_in + x_off + 4u);
            uint w_off = ib * 16u + iq * 4u;
            uint p0 = *(device const uint *)(wr0 + w_off);
            uint p1 = *(device const uint *)(wr0 + row_wb + w_off);
            uint p2 = *(device const uint *)(wr0 + 2u * row_wb + w_off);
            uint p3 = *(device const uint *)(wr0 + 3u * row_wb + w_off);
            acc0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, x0, x1), sr0[ib]);
            acc1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, x0, x1), sr0[n_blocks + ib]);
            acc2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p2, x0, x1), sr0[2u * n_blocks + ib]);
            acc3 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p3, x0, x1), sr0[3u * n_blocks + ib]);
        }
    } else {
        for (uint ib = ib0; ib < n_blocks; ib += 8u) {
            uint x_off = ib * 32u + iq * 8u;
            float4 x0 = *(device const float4 *)(x_in + x_off);
            float4 x1 = *(device const float4 *)(x_in + x_off + 4u);
            uint w_off = ib * 16u + iq * 4u;
            uint p0 = *(device const uint *)(wr0 + w_off);
            acc0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, x0, x1), sr0[ib]);
            if (has_r1) {
                uint p1 = *(device const uint *)(wr0 + row_wb + w_off);
                acc1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, x0, x1), sr0[n_blocks + ib]);
            }
            if (has_r2) {
                uint p2 = *(device const uint *)(wr0 + 2u * row_wb + w_off);
                acc2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p2, x0, x1), sr0[2u * n_blocks + ib]);
            }
        }
    }
    acc0 = simd_sum(acc0);
    if (has_r1) acc1 = simd_sum(acc1);
    if (has_r2) acc2 = simd_sum(acc2);
    if (has_r3) acc3 = simd_sum(acc3);
    if (simd_lane == 0u) {
        if (FC_HAS_RELU) {
            acc0 = clamped_relu2_f(acc0, relu_limit);
            if (has_r1) acc1 = clamped_relu2_f(acc1, relu_limit);
            if (has_r2) acc2 = clamped_relu2_f(acc2, relu_limit);
            if (has_r3) acc3 = clamped_relu2_f(acc3, relu_limit);
        }
        out_dst[r0] = acc0;
        if (has_r1) out_dst[r0 + 1u] = acc1;
        if (has_r2) out_dst[r0 + 2u] = acc2;
        if (has_r3) out_dst[r0 + 3u] = acc3;
    }
}

// 12e. Single-Launch Indirect Batched MXFP4 Gather GEMM for Speculative Verify (T <= 4)!
// Uses identical 4-lanes/block branchless E2M1 math (2 rows/SG = 8 rows/TG) -> BIT-EXACT with T=1!
struct MistExpertBatchEntry {
    device const uchar *w;
    device const uchar *s;
    uint start_slot;
    uint cnt; // 1..4
};

kernel void mxfp4_gather_gemm_batch_k(
    constant MistExpertBatchEntry *entries [[buffer(0)]],
    device const float            *X       [[buffer(1)]], // [total_slots, K]
    device float                  *out     [[buffer(2)]], // [total_slots, M]
    constant uint                 &M       [[buffer(3)]],
    constant uint                 &K       [[buffer(4)]],
    constant float                &relu_limit [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgid.x * 8u + simd_id * 2u;
    if (r0 >= M) return;
    uint r1 = r0 + 1u;
    bool has_r1 = (r1 < M);
    MistExpertBatchEntry ent = entries[tgid.y];
    uint t0 = ent.start_slot;
    uint bc = ent.cnt;
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;
    device const uchar *wr0 = ent.w + (ulong)r0 * row_wb;
    device const uchar *sr0 = ent.s + (ulong)r0 * n_blocks;
    device const uchar *wr1 = has_r1 ? (wr0 + row_wb) : wr0;
    device const uchar *sr1 = has_r1 ? (sr0 + n_blocks) : sr0;

    uint ib0 = simd_lane >> 2;
    uint iq  = simd_lane & 3u;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    for (uint ib = ib0; ib < n_blocks; ib += 8u) {
        uchar s0 = sr0[ib];
        uchar s1 = has_r1 ? sr1[ib] : 0u;
        uint w_off = ib * 16u + iq * 4u;
        uint p0 = *(device const uint *)(wr0 + w_off);
        uint p1 = has_r1 ? *(device const uint *)(wr1 + w_off) : 0u;
        uint off = ib * 32u + iq * 8u;
        {
            device const float *x0 = X + (ulong)(t0 + 0u) * K + off;
            float4 xl = *(device const float4 *)(x0);
            float4 xh = *(device const float4 *)(x0 + 4u);
            a0_0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, xl, xh), s0);
            if (has_r1) a1_0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, xl, xh), s1);
        }
        if (bc > 1u) {
            device const float *x1 = X + (ulong)(t0 + 1u) * K + off;
            float4 xl = *(device const float4 *)(x1);
            float4 xh = *(device const float4 *)(x1 + 4u);
            a0_1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, xl, xh), s0);
            if (has_r1) a1_1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, xl, xh), s1);
        }
        if (bc > 2u) {
            device const float *x2 = X + (ulong)(t0 + 2u) * K + off;
            float4 xl = *(device const float4 *)(x2);
            float4 xh = *(device const float4 *)(x2 + 4u);
            a0_2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, xl, xh), s0);
            if (has_r1) a1_2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, xl, xh), s1);
        }
        if (bc > 3u) {
            device const float *x3 = X + (ulong)(t0 + 3u) * K + off;
            float4 xl = *(device const float4 *)(x3);
            float4 xh = *(device const float4 *)(x3 + 4u);
            a0_3 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, xl, xh), s0);
            if (has_r1) a1_3 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, xl, xh), s1);
        }
    }
    a0_0 = simd_sum(a0_0);
    if (bc > 1u) a0_1 = simd_sum(a0_1);
    if (bc > 2u) a0_2 = simd_sum(a0_2);
    if (bc > 3u) a0_3 = simd_sum(a0_3);
    if (has_r1) {
        a1_0 = simd_sum(a1_0);
        if (bc > 1u) a1_1 = simd_sum(a1_1);
        if (bc > 2u) a1_2 = simd_sum(a1_2);
        if (bc > 3u) a1_3 = simd_sum(a1_3);
    }
    if (simd_lane == 0u) {
        if (FC_HAS_RELU) {
            a0_0 = clamped_relu2_f(a0_0, relu_limit);
            if (bc > 1u) a0_1 = clamped_relu2_f(a0_1, relu_limit);
            if (bc > 2u) a0_2 = clamped_relu2_f(a0_2, relu_limit);
            if (bc > 3u) a0_3 = clamped_relu2_f(a0_3, relu_limit);
            if (has_r1) {
                a1_0 = clamped_relu2_f(a1_0, relu_limit);
                if (bc > 1u) a1_1 = clamped_relu2_f(a1_1, relu_limit);
                if (bc > 2u) a1_2 = clamped_relu2_f(a1_2, relu_limit);
                if (bc > 3u) a1_3 = clamped_relu2_f(a1_3, relu_limit);
            }
        }
        out[(ulong)(t0 + 0u) * M + r0] = a0_0;
        if (bc > 1u) out[(ulong)(t0 + 1u) * M + r0] = a0_1;
        if (bc > 2u) out[(ulong)(t0 + 2u) * M + r0] = a0_2;
        if (bc > 3u) out[(ulong)(t0 + 3u) * M + r0] = a0_3;
        if (has_r1) {
            out[(ulong)(t0 + 0u) * M + r1] = a1_0;
            if (bc > 1u) out[(ulong)(t0 + 1u) * M + r1] = a1_1;
            if (bc > 2u) out[(ulong)(t0 + 2u) * M + r1] = a1_2;
            if (bc > 3u) out[(ulong)(t0 + 3u) * M + r1] = a1_3;
        }
    }
}

// 12f. Zero-CPU-Sync GPU Verify Expert Bucketing (1 TG, 256 threads, deterministic ascending eid!).
// Mirrors CPU bucketing in `metal_verify.rs` bit-for-bit so all 100%-resident MoE layers run
// without any `commit_and_wait()` round-trip across the entire MTP-3 verification forward pass!
struct MistVerifyBucketEntry {
    uint eid;
    uint start_slot;
    uint cnt;
    uint _pad;
};

kernel void moe_verify_bucket_k(
    device const uint             *top_ids   [[buffer(0)]], // [T * topk]
    device const float            *top_wts   [[buffer(1)]], // [T * topk]
    device uint                   *slot_tok  [[buffer(2)]], // [T * topk]
    device uint                   *tok_slots [[buffer(3)]], // [T * topk]
    device float                  *tok_wts   [[buffer(4)]], // [T * topk]
    device MistVerifyBucketEntry  *entries   [[buffer(5)]], // [T * topk]
    device uint                   *meta      [[buffer(6)]], // [1] = n_unique
    constant uint                 &T         [[buffer(7)]],
    constant uint                 &topk      [[buffer(8)]],
    constant uint                 &ne        [[buffer(9)]],
    uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup ushort cnt_e[512];
    threadgroup ushort cur_e[512];
    for (uint i = tid; i < ne; i += 256u) {
        cnt_e[i] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint total = T * topk;
        for (uint i = 0u; i < total; i++) {
            uint eid = top_ids[i];
            if (eid < ne) {
                cnt_e[eid]++;
            }
        }
        uint slot_cursor = 0u;
        uint n_u = 0u;
        for (uint eid = 0u; eid < ne; eid++) {
            uint c = (uint)cnt_e[eid];
            if (c > 0u) {
                if (c <= 4u) {
                    MistVerifyBucketEntry ent;
                    ent.eid = eid;
                    ent.start_slot = slot_cursor;
                    ent.cnt = c;
                    ent._pad = 0u;
                    entries[n_u] = ent;
                    n_u++;
                } else {
                    // Chunk any expert with `c > 4` into `<= 4`-slot entries so
                    // `mxfp4_gather_indexed_verify_k` handles arbitrary batch sizes `T`
                    // while staying strictly bit-exact with single-token `mxfp4_gemv_k`.
                    uint off = 0u;
                    while (off < c) {
                        uint take = min(4u, c - off);
                        MistVerifyBucketEntry ent;
                        ent.eid = eid;
                        ent.start_slot = slot_cursor + off;
                        ent.cnt = take;
                        ent._pad = 0u;
                        entries[n_u] = ent;
                        n_u++;
                        off += take;
                    }
                }
                cur_e[eid] = (ushort)slot_cursor;
                slot_cursor += c;
            }
        }
        meta[0] = n_u;
        for (uint ti = 0u; ti < T; ti++) {
            for (uint k = 0u; k < topk; k++) {
                uint idx = ti * topk + k;
                uint eid = top_ids[idx];
                uint slot = (uint)cur_e[eid];
                cur_e[eid] = (ushort)(slot + 1u);
                slot_tok[slot] = ti;
                tok_slots[idx] = slot;
                tok_wts[idx] = top_wts[idx];
            }
        }
    }
}

// 12g. Zero-CPU-Sync Indexed Verify MXFP4 GEMM (4-lanes/block, 2 rows/SG = 8 rows/TG, cnt=1..4!).
// Grid: ((M + 7) / 8, T * topk, 1), Threads: (128, 1, 1). Unused y >= meta[0] exit immediately.
// Uses FC_USE_SEL (true = W1, false = W2) and FC_HAS_RELU (fused clamped squared ReLU).
// Uses identical 4-lanes/block branchless E2M1 math -> BIT-EXACT with T=1 mxfp4_gemv_k!
kernel void mxfp4_gather_indexed_verify_k(
    device const MistExpertFullPtr     *table   [[buffer(0)]], // [ne]
    device const MistVerifyBucketEntry *entries [[buffer(1)]], // [T * topk]
    device const uint                  *meta    [[buffer(2)]], // [1] = n_unique
    device const float                 *X       [[buffer(3)]], // [T * topk, K]
    device float                       *out     [[buffer(4)]], // [T * topk, M]
    constant uint                      &M       [[buffer(5)]],
    constant uint                      &K       [[buffer(6)]],
    constant float                     &relu_limit [[buffer(7)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    if (tgid.y >= meta[0]) return;
    uint r0 = tgid.x * 8u + simd_id * 2u;
    if (r0 >= M) return;
    uint r1 = r0 + 1u;
    bool has_r1 = (r1 < M);

    MistVerifyBucketEntry ent = entries[tgid.y];
    MistExpertFullPtr ep = table[ent.eid];
    device const uchar *W = FC_USE_SEL ? ep.w1_w : ep.w2_w;
    device const uchar *S = FC_USE_SEL ? ep.w1_s : ep.w2_s;
    uint t0 = ent.start_slot;
    uint bc = ent.cnt;
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;
    device const uchar *wr0 = W + (ulong)r0 * row_wb;
    device const uchar *sr0 = S + (ulong)r0 * n_blocks;
    device const uchar *wr1 = has_r1 ? (wr0 + row_wb) : wr0;
    device const uchar *sr1 = has_r1 ? (sr0 + n_blocks) : sr0;

    uint ib0 = simd_lane >> 2;
    uint iq  = simd_lane & 3u;

    if (bc == 1u) {
        device const float *x_in = X + (ulong)t0 * K;
        device float *out_dst = out + (ulong)t0 * M;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint ib = ib0; ib < n_blocks; ib += 8u) {
            uint x_off = ib * 32u + iq * 8u;
            float4 x0 = *(device const float4 *)(x_in + x_off);
            float4 x1 = *(device const float4 *)(x_in + x_off + 4u);
            uint w_off = ib * 16u + iq * 4u;
            uint p0 = *(device const uint *)(wr0 + w_off);
            acc0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, x0, x1), sr0[ib]);
            if (has_r1) {
                uint p1 = *(device const uint *)(wr1 + w_off);
                acc1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, x0, x1), sr1[ib]);
            }
        }
        acc0 = simd_sum(acc0);
        if (has_r1) acc1 = simd_sum(acc1);
        if (simd_lane == 0u) {
            if (FC_HAS_RELU) {
                acc0 = clamped_relu2_f(acc0, relu_limit);
                if (has_r1) acc1 = clamped_relu2_f(acc1, relu_limit);
            }
            out_dst[r0] = acc0;
            if (has_r1) out_dst[r1] = acc1;
        }
        return;
    }

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;

    for (uint ib = ib0; ib < n_blocks; ib += 8u) {
        uchar s0 = sr0[ib];
        uchar s1 = has_r1 ? sr1[ib] : 0u;
        uint w_off = ib * 16u + iq * 4u;
        uint p0 = *(device const uint *)(wr0 + w_off);
        uint p1 = has_r1 ? *(device const uint *)(wr1 + w_off) : 0u;
        uint off = ib * 32u + iq * 8u;
        {
            device const float *x0 = X + (ulong)(t0 + 0u) * K + off;
            float4 xl = *(device const float4 *)(x0);
            float4 xh = *(device const float4 *)(x0 + 4u);
            a0_0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, xl, xh), s0);
            if (has_r1) a1_0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, xl, xh), s1);
        }
        if (bc > 1u) {
            device const float *x1 = X + (ulong)(t0 + 1u) * K + off;
            float4 xl = *(device const float4 *)(x1);
            float4 xh = *(device const float4 *)(x1 + 4u);
            a0_1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, xl, xh), s0);
            if (has_r1) a1_1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, xl, xh), s1);
        }
        if (bc > 2u) {
            device const float *x2 = X + (ulong)(t0 + 2u) * K + off;
            float4 xl = *(device const float4 *)(x2);
            float4 xh = *(device const float4 *)(x2 + 4u);
            a0_2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, xl, xh), s0);
            if (has_r1) a1_2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, xl, xh), s1);
        }
        if (bc > 3u) {
            device const float *x3 = X + (ulong)(t0 + 3u) * K + off;
            float4 xl = *(device const float4 *)(x3);
            float4 xh = *(device const float4 *)(x3 + 4u);
            a0_3 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, xl, xh), s0);
            if (has_r1) a1_3 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, xl, xh), s1);
        }
    }
    a0_0 = simd_sum(a0_0);
    if (bc > 1u) a0_1 = simd_sum(a0_1);
    if (bc > 2u) a0_2 = simd_sum(a0_2);
    if (bc > 3u) a0_3 = simd_sum(a0_3);
    if (has_r1) {
        a1_0 = simd_sum(a1_0);
        if (bc > 1u) a1_1 = simd_sum(a1_1);
        if (bc > 2u) a1_2 = simd_sum(a1_2);
        if (bc > 3u) a1_3 = simd_sum(a1_3);
    }
    if (simd_lane == 0u) {
        if (FC_HAS_RELU) {
            a0_0 = clamped_relu2_f(a0_0, relu_limit);
            if (bc > 1u) a0_1 = clamped_relu2_f(a0_1, relu_limit);
            if (bc > 2u) a0_2 = clamped_relu2_f(a0_2, relu_limit);
            if (bc > 3u) a0_3 = clamped_relu2_f(a0_3, relu_limit);
            if (has_r1) {
                a1_0 = clamped_relu2_f(a1_0, relu_limit);
                if (bc > 1u) a1_1 = clamped_relu2_f(a1_1, relu_limit);
                if (bc > 2u) a1_2 = clamped_relu2_f(a1_2, relu_limit);
                if (bc > 3u) a1_3 = clamped_relu2_f(a1_3, relu_limit);
            }
        }
        out[(ulong)(t0 + 0u) * M + r0] = a0_0;
        if (bc > 1u) out[(ulong)(t0 + 1u) * M + r0] = a0_1;
        if (bc > 2u) out[(ulong)(t0 + 2u) * M + r0] = a0_2;
        if (bc > 3u) out[(ulong)(t0 + 3u) * M + r0] = a0_3;
        if (has_r1) {
            out[(ulong)(t0 + 0u) * M + r1] = a1_0;
            if (bc > 1u) out[(ulong)(t0 + 1u) * M + r1] = a1_1;
            if (bc > 2u) out[(ulong)(t0 + 2u) * M + r1] = a1_2;
            if (bc > 3u) out[(ulong)(t0 + 3u) * M + r1] = a1_3;
        }
    }
}

// 13. Pezzulli 3-bit Register-Fused Scale MXFP4 GEMV (4-lanes/block bit-exact with raw MXFP4!)
inline uchar pezzulli_decode_scale_byte(
    device const uchar *s3row,
    uint esc_start,
    uint esc_end,
    device const uint *esc_blk_val,
    uint base_scale,
    uint b
) {
    uint g = b >> 3;
    uint lane = b & 7u;
    uint bits24 = uint(s3row[g*3]) | (uint(s3row[g*3+1]) << 8) | (uint(s3row[g*3+2]) << 16);
    uint code = (bits24 >> (lane * 3)) & 7u;
    uint sc_byte = base_scale + code;
    if (code == 7u) {
        uint lo = esc_start, hi = esc_end;
        while (lo < hi) {
            uint mid = (lo + hi) >> 1;
            uint entry = esc_blk_val[mid];
            uint eb = entry >> 8;
            if (eb < b) lo = mid + 1;
            else if (eb > b) hi = mid;
            else { sc_byte = entry & 0xFFu; break; }
        }
    }
    return uchar(sc_byte);
}

inline float pezzulli_decode_scale(
    device const uchar *s3row,
    uint esc_start,
    uint esc_end,
    device const uint *esc_blk_val,
    uint base_scale,
    uint b
) {
    return e8m0_to_f32(pezzulli_decode_scale_byte(s3row, esc_start, esc_end, esc_blk_val, base_scale, b));
}

kernel void pezzulli_mxfp4_gemv_k(
    device const uchar *W           [[buffer(0)]],
    device const uchar *S3          [[buffer(1)]],
    device const uint  *row_esc_off [[buffer(2)]],
    device const uint  *esc_blk_val [[buffer(3)]],
    device const float *x           [[buffer(4)]],
    device float       *out         [[buffer(5)]],
    constant uint      &M           [[buffer(6)]],
    constant uint      &K           [[buffer(7)]],
    constant uint      &w_off       [[buffer(8)]],
    constant uint      &base_scale  [[buffer(9)]],
    constant float     &relu_limit  [[buffer(10)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgid * 8u + simd_id * 2u;
    if (r0 >= M) return;
    uint r1 = r0 + 1u;
    bool has_r1 = (r1 < M);
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;
    uint s3_row_bytes = ((n_blocks + 7u) / 8u) * 3u;
    device const uchar *wr0 = W + w_off + (ulong)r0 * row_wb;
    device const uchar *s3r0 = S3 + (ulong)r0 * s3_row_bytes;
    uint e0s = row_esc_off[r0], e0e = row_esc_off[r0 + 1u];
    device const uchar *wr1 = has_r1 ? (wr0 + row_wb) : wr0;
    device const uchar *s3r1 = has_r1 ? (s3r0 + s3_row_bytes) : s3r0;
    uint e1s = has_r1 ? row_esc_off[r1] : 0u;
    uint e1e = has_r1 ? row_esc_off[r1 + 1u] : 0u;

    uint ib0 = simd_lane >> 2;
    uint iq  = simd_lane & 3u;
    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint ib = ib0; ib < n_blocks; ib += 8u) {
        uint x_off = ib * 32u + iq * 8u;
        float4 x0 = *(device const float4 *)(x + x_off);
        float4 x1 = *(device const float4 *)(x + x_off + 4u);
        uint w_off_b = ib * 16u + iq * 4u;
        uchar sc0 = pezzulli_decode_scale_byte(s3r0, e0s, e0e, esc_blk_val, base_scale, ib);
        uint p0 = *(device const uint *)(wr0 + w_off_b);
        acc0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p0, x0, x1), sc0);
        if (has_r1) {
            uchar sc1 = pezzulli_decode_scale_byte(s3r1, e1s, e1e, esc_blk_val, base_scale, ib);
            uint p1 = *(device const uint *)(wr1 + w_off_b);
            acc1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p1, x0, x1), sc1);
        }
    }
    acc0 = simd_sum(acc0);
    if (has_r1) acc1 = simd_sum(acc1);
    if (simd_lane == 0u) {
        if (relu_limit > 0.0f) {
            acc0 = clamped_relu2_f(acc0, relu_limit);
            if (has_r1) acc1 = clamped_relu2_f(acc1, relu_limit);
        }
        out[r0] = acc0;
        if (has_r1) out[r1] = acc1;
    }
}

// 13b. Batched Token-Grouped Raw MXFP4 GEMM: out[B, M] = X[B, K] * W_mxfp4[M, K]^T (+ optional fused ReLU)
// Uses identical 4-lanes/block branchless E2M1 math -> BIT-EXACT with T=1 mxfp4_gemv_k!
kernel void mxfp4_gemm_batch_k(
    device const uchar *W   [[buffer(0)]],
    device const uchar *S   [[buffer(1)]],
    device const float *X   [[buffer(2)]], // [B, K]
    device float       *out [[buffer(3)]], // [B, M]
    constant uint      &M   [[buffer(4)]],
    constant uint      &K   [[buffer(5)]],
    constant uint      &B   [[buffer(6)]],
    constant uint      &w_off [[buffer(7)]],
    constant uint      &s_off [[buffer(8)]],
    constant float     &relu_limit [[buffer(9)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    uint t0 = tgid.y * 4u;
    if (row >= M || t0 >= B) return;
    uint bc = (FC_BATCH_B > 0u) ? FC_BATCH_B : min(4u, B - t0);
    uint n_blocks = K >> 5;
    device const uchar *wrow = W + w_off + (ulong)row * (K >> 1);
    device const uchar *srow = S + s_off + (ulong)row * n_blocks;
    uint ib0 = simd_lane >> 2;
    uint iq  = simd_lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint ib = ib0; ib < n_blocks; ib += 8u) {
        uchar sc = srow[ib];
        uint p = *(device const uint *)(wrow + ib * 16u + iq * 4u);
        uint off = ib * 32u + iq * 8u;
        device const float *x0 = X + (ulong)(t0 + 0u) * K + off;
        a0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p, *(device const float4 *)(x0), *(device const float4 *)(x0 + 4u)), sc);
        if (bc > 1u) {
            device const float *x1 = X + (ulong)(t0 + 1u) * K + off;
            a1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p, *(device const float4 *)(x1), *(device const float4 *)(x1 + 4u)), sc);
        }
        if (bc > 2u) {
            device const float *x2 = X + (ulong)(t0 + 2u) * K + off;
            a2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p, *(device const float4 *)(x2), *(device const float4 *)(x2 + 4u)), sc);
        }
        if (bc > 3u) {
            device const float *x3 = X + (ulong)(t0 + 3u) * K + off;
            a3 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p, *(device const float4 *)(x3), *(device const float4 *)(x3 + 4u)), sc);
        }
    }
    a0 = simd_sum(a0);
    if (bc > 1u) a1 = simd_sum(a1);
    if (bc > 2u) a2 = simd_sum(a2);
    if (bc > 3u) a3 = simd_sum(a3);
    if (simd_lane == 0u) {
        if (FC_HAS_RELU) {
            a0 = clamped_relu2_f(a0, relu_limit);
            if (bc > 1u) a1 = clamped_relu2_f(a1, relu_limit);
            if (bc > 2u) a2 = clamped_relu2_f(a2, relu_limit);
            if (bc > 3u) a3 = clamped_relu2_f(a3, relu_limit);
        }
        out[(ulong)(t0 + 0u) * M + row] = a0;
        if (bc > 1u) out[(ulong)(t0 + 1u) * M + row] = a1;
        if (bc > 2u) out[(ulong)(t0 + 2u) * M + row] = a2;
        if (bc > 3u) out[(ulong)(t0 + 3u) * M + row] = a3;
    }
}

// 13c. Batched Token-Grouped Pezzulli-3bit MXFP4 GEMM (4-lanes/block bit-exact with raw MXFP4!)
kernel void pezzulli_mxfp4_gemm_batch_k(
    device const uchar *W           [[buffer(0)]],
    device const uchar *S3          [[buffer(1)]],
    device const uint  *row_esc_off [[buffer(2)]],
    device const uint  *esc_blk_val [[buffer(3)]],
    device const float *X           [[buffer(4)]], // [B, K]
    device float       *out         [[buffer(5)]], // [B, M]
    constant uint      &M           [[buffer(6)]],
    constant uint      &K           [[buffer(7)]],
    constant uint      &B           [[buffer(8)]],
    constant uint      &w_off       [[buffer(9)]],
    constant uint      &base_scale  [[buffer(10)]],
    constant float     &relu_limit  [[buffer(11)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint row = tgid.x * 4u + simd_id;
    uint t0 = tgid.y * 4u;
    if (row >= M || t0 >= B) return;
    uint bc = min(4u, B - t0);
    uint n_blocks = K >> 5;
    uint s3_row_bytes = ((n_blocks + 7u) / 8u) * 3u;
    device const uchar *wrow = W + w_off + (ulong)row * (K >> 1);
    device const uchar *s3row = S3 + (ulong)row * s3_row_bytes;
    uint esc_start = row_esc_off[row];
    uint esc_end   = row_esc_off[row + 1u];
    uint ib0 = simd_lane >> 2;
    uint iq  = simd_lane & 3u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint ib = ib0; ib < n_blocks; ib += 8u) {
        uchar sc = pezzulli_decode_scale_byte(s3row, esc_start, esc_end, esc_blk_val, base_scale, ib);
        uint p = *(device const uint *)(wrow + ib * 16u + iq * 4u);
        uint off = ib * 32u + iq * 8u;
        device const float *x0 = X + (ulong)(t0 + 0u) * K + off;
        a0 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p, *(device const float4 *)(x0), *(device const float4 *)(x0 + 4u)), sc);
        if (bc > 1u) {
            device const float *x1 = X + (ulong)(t0 + 1u) * K + off;
            a1 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p, *(device const float4 *)(x1), *(device const float4 *)(x1 + 4u)), sc);
        }
        if (bc > 2u) {
            device const float *x2 = X + (ulong)(t0 + 2u) * K + off;
            a2 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p, *(device const float4 *)(x2), *(device const float4 *)(x2 + 4u)), sc);
        }
        if (bc > 3u) {
            device const float *x3 = X + (ulong)(t0 + 3u) * K + off;
            a3 += apply_e8m0_p14_exact(e2m1_dot8_bitf(p, *(device const float4 *)(x3), *(device const float4 *)(x3 + 4u)), sc);
        }
    }
    a0 = simd_sum(a0);
    if (bc > 1u) a1 = simd_sum(a1);
    if (bc > 2u) a2 = simd_sum(a2);
    if (bc > 3u) a3 = simd_sum(a3);
    if (simd_lane == 0u) {
        if (relu_limit > 0.0f) {
            a0 = clamped_relu2_f(a0, relu_limit);
            if (bc > 1u) a1 = clamped_relu2_f(a1, relu_limit);
            if (bc > 2u) a2 = clamped_relu2_f(a2, relu_limit);
            if (bc > 3u) a3 = clamped_relu2_f(a3, relu_limit);
        }
        out[(ulong)(t0 + 0u) * M + row] = a0;
        if (bc > 1u) out[(ulong)(t0 + 1u) * M + row] = a1;
        if (bc > 2u) out[(ulong)(t0 + 2u) * M + row] = a2;
        if (bc > 3u) out[(ulong)(t0 + 3u) * M + row] = a3;
    }
}

// 13d. Hardware simdgroup_float8x8 Raw MXFP4 GEMM for Metal Batched Prefill (6x faster, 100% L-Exact F32!)
// Tile: 32 (T) x 32 (M) x 32 (K = exactly 1 MXFP4 block!).
kernel void mxfp4_gemm_sg_k(
    device const uchar *W   [[buffer(0)]],
    device const uchar *S   [[buffer(1)]],
    device const float *X   [[buffer(2)]], // [B, K]
    device float       *out [[buffer(3)]], // [B, M]
    constant uint      &M   [[buffer(4)]],
    constant uint      &K   [[buffer(5)]],
    constant uint      &B   [[buffer(6)]],
    constant uint      &w_off [[buffer(7)]],
    constant uint      &s_off [[buffer(8)]],
    constant float     &relu_limit [[buffer(9)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 32u;
    uint t0 = tgid.y * 32u;
    if (m0 >= M || t0 >= B) return;

    uint sg_t = simd_id >> 1;
    uint sg_m = simd_id & 1u;
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;

    threadgroup float sh_x[32][33];
    threadgroup float sh_w[32][33]; // [k_loc][m_loc]

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0; blk < n_blocks; blk++) {
        uint k0 = blk << 5;
        // 1. Load X[t0..t0+32, k0..k0+32] (8 floats/thread)
        for (uint p = 0; p < 8u; p++) {
            uint idx = tid + p * 128u;
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint tg_r = t0 + r;
            sh_x[r][c] = (tg_r < B) ? X[(ulong)tg_r * K + (k0 + c)] : 0.0f;
        }
        // 2. Unpack 1 MXFP4 block (32 rows x 16 bytes = 512 bytes -> 4 bytes/thread!)
        for (uint p = 0; p < 4u; p++) {
            uint bidx = tid + p * 128u;
            uint m_loc = bidx >> 4;
            uint j = bidx & 15u;
            uint mg = m0 + m_loc;
            if (mg < M) {
                float sc = e8m0_to_f32(S[s_off + (ulong)mg * n_blocks + blk]);
                uchar byte = W[w_off + (ulong)mg * row_wb + blk * 16u + j];
                sh_w[2u * j][m_loc]      = E2M1_LUT[byte & 0xFu] * sc;
                sh_w[2u * j + 1u][m_loc] = E2M1_LUT[byte >> 4]   * sc;
            } else {
                sh_w[2u * j][m_loc]      = 0.0f;
                sh_w[2u * j + 1u][m_loc] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sh_x[sg_t * 16u + 0u][kk], 33u);
            simdgroup_load(a1, &sh_x[sg_t * 16u + 8u][kk], 33u);
            simdgroup_load(b0, &sh_w[kk][sg_m * 16u + 0u], 33u);
            simdgroup_load(b1, &sh_w[kk][sg_m * 16u + 8u], 33u);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh_x[sg_t * 16u + 0u][sg_m * 16u + 0u], 33u);
    simdgroup_store(acc[0][1], &sh_x[sg_t * 16u + 0u][sg_m * 16u + 8u], 33u);
    simdgroup_store(acc[1][0], &sh_x[sg_t * 16u + 8u][sg_m * 16u + 0u], 33u);
    simdgroup_store(acc[1][1], &sh_x[sg_t * 16u + 8u][sg_m * 16u + 8u], 33u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = 0; p < 8u; p++) {
        uint idx = tid + p * 128u;
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint tg_r = t0 + r;
        uint mg = m0 + c;
        if (tg_r < B && mg < M) {
            float v = sh_x[r][c];
            if (relu_limit > 0.0f) {
                if (v <= 0.0f) v = 0.0f;
                else { float cl = relu_limit * tanh(v / relu_limit); v = cl * cl; }
            }
            out[(ulong)tg_r * M + mg] = v;
        }
    }
}

// 13d-2. Experiment 8: Steel-Style Multi-Warp 32(T) x 64(M) x 32(K) Raw MXFP4 GEMM!
// 8 simdgroups (256 threads), 12.25 KiB TG memory (2x TG residency per Apple7 core!),
// 1 float4 X-load + 1 uint32 W-load per thread (zero loops!), 2x less X DRAM traffic, FC_HAS_RELU!
kernel void mxfp4_gemm_sg64_k(
    device const uchar *W   [[buffer(0)]],
    device const uchar *S   [[buffer(1)]],
    device const float *X   [[buffer(2)]], // [B, K]
    device float       *out [[buffer(3)]], // [B, M]
    constant uint      &M   [[buffer(4)]],
    constant uint      &K   [[buffer(5)]],
    constant uint      &B   [[buffer(6)]],
    constant uint      &w_off [[buffer(7)]],
    constant uint      &s_off [[buffer(8)]],
    constant float     &relu_limit [[buffer(9)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 64u;
    uint t0 = tgid.y * 32u;
    if (m0 >= M || t0 >= B) return;

    uint sg_t = simd_id >> 2;  // 0..1 -> 16 T-rows per simdgroup
    uint sg_m = simd_id & 3u;  // 0..3 -> 16 M-cols per simdgroup
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;

    threadgroup float sh_x[32][33];
    threadgroup float sh_w[32][65]; // [k_loc][m_loc]

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 3;        // 0..31
    uint xc4 = (tid & 7u) << 2;// 0,4,8,...,28
    uint tg_xr = t0 + xr;

    uint wm_loc = tid >> 2;    // 0..63
    uint ww_idx = tid & 3u;    // 0..3 (4 uint32 words = 16 bytes = 32 nibbles)
    uint mg_load = m0 + wm_loc;
    bool valid_m = (mg_load < M);
    device const uchar *w_row_ptr = valid_m ? (W + w_off + (ulong)mg_load * row_wb) : W;
    device const uchar *s_row_ptr = valid_m ? (S + s_off + (ulong)mg_load * n_blocks) : S;

    for (uint blk = 0; blk < n_blocks; blk++) {
        uint k0 = blk << 5;
        // 1. Exactly ONE float4 load of X per thread!
        if (tg_xr < B) {
            float4 xv = *(device const float4 *)(X + (ulong)tg_xr * K + k0 + xc4);
            sh_x[xr][xc4 + 0u] = xv.x;
            sh_x[xr][xc4 + 1u] = xv.y;
            sh_x[xr][xc4 + 2u] = xv.z;
            sh_x[xr][xc4 + 3u] = xv.w;
        } else {
            sh_x[xr][xc4 + 0u] = 0.0f;
            sh_x[xr][xc4 + 1u] = 0.0f;
            sh_x[xr][xc4 + 2u] = 0.0f;
            sh_x[xr][xc4 + 3u] = 0.0f;
        }

        // 2. Exactly ONE uint32 load (8 nibbles) of W per thread (branchless exact E2M1 decode)!
        uint k_base = ww_idx << 3;
        if (valid_m) {
            uint word = *(device const uint *)(w_row_ptr + blk * 16u + ww_idx * 4u);
            float4 lo, hi;
            e2m1_unpack8_exact(word, s_row_ptr[blk], lo, hi);
            sh_w[k_base + 0u][wm_loc] = lo.x;
            sh_w[k_base + 1u][wm_loc] = lo.y;
            sh_w[k_base + 2u][wm_loc] = lo.z;
            sh_w[k_base + 3u][wm_loc] = lo.w;
            sh_w[k_base + 4u][wm_loc] = hi.x;
            sh_w[k_base + 5u][wm_loc] = hi.y;
            sh_w[k_base + 6u][wm_loc] = hi.z;
            sh_w[k_base + 7u][wm_loc] = hi.w;
        } else {
            for (uint j = 0; j < 8u; j++) sh_w[k_base + j][wm_loc] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sh_x[sg_t * 16u + 0u][kk], 33u);
            simdgroup_load(a1, &sh_x[sg_t * 16u + 8u][kk], 33u);
            simdgroup_load(b0, &sh_w[kk][sg_m * 16u + 0u], 65u);
            simdgroup_load(b1, &sh_w[kk][sg_m * 16u + 8u], 65u);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store entire 32 x 64 tile directly into sh_w[32][65] in ONE pass!
    simdgroup_store(acc[0][0], &sh_w[sg_t * 16u + 0u][sg_m * 16u + 0u], 65u);
    simdgroup_store(acc[0][1], &sh_w[sg_t * 16u + 0u][sg_m * 16u + 8u], 65u);
    simdgroup_store(acc[1][0], &sh_w[sg_t * 16u + 8u][sg_m * 16u + 0u], 65u);
    simdgroup_store(acc[1][1], &sh_w[sg_t * 16u + 8u][sg_m * 16u + 8u], 65u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 256 threads write 32 x 64 = 2048 floats (8 floats/thread)
    for (uint p = 0; p < 8u; p++) {
        uint idx = tid + p * 256u;
        uint r = idx >> 6;  // 0..31
        uint c = idx & 63u; // 0..63
        uint tg_r = t0 + r;
        uint mg = m0 + c;
        if (tg_r < B && mg < M) {
            float v = sh_w[r][c];
            if (FC_HAS_RELU) {
                if (v <= 0.0f) v = 0.0f;
                else { float cl = relu_limit * tanh(v / relu_limit); v = cl * cl; }
            }
            out[(ulong)tg_r * M + mg] = v;
        }
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
// 13d-nax. Apple10 / M5 Metal 4 MPP Neural Accelerator (NAX) 32(B) x 64(M) x 32(K) MXFP4 GEMM.
// Dequantizes each 32-element OCP MXFP4 block (E2M1 * exact E8M0 power-of-two scale) into
// row-major threadgroup float[64][32] (8 KiB, zero bank conflicts), executes lossless F32
// `mpp::tensor_ops::matmul2d` (`relaxed_precision = false`) into a cooperative register tensor,
// fuses `FC_HAS_RELU` clamped squared ReLU in-register, and stores directly to device memory.
// Grid: ((M+63)/64, (B+31)/32, 1), Threads: (128, 1, 1) (4 simdgroups).
kernel void mxfp4_gemm_nax_k(
    device const uchar *W          [[buffer(0)]],
    device const uchar *S          [[buffer(1)]],
    device float       *X          [[buffer(2)]], // [B, K]
    device float       *out        [[buffer(3)]], // [B, M]
    constant uint      &M          [[buffer(4)]],
    constant uint      &K          [[buffer(5)]],
    constant uint      &B          [[buffer(6)]],
    constant uint      &w_off      [[buffer(7)]],
    constant uint      &s_off      [[buffer(8)]],
    constant float     &relu_limit [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    int m0 = (int)(tgid.x * 64u);
    int t0 = (int)(tgid.y * 32u);
    if (m0 >= (int)M || t0 >= (int)B) return;

    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;
    threadgroup float sh_w[64 * 32]; // [m_loc][k_loc], contiguous along K

    auto tX = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        X, dextents<int32_t, 2>((int)K, (int)B));
    auto tW = tensor<threadgroup float, extents<int32_t, 32, 64>, tensor_inline>(
        sh_w, extents<int32_t, 32, 64>());
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>((int)M, (int)B));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 64, 32, false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    auto cT = op.get_destination_cooperative_tensor<decltype(tX), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) cT[i] = 0.0f;
    }

    // 128 threads cooperatively unpack 64 rows x 32 nibbles (16 nibbles / 2 uint32 words per thread).
    uint wm_loc = tid >> 1;          // 0..63
    uint ww_half = (tid & 1u) << 1;  // 0 or 2
    uint mg_load = (uint)m0 + wm_loc;
    bool valid_m = (mg_load < M);
    device const uchar *w_row_ptr = valid_m ? (W + w_off + (ulong)mg_load * row_wb) : W;
    device const uchar *s_row_ptr = valid_m ? (S + s_off + (ulong)mg_load * n_blocks) : S;
    bool full_t = (t0 + 32 <= (int)B);

    for (uint blk = 0; blk < n_blocks; blk++) {
        uint k_base = ww_half << 3; // 0 or 16
        threadgroup float *dst_w = sh_w + wm_loc * 32u + k_base;
        if (valid_m) {
            uchar sc = s_row_ptr[blk];
            uint2 words = *(device const uint2 *)(w_row_ptr + blk * 16u + ww_half * 4u);
            float4 a0, a1, a2, a3;
            e2m1_unpack8_exact(words.x, sc, a0, a1);
            e2m1_unpack8_exact(words.y, sc, a2, a3);
            *(threadgroup float4 *)(dst_w + 0u)  = a0;
            *(threadgroup float4 *)(dst_w + 4u)  = a1;
            *(threadgroup float4 *)(dst_w + 8u)  = a2;
            *(threadgroup float4 *)(dst_w + 12u) = a3;
        } else {
            *(threadgroup float4 *)(dst_w + 0u)  = float4(0.0f);
            *(threadgroup float4 *)(dst_w + 4u)  = float4(0.0f);
            *(threadgroup float4 *)(dst_w + 8u)  = float4(0.0f);
            *(threadgroup float4 *)(dst_w + 12u) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int k0 = (int)(blk << 5);
        if (full_t) {
            auto sX = tX.slice<32, 32>(k0, t0);
            op.run(sX, tW, cT);
        } else {
            auto sX = tX.slice(k0, t0);
            op.run(sX, tW, cT);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (FC_HAS_RELU) {
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
            if (cT.is_valid_element(i)) {
                float v = cT[i];
                if (v <= 0.0f) {
                    cT[i] = 0.0f;
                } else {
                    float cl = relu_limit * tanh(v / relu_limit);
                    cT[i] = cl * cl;
                }
            }
        }
    }

    if (full_t && m0 + 64 <= (int)M) {
        auto sOut = tOut.slice<64, 32>(m0, t0);
        cT.store(sOut);
    } else {
        auto sOut = tOut.slice(m0, t0);
        cT.store(sOut);
    }
}
#endif

// 13d-grp. 4-Tier Adaptive Single-Launch Grouped MXFP4 Prefill GEMM (64/32/16/8 x 64 tiles).
// Strict IEEE-754 F32 MMA, branchless E2M1 bit-decode, row-major sh_w + HW transpose,
// direct global simdgroup_store on full W2 tiles, bit-exact with mxfp4_gemm_sg64_k.
struct MistMoePrefillTile {
    device const uchar *w;
    device const uchar *s;
    uint t_start;
    uint cnt;
};

kernel void mxfp4_grouped_sg64_k(
    device const MistMoePrefillTile *tiles [[buffer(0)]],
    device const float              *X     [[buffer(1)]],
    device float                    *out   [[buffer(2)]],
    constant uint                   &M     [[buffer(3)]],
    constant uint                   &K     [[buffer(4)]],
    constant float                  &relu_limit [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 64u;
    if (m0 >= M) return;
    MistMoePrefillTile tl = tiles[tgid.y];
    uint t0 = tl.t_start, cnt = tl.cnt;
    uint sg_t = simd_id >> 1, sg_m = simd_id & 1u;
    uint n_blocks = K >> 5, row_wb = K >> 1;

    threadgroup float sh_x[64][36];
    threadgroup float sh_w[64][36];
    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++)
        #pragma unroll
        for (uint j = 0; j < 4u; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr0 = tid >> 3, xc4 = (tid & 7u) << 2;
    bool vx0 = (xr0 < cnt), vx1 = (xr0 + 32u < cnt);
    device const float *xp0 = vx0 ? (X + (ulong)(t0 + xr0) * K + xc4) : X;
    device const float *xp1 = vx1 ? (X + (ulong)(t0 + xr0 + 32u) * K + xc4) : X;

    uint wm = tid >> 2, ww = tid & 3u, mg = m0 + wm;
    bool vm = (mg < M);
    device const uchar *wr = vm ? (tl.w + (ulong)mg * row_wb + ww * 4u) : tl.w;
    device const uchar *sr = vm ? (tl.s + (ulong)mg * n_blocks) : tl.s;
    uint kb = ww << 3;

    for (uint blk = 0; blk < n_blocks; blk++) {
        uint off = blk << 5;
        *(threadgroup float4 *)(&sh_x[xr0][xc4])       = vx0 ? *(device const float4 *)(xp0 + off) : float4(0.0f);
        *(threadgroup float4 *)(&sh_x[xr0 + 32u][xc4]) = vx1 ? *(device const float4 *)(xp1 + off) : float4(0.0f);
        if (vm) {
            uint word = *(device const uint *)(wr + blk * 16u);
            float4 lo, hi;
            e2m1_unpack8_exact(word, sr[blk], lo, hi);
            *(threadgroup float4 *)(&sh_w[wm][kb])      = lo;
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u]) = hi;
        } else {
            *(threadgroup float4 *)(&sh_w[wm][kb])      = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u]) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &sh_x[sg_t * 16u + 0u][kk], 36u);
            simdgroup_load(a1, &sh_x[sg_t * 16u + 8u][kk], 36u);
            simdgroup_load(b0, &sh_w[sg_m * 32u + 0u][kk],  36u, ulong2(0, 0), true);
            simdgroup_load(b1, &sh_w[sg_m * 32u + 8u][kk],  36u, ulong2(0, 0), true);
            simdgroup_load(b2, &sh_w[sg_m * 32u + 16u][kk], 36u, ulong2(0, 0), true);
            simdgroup_load(b3, &sh_w[sg_m * 32u + 24u][kk], 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
            simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
            simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
            simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!FC_HAS_RELU && cnt == 64u && m0 + 64u <= M) {
        device float *C = out + (ulong)(t0 + sg_t * 16u) * M + (m0 + sg_m * 32u);
        #pragma unroll
        for (uint i = 0; i < 2u; i++)
            #pragma unroll
            for (uint j = 0; j < 4u; j++)
                simdgroup_store(acc[i][j], C + (ulong)(i * 8u) * M + j * 8u, M);
    } else {
        threadgroup float *sc = (sg_t < 2u) ? &sh_x[0][0] : &sh_w[0][0];
        uint lt = (sg_t & 1u) * 16u, lm = sg_m * 32u;
        #pragma unroll
        for (uint i = 0; i < 2u; i++)
            #pragma unroll
            for (uint j = 0; j < 4u; j++)
                simdgroup_store(acc[i][j], sc + (lt + i * 8u) * 64u + lm + j * 8u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_lo = min(cnt, 32u);
        for (uint idx = tid; idx < n_lo * 64u; idx += 256u) {
            uint r = idx >> 6, c = idx & 63u;
            if (m0 + c < M) {
                float v = (&sh_x[0][0])[idx];
                if (FC_HAS_RELU) v = clamped_relu2_f(v, relu_limit);
                out[(ulong)(t0 + r) * M + m0 + c] = v;
            }
        }
        if (cnt > 32u) {
            uint n_hi = cnt - 32u;
            for (uint idx = tid; idx < n_hi * 64u; idx += 256u) {
                uint r = idx >> 6, c = idx & 63u;
                if (m0 + c < M) {
                    float v = (&sh_w[0][0])[idx];
                    if (FC_HAS_RELU) v = clamped_relu2_f(v, relu_limit);
                    out[(ulong)(t0 + 32u + r) * M + m0 + c] = v;
                }
            }
        }
    }
}

kernel void mxfp4_grouped_sg32_k(
    device const MistMoePrefillTile *tiles [[buffer(0)]],
    device const float              *X     [[buffer(1)]],
    device float                    *out   [[buffer(2)]],
    constant uint                   &M     [[buffer(3)]],
    constant uint                   &K     [[buffer(4)]],
    constant float                  &relu_limit [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 64u;
    if (m0 >= M) return;
    MistMoePrefillTile tl = tiles[tgid.y];
    uint t0 = tl.t_start, cnt = tl.cnt;
    uint sg_t = simd_id >> 2, sg_m = simd_id & 3u;
    uint n_blocks = K >> 5, row_wb = K >> 1;

    threadgroup float sh_x[32][36];
    threadgroup float sh_w[64][36];
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 3, xc4 = (tid & 7u) << 2;
    bool vx = (xr < cnt);
    device const float *xp = vx ? (X + (ulong)(t0 + xr) * K + xc4) : X;

    uint wm = tid >> 2, ww = tid & 3u, mg = m0 + wm;
    bool vm = (mg < M);
    device const uchar *wr = vm ? (tl.w + (ulong)mg * row_wb + ww * 4u) : tl.w;
    device const uchar *sr = vm ? (tl.s + (ulong)mg * n_blocks) : tl.s;
    uint kb = ww << 3;

    for (uint blk = 0; blk < n_blocks; blk++) {
        *(threadgroup float4 *)(&sh_x[xr][xc4]) = vx ? *(device const float4 *)(xp + (blk << 5)) : float4(0.0f);
        if (vm) {
            uint word = *(device const uint *)(wr + blk * 16u);
            float4 lo, hi;
            e2m1_unpack8_exact(word, sr[blk], lo, hi);
            *(threadgroup float4 *)(&sh_w[wm][kb])      = lo;
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u]) = hi;
        } else {
            *(threadgroup float4 *)(&sh_w[wm][kb])      = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u]) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sh_x[sg_t * 16u + 0u][kk], 36u);
            simdgroup_load(a1, &sh_x[sg_t * 16u + 8u][kk], 36u);
            simdgroup_load(b0, &sh_w[sg_m * 16u + 0u][kk], 36u, ulong2(0, 0), true);
            simdgroup_load(b1, &sh_w[sg_m * 16u + 8u][kk], 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!FC_HAS_RELU && cnt == 32u && m0 + 64u <= M) {
        device float *C = out + (ulong)(t0 + sg_t * 16u) * M + (m0 + sg_m * 16u);
        simdgroup_store(acc[0][0], C, M);
        simdgroup_store(acc[0][1], C + 8u, M);
        simdgroup_store(acc[1][0], C + (ulong)8u * M, M);
        simdgroup_store(acc[1][1], C + (ulong)8u * M + 8u, M);
    } else {
        threadgroup float *sc = &sh_w[0][0];
        simdgroup_store(acc[0][0], sc + (sg_t * 16u + 0u) * 64u + sg_m * 16u + 0u, 64u);
        simdgroup_store(acc[0][1], sc + (sg_t * 16u + 0u) * 64u + sg_m * 16u + 8u, 64u);
        simdgroup_store(acc[1][0], sc + (sg_t * 16u + 8u) * 64u + sg_m * 16u + 0u, 64u);
        simdgroup_store(acc[1][1], sc + (sg_t * 16u + 8u) * 64u + sg_m * 16u + 8u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < cnt * 64u; idx += 256u) {
            uint r = idx >> 6, c = idx & 63u;
            if (m0 + c < M) {
                float v = sc[idx];
                if (FC_HAS_RELU) v = clamped_relu2_f(v, relu_limit);
                out[(ulong)(t0 + r) * M + m0 + c] = v;
            }
        }
    }
}

kernel void mxfp4_grouped_sg16_k(
    device const MistMoePrefillTile *tiles [[buffer(0)]],
    device const float              *X     [[buffer(1)]],
    device float                    *out   [[buffer(2)]],
    constant uint                   &M     [[buffer(3)]],
    constant uint                   &K     [[buffer(4)]],
    constant float                  &relu_limit [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 64u;
    if (m0 >= M) return;
    MistMoePrefillTile tl = tiles[tgid.y];
    uint t0 = tl.t_start, cnt = tl.cnt;
    uint n_blocks = K >> 5, row_wb = K >> 1;

    threadgroup float sh_x[16][36];
    threadgroup float sh_w[64][36];
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 3, xc4 = (tid & 7u) << 2;
    bool vx = (xr < cnt);
    device const float *xp = vx ? (X + (ulong)(t0 + xr) * K + xc4) : X;

    uint wm = tid >> 1, wh = (tid & 1u) << 1, mg = m0 + wm;
    bool vm = (mg < M);
    device const uchar *wr = vm ? (tl.w + (ulong)mg * row_wb + wh * 4u) : tl.w;
    device const uchar *sr = vm ? (tl.s + (ulong)mg * n_blocks) : tl.s;
    uint kb = wh << 3;

    for (uint blk = 0; blk < n_blocks; blk++) {
        *(threadgroup float4 *)(&sh_x[xr][xc4]) = vx ? *(device const float4 *)(xp + (blk << 5)) : float4(0.0f);
        if (vm) {
            uchar sc = sr[blk];
            uint2 w2 = *(device const uint2 *)(wr + blk * 16u);
            float4 a0, a1, a2, a3;
            e2m1_unpack8_exact(w2.x, sc, a0, a1);
            e2m1_unpack8_exact(w2.y, sc, a2, a3);
            *(threadgroup float4 *)(&sh_w[wm][kb + 0u])  = a0;
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u])  = a1;
            *(threadgroup float4 *)(&sh_w[wm][kb + 8u])  = a2;
            *(threadgroup float4 *)(&sh_w[wm][kb + 12u]) = a3;
        } else {
            *(threadgroup float4 *)(&sh_w[wm][kb + 0u])  = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u])  = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 8u])  = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 12u]) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sh_x[0u][kk], 36u);
            simdgroup_load(a1, &sh_x[8u][kk], 36u);
            simdgroup_load(b0, &sh_w[simd_id * 16u + 0u][kk], 36u, ulong2(0, 0), true);
            simdgroup_load(b1, &sh_w[simd_id * 16u + 8u][kk], 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!FC_HAS_RELU && cnt == 16u && m0 + 64u <= M) {
        device float *C = out + (ulong)t0 * M + (m0 + simd_id * 16u);
        simdgroup_store(acc[0][0], C, M);
        simdgroup_store(acc[0][1], C + 8u, M);
        simdgroup_store(acc[1][0], C + (ulong)8u * M, M);
        simdgroup_store(acc[1][1], C + (ulong)8u * M + 8u, M);
    } else {
        threadgroup float *sc = &sh_w[0][0];
        simdgroup_store(acc[0][0], sc + 0u * 64u + simd_id * 16u + 0u, 64u);
        simdgroup_store(acc[0][1], sc + 0u * 64u + simd_id * 16u + 8u, 64u);
        simdgroup_store(acc[1][0], sc + 8u * 64u + simd_id * 16u + 0u, 64u);
        simdgroup_store(acc[1][1], sc + 8u * 64u + simd_id * 16u + 8u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < cnt * 64u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            if (m0 + c < M) {
                float v = sc[idx];
                if (FC_HAS_RELU) v = clamped_relu2_f(v, relu_limit);
                out[(ulong)(t0 + r) * M + m0 + c] = v;
            }
        }
    }
}

kernel void mxfp4_grouped_sg8_k(
    device const MistMoePrefillTile *tiles [[buffer(0)]],
    device const float              *X     [[buffer(1)]],
    device float                    *out   [[buffer(2)]],
    constant uint                   &M     [[buffer(3)]],
    constant uint                   &K     [[buffer(4)]],
    constant float                  &relu_limit [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 64u;
    if (m0 >= M) return;
    MistMoePrefillTile tl = tiles[tgid.y];
    uint t0 = tl.t_start, cnt = tl.cnt;
    uint n_blocks = K >> 5, row_wb = K >> 1;

    threadgroup float sh_x[8][36];
    threadgroup float sh_w[64][36];
    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint xr = tid >> 3, xc4 = (tid & 7u) << 2;
    bool vx = (xr < cnt);
    device const float *xp = vx ? (X + (ulong)(t0 + xr) * K + xc4) : X;

    uint wm = tid >> 1, wh = (tid & 1u) << 1, mg = m0 + wm;
    bool vm = (mg < M);
    device const uchar *wr = vm ? (tl.w + (ulong)mg * row_wb + wh * 4u) : tl.w;
    device const uchar *sr = vm ? (tl.s + (ulong)mg * n_blocks) : tl.s;
    uint kb = wh << 3;

    for (uint blk = 0; blk < n_blocks; blk++) {
        if (tid < 64u) {
            *(threadgroup float4 *)(&sh_x[xr][xc4]) = vx ? *(device const float4 *)(xp + (blk << 5)) : float4(0.0f);
        }
        if (vm) {
            uchar sc = sr[blk];
            uint2 w2 = *(device const uint2 *)(wr + blk * 16u);
            float4 a0, a1, a2, a3;
            e2m1_unpack8_exact(w2.x, sc, a0, a1);
            e2m1_unpack8_exact(w2.y, sc, a2, a3);
            *(threadgroup float4 *)(&sh_w[wm][kb + 0u])  = a0;
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u])  = a1;
            *(threadgroup float4 *)(&sh_w[wm][kb + 8u])  = a2;
            *(threadgroup float4 *)(&sh_w[wm][kb + 12u]) = a3;
        } else {
            *(threadgroup float4 *)(&sh_w[wm][kb + 0u])  = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u])  = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 8u])  = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 12u]) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, b0, b1;
            simdgroup_load(a0, &sh_x[0u][kk], 36u);
            simdgroup_load(b0, &sh_w[simd_id * 16u + 0u][kk], 36u, ulong2(0, 0), true);
            simdgroup_load(b1, &sh_w[simd_id * 16u + 8u][kk], 36u, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a0, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!FC_HAS_RELU && cnt == 8u && m0 + 64u <= M) {
        device float *C = out + (ulong)t0 * M + (m0 + simd_id * 16u);
        simdgroup_store(acc0, C, M);
        simdgroup_store(acc1, C + 8u, M);
    } else {
        threadgroup float *sc = &sh_w[0][0];
        simdgroup_store(acc0, sc + simd_id * 16u + 0u, 64u);
        simdgroup_store(acc1, sc + simd_id * 16u + 8u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint idx = tid; idx < cnt * 64u; idx += 128u) {
            uint r = idx >> 6, c = idx & 63u;
            if (m0 + c < M) {
                float v = sc[idx];
                if (FC_HAS_RELU) v = clamped_relu2_f(v, relu_limit);
                out[(ulong)(t0 + r) * M + m0 + c] = v;
            }
        }
    }
}

// 13e. Hardware simdgroup_float8x8 Pezzulli-3bit MXFP4 GEMM
kernel void pezzulli_mxfp4_gemm_sg_k(
    device const uchar *W           [[buffer(0)]],
    device const uchar *S3          [[buffer(1)]],
    device const uint  *row_esc_off [[buffer(2)]],
    device const uint  *esc_blk_val [[buffer(3)]],
    device const float *X           [[buffer(4)]], // [B, K]
    device float       *out         [[buffer(5)]], // [B, M]
    constant uint      &M           [[buffer(6)]],
    constant uint      &K           [[buffer(7)]],
    constant uint      &B           [[buffer(8)]],
    constant uint      &w_off       [[buffer(9)]],
    constant uint      &base_scale  [[buffer(10)]],
    constant float     &relu_limit  [[buffer(11)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 32u;
    uint t0 = tgid.y * 32u;
    if (m0 >= M || t0 >= B) return;

    uint sg_t = simd_id >> 1;
    uint sg_m = simd_id & 1u;
    uint n_blocks = K >> 5;
    uint row_wb = K >> 1;
    uint s3_row_bytes = ((n_blocks + 7u) >> 3) * 3u;

    threadgroup float sh_x[32][33];
    threadgroup float sh_w[32][33];
    threadgroup float sh_sc[32];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint blk = 0; blk < n_blocks; blk++) {
        // Decode 32 row scales ONCE for this block (only 32 threads!)
        if (tid < 32u) {
            uint mg = m0 + tid;
            if (mg < M) {
                device const uchar *s3row = S3 + (ulong)mg * s3_row_bytes;
                uint g = blk >> 3;
                uint lane = blk & 7u;
                uint bits24 = uint(s3row[g*3]) | (uint(s3row[g*3+1]) << 8) | (uint(s3row[g*3+2]) << 16);
                uint code = (bits24 >> (lane * 3)) & 7u;
                uint sc_byte = base_scale + code;
                if (code == 7u) {
                    uint lo = row_esc_off[mg], hi = row_esc_off[mg + 1];
                    while (lo < hi) {
                        uint mid = (lo + hi) >> 1;
                        uint entry = esc_blk_val[mid];
                        uint eb = entry >> 8;
                        if (eb < blk) lo = mid + 1;
                        else if (eb > blk) hi = mid;
                        else { sc_byte = entry & 0xFFu; break; }
                    }
                }
                sh_sc[tid] = e8m0_to_f32(uchar(sc_byte));
            } else {
                sh_sc[tid] = 0.0f;
            }
        }
        uint k0 = blk << 5;
        for (uint p = 0; p < 8u; p++) {
            uint idx = tid + p * 128u;
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint tg_r = t0 + r;
            sh_x[r][c] = (tg_r < B) ? X[(ulong)tg_r * K + (k0 + c)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint p = 0; p < 4u; p++) {
            uint bidx = tid + p * 128u;
            uint m_loc = bidx >> 4;
            uint j = bidx & 15u;
            uint mg = m0 + m_loc;
            if (mg < M) {
                float sc = sh_sc[m_loc];
                uchar byte = W[w_off + (ulong)mg * row_wb + blk * 16u + j];
                sh_w[2u * j][m_loc]      = E2M1_LUT[byte & 0xFu] * sc;
                sh_w[2u * j + 1u][m_loc] = E2M1_LUT[byte >> 4]   * sc;
            } else {
                sh_w[2u * j][m_loc]      = 0.0f;
                sh_w[2u * j + 1u][m_loc] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sh_x[sg_t * 16u + 0u][kk], 33u);
            simdgroup_load(a1, &sh_x[sg_t * 16u + 8u][kk], 33u);
            simdgroup_load(b0, &sh_w[kk][sg_m * 16u + 0u], 33u);
            simdgroup_load(b1, &sh_w[kk][sg_m * 16u + 8u], 33u);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh_x[sg_t * 16u + 0u][sg_m * 16u + 0u], 33u);
    simdgroup_store(acc[0][1], &sh_x[sg_t * 16u + 0u][sg_m * 16u + 8u], 33u);
    simdgroup_store(acc[1][0], &sh_x[sg_t * 16u + 8u][sg_m * 16u + 0u], 33u);
    simdgroup_store(acc[1][1], &sh_x[sg_t * 16u + 8u][sg_m * 16u + 8u], 33u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = 0; p < 8u; p++) {
        uint idx = tid + p * 128u;
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint tg_r = t0 + r;
        uint mg = m0 + c;
        if (tg_r < B && mg < M) {
            float v = sh_x[r][c];
            if (relu_limit > 0.0f) {
                if (v <= 0.0f) v = 0.0f;
                else { float cl = relu_limit * tanh(v / relu_limit); v = cl * cl; }
            }
            out[(ulong)tg_r * M + mg] = v;
        }
    }
}

// 14. MoE Weighted Accumulate: dst[d] = sum_{k=0..topk-1} weights[k] * exp_outs[k*dim + d]
kernel void moe_accum_k(
    device const float *exp_outs [[buffer(0)]], // [topk, latent_dim]
    device const float *weights  [[buffer(1)]], // [topk]
    device float       *dst      [[buffer(2)]], // [latent_dim]
    constant uint      &dim      [[buffer(3)]],
    constant uint      &topk     [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= dim) return;
    float acc = 0.0f;
    for (uint k = 0; k < topk; k++) {
        acc += weights[k] * exp_outs[k * dim + gid];
    }
    dst[gid] = acc;
}

// 15. Metal FlashSampling Fused LM-Head (Greedy Argmax or Gumbel-Max, ZERO [V] logit write!)
// High-BW 2-row 128-bit `uint4` loads sharing `float4 x0, x1` across row pairs (300+ GB/s UMA)!
kernel void flash_sampling_lm_k(
    device const ushort *W       [[buffer(0)]], // [V, K] BF16
    device const float  *x       [[buffer(1)]], // [K]
    device float        *blk_max [[buffer(2)]], // [n_tg]
    device uint         *blk_idx [[buffer(3)]], // [n_tg]
    constant uint       &V       [[buffer(4)]],
    constant uint       &K       [[buffer(5)]],
    constant float      &inv_t   [[buffer(6)]], // 0 = greedy, >0 = Gumbel-Max
    constant uint       &seed    [[buffer(7)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    float local_best = -INFINITY;
    uint local_id = 0;
    uint K4 = K >> 2;
    device const float4 *x4 = (device const float4 *)x;
    for (uint r_off = 0; r_off < 8; r_off += 2) {
        uint r0 = tgid * 32 + simd_id * 8 + r_off;
        if (r0 >= V) break;
        uint r1 = r0 + 1;
        bool has1 = (r1 < V);
        device const uint4 *w0 = (device const uint4 *)(W + (ulong)r0 * K);
        device const uint4 *w1 = has1 ? (device const uint4 *)(W + (ulong)r1 * K) : w0;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint g = simd_lane; (g << 3) < K; g += 32) {
            uint k4 = g << 1;
            float4 xv0 = x4[k4];
            float4 xv1 = x4[k4 + 1];
            uint4 p0 = w0[g];
            float4 w0a = float4(as_type<float>((p0.x & 0xFFFFu) << 16), as_type<float>(p0.x & 0xFFFF0000u),
                                as_type<float>((p0.y & 0xFFFFu) << 16), as_type<float>(p0.y & 0xFFFF0000u));
            float4 w0b = float4(as_type<float>((p0.z & 0xFFFFu) << 16), as_type<float>(p0.z & 0xFFFF0000u),
                                as_type<float>((p0.w & 0xFFFFu) << 16), as_type<float>(p0.w & 0xFFFF0000u));
            acc0 += dot(w0a, xv0) + dot(w0b, xv1);
            if (has1) {
                uint4 p1 = w1[g];
                float4 w1a = float4(as_type<float>((p1.x & 0xFFFFu) << 16), as_type<float>(p1.x & 0xFFFF0000u),
                                    as_type<float>((p1.y & 0xFFFFu) << 16), as_type<float>(p1.y & 0xFFFF0000u));
                float4 w1b = float4(as_type<float>((p1.z & 0xFFFFu) << 16), as_type<float>(p1.z & 0xFFFF0000u),
                                    as_type<float>((p1.w & 0xFFFFu) << 16), as_type<float>(p1.w & 0xFFFF0000u));
                acc1 += dot(w1a, xv0) + dot(w1b, xv1);
            }
        }
        (void)K4;
        float logit0 = simd_sum(acc0);
        float logit1 = has1 ? simd_sum(acc1) : -INFINITY;
        if (simd_lane == 0) {
            float sc0 = logit0;
            if (inv_t > 0.0f) {
                uint h = (r0 * 0x9E3779B1u) ^ seed;
                h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
                float u = max(1e-7f, float(h & 0x00FFFFFFu) / 16777216.0f);
                sc0 = logit0 * inv_t - log(-log(u));
            }
            if (sc0 > local_best) { local_best = sc0; local_id = r0; }
            if (has1) {
                float sc1 = logit1;
                if (inv_t > 0.0f) {
                    uint h = (r1 * 0x9E3779B1u) ^ seed;
                    h ^= h >> 16; h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; h ^= h >> 16;
                    float u = max(1e-7f, float(h & 0x00FFFFFFu) / 16777216.0f);
                    sc1 = logit1 * inv_t - log(-log(u));
                }
                if (sc1 > local_best) { local_best = sc1; local_id = r1; }
            }
        }
    }
    threadgroup float sh_v[4];
    threadgroup uint  sh_i[4];
    if (simd_lane == 0) {
        sh_v[simd_id] = local_best;
        sh_i[simd_id] = local_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0 && simd_lane == 0) {
        float bv = sh_v[0];
        uint bi = sh_i[0];
        for (uint i = 1; i < 4; i++) {
            if (sh_v[i] > bv) { bv = sh_v[i]; bi = sh_i[i]; }
        }
        blk_max[tgid] = bv;
        blk_idx[tgid] = bi;
    }
}

// 16. High-BW 2-Row-Shared Batched BF16 GEMM (8 rows/TG, 128-bit uint4 W loads,
// shares X registers across 2 output rows AND W registers across up to 4 tokens; 100% bit-exact to bf16_gemv_k!)
// out[T, M] = X[T, K] * W[M, K]^T
kernel void bf16_gemm_batch_k(
    device const ushort *W   [[buffer(0)]],
    device const float  *X   [[buffer(1)]],
    device float        *out [[buffer(2)]],
    constant uint       &M   [[buffer(3)]],
    constant uint       &K   [[buffer(4)]],
    constant uint       &T   [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgid.x * 8u + simd_id * 2u;
    uint t0 = tgid.y * 4u;
    if (r0 >= M || t0 >= T) return;
    uint r1 = r0 + 1u;
    bool has_r1 = (r1 < M);
    uint tc = (FC_BATCH_B > 0u) ? FC_BATCH_B : min(4u, T - t0);
    device const ushort *w0 = W + (ulong)r0 * K;
    device const ushort *w1 = has_r1 ? (W + (ulong)r1 * K) : w0;
    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    uint k8 = K & ~7u;
    for (uint k = simd_lane * 8u; k < k8; k += 256u) {
        uint4 p0 = *(device const uint4 *)(w0 + k);
        float4 wa0 = float4(bf16_to_f32(p0.x & 0xFFFFu), bf16_to_f32(p0.x >> 16),
                            bf16_to_f32(p0.y & 0xFFFFu), bf16_to_f32(p0.y >> 16));
        float4 wb0 = float4(bf16_to_f32(p0.z & 0xFFFFu), bf16_to_f32(p0.z >> 16),
                            bf16_to_f32(p0.w & 0xFFFFu), bf16_to_f32(p0.w >> 16));
        float4 wa1 = float4(0.0f), wb1 = float4(0.0f);
        if (has_r1) {
            uint4 p1 = *(device const uint4 *)(w1 + k);
            wa1 = float4(bf16_to_f32(p1.x & 0xFFFFu), bf16_to_f32(p1.x >> 16),
                         bf16_to_f32(p1.y & 0xFFFFu), bf16_to_f32(p1.y >> 16));
            wb1 = float4(bf16_to_f32(p1.z & 0xFFFFu), bf16_to_f32(p1.z >> 16),
                         bf16_to_f32(p1.w & 0xFFFFu), bf16_to_f32(p1.w >> 16));
        }
        {
            device const float *x0 = X + (ulong)(t0 + 0u) * K + k;
            float4 xl = *(device const float4 *)(x0);
            float4 xh = *(device const float4 *)(x0 + 4);
            a0_0 += dot(wa0, xl) + dot(wb0, xh);
            if (has_r1) a1_0 += dot(wa1, xl) + dot(wb1, xh);
        }
        if (tc > 1u) {
            device const float *x1 = X + (ulong)(t0 + 1u) * K + k;
            float4 xl = *(device const float4 *)(x1);
            float4 xh = *(device const float4 *)(x1 + 4);
            a0_1 += dot(wa0, xl) + dot(wb0, xh);
            if (has_r1) a1_1 += dot(wa1, xl) + dot(wb1, xh);
        }
        if (tc > 2u) {
            device const float *x2 = X + (ulong)(t0 + 2u) * K + k;
            float4 xl = *(device const float4 *)(x2);
            float4 xh = *(device const float4 *)(x2 + 4);
            a0_2 += dot(wa0, xl) + dot(wb0, xh);
            if (has_r1) a1_2 += dot(wa1, xl) + dot(wb1, xh);
        }
        if (tc > 3u) {
            device const float *x3 = X + (ulong)(t0 + 3u) * K + k;
            float4 xl = *(device const float4 *)(x3);
            float4 xh = *(device const float4 *)(x3 + 4);
            a0_3 += dot(wa0, xl) + dot(wb0, xh);
            if (has_r1) a1_3 += dot(wa1, xl) + dot(wb1, xh);
        }
    }
    for (uint k = k8 + simd_lane; k < K; k += 32u) {
        float wv0 = bf16_to_f32(w0[k]);
        float wv1 = has_r1 ? bf16_to_f32(w1[k]) : 0.0f;
        float xv0 = X[(ulong)(t0 + 0u) * K + k];
        a0_0 += wv0 * xv0;
        if (has_r1) a1_0 += wv1 * xv0;
        if (tc > 1u) {
            float xv1 = X[(ulong)(t0 + 1u) * K + k];
            a0_1 += wv0 * xv1;
            if (has_r1) a1_1 += wv1 * xv1;
        }
        if (tc > 2u) {
            float xv2 = X[(ulong)(t0 + 2u) * K + k];
            a0_2 += wv0 * xv2;
            if (has_r1) a1_2 += wv1 * xv2;
        }
        if (tc > 3u) {
            float xv3 = X[(ulong)(t0 + 3u) * K + k];
            a0_3 += wv0 * xv3;
            if (has_r1) a1_3 += wv1 * xv3;
        }
    }
    a0_0 = simd_sum(a0_0);
    if (tc > 1u) a0_1 = simd_sum(a0_1);
    if (tc > 2u) a0_2 = simd_sum(a0_2);
    if (tc > 3u) a0_3 = simd_sum(a0_3);
    if (has_r1) {
        a1_0 = simd_sum(a1_0);
        if (tc > 1u) a1_1 = simd_sum(a1_1);
        if (tc > 2u) a1_2 = simd_sum(a1_2);
        if (tc > 3u) a1_3 = simd_sum(a1_3);
    }
    if (simd_lane == 0u) {
        out[(ulong)(t0 + 0u) * M + r0] = a0_0;
        if (tc > 1u) out[(ulong)(t0 + 1u) * M + r0] = a0_1;
        if (tc > 2u) out[(ulong)(t0 + 2u) * M + r0] = a0_2;
        if (tc > 3u) out[(ulong)(t0 + 3u) * M + r0] = a0_3;
        if (has_r1) {
            out[(ulong)(t0 + 0u) * M + r1] = a1_0;
            if (tc > 1u) out[(ulong)(t0 + 1u) * M + r1] = a1_1;
            if (tc > 2u) out[(ulong)(t0 + 2u) * M + r1] = a1_2;
            if (tc > 3u) out[(ulong)(t0 + 3u) * M + r1] = a1_3;
        }
    }
}

// 16b. High-BW 4-Row-Shared Batched BF16 GEMM (16 rows/TG, native bfloat4 loads,
// shares X[0..3] across 4 output rows -> ~320 GB/s on T=3..4 large matrices; 100% bit-exact to bf16_gemv_k!)
kernel void bf16_gemm_batch_4r_k(
    device const ushort *W   [[buffer(0)]],
    device const float  *X   [[buffer(1)]],
    device float        *out [[buffer(2)]],
    constant uint       &M   [[buffer(3)]],
    constant uint       &K   [[buffer(4)]],
    constant uint       &T   [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r0 = tgid.x * 16u + simd_id * 4u;
    uint t0 = tgid.y * 4u;
    if (r0 >= M || t0 >= T) return;
    bool has_r1 = (r0 + 1u < M);
    bool has_r2 = (r0 + 2u < M);
    bool has_r3 = (r0 + 3u < M);
    uint tc = (FC_BATCH_B > 0u) ? FC_BATCH_B : min(4u, T - t0);
    device const ushort *w0 = W + (ulong)r0 * K;
    device const ushort *w1 = has_r1 ? (w0 + K) : w0;
    device const ushort *w2 = has_r2 ? (w1 + K) : w0;
    device const ushort *w3 = has_r3 ? (w2 + K) : w0;

    float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
    float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
    float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f;
    float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f;

    uint k8 = K & ~7u;
    device const float *xb0 = X + (ulong)(t0 + 0u) * K;
    device const float *xb1 = (tc > 1u) ? (X + (ulong)(t0 + 1u) * K) : xb0;
    device const float *xb2 = (tc > 2u) ? (X + (ulong)(t0 + 2u) * K) : xb0;
    device const float *xb3 = (tc > 3u) ? (X + (ulong)(t0 + 3u) * K) : xb0;

    if (has_r3) {
        for (uint k = simd_lane * 8u; k < k8; k += 256u) {
            float4 xl0 = *(device const float4 *)(xb0 + k), xh0 = *(device const float4 *)(xb0 + k + 4u);
            float4 xl1 = (tc > 1u) ? *(device const float4 *)(xb1 + k) : float4(0.0f);
            float4 xh1 = (tc > 1u) ? *(device const float4 *)(xb1 + k + 4u) : float4(0.0f);
            float4 xl2 = (tc > 2u) ? *(device const float4 *)(xb2 + k) : float4(0.0f);
            float4 xh2 = (tc > 2u) ? *(device const float4 *)(xb2 + k + 4u) : float4(0.0f);
            float4 xl3 = (tc > 3u) ? *(device const float4 *)(xb3 + k) : float4(0.0f);
            float4 xh3 = (tc > 3u) ? *(device const float4 *)(xb3 + k + 4u) : float4(0.0f);
            float4 wa, wb;
            wa = load_bf16x4_to_f32(w0 + k); wb = load_bf16x4_to_f32(w0 + k + 4u);
            a0_0 += dot(wa, xl0) + dot(wb, xh0);
            if (tc > 1u) a0_1 += dot(wa, xl1) + dot(wb, xh1);
            if (tc > 2u) a0_2 += dot(wa, xl2) + dot(wb, xh2);
            if (tc > 3u) a0_3 += dot(wa, xl3) + dot(wb, xh3);

            wa = load_bf16x4_to_f32(w1 + k); wb = load_bf16x4_to_f32(w1 + k + 4u);
            a1_0 += dot(wa, xl0) + dot(wb, xh0);
            if (tc > 1u) a1_1 += dot(wa, xl1) + dot(wb, xh1);
            if (tc > 2u) a1_2 += dot(wa, xl2) + dot(wb, xh2);
            if (tc > 3u) a1_3 += dot(wa, xl3) + dot(wb, xh3);

            wa = load_bf16x4_to_f32(w2 + k); wb = load_bf16x4_to_f32(w2 + k + 4u);
            a2_0 += dot(wa, xl0) + dot(wb, xh0);
            if (tc > 1u) a2_1 += dot(wa, xl1) + dot(wb, xh1);
            if (tc > 2u) a2_2 += dot(wa, xl2) + dot(wb, xh2);
            if (tc > 3u) a2_3 += dot(wa, xl3) + dot(wb, xh3);

            wa = load_bf16x4_to_f32(w3 + k); wb = load_bf16x4_to_f32(w3 + k + 4u);
            a3_0 += dot(wa, xl0) + dot(wb, xh0);
            if (tc > 1u) a3_1 += dot(wa, xl1) + dot(wb, xh1);
            if (tc > 2u) a3_2 += dot(wa, xl2) + dot(wb, xh2);
            if (tc > 3u) a3_3 += dot(wa, xl3) + dot(wb, xh3);
        }
    } else {
        for (uint k = simd_lane * 8u; k < k8; k += 256u) {
            float4 xl0 = *(device const float4 *)(xb0 + k), xh0 = *(device const float4 *)(xb0 + k + 4u);
            float4 xl1 = (tc > 1u) ? *(device const float4 *)(xb1 + k) : float4(0.0f);
            float4 xh1 = (tc > 1u) ? *(device const float4 *)(xb1 + k + 4u) : float4(0.0f);
            float4 xl2 = (tc > 2u) ? *(device const float4 *)(xb2 + k) : float4(0.0f);
            float4 xh2 = (tc > 2u) ? *(device const float4 *)(xb2 + k + 4u) : float4(0.0f);
            float4 xl3 = (tc > 3u) ? *(device const float4 *)(xb3 + k) : float4(0.0f);
            float4 xh3 = (tc > 3u) ? *(device const float4 *)(xb3 + k + 4u) : float4(0.0f);
            float4 wa, wb;
            wa = load_bf16x4_to_f32(w0 + k); wb = load_bf16x4_to_f32(w0 + k + 4u);
            a0_0 += dot(wa, xl0) + dot(wb, xh0);
            if (tc > 1u) a0_1 += dot(wa, xl1) + dot(wb, xh1);
            if (tc > 2u) a0_2 += dot(wa, xl2) + dot(wb, xh2);
            if (tc > 3u) a0_3 += dot(wa, xl3) + dot(wb, xh3);
            if (has_r1) {
                wa = load_bf16x4_to_f32(w1 + k); wb = load_bf16x4_to_f32(w1 + k + 4u);
                a1_0 += dot(wa, xl0) + dot(wb, xh0);
                if (tc > 1u) a1_1 += dot(wa, xl1) + dot(wb, xh1);
                if (tc > 2u) a1_2 += dot(wa, xl2) + dot(wb, xh2);
                if (tc > 3u) a1_3 += dot(wa, xl3) + dot(wb, xh3);
            }
            if (has_r2) {
                wa = load_bf16x4_to_f32(w2 + k); wb = load_bf16x4_to_f32(w2 + k + 4u);
                a2_0 += dot(wa, xl0) + dot(wb, xh0);
                if (tc > 1u) a2_1 += dot(wa, xl1) + dot(wb, xh1);
                if (tc > 2u) a2_2 += dot(wa, xl2) + dot(wb, xh2);
                if (tc > 3u) a2_3 += dot(wa, xl3) + dot(wb, xh3);
            }
        }
    }
    for (uint k = k8 + simd_lane; k < K; k += 32u) {
        float wv0 = bf16_to_f32(w0[k]);
        float wv1 = has_r1 ? bf16_to_f32(w1[k]) : 0.0f;
        float wv2 = has_r2 ? bf16_to_f32(w2[k]) : 0.0f;
        float wv3 = has_r3 ? bf16_to_f32(w3[k]) : 0.0f;
        float xv0 = xb0[k];
        a0_0 += wv0 * xv0; if (has_r1) a1_0 += wv1 * xv0; if (has_r2) a2_0 += wv2 * xv0; if (has_r3) a3_0 += wv3 * xv0;
        if (tc > 1u) { float xv1 = xb1[k]; a0_1 += wv0 * xv1; if (has_r1) a1_1 += wv1 * xv1; if (has_r2) a2_1 += wv2 * xv1; if (has_r3) a3_1 += wv3 * xv1; }
        if (tc > 2u) { float xv2 = xb2[k]; a0_2 += wv0 * xv2; if (has_r1) a1_2 += wv1 * xv2; if (has_r2) a2_2 += wv2 * xv2; if (has_r3) a3_2 += wv3 * xv2; }
        if (tc > 3u) { float xv3 = xb3[k]; a0_3 += wv0 * xv3; if (has_r1) a1_3 += wv1 * xv3; if (has_r2) a2_3 += wv2 * xv3; if (has_r3) a3_3 += wv3 * xv3; }
    }
    a0_0 = simd_sum(a0_0); if (tc > 1u) a0_1 = simd_sum(a0_1); if (tc > 2u) a0_2 = simd_sum(a0_2); if (tc > 3u) a0_3 = simd_sum(a0_3);
    if (has_r1) { a1_0 = simd_sum(a1_0); if (tc > 1u) a1_1 = simd_sum(a1_1); if (tc > 2u) a1_2 = simd_sum(a1_2); if (tc > 3u) a1_3 = simd_sum(a1_3); }
    if (has_r2) { a2_0 = simd_sum(a2_0); if (tc > 1u) a2_1 = simd_sum(a2_1); if (tc > 2u) a2_2 = simd_sum(a2_2); if (tc > 3u) a2_3 = simd_sum(a2_3); }
    if (has_r3) { a3_0 = simd_sum(a3_0); if (tc > 1u) a3_1 = simd_sum(a3_1); if (tc > 2u) a3_2 = simd_sum(a3_2); if (tc > 3u) a3_3 = simd_sum(a3_3); }
    if (simd_lane == 0u) {
        out[(ulong)(t0 + 0u) * M + r0] = a0_0;
        if (tc > 1u) out[(ulong)(t0 + 1u) * M + r0] = a0_1;
        if (tc > 2u) out[(ulong)(t0 + 2u) * M + r0] = a0_2;
        if (tc > 3u) out[(ulong)(t0 + 3u) * M + r0] = a0_3;
        if (has_r1) {
            out[(ulong)(t0 + 0u) * M + r0 + 1u] = a1_0;
            if (tc > 1u) out[(ulong)(t0 + 1u) * M + r0 + 1u] = a1_1;
            if (tc > 2u) out[(ulong)(t0 + 2u) * M + r0 + 1u] = a1_2;
            if (tc > 3u) out[(ulong)(t0 + 3u) * M + r0 + 1u] = a1_3;
        }
        if (has_r2) {
            out[(ulong)(t0 + 0u) * M + r0 + 2u] = a2_0;
            if (tc > 1u) out[(ulong)(t0 + 1u) * M + r0 + 2u] = a2_1;
            if (tc > 2u) out[(ulong)(t0 + 2u) * M + r0 + 2u] = a2_2;
            if (tc > 3u) out[(ulong)(t0 + 3u) * M + r0 + 2u] = a2_3;
        }
        if (has_r3) {
            out[(ulong)(t0 + 0u) * M + r0 + 3u] = a3_0;
            if (tc > 1u) out[(ulong)(t0 + 1u) * M + r0 + 3u] = a3_1;
            if (tc > 2u) out[(ulong)(t0 + 2u) * M + r0 + 3u] = a3_2;
            if (tc > 3u) out[(ulong)(t0 + 3u) * M + r0 + 3u] = a3_3;
        }
    }
}
// 17. Hardware simdgroup_float8x8 BF16 GEMM for Metal Batched Prefill (100% L-Exact F32 MMA!)
// out[T, M] = X[T, K] * W_bf16[M, K]^T
// Tile: 32 (T) x 32 (M) x 32 (K), 4 simdgroups (128 threads), 8 KiB shared memory.
kernel void bf16_gemm_sg_k(
    device const ushort *W   [[buffer(0)]],
    device const float  *X   [[buffer(1)]],
    device float        *out [[buffer(2)]],
    constant uint       &M   [[buffer(3)]],
    constant uint       &K   [[buffer(4)]],
    constant uint       &T   [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 32u;
    uint t0 = tgid.y * 32u;
    if (m0 >= M || t0 >= T) return;

    uint sg_t = simd_id >> 1; // 0..1
    uint sg_m = simd_id & 1u; // 0..1

    threadgroup float sh_x[32][33];
    threadgroup float sh_w[32][33]; // stored transposed [k_loc][m_loc], +1 pad avoids bank conflicts!

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0; k0 < K; k0 += 32u) {
        // Cooperatively load X[t0..t0+32, k0..k0+32] & W[m0..m0+32, k0..k0+32] (coalesced!)
        for (uint p = 0; p < 8u; p++) {
            uint idx = tid + p * 128u;
            uint r = idx >> 5;
            uint c = idx & 31u;
            uint tg_r = t0 + r;
            uint kg = k0 + c;
            sh_x[r][c] = (tg_r < T && kg < K) ? X[(ulong)tg_r * K + kg] : 0.0f;

            uint mg = m0 + r;
            sh_w[c][r] = (mg < M && kg < K) ? bf16_to_f32(W[(ulong)mg * K + kg]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < 32u; kk += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sh_x[sg_t * 16u + 0u][kk], 33u);
            simdgroup_load(a1, &sh_x[sg_t * 16u + 8u][kk], 33u);
            simdgroup_load(b0, &sh_w[kk][sg_m * 16u + 0u], 33u);
            simdgroup_load(b1, &sh_w[kk][sg_m * 16u + 8u], 33u);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store 32x32 tile through sh_x for exact arbitrary-bounds writeback
    simdgroup_store(acc[0][0], &sh_x[sg_t * 16u + 0u][sg_m * 16u + 0u], 33u);
    simdgroup_store(acc[0][1], &sh_x[sg_t * 16u + 0u][sg_m * 16u + 8u], 33u);
    simdgroup_store(acc[1][0], &sh_x[sg_t * 16u + 8u][sg_m * 16u + 0u], 33u);
    simdgroup_store(acc[1][1], &sh_x[sg_t * 16u + 8u][sg_m * 16u + 8u], 33u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint p = 0; p < 8u; p++) {
        uint idx = tid + p * 128u;
        uint r = idx >> 5;
        uint c = idx & 31u;
        uint tg_r = t0 + r;
        uint mg = m0 + c;
        if (tg_r < T && mg < M) {
            out[(ulong)tg_r * M + mg] = sh_x[r][c];
        }
    }
}

// 17b. Multi-Warp 64(T) x 64(M) x 16(K) BF16 GEMM (100% Bit-Exact Strict IEEE-754 F32 MMA!)
// 8.0 KiB TG memory (4x TG residency/core!), 1 float4 X-load + 1 bfloat4 W-load per thread,
// row-major sh_w[64][16] + hardware simdgroup_load(transpose=true), direct full-tile simdgroup_store!
kernel void bf16_gemm_sg64_k(
    device const ushort *W   [[buffer(0)]],
    device const float  *X   [[buffer(1)]],
    device float        *out [[buffer(2)]],
    constant uint       &M   [[buffer(3)]],
    constant uint       &K   [[buffer(4)]],
    constant uint       &T   [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint m0 = tgid.x * 64u;
    uint t0 = tgid.y * 64u;
    if (m0 >= M || t0 >= T) return;

    uint sg_t = simd_id >> 1; // 0..3 -> 16 T-rows per simdgroup
    uint sg_m = simd_id & 1u; // 0..1 -> 32 M-cols per simdgroup

    threadgroup float sh_x[64][16];
    threadgroup float sh_w[64][16];

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++) {
        #pragma unroll
        for (uint j = 0; j < 4u; j++) {
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    uint r  = tid >> 2;        // 0..63
    uint c4 = (tid & 3u) << 2; // 0, 4, 8, 12
    bool full_tile = (t0 + 64u <= T) && (m0 + 64u <= M) && ((K & 15u) == 0u);

    if (full_tile) {
        device const float  *xp = X + (ulong)(t0 + r) * K + c4;
        device const ushort *wp = W + (ulong)(m0 + r) * K + c4;
        for (uint k0 = 0; k0 < K; k0 += 16u) {
            *(threadgroup float4 *)(&sh_x[r][c4]) = *(device const float4 *)(xp + k0);
            *(threadgroup float4 *)(&sh_w[r][c4]) = load_bf16x4_to_f32(wp + k0);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 16u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &sh_x[sg_t * 16u + 0u][kk], 16u);
                simdgroup_load(a1, &sh_x[sg_t * 16u + 8u][kk], 16u);
                simdgroup_load(b0, &sh_w[sg_m * 32u + 0u][kk],  16u, ulong2(0, 0), true);
                simdgroup_load(b1, &sh_w[sg_m * 32u + 8u][kk],  16u, ulong2(0, 0), true);
                simdgroup_load(b2, &sh_w[sg_m * 32u + 16u][kk], 16u, ulong2(0, 0), true);
                simdgroup_load(b3, &sh_w[sg_m * 32u + 24u][kk], 16u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
                simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
                simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
                simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device float *C = out + (ulong)(t0 + sg_t * 16u) * M + (m0 + sg_m * 32u);
        #pragma unroll
        for (uint i = 0; i < 2u; i++) {
            #pragma unroll
            for (uint j = 0; j < 4u; j++) {
                simdgroup_store(acc[i][j], C + (ulong)(i * 8u) * M + j * 8u, M);
            }
        }
    } else {
        uint tg_r = t0 + r;
        uint mg_load = m0 + r;
        for (uint k0 = 0; k0 < K; k0 += 16u) {
            uint kg = k0 + c4;
            if (tg_r < T && kg + 4u <= K) {
                *(threadgroup float4 *)(&sh_x[r][c4]) = *(device const float4 *)(X + (ulong)tg_r * K + kg);
            } else {
                for (uint j = 0; j < 4u; j++) {
                    sh_x[r][c4 + j] = (tg_r < T && kg + j < K) ? X[(ulong)tg_r * K + kg + j] : 0.0f;
                }
            }
            if (mg_load < M && kg + 4u <= K) {
                *(threadgroup float4 *)(&sh_w[r][c4]) = load_bf16x4_to_f32(W + (ulong)mg_load * K + kg);
            } else {
                for (uint j = 0; j < 4u; j++) {
                    sh_w[r][c4 + j] = (mg_load < M && kg + j < K) ? bf16_to_f32(W[(ulong)mg_load * K + kg + j]) : 0.0f;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint kk = 0; kk < 16u; kk += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &sh_x[sg_t * 16u + 0u][kk], 16u);
                simdgroup_load(a1, &sh_x[sg_t * 16u + 8u][kk], 16u);
                simdgroup_load(b0, &sh_w[sg_m * 32u + 0u][kk],  16u, ulong2(0, 0), true);
                simdgroup_load(b1, &sh_w[sg_m * 32u + 8u][kk],  16u, ulong2(0, 0), true);
                simdgroup_load(b2, &sh_w[sg_m * 32u + 16u][kk], 16u, ulong2(0, 0), true);
                simdgroup_load(b3, &sh_w[sg_m * 32u + 24u][kk], 16u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
                simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
                simdgroup_multiply_accumulate(acc[0][2], a0, b2, acc[0][2]);
                simdgroup_multiply_accumulate(acc[0][3], a0, b3, acc[0][3]);
                simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
                simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
                simdgroup_multiply_accumulate(acc[1][2], a1, b2, acc[1][2]);
                simdgroup_multiply_accumulate(acc[1][3], a1, b3, acc[1][3]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // 2-half writeback reusing sh_x (16x64) + sh_w (16x64) = 32x64 per pass!
        for (uint half_t = 0; half_t < 2u; half_t++) {
            if ((sg_t >> 1) == half_t) {
                threadgroup float *sc = ((sg_t & 1u) == 0u) ? &sh_x[0][0] : &sh_w[0][0];
                uint lm = sg_m * 32u;
                #pragma unroll
                for (uint i = 0; i < 2u; i++) {
                    #pragma unroll
                    for (uint j = 0; j < 4u; j++) {
                        simdgroup_store(acc[i][j], sc + (i * 8u) * 64u + lm + j * 8u, 64u);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = 0; p < 4u; p++) {
                uint idx = tid + p * 256u; // 0..1023 = 16 x 64
                uint rr = idx >> 6, cc = idx & 63u;
                uint mg = m0 + cc;
                if (mg < M) {
                    uint tg_r0 = t0 + half_t * 32u + rr;
                    uint tg_r1 = tg_r0 + 16u;
                    if (tg_r0 < T) out[(ulong)tg_r0 * M + mg] = (&sh_x[0][0])[idx];
                    if (tg_r1 < T) out[(ulong)tg_r1 * M + mg] = (&sh_w[0][0])[idx];
                }
            }
            if (half_t == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 400) && defined(__HAVE_TENSOR__)
// 17c. Apple10 / M5 Metal 4 MPP Neural Accelerator (NAX) 64(T) x 64(M) BF16 GEMM.
// Executes native F32 (X) x BF16 (W^T) -> F32 (out) with `relaxed_precision = false`,
// eliminating manual BF16 unpacking and threadgroup staging.
// Grid: ((M+63)/64, (T+63)/64, 1), Threads: (128, 1, 1) (4 simdgroups).
kernel void bf16_gemm_nax_k(
    device bfloat *W   [[buffer(0)]],
    device float  *X   [[buffer(1)]],
    device float  *out [[buffer(2)]],
    constant uint &M   [[buffer(3)]],
    constant uint &K   [[buffer(4)]],
    constant uint &T   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    int m0 = (int)(tgid.x * 64u);
    int t0 = (int)(tgid.y * 64u);
    if (m0 >= (int)M || t0 >= (int)T) return;

    auto tX = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        X, dextents<int32_t, 2>((int)K, (int)T));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        W, dextents<int32_t, 2>((int)K, (int)M));
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>((int)M, (int)T));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        64, 64, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    if (t0 + 64 <= (int)T && m0 + 64 <= (int)M) {
        auto sX = tX.slice<dynamic_extent, 64>(0, t0);
        auto sW = tW.slice<dynamic_extent, 64>(0, m0);
        auto sOut = tOut.slice<64, 64>(m0, t0);
        op.run(sX, sW, sOut);
    } else {
        auto sX = tX.slice(0, t0);
        auto sW = tW.slice(0, m0);
        auto sOut = tOut.slice(m0, t0);
        op.run(sX, sW, sOut);
    }
}

// 17d. Apple10 / M5 Metal 4 MPP Neural Accelerator (NAX) 32(T) x 32(M) BF16 GEMM
// for medium prefill batches (16 <= T < 32 or M < 64).
// Grid: ((M+31)/32, (T+31)/32, 1), Threads: (128, 1, 1) (4 simdgroups).
kernel void bf16_gemm_nax32_k(
    device bfloat *W   [[buffer(0)]],
    device float  *X   [[buffer(1)]],
    device float  *out [[buffer(2)]],
    constant uint &M   [[buffer(3)]],
    constant uint &K   [[buffer(4)]],
    constant uint &T   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]]
) {
    int m0 = (int)(tgid.x * 32u);
    int t0 = (int)(tgid.y * 32u);
    if (m0 >= (int)M || t0 >= (int)T) return;

    auto tX = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        X, dextents<int32_t, 2>((int)K, (int)T));
    auto tW = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(
        W, dextents<int32_t, 2>((int)K, (int)M));
    auto tOut = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
        out, dextents<int32_t, 2>((int)M, (int)T));

    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        32, 32, static_cast<int>(dynamic_extent), false, true, false,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply);
    mpp::tensor_ops::matmul2d<desc, execution_simdgroups<4>> op;

    if (t0 + 32 <= (int)T && m0 + 32 <= (int)M) {
        auto sX = tX.slice<dynamic_extent, 32>(0, t0);
        auto sW = tW.slice<dynamic_extent, 32>(0, m0);
        auto sOut = tOut.slice<32, 32>(m0, t0);
        op.run(sX, sW, sOut);
    } else {
        auto sX = tX.slice(0, t0);
        auto sW = tW.slice(0, m0);
        auto sOut = tOut.slice(m0, t0);
        op.run(sX, sW, sOut);
    }
}
#endif

// 18. Fused MTP RMSNorm + Concat: out[ti, 2*dim] = [rms_norm(e[ti]), rms_norm(h[ti])] (or swapped)
kernel void rms_norm_concat_k(
    device const float *e      [[buffer(0)]], // [T, dim]
    device const float *h      [[buffer(1)]], // [T, dim]
    device const float *norm_e [[buffer(2)]], // [dim]
    device const float *norm_h [[buffer(3)]], // [dim]
    device float       *out    [[buffer(4)]], // [T, 2*dim]
    constant float     &eps    [[buffer(5)]],
    constant uint      &dim    [[buffer(6)]],
    constant uint      &e_first [[buffer(7)]],
    uint ti        [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device const float *et = e + (ulong)ti * dim;
    device const float *ht = h + (ulong)ti * dim;
    float se = 0.0f, sh = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float ve = et[d];
        float vh = ht[d];
        se += ve * ve;
        sh += vh * vh;
    }
    se = simd_sum(se);
    sh = simd_sum(sh);
    threadgroup float red_e[8];
    threadgroup float red_h[8];
    if (simd_lane == 0) {
        red_e[simd_id] = se;
        red_h[simd_id] = sh;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float te = 0.0f, th = 0.0f;
        for (uint i = 0; i < 8; i++) { te += red_e[i]; th += red_h[i]; }
        red_e[0] = rsqrt(te / float(dim) + eps);
        red_h[0] = rsqrt(th / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_e = red_e[0];
    float inv_h = red_h[0];
    device float *ot = out + (ulong)ti * (2u * dim);
    uint e_off = (e_first != 0) ? 0u : dim;
    uint h_off = (e_first != 0) ? dim : 0u;
    for (uint d = tid; d < dim; d += 256) {
        ot[e_off + d] = et[d] * inv_e * norm_e[d];
        ot[h_off + d] = ht[d] * inv_h * norm_h[d];
    }
}

// 19. Batched Wide-Residual Read + RMSNorm (+ optional pre-norm hidden capture for MTP!)
kernel void wide_read_rmsnorm_batch_k(
    device const float *streams  [[buffer(0)]], // [T, 3, dim]
    device const float *norm_w   [[buffer(1)]], // [dim]
    device float       *out      [[buffer(2)]], // [T, dim]
    device float       *pre_out  [[buffer(3)]], // [T, dim] (only written if write_pre != 0)
    constant float     &r0       [[buffer(4)]],
    constant float     &r1       [[buffer(5)]],
    constant float     &r2       [[buffer(6)]],
    constant float     &eps      [[buffer(7)]],
    constant uint      &dim      [[buffer(8)]],
    constant uint      &write_pre [[buffer(9)]],
    uint ti        [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device const float *st = streams + (ulong)ti * (3u * dim);
    device float *ot = out + (ulong)ti * dim;
    device float *pt = pre_out + (ulong)ti * dim;
    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = r0 * st[d] + r1 * st[dim + d] + r2 * st[2u * dim + d];
        ot[d] = v;
        if (write_pre != 0) pt[d] = v;
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sh[8];
    if (simd_lane == 0) sh[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += sh[i];
        sh[0] = rsqrt(tot / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];
    for (uint d = tid; d < dim; d += 256) {
        ot[d] = ot[d] * inv_rms * norm_w[d];
    }
}

// 20. Batched Wide-Residual Write (3 streams x T tokens in 1 pass!)
kernel void wide_write_fused_batch_k(
    device float       *streams [[buffer(0)]], // [T, 3, dim]
    device const float *update  [[buffer(1)]], // [T, dim]
    constant float     &ret0    [[buffer(2)]],
    constant float     &ret1    [[buffer(3)]],
    constant float     &ret2    [[buffer(4)]],
    constant float     &w0      [[buffer(5)]],
    constant float     &w1      [[buffer(6)]],
    constant float     &w2      [[buffer(7)]],
    constant uint      &dim     [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint ti = gid.y;
    if (d >= dim) return;
    device float *st = streams + (ulong)ti * (3u * dim);
    float u = update[(ulong)ti * dim + d];
    st[d]           = ret0 * st[d]           + w0 * u;
    st[dim + d]     = ret1 * st[dim + d]     + w1 * u;
    st[2u * dim + d] = ret2 * st[2u * dim + d] + w2 * u;
}

// 21. Batched RMSNorm (T threadgroups x 256 threads)
kernel void rms_norm_batch_k(
    device const float *x   [[buffer(0)]], // [T, dim]
    device const float *w   [[buffer(1)]], // [dim]
    device float       *out [[buffer(2)]], // [T, dim]
    constant float     &eps [[buffer(3)]],
    constant uint      &dim [[buffer(4)]],
    uint ti        [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device const float *xt = x + (ulong)ti * dim;
    device float *ot = out + (ulong)ti * dim;
    float sum_sq = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float v = xt[d];
        sum_sq += v * v;
    }
    sum_sq = simd_sum(sum_sq);
    threadgroup float sh[8];
    if (simd_lane == 0) sh[simd_id] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += sh[i];
        sh[0] = rsqrt(tot / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = sh[0];
    for (uint d = tid; d < dim; d += 256) {
        ot[d] = xt[d] * inv_rms * w[d];
    }
}

// 22. Batched LayerNorm (T threadgroups x 256 threads, supports out_off via buffer offset)
kernel void layer_norm_batch_k(
    device const float *x   [[buffer(0)]], // [T, dim]
    device const float *w   [[buffer(1)]], // [dim]
    device const float *b   [[buffer(2)]], // [dim]
    device float       *out [[buffer(3)]], // [T, dim]
    constant float     &eps [[buffer(4)]],
    constant uint      &dim [[buffer(5)]],
    uint ti        [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device const float *xt = x + (ulong)ti * dim;
    device float *ot = out + (ulong)ti * dim;
    float s = 0.0f;
    for (uint d = tid; d < dim; d += 256) s += xt[d];
    s = simd_sum(s);
    threadgroup float sh[8];
    if (simd_lane == 0) sh[simd_id] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += sh[i];
        sh[0] = tot / float(dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sh[0];

    float v = 0.0f;
    for (uint d = tid; d < dim; d += 256) {
        float df = xt[d] - mean;
        v += df * df;
    }
    v = simd_sum(v);
    threadgroup float sh2[8];
    if (simd_lane == 0) sh2[simd_id] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (uint i = 0; i < 8; i++) tot += sh2[i];
        sh2[0] = rsqrt(tot / float(dim) + eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_std = sh2[0];
    for (uint d = tid; d < dim; d += 256) {
        ot[d] = (xt[d] - mean) * inv_std * w[d] + b[d];
    }
}

// 23. Batched GDP Conv1D + SiLU + Zero-Alloc GPU Snapshot (for T <= 4 speculative verify!)
// Normalizes ring buffer & snapshots to head=0 on write!
// FIR has no output feedback -> split T across threadgroup y-dimension
// into balanced chunks (8 chunks for T>=256) to fill all 32 GPU cores (grid.x is only 12-36).
kernel void gdp_conv1d_batch_k(
    device const float *fused     [[buffer(0)]], // [T, fused_stride]
    device float       *ring      [[buffer(1)]], // [3, ch]
    device const float *w_t       [[buffer(2)]], // [4, ch]
    device float       *out       [[buffer(3)]], // [T, ch]
    device float       *snap_ring [[buffer(4)]], // [max_snap, 3, ch]
    constant uint      &ch        [[buffer(5)]],
    constant uint      &head      [[buffer(6)]],
    constant uint      &T         [[buffer(7)]],
    constant uint      &fused_stride [[buffer(8)]],
    constant uint      &src_off   [[buffer(9)]],
    constant uint      &save_snaps [[buffer(10)]],
    constant uint      &n_chunks  [[buffer(11)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]]
) {
    uint gid = tgid.x * 256u + tid;
    if (gid >= ch) return;
    uint cs = (T + n_chunks - 1u) / n_chunks;
    uint s = tgid.y * cs;
    if (s >= T) return;
    uint e = min(s + cs, T);
    float r0, r1, r2;
    if (s == 0u) {
        r0 = ring[(head % 3u) * ch + gid];
        r1 = ring[((head + 1u) % 3u) * ch + gid];
        r2 = ring[((head + 2u) % 3u) * ch + gid];
    } else if (s == 1u) {
        r0 = ring[((head + 1u) % 3u) * ch + gid];
        r1 = ring[((head + 2u) % 3u) * ch + gid];
        r2 = fused[src_off + gid];
    } else if (s == 2u) {
        r0 = ring[((head + 2u) % 3u) * ch + gid];
        r1 = fused[src_off + gid];
        r2 = fused[(ulong)1u * fused_stride + src_off + gid];
    } else {
        r0 = fused[(ulong)(s - 3u) * fused_stride + src_off + gid];
        r1 = fused[(ulong)(s - 2u) * fused_stride + src_off + gid];
        r2 = fused[(ulong)(s - 1u) * fused_stride + src_off + gid];
    }
    float w0 = w_t[gid];
    float w1 = w_t[ch + gid];
    float w2 = w_t[2u * ch + gid];
    float w3 = w_t[3u * ch + gid];
    for (uint ti = s; ti < e; ti++) {
        float v3 = fused[(ulong)ti * fused_stride + src_off + gid];
        float acc = r0 * w0 + r1 * w1 + r2 * w2 + v3 * w3;
        out[(ulong)ti * ch + gid] = silu_f(acc);
        r0 = r1;
        r1 = r2;
        r2 = v3;
        if (save_snaps != 0 && ti + 1u < T) {
            ulong base = (ulong)ti * (3u * ch);
            snap_ring[base + gid]           = r0;
            snap_ring[base + ch + gid]      = r1;
            snap_ring[base + 2u * ch + gid] = r2;
        }
    }
    if (e == T) {
        ring[gid]           = r0;
        ring[ch + gid]      = r1;
        ring[2u * ch + gid] = r2;
    }
}

// 24. Register-Resident Batched GDP Recurrence + Zero-Alloc GPU Snapshot (for T <= 4 verify!)
// Reads ssm[24, 64, 128] ONCE into registers across all T steps, saves snap_ssm[0..T-2] in-flight!
kernel void gdp_recurrent_batch_k(
    device float       *ssm          [[buffer(0)]], // [24, 64, 128]
    device const float *q_conv       [[buffer(1)]], // [T, 24, 128]
    device const float *k_conv       [[buffer(2)]], // [T, 24, 3, 128]
    device const float *v_conv       [[buffer(3)]], // [T, 24, 3, 64]
    device const float *fused_all    [[buffer(4)]], // [T, fused_stride]
    device const float *neg_exp_a    [[buffer(5)]], // [24]
    device const float *dt_bias      [[buffer(6)]], // [24]
    device const float *o_norm       [[buffer(7)]], // [24, 64]
    device float       *out_all      [[buffer(8)]], // [T, 24, 64]
    device float       *snap_ssm     [[buffer(9)]], // [max_snap, 24, 64, 128]
    constant uint      &T            [[buffer(10)]],
    constant uint      &fused_stride [[buffer(11)]],
    constant uint      &beta_off     [[buffer(12)]],
    constant uint      &decay_off    [[buffer(13)]],
    constant uint      &gate_off     [[buffer(14)]],
    constant float     &eps          [[buffer(15)]],
    constant float     &lower_bnd    [[buffer(16)]],
    constant uint      &save_snaps   [[buffer(17)]],
    uint head      [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sh_q[128];
    threadgroup float sh_k[3][128];
    threadgroup float sh_v[3][64];
    threadgroup float sh_beta[3];
    threadgroup float sh_decay;
    threadgroup float sh_out[64];
    threadgroup float sh_red[8];

    // Load this simdgroup's 8 rows (8 x float4 = 32 floats) ONCE into registers!
    float4 r[8];
    for (uint p = 0; p < 8u; p++) {
        uint j = simd_id + p * 8u;
        device const float *row = ssm + (head * 64u + j) * 128u;
        r[p] = *(device const float4 *)(row + simd_lane * 4u);
    }

    float q_scale = rsqrt(128.0f);
    for (uint ti = 0; ti < T; ti++) {
        if (tid < 128u) {
            sh_q[tid] = q_conv[(ulong)ti * (FC_GDP_HEADS * 128u) + head * 128u + tid];
            for (uint s = 0; s < 3u; s++) {
                sh_k[s][tid] = k_conv[(ulong)ti * (FC_GDP_HEADS * 3u * 128u) + (head * 3u + s) * 128u + tid];
            }
        }
        if (tid < 64u) {
            for (uint s = 0; s < 3u; s++) {
                sh_v[s][tid] = v_conv[(ulong)ti * (FC_GDP_HEADS * 3u * 64u) + (head * 3u + s) * 64u + tid];
            }
        }
        if (tid < 3u) {
            sh_beta[tid] = sigmoid_f(fused_all[(ulong)ti * fused_stride + beta_off + head * 3u + tid]);
        }
        if (tid == 0u) {
            float g = neg_exp_a[head] * softplus_f(fused_all[(ulong)ti * fused_stride + decay_off + head] + dt_bias[head]);
            if (lower_bnd < 0.0f) g = clamp(g, lower_bnd, 0.0f);
            sh_decay = exp(g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < 4u) {
            float4 v4 = (simd_id == 0u)
                ? *(threadgroup float4 *)(sh_q + simd_lane * 4u)
                : *(threadgroup float4 *)(sh_k[simd_id - 1u] + simd_lane * 4u);
            float nsq = simd_sum(dot(v4, v4));
            v4 *= rsqrt(nsq + 1e-6f);
            if (simd_id == 0u) *(threadgroup float4 *)(sh_q + simd_lane * 4u) = v4;
            else               *(threadgroup float4 *)(sh_k[simd_id - 1u] + simd_lane * 4u) = v4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = sh_decay;
        float4 qv = *(threadgroup float4 *)(sh_q + simd_lane * 4u);
        float4 k0 = *(threadgroup float4 *)(sh_k[0] + simd_lane * 4u);
        float4 k1 = *(threadgroup float4 *)(sh_k[1] + simd_lane * 4u);
        float4 k2 = *(threadgroup float4 *)(sh_k[2] + simd_lane * 4u);
        float b0 = sh_beta[0], b1 = sh_beta[1], b2 = sh_beta[2];

        ulong snap_base = (ulong)ti * (FC_GDP_HEADS * 64u * 128u);
        for (uint p = 0; p < 8u; p++) {
            uint j = simd_id + p * 8u;
            float4 rp = r[p] * decay;

            float pred0 = simd_sum(dot(rp, k0));
            rp += k0 * ((sh_v[0][j] - pred0) * b0);

            float pred1 = simd_sum(dot(rp, k1));
            rp += k1 * ((sh_v[1][j] - pred1) * b1);

            float pred2 = simd_sum(dot(rp, k2));
            rp += k2 * ((sh_v[2][j] - pred2) * b2);

            r[p] = rp;
            if (save_snaps != 0 && ti + 1u < T) {
                device float *srow = snap_ssm + snap_base + (head * 64u + j) * 128u;
                *(device float4 *)(srow + simd_lane * 4u) = rp;
            }

            float val = simd_sum(dot(rp, qv)) * q_scale;
            if (simd_lane == 0u) {
                float gv = fused_all[(ulong)ti * fused_stride + gate_off + head * 64u + j];
                sh_out[j] = val * silu_f(gv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 64u) {
            float v = sh_out[tid];
            float sq = simd_sum(v * v);
            if (simd_lane == 0u) sh_red[simd_id] = sq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 64u) {
            float inv_rms = rsqrt((sh_red[0] + sh_red[1]) / 64.0f + eps);
            out_all[(ulong)ti * (FC_GDP_HEADS * 64u) + head * 64u + tid] = sh_out[tid] * inv_rms * o_norm[head * 64u + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint p = 0; p < 8u; p++) {
        uint j = simd_id + p * 8u;
        device float *row = ssm + (head * 64u + j) * 128u;
        *(device float4 *)(row + simd_lane * 4u) = r[p];
    }
}

// 4-way row-split GDP recurrence (grid FC_GDP_HEADS x 4 parts) + exact-order output RMSNorm.
kernel void gdp_recurrent_batch_split_k(
    device float       *ssm          [[buffer(0)]], // [FC_GDP_HEADS, 64, 128]
    device const float *q_conv       [[buffer(1)]], // [T, FC_GDP_HEADS, 128]
    device const float *k_conv       [[buffer(2)]], // [T, FC_GDP_HEADS, 3, 128]
    device const float *v_conv       [[buffer(3)]], // [T, FC_GDP_HEADS, 3, 64]
    device const float *fused_all    [[buffer(4)]], // [T, fused_stride]
    device const float *neg_exp_a    [[buffer(5)]], // [FC_GDP_HEADS]
    device const float *dt_bias      [[buffer(6)]], // [FC_GDP_HEADS]
    device float       *o_norm       [[buffer(7)]], // [FC_GDP_HEADS, 64] (unused here; applied by norm kernel)
    device float       *out_all      [[buffer(8)]], // [T, FC_GDP_HEADS, 64]
    device float       *snap_ssm     [[buffer(9)]], // unused
    constant uint      &T            [[buffer(10)]],
    constant uint      &fused_stride [[buffer(11)]],
    constant uint      &beta_off     [[buffer(12)]],
    constant uint      &decay_off    [[buffer(13)]],
    constant uint      &gate_off     [[buffer(14)]],
    constant float     &eps          [[buffer(15)]],
    constant float     &lower_bnd    [[buffer(16)]],
    constant uint      &save_snaps   [[buffer(17)]], // must be 0 (prefill fast path)
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint head = tgid.x;         // 0..FC_GDP_HEADS-1
    uint part = tgid.y;         // 0..3
    uint row0 = part * 16u;     // 16 v-rows per threadgroup

    threadgroup float sh_q[128];
    threadgroup float sh_k[3][128];
    threadgroup float sh_v[3][64];
    threadgroup float sh_beta[3];
    threadgroup float sh_decay;

    // 8 simdgroups x 2 rows = 16 rows per threadgroup (state in registers!)
    float4 r[2];
    for (uint p = 0; p < 2u; p++) {
        uint j = row0 + simd_id + p * 8u;
        device const float *row = ssm + (head * 64u + j) * 128u;
        r[p] = *(device const float4 *)(row + simd_lane * 4u);
    }

    float q_scale = rsqrt(128.0f);
    for (uint ti = 0; ti < T; ti++) {
        if (tid < 128u) {
            sh_q[tid] = q_conv[(ulong)ti * (FC_GDP_HEADS * 128u) + head * 128u + tid];
            for (uint s = 0; s < 3u; s++) {
                sh_k[s][tid] = k_conv[(ulong)ti * (FC_GDP_HEADS * 3u * 128u) + (head * 3u + s) * 128u + tid];
            }
        }
        if (tid < 64u) {
            for (uint s = 0; s < 3u; s++) {
                sh_v[s][tid] = v_conv[(ulong)ti * (FC_GDP_HEADS * 3u * 64u) + (head * 3u + s) * 64u + tid];
            }
        }
        if (tid < 3u) {
            sh_beta[tid] = sigmoid_f(fused_all[(ulong)ti * fused_stride + beta_off + head * 3u + tid]);
        }
        if (tid == 0u) {
            float g = neg_exp_a[head] * softplus_f(fused_all[(ulong)ti * fused_stride + decay_off + head] + dt_bias[head]);
            if (lower_bnd < 0.0f) g = clamp(g, lower_bnd, 0.0f);
            sh_decay = exp(g);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (simd_id < 4u) {
            float4 v4 = (simd_id == 0u)
                ? *(threadgroup float4 *)(sh_q + simd_lane * 4u)
                : *(threadgroup float4 *)(sh_k[simd_id - 1u] + simd_lane * 4u);
            float nsq = simd_sum(dot(v4, v4));
            v4 *= rsqrt(nsq + 1e-6f);
            if (simd_id == 0u) *(threadgroup float4 *)(sh_q + simd_lane * 4u) = v4;
            else               *(threadgroup float4 *)(sh_k[simd_id - 1u] + simd_lane * 4u) = v4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float decay = sh_decay;
        float4 qv = *(threadgroup float4 *)(sh_q + simd_lane * 4u);
        float4 k0 = *(threadgroup float4 *)(sh_k[0] + simd_lane * 4u);
        float4 k1 = *(threadgroup float4 *)(sh_k[1] + simd_lane * 4u);
        float4 k2 = *(threadgroup float4 *)(sh_k[2] + simd_lane * 4u);
        float b0 = sh_beta[0], b1 = sh_beta[1], b2 = sh_beta[2];

        for (uint p = 0; p < 2u; p++) {
            uint j = row0 + simd_id + p * 8u;
            float4 rp = r[p] * decay;

            float pred0 = simd_sum(dot(rp, k0));
            rp += k0 * ((sh_v[0][j] - pred0) * b0);

            float pred1 = simd_sum(dot(rp, k1));
            rp += k1 * ((sh_v[1][j] - pred1) * b1);

            float pred2 = simd_sum(dot(rp, k2));
            rp += k2 * ((sh_v[2][j] - pred2) * b2);

            r[p] = rp;

            float val = simd_sum(dot(rp, qv)) * q_scale;
            if (simd_lane == 0u) {
                float gv = fused_all[(ulong)ti * fused_stride + gate_off + head * 64u + j];
                out_all[(ulong)ti * (FC_GDP_HEADS * 64u) + head * 64u + j] = val * silu_f(gv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint p = 0; p < 2u; p++) {
        uint j = row0 + simd_id + p * 8u;
        device float *row = ssm + (head * 64u + j) * 128u;
        *(device float4 *)(row + simd_lane * 4u) = r[p];
    }
}

// 24c. Zero-Barrier 2-Pass Prefill GDP (Pass 1): L2-normalizes q_conv & k_conv in-place and
// computes decay & beta ONCE per token into gb_out[T, FC_GDP_HEADS * 4].
// Grid: (FC_GDP_HEADS, T, 1), Threads: (128, 1, 1) (4 simdgroups = q + k0 + k1 + k2).
kernel void gdp_prep_batch_k(
    device float       *q_conv       [[buffer(0)]], // [T, FC_GDP_HEADS, 128] (in-place)
    device float       *k_conv       [[buffer(1)]], // [T, FC_GDP_HEADS, 3, 128] (in-place)
    device const float *fused_all    [[buffer(2)]], // [T, fused_stride]
    device const float *neg_exp_a    [[buffer(3)]], // [FC_GDP_HEADS]
    device const float *dt_bias      [[buffer(4)]], // [FC_GDP_HEADS]
    device float       *gb_out       [[buffer(5)]], // [T, FC_GDP_HEADS * 4]: [decay:H | beta:3H]
    constant uint      &T            [[buffer(6)]],
    constant uint      &fused_stride [[buffer(7)]],
    constant uint      &beta_off     [[buffer(8)]],
    constant uint      &decay_off    [[buffer(9)]],
    constant float     &lower_bnd    [[buffer(10)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.y;
    if (ti >= T) return;
    uint head = tgid.x;
    if (simd_id == 0u) {
        device float4 *qp = (device float4 *)(q_conv + (ulong)ti * (FC_GDP_HEADS * 128u) + head * 128u + simd_lane * 4u);
        float4 v = *qp;
        *qp = v * rsqrt(simd_sum(dot(v, v)) + 1e-6f);
        if (simd_lane < 3u) {
            gb_out[(ulong)ti * (FC_GDP_HEADS * 4u) + FC_GDP_HEADS + head * 3u + simd_lane] =
                sigmoid_f(fused_all[(ulong)ti * fused_stride + beta_off + head * 3u + simd_lane]);
        }
        if (simd_lane == 0u) {
            float g = neg_exp_a[head] * softplus_f(fused_all[(ulong)ti * fused_stride + decay_off + head] + dt_bias[head]);
            if (lower_bnd < 0.0f) g = clamp(g, lower_bnd, 0.0f);
            gb_out[(ulong)ti * (FC_GDP_HEADS * 4u) + head] = exp(g);
        }
    } else {
        uint s = simd_id - 1u;
        device float4 *kp = (device float4 *)(k_conv + (ulong)ti * (FC_GDP_HEADS * 3u * 128u) + (head * 3u + s) * 128u + simd_lane * 4u);
        float4 v = *kp;
        *kp = v * rsqrt(simd_sum(dot(v, v)) + 1e-6f);
    }
}

// 24d. Zero-Barrier 2-Pass Prefill GDP (Pass 2):
//   - FC_GDP_HEADS < 32 (Nano-95B, 24h): 8 TGs/head x 4 SGs/TG x 2 v-rows/SG = 64 rows (192 TGs)
//   - FC_GDP_HEADS >= 32 (Flash-422B, 40h): 4 TGs/head x 4 SGs/TG x 4 v-rows/SG = 64 rows (160 TGs, 2x fewer K/Q reads!)
// ZERO threadgroup_barriers across all T tokens, bit-exact with gdp_recurrent_batch_split_k!
kernel void gdp_recurrent_batch_nobarrier_k(
    device float       *ssm          [[buffer(0)]], // [FC_GDP_HEADS, 64, 128]
    device const float *q_norm       [[buffer(1)]], // [T, FC_GDP_HEADS, 128]
    device const float *k_norm       [[buffer(2)]], // [T, FC_GDP_HEADS, 3, 128]
    device const float *v_conv       [[buffer(3)]], // [T, FC_GDP_HEADS, 3, 64]
    device const float *gb_in        [[buffer(4)]], // [T, FC_GDP_HEADS * 4]
    device const float *fused_all    [[buffer(5)]], // [T, fused_stride]
    device float       *out_all      [[buffer(6)]], // [T, FC_GDP_HEADS, 64]
    constant uint      &T            [[buffer(7)]],
    constant uint      &fused_stride [[buffer(8)]],
    constant uint      &gate_off     [[buffer(9)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint head = tgid.y;
    float q_scale = rsqrt(128.0f);

    if (FC_GDP_HEADS >= 32u) {
        uint v_base = (tgid.x * 4u + simd_id) * 4u;
        device float4 *sp0 = (device float4 *)(ssm + (head * 64u + v_base + 0u) * 128u + simd_lane * 4u);
        device float4 *sp1 = (device float4 *)(ssm + (head * 64u + v_base + 1u) * 128u + simd_lane * 4u);
        device float4 *sp2 = (device float4 *)(ssm + (head * 64u + v_base + 2u) * 128u + simd_lane * 4u);
        device float4 *sp3 = (device float4 *)(ssm + (head * 64u + v_base + 3u) * 128u + simd_lane * 4u);
        float4 s0 = *sp0, s1 = *sp1, s2 = *sp2, s3 = *sp3;

        for (uint ti = 0; ti < T; ti++) {
            device const float *gb = gb_in + (ulong)ti * (FC_GDP_HEADS * 4u);
            float decay = gb[head];
            s0 *= decay; s1 *= decay; s2 *= decay; s3 *= decay;
            #pragma unroll
            for (uint r = 0; r < 3u; r++) {
                float4 kv = *(device const float4 *)(k_norm + (ulong)ti * (FC_GDP_HEADS * 3u * 128u) + (head * 3u + r) * 128u + simd_lane * 4u);
                float4 vv = *(device const float4 *)(v_conv + (ulong)ti * (FC_GDP_HEADS * 3u * 64u) + (head * 3u + r) * 64u + v_base);
                float beta = gb[FC_GDP_HEADS + head * 3u + r];
                s0 += kv * ((vv.x - simd_sum(dot(s0, kv))) * beta);
                s1 += kv * ((vv.y - simd_sum(dot(s1, kv))) * beta);
                s2 += kv * ((vv.z - simd_sum(dot(s2, kv))) * beta);
                s3 += kv * ((vv.w - simd_sum(dot(s3, kv))) * beta);
            }
            float4 qv = *(device const float4 *)(q_norm + (ulong)ti * (FC_GDP_HEADS * 128u) + head * 128u + simd_lane * 4u);
            float o0 = simd_sum(dot(s0, qv)) * q_scale;
            float o1 = simd_sum(dot(s1, qv)) * q_scale;
            float o2 = simd_sum(dot(s2, qv)) * q_scale;
            float o3 = simd_sum(dot(s3, qv)) * q_scale;
            if (simd_lane == 0u) {
                float4 gv = *(device const float4 *)(fused_all + (ulong)ti * fused_stride + gate_off + head * 64u + v_base);
                *(device float4 *)(out_all + (ulong)ti * (FC_GDP_HEADS * 64u) + head * 64u + v_base) =
                    float4(o0 * silu_f(gv.x), o1 * silu_f(gv.y), o2 * silu_f(gv.z), o3 * silu_f(gv.w));
            }
        }
        *sp0 = s0; *sp1 = s1; *sp2 = s2; *sp3 = s3;
        return;
    }

    uint v_base = (tgid.x * 4u + simd_id) * 2u;
    device float4 *sp0 = (device float4 *)(ssm + (head * 64u + v_base + 0u) * 128u + simd_lane * 4u);
    device float4 *sp1 = (device float4 *)(ssm + (head * 64u + v_base + 1u) * 128u + simd_lane * 4u);
    float4 s0 = *sp0;
    float4 s1 = *sp1;

    for (uint ti = 0; ti < T; ti++) {
        device const float *gb = gb_in + (ulong)ti * (FC_GDP_HEADS * 4u);
        float decay = gb[head];
        s0 *= decay;
        s1 *= decay;
        #pragma unroll
        for (uint r = 0; r < 3u; r++) {
            float4 kv = *(device const float4 *)(k_norm + (ulong)ti * (FC_GDP_HEADS * 3u * 128u) + (head * 3u + r) * 128u + simd_lane * 4u);
            float2 vv = *(device const float2 *)(v_conv + (ulong)ti * (FC_GDP_HEADS * 3u * 64u) + (head * 3u + r) * 64u + v_base);
            float beta = gb[FC_GDP_HEADS + head * 3u + r];
            s0 += kv * ((vv.x - simd_sum(dot(s0, kv))) * beta);
            s1 += kv * ((vv.y - simd_sum(dot(s1, kv))) * beta);
        }
        float4 qv = *(device const float4 *)(q_norm + (ulong)ti * (FC_GDP_HEADS * 128u) + head * 128u + simd_lane * 4u);
        float o0 = simd_sum(dot(s0, qv)) * q_scale;
        float o1 = simd_sum(dot(s1, qv)) * q_scale;
        if (simd_lane == 0u) {
            float2 gv = *(device const float2 *)(fused_all + (ulong)ti * fused_stride + gate_off + head * 64u + v_base);
            *(device float2 *)(out_all + (ulong)ti * (FC_GDP_HEADS * 64u) + head * 64u + v_base) =
                float2(o0 * silu_f(gv.x), o1 * silu_f(gv.y));
        }
    }

    *sp0 = s0;
    *sp1 = s1;
}

// Exact-order output RMSNorm for 4-way split GDP recurrence: one threadgroup per token,
// 8 simdgroups stride across FC_GDP_HEADS; two 32-lane simd_sums per head reproduce the exact order!
kernel void gdp_out_norm_batch_k(
    device float       *out_all [[buffer(0)]], // [T, FC_GDP_HEADS, 64]
    device const float *o_norm  [[buffer(1)]], // [FC_GDP_HEADS, 64]
    constant uint      &T       [[buffer(2)]],
    constant float     &eps     [[buffer(3)]],
    uint ti        [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    (void)tid;
    if (ti >= T) return;
    for (uint head = simd_id; head < FC_GDP_HEADS; head += 8u) {
        device float *base = out_all + (ulong)ti * (FC_GDP_HEADS * 64u) + head * 64u;
        float v0 = base[simd_lane];
        float v1 = base[32u + simd_lane];
        float sq0 = simd_sum(v0 * v0);
        float sq1 = simd_sum(v1 * v1);
        float inv_rms = rsqrt((sq0 + sq1) / 64.0f + eps);
        base[simd_lane]        = v0 * inv_rms * o_norm[head * 64u + simd_lane];
        base[32u + simd_lane]  = v1 * inv_rms * o_norm[head * 64u + 32u + simd_lane];
    }
}

// 25. High-BW float4 copy kernel (for sub-millisecond GPU GDP rollback!)
kernel void copy_f32_k(
    device const float *src [[buffer(0)]],
    device float       *dst [[buffer(1)]],
    constant uint      &n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint i = gid * 4u;
    if (i + 4u <= n) {
        *(device float4 *)(dst + i) = *(device const float4 *)(src + i);
    } else {
        for (uint k = i; k < n; k++) dst[k] = src[k];
    }
}

// 26. Batched MoE Gather: dst[slot, dim] = src[tok_idx[slot], dim]
kernel void moe_gather_k(
    device const float *src     [[buffer(0)]], // [T, dim]
    device const uint  *tok_idx [[buffer(1)]], // [total_slots]
    device float       *dst     [[buffer(2)]], // [total_slots, dim]
    constant uint      &dim     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint slot = gid.y;
    if (d >= dim) return;
    uint ti = tok_idx[slot];
    dst[(ulong)slot * dim + d] = src[(ulong)ti * dim + d];
}

// 27. Deterministic Batched MoE Scatter-Accumulate (zero atomics, T <= 8!)
kernel void moe_scatter_accum_k(
    device const float *exp_outs    [[buffer(0)]], // [total_slots, dim]
    device const uint  *slot_tok    [[buffer(1)]], // [total_slots]
    device const float *slot_wt     [[buffer(2)]], // [total_slots]
    device float       *dst         [[buffer(3)]], // [T, dim]
    constant uint      &dim         [[buffer(4)]],
    constant uint      &total_slots [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x;
    uint ti = gid.y;
    if (d >= dim) return;
    float acc = 0.0f;
    for (uint s = 0; s < total_slots; s++) {
        if (slot_tok[s] == ti) {
            acc += slot_wt[s] * exp_outs[(ulong)s * dim + d];
        }
    }
    dst[(ulong)ti * dim + d] = acc;
}

// 27b. O(K) Vectorized Deterministic Batched MoE Gather-Accumulate (any T up to 8192+, bit-exact order!)
kernel void moe_gather_accum_topk_k(
    device const float *exp_outs  [[buffer(0)]], // [total_slots, dim]
    device const uint  *tok_slots [[buffer(1)]], // [T, topk]
    device const float *tok_wts   [[buffer(2)]], // [T, topk]
    device float       *dst       [[buffer(3)]], // [T, dim]
    constant uint      &dim       [[buffer(4)]],
    constant uint      &topk      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x * 4u;
    uint ti = gid.y;
    if (d >= dim) return;
    float4 acc = float4(0.0f);
    ulong base = (ulong)ti * topk;
    for (uint k = 0; k < topk; k++) {
        uint slot = tok_slots[base + k];
        float wt = tok_wts[base + k];
        acc += wt * *(device const float4 *)(exp_outs + (ulong)slot * dim + d);
    }
    *(device float4 *)(dst + (ulong)ti * dim + d) = acc;
}

// 28. Batched Metal FlashSampling Greedy LM-Head (T <= 4 in 1 single pass over 1.50 GiB output.weight!)
// High-BW 4-row-shared native bfloat4 kernel (360 GB/s UMA -> 2.3x faster at T=4, 100% bit-exact!).
// Writes ONLY [T, n_tg] floats+u32s -> ZERO 4.2 MiB logit writeback!
kernel void flash_sampling_lm_batch_k(
    device const ushort *W       [[buffer(0)]], // [V, K] BF16
    device const float  *X       [[buffer(1)]], // [T, K] F32
    device float        *blk_max [[buffer(2)]], // [T, n_tg]
    device uint         *blk_idx [[buffer(3)]], // [T, n_tg]
    constant uint       &V       [[buffer(4)]],
    constant uint       &K       [[buffer(5)]],
    constant uint       &T       [[buffer(6)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint n_tg      [[threadgroups_per_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint T_eff = (FC_BATCH_B > 0u) ? FC_BATCH_B : T;
    float b0 = -INFINITY, b1 = -INFINITY, b2 = -INFINITY, b3 = -INFINITY;
    uint  i0 = 0, i1 = 0, i2 = 0, i3 = 0;
    uint k8 = K & ~7u;
    device const float4 *x0_4 = (device const float4 *)(X + (ulong)0 * K);
    device const float4 *x1_4 = (T_eff > 1u) ? (device const float4 *)(X + (ulong)1 * K) : x0_4;
    device const float4 *x2_4 = (T_eff > 2u) ? (device const float4 *)(X + (ulong)2 * K) : x0_4;
    device const float4 *x3_4 = (T_eff > 3u) ? (device const float4 *)(X + (ulong)3 * K) : x0_4;

    for (uint r_off = 0u; r_off < 8u; r_off += 4u) {
        uint r0 = tgid * 32u + simd_id * 8u + r_off;
        if (r0 >= V) break;
        bool has1 = (r0 + 1u < V);
        bool has2 = (r0 + 2u < V);
        bool has3 = (r0 + 3u < V);
        device const ushort *w0 = W + (ulong)r0 * K;
        device const ushort *w1 = has1 ? (w0 + K) : w0;
        device const ushort *w2 = has2 ? (w1 + K) : w0;
        device const ushort *w3 = has3 ? (w2 + K) : w0;

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        float a2_0 = 0.0f, a2_1 = 0.0f, a2_2 = 0.0f, a2_3 = 0.0f;
        float a3_0 = 0.0f, a3_1 = 0.0f, a3_2 = 0.0f, a3_3 = 0.0f;

        if (has3) {
            for (uint g = simd_lane; (g << 3) < k8; g += 32u) {
                uint k = g << 3, k4 = g << 1;
                float4 xl0 = x0_4[k4], xh0 = x0_4[k4 + 1u];
                float4 xl1 = (T_eff > 1u) ? x1_4[k4] : float4(0.0f), xh1 = (T_eff > 1u) ? x1_4[k4 + 1u] : float4(0.0f);
                float4 xl2 = (T_eff > 2u) ? x2_4[k4] : float4(0.0f), xh2 = (T_eff > 2u) ? x2_4[k4 + 1u] : float4(0.0f);
                float4 xl3 = (T_eff > 3u) ? x3_4[k4] : float4(0.0f), xh3 = (T_eff > 3u) ? x3_4[k4 + 1u] : float4(0.0f);
                float4 wa, wb;
                wa = load_bf16x4_to_f32(w0 + k); wb = load_bf16x4_to_f32(w0 + k + 4u);
                a0_0 += dot(wa, xl0) + dot(wb, xh0);
                if (T_eff > 1u) a0_1 += dot(wa, xl1) + dot(wb, xh1);
                if (T_eff > 2u) a0_2 += dot(wa, xl2) + dot(wb, xh2);
                if (T_eff > 3u) a0_3 += dot(wa, xl3) + dot(wb, xh3);

                wa = load_bf16x4_to_f32(w1 + k); wb = load_bf16x4_to_f32(w1 + k + 4u);
                a1_0 += dot(wa, xl0) + dot(wb, xh0);
                if (T_eff > 1u) a1_1 += dot(wa, xl1) + dot(wb, xh1);
                if (T_eff > 2u) a1_2 += dot(wa, xl2) + dot(wb, xh2);
                if (T_eff > 3u) a1_3 += dot(wa, xl3) + dot(wb, xh3);

                wa = load_bf16x4_to_f32(w2 + k); wb = load_bf16x4_to_f32(w2 + k + 4u);
                a2_0 += dot(wa, xl0) + dot(wb, xh0);
                if (T_eff > 1u) a2_1 += dot(wa, xl1) + dot(wb, xh1);
                if (T_eff > 2u) a2_2 += dot(wa, xl2) + dot(wb, xh2);
                if (T_eff > 3u) a2_3 += dot(wa, xl3) + dot(wb, xh3);

                wa = load_bf16x4_to_f32(w3 + k); wb = load_bf16x4_to_f32(w3 + k + 4u);
                a3_0 += dot(wa, xl0) + dot(wb, xh0);
                if (T_eff > 1u) a3_1 += dot(wa, xl1) + dot(wb, xh1);
                if (T_eff > 2u) a3_2 += dot(wa, xl2) + dot(wb, xh2);
                if (T_eff > 3u) a3_3 += dot(wa, xl3) + dot(wb, xh3);
            }
        } else {
            for (uint g = simd_lane; (g << 3) < k8; g += 32u) {
                uint k = g << 3, k4 = g << 1;
                float4 xl0 = x0_4[k4], xh0 = x0_4[k4 + 1u];
                float4 xl1 = (T_eff > 1u) ? x1_4[k4] : float4(0.0f), xh1 = (T_eff > 1u) ? x1_4[k4 + 1u] : float4(0.0f);
                float4 xl2 = (T_eff > 2u) ? x2_4[k4] : float4(0.0f), xh2 = (T_eff > 2u) ? x2_4[k4 + 1u] : float4(0.0f);
                float4 xl3 = (T_eff > 3u) ? x3_4[k4] : float4(0.0f), xh3 = (T_eff > 3u) ? x3_4[k4 + 1u] : float4(0.0f);
                float4 wa, wb;
                wa = load_bf16x4_to_f32(w0 + k); wb = load_bf16x4_to_f32(w0 + k + 4u);
                a0_0 += dot(wa, xl0) + dot(wb, xh0);
                if (T_eff > 1u) a0_1 += dot(wa, xl1) + dot(wb, xh1);
                if (T_eff > 2u) a0_2 += dot(wa, xl2) + dot(wb, xh2);
                if (T_eff > 3u) a0_3 += dot(wa, xl3) + dot(wb, xh3);
                if (has1) {
                    wa = load_bf16x4_to_f32(w1 + k); wb = load_bf16x4_to_f32(w1 + k + 4u);
                    a1_0 += dot(wa, xl0) + dot(wb, xh0);
                    if (T_eff > 1u) a1_1 += dot(wa, xl1) + dot(wb, xh1);
                    if (T_eff > 2u) a1_2 += dot(wa, xl2) + dot(wb, xh2);
                    if (T_eff > 3u) a1_3 += dot(wa, xl3) + dot(wb, xh3);
                }
                if (has2) {
                    wa = load_bf16x4_to_f32(w2 + k); wb = load_bf16x4_to_f32(w2 + k + 4u);
                    a2_0 += dot(wa, xl0) + dot(wb, xh0);
                    if (T_eff > 1u) a2_1 += dot(wa, xl1) + dot(wb, xh1);
                    if (T_eff > 2u) a2_2 += dot(wa, xl2) + dot(wb, xh2);
                    if (T_eff > 3u) a2_3 += dot(wa, xl3) + dot(wb, xh3);
                }
            }
        }
        for (uint k = k8 + simd_lane; k < K; k += 32u) {
            float wv0 = bf16_to_f32(w0[k]);
            float wv1 = has1 ? bf16_to_f32(w1[k]) : 0.0f;
            float wv2 = has2 ? bf16_to_f32(w2[k]) : 0.0f;
            float wv3 = has3 ? bf16_to_f32(w3[k]) : 0.0f;
            float xv0 = X[(ulong)0 * K + k];
            a0_0 += wv0 * xv0; if (has1) a1_0 += wv1 * xv0; if (has2) a2_0 += wv2 * xv0; if (has3) a3_0 += wv3 * xv0;
            if (T_eff > 1u) { float xv1 = X[(ulong)1 * K + k]; a0_1 += wv0 * xv1; if (has1) a1_1 += wv1 * xv1; if (has2) a2_1 += wv2 * xv1; if (has3) a3_1 += wv3 * xv1; }
            if (T_eff > 2u) { float xv2 = X[(ulong)2 * K + k]; a0_2 += wv0 * xv2; if (has1) a1_2 += wv1 * xv2; if (has2) a2_2 += wv2 * xv2; if (has3) a3_2 += wv3 * xv2; }
            if (T_eff > 3u) { float xv3 = X[(ulong)3 * K + k]; a0_3 += wv0 * xv3; if (has1) a1_3 += wv1 * xv3; if (has2) a2_3 += wv2 * xv3; if (has3) a3_3 += wv3 * xv3; }
        }
        a0_0 = simd_sum(a0_0); if (T_eff > 1u) a0_1 = simd_sum(a0_1); if (T_eff > 2u) a0_2 = simd_sum(a0_2); if (T_eff > 3u) a0_3 = simd_sum(a0_3);
        if (has1) { a1_0 = simd_sum(a1_0); if (T_eff > 1u) a1_1 = simd_sum(a1_1); if (T_eff > 2u) a1_2 = simd_sum(a1_2); if (T_eff > 3u) a1_3 = simd_sum(a1_3); }
        if (has2) { a2_0 = simd_sum(a2_0); if (T_eff > 1u) a2_1 = simd_sum(a2_1); if (T_eff > 2u) a2_2 = simd_sum(a2_2); if (T_eff > 3u) a2_3 = simd_sum(a2_3); }
        if (has3) { a3_0 = simd_sum(a3_0); if (T_eff > 1u) a3_1 = simd_sum(a3_1); if (T_eff > 2u) a3_2 = simd_sum(a3_2); if (T_eff > 3u) a3_3 = simd_sum(a3_3); }
        if (simd_lane == 0u) {
            if (a0_0 > b0) { b0 = a0_0; i0 = r0; }
            if (has1 && a1_0 > b0) { b0 = a1_0; i0 = r0 + 1u; }
            if (has2 && a2_0 > b0) { b0 = a2_0; i0 = r0 + 2u; }
            if (has3 && a3_0 > b0) { b0 = a3_0; i0 = r0 + 3u; }
            if (T_eff > 1u) {
                if (a0_1 > b1) { b1 = a0_1; i1 = r0; }
                if (has1 && a1_1 > b1) { b1 = a1_1; i1 = r0 + 1u; }
                if (has2 && a2_1 > b1) { b1 = a2_1; i1 = r0 + 2u; }
                if (has3 && a3_1 > b1) { b1 = a3_1; i1 = r0 + 3u; }
            }
            if (T_eff > 2u) {
                if (a0_2 > b2) { b2 = a0_2; i2 = r0; }
                if (has1 && a1_2 > b2) { b2 = a1_2; i2 = r0 + 1u; }
                if (has2 && a2_2 > b2) { b2 = a2_2; i2 = r0 + 2u; }
                if (has3 && a3_2 > b2) { b2 = a3_2; i2 = r0 + 3u; }
            }
            if (T_eff > 3u) {
                if (a0_3 > b3) { b3 = a0_3; i3 = r0; }
                if (has1 && a1_3 > b3) { b3 = a1_3; i3 = r0 + 1u; }
                if (has2 && a2_3 > b3) { b3 = a2_3; i3 = r0 + 2u; }
                if (has3 && a3_3 > b3) { b3 = a3_3; i3 = r0 + 3u; }
            }
        }
    }
    threadgroup float sh_v[4][4]; // [ti][simd_id]
    threadgroup uint  sh_i[4][4];
    if (simd_lane == 0u) {
        sh_v[0][simd_id] = b0; sh_i[0][simd_id] = i0;
        if (T_eff > 1u) { sh_v[1][simd_id] = b1; sh_i[1][simd_id] = i1; }
        if (T_eff > 2u) { sh_v[2][simd_id] = b2; sh_i[2][simd_id] = i2; }
        if (T_eff > 3u) { sh_v[3][simd_id] = b3; sh_i[3][simd_id] = i3; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_id == 0u && simd_lane < T_eff) {
        uint ti = simd_lane;
        float bv = sh_v[ti][0];
        uint  bi = sh_i[ti][0];
        for (uint j = 1u; j < 4u; j++) {
            if (sh_v[ti][j] > bv) { bv = sh_v[ti][j]; bi = sh_i[ti][j]; }
        }
        blk_max[(ulong)ti * n_tg + tgid] = bv;
        blk_idx[(ulong)ti * n_tg + tgid] = bi;
    }
}

// ============================================================================
// Pixtral / Mistral 5 Vision Encoder Kernels (Strict IEEE-754 F32)
// ============================================================================

// V1. 2D Complex-Pair RoPE for Pixtral ViT Q and K: [N, n_heads * head_dim]
kernel void vision_rope2d_k(
    device float       *q        [[buffer(0)]],
    device float       *k        [[buffer(1)]],
    device const float *cos_tab  [[buffer(2)]], // [N, head_dim / 2]
    device const float *sin_tab  [[buffer(3)]], // [N, head_dim / 2]
    constant uint      &n_tok    [[buffer(4)]],
    constant uint      &n_heads  [[buffer(5)]],
    constant uint      &head_dim [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint half_d = head_dim >> 1;
    uint total_pairs = n_heads * half_d;
    uint idx = gid.x;
    uint tok = gid.y;
    if (idx >= total_pairs || tok >= n_tok) return;

    uint h = idx / half_d;
    uint p = idx % half_d;
    ulong base = (ulong)tok * (n_heads * head_dim) + (ulong)h * head_dim + (ulong)p * 2u;
    float c = cos_tab[(ulong)tok * half_d + p];
    float s = sin_tab[(ulong)tok * half_d + p];

    float q0 = q[base];
    float q1 = q[base + 1u];
    q[base]      = q0 * c - q1 * s;
    q[base + 1u] = q0 * s + q1 * c;

    float k0 = k[base];
    float k1 = k[base + 1u];
    k[base]      = k0 * c - k1 * s;
    k[base + 1u] = k0 * s + k1 * c;
}

// V2. Bidirectional Multi-Head Scaled Dot-Product Attention for ViT (online FlashAttention F32)
// Grid: (N, n_heads, 1), TG: (128, 1, 1) — handles head_dim == 128 with O(1) scratch memory.
kernel void vision_attn_k(
    device const float *q        [[buffer(0)]], // [N, n_heads * head_dim]
    device const float *k        [[buffer(1)]],
    device const float *v        [[buffer(2)]],
    device float       *out      [[buffer(3)]],
    constant uint      &n_tok    [[buffer(4)]],
    constant uint      &n_heads  [[buffer(5)]],
    constant uint      &head_dim [[buffer(6)]],
    constant float     &scale    [[buffer(7)]],
    uint2 tgid      [[threadgroup_position_in_grid]],
    uint  tid       [[thread_index_in_threadgroup]],
    uint  simd_lane [[thread_index_in_simdgroup]],
    uint  simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint q_tok = tgid.x;
    uint h     = tgid.y;
    if (q_tok >= n_tok || h >= n_heads) return;

    ulong stride = (ulong)n_heads * head_dim;
    ulong h_off  = (ulong)h * head_dim;

    threadgroup float q_sh[128];
    threadgroup float sh_score[16];

    if (tid < head_dim) {
        q_sh[tid] = q[(ulong)q_tok * stride + h_off + tid] * scale;
    } else {
        q_sh[tid] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_val = -INFINITY;
    float l_val = 0.0f;
    float acc   = 0.0f;
    uint d4_cnt = head_dim >> 2; // 32 for head_dim=128

    for (uint kv_base = 0u; kv_base < n_tok; kv_base += 16u) {
        // 4 simdgroups each score 4 keys (16 keys total per barrier)
        for (uint j = 0u; j < 4u; j++) {
            uint slot = simd_id * 4u + j;
            uint kv   = kv_base + slot;
            float s = -INFINITY;
            if (kv < n_tok) {
                float partial = 0.0f;
                if (simd_lane < d4_cnt) {
                    ulong koff = (ulong)kv * stride + h_off + (ulong)simd_lane * 4u;
                    float4 kv4 = *(device const float4 *)(k + koff);
                    uint d0 = simd_lane * 4u;
                    float4 qv4 = float4(q_sh[d0], q_sh[d0 + 1u], q_sh[d0 + 2u], q_sh[d0 + 3u]);
                    partial = dot(qv4, kv4);
                }
                s = simd_sum(partial);
            }
            if (simd_lane == 0u) {
                sh_score[slot] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint blk_n = min(16u, n_tok - kv_base);
        if (tid < head_dim) {
            for (uint j = 0u; j < blk_n; j++) {
                float sc = sh_score[j];
                float m_new = max(m_val, sc);
                float alpha = (m_val == -INFINITY) ? 0.0f : exp(m_val - m_new);
                float p     = exp(sc - m_new);
                float vv    = v[(ulong)(kv_base + j) * stride + h_off + tid];
                acc   = acc * alpha + p * vv;
                l_val = l_val * alpha + p;
                m_val = m_new;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < head_dim) {
        out[(ulong)q_tok * stride + h_off + tid] = (l_val > 0.0f) ? (acc / l_val) : 0.0f;
    }
}

// V3. SwiGLU elementwise: dst[i] = silu(gate[i]) * up[i]
kernel void vision_swiglu_k(
    device const float *gate [[buffer(0)]],
    device const float *up   [[buffer(1)]],
    device float       *dst  [[buffer(2)]],
    constant uint      &n    [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) {
        dst[gid] = silu_f(gate[gid]) * up[gid];
    }
}

// V4. GELU tanh approximation in-place (projector_gelu_tanh_approximate = true)
kernel void vision_gelu_tanh_k(
    device float  *x [[buffer(0)]],
    constant uint &n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) {
        float v = x[gid];
        float inner = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[gid] = 0.5f * v * (1.0f + tanh(inner));
    }
}

// V5. Exact GELU in-place (projector_gelu_tanh_approximate = false; matches CPU erff_approx)
kernel void vision_gelu_exact_k(
    device float  *x [[buffer(0)]],
    constant uint &n [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) {
        float v = x[gid];
        float z = v * 0.7071067811865475f;
        float sign = (z < 0.0f) ? -1.0f : 1.0f;
        float ax = fabs(z);
        float t = 1.0f / (1.0f + 0.3275911f * ax);
        float poly = ((((1.0614054f * t - 1.4531521f) * t) + 1.4214138f) * t - 0.28449672f) * t
            + 0.2548296f;
        float erf_z = sign * (1.0f - poly * t * exp(-ax * ax));
        x[gid] = 0.5f * v * (1.0f + erf_z);
    }
}

// ============================================================================
// Runtime LoRA / Multi-LoRA Kernels (Strictly Lossless & Deterministic F32)
// ============================================================================

struct MistLoraMultiEntry {
    ulong a_addr;
    ulong bt_addr;
    uint  rank;
    float scale;
};

// L1. Single-adapter LoRA A projection: H[t, i] = scale * dot(A[i, :], X[t, :])
// 4 simdgroups (128 threads) per TG -> 4 rank rows per TG; bit-exact K-reduction for all T >= 1.
kernel void lora_a_proj_k(
    device const float *A        [[buffer(0)]], // [R, K]
    device const float *X        [[buffer(1)]], // [T, x_stride]
    device float       *H        [[buffer(2)]], // [T, R]
    constant uint      &R        [[buffer(3)]],
    constant uint      &K        [[buffer(4)]],
    constant uint      &T        [[buffer(5)]],
    constant uint      &x_stride [[buffer(6)]],
    constant float     &scale    [[buffer(7)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint i = tgid.x * 4u + simd_id;
    uint t = tgid.y;
    if (i >= R || t >= T) return;
    device const float *arow = A + (ulong)i * K;
    device const float *xrow = X + (ulong)t * x_stride;
    float acc = 0.0f;
    uint k4 = (((K & 3u) == 0u) && ((x_stride & 3u) == 0u)) ? K : 0u;
    for (uint k = simd_lane * 4u; k < k4; k += 128u) {
        float4 av = *(device const float4 *)(arow + k);
        float4 xv = *(device const float4 *)(xrow + k);
        acc += dot(av, xv);
    }
    for (uint k = k4 + simd_lane; k < K; k += 32u) {
        acc += arow[k] * xrow[k];
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        H[(ulong)t * R + i] = acc * scale;
    }
}

// L2. Single-adapter LoRA B accumulate: Y[t, y_col_off + m] += sum_{i=0..R-1} Bt[i, m] * H[t, i]
// Unit-stride coalesced loads across m; arbitrary rank R via 256-rank TG tiling.
kernel void lora_b_add_k(
    device const float *Bt        [[buffer(0)]], // [R, M]
    device const float *H         [[buffer(1)]], // [T, R]
    device float       *Y         [[buffer(2)]], // [T, y_stride]
    constant uint      &M         [[buffer(3)]],
    constant uint      &R         [[buffer(4)]],
    constant uint      &T         [[buffer(5)]],
    constant uint      &y_stride  [[buffer(6)]],
    constant uint      &y_col_off [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint t = tgid.y;
    if (t >= T) return;
    uint m = tgid.x * 128u + tid;
    threadgroup float sh_h[256];
    device const float *hrow = H + (ulong)t * R;
    float acc = 0.0f;
    for (uint r0 = 0u; r0 < R; r0 += 256u) {
        uint chunk = min(256u, R - r0);
        for (uint j = tid; j < chunk; j += 128u) {
            sh_h[j] = hrow[r0 + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m < M) {
            for (uint j = 0u; j < chunk; j++) {
                acc += Bt[(ulong)(r0 + j) * M + m] * sh_h[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < M) {
        Y[(ulong)t * y_stride + y_col_off + m] += acc;
    }
}

// L3. Heterogeneous Multi-LoRA A projection (B <= 32 concurrent sessions in 1 launch!)
// Bit-exact identical K-reduction to `lora_a_proj_k` for every session b.
kernel void lora_a_proj_multi_k(
    constant MistLoraMultiEntry *entries [[buffer(0)]],
    device const float          *X       [[buffer(1)]], // [B, x_stride]
    device float                *H       [[buffer(2)]], // [B, max_R]
    constant uint               &max_R   [[buffer(3)]],
    constant uint               &K       [[buffer(4)]],
    constant uint               &B       [[buffer(5)]],
    constant uint               &x_stride [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= B) return;
    uint rank = entries[b].rank;
    uint i = tgid.x * 4u + simd_id;
    if (i >= rank || i >= max_R) return;
    device const float *A = (device const float *)entries[b].a_addr;
    device const float *arow = A + (ulong)i * K;
    device const float *xrow = X + (ulong)b * x_stride;
    float acc = 0.0f;
    uint k4 = (((K & 3u) == 0u) && ((x_stride & 3u) == 0u)) ? K : 0u;
    for (uint k = simd_lane * 4u; k < k4; k += 128u) {
        float4 av = *(device const float4 *)(arow + k);
        float4 xv = *(device const float4 *)(xrow + k);
        acc += dot(av, xv);
    }
    for (uint k = k4 + simd_lane; k < K; k += 32u) {
        acc += arow[k] * xrow[k];
    }
    acc = simd_sum(acc);
    if (simd_lane == 0u) {
        H[(ulong)b * max_R + i] = acc * entries[b].scale;
    }
}

// L4. Heterogeneous Multi-LoRA B accumulate (B <= 32 concurrent sessions in 1 launch!)
// Bit-exact identical R-reduction to `lora_b_add_k` for every session b; base slots return immediately.
kernel void lora_b_add_multi_k(
    constant MistLoraMultiEntry *entries   [[buffer(0)]],
    device const float          *H         [[buffer(1)]], // [B, max_R]
    device float                *Y         [[buffer(2)]], // [B, y_stride]
    constant uint               &M         [[buffer(3)]],
    constant uint               &max_R     [[buffer(4)]],
    constant uint               &B         [[buffer(5)]],
    constant uint               &y_stride  [[buffer(6)]],
    constant uint               &y_col_off [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]]
) {
    uint b = tgid.y;
    if (b >= B) return;
    uint rank = entries[b].rank;
    if (rank == 0u) return;
    uint m = tgid.x * 128u + tid;
    threadgroup float sh_h[256];
    device const float *Bt = (device const float *)entries[b].bt_addr;
    device const float *hrow = H + (ulong)b * max_R;
    float acc = 0.0f;
    for (uint r0 = 0u; r0 < rank; r0 += 256u) {
        uint chunk = min(256u, rank - r0);
        for (uint j = tid; j < chunk; j += 128u) {
            sh_h[j] = hrow[r0 + j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (m < M) {
            for (uint j = 0u; j < chunk; j++) {
                acc += Bt[(ulong)(r0 + j) * M + m] * sh_h[j];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (m < M) {
        Y[(ulong)b * y_stride + y_col_off + m] += acc;
    }
}

// UMA atomic sentinel write kernel for low-latency Metal 3 host spin-wait (eliminates Mach IPC wakeup).
kernel void mist_write_sentinel_k(
    device atomic_uint *sent [[buffer(0)]],
    constant uint      &val  [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid == 0u) atomic_store_explicit(sent, val, memory_order_relaxed);
}
