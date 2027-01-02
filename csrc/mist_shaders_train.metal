#include <metal_stdlib>
using namespace metal;

// ============================================================================
// mist Native LoRA Training Shaders (Strict IEEE-754 F32, Zero Global Atomics)
// Compiled lazily on first `mist_metal_init_train()` call so inference startup
// pays zero extra shader compilation latency.
// ============================================================================

inline float train_bf16_to_f32(ushort b) {
    return as_type<float>(uint(b) << 16);
}

inline ushort train_f32_to_bf16(float x) {
    uint u = as_type<uint>(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return ushort((u >> 16) | 0x0040u); // preserve qNaN
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return ushort(u >> 16);
}

inline float4 train_load_bf16x4(device const ushort *p) {
#if defined(__METAL_VERSION__) && (__METAL_VERSION__ >= 310)
    return float4(*(device const bfloat4 *)p);
#else
    uint2 pw = *(device const uint2 *)p;
    return float4(
        train_bf16_to_f32(pw.x & 0xFFFFu), train_bf16_to_f32(pw.x >> 16),
        train_bf16_to_f32(pw.y & 0xFFFFu), train_bf16_to_f32(pw.y >> 16)
    );
#endif
}

inline float train_e8m0_to_f32(uchar e) {
    if (e == 0) return as_type<float>(0x00400000u);
    if (e == 255) return as_type<float>(0x7FC00000u);
    return as_type<float>(uint(e) << 23);
}

inline void train_e2m1_unpack8_exact(uint v, uchar e, thread float4 &out_lo, thread float4 &out_hi) {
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
        float sc = train_e8m0_to_f32(e);
        out_lo = (lo * 16384.0f) * sc;
        out_hi = (hi * 16384.0f) * sc;
    }
}

inline float train_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

inline float train_silu(float x) {
    return x / (1.0f + exp(-x));
}

inline float train_silu_bwd(float x) {
    float s = train_sigmoid(x);
    return s * (1.0f + x * (1.0f - s));
}

inline float train_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return exp(x);
    return log(1.0f + exp(x));
}

// ============================================================================
// 1. Transposed BF16 GEMM: dX[T, K] = dY[T, M] @ W[M, K]
//    8.0 KiB TG memory (4x occupancy), 100% coalesced bfloat4 loads along K.
//    Grid: ((K+63)/64, (T+63)/64, 1), Threads: (256, 1, 1)
// ============================================================================
kernel void train_bf16_gemm_nt_sg64_k(
    device const ushort *W   [[buffer(0)]], // [M, K] row-major BF16
    device const float  *dY  [[buffer(1)]], // [T, M] row-major F32
    device float        *dX  [[buffer(2)]], // [T, K] row-major F32
    constant uint       &M   [[buffer(3)]],
    constant uint       &K   [[buffer(4)]],
    constant uint       &T   [[buffer(5)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint k0 = tgid.x * 64u;
    uint t0 = tgid.y * 64u;
    if (k0 >= K || t0 >= T) return;

    uint sg_t = simd_id >> 1;
    uint sg_k = simd_id & 1u;

    threadgroup float sh_dy[64][16];
    threadgroup float sh_w[16][64];

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++)
        #pragma unroll
        for (uint j = 0; j < 4u; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint yr  = tid >> 2;
    uint yc4 = (tid & 3u) << 2;
    uint wr  = tid >> 4;
    uint wc4 = (tid & 15u) << 2;

    bool full_tile = (t0 + 64u <= T) && (k0 + 64u <= K) && ((M & 15u) == 0u);

    if (full_tile) {
        device const float  *yp = dY + (ulong)(t0 + yr) * M + yc4;
        device const ushort *wp = W  + (ulong)wr * K + (k0 + wc4);
        for (uint m0 = 0; m0 < M; m0 += 16u) {
            *(threadgroup float4 *)(&sh_dy[yr][yc4]) = *(device const float4 *)(yp + m0);
            *(threadgroup float4 *)(&sh_w[wr][wc4])  = train_load_bf16x4(wp + (ulong)m0 * K);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint mm = 0; mm < 16u; mm += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &sh_dy[sg_t * 16u + 0u][mm], 16u);
                simdgroup_load(a1, &sh_dy[sg_t * 16u + 8u][mm], 16u);
                simdgroup_load(b0, &sh_w[mm][sg_k * 32u + 0u],  64u);
                simdgroup_load(b1, &sh_w[mm][sg_k * 32u + 8u],  64u);
                simdgroup_load(b2, &sh_w[mm][sg_k * 32u + 16u], 64u);
                simdgroup_load(b3, &sh_w[mm][sg_k * 32u + 24u], 64u);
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
        device float *C = dX + (ulong)(t0 + sg_t * 16u) * K + (k0 + sg_k * 32u);
        #pragma unroll
        for (uint i = 0; i < 2u; i++)
            #pragma unroll
            for (uint j = 0; j < 4u; j++)
                simdgroup_store(acc[i][j], C + (ulong)(i * 8u) * K + j * 8u, K);
    } else {
        uint tg_r = t0 + yr;
        uint kg_base = k0 + wc4;
        for (uint m0 = 0; m0 < M; m0 += 16u) {
            uint mg_y = m0 + yc4;
            if (tg_r < T && mg_y + 4u <= M) {
                *(threadgroup float4 *)(&sh_dy[yr][yc4]) = *(device const float4 *)(dY + (ulong)tg_r * M + mg_y);
            } else {
                for (uint j = 0; j < 4u; j++)
                    sh_dy[yr][yc4 + j] = (tg_r < T && mg_y + j < M) ? dY[(ulong)tg_r * M + mg_y + j] : 0.0f;
            }
            uint mg_w = m0 + wr;
            if (mg_w < M && kg_base + 4u <= K) {
                *(threadgroup float4 *)(&sh_w[wr][wc4]) = train_load_bf16x4(W + (ulong)mg_w * K + kg_base);
            } else {
                for (uint j = 0; j < 4u; j++)
                    sh_w[wr][wc4 + j] = (mg_w < M && kg_base + j < K) ? train_bf16_to_f32(W[(ulong)mg_w * K + kg_base + j]) : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint mm = 0; mm < 16u; mm += 8u) {
                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
                simdgroup_load(a0, &sh_dy[sg_t * 16u + 0u][mm], 16u);
                simdgroup_load(a1, &sh_dy[sg_t * 16u + 8u][mm], 16u);
                simdgroup_load(b0, &sh_w[mm][sg_k * 32u + 0u],  64u);
                simdgroup_load(b1, &sh_w[mm][sg_k * 32u + 8u],  64u);
                simdgroup_load(b2, &sh_w[mm][sg_k * 32u + 16u], 64u);
                simdgroup_load(b3, &sh_w[mm][sg_k * 32u + 24u], 64u);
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

        for (uint half_t = 0; half_t < 2u; half_t++) {
            if ((sg_t >> 1) == half_t) {
                threadgroup float *sc = ((sg_t & 1u) == 0u) ? &sh_dy[0][0] : &sh_w[0][0];
                uint lk = sg_k * 32u;
                #pragma unroll
                for (uint i = 0; i < 2u; i++)
                    #pragma unroll
                    for (uint j = 0; j < 4u; j++)
                        simdgroup_store(acc[i][j], sc + (i * 8u) * 64u + lk + j * 8u, 64u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint p = 0; p < 4u; p++) {
                uint idx = tid + p * 256u;
                uint rr = idx >> 6, cc = idx & 63u;
                uint kg = k0 + cc;
                if (kg < K) {
                    uint tg_r0 = t0 + half_t * 32u + rr;
                    uint tg_r1 = tg_r0 + 16u;
                    if (tg_r0 < T) dX[(ulong)tg_r0 * K + kg] = (&sh_dy[0][0])[idx];
                    if (tg_r1 < T) dX[(ulong)tg_r1 * K + kg] = (&sh_w[0][0])[idx];
                }
            }
            if (half_t == 0u) threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// ============================================================================
// 2. LoRA Backward Kernels (matching LoraLinear: A[R, K], BT[R, M])
//    Supports strided/column-offset dY slices (for GDP fused projections!).
// ============================================================================

// dH[T, R] = scale * (dY[T, M] @ B[M, R]), reading dY[ti * dy_stride + dy_col_off .. +M]
// Grid: (R, T, 1), Threads: (256, 1, 1)
kernel void train_lora_bwd_dy_b_k(
    device const float *dY         [[buffer(0)]],
    device const float *BT         [[buffer(1)]],
    device float       *dH         [[buffer(2)]],
    constant uint      &M          [[buffer(3)]],
    constant uint      &R          [[buffer(4)]],
    constant uint      &dy_stride  [[buffer(5)]],
    constant uint      &dy_col_off [[buffer(6)]],
    constant float     &scale      [[buffer(7)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint r  = tgid.x;
    uint ti = tgid.y;
    device const float *yp = dY + (ulong)ti * dy_stride + dy_col_off;
    device const float *bp = BT + (ulong)r * M;
    float acc = 0.0f;
    for (uint m = tid; m < M; m += 256u) {
        acc += yp[m] * bp[m];
    }
    acc = simd_sum(acc);
    threadgroup float sh[8];
    if (simd_lane == 0u) sh[simd_id] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; i++) tot += sh[i];
        dH[(ulong)ti * R + r] = tot * scale;
    }
}

// dX[T, K] += dH[T, R] @ A[R, K]
// Grid: ((K+255)/256, T, 1), Threads: (256, 1, 1)
kernel void train_lora_bwd_dx_add_k(
    device const float *dH [[buffer(0)]],
    device const float *A  [[buffer(1)]],
    device float       *dX [[buffer(2)]],
    constant uint      &K  [[buffer(3)]],
    constant uint      &R  [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint k = gid.x;
    uint ti = gid.y;
    if (k >= K) return;
    device const float *hp = dH + (ulong)ti * R;
    float acc = 0.0f;
    for (uint r = 0; r < R; r++) {
        acc += hp[r] * A[(ulong)r * K + k];
    }
    dX[(ulong)ti * K + k] += acc;
}

// dParam[R, D] += scale * (U[T, R]^T @ V[T, D]), reading V[ti * v_stride + v_col_off .. +D]
// Grid: ((D+63)/64, (R+15)/16, 1), Threads: (256, 1, 1)
kernel void train_lora_bwd_grad_mat_k(
    device const float *U        [[buffer(0)]],
    device const float *V        [[buffer(1)]],
    device float       *dParam   [[buffer(2)]],
    constant uint      &T        [[buffer(3)]],
    constant uint      &R        [[buffer(4)]],
    constant uint      &D        [[buffer(5)]],
    constant uint      &v_stride [[buffer(6)]],
    constant uint      &v_col_off [[buffer(7)]],
    constant float     &scale    [[buffer(8)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint d0 = tgid.x * 64u;
    uint r0 = tgid.y * 16u;
    if (d0 >= D || r0 >= R) return;

    uint sg_r = simd_id >> 2;
    uint sg_d = simd_id & 3u;

    threadgroup float sh_u[32][16];
    threadgroup float sh_v[32][64];

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint ur = tid >> 3;
    uint uc = tid & 7u;
    uint vc8 = (tid & 7u) << 3;

    for (uint t0 = 0; t0 < T; t0 += 32u) {
        uint tg = t0 + ur;
        for (uint p = 0; p < 2u; p++) {
            uint rc = uc + p * 8u;
            sh_u[ur][rc] = (tg < T && r0 + rc < R) ? U[(ulong)tg * R + r0 + rc] : 0.0f;
        }
        uint dg = d0 + vc8;
        for (uint j = 0; j < 8u; j++) {
            sh_v[ur][vc8 + j] = (tg < T && dg + j < D)
                ? V[(ulong)tg * v_stride + v_col_off + dg + j]
                : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint tt = 0; tt < 32u; tt += 8u) {
            simdgroup_float8x8 a, b0, b1;
            simdgroup_load(a,  &sh_u[tt][sg_r * 8u], 16u, ulong2(0, 0), true);
            simdgroup_load(b0, &sh_v[tt][sg_d * 16u + 0u], 64u);
            simdgroup_load(b1, &sh_v[tt][sg_d * 16u + 8u], 64u);
            simdgroup_multiply_accumulate(acc0, a, b0, acc0);
            simdgroup_multiply_accumulate(acc1, a, b1, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc0, &sh_v[sg_r * 8u][sg_d * 16u + 0u], 64u);
    simdgroup_store(acc1, &sh_v[sg_r * 8u][sg_d * 16u + 8u], 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 16u * 64u; idx += 256u) {
        uint rr = idx >> 6, cc = idx & 63u;
        if (r0 + rr < R && d0 + cc < D) {
            dParam[(ulong)(r0 + rr) * D + (d0 + cc)] += sh_v[rr][cc] * scale;
        }
    }
}

// ============================================================================
// 3. Transposed Grouped MXFP4 GEMM: dX[B, K] = dY[B, M] @ W_mxfp4[M, K]
//    On-the-fly E2M1 decode in BM=32 x BK=64 tiles (zero weight copies!).
// ============================================================================
struct TrainMoeTile {
    device const uchar *w;
    device const uchar *s;
    uint t_start;
    uint cnt;
};

kernel void train_mxfp4_grouped_nt_sg64_k(
    device const TrainMoeTile *tiles [[buffer(0)]],
    device const float        *dY    [[buffer(1)]],
    device float              *dX    [[buffer(2)]],
    constant uint             &M     [[buffer(3)]],
    constant uint             &K     [[buffer(4)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint k0 = tgid.x * 64u;
    if (k0 >= K) return;
    TrainMoeTile tl = tiles[tgid.y];
    uint t0 = tl.t_start, cnt = tl.cnt;
    uint sg_t = simd_id >> 1, sg_k = simd_id & 1u;
    uint n_blocks = K >> 5, row_wb = K >> 1;
    uint blk0 = k0 >> 5;

    threadgroup float sh_dy[64][36];
    threadgroup float sh_w[32][64];

    simdgroup_float8x8 acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++)
        #pragma unroll
        for (uint j = 0; j < 4u; j++)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint yr0 = tid >> 3, yc4 = (tid & 7u) << 2;
    bool vy0 = (yr0 < cnt), vy1 = (yr0 + 32u < cnt);

    uint wm = tid >> 3, ww = tid & 7u, blk_off = ww >> 2, kb = ww << 3;
    bool valid_k_word = (k0 + kb < K);

    for (uint m0 = 0; m0 < M; m0 += 32u) {
        uint mg_y = m0 + yc4;
        if (vy0 && mg_y + 4u <= M) {
            *(threadgroup float4 *)(&sh_dy[yr0][yc4]) = *(device const float4 *)(dY + (ulong)(t0 + yr0) * M + mg_y);
        } else {
            for (uint j = 0; j < 4u; j++)
                sh_dy[yr0][yc4 + j] = (vy0 && mg_y + j < M) ? dY[(ulong)(t0 + yr0) * M + mg_y + j] : 0.0f;
        }
        if (vy1 && mg_y + 4u <= M) {
            *(threadgroup float4 *)(&sh_dy[yr0 + 32u][yc4]) = *(device const float4 *)(dY + (ulong)(t0 + yr0 + 32u) * M + mg_y);
        } else {
            for (uint j = 0; j < 4u; j++)
                sh_dy[yr0 + 32u][yc4 + j] = (vy1 && mg_y + j < M) ? dY[(ulong)(t0 + yr0 + 32u) * M + mg_y + j] : 0.0f;
        }

        uint mg_w = m0 + wm;
        if (mg_w < M && valid_k_word) {
            uint word = *(device const uint *)(tl.w + (ulong)mg_w * row_wb + (k0 >> 1) + ww * 4u);
            uchar sc  = tl.s[(ulong)mg_w * n_blocks + blk0 + blk_off];
            float4 lo, hi;
            train_e2m1_unpack8_exact(word, sc, lo, hi);
            *(threadgroup float4 *)(&sh_w[wm][kb])      = lo;
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u]) = hi;
        } else {
            *(threadgroup float4 *)(&sh_w[wm][kb])      = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u]) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint mm = 0; mm < 32u; mm += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, &sh_dy[sg_t * 16u + 0u][mm], 36u);
            simdgroup_load(a1, &sh_dy[sg_t * 16u + 8u][mm], 36u);
            simdgroup_load(b0, &sh_w[mm][sg_k * 32u + 0u],  64u);
            simdgroup_load(b1, &sh_w[mm][sg_k * 32u + 8u],  64u);
            simdgroup_load(b2, &sh_w[mm][sg_k * 32u + 16u], 64u);
            simdgroup_load(b3, &sh_w[mm][sg_k * 32u + 24u], 64u);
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

    if (cnt == 64u && k0 + 64u <= K) {
        device float *C = dX + (ulong)(t0 + sg_t * 16u) * K + (k0 + sg_k * 32u);
        #pragma unroll
        for (uint i = 0; i < 2u; i++)
            #pragma unroll
            for (uint j = 0; j < 4u; j++)
                simdgroup_store(acc[i][j], C + (ulong)(i * 8u) * K + j * 8u, K);
    } else {
        threadgroup float *sc = (sg_t < 2u) ? &sh_dy[0][0] : &sh_w[0][0];
        uint lt = (sg_t & 1u) * 16u, lk = sg_k * 32u;
        #pragma unroll
        for (uint i = 0; i < 2u; i++)
            #pragma unroll
            for (uint j = 0; j < 4u; j++)
                simdgroup_store(acc[i][j], sc + (lt + i * 8u) * 64u + lk + j * 8u, 64u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint n_lo = min(cnt, 32u);
        for (uint idx = tid; idx < n_lo * 64u; idx += 256u) {
            uint r = idx >> 6, c = idx & 63u;
            if (k0 + c < K) dX[(ulong)(t0 + r) * K + k0 + c] = (&sh_dy[0][0])[idx];
        }
        if (cnt > 32u) {
            uint n_hi = cnt - 32u;
            for (uint idx = tid; idx < n_hi * 64u; idx += 256u) {
                uint r = idx >> 6, c = idx & 63u;
                if (k0 + c < K) dX[(ulong)(t0 + 32u + r) * K + k0 + c] = (&sh_w[0][0])[idx];
            }
        }
    }
}

kernel void train_mxfp4_grouped_nt_sg32_k(
    device const TrainMoeTile *tiles [[buffer(0)]],
    device const float        *dY    [[buffer(1)]],
    device float              *dX    [[buffer(2)]],
    constant uint             &M     [[buffer(3)]],
    constant uint             &K     [[buffer(4)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint k0 = tgid.x * 64u;
    if (k0 >= K) return;
    TrainMoeTile tl = tiles[tgid.y];
    uint t0 = tl.t_start, cnt = tl.cnt;
    uint sg_t = simd_id >> 2, sg_k = simd_id & 3u;
    uint n_blocks = K >> 5, row_wb = K >> 1;
    uint blk0 = k0 >> 5;

    threadgroup float sh_dy[32][36];
    threadgroup float sh_w[32][64];

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint yr = tid >> 3, yc4 = (tid & 7u) << 2;
    bool vy = (yr < cnt);
    uint wm = tid >> 3, ww = tid & 7u, blk_off = ww >> 2, kb = ww << 3;
    bool valid_k_word = (k0 + kb < K);

    for (uint m0 = 0; m0 < M; m0 += 32u) {
        uint mg_y = m0 + yc4;
        if (vy && mg_y + 4u <= M) {
            *(threadgroup float4 *)(&sh_dy[yr][yc4]) = *(device const float4 *)(dY + (ulong)(t0 + yr) * M + mg_y);
        } else {
            for (uint j = 0; j < 4u; j++)
                sh_dy[yr][yc4 + j] = (vy && mg_y + j < M) ? dY[(ulong)(t0 + yr) * M + mg_y + j] : 0.0f;
        }
        uint mg_w = m0 + wm;
        if (mg_w < M && valid_k_word) {
            uint word = *(device const uint *)(tl.w + (ulong)mg_w * row_wb + (k0 >> 1) + ww * 4u);
            uchar sc  = tl.s[(ulong)mg_w * n_blocks + blk0 + blk_off];
            float4 lo, hi;
            train_e2m1_unpack8_exact(word, sc, lo, hi);
            *(threadgroup float4 *)(&sh_w[wm][kb])      = lo;
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u]) = hi;
        } else {
            *(threadgroup float4 *)(&sh_w[wm][kb])      = float4(0.0f);
            *(threadgroup float4 *)(&sh_w[wm][kb + 4u]) = float4(0.0f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint mm = 0; mm < 32u; mm += 8u) {
            simdgroup_float8x8 a0, a1, b0, b1;
            simdgroup_load(a0, &sh_dy[sg_t * 16u + 0u][mm], 36u);
            simdgroup_load(a1, &sh_dy[sg_t * 16u + 8u][mm], 36u);
            simdgroup_load(b0, &sh_w[mm][sg_k * 16u + 0u],  64u);
            simdgroup_load(b1, &sh_w[mm][sg_k * 16u + 8u],  64u);
            simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
            simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
            simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
            simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh_w[sg_t * 16u + 0u][sg_k * 16u + 0u], 64u);
    simdgroup_store(acc[0][1], &sh_w[sg_t * 16u + 0u][sg_k * 16u + 8u], 64u);
    simdgroup_store(acc[1][0], &sh_w[sg_t * 16u + 8u][sg_k * 16u + 0u], 64u);
    simdgroup_store(acc[1][1], &sh_w[sg_t * 16u + 8u][sg_k * 16u + 8u], 64u);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint idx = tid; idx < cnt * 64u; idx += 256u) {
        uint r = idx >> 6, c = idx & 63u;
        if (k0 + c < K) dX[(ulong)(t0 + r) * K + k0 + c] = (&sh_w[0][0])[idx];
    }
}

// ============================================================================
// 4. Elementwise, Normalization, Wide-Residual, MoE Gather/Scatter Backward
// ============================================================================

// Clamped Squared ReLU backward: dz[i] = (z[i] > 0) ? dy[i] * 2 * limit * tanh(z/limit) * (1 - tanh^2) : 0
kernel void train_clamped_sq_relu_bwd_k(
    device const float *z     [[buffer(0)]],
    device const float *dy    [[buffer(1)]],
    device float       *dz    [[buffer(2)]],
    constant uint      &n     [[buffer(3)]],
    constant float     &limit [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float x = z[gid];
    if (x <= 0.0f) {
        dz[gid] = 0.0f;
    } else {
        float th = tanh(x / limit);
        dz[gid] = dy[gid] * (2.0f * limit * th * (1.0f - th * th));
    }
}

// Batched RMSNorm backward (frozen weights w): dx = inv * (dy*w - x * inv^2 * mean(dy*w*x))
// Grid: (T, 1, 1), Threads: (256, 1, 1)
kernel void train_rms_norm_bwd_k(
    device const float *x   [[buffer(0)]],
    device const float *w   [[buffer(1)]],
    device const float *dy  [[buffer(2)]],
    device float       *dx  [[buffer(3)]],
    constant float     &eps [[buffer(4)]],
    constant uint      &dim [[buffer(5)]],
    uint ti        [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device const float *xt  = x  + (ulong)ti * dim;
    device const float *dyt = dy + (ulong)ti * dim;
    device float       *dxt = dx + (ulong)ti * dim;
    float sum_sq = 0.0f, sum_dot = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float xv = xt[d];
        float g  = dyt[d] * w[d];
        sum_sq  += xv * xv;
        sum_dot += g * xv;
    }
    sum_sq  = simd_sum(sum_sq);
    sum_dot = simd_sum(sum_dot);
    threadgroup float sh_sq[8], sh_dt[8];
    if (simd_lane == 0u) { sh_sq[simd_id] = sum_sq; sh_dt[simd_id] = sum_dot; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s1 = 0.0f, s2 = 0.0f;
        for (uint i = 0; i < 8u; i++) { s1 += sh_sq[i]; s2 += sh_dt[i]; }
        sh_sq[0] = rsqrt(s1 / float(dim) + eps);
        sh_dt[0] = s2 / float(dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_sq[0];
    float mean_dot = sh_dt[0];
    float coeff = inv * inv * mean_dot;
    for (uint d = tid; d < dim; d += 256u) {
        dxt[d] = inv * (dyt[d] * w[d] - xt[d] * coeff);
    }
}

// Batched Wide-Residual Read + RMSNorm backward: ACCUMULATES (+=) into d_streams[T, 3, dim]!
// Grid: (T, 1, 1), Threads: (256, 1, 1)
kernel void train_wide_read_rmsnorm_bwd_k(
    device const float *streams   [[buffer(0)]], // [T, 3, dim]
    device const float *norm_w    [[buffer(1)]], // [dim]
    device const float *d_cur     [[buffer(2)]], // [T, dim]
    device float       *d_streams [[buffer(3)]], // [T, 3, dim] (+= accumulated!)
    constant float     &r0        [[buffer(4)]],
    constant float     &r1        [[buffer(5)]],
    constant float     &r2        [[buffer(6)]],
    constant float     &eps       [[buffer(7)]],
    constant uint      &dim       [[buffer(8)]],
    uint ti        [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device const float *st  = streams   + (ulong)ti * (3u * dim);
    device float       *dst = d_streams + (ulong)ti * (3u * dim);
    device const float *dct = d_cur     + (ulong)ti * dim;

    float sum_sq = 0.0f, sum_dot = 0.0f;
    for (uint d = tid; d < dim; d += 256u) {
        float v = r0 * st[d] + r1 * st[dim + d] + r2 * st[2u * dim + d];
        float g = dct[d] * norm_w[d];
        sum_sq  += v * v;
        sum_dot += g * v;
    }
    sum_sq  = simd_sum(sum_sq);
    sum_dot = simd_sum(sum_dot);
    threadgroup float sh_sq[8], sh_dt[8];
    if (simd_lane == 0u) { sh_sq[simd_id] = sum_sq; sh_dt[simd_id] = sum_dot; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float s1 = 0.0f, s2 = 0.0f;
        for (uint i = 0; i < 8u; i++) { s1 += sh_sq[i]; s2 += sh_dt[i]; }
        sh_sq[0] = rsqrt(s1 / float(dim) + eps);
        sh_dt[0] = s2 / float(dim);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv = sh_sq[0];
    float coeff = inv * inv * sh_dt[0];
    for (uint d = tid; d < dim; d += 256u) {
        float v = r0 * st[d] + r1 * st[dim + d] + r2 * st[2u * dim + d];
        float dv = inv * (dct[d] * norm_w[d] - v * coeff);
        dst[d]            += r0 * dv;
        dst[dim + d]      += r1 * dv;
        dst[2u * dim + d] += r2 * dv;
    }
}

// Batched Wide-Residual Write backward:
//   d_update[ti, d] = sum_s w_s * d_streams[ti, s, d]
//   d_streams[ti, s, d] = ret_s * d_streams[ti, s, d]  (in-place!)
// Grid: ((dim+255)/256, T, 1), Threads: (256, 1, 1)
kernel void train_wide_write_bwd_k(
    device float *d_streams [[buffer(0)]], // [T, 3, dim] (in-place updated to dS_prev)
    device float *d_update  [[buffer(1)]], // [T, dim]
    constant float &ret0    [[buffer(2)]],
    constant float &ret1    [[buffer(3)]],
    constant float &ret2    [[buffer(4)]],
    constant float &w0      [[buffer(5)]],
    constant float &w1      [[buffer(6)]],
    constant float &w2      [[buffer(7)]],
    constant uint  &dim     [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, ti = gid.y;
    if (d >= dim) return;
    device float *ds = d_streams + (ulong)ti * (3u * dim);
    float g0 = ds[d], g1 = ds[dim + d], g2 = ds[2u * dim + d];
    d_update[(ulong)ti * dim + d] = w0 * g0 + w1 * g1 + w2 * g2;
    ds[d]            = ret0 * g0;
    ds[dim + d]      = ret1 * g1;
    ds[2u * dim + d] = ret2 * g2;
}

// MoE gather-accum backward (slot-parallel, zero atomics!):
//   d_out_pack[slot, d] = slot_wt[slot] * d_lat_acc[slot_tok[slot], d]
// Grid: ((lat+255)/256, total_slots, 1), Threads: (256, 1, 1)
kernel void train_moe_gather_accum_bwd_k(
    device const float *d_lat_acc  [[buffer(0)]], // [T, lat]
    device const uint  *slot_tok   [[buffer(1)]], // [total_slots]
    device const float *slot_wt    [[buffer(2)]], // [total_slots]
    device float       *d_out_pack [[buffer(3)]], // [total_slots, lat]
    constant uint      &lat        [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, slot = gid.y;
    if (d >= lat) return;
    uint ti = slot_tok[slot];
    d_out_pack[(ulong)slot * lat + d] = slot_wt[slot] * d_lat_acc[(ulong)ti * lat + d];
}

// MoE scatter-grad backward (token-parallel, deterministic O(K) reduction, zero atomics!):
//   d_lat_in[ti, d] = sum_{k=0..topk-1} d_x_pack[tok_slots[ti, k], d]
// Grid: ((lat+255)/256, T, 1), Threads: (256, 1, 1)
kernel void train_moe_gather_bwd_k(
    device const float *d_x_pack  [[buffer(0)]], // [total_slots, lat]
    device const uint  *tok_slots [[buffer(1)]], // [T, topk]
    device float       *d_lat_in  [[buffer(2)]], // [T, lat]
    constant uint      &lat       [[buffer(3)]],
    constant uint      &topk      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint d = gid.x, ti = gid.y;
    if (d >= lat) return;
    float acc = 0.0f;
    for (uint k = 0; k < topk; k++) {
        uint slot = tok_slots[(ulong)ti * topk + k];
        acc += d_x_pack[(ulong)slot * lat + d];
    }
    d_lat_in[(ulong)ti * lat + d] = acc;
}

kernel void train_vec_add_inplace_k(
    device float       *dst [[buffer(0)]],
    device const float *src [[buffer(1)]],
    constant uint      &n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] += src[gid];
}

kernel void train_f32_to_bf16_k(
    device const float *src [[buffer(0)]],
    device ushort      *dst [[buffer(1)]],
    constant uint      &n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] = train_f32_to_bf16(src[gid]);
}

kernel void train_bf16_to_f32_k(
    device const ushort *src [[buffer(0)]],
    device float        *dst [[buffer(1)]],
    constant uint       &n   [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid < n) dst[gid] = train_bf16_to_f32(src[gid]);
}

// ============================================================================
// 5. Gated DeltaProduct (GDP) Training Forward + Chunk-Checkpointed Reverse BPTT
//    Supports doc_id sequence packing boundary resets!
// ============================================================================

kernel void train_gdp_conv1d_fwd_k(
    device const float *fused     [[buffer(0)]],
    device const float *w_t       [[buffer(1)]],
    device const uint  *doc_id    [[buffer(2)]],
    device float       *out       [[buffer(3)]],
    constant uint      &ch        [[buffer(4)]],
    constant uint      &T         [[buffer(5)]],
    constant uint      &fused_stride [[buffer(6)]],
    constant uint      &src_off   [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x, t = gid.y;
    if (c >= ch || t >= T) return;
    uint d_cur = doc_id[t];
    float v3 = fused[(ulong)t * fused_stride + src_off + c];
    float v2 = (t >= 1u && doc_id[t - 1u] == d_cur) ? fused[(ulong)(t - 1u) * fused_stride + src_off + c] : 0.0f;
    float v1 = (t >= 2u && doc_id[t - 2u] == d_cur) ? fused[(ulong)(t - 2u) * fused_stride + src_off + c] : 0.0f;
    float v0 = (t >= 3u && doc_id[t - 3u] == d_cur) ? fused[(ulong)(t - 3u) * fused_stride + src_off + c] : 0.0f;
    float pre = v0 * w_t[c] + v1 * w_t[ch + c] + v2 * w_t[2u * ch + c] + v3 * w_t[3u * ch + c];
    out[(ulong)t * ch + c] = train_silu(pre);
}

kernel void train_gdp_conv1d_bwd_k(
    device const float *fused     [[buffer(0)]],
    device const float *w_t       [[buffer(1)]],
    device const uint  *doc_id    [[buffer(2)]],
    device const float *d_out     [[buffer(3)]],
    device float       *d_fused   [[buffer(4)]],
    constant uint      &ch        [[buffer(5)]],
    constant uint      &T         [[buffer(6)]],
    constant uint      &fused_stride [[buffer(7)]],
    constant uint      &src_off   [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x, t = gid.y;
    if (c >= ch || t >= T) return;
    uint d_t = doc_id[t];
    float w0 = w_t[c], w1 = w_t[ch + c], w2 = w_t[2u * ch + c], w3 = w_t[3u * ch + c];
    float acc = 0.0f;
    for (uint j = 0; j < 4u; j++) {
        uint s = t + j;
        if (s >= T || doc_id[s] != d_t) break;
        float x3 = fused[(ulong)s * fused_stride + src_off + c];
        float x2 = (s >= 1u && doc_id[s - 1u] == d_t) ? fused[(ulong)(s - 1u) * fused_stride + src_off + c] : 0.0f;
        float x1 = (s >= 2u && doc_id[s - 2u] == d_t) ? fused[(ulong)(s - 2u) * fused_stride + src_off + c] : 0.0f;
        float x0 = (s >= 3u && doc_id[s - 3u] == d_t) ? fused[(ulong)(s - 3u) * fused_stride + src_off + c] : 0.0f;
        float pre = x0 * w0 + x1 * w1 + x2 * w2 + x3 * w3;
        float d_pre = d_out[(ulong)s * ch + c] * train_silu_bwd(pre);
        float wj = (j == 0u) ? w3 : ((j == 1u) ? w2 : ((j == 2u) ? w1 : w0));
        acc += wj * d_pre;
    }
    d_fused[(ulong)t * fused_stride + src_off + c] = acc;
}

kernel void train_gdp_prep_fwd_k(
    device const float *q_conv       [[buffer(0)]],
    device const float *k_conv       [[buffer(1)]],
    device const float *fused_all    [[buffer(2)]],
    device const float *neg_exp_a    [[buffer(3)]],
    device const float *dt_bias      [[buffer(4)]],
    device float       *q_norm       [[buffer(5)]],
    device float       *k_norm       [[buffer(6)]],
    device float       *inv_norms    [[buffer(7)]],
    device float       *gb_out       [[buffer(8)]],
    constant uint      &H            [[buffer(9)]],
    constant uint      &T            [[buffer(10)]],
    constant uint      &fused_stride [[buffer(11)]],
    constant uint      &beta_off     [[buffer(12)]],
    constant uint      &decay_off    [[buffer(13)]],
    constant float     &lower_bnd    [[buffer(14)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.y;
    if (ti >= T) return;
    uint h = tgid.x;
    if (simd_id == 0u) {
        ulong off = (ulong)ti * (H * 128u) + h * 128u + simd_lane * 4u;
        float4 v = *(device const float4 *)(q_conv + off);
        float inv = rsqrt(simd_sum(dot(v, v)) + 1e-6f);
        *(device float4 *)(q_norm + off) = v * inv;
        if (simd_lane == 0u) inv_norms[((ulong)ti * H + h) * 4u + 0u] = inv;
        if (simd_lane < 3u) {
            gb_out[(ulong)ti * (H * 4u) + H + h * 3u + simd_lane] =
                train_sigmoid(fused_all[(ulong)ti * fused_stride + beta_off + h * 3u + simd_lane]);
        }
        if (simd_lane == 0u) {
            float g = neg_exp_a[h] * train_softplus(fused_all[(ulong)ti * fused_stride + decay_off + h] + dt_bias[h]);
            if (lower_bnd < 0.0f) g = clamp(g, lower_bnd, 0.0f);
            gb_out[(ulong)ti * (H * 4u) + h] = exp(g);
        }
    } else {
        uint s = simd_id - 1u;
        ulong off = (ulong)ti * (H * 3u * 128u) + (h * 3u + s) * 128u + simd_lane * 4u;
        float4 v = *(device const float4 *)(k_conv + off);
        float inv = rsqrt(simd_sum(dot(v, v)) + 1e-6f);
        *(device float4 *)(k_norm + off) = v * inv;
        if (simd_lane == 0u) inv_norms[((ulong)ti * H + h) * 4u + 1u + s] = inv;
    }
}

kernel void train_gdp_recurrent_fwd_ckpt_k(
    device const float *q_norm   [[buffer(0)]],
    device const float *k_norm   [[buffer(1)]],
    device const float *v_conv   [[buffer(2)]],
    device const float *gb_in    [[buffer(3)]],
    device const uint  *doc_id   [[buffer(4)]],
    device float       *o_raw    [[buffer(5)]],
    device float       *s_ckpt   [[buffer(6)]],
    constant uint      &H        [[buffer(7)]],
    constant uint      &T        [[buffer(8)]],
    constant uint      &chunk_sz [[buffer(9)]],
    constant uint      &save_ck  [[buffer(10)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.y;
    uint v_base = (tgid.x * 4u + simd_id) * 2u;
    float q_scale = rsqrt(128.0f);
    float4 s0 = float4(0.0f);
    float4 s1 = float4(0.0f);

    for (uint ti = 0; ti < T; ti++) {
        if (ti > 0u && doc_id[ti] != doc_id[ti - 1u]) {
            s0 = float4(0.0f);
            s1 = float4(0.0f);
        }
        if (save_ck != 0u && (ti % chunk_sz) == 0u) {
            uint c = ti / chunk_sz;
            ulong base = ((ulong)c * H + h) * (64u * 128u);
            *(device float4 *)(s_ckpt + base + (v_base + 0u) * 128u + simd_lane * 4u) = s0;
            *(device float4 *)(s_ckpt + base + (v_base + 1u) * 128u + simd_lane * 4u) = s1;
        }
        device const float *gb = gb_in + (ulong)ti * (H * 4u);
        float decay = gb[h];
        s0 *= decay;
        s1 *= decay;
        #pragma unroll
        for (uint r = 0; r < 3u; r++) {
            float4 kv = *(device const float4 *)(k_norm + (ulong)ti * (H * 3u * 128u) + (h * 3u + r) * 128u + simd_lane * 4u);
            float2 vv = *(device const float2 *)(v_conv + (ulong)ti * (H * 3u * 64u)  + (h * 3u + r) * 64u  + v_base);
            float beta = gb[H + h * 3u + r];
            s0 += kv * ((vv.x - simd_sum(dot(s0, kv))) * beta);
            s1 += kv * ((vv.y - simd_sum(dot(s1, kv))) * beta);
        }
        float4 qv = *(device const float4 *)(q_norm + (ulong)ti * (H * 128u) + h * 128u + simd_lane * 4u);
        float o0 = simd_sum(dot(s0, qv)) * q_scale;
        float o1 = simd_sum(dot(s1, qv)) * q_scale;
        if (simd_lane == 0u) {
            *(device float2 *)(o_raw + (ulong)ti * (H * 64u) + h * 64u + v_base) = float2(o0, o1);
        }
    }
}

kernel void train_gdp_gate_norm_fwd_k(
    device const float *o_raw        [[buffer(0)]],
    device const float *fused_all    [[buffer(1)]],
    device const float *o_norm       [[buffer(2)]],
    device float       *out_all      [[buffer(3)]],
    constant uint      &H            [[buffer(4)]],
    constant uint      &fused_stride [[buffer(5)]],
    constant uint      &gate_off     [[buffer(6)]],
    constant float     &eps          [[buffer(7)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x, ti = tgid.y;
    ulong ho = (ulong)ti * (H * 64u) + h * 64u + tid;
    float o = o_raw[ho];
    float g = fused_all[(ulong)ti * fused_stride + gate_off + h * 64u + tid];
    float y = o * train_silu(g);
    float sq = simd_sum(y * y);
    threadgroup float sh[2];
    if (simd_lane == 0u) sh[simd_id] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv_rms = rsqrt((sh[0] + sh[1]) / 64.0f + eps);
    out_all[ho] = y * inv_rms * o_norm[h * 64u + tid];
}

kernel void train_gdp_gate_norm_bwd_k(
    device const float *o_raw        [[buffer(0)]],
    device const float *fused_all    [[buffer(1)]],
    device const float *o_norm       [[buffer(2)]],
    device const float *d_out        [[buffer(3)]],
    device float       *d_o_raw      [[buffer(4)]],
    device float       *d_fused      [[buffer(5)]],
    constant uint      &H            [[buffer(6)]],
    constant uint      &fused_stride [[buffer(7)]],
    constant uint      &gate_off     [[buffer(8)]],
    constant float     &eps          [[buffer(9)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.x, ti = tgid.y;
    ulong ho = (ulong)ti * (H * 64u) + h * 64u + tid;
    float o = o_raw[ho];
    float g = fused_all[(ulong)ti * fused_stride + gate_off + h * 64u + tid];
    float sg = train_silu(g);
    float y = o * sg;
    float dy_w = d_out[ho] * o_norm[h * 64u + tid];

    float sq = simd_sum(y * y);
    float dg = simd_sum(dy_w * y);
    threadgroup float sh_sq[2], sh_dg[2];
    if (simd_lane == 0u) { sh_sq[simd_id] = sq; sh_dg[simd_id] = dg; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv_rms = rsqrt((sh_sq[0] + sh_sq[1]) / 64.0f + eps);
    float mean_dg = (sh_dg[0] + sh_dg[1]) / 64.0f;
    float d_y = inv_rms * (dy_w - y * (inv_rms * inv_rms) * mean_dg);

    d_o_raw[ho] = d_y * sg;
    d_fused[(ulong)ti * fused_stride + gate_off + h * 64u + tid] = d_y * o * train_silu_bwd(g);
}

kernel void train_gdp_chunk_replay_fwd_k(
    device const float *s_ckpt    [[buffer(0)]],
    device const float *k_norm    [[buffer(1)]],
    device const float *v_conv    [[buffer(2)]],
    device const float *gb_in     [[buffer(3)]],
    device const uint  *doc_id    [[buffer(4)]],
    device float       *s_chunk   [[buffer(5)]],
    constant uint      &H         [[buffer(6)]],
    constant uint      &chunk_idx [[buffer(7)]],
    constant uint      &t_start   [[buffer(8)]],
    constant uint      &t_end     [[buffer(9)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint h = tgid.y;
    uint v_base = (tgid.x * 4u + simd_id) * 2u;
    ulong ck_base = ((ulong)chunk_idx * H + h) * (64u * 128u);
    float4 s0 = *(device const float4 *)(s_ckpt + ck_base + (v_base + 0u) * 128u + simd_lane * 4u);
    float4 s1 = *(device const float4 *)(s_ckpt + ck_base + (v_base + 1u) * 128u + simd_lane * 4u);

    for (uint ti = t_start; ti < t_end; ti++) {
        uint loc = ti - t_start;
        if (ti > t_start && doc_id[ti] != doc_id[ti - 1u]) {
            s0 = float4(0.0f);
            s1 = float4(0.0f);
        }
        ulong st_stride = (ulong)H * 64u * 128u;
        ulong base_prev = ((ulong)loc * 3u + 0u) * st_stride + (ulong)h * (64u * 128u);
        *(device float4 *)(s_chunk + base_prev + (v_base + 0u) * 128u + simd_lane * 4u) = s0;
        *(device float4 *)(s_chunk + base_prev + (v_base + 1u) * 128u + simd_lane * 4u) = s1;

        device const float *gb = gb_in + (ulong)ti * (H * 4u);
        float decay = gb[h];
        s0 *= decay;
        s1 *= decay;
        #pragma unroll
        for (uint r = 0; r < 3u; r++) {
            float4 kv = *(device const float4 *)(k_norm + (ulong)ti * (H * 3u * 128u) + (h * 3u + r) * 128u + simd_lane * 4u);
            float2 vv = *(device const float2 *)(v_conv + (ulong)ti * (H * 3u * 64u)  + (h * 3u + r) * 64u  + v_base);
            float beta = gb[H + h * 3u + r];
            s0 += kv * ((vv.x - simd_sum(dot(s0, kv))) * beta);
            s1 += kv * ((vv.y - simd_sum(dot(s1, kv))) * beta);
            if (r < 2u) {
                ulong base_r = ((ulong)loc * 3u + 1u + r) * st_stride + (ulong)h * (64u * 128u);
                *(device float4 *)(s_chunk + base_r + (v_base + 0u) * 128u + simd_lane * 4u) = s0;
                *(device float4 *)(s_chunk + base_r + (v_base + 1u) * 128u + simd_lane * 4u) = s1;
            }
        }
    }
}

kernel void train_gdp_chunk_bwd_k(
    device float       *dS_carry [[buffer(0)]],
    device const float *s_chunk  [[buffer(1)]],
    device const float *q_norm   [[buffer(2)]],
    device const float *k_norm   [[buffer(3)]],
    device const float *v_conv   [[buffer(4)]],
    device const float *gb_in    [[buffer(5)]],
    device const uint  *doc_id   [[buffer(6)]],
    device const float *d_o_raw  [[buffer(7)]],
    device float       *d_q_norm [[buffer(8)]],
    device float       *d_k_norm [[buffer(9)]],
    device float       *d_v_conv [[buffer(10)]],
    device float       *d_gb     [[buffer(11)]],
    constant uint      &H        [[buffer(12)]],
    constant uint      &t_start  [[buffer(13)]],
    constant uint      &t_end    [[buffer(14)]],
    uint h         [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sh_vec[8][128];
    threadgroup float sh_sc[8];
    threadgroup float sh_do[64];
    threadgroup float sh_v[3][64];

    float4 dS[8];
    for (uint p = 0; p < 8u; p++) {
        uint j = simd_id + p * 8u;
        dS[p] = *(device const float4 *)(dS_carry + (h * 64u + j) * 128u + simd_lane * 4u);
    }

    float q_scale = rsqrt(128.0f);
    ulong st_stride = (ulong)H * 64u * 128u;

    for (int t_i = int(t_end) - 1; t_i >= int(t_start); t_i--) {
        uint ti = uint(t_i);
        uint loc = ti - t_start;

        if (tid < 64u) {
            sh_do[tid] = d_o_raw[(ulong)ti * (H * 64u) + h * 64u + tid];
            for (uint r = 0; r < 3u; r++)
                sh_v[r][tid] = v_conv[(ulong)ti * (H * 3u * 64u) + (h * 3u + r) * 64u + tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device const float *gb = gb_in + (ulong)ti * (H * 4u);
        float decay = gb[h];
        float4 qv = *(device const float4 *)(q_norm + (ulong)ti * (H * 128u) + h * 128u + simd_lane * 4u);

        ulong base_s2 = ((ulong)loc * 3u + 2u) * st_stride + (ulong)h * (64u * 128u);
        float4 k2 = *(device const float4 *)(k_norm + (ulong)ti * (H * 3u * 128u) + (h * 3u + 2u) * 128u + simd_lane * 4u);
        float b2 = gb[H + h * 3u + 2u];

        float4 dq_part = float4(0.0f);
        float4 dk2_part = float4(0.0f);
        float dbeta2_part = 0.0f;

        for (uint p = 0; p < 8u; p++) {
            uint j = simd_id + p * 8u;
            float4 s2_row = *(device const float4 *)(s_chunk + base_s2 + j * 128u + simd_lane * 4u);
            float pred2 = simd_sum(dot(s2_row, k2));
            float diff2 = sh_v[2][j] - pred2;
            float4 s3_row = s2_row + k2 * (diff2 * b2);

            float do_j = sh_do[j] * q_scale;
            dq_part += s3_row * do_j;
            dS[p] += qv * do_j;

            float u2 = simd_sum(dot(dS[p], k2));
            if (simd_lane == 0u) {
                d_v_conv[(ulong)ti * (H * 3u * 64u) + (h * 3u + 2u) * 64u + j] = u2 * b2;
                dbeta2_part += u2 * diff2;
            }
            dk2_part += dS[p] * (diff2 * b2) - s2_row * (u2 * b2);
            dS[p] -= k2 * (u2 * b2);
        }

        *(threadgroup float4 *)(&sh_vec[simd_id][simd_lane * 4u]) = dq_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float4 sum_dq = float4(0.0f);
            for (uint s = 0; s < 8u; s++) sum_dq += *(threadgroup float4 *)(&sh_vec[s][simd_lane * 4u]);
            *(device float4 *)(d_q_norm + (ulong)ti * (H * 128u) + h * 128u + simd_lane * 4u) = sum_dq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        *(threadgroup float4 *)(&sh_vec[simd_id][simd_lane * 4u]) = dk2_part;
        if (simd_lane == 0u) sh_sc[simd_id] = dbeta2_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float4 sum_dk = float4(0.0f);
            for (uint s = 0; s < 8u; s++) sum_dk += *(threadgroup float4 *)(&sh_vec[s][simd_lane * 4u]);
            *(device float4 *)(d_k_norm + (ulong)ti * (H * 3u * 128u) + (h * 3u + 2u) * 128u + simd_lane * 4u) = sum_dk;
            if (simd_lane == 0u) {
                float sb = 0.0f;
                for (uint s = 0; s < 8u; s++) sb += sh_sc[s];
                d_gb[(ulong)ti * (H * 4u) + H + h * 3u + 2u] = sb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong base_s1 = ((ulong)loc * 3u + 1u) * st_stride + (ulong)h * (64u * 128u);
        float4 k1 = *(device const float4 *)(k_norm + (ulong)ti * (H * 3u * 128u) + (h * 3u + 1u) * 128u + simd_lane * 4u);
        float b1 = gb[H + h * 3u + 1u];
        float4 dk1_part = float4(0.0f);
        float dbeta1_part = 0.0f;
        for (uint p = 0; p < 8u; p++) {
            uint j = simd_id + p * 8u;
            float4 s1_row = *(device const float4 *)(s_chunk + base_s1 + j * 128u + simd_lane * 4u);
            float pred1 = simd_sum(dot(s1_row, k1));
            float diff1 = sh_v[1][j] - pred1;
            float u1 = simd_sum(dot(dS[p], k1));
            if (simd_lane == 0u) {
                d_v_conv[(ulong)ti * (H * 3u * 64u) + (h * 3u + 1u) * 64u + j] = u1 * b1;
                dbeta1_part += u1 * diff1;
            }
            dk1_part += dS[p] * (diff1 * b1) - s1_row * (u1 * b1);
            dS[p] -= k1 * (u1 * b1);
        }
        *(threadgroup float4 *)(&sh_vec[simd_id][simd_lane * 4u]) = dk1_part;
        if (simd_lane == 0u) sh_sc[simd_id] = dbeta1_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float4 sum_dk = float4(0.0f);
            for (uint s = 0; s < 8u; s++) sum_dk += *(threadgroup float4 *)(&sh_vec[s][simd_lane * 4u]);
            *(device float4 *)(d_k_norm + (ulong)ti * (H * 3u * 128u) + (h * 3u + 1u) * 128u + simd_lane * 4u) = sum_dk;
            if (simd_lane == 0u) {
                float sb = 0.0f;
                for (uint s = 0; s < 8u; s++) sb += sh_sc[s];
                d_gb[(ulong)ti * (H * 4u) + H + h * 3u + 1u] = sb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        ulong base_sp = ((ulong)loc * 3u + 0u) * st_stride + (ulong)h * (64u * 128u);
        float4 k0 = *(device const float4 *)(k_norm + (ulong)ti * (H * 3u * 128u) + (h * 3u + 0u) * 128u + simd_lane * 4u);
        float b0 = gb[H + h * 3u + 0u];
        float4 dk0_part = float4(0.0f);
        float dbeta0_part = 0.0f;
        float ddecay_part = 0.0f;
        bool reset_before = (ti == 0u) || (doc_id[ti] != doc_id[ti - 1u]);

        for (uint p = 0; p < 8u; p++) {
            uint j = simd_id + p * 8u;
            float4 sp_row = *(device const float4 *)(s_chunk + base_sp + j * 128u + simd_lane * 4u);
            float4 s0_row = sp_row * decay;
            float pred0 = simd_sum(dot(s0_row, k0));
            float diff0 = sh_v[0][j] - pred0;
            float u0 = simd_sum(dot(dS[p], k0));
            if (simd_lane == 0u) {
                d_v_conv[(ulong)ti * (H * 3u * 64u) + (h * 3u + 0u) * 64u + j] = u0 * b0;
                dbeta0_part += u0 * diff0;
            }
            dk0_part += dS[p] * (diff0 * b0) - s0_row * (u0 * b0);
            dS[p] -= k0 * (u0 * b0);

            ddecay_part += simd_sum(dot(dS[p], sp_row));
            dS[p] = reset_before ? float4(0.0f) : (dS[p] * decay);
        }
        *(threadgroup float4 *)(&sh_vec[simd_id][simd_lane * 4u]) = dk0_part;
        if (simd_lane == 0u) sh_sc[simd_id] = dbeta0_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_id == 0u) {
            float4 sum_dk = float4(0.0f);
            for (uint s = 0; s < 8u; s++) sum_dk += *(threadgroup float4 *)(&sh_vec[s][simd_lane * 4u]);
            *(device float4 *)(d_k_norm + (ulong)ti * (H * 3u * 128u) + (h * 3u + 0u) * 128u + simd_lane * 4u) = sum_dk;
            if (simd_lane == 0u) {
                float sb = 0.0f;
                for (uint s = 0; s < 8u; s++) sb += sh_sc[s];
                d_gb[(ulong)ti * (H * 4u) + H + h * 3u + 0u] = sb;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (simd_lane == 0u) sh_sc[simd_id] = ddecay_part;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float sd = 0.0f;
            for (uint s = 0; s < 8u; s++) sd += sh_sc[s];
            d_gb[(ulong)ti * (H * 4u) + h] = sd;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint p = 0; p < 8u; p++) {
        uint j = simd_id + p * 8u;
        *(device float4 *)(dS_carry + (h * 64u + j) * 128u + simd_lane * 4u) = dS[p];
    }
}

kernel void train_gdp_prep_bwd_k(
    device const float *q_norm       [[buffer(0)]],
    device const float *k_norm       [[buffer(1)]],
    device const float *inv_norms    [[buffer(2)]],
    device const float *gb_in        [[buffer(3)]],
    device const float *fused_all    [[buffer(4)]],
    device const float *neg_exp_a    [[buffer(5)]],
    device const float *dt_bias      [[buffer(6)]],
    device const float *d_q_norm     [[buffer(7)]],
    device const float *d_k_norm     [[buffer(8)]],
    device const float *d_gb         [[buffer(9)]],
    device float       *d_q_conv     [[buffer(10)]],
    device float       *d_k_conv     [[buffer(11)]],
    device float       *d_fused      [[buffer(12)]],
    constant uint      &H            [[buffer(13)]],
    constant uint      &T            [[buffer(14)]],
    constant uint      &fused_stride [[buffer(15)]],
    constant uint      &beta_off     [[buffer(16)]],
    constant uint      &decay_off    [[buffer(17)]],
    constant float     &lower_bnd    [[buffer(18)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.y;
    if (ti >= T) return;
    uint h = tgid.x;
    if (simd_id == 0u) {
        ulong off = (ulong)ti * (H * 128u) + h * 128u + simd_lane * 4u;
        float4 y  = *(device const float4 *)(q_norm + off);
        float4 dy = *(device const float4 *)(d_q_norm + off);
        float inv = inv_norms[((ulong)ti * H + h) * 4u + 0u];
        float dt  = simd_sum(dot(dy, y));
        *(device float4 *)(d_q_conv + off) = (dy - y * dt) * inv;

        if (simd_lane < 3u) {
            float b  = gb_in[(ulong)ti * (H * 4u) + H + h * 3u + simd_lane];
            float db = d_gb[(ulong)ti * (H * 4u) + H + h * 3u + simd_lane];
            d_fused[(ulong)ti * fused_stride + beta_off + h * 3u + simd_lane] = db * b * (1.0f - b);
        }
        if (simd_lane == 0u) {
            float u = fused_all[(ulong)ti * fused_stride + decay_off + h] + dt_bias[h];
            float g = neg_exp_a[h] * train_softplus(u);
            float dec = gb_in[(ulong)ti * (H * 4u) + h];
            float d_dec = d_gb[(ulong)ti * (H * 4u) + h];
            float dg = (lower_bnd < 0.0f && (g < lower_bnd || g > 0.0f)) ? 0.0f : (d_dec * dec);
            d_fused[(ulong)ti * fused_stride + decay_off + h] = dg * neg_exp_a[h] * train_sigmoid(u);
        }
    } else {
        uint s = simd_id - 1u;
        ulong off = (ulong)ti * (H * 3u * 128u) + (h * 3u + s) * 128u + simd_lane * 4u;
        float4 y  = *(device const float4 *)(k_norm + off);
        float4 dy = *(device const float4 *)(d_k_norm + off);
        float inv = inv_norms[((ulong)ti * H + h) * 4u + 1u + s];
        float dt  = simd_sum(dot(dy, y));
        *(device float4 *)(d_k_conv + off) = (dy - y * dt) * inv;
    }
}

// ============================================================================
// 6. Atomic-Free Causal MQA FlashAttention-2 Forward (with LSE) & Backward
//    head_dim = 256, n_kv_heads = 1, arbitrary nh >= 1 (16 Nano, 32 Flash, 2 test),
//    with doc_id sequence packing mask!
// ============================================================================

kernel void train_dsa_mqa_fwd_lse_k(
    device const float *Q      [[buffer(0)]],
    device const float *K      [[buffer(1)]],
    device const float *V      [[buffer(2)]],
    device const uint  *doc_id [[buffer(3)]],
    device float       *O      [[buffer(4)]],
    device float       *LSE    [[buffer(5)]],
    constant uint      &nh     [[buffer(6)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.x;
    uint h_base = tgid.y * 16u;
    uint h_cnt = min(16u, nh - h_base);
    uint d_ti = doc_id[ti];
    uint n_act = ti + 1u;
    float scale = rsqrt(256.0f);

    uint sg_q = simd_id >> 2;
    uint sg_k = simd_id & 3u;

    threadgroup float sh_kv[2080];
    threadgroup float sh_q[16][36];
    threadgroup float sh_p[16][36];
    threadgroup float sh_diag[2][64];
    threadgroup float sh_m[16];
    threadgroup float sh_l[16];
    threadgroup uint  sh_mask[32];
    threadgroup uint  sh_rescale_flag[8];

    if (tid < 16u)  { sh_m[tid] = -INFINITY; sh_l[tid] = 0.0f; }
    if (tid < 128u) { sh_diag[tid >> 6][tid & 63u] = 0.0f; }

    simdgroup_float8x8 o_acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++)
        #pragma unroll
        for (uint j = 0; j < 4u; j++)
            o_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *q_base = Q + ((ulong)ti * nh + h_base) * 256u;
    uint qr = tid >> 3, qc4 = (tid & 7u) << 2;
    uint vr = tid >> 6, vc4 = (tid & 63u) << 2;

    for (uint i0 = 0; i0 < n_act; i0 += 32u) {
        uint cnt = min(32u, n_act - i0);
        if (tid < 32u) sh_mask[tid] = (tid < cnt && doc_id[i0 + tid] == d_ti) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint any_valid = 0u;
        if (simd_id == 0u) any_valid = simd_sum(sh_mask[simd_lane]);
        if (tid == 0u) sh_rescale_flag[0] = any_valid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_rescale_flag[0] == 0u) continue;

        simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint d0 = 0; d0 < 256u; d0 += 32u) {
            if (tid < 128u) {
                *(threadgroup float4 *)(&sh_q[qr][qc4]) = (qr < h_cnt)
                    ? *(device const float4 *)(q_base + (ulong)qr * 256u + d0 + qc4)
                    : float4(0.0f);
            }
            *(threadgroup float4 *)(sh_kv + qr * 36u + qc4) = (qr < cnt && sh_mask[qr] != 0u)
                ? *(device const float4 *)(K + (ulong)(i0 + qr) * 256u + d0 + qc4)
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
            bool ok = (r < h_cnt && simd_lane < cnt && sh_mask[simd_lane] != 0u);
            float s = ok ? (sh_p[r][simd_lane] * scale) : -INFINITY;
            float m_blk = simd_max(s);
            float m_prev = sh_m[r];
            float l_prev = sh_l[r];
            float m_new = max(m_prev, m_blk);
            float e_old = (l_prev == 0.0f) ? 0.0f : ((m_new > m_prev) ? exp(m_prev - m_new) : 1.0f);
            float p = ok ? exp(s - m_new) : 0.0f;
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
                if (r < kvc && sh_mask[kv + r] != 0u) {
                    *(threadgroup float4 *)(sh_kv + r * 260u + vc4) =
                        *(device const float4 *)(V + (ulong)(i0 + kv + r) * 256u + vc4);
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
        sh_diag[tid >> 3][(tid & 7u) * 9u] = (tid < h_cnt) ? (1.0f / sh_l[tid]) : 0.0f;
        if (tid < h_cnt) LSE[(ulong)ti * nh + h_base + tid] = sh_m[tid] + log(sh_l[tid]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 inv0, inv1;
    simdgroup_load(inv0, sh_diag[0], 8u);
    simdgroup_load(inv1, sh_diag[1], 8u);
    if (h_cnt == 16u) {
        device float *oh = O + ((ulong)ti * nh + h_base) * 256u + simd_id * 32u;
        #pragma unroll
        for (uint j = 0; j < 4u; j++) {
            simdgroup_multiply(o_acc[0][j], inv0, o_acc[0][j]);
            simdgroup_multiply(o_acc[1][j], inv1, o_acc[1][j]);
            simdgroup_store(o_acc[0][j], oh + j * 8u, 256u);
            simdgroup_store(o_acc[1][j], oh + 8u * 256u + j * 8u, 256u);
        }
    } else {
        // Tail writeback via sh_kv[8][260] (two 8-row passes)
        for (uint hi = 0; hi < 2u; hi++) {
            simdgroup_float8x8 inv = (hi == 0u) ? inv0 : inv1;
            uint col0 = simd_id * 32u;
            #pragma unroll
            for (uint j = 0; j < 4u; j++) {
                simdgroup_multiply(o_acc[hi][j], inv, o_acc[hi][j]);
                simdgroup_store(o_acc[hi][j], sh_kv + col0 + j * 8u, 260u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pass = 0; pass < 2u; pass++) {
                uint r = vr + pass * 4u;
                uint hr = hi * 8u + r;
                if (hr < h_cnt) {
                    *(device float4 *)(O + ((ulong)ti * nh + h_base + hr) * 256u + vc4) =
                        *(threadgroup float4 *)(sh_kv + r * 260u + vc4);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void train_dsa_mqa_bwd_pre_k(
    device const float *O  [[buffer(0)]],
    device const float *dO [[buffer(1)]],
    device float       *D  [[buffer(2)]],
    constant uint      &nh [[buffer(3)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, ti = tgid.y;
    ulong base = ((ulong)ti * nh + h) * 256u + simd_lane * 8u;
    float4 o0 = *(device const float4 *)(O  + base);
    float4 o1 = *(device const float4 *)(O  + base + 4u);
    float4 g0 = *(device const float4 *)(dO + base);
    float4 g1 = *(device const float4 *)(dO + base + 4u);
    float s = simd_sum(dot(o0, g0) + dot(o1, g1));
    if (simd_lane == 0u) D[(ulong)ti * nh + h] = s;
}

kernel void train_dsa_mqa_bwd_dq_k(
    device const float *Q      [[buffer(0)]],
    device const float *K      [[buffer(1)]],
    device const float *V      [[buffer(2)]],
    device const float *dO     [[buffer(3)]],
    device const float *LSE    [[buffer(4)]],
    device const float *D      [[buffer(5)]],
    device const uint  *doc_id [[buffer(6)]],
    device float       *dQ     [[buffer(7)]],
    constant uint      &nh     [[buffer(8)]],
    uint2 tgid     [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint ti = tgid.x;
    uint h_base = tgid.y * 16u;
    uint h_cnt = min(16u, nh - h_base);
    uint d_ti = doc_id[ti];
    uint n_act = ti + 1u;
    float scale = rsqrt(256.0f);

    uint sg_q = simd_id >> 2;
    uint sg_k = simd_id & 3u;

    threadgroup float sh_kv[2080];
    threadgroup float sh_q[16][36];
    threadgroup float sh_s[16][36];
    threadgroup float sh_dp[16][36];
    threadgroup float sh_lse[16];
    threadgroup float sh_D[16];
    threadgroup uint  sh_mask[32];
    threadgroup uint  sh_any;

    if (tid < 16u) {
        sh_lse[tid] = (tid < h_cnt) ? LSE[(ulong)ti * nh + h_base + tid] : 0.0f;
        sh_D[tid]   = (tid < h_cnt) ? D[(ulong)ti * nh + h_base + tid]   : 0.0f;
    }

    simdgroup_float8x8 dq_acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++)
        #pragma unroll
        for (uint j = 0; j < 4u; j++)
            dq_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    device const float *q_base  = Q  + ((ulong)ti * nh + h_base) * 256u;
    device const float *do_base = dO + ((ulong)ti * nh + h_base) * 256u;
    uint qr = tid >> 3, qc4 = (tid & 7u) << 2;
    uint vr = tid >> 6, vc4 = (tid & 63u) << 2;

    for (uint i0 = 0; i0 < n_act; i0 += 32u) {
        uint cnt = min(32u, n_act - i0);
        if (tid < 32u) sh_mask[tid] = (tid < cnt && doc_id[i0 + tid] == d_ti) ? 1u : 0u;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint any_v = 0u;
        if (simd_id == 0u) any_v = simd_sum(sh_mask[simd_lane]);
        if (tid == 0u) sh_any = any_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_any == 0u) continue;

        simdgroup_float8x8 s_acc  = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 dp_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint d0 = 0; d0 < 256u; d0 += 32u) {
            if (tid < 128u) {
                *(threadgroup float4 *)(&sh_q[qr][qc4]) = (qr < h_cnt)
                    ? *(device const float4 *)(q_base + (ulong)qr * 256u + d0 + qc4)
                    : float4(0.0f);
            }
            *(threadgroup float4 *)(sh_kv + qr * 36u + qc4) = (qr < cnt && sh_mask[qr] != 0u)
                ? *(device const float4 *)(K + (ulong)(i0 + qr) * 256u + d0 + qc4)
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
        for (uint d0 = 0; d0 < 256u; d0 += 32u) {
            if (tid < 128u) {
                *(threadgroup float4 *)(&sh_q[qr][qc4]) = (qr < h_cnt)
                    ? *(device const float4 *)(do_base + (ulong)qr * 256u + d0 + qc4)
                    : float4(0.0f);
            }
            *(threadgroup float4 *)(sh_kv + qr * 36u + qc4) = (qr < cnt && sh_mask[qr] != 0u)
                ? *(device const float4 *)(V + (ulong)(i0 + qr) * 256u + d0 + qc4)
                : float4(0.0f);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma unroll
            for (uint kk = 0; kk < 32u; kk += 8u) {
                simdgroup_float8x8 a, b;
                simdgroup_load(a, &sh_q[sg_q * 8u][kk], 36u);
                simdgroup_load(b, sh_kv + (sg_k * 8u) * 36u + kk, 36u, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(dp_acc, a, b, dp_acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(s_acc,  &sh_s[sg_q * 8u][sg_k * 8u],  36u);
        simdgroup_store(dp_acc, &sh_dp[sg_q * 8u][sg_k * 8u], 36u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint rp = 0; rp < 2u; rp++) {
            uint r = simd_id * 2u + rp;
            bool ok = (r < h_cnt && simd_lane < cnt && sh_mask[simd_lane] != 0u);
            float p  = ok ? exp(sh_s[r][simd_lane] * scale - sh_lse[r]) : 0.0f;
            float ds = ok ? (p * (sh_dp[r][simd_lane] - sh_D[r]) * scale) : 0.0f;
            sh_s[r][simd_lane] = ds;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kv = 0; kv < cnt; kv += 8u) {
            uint kvc = min(8u, cnt - kv);
            for (uint pass = 0; pass < 2u; pass++) {
                uint r = vr + pass * 4u;
                if (r < kvc && sh_mask[kv + r] != 0u) {
                    *(threadgroup float4 *)(sh_kv + r * 260u + vc4) =
                        *(device const float4 *)(K + (ulong)(i0 + kv + r) * 256u + vc4);
                } else {
                    *(threadgroup float4 *)(sh_kv + r * 260u + vc4) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            simdgroup_float8x8 ds0, ds1, k0, k1, k2, k3;
            simdgroup_load(ds0, &sh_s[0u][kv], 36u);
            simdgroup_load(ds1, &sh_s[8u][kv], 36u);
            uint col0 = simd_id * 32u;
            simdgroup_load(k0, sh_kv + col0 + 0u,  260u);
            simdgroup_load(k1, sh_kv + col0 + 8u,  260u);
            simdgroup_load(k2, sh_kv + col0 + 16u, 260u);
            simdgroup_load(k3, sh_kv + col0 + 24u, 260u);
            simdgroup_multiply_accumulate(dq_acc[0][0], ds0, k0, dq_acc[0][0]);
            simdgroup_multiply_accumulate(dq_acc[0][1], ds0, k1, dq_acc[0][1]);
            simdgroup_multiply_accumulate(dq_acc[0][2], ds0, k2, dq_acc[0][2]);
            simdgroup_multiply_accumulate(dq_acc[0][3], ds0, k3, dq_acc[0][3]);
            simdgroup_multiply_accumulate(dq_acc[1][0], ds1, k0, dq_acc[1][0]);
            simdgroup_multiply_accumulate(dq_acc[1][1], ds1, k1, dq_acc[1][1]);
            simdgroup_multiply_accumulate(dq_acc[1][2], ds1, k2, dq_acc[1][2]);
            simdgroup_multiply_accumulate(dq_acc[1][3], ds1, k3, dq_acc[1][3]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (h_cnt == 16u) {
        device float *dqh = dQ + ((ulong)ti * nh + h_base) * 256u + simd_id * 32u;
        #pragma unroll
        for (uint j = 0; j < 4u; j++) {
            simdgroup_store(dq_acc[0][j], dqh + j * 8u, 256u);
            simdgroup_store(dq_acc[1][j], dqh + 8u * 256u + j * 8u, 256u);
        }
    } else {
        for (uint hi = 0; hi < 2u; hi++) {
            uint col0 = simd_id * 32u;
            #pragma unroll
            for (uint j = 0; j < 4u; j++) {
                simdgroup_store(dq_acc[hi][j], sh_kv + col0 + j * 8u, 260u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint pass = 0; pass < 2u; pass++) {
                uint r = vr + pass * 4u;
                uint hr = hi * 8u + r;
                if (hr < h_cnt) {
                    *(device float4 *)(dQ + ((ulong)ti * nh + h_base + hr) * 256u + vc4) =
                        *(threadgroup float4 *)(sh_kv + r * 260u + vc4);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void train_dsa_mqa_bwd_dkv_k(
    device const float *Q      [[buffer(0)]],
    device const float *K      [[buffer(1)]],
    device const float *V      [[buffer(2)]],
    device const float *dO     [[buffer(3)]],
    device const float *LSE    [[buffer(4)]],
    device const float *D      [[buffer(5)]],
    device const uint  *doc_id [[buffer(6)]],
    device float       *dK     [[buffer(7)]],
    device float       *dV     [[buffer(8)]],
    constant uint      &T      [[buffer(9)]],
    constant uint      &nh     [[buffer(10)]],
    uint tgid      [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint j0 = tgid * 16u;
    if (j0 >= T) return;
    uint kvc = min(16u, T - j0);
    float scale = rsqrt(256.0f);

    simdgroup_float8x8 dk_acc[2][4];
    simdgroup_float8x8 dv_acc[2][4];
    #pragma unroll
    for (uint i = 0; i < 2u; i++) {
        #pragma unroll
        for (uint j = 0; j < 4u; j++) {
            dk_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dv_acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    threadgroup float sh_full[16][260];
    threadgroup float sh_kv_sub[16][36];
    threadgroup float sh_p[16][20];
    threadgroup float sh_ds[16][20];
    threadgroup uint  sh_doc_k[16];
    threadgroup uint  sh_valid_k[16];
    threadgroup uint  sh_any;

    if (tid < 16u) sh_doc_k[tid] = (tid < kvc) ? doc_id[j0 + tid] : 0xFFFFFFFFu;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint lr = tid >> 6;
    uint lc4 = (tid & 63u) << 2;
    uint kr = tid >> 3;
    uint kc4 = (tid & 7u) << 2;

    for (uint ti = j0; ti < T; ti++) {
        uint d_ti = doc_id[ti];
        if (tid < 16u) {
            sh_valid_k[tid] = (tid < kvc && (j0 + tid) <= ti && sh_doc_k[tid] == d_ti) ? 1u : 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint any_v = 0u;
        if (simd_id == 0u) any_v = simd_sum(simd_lane < 16u ? sh_valid_k[simd_lane] : 0u);
        if (tid == 0u) sh_any = any_v;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sh_any == 0u) continue;

        for (uint h_base = 0; h_base < nh; h_base += 16u) {
            uint h_cnt = min(16u, nh - h_base);
            device const float *q_base  = Q  + ((ulong)ti * nh + h_base) * 256u;
            device const float *do_base = dO + ((ulong)ti * nh + h_base) * 256u;

            for (uint pass = 0; pass < 4u; pass++) {
                uint r = lr + pass * 4u;
                *(threadgroup float4 *)(&sh_full[r][lc4]) = (r < h_cnt)
                    ? *(device const float4 *)(q_base + (ulong)r * 256u + lc4)
                    : float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d0 = 0; d0 < 256u; d0 += 32u) {
                if (tid < 128u) {
                    *(threadgroup float4 *)(&sh_kv_sub[kr][kc4]) = (kr < kvc)
                        ? *(device const float4 *)(K + (ulong)(j0 + kr) * 256u + d0 + kc4)
                        : float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_id < 4u) {
                    uint sg_q = simd_id >> 1, sg_k = simd_id & 1u;
                    #pragma unroll
                    for (uint kk = 0; kk < 32u; kk += 8u) {
                        simdgroup_float8x8 a, b;
                        simdgroup_load(a, &sh_full[sg_q * 8u][d0 + kk], 260u);
                        simdgroup_load(b, &sh_kv_sub[sg_k * 8u][kk], 36u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(s_acc, a, b, s_acc);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (simd_id < 4u) {
                uint sg_q = simd_id >> 1, sg_k = simd_id & 1u;
                simdgroup_store(s_acc, &sh_p[sg_q * 8u][sg_k * 8u], 20u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0; pass < 4u; pass++) {
                uint r = lr + pass * 4u;
                *(threadgroup float4 *)(&sh_full[r][lc4]) = (r < h_cnt)
                    ? *(device const float4 *)(do_base + (ulong)r * 256u + lc4)
                    : float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 dp_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint d0 = 0; d0 < 256u; d0 += 32u) {
                if (tid < 128u) {
                    *(threadgroup float4 *)(&sh_kv_sub[kr][kc4]) = (kr < kvc)
                        ? *(device const float4 *)(V + (ulong)(j0 + kr) * 256u + d0 + kc4)
                        : float4(0.0f);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (simd_id < 4u) {
                    uint sg_q = simd_id >> 1, sg_k = simd_id & 1u;
                    #pragma unroll
                    for (uint kk = 0; kk < 32u; kk += 8u) {
                        simdgroup_float8x8 a, b;
                        simdgroup_load(a, &sh_full[sg_q * 8u][d0 + kk], 260u);
                        simdgroup_load(b, &sh_kv_sub[sg_k * 8u][kk], 36u, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(dp_acc, a, b, dp_acc);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (simd_id < 4u) {
                uint sg_q = simd_id >> 1, sg_k = simd_id & 1u;
                simdgroup_store(dp_acc, &sh_ds[sg_q * 8u][sg_k * 8u], 20u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint hr = tid >> 4;
                uint kc = tid & 15u;
                bool ok = (hr < h_cnt && sh_valid_k[kc] != 0u);
                float lse = ok ? LSE[(ulong)ti * nh + h_base + hr] : 0.0f;
                float Dv  = ok ? D[(ulong)ti * nh + h_base + hr]   : 0.0f;
                float p   = ok ? exp(sh_p[hr][kc] * scale - lse)   : 0.0f;
                float ds  = ok ? (p * (sh_ds[hr][kc] - Dv) * scale): 0.0f;
                sh_p[hr][kc]  = p;
                sh_ds[hr][kc] = ds;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            {
                uint col0 = simd_id * 32u;
                #pragma unroll
                for (uint hh = 0; hh < 16u; hh += 8u) {
                    simdgroup_float8x8 pt0, pt1, do0, do1, do2, do3;
                    simdgroup_load(pt0, &sh_p[hh][0u], 20u, ulong2(0, 0), true);
                    simdgroup_load(pt1, &sh_p[hh][8u], 20u, ulong2(0, 0), true);
                    simdgroup_load(do0, &sh_full[hh][col0 + 0u],  260u);
                    simdgroup_load(do1, &sh_full[hh][col0 + 8u],  260u);
                    simdgroup_load(do2, &sh_full[hh][col0 + 16u], 260u);
                    simdgroup_load(do3, &sh_full[hh][col0 + 24u], 260u);
                    simdgroup_multiply_accumulate(dv_acc[0][0], pt0, do0, dv_acc[0][0]);
                    simdgroup_multiply_accumulate(dv_acc[0][1], pt0, do1, dv_acc[0][1]);
                    simdgroup_multiply_accumulate(dv_acc[0][2], pt0, do2, dv_acc[0][2]);
                    simdgroup_multiply_accumulate(dv_acc[0][3], pt0, do3, dv_acc[0][3]);
                    simdgroup_multiply_accumulate(dv_acc[1][0], pt1, do0, dv_acc[1][0]);
                    simdgroup_multiply_accumulate(dv_acc[1][1], pt1, do1, dv_acc[1][1]);
                    simdgroup_multiply_accumulate(dv_acc[1][2], pt1, do2, dv_acc[1][2]);
                    simdgroup_multiply_accumulate(dv_acc[1][3], pt1, do3, dv_acc[1][3]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint pass = 0; pass < 4u; pass++) {
                uint r = lr + pass * 4u;
                *(threadgroup float4 *)(&sh_full[r][lc4]) = (r < h_cnt)
                    ? *(device const float4 *)(q_base + (ulong)r * 256u + lc4)
                    : float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                uint col0 = simd_id * 32u;
                #pragma unroll
                for (uint hh = 0; hh < 16u; hh += 8u) {
                    simdgroup_float8x8 dst0, dst1, q0, q1, q2, q3;
                    simdgroup_load(dst0, &sh_ds[hh][0u], 20u, ulong2(0, 0), true);
                    simdgroup_load(dst1, &sh_ds[hh][8u], 20u, ulong2(0, 0), true);
                    simdgroup_load(q0, &sh_full[hh][col0 + 0u],  260u);
                    simdgroup_load(q1, &sh_full[hh][col0 + 8u],  260u);
                    simdgroup_load(q2, &sh_full[hh][col0 + 16u], 260u);
                    simdgroup_load(q3, &sh_full[hh][col0 + 24u], 260u);
                    simdgroup_multiply_accumulate(dk_acc[0][0], dst0, q0, dk_acc[0][0]);
                    simdgroup_multiply_accumulate(dk_acc[0][1], dst0, q1, dk_acc[0][1]);
                    simdgroup_multiply_accumulate(dk_acc[0][2], dst0, q2, dk_acc[0][2]);
                    simdgroup_multiply_accumulate(dk_acc[0][3], dst0, q3, dk_acc[0][3]);
                    simdgroup_multiply_accumulate(dk_acc[1][0], dst1, q0, dk_acc[1][0]);
                    simdgroup_multiply_accumulate(dk_acc[1][1], dst1, q1, dk_acc[1][1]);
                    simdgroup_multiply_accumulate(dk_acc[1][2], dst1, q2, dk_acc[1][2]);
                    simdgroup_multiply_accumulate(dk_acc[1][3], dst1, q3, dk_acc[1][3]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint col0 = simd_id * 32u;
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        simdgroup_store(dk_acc[0][j], &sh_full[0u][col0 + j * 8u], 260u);
        simdgroup_store(dk_acc[1][j], &sh_full[8u][col0 + j * 8u], 260u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 4u; pass++) {
        uint r = lr + pass * 4u;
        if (r < kvc) {
            *(device float4 *)(dK + (ulong)(j0 + r) * 256u + lc4) = *(threadgroup float4 *)(&sh_full[r][lc4]);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (uint j = 0; j < 4u; j++) {
        simdgroup_store(dv_acc[0][j], &sh_full[0u][col0 + j * 8u], 260u);
        simdgroup_store(dv_acc[1][j], &sh_full[8u][col0 + j * 8u], 260u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint pass = 0; pass < 4u; pass++) {
        uint r = lr + pass * 4u;
        if (r < kvc) {
            *(device float4 *)(dV + (ulong)(j0 + r) * 256u + lc4) = *(threadgroup float4 *)(&sh_full[r][lc4]);
        }
    }
}

// ============================================================================
// 7. Chunked Cut Cross-Entropy + Fused F32 AdamW Optimizer
// ============================================================================

kernel void train_ce_loss_grad_k(
    device float       *logits      [[buffer(0)]],
    device const int   *targets     [[buffer(1)]],
    device float       *losses      [[buffer(2)]],
    constant uint      &V           [[buffer(3)]],
    constant float     &inv_n_valid [[buffer(4)]],
    uint b         [[threadgroup_position_in_grid]],
    uint tid       [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    device float *row = logits + (ulong)b * V;
    int tgt = targets[b];
    if (tgt < 0 || uint(tgt) >= V) {
        if (tid == 0u) losses[b] = 0.0f;
        uint v4 = V & ~3u;
        for (uint v = tid * 4u; v < v4; v += 1024u) *(device float4 *)(row + v) = float4(0.0f);
        for (uint v = v4 + tid; v < V; v += 256u) row[v] = 0.0f;
        return;
    }

    uint v4 = V & ~3u;
    float mx = -INFINITY;
    for (uint v = tid * 4u; v < v4; v += 1024u) {
        float4 x = *(device const float4 *)(row + v);
        mx = max(mx, max(max(x.x, x.y), max(x.z, x.w)));
    }
    for (uint v = v4 + tid; v < V; v += 256u) mx = max(mx, row[v]);
    mx = simd_max(mx);
    threadgroup float sh[8];
    if (simd_lane == 0u) sh[simd_id] = mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = sh[0];
        for (uint i = 1u; i < 8u; i++) m = max(m, sh[i]);
        sh[0] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float max_val = sh[0];

    float se = 0.0f;
    for (uint v = tid * 4u; v < v4; v += 1024u) {
        float4 x = *(device const float4 *)(row + v);
        float4 e = exp(x - max_val);
        se += (e.x + e.y) + (e.z + e.w);
    }
    for (uint v = v4 + tid; v < V; v += 256u) se += exp(row[v] - max_val);
    se = simd_sum(se);
    if (simd_lane == 0u) sh[simd_id] = se;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint i = 0; i < 8u; i++) tot += sh[i];
        float lse = max_val + log(tot);
        sh[0] = lse;
        losses[b] = lse - row[uint(tgt)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float lse = sh[0];

    uint ut = uint(tgt);
    for (uint v = tid * 4u; v < v4; v += 1024u) {
        float4 x = *(device const float4 *)(row + v);
        float4 p = exp(x - lse);
        if (ut >= v && ut < v + 4u) {
            uint k = ut - v;
            if (k == 0u) p.x -= 1.0f;
            else if (k == 1u) p.y -= 1.0f;
            else if (k == 2u) p.z -= 1.0f;
            else p.w -= 1.0f;
        }
        *(device float4 *)(row + v) = p * inv_n_valid;
    }
    for (uint v = v4 + tid; v < V; v += 256u) {
        float p = exp(row[v] - lse) - ((v == ut) ? 1.0f : 0.0f);
        row[v] = p * inv_n_valid;
    }
}

kernel void train_adamw_step_k(
    device float *param       [[buffer(0)]],
    device float *grad        [[buffer(1)]],
    device float *m_buf       [[buffer(2)]],
    device float *v_buf       [[buffer(3)]],
    constant uint  &n         [[buffer(4)]],
    constant float &lr        [[buffer(5)]],
    constant float &beta1     [[buffer(6)]],
    constant float &beta2     [[buffer(7)]],
    constant float &eps       [[buffer(8)]],
    constant float &wd        [[buffer(9)]],
    constant float &bc1_inv   [[buffer(10)]],
    constant float &bc2_inv   [[buffer(11)]],
    constant float &grad_scale [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= n) return;
    float p = param[gid];
    float g = grad[gid] * grad_scale;
    float m = beta1 * m_buf[gid] + (1.0f - beta1) * g;
    float v = beta2 * v_buf[gid] + (1.0f - beta2) * (g * g);
    m_buf[gid] = m;
    v_buf[gid] = v;
    float m_hat = m * bc1_inv;
    float v_hat = v * bc2_inv;
    p = p * (1.0f - lr * wd) - lr * (m_hat / (sqrt(v_hat) + eps));
    param[gid] = p;
    grad[gid] = 0.0f;
}

// Gather two [total_slots, lat] tensors (`x_pack`, `d_out_pack`) into contiguous wave-local
// `[sub_slots, lat]` buffers (`w_x`, `w_dout`) using `slot_src[sub_slots]` inside the wave CB.
kernel void train_wave_gather_pair_k(
    device const float *x_src     [[buffer(0)]],
    device const float *dout_src  [[buffer(1)]],
    device const uint  *slot_src  [[buffer(2)]],
    device float       *x_dst     [[buffer(3)]],
    device float       *dout_dst  [[buffer(4)]],
    constant uint      &lat       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint loc = gid.y;
    if (c >= lat) return;
    uint src = slot_src[loc];
    ulong s_idx = (ulong)src * lat + c;
    ulong d_idx = (ulong)loc * lat + c;
    x_dst[d_idx] = x_src[s_idx];
    dout_dst[d_idx] = dout_src[s_idx];
}

// Scatter wave-local `[sub_slots, lat]` gradient `w_dx` back to `d_x_pack[slot_dst[loc], :]`.
kernel void train_wave_scatter_k(
    device const float *dx_src    [[buffer(0)]],
    device const uint  *slot_dst  [[buffer(1)]],
    device float       *dx_dst    [[buffer(2)]],
    constant uint      &lat       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint c = gid.x;
    uint loc = gid.y;
    if (c >= lat) return;
    uint dst = slot_dst[loc];
    dx_dst[(ulong)dst * lat + c] = dx_src[(ulong)loc * lat + c];
}
