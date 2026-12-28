// SM 86 Tensor Core prefill GEMM (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
// with Dual-Half FP22 activation splitting and per-group-128 FP32 scaling,
// plus tiled FP32 dense_linear_gemm fallback when cuBLAS is absent.

__device__ __forceinline__ unsigned short f32_to_f16_bits(float x) {
    unsigned short h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(x));
    return h;
}

__device__ __forceinline__ float f16_bits_to_f32(unsigned short h) {
    float x;
    asm("cvt.f32.f16 %0, %1;" : "=f"(x) : "h"(h));
    return x;
}

__device__ __forceinline__ void split_fp22(float x, unsigned short& hi_bits, unsigned short& lo_bits) {
    hi_bits = f32_to_f16_bits(x);
    float hi_f = f16_bits_to_f32(hi_bits);
    lo_bits = f32_to_f16_bits(x - hi_f);
}

__device__ __forceinline__ void mma_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

// Decode 16 unscaled weights for one row into `dst_hi[0..16]` (and `dst_lo[0..16]` for NF4) as FP16 bits.
// INT8 ([-127..127]) and Ternary ({-1,0,1}) are bit-exact in FP16; NF4 splits into Dual-Half FP22.
// All 128 threads execute uniformly so NF4 warp-shuffles remain convergent.
__device__ __forceinline__ void decode_16_to_f16(
    unsigned short* dst_hi,
    unsigned short* dst_lo,
    const unsigned char* codes,
    unsigned int row,
    unsigned int rows,
    unsigned int k_col,
    unsigned int width,
    unsigned int format,
    float nf4_lut
) {
    bool valid = row < rows;
    if (format == 2u) {
        uint4 c = valid
            ? *reinterpret_cast<const uint4*>(codes + row_offset(row, width) + k_col)
            : make_uint4(0u, 0u, 0u, 0u);
        unsigned int words[4] = {c.x, c.y, c.z, c.w};
        #pragma unroll
        for (int i = 0; i < 4; i++) {
            unsigned int w = words[i];
            dst_hi[i * 4 + 0] = f32_to_f16_bits(static_cast<float>(static_cast<int>(static_cast<signed char>(w & 0xffu))));
            dst_hi[i * 4 + 1] = f32_to_f16_bits(static_cast<float>(static_cast<int>(static_cast<signed char>((w >> 8u) & 0xffu))));
            dst_hi[i * 4 + 2] = f32_to_f16_bits(static_cast<float>(static_cast<int>(static_cast<signed char>((w >> 16u) & 0xffu))));
            dst_hi[i * 4 + 3] = f32_to_f16_bits(static_cast<float>(static_cast<int>(static_cast<signed char>(w >> 24u))));
        }
    } else if (format == 1u) {
        uint2 c = valid
            ? *reinterpret_cast<const uint2*>(codes + row_offset(row, width >> 1) + (k_col >> 1))
            : make_uint2(0u, 0u);
        unsigned int words[2] = {c.x, c.y};
        #pragma unroll
        for (int i = 0; i < 2; i++) {
            unsigned int w = words[i];
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                float val = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>((w >> (j * 4)) & 15u));
                unsigned short hi, lo;
                split_fp22(valid ? val : 0.0f, hi, lo);
                dst_hi[i * 8 + j] = hi;
                dst_lo[i * 8 + j] = lo;
            }
        }
    } else {
        unsigned int c = valid
            ? *reinterpret_cast<const unsigned int*>(codes + row_offset(row, width >> 2) + (k_col >> 2))
            : 0u;
        #pragma unroll
        for (int j = 0; j < 16; j++) {
            float val = valid ? static_cast<float>(static_cast<int>((c >> (j * 2)) & 3u) - 1) : 0.0f;
            dst_hi[j] = f32_to_f16_bits(val);
        }
    }
}

__device__ __forceinline__ void load_a_tile_fp22(
    unsigned short a_hi[32][40],
    unsigned short a_lo[32][40],
    const float* in,
    const float* up,
    bool fused,
    unsigned int m_base,
    unsigned int tokens,
    unsigned int k_base,
    unsigned int width,
    unsigned int tid
) {
    // 128 threads load 32x32 = 1024 floats (8 floats/thread).
    unsigned int m = tid >> 2;
    unsigned int k0 = (tid & 3u) * 8u;
    bool valid_m = (m_base + m) < tokens;
    const float* in_ptr = in + row_offset(m_base + m, width) + k_base + k0;
    const float* up_ptr = up + row_offset(m_base + m, width) + k_base + k0;
    #pragma unroll
    for (unsigned int j = 0u; j < 8u; j++) {
        float val = 0.0f;
        if (valid_m) {
            val = in_ptr[j];
            if (fused) val = silu_fn(val) * up_ptr[j];
        }
        unsigned short hi, lo;
        split_fp22(val, hi, lo);
        a_hi[m][k0 + j] = hi;
        a_lo[m][k0 + j] = lo;
    }
}

__device__ __forceinline__ void mma_step_32x64(
    float grp[4][4],
    const unsigned short a_hi[32][40],
    const unsigned short a_lo[32][40],
    const unsigned short b_hi[64][40],
    const unsigned short b_lo[64][40],
    bool has_b_lo,
    unsigned int warp_m,
    unsigned int warp_n,
    unsigned int group_id,
    unsigned int t_in_group
) {
    unsigned int m0 = warp_m * 16u + group_id;
    unsigned int m1 = m0 + 8u;
    unsigned int n_off = warp_n * 32u + group_id;

    #pragma unroll
    for (unsigned int k_step = 0u; k_step < 2u; k_step++) {
        unsigned int k0 = k_step * 16u + t_in_group * 2u;
        unsigned int k8 = k0 + 8u;

        unsigned int ah0 = *reinterpret_cast<const unsigned int*>(&a_hi[m0][k0]);
        unsigned int ah1 = *reinterpret_cast<const unsigned int*>(&a_hi[m1][k0]);
        unsigned int ah2 = *reinterpret_cast<const unsigned int*>(&a_hi[m0][k8]);
        unsigned int ah3 = *reinterpret_cast<const unsigned int*>(&a_hi[m1][k8]);

        unsigned int al0 = *reinterpret_cast<const unsigned int*>(&a_lo[m0][k0]);
        unsigned int al1 = *reinterpret_cast<const unsigned int*>(&a_lo[m1][k0]);
        unsigned int al2 = *reinterpret_cast<const unsigned int*>(&a_lo[m0][k8]);
        unsigned int al3 = *reinterpret_cast<const unsigned int*>(&a_lo[m1][k8]);

        #pragma unroll
        for (unsigned int ni = 0u; ni < 4u; ni++) {
            unsigned int bn = n_off + ni * 8u;
            unsigned int b0 = *reinterpret_cast<const unsigned int*>(&b_hi[bn][k0]);
            unsigned int b1 = *reinterpret_cast<const unsigned int*>(&b_hi[bn][k8]);
            mma_m16n8k16(grp[ni][0], grp[ni][1], grp[ni][2], grp[ni][3], ah0, ah1, ah2, ah3, b0, b1);
            mma_m16n8k16(grp[ni][0], grp[ni][1], grp[ni][2], grp[ni][3], al0, al1, al2, al3, b0, b1);
            if (has_b_lo) {
                unsigned int bl0 = *reinterpret_cast<const unsigned int*>(&b_lo[bn][k0]);
                unsigned int bl1 = *reinterpret_cast<const unsigned int*>(&b_lo[bn][k8]);
                mma_m16n8k16(grp[ni][0], grp[ni][1], grp[ni][2], grp[ni][3], ah0, ah1, ah2, ah3, bl0, bl1);
            }
        }
    }
}

// Params: [tokens, output_rows, input_width, format, fused_activation].
// Grid: (ceil(rows/64), ceil(tokens/32), 1), Block: (128, 1, 1).
extern "C" __global__ void packed_linear_mma(
    float* out,
    const float* in,
    const unsigned char* codes,
    const float* scales,
    const float* up,
    Params p
) {
    unsigned int tokens = p.v[0];
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format = p.v[3];
    bool fused = p.v[4] != 0u;
    unsigned int groups = width >> 7;

    unsigned int n_base = blockIdx.x * 64u;
    unsigned int m_base = blockIdx.y * 32u;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_m = warp >> 1;
    unsigned int warp_n = warp & 1u;
    unsigned int group_id = lane >> 2;
    unsigned int t_in_group = lane & 3u;
    float nf4_lut = (lane < 16u) ? NF4[lane] : 0.0f;

    __shared__ unsigned short a_hi[32][40];
    __shared__ unsigned short a_lo[32][40];
    __shared__ unsigned short b_hi[64][40];
    __shared__ unsigned short b_lo[64][40];

    bool has_b_lo = (format == 1u);
    float acc[4][4] = {{0.0f}};

    #pragma unroll 1
    for (unsigned int g = 0u; g < groups; g++) {
        float grp[4][4] = {{0.0f}};
        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; sub++) {
            unsigned int k_base = g * 128u + sub * 32u;
            load_a_tile_fp22(a_hi, a_lo, in, up, fused, m_base, tokens, k_base, width, tid);
            unsigned int b_row = tid >> 1;
            unsigned int b_k = (tid & 1u) * 16u;
            decode_16_to_f16(&b_hi[b_row][b_k], &b_lo[b_row][b_k], codes, n_base + b_row, rows, k_base + b_k, width, format, nf4_lut);
            __syncthreads();
            mma_step_32x64(grp, a_hi, a_lo, b_hi, b_lo, has_b_lo, warp_m, warp_n, group_id, t_in_group);
            __syncthreads();
        }
        #pragma unroll
        for (unsigned int ni = 0u; ni < 4u; ni++) {
            unsigned int c0 = n_base + warp_n * 32u + ni * 8u + t_in_group * 2u;
            unsigned int c1 = c0 + 1u;
            float sc0 = (c0 < rows) ? scales[row_offset(c0, groups) + g] : 0.0f;
            float sc1 = (c1 < rows) ? scales[row_offset(c1, groups) + g] : 0.0f;
            acc[ni][0] += grp[ni][0] * sc0;
            acc[ni][1] += grp[ni][1] * sc1;
            acc[ni][2] += grp[ni][2] * sc0;
            acc[ni][3] += grp[ni][3] * sc1;
        }
    }

    unsigned int r0 = m_base + warp_m * 16u + group_id;
    unsigned int r1 = r0 + 8u;
    #pragma unroll
    for (unsigned int ni = 0u; ni < 4u; ni++) {
        unsigned int c0 = n_base + warp_n * 32u + ni * 8u + t_in_group * 2u;
        unsigned int c1 = c0 + 1u;
        if (r0 < tokens) {
            if (c0 < rows) out[row_offset(r0, rows) + c0] = acc[ni][0];
            if (c1 < rows) out[row_offset(r0, rows) + c1] = acc[ni][1];
        }
        if (r1 < tokens) {
            if (c0 < rows) out[row_offset(r1, rows) + c0] = acc[ni][2];
            if (c1 < rows) out[row_offset(r1, rows) + c1] = acc[ni][3];
        }
    }
}

// Params: [tokens, output_rows, input_width, format_a, format_b, fused_epilogue].
// Grid: (ceil(rows/64), ceil(tokens/32), 1), Block: (128, 1, 1).
extern "C" __global__ void packed_pair_mma(
    float* out_a,
    float* out_b,
    const float* in,
    const unsigned char* codes_a,
    const float* scales_a,
    const unsigned char* codes_b,
    const float* scales_b,
    Params p
) {
    unsigned int tokens = p.v[0];
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format_a = p.v[3];
    unsigned int format_b = p.v[4];
    bool fused = p.v[5] != 0u;
    unsigned int groups = width >> 7;

    unsigned int n_base = blockIdx.x * 64u;
    unsigned int m_base = blockIdx.y * 32u;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    unsigned int warp_m = warp >> 1;
    unsigned int warp_n = warp & 1u;
    unsigned int group_id = lane >> 2;
    unsigned int t_in_group = lane & 3u;
    float nf4_lut = (lane < 16u) ? NF4[lane] : 0.0f;

    __shared__ unsigned short a_hi[32][40];
    __shared__ unsigned short a_lo[32][40];
    __shared__ unsigned short b_hi[64][40];
    __shared__ unsigned short b_lo[64][40];

    bool has_b_lo_a = (format_a == 1u);
    bool has_b_lo_b = (format_b == 1u);
    float acc_a[4][4] = {{0.0f}};
    float acc_b[4][4] = {{0.0f}};

    #pragma unroll 1
    for (unsigned int g = 0u; g < groups; g++) {
        float grp_a[4][4] = {{0.0f}};
        float grp_b[4][4] = {{0.0f}};
        #pragma unroll
        for (unsigned int sub = 0u; sub < 4u; sub++) {
            unsigned int k_base = g * 128u + sub * 32u;
            load_a_tile_fp22(a_hi, a_lo, in, in, false, m_base, tokens, k_base, width, tid);
            unsigned int b_row = tid >> 1;
            unsigned int b_k = (tid & 1u) * 16u;
            decode_16_to_f16(&b_hi[b_row][b_k], &b_lo[b_row][b_k], codes_a, n_base + b_row, rows, k_base + b_k, width, format_a, nf4_lut);
            __syncthreads();
            mma_step_32x64(grp_a, a_hi, a_lo, b_hi, b_lo, has_b_lo_a, warp_m, warp_n, group_id, t_in_group);
            __syncthreads();
            decode_16_to_f16(&b_hi[b_row][b_k], &b_lo[b_row][b_k], codes_b, n_base + b_row, rows, k_base + b_k, width, format_b, nf4_lut);
            __syncthreads();
            mma_step_32x64(grp_b, a_hi, a_lo, b_hi, b_lo, has_b_lo_b, warp_m, warp_n, group_id, t_in_group);
            __syncthreads();
        }
        #pragma unroll
        for (unsigned int ni = 0u; ni < 4u; ni++) {
            unsigned int c0 = n_base + warp_n * 32u + ni * 8u + t_in_group * 2u;
            unsigned int c1 = c0 + 1u;
            float sa0 = (c0 < rows) ? scales_a[c0 * groups + g] : 0.0f;
            float sa1 = (c1 < rows) ? scales_a[c1 * groups + g] : 0.0f;
            float sb0 = (c0 < rows) ? scales_b[c0 * groups + g] : 0.0f;
            float sb1 = (c1 < rows) ? scales_b[c1 * groups + g] : 0.0f;
            acc_a[ni][0] += grp_a[ni][0] * sa0;
            acc_a[ni][1] += grp_a[ni][1] * sa1;
            acc_a[ni][2] += grp_a[ni][2] * sa0;
            acc_a[ni][3] += grp_a[ni][3] * sa1;
            acc_b[ni][0] += grp_b[ni][0] * sb0;
            acc_b[ni][1] += grp_b[ni][1] * sb1;
            acc_b[ni][2] += grp_b[ni][2] * sb0;
            acc_b[ni][3] += grp_b[ni][3] * sb1;
        }
    }

    unsigned int r0 = m_base + warp_m * 16u + group_id;
    unsigned int r1 = r0 + 8u;
    #pragma unroll
    for (unsigned int ni = 0u; ni < 4u; ni++) {
        unsigned int c0 = n_base + warp_n * 32u + ni * 8u + t_in_group * 2u;
        unsigned int c1 = c0 + 1u;
        if (fused) {
            if (r0 < tokens) {
                if (c0 < rows) out_a[r0 * rows + c0] = silu_fn(acc_a[ni][0]) * acc_b[ni][0];
                if (c1 < rows) out_a[r0 * rows + c1] = silu_fn(acc_a[ni][1]) * acc_b[ni][1];
            }
            if (r1 < tokens) {
                if (c0 < rows) out_a[r1 * rows + c0] = silu_fn(acc_a[ni][2]) * acc_b[ni][2];
                if (c1 < rows) out_a[r1 * rows + c1] = silu_fn(acc_a[ni][3]) * acc_b[ni][3];
            }
        } else {
            if (r0 < tokens) {
                if (c0 < rows) { out_a[r0 * rows + c0] = acc_a[ni][0]; out_b[r0 * rows + c0] = acc_b[ni][0]; }
                if (c1 < rows) { out_a[r0 * rows + c1] = acc_a[ni][1]; out_b[r0 * rows + c1] = acc_b[ni][1]; }
            }
            if (r1 < tokens) {
                if (c0 < rows) { out_a[r1 * rows + c0] = acc_a[ni][2]; out_b[r1 * rows + c0] = acc_b[ni][2]; }
                if (c1 < rows) { out_a[r1 * rows + c1] = acc_a[ni][3]; out_b[r1 * rows + c1] = acc_b[ni][3]; }
            }
        }
    }
}

// Tiled FP32 dense GEMM fallback when libcublas.so.12 is unavailable.
// Params: [tokens, output_rows, input_width].
// Grid: (ceil(rows/32), ceil(tokens/32), 1), Block: (16, 16, 1) -> 2x2 outputs/thread.
extern "C" __global__ void dense_linear_gemm(
    float* out,
    const float* in,
    const float* weights,
    Params p
) {
    unsigned int tokens = p.v[0];
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int n_base = blockIdx.x * 32u;
    unsigned int m_base = blockIdx.y * 32u;
    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;

    __shared__ float sa[32][33];
    __shared__ float sb[32][33];

    float c00 = 0.0f, c01 = 0.0f, c10 = 0.0f, c11 = 0.0f;
    for (unsigned int k_base = 0u; k_base < width; k_base += 32u) {
        #pragma unroll
        for (unsigned int dy = 0u; dy < 2u; dy++) {
            unsigned int m = ty * 2u + dy;
            unsigned int n = ty * 2u + dy;
            #pragma unroll
            for (unsigned int dx = 0u; dx < 2u; dx++) {
                unsigned int k = tx * 2u + dx;
                sa[m][k] = (m_base + m < tokens && k_base + k < width)
                    ? in[(m_base + m) * width + k_base + k]
                    : 0.0f;
                sb[n][k] = (n_base + n < rows && k_base + k < width)
                    ? weights[(n_base + n) * width + k_base + k]
                    : 0.0f;
            }
        }
        __syncthreads();
        unsigned int m0 = ty * 2u;
        unsigned int n0 = tx * 2u;
        #pragma unroll
        for (unsigned int k = 0u; k < 32u; k++) {
            float a0 = sa[m0][k], a1 = sa[m0 + 1u][k];
            float b0 = sb[n0][k], b1 = sb[n0 + 1u][k];
            c00 += a0 * b0;
            c01 += a0 * b1;
            c10 += a1 * b0;
            c11 += a1 * b1;
        }
        __syncthreads();
    }

    unsigned int r0 = m_base + ty * 2u;
    unsigned int c_col = n_base + tx * 2u;
    if (r0 < tokens) {
        if (c_col < rows) out[r0 * rows + c_col] = c00;
        if (c_col + 1u < rows) out[r0 * rows + c_col + 1u] = c01;
    }
    if (r0 + 1u < tokens) {
        if (c_col < rows) out[(r0 + 1u) * rows + c_col] = c10;
        if (c_col + 1u < rows) out[(r0 + 1u) * rows + c_col + 1u] = c11;
    }
}
