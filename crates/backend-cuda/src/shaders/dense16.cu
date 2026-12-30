// Native 16-bit dense weight kernels. Inputs and outputs stay F32; weight words
// are decoded exactly to F32 without activation rounding or persistent widening.
// Format: 0 = binary16, 1 = bfloat16 (little-endian words).

__device__ __forceinline__ float dense16_bits_to_f32(unsigned short bits, unsigned int format) {
    if (format == 0u) {
        return f16_bits_to_f32(bits);
    }
    return __uint_as_float(static_cast<unsigned int>(bits) << 16);
}

__device__ __forceinline__ unsigned long long dense16_row_offset(
    unsigned long long row,
    unsigned int stride
) {
    return row * static_cast<unsigned long long>(stride);
}

__device__ __forceinline__ float4 dense16_u2_to_f32x4(uint2 packed, unsigned int format) {
    return make_float4(
        dense16_bits_to_f32(static_cast<unsigned short>(packed.x & 0xffffu), format),
        dense16_bits_to_f32(static_cast<unsigned short>(packed.x >> 16), format),
        dense16_bits_to_f32(static_cast<unsigned short>(packed.y & 0xffffu), format),
        dense16_bits_to_f32(static_cast<unsigned short>(packed.y >> 16), format)
    );
}

template<int Pitch>
__device__ __forceinline__ void dense16_store_half8(
    float (*dst)[Pitch],
    unsigned int k0,
    unsigned int col,
    uint4 raw,
    unsigned int format
) {
    dst[k0 + 0u][col] = dense16_bits_to_f32(
        static_cast<unsigned short>(raw.x & 0xffffu), format);
    dst[k0 + 1u][col] = dense16_bits_to_f32(
        static_cast<unsigned short>(raw.x >> 16), format);
    dst[k0 + 2u][col] = dense16_bits_to_f32(
        static_cast<unsigned short>(raw.y & 0xffffu), format);
    dst[k0 + 3u][col] = dense16_bits_to_f32(
        static_cast<unsigned short>(raw.y >> 16), format);
    dst[k0 + 4u][col] = dense16_bits_to_f32(
        static_cast<unsigned short>(raw.z & 0xffffu), format);
    dst[k0 + 5u][col] = dense16_bits_to_f32(
        static_cast<unsigned short>(raw.z >> 16), format);
    dst[k0 + 6u][col] = dense16_bits_to_f32(
        static_cast<unsigned short>(raw.w & 0xffffu), format);
    dst[k0 + 7u][col] = dense16_bits_to_f32(
        static_cast<unsigned short>(raw.w >> 16), format);
}

template<int Pitch>
__device__ __forceinline__ void dense16_store_f32x4(
    float (*dst)[Pitch],
    unsigned int k0,
    unsigned int col,
    float4 value
) {
    dst[k0 + 0u][col] = value.x;
    dst[k0 + 1u][col] = value.y;
    dst[k0 + 2u][col] = value.z;
    dst[k0 + 3u][col] = value.w;
}

struct Dense16Acc {
    float4 r0;
    float4 r1;
    float4 r2;
    float4 r3;
};

__device__ __forceinline__ Dense16Acc dense16_zero_acc() {
    Dense16Acc acc;
    acc.r0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    acc.r1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    acc.r2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    acc.r3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    return acc;
}

__device__ __forceinline__ float4 dense16_fma_row(float a, float4 b, float4 c) {
    return make_float4(
        __fmaf_rn(a, b.x, c.x),
        __fmaf_rn(a, b.y, c.y),
        __fmaf_rn(a, b.z, c.z),
        __fmaf_rn(a, b.w, c.w));
}

__device__ __forceinline__ void dense16_outer4(Dense16Acc& acc, float4 a, float4 b) {
    acc.r0 = dense16_fma_row(a.x, b, acc.r0);
    acc.r1 = dense16_fma_row(a.y, b, acc.r1);
    acc.r2 = dense16_fma_row(a.z, b, acc.r2);
    acc.r3 = dense16_fma_row(a.w, b, acc.r3);
}

__device__ __forceinline__ float dense16_partial_sum(
    const float (*ws)[16][32],
    unsigned int m,
    unsigned int n
) {
    return ((ws[0][m][n] + ws[1][m][n]) + ws[2][m][n]) + ws[3][m][n];
}

// Params: [tokens, output_rows, input_width, format]. One thread per output.
extern "C" __global__ void dense16_linear(
    float* out,
    const float* in,
    const unsigned short* weights,
    Params p
) {
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned int tokens = p.v[0];
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format = p.v[3];
    if (index >= static_cast<unsigned long long>(tokens) * rows) return;
    unsigned int token = static_cast<unsigned int>(index / rows);
    unsigned int row = static_cast<unsigned int>(index % rows);
    float sum = 0.0f;
    const float* in_row = in + dense16_row_offset(token, width);
    const unsigned short* w_row = weights + dense16_row_offset(row, width);
    for (unsigned int column = 0u; column < width; column++) {
        sum += in_row[column] * dense16_bits_to_f32(w_row[column], format);
    }
    out[index] = sum;
}

__device__ __forceinline__ unsigned long long dense16_block_index() {
    const unsigned long long plane_row =
        static_cast<unsigned long long>(blockIdx.z) * gridDim.y + blockIdx.y;
    return plane_row * gridDim.x + blockIdx.x;
}

// Params: [tokens, output_rows, input_width, format].
// Logical grid: (ceil(rows/16), tokens, 1), Block: (128, 1, 1). Matches
// dense_linear_gemv's four-warp layout, token-fastest block order, vectorized
// four-value loads and reduce4_warp reduction grouping.
extern "C" __global__ void dense16_linear_gemv(
    float* out,
    const float* in,
    const unsigned short* weights,
    Params p
) {
    unsigned int tokens = p.v[0];
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format = p.v[3];
    unsigned int width4 = width >> 2;

    unsigned int token = 0u;
    unsigned int tile = blockIdx.x;
    if (tokens > 1u) {
        const unsigned long long block = dense16_block_index();
        tile = static_cast<unsigned int>(block / tokens);
        token = static_cast<unsigned int>(block % tokens);
    }
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned long long row_base =
        static_cast<unsigned long long>(tile) * 16ull + static_cast<unsigned long long>(warp) * 4ull;
    if (row_base >= rows) return;

    unsigned long long r0 = row_base;
    unsigned long long r1 = (row_base + 1ull < rows) ? (row_base + 1ull) : r0;
    unsigned long long r2 = (row_base + 2ull < rows) ? (row_base + 2ull) : r0;
    unsigned long long r3 = (row_base + 3ull < rows) ? (row_base + 3ull) : r0;

    const float4* in4 =
        reinterpret_cast<const float4*>(in + dense16_row_offset(token, width));
    const uint2* w0 =
        reinterpret_cast<const uint2*>(weights + dense16_row_offset(r0, width));
    const uint2* w1 =
        reinterpret_cast<const uint2*>(weights + dense16_row_offset(r1, width));
    const uint2* w2 =
        reinterpret_cast<const uint2*>(weights + dense16_row_offset(r2, width));
    const uint2* w3 =
        reinterpret_cast<const uint2*>(weights + dense16_row_offset(r3, width));

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 1
    for (unsigned int col = lane; col < width4; col += 32u) {
        float4 a = in4[col];
        float4 b0 = dense16_u2_to_f32x4(w0[col], format);
        float4 b1 = dense16_u2_to_f32x4(w1[col], format);
        float4 b2 = dense16_u2_to_f32x4(w2[col], format);
        float4 b3 = dense16_u2_to_f32x4(w3[col], format);
        acc0 += (a.x * b0.x + a.y * b0.y) + (a.z * b0.z + a.w * b0.w);
        acc1 += (a.x * b1.x + a.y * b1.y) + (a.z * b1.z + a.w * b1.w);
        acc2 += (a.x * b2.x + a.y * b2.y) + (a.z * b2.z + a.w * b2.w);
        acc3 += (a.x * b3.x + a.y * b3.y) + (a.z * b3.z + a.w * b3.w);
    }

    float val = reduce4_warp(acc0, acc1, acc2, acc3, lane);
    if (lane < 4u && row_base + lane < rows) {
        out[dense16_row_offset(token, rows) + row_base + lane] = val;
    }
}

// Params: [tokens, output_rows, input_width, format, token_tiles].
// Logical grid: (ceil(rows/64), ceil(tokens/32), 1), Block: (16, 8, 1). Each block
// covers 64 output rows by 32 tokens; each thread owns a 4x4 output tile and
// accumulates ascending K with explicit F32 FMA. Weight strips use 128-bit
// coalesced loads on aligned full tiles; shared storage is K-major and swizzled
// for conflict-free stores and broadcast-friendly float4 reads. Blocks are
// remapped token-fastest inside each weight tile so long batches reuse the
// same weight strip from L2. Unused token/row groups skip compute and stores.
extern "C" __global__ void dense16_linear_gemm(
    float* out,
    const float* in,
    const unsigned short* weights,
    Params p
) {
    unsigned int tokens = p.v[0];
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format = p.v[3];

    const unsigned long long m_tiles = p.v[4];
    const unsigned long long linear = dense16_block_index();
    const unsigned int tile = static_cast<unsigned int>(linear / m_tiles);
    const unsigned int m_tile = static_cast<unsigned int>(linear % m_tiles);
    const unsigned long long n_base =
        static_cast<unsigned long long>(tile) * 64ull;
    if (n_base >= rows) return; // Padding on a reshaped physical grid.
    const unsigned long long m_base =
        static_cast<unsigned long long>(m_tile) * 32ull;

    const unsigned int tx = threadIdx.x;
    const unsigned int ty = threadIdx.y;
    const unsigned int tid = ty * 16u + tx;

    __shared__ __align__(16) float sb[32][68];
    __shared__ __align__(16) float sa[32][36];

    const bool active =
        m_base + static_cast<unsigned long long>(ty) * 4ull < tokens &&
        n_base + static_cast<unsigned long long>(tx) * 4ull < rows;
    const bool aligned_weights = (width & 7u) == 0u;
    const bool aligned_input = (width & 3u) == 0u;

    Dense16Acc acc = dense16_zero_acc();

    #pragma unroll 1
    for (unsigned long long k_base = 0ull; k_base < width; k_base += 32ull) {
        const bool full_tile =
            k_base + 32ull <= static_cast<unsigned long long>(width);
        if (full_tile && aligned_weights) {
            #pragma unroll
            for (unsigned int iter = 0u; iter < 2u; ++iter) {
                const unsigned int chunk = tid + iter * 128u;
                const unsigned int n = chunk >> 2;
                const unsigned int k8 = (chunk & 3u) * 8u;
                const unsigned long long global_n = n_base + n;
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (global_n < rows) {
                    const unsigned long long offset =
                        dense16_row_offset(global_n, width) + k_base + k8;
                    raw = *reinterpret_cast<const uint4*>(weights + offset);
                }
                const unsigned int sw = ((k8 >> 3) & 3u) << 1;
                const unsigned int col = (((n >> 2) ^ sw) << 2) | (n & 3u);
                dense16_store_half8(sb, k8, col, raw, format);
            }
        } else {
            #pragma unroll 1
            for (unsigned int iter = 0u; iter < 16u; ++iter) {
                const unsigned int index = tid + iter * 128u;
                const unsigned int n = index >> 5;
                const unsigned int k = index & 31u;
                const unsigned long long global_n = n_base + n;
                const unsigned long long global_k = k_base + k;
                unsigned short word = 0u;
                if (global_n < rows && global_k < width) {
                    word = weights[dense16_row_offset(global_n, width) + global_k];
                }
                const unsigned int sw = ((k >> 3) & 3u) << 1;
                const unsigned int col = (((n >> 2) ^ sw) << 2) | (n & 3u);
                sb[k][col] = dense16_bits_to_f32(word, format);
            }
        }

        if (full_tile && aligned_input) {
            #pragma unroll
            for (unsigned int iter = 0u; iter < 2u; ++iter) {
                const unsigned int chunk = tid + iter * 128u;
                const unsigned int m = chunk >> 3;
                const unsigned int k4 = (chunk & 7u) * 4u;
                const unsigned long long global_m = m_base + m;
                float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (global_m < tokens) {
                    const unsigned long long offset =
                        dense16_row_offset(global_m, width) + k_base + k4;
                    value = *reinterpret_cast<const float4*>(in + offset);
                }
                const unsigned int sw = ((k4 >> 3) & 3u) << 1;
                const unsigned int col = (((m >> 2) ^ sw) << 2) | (m & 3u);
                dense16_store_f32x4(sa, k4, col, value);
            }
        } else {
            #pragma unroll 1
            for (unsigned int iter = 0u; iter < 8u; ++iter) {
                const unsigned int index = tid + iter * 128u;
                const unsigned int m = index >> 5;
                const unsigned int k = index & 31u;
                const unsigned long long global_m = m_base + m;
                const unsigned long long global_k = k_base + k;
                float value = 0.0f;
                if (global_m < tokens && global_k < width) {
                    value = in[dense16_row_offset(global_m, width) + global_k];
                }
                const unsigned int sw = ((k >> 3) & 3u) << 1;
                const unsigned int col = (((m >> 2) ^ sw) << 2) | (m & 3u);
                sa[k][col] = value;
            }
        }
        __syncthreads();

        if (active) {
            #pragma unroll 4
            for (unsigned int k = 0u; k < 32u; ++k) {
                const unsigned int sw = ((k >> 3) & 3u) << 1;
                const float4 a =
                    *reinterpret_cast<const float4*>(&sa[k][(ty ^ sw) << 2]);
                const float4 b =
                    *reinterpret_cast<const float4*>(&sb[k][(tx ^ sw) << 2]);
                dense16_outer4(acc, a, b);
            }
        }
        __syncthreads();
    }

    if (!active) return;
    const unsigned long long n0 =
        n_base + static_cast<unsigned long long>(tx) * 4ull;
    const unsigned long long m0 =
        m_base + static_cast<unsigned long long>(ty) * 4ull;
    if (m0 < tokens) {
        const unsigned long long row = dense16_row_offset(m0, rows);
        if (n0 + 0ull < rows) out[row + n0 + 0ull] = acc.r0.x;
        if (n0 + 1ull < rows) out[row + n0 + 1ull] = acc.r0.y;
        if (n0 + 2ull < rows) out[row + n0 + 2ull] = acc.r0.z;
        if (n0 + 3ull < rows) out[row + n0 + 3ull] = acc.r0.w;
    }
    if (m0 + 1ull < tokens) {
        const unsigned long long row = dense16_row_offset(m0 + 1ull, rows);
        if (n0 + 0ull < rows) out[row + n0 + 0ull] = acc.r1.x;
        if (n0 + 1ull < rows) out[row + n0 + 1ull] = acc.r1.y;
        if (n0 + 2ull < rows) out[row + n0 + 2ull] = acc.r1.z;
        if (n0 + 3ull < rows) out[row + n0 + 3ull] = acc.r1.w;
    }
    if (m0 + 2ull < tokens) {
        const unsigned long long row = dense16_row_offset(m0 + 2ull, rows);
        if (n0 + 0ull < rows) out[row + n0 + 0ull] = acc.r2.x;
        if (n0 + 1ull < rows) out[row + n0 + 1ull] = acc.r2.y;
        if (n0 + 2ull < rows) out[row + n0 + 2ull] = acc.r2.z;
        if (n0 + 3ull < rows) out[row + n0 + 3ull] = acc.r2.w;
    }
    if (m0 + 3ull < tokens) {
        const unsigned long long row = dense16_row_offset(m0 + 3ull, rows);
        if (n0 + 0ull < rows) out[row + n0 + 0ull] = acc.r3.x;
        if (n0 + 1ull < rows) out[row + n0 + 1ull] = acc.r3.y;
        if (n0 + 2ull < rows) out[row + n0 + 2ull] = acc.r3.z;
        if (n0 + 3ull < rows) out[row + n0 + 3ull] = acc.r3.w;
    }
}

// Params: [tokens, output_rows, input_width, format].
// Grid: (ceil(rows/32), ceil(tokens/16), 1), Block: (128, 1, 1). Four warps
// own consecutive 16-wide K stripes inside each 64-wide K chunk; each lane owns
// a 4x4 output tile (4 tokens by 4 output rows). Each warp stages only its own
// stripe in shared memory and synchronizes with __syncwarp() inside the K loop.
// The warp's weight-staging region is reused for its 16x32 partial tile; after
// one block barrier warp 0 sums the four partials in ascending warp order.
// Blocks are remapped token-fastest inside each weight tile.
extern "C" __global__ void dense16_linear_gemm_sliced(
    float* out,
    const float* in,
    const unsigned short* weights,
    Params p
) {
    unsigned int tokens = p.v[0];
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format = p.v[3];

    const unsigned long long tiles = gridDim.x;
    const unsigned long long m_tiles = gridDim.y;
    const unsigned long long linear =
        static_cast<unsigned long long>(blockIdx.y) * tiles + blockIdx.x;
    const unsigned int tile = static_cast<unsigned int>(linear / m_tiles);
    const unsigned int m_tile = static_cast<unsigned int>(linear % m_tiles);
    const unsigned long long n_base =
        static_cast<unsigned long long>(tile) * 32ull;
    const unsigned long long m_base =
        static_cast<unsigned long long>(m_tile) * 16ull;

    const unsigned int tid = threadIdx.x;
    const unsigned int warp = tid >> 5;
    const unsigned int lane = tid & 31u;
    const unsigned int lane_n = lane & 7u;
    const unsigned int lane_t = lane >> 3;
    const unsigned int local_m = lane_t * 4u;
    const unsigned int local_n = lane_n * 4u;

    __shared__ __align__(16) float ws[4][16][32];
    __shared__ __align__(16) float xs[4][16][20];

    const bool aligned_weights = (width & 7u) == 0u;
    const bool aligned_input = (width & 3u) == 0u;

    Dense16Acc acc = dense16_zero_acc();

    #pragma unroll 1
    for (unsigned long long k_base = 0ull; k_base < width; k_base += 64ull) {
        const bool full_chunk =
            k_base + 64ull <= static_cast<unsigned long long>(width);
        const unsigned long long stripe_k =
            k_base + static_cast<unsigned long long>(warp) * 16ull;

        if (full_chunk && aligned_weights) {
            #pragma unroll
            for (unsigned int iter = 0u; iter < 2u; ++iter) {
                const unsigned int chunk = lane + iter * 32u;
                const unsigned int n = chunk >> 1;
                const unsigned int k8 = (chunk & 1u) * 8u;
                const unsigned long long global_n = n_base + n;
                uint4 raw = make_uint4(0u, 0u, 0u, 0u);
                if (global_n < rows) {
                    const unsigned long long offset =
                        dense16_row_offset(global_n, width) + stripe_k + k8;
                    raw = *reinterpret_cast<const uint4*>(weights + offset);
                }
                const unsigned int sw = ((k8 >> 3) & 1u) << 2;
                const unsigned int col = (((n >> 2) ^ sw) << 2) | (n & 3u);
                dense16_store_half8(ws[warp], k8, col, raw, format);
            }
        } else {
            #pragma unroll 1
            for (unsigned int iter = 0u; iter < 16u; ++iter) {
                const unsigned int index = lane + iter * 32u;
                const unsigned int n = index >> 4;
                const unsigned int k = index & 15u;
                const unsigned long long global_n = n_base + n;
                const unsigned long long global_k = stripe_k + k;
                unsigned short word = 0u;
                if (global_n < rows && global_k < width) {
                    word = weights[dense16_row_offset(global_n, width) + global_k];
                }
                const unsigned int sw = ((k >> 3) & 1u) << 2;
                const unsigned int col = (((n >> 2) ^ sw) << 2) | (n & 3u);
                ws[warp][k][col] = dense16_bits_to_f32(word, format);
            }
        }

        if (full_chunk && aligned_input) {
            #pragma unroll
            for (unsigned int iter = 0u; iter < 2u; ++iter) {
                const unsigned int chunk = lane + iter * 32u;
                const unsigned int m = chunk >> 2;
                const unsigned int k4 = (chunk & 3u) * 4u;
                const unsigned long long global_m = m_base + m;
                float4 value = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                if (global_m < tokens) {
                    const unsigned long long offset =
                        dense16_row_offset(global_m, width) + stripe_k + k4;
                    value = *reinterpret_cast<const float4*>(in + offset);
                }
                const unsigned int sw = ((k4 >> 3) & 1u) << 1;
                const unsigned int col = (((m >> 2) ^ sw) << 2) | (m & 3u);
                dense16_store_f32x4(xs[warp], k4, col, value);
            }
        } else {
            #pragma unroll 1
            for (unsigned int iter = 0u; iter < 8u; ++iter) {
                const unsigned int index = lane + iter * 32u;
                const unsigned int m = index >> 4;
                const unsigned int k = index & 15u;
                const unsigned long long global_m = m_base + m;
                const unsigned long long global_k = stripe_k + k;
                float value = 0.0f;
                if (global_m < tokens && global_k < width) {
                    value = in[dense16_row_offset(global_m, width) + global_k];
                }
                const unsigned int sw = ((k >> 3) & 1u) << 1;
                const unsigned int col = (((m >> 2) ^ sw) << 2) | (m & 3u);
                xs[warp][k][col] = value;
            }
        }
        __syncwarp();

        #pragma unroll 4
        for (unsigned int k = 0u; k < 16u; ++k) {
            const unsigned int sw_w = ((k >> 3) & 1u) << 2;
            const unsigned int sw_x = ((k >> 3) & 1u) << 1;
            const float4 b =
                *reinterpret_cast<const float4*>(&ws[warp][k][(lane_n ^ sw_w) << 2]);
            const float4 a =
                *reinterpret_cast<const float4*>(&xs[warp][k][(lane_t ^ sw_x) << 2]);
            dense16_outer4(acc, a, b);
        }
        __syncwarp();
    }

    *reinterpret_cast<float4*>(&ws[warp][local_m + 0u][local_n]) = acc.r0;
    *reinterpret_cast<float4*>(&ws[warp][local_m + 1u][local_n]) = acc.r1;
    *reinterpret_cast<float4*>(&ws[warp][local_m + 2u][local_n]) = acc.r2;
    *reinterpret_cast<float4*>(&ws[warp][local_m + 3u][local_n]) = acc.r3;
    __syncthreads();

    if (warp != 0u) return;
    #pragma unroll
    for (unsigned int i = 0u; i < 4u; ++i) {
        const unsigned int m_local = local_m + i;
        const unsigned long long m_global = m_base + m_local;
        if (m_global >= tokens) continue;
        const unsigned long long n_global = n_base + local_n;
        const unsigned long long row = dense16_row_offset(m_global, rows);
        const float4 sum = make_float4(
            dense16_partial_sum(ws, m_local, local_n + 0u),
            dense16_partial_sum(ws, m_local, local_n + 1u),
            dense16_partial_sum(ws, m_local, local_n + 2u),
            dense16_partial_sum(ws, m_local, local_n + 3u));
        if ((rows & 3u) == 0u && n_global + 4ull <= rows) {
            *reinterpret_cast<float4*>(out + row + n_global) = sum;
        } else {
            if (n_global + 0ull < rows) out[row + n_global + 0ull] = sum.x;
            if (n_global + 1ull < rows) out[row + n_global + 1ull] = sum.y;
            if (n_global + 2ull < rows) out[row + n_global + 2ull] = sum.z;
            if (n_global + 3ull < rows) out[row + n_global + 3ull] = sum.w;
        }
    }
}

// Params: [selected_rows, width, table_rows, format].
__device__ __forceinline__ void dense16_gather_impl(
    float* out,
    const unsigned short* table,
    const float* ids,
    Params p
) {
    unsigned long long index =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned int width = p.v[1];
    unsigned int format = p.v[3];
    if (index >= static_cast<unsigned long long>(p.v[0]) * width) return;
    float raw = ids[index / width];
    if (!cuda_isfinite(raw) || raw < 0.0f || raw >= 4294967296.0f) {
        out[index] = cuda_nan();
        return;
    }
    unsigned int row = static_cast<unsigned int>(raw);
    if (raw != static_cast<float>(row) || row >= p.v[2]) {
        out[index] = cuda_nan();
        return;
    }
    out[index] = dense16_bits_to_f32(
        table[dense16_row_offset(row, width) + index % width],
        format
    );
}

extern "C" __global__ void dense16_gather(
    float* out,
    const unsigned short* table,
    const float* ids,
    Params p
) {
    dense16_gather_impl(out, table, ids, p);
}

extern "C" __global__ void greedy_dense16_gather(
    float* out,
    const unsigned short* table,
    const GreedyControl* step,
    Params p
) {
    // The validated vocabulary fits in the exact integer range of float.
    float id = static_cast<float>(step->token);
    dense16_gather_impl(out, table, &id, p);
}

// Params: [width, validated row, format (0 F16, 1 BF16, 2 F32)].
extern "C" __global__ void dense_gather_one(
    float* out,
    const void* table,
    Params p
) {
    unsigned long long column =
        static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    unsigned int width = p.v[0];
    if (column >= static_cast<unsigned long long>(width)) return;
    unsigned int row = p.v[1];
    unsigned int format = p.v[2];
    unsigned long long offset = dense16_row_offset(row, width) + column;
    if (format == 2u) {
        out[column] = reinterpret_cast<const float*>(table)[offset];
    } else {
        out[column] = dense16_bits_to_f32(
            reinterpret_cast<const unsigned short*>(table)[offset],
            format
        );
    }
}
