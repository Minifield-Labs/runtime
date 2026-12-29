// SM 86 coalesced quantized GEMV (INT8 uint4, warp-shuffle NF4, bit-op Ternary),
// Split-K 4-warp-per-row GEMV, and float4 dense GEMV with 6-shuffle butterfly-halving
// 4-row warp reduction. Zero shared-memory byte-LUT bank conflicts.

__device__ __forceinline__ float reduce4_warp(float acc0, float acc1, float acc2, float acc3, unsigned int lane) {
    float v0 = ((lane & 1u) == 0u) ? acc0 : acc1;
    float p0 = ((lane & 1u) == 0u) ? acc1 : acc0;
    v0 += __shfl_xor_sync(0xffffffffu, p0, 1);

    float v1 = ((lane & 1u) == 0u) ? acc2 : acc3;
    float p1 = ((lane & 1u) == 0u) ? acc3 : acc2;
    v1 += __shfl_xor_sync(0xffffffffu, p1, 1);

    float v = ((lane & 2u) == 0u) ? v0 : v1;
    float p = ((lane & 2u) == 0u) ? v1 : v0;
    v += __shfl_xor_sync(0xffffffffu, p, 2);

    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    return v;
}

__device__ __forceinline__ float dot_int8_u32(unsigned int w, float4 a) {
    int b0 = static_cast<int>(static_cast<signed char>(w & 0xffu));
    int b1 = static_cast<int>(static_cast<signed char>((w >> 8u) & 0xffu));
    int b2 = static_cast<int>(static_cast<signed char>((w >> 16u) & 0xffu));
    int b3 = static_cast<int>(static_cast<signed char>(w >> 24u));
    return (static_cast<float>(b0) * a.x + static_cast<float>(b1) * a.y)
         + (static_cast<float>(b2) * a.z + static_cast<float>(b3) * a.w);
}

__device__ __forceinline__ float dot_int8_u4(uint4 c, float4 a0, float4 a1, float4 a2, float4 a3) {
    return (dot_int8_u32(c.x, a0) + dot_int8_u32(c.y, a1))
         + (dot_int8_u32(c.z, a2) + dot_int8_u32(c.w, a3));
}

__device__ __forceinline__ float dot_nf4_u32(unsigned int w, float4 a0, float4 a1, float nf4_lut) {
    float w0 = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>(w & 15u));
    float w1 = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>((w >> 4u) & 15u));
    float w2 = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>((w >> 8u) & 15u));
    float w3 = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>((w >> 12u) & 15u));
    float w4 = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>((w >> 16u) & 15u));
    float w5 = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>((w >> 20u) & 15u));
    float w6 = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>((w >> 24u) & 15u));
    float w7 = __shfl_sync(0xffffffffu, nf4_lut, static_cast<int>((w >> 28u) & 15u));
    return ((w0 * a0.x + w1 * a0.y) + (w2 * a0.z + w3 * a0.w))
         + ((w4 * a1.x + w5 * a1.y) + (w6 * a1.z + w7 * a1.w));
}

__device__ __forceinline__ float dot_nf4_u2(uint2 c, float4 a0, float4 a1, float4 a2, float4 a3, float nf4_lut) {
    return dot_nf4_u32(c.x, a0, a1, nf4_lut) + dot_nf4_u32(c.y, a2, a3, nf4_lut);
}

__device__ __forceinline__ float dot_ternary_u32(unsigned int w, float4 a0, float4 a1, float4 a2, float4 a3) {
    float s0 = (static_cast<float>(static_cast<int>((w >> 0u) & 3u) - 1) * a0.x
              + static_cast<float>(static_cast<int>((w >> 2u) & 3u) - 1) * a0.y)
             + (static_cast<float>(static_cast<int>((w >> 4u) & 3u) - 1) * a0.z
              + static_cast<float>(static_cast<int>((w >> 6u) & 3u) - 1) * a0.w);
    float s1 = (static_cast<float>(static_cast<int>((w >> 8u) & 3u) - 1) * a1.x
              + static_cast<float>(static_cast<int>((w >> 10u) & 3u) - 1) * a1.y)
             + (static_cast<float>(static_cast<int>((w >> 12u) & 3u) - 1) * a1.z
              + static_cast<float>(static_cast<int>((w >> 14u) & 3u) - 1) * a1.w);
    float s2 = (static_cast<float>(static_cast<int>((w >> 16u) & 3u) - 1) * a2.x
              + static_cast<float>(static_cast<int>((w >> 18u) & 3u) - 1) * a2.y)
             + (static_cast<float>(static_cast<int>((w >> 20u) & 3u) - 1) * a2.z
              + static_cast<float>(static_cast<int>((w >> 22u) & 3u) - 1) * a2.w);
    float s3 = (static_cast<float>(static_cast<int>((w >> 24u) & 3u) - 1) * a3.x
              + static_cast<float>(static_cast<int>((w >> 26u) & 3u) - 1) * a3.y)
             + (static_cast<float>(static_cast<int>((w >> 28u) & 3u) - 1) * a3.z
              + static_cast<float>(static_cast<int>((w >> 30u) & 3u) - 1) * a3.w);
    return (s0 + s1) + (s2 + s3);
}

__device__ __forceinline__ void load_act16(
    const float* in_row,
    const float* up_row,
    bool fused,
    unsigned int col_base,
    bool valid,
    float4& a0,
    float4& a1,
    float4& a2,
    float4& a3
) {
    if (!valid) {
        a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        a3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        return;
    }
    const float4* p_in = reinterpret_cast<const float4*>(in_row + col_base);
    a0 = p_in[0];
    a1 = p_in[1];
    a2 = p_in[2];
    a3 = p_in[3];
    if (fused) {
        const float4* p_up = reinterpret_cast<const float4*>(up_row + col_base);
        float4 u0 = p_up[0], u1 = p_up[1], u2 = p_up[2], u3 = p_up[3];
        a0 = make_float4(silu_fn(a0.x) * u0.x, silu_fn(a0.y) * u0.y, silu_fn(a0.z) * u0.z, silu_fn(a0.w) * u0.w);
        a1 = make_float4(silu_fn(a1.x) * u1.x, silu_fn(a1.y) * u1.y, silu_fn(a1.z) * u1.z, silu_fn(a1.w) * u1.w);
        a2 = make_float4(silu_fn(a2.x) * u2.x, silu_fn(a2.y) * u2.y, silu_fn(a2.z) * u2.z, silu_fn(a2.w) * u2.w);
        a3 = make_float4(silu_fn(a3.x) * u3.x, silu_fn(a3.y) * u3.y, silu_fn(a3.z) * u3.z, silu_fn(a3.w) * u3.w);
    }
}

__device__ __forceinline__ float decode_16_row(
    const unsigned char* codes,
    const float* scales,
    unsigned int row,
    unsigned int g,
    unsigned int sub_lane,
    unsigned int groups,
    unsigned int width,
    unsigned int format,
    bool valid,
    float4 a0,
    float4 a1,
    float4 a2,
    float4 a3,
    float nf4_lut
) {
    static_assert(row_offset(1048576u, 4096u) == 4294967296ull, "wide packed row offset");
    if (format == 2u) {
        if (!valid) return 0.0f;
        uint4 c = *reinterpret_cast<const uint4*>(codes + row_offset(row, width) + g * 128u + sub_lane * 16u);
        float sc = scales[row_offset(row, groups) + g];
        return dot_int8_u4(c, a0, a1, a2, a3) * sc;
    } else if (format == 1u) {
        uint2 c = valid
            ? *reinterpret_cast<const uint2*>(codes + row_offset(row, width >> 1) + g * 64u + sub_lane * 8u)
            : make_uint2(0u, 0u);
        float sc = valid ? scales[row_offset(row, groups) + g] : 0.0f;
        return dot_nf4_u2(c, a0, a1, a2, a3, nf4_lut) * sc;
    } else {
        if (!valid) return 0.0f;
        unsigned int c = *reinterpret_cast<const unsigned int*>(codes + row_offset(row, width >> 2) + g * 32u + sub_lane * 4u);
        float sc = scales[row_offset(row, groups) + g];
        return dot_ternary_u32(c, a0, a1, a2, a3) * sc;
    }
}

// Params: [tokens, output_rows, input_width, format, fused_activation].
// Grid: (ceil(rows/16), tokens, 1), Block: (128, 1, 1) -> 4 warps, 4 rows/warp.
extern "C" __global__ void packed_linear_gemv(
    float* out,
    const float* in,
    const unsigned char* codes,
    const float* scales,
    const float* up,
    Params p
) {
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format = p.v[3];
    bool fused = p.v[4] != 0u;
    unsigned int groups = width >> 7;

    unsigned int token = blockIdx.y;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row_base = blockIdx.x * 16u + warp * 4u;
    if (row_base >= rows) return;

    unsigned int r0 = row_base;
    unsigned int r1 = (row_base + 1u < rows) ? (row_base + 1u) : r0;
    unsigned int r2 = (row_base + 2u < rows) ? (row_base + 2u) : r0;
    unsigned int r3 = (row_base + 3u < rows) ? (row_base + 3u) : r0;

    const float* in_row = in + row_offset(token, width);
    const float* up_row = up + row_offset(token, width);
    float nf4_lut = (lane < 16u) ? NF4[lane] : 0.0f;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    unsigned int sub_group = lane >> 3;
    unsigned int sub_lane = lane & 7u;

    #pragma unroll 1
    for (unsigned int g_base = 0u; g_base < groups; g_base += 4u) {
        unsigned int g = g_base + sub_group;
        bool valid = g < groups;
        float4 a0, a1, a2, a3;
        load_act16(in_row, up_row, fused, g * 128u + sub_lane * 16u, valid, a0, a1, a2, a3);

        if (format == 2u) {
            if (valid) {
                unsigned int off = g * 128u + sub_lane * 16u;
                uint4 c0 = *reinterpret_cast<const uint4*>(codes + row_offset(r0, width) + off);
                uint4 c1 = *reinterpret_cast<const uint4*>(codes + row_offset(r1, width) + off);
                uint4 c2 = *reinterpret_cast<const uint4*>(codes + row_offset(r2, width) + off);
                uint4 c3 = *reinterpret_cast<const uint4*>(codes + row_offset(r3, width) + off);
                float s0 = scales[row_offset(r0, groups) + g];
                float s1 = scales[row_offset(r1, groups) + g];
                float s2 = scales[row_offset(r2, groups) + g];
                float s3 = scales[row_offset(r3, groups) + g];
                acc0 += dot_int8_u4(c0, a0, a1, a2, a3) * s0;
                acc1 += dot_int8_u4(c1, a0, a1, a2, a3) * s1;
                acc2 += dot_int8_u4(c2, a0, a1, a2, a3) * s2;
                acc3 += dot_int8_u4(c3, a0, a1, a2, a3) * s3;
            }
        } else if (format == 1u) {
            unsigned int row_bytes = width >> 1;
            unsigned int off = g * 64u + sub_lane * 8u;
            uint2 c0 = valid ? *reinterpret_cast<const uint2*>(codes + row_offset(r0, row_bytes) + off) : make_uint2(0u, 0u);
            uint2 c1 = valid ? *reinterpret_cast<const uint2*>(codes + row_offset(r1, row_bytes) + off) : make_uint2(0u, 0u);
            uint2 c2 = valid ? *reinterpret_cast<const uint2*>(codes + row_offset(r2, row_bytes) + off) : make_uint2(0u, 0u);
            uint2 c3 = valid ? *reinterpret_cast<const uint2*>(codes + row_offset(r3, row_bytes) + off) : make_uint2(0u, 0u);
            float s0 = valid ? scales[row_offset(r0, groups) + g] : 0.0f;
            float s1 = valid ? scales[row_offset(r1, groups) + g] : 0.0f;
            float s2 = valid ? scales[row_offset(r2, groups) + g] : 0.0f;
            float s3 = valid ? scales[row_offset(r3, groups) + g] : 0.0f;
            acc0 += dot_nf4_u2(c0, a0, a1, a2, a3, nf4_lut) * s0;
            acc1 += dot_nf4_u2(c1, a0, a1, a2, a3, nf4_lut) * s1;
            acc2 += dot_nf4_u2(c2, a0, a1, a2, a3, nf4_lut) * s2;
            acc3 += dot_nf4_u2(c3, a0, a1, a2, a3, nf4_lut) * s3;
        } else {
            if (valid) {
                unsigned int row_bytes = width >> 2;
                unsigned int off = g * 32u + sub_lane * 4u;
                unsigned int c0 = *reinterpret_cast<const unsigned int*>(codes + row_offset(r0, row_bytes) + off);
                unsigned int c1 = *reinterpret_cast<const unsigned int*>(codes + row_offset(r1, row_bytes) + off);
                unsigned int c2 = *reinterpret_cast<const unsigned int*>(codes + row_offset(r2, row_bytes) + off);
                unsigned int c3 = *reinterpret_cast<const unsigned int*>(codes + row_offset(r3, row_bytes) + off);
                float s0 = scales[row_offset(r0, groups) + g];
                float s1 = scales[row_offset(r1, groups) + g];
                float s2 = scales[row_offset(r2, groups) + g];
                float s3 = scales[row_offset(r3, groups) + g];
                acc0 += dot_ternary_u32(c0, a0, a1, a2, a3) * s0;
                acc1 += dot_ternary_u32(c1, a0, a1, a2, a3) * s1;
                acc2 += dot_ternary_u32(c2, a0, a1, a2, a3) * s2;
                acc3 += dot_ternary_u32(c3, a0, a1, a2, a3) * s3;
            }
        }
    }

    float val = reduce4_warp(acc0, acc1, acc2, acc3, lane);
    if (lane < 4u && row_base + lane < rows) {
        out[row_offset(token, rows) + row_base + lane] = val;
    }
}

// Params: [tokens, output_rows, input_width, format_a, format_b, fused_epilogue].
// Grid: (ceil(rows/16), tokens, 1), Block: (128, 1, 1) -> 4 warps, 4 rows/warp.
extern "C" __global__ void packed_pair_gemv(
    float* out_a,
    float* out_b,
    const float* in,
    const unsigned char* codes_a,
    const float* scales_a,
    const unsigned char* codes_b,
    const float* scales_b,
    Params p
) {
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format_a = p.v[3];
    unsigned int format_b = p.v[4];
    bool fused = p.v[5] != 0u;
    unsigned int groups = width >> 7;

    unsigned int token = blockIdx.y;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row_base = blockIdx.x * 16u + warp * 4u;
    if (row_base >= rows) return;

    unsigned int r0 = row_base;
    unsigned int r1 = (row_base + 1u < rows) ? (row_base + 1u) : r0;
    unsigned int r2 = (row_base + 2u < rows) ? (row_base + 2u) : r0;
    unsigned int r3 = (row_base + 3u < rows) ? (row_base + 3u) : r0;

    const float* in_row = in + token * width;
    float nf4_lut = (lane < 16u) ? NF4[lane] : 0.0f;

    float a_acc0 = 0.0f, a_acc1 = 0.0f, a_acc2 = 0.0f, a_acc3 = 0.0f;
    float b_acc0 = 0.0f, b_acc1 = 0.0f, b_acc2 = 0.0f, b_acc3 = 0.0f;
    unsigned int sub_group = lane >> 3;
    unsigned int sub_lane = lane & 7u;

    #pragma unroll 1
    for (unsigned int g_base = 0u; g_base < groups; g_base += 4u) {
        unsigned int g = g_base + sub_group;
        bool valid = g < groups;
        float4 x0, x1, x2, x3;
        load_act16(in_row, in_row, false, g * 128u + sub_lane * 16u, valid, x0, x1, x2, x3);

        a_acc0 += decode_16_row(codes_a, scales_a, r0, g, sub_lane, groups, width, format_a, valid, x0, x1, x2, x3, nf4_lut);
        a_acc1 += decode_16_row(codes_a, scales_a, r1, g, sub_lane, groups, width, format_a, valid, x0, x1, x2, x3, nf4_lut);
        a_acc2 += decode_16_row(codes_a, scales_a, r2, g, sub_lane, groups, width, format_a, valid, x0, x1, x2, x3, nf4_lut);
        a_acc3 += decode_16_row(codes_a, scales_a, r3, g, sub_lane, groups, width, format_a, valid, x0, x1, x2, x3, nf4_lut);

        b_acc0 += decode_16_row(codes_b, scales_b, r0, g, sub_lane, groups, width, format_b, valid, x0, x1, x2, x3, nf4_lut);
        b_acc1 += decode_16_row(codes_b, scales_b, r1, g, sub_lane, groups, width, format_b, valid, x0, x1, x2, x3, nf4_lut);
        b_acc2 += decode_16_row(codes_b, scales_b, r2, g, sub_lane, groups, width, format_b, valid, x0, x1, x2, x3, nf4_lut);
        b_acc3 += decode_16_row(codes_b, scales_b, r3, g, sub_lane, groups, width, format_b, valid, x0, x1, x2, x3, nf4_lut);
    }

    float va = reduce4_warp(a_acc0, a_acc1, a_acc2, a_acc3, lane);
    float vb = reduce4_warp(b_acc0, b_acc1, b_acc2, b_acc3, lane);
    if (lane < 4u && row_base + lane < rows) {
        unsigned int out_idx = token * rows + row_base + lane;
        if (fused) {
            out_a[out_idx] = silu_fn(va) * vb;
        } else {
            out_a[out_idx] = va;
            out_b[out_idx] = vb;
        }
    }
}

// Split-K: 4 warps (128 threads) cooperate on 1 output row for small-N decode (N <= 2048, K >= 1024).
// Params: [tokens, output_rows, input_width, format, fused_activation].
// Grid: (rows, tokens, 1), Block: (128, 1, 1).
extern "C" __global__ void packed_linear_gemv_k4(
    float* out,
    const float* in,
    const unsigned char* codes,
    const float* scales,
    const float* up,
    Params p
) {
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format = p.v[3];
    bool fused = p.v[4] != 0u;
    unsigned int groups = width >> 7;

    unsigned int row = blockIdx.x;
    unsigned int token = blockIdx.y;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    const float* in_row = in + row_offset(token, width);
    const float* up_row = up + row_offset(token, width);
    float nf4_lut = (lane < 16u) ? NF4[lane] : 0.0f;

    unsigned int sub_group = lane >> 3;
    unsigned int sub_lane = lane & 7u;
    float acc = 0.0f;

    #pragma unroll 1
    for (unsigned int g_base = warp * 4u; g_base < groups; g_base += 16u) {
        unsigned int g = g_base + sub_group;
        bool valid = g < groups;
        float4 a0, a1, a2, a3;
        load_act16(in_row, up_row, fused, g * 128u + sub_lane * 16u, valid, a0, a1, a2, a3);
        acc += decode_16_row(codes, scales, row, g, sub_lane, groups, width, format, valid, a0, a1, a2, a3, nf4_lut);
    }

    acc = warp_sum(acc);
    __shared__ float partials[4];
    if (lane == 0u) partials[warp] = acc;
    __syncthreads();
    if (warp == 0u && lane == 0u) {
        out[row_offset(token, rows) + row] = (partials[0] + partials[1]) + (partials[2] + partials[3]);
    }
}

// Split-K paired GEMV: 4 warps cooperate on 1 output row for small-N decode (N <= 2048, K >= 1024).
// Params: [tokens, output_rows, input_width, format_a, format_b, fused_epilogue].
// Grid: (rows, tokens, 1), Block: (128, 1, 1).
extern "C" __global__ void packed_pair_gemv_k4(
    float* out_a,
    float* out_b,
    const float* in,
    const unsigned char* codes_a,
    const float* scales_a,
    const unsigned char* codes_b,
    const float* scales_b,
    Params p
) {
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int format_a = p.v[3];
    unsigned int format_b = p.v[4];
    bool fused = p.v[5] != 0u;
    unsigned int groups = width >> 7;

    unsigned int row = blockIdx.x;
    unsigned int token = blockIdx.y;
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    const float* in_row = in + token * width;
    float nf4_lut = (lane < 16u) ? NF4[lane] : 0.0f;

    unsigned int sub_group = lane >> 3;
    unsigned int sub_lane = lane & 7u;
    float acc_a = 0.0f;
    float acc_b = 0.0f;

    #pragma unroll 1
    for (unsigned int g_base = warp * 4u; g_base < groups; g_base += 16u) {
        unsigned int g = g_base + sub_group;
        bool valid = g < groups;
        float4 x0, x1, x2, x3;
        load_act16(in_row, in_row, false, g * 128u + sub_lane * 16u, valid, x0, x1, x2, x3);
        acc_a += decode_16_row(codes_a, scales_a, row, g, sub_lane, groups, width, format_a, valid, x0, x1, x2, x3, nf4_lut);
        acc_b += decode_16_row(codes_b, scales_b, row, g, sub_lane, groups, width, format_b, valid, x0, x1, x2, x3, nf4_lut);
    }

    acc_a = warp_sum(acc_a);
    acc_b = warp_sum(acc_b);
    __shared__ float partials_a[4];
    __shared__ float partials_b[4];
    if (lane == 0u) {
        partials_a[warp] = acc_a;
        partials_b[warp] = acc_b;
    }
    __syncthreads();
    if (warp == 0u && lane == 0u) {
        float va = (partials_a[0] + partials_a[1]) + (partials_a[2] + partials_a[3]);
        float vb = (partials_b[0] + partials_b[1]) + (partials_b[2] + partials_b[3]);
        unsigned int out_idx = token * rows + row;
        if (fused) {
            out_a[out_idx] = silu_fn(va) * vb;
        } else {
            out_a[out_idx] = va;
            out_b[out_idx] = vb;
        }
    }
}

// Independent signed decode. Keep the B1 lane/group mapping and reduction tree;
// each lane's weight fragments serve all Tokens before advancing to the next group.
template<int Tokens, bool Pair, bool Split>
__device__ __forceinline__ void signed_rows_gemv(
    float* out_a, float* out_b, const float* in, const float* up,
    const unsigned char* codes_a, const float* scales_a,
    const unsigned char* codes_b, const float* scales_b, Params p
) {
    // A split block shares each activation (including fused SiLU) across two
    // outputs: adjacent rows for a single projection, or one row of each pair.
    constexpr int Rows = Split ? (Pair ? 1 : 2) : 4;
    constexpr int Projections = Pair ? 2 : 1;
    const unsigned int rows = p.v[1], width = p.v[2], groups = width >> 7;
    const unsigned int warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    const unsigned int base = Split ? blockIdx.x * Rows : blockIdx.x * 16u + warp * 4u;
    if (base >= rows) return;

    float acc[Tokens][Projections][Rows] = {};
    #pragma unroll 1
    for (unsigned int start = Split ? warp * 4u : 0u; start < groups; start += Split ? 16u : 4u) {
        const unsigned int g = start + (lane >> 3);
        if (g >= groups) {
            // decode_16_row contributes zero on a partial group of four.
            if constexpr (Split || Pair) {
                #pragma unroll
                for (int t = 0; t < Tokens; ++t) {
                    #pragma unroll
                    for (int j = 0; j < Projections; ++j) {
                        #pragma unroll
                        for (int r = 0; r < Rows; ++r) acc[t][j][r] += 0.0f;
                    }
                }
            }
            continue;
        }
        const unsigned int off = g * 128u + (lane & 7u) * 16u;
        uint4 weights[Projections][Rows];
        float scales[Projections][Rows];
        #pragma unroll
        for (int j = 0; j < Projections; ++j) {
            const unsigned char* codes = j == 0 ? codes_a : codes_b;
            const float* scale = j == 0 ? scales_a : scales_b;
            #pragma unroll
            for (int r = 0; r < Rows; ++r) {
                const unsigned int row = base + r;
                if (row < rows) {
                    weights[j][r] = *reinterpret_cast<const uint4*>(codes + row_offset(row, width) + off);
                    scales[j][r] = scale[row_offset(row, groups) + g];
                } else {
                    // Pad the last tile with its first row; only valid rows store.
                    weights[j][r] = weights[j][0];
                    scales[j][r] = scales[j][0];
                }
            }
        }
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const auto offset = row_offset(t, width);
            float4 x0, x1, x2, x3;
            load_act16(in + offset, up + offset, !Pair && p.v[4] != 0u, off, true, x0, x1, x2, x3);
            #pragma unroll
            for (int j = 0; j < Projections; ++j) {
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    acc[t][j][r] += dot_int8_u4(weights[j][r], x0, x1, x2, x3) * scales[j][r];
                }
            }
        }
    }

    float result[Tokens][Projections];
    if constexpr (Split) {
        __shared__ float partials[Tokens][Projections][Rows][4];
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            #pragma unroll
            for (int j = 0; j < Projections; ++j) {
                #pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    float sum = warp_sum(acc[t][j][r]);
                    if (lane == 0u) partials[t][j][r][warp] = sum;
                }
            }
        }
        __syncthreads();
        if (threadIdx.x >= Rows || base + lane >= rows) return;
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            #pragma unroll
            for (int j = 0; j < Projections; ++j) {
                const float* v = partials[t][j][lane];
                result[t][j] = (v[0] + v[1]) + (v[2] + v[3]);
            }
        }
    } else {
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            #pragma unroll
            for (int j = 0; j < Projections; ++j) {
                const float* v = acc[t][j];
                result[t][j] = reduce4_warp(v[0], v[1], v[2], v[3], lane);
            }
        }
        if (lane >= 4u || base + lane >= rows) return;
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const auto index = row_offset(t, rows) + base + lane;
        if constexpr (Pair) {
            if (p.v[5] != 0u) {
                out_a[index] = silu_fn(result[t][0]) * result[t][1];
            } else {
                out_a[index] = result[t][0];
                out_b[index] = result[t][1];
            }
        } else {
            out_a[index] = result[t][0];
        }
    }
}

#define SIGNED_LINEAR_ARGS float* out, const float* in, const unsigned char* codes, \
    const float* scales, const float* up, Params p
#define SIGNED_LINEAR_INPUTS out, nullptr, in, up, codes, scales, nullptr, nullptr, p
extern "C" __global__ void packed_linear_gemv_b2(SIGNED_LINEAR_ARGS) {
    signed_rows_gemv<2, false, false>(SIGNED_LINEAR_INPUTS);
}
extern "C" __global__ void packed_linear_gemv_b3(SIGNED_LINEAR_ARGS) {
    signed_rows_gemv<3, false, false>(SIGNED_LINEAR_INPUTS);
}
extern "C" __global__ void packed_linear_gemv_b4(SIGNED_LINEAR_ARGS) {
    signed_rows_gemv<4, false, false>(SIGNED_LINEAR_INPUTS);
}
extern "C" __global__ void packed_linear_gemv_k4_b2(SIGNED_LINEAR_ARGS) {
    signed_rows_gemv<2, false, true>(SIGNED_LINEAR_INPUTS);
}
extern "C" __global__ void packed_linear_gemv_k4_b3(SIGNED_LINEAR_ARGS) {
    signed_rows_gemv<3, false, true>(SIGNED_LINEAR_INPUTS);
}
extern "C" __global__ void packed_linear_gemv_k4_b4(SIGNED_LINEAR_ARGS) {
    signed_rows_gemv<4, false, true>(SIGNED_LINEAR_INPUTS);
}
#undef SIGNED_LINEAR_ARGS
#undef SIGNED_LINEAR_INPUTS

#define SIGNED_PAIR_ARGS float* out_a, float* out_b, const float* in, const unsigned char* ca, \
    const float* sa, const unsigned char* cb, const float* sb, Params p
#define SIGNED_PAIR_INPUTS out_a, out_b, in, in, ca, sa, cb, sb, p
extern "C" __global__ void packed_pair_gemv_b2(SIGNED_PAIR_ARGS) {
    signed_rows_gemv<2, true, false>(SIGNED_PAIR_INPUTS);
}
extern "C" __global__ void packed_pair_gemv_b3(SIGNED_PAIR_ARGS) {
    signed_rows_gemv<3, true, false>(SIGNED_PAIR_INPUTS);
}
extern "C" __global__ void packed_pair_gemv_b4(SIGNED_PAIR_ARGS) {
    signed_rows_gemv<4, true, false>(SIGNED_PAIR_INPUTS);
}
extern "C" __global__ void packed_pair_gemv_k4_b2(SIGNED_PAIR_ARGS) {
    signed_rows_gemv<2, true, true>(SIGNED_PAIR_INPUTS);
}
extern "C" __global__ void packed_pair_gemv_k4_b3(SIGNED_PAIR_ARGS) {
    signed_rows_gemv<3, true, true>(SIGNED_PAIR_INPUTS);
}
extern "C" __global__ void packed_pair_gemv_k4_b4(SIGNED_PAIR_ARGS) {
    signed_rows_gemv<4, true, true>(SIGNED_PAIR_INPUTS);
}
#undef SIGNED_PAIR_ARGS
#undef SIGNED_PAIR_INPUTS

// Dense F32 GEMV: 4 warps (128 threads) = 16 rows/CTA, 4 rows/warp with float4 loads.
// Params: [tokens, output_rows, input_width].
// Grid: (ceil(rows/16), tokens, 1), Block: (128, 1, 1).
extern "C" __global__ void dense_linear_gemv(
    float* out,
    const float* in,
    const float* weights,
    Params p
) {
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    unsigned int width4 = width >> 2;

    unsigned int token = blockIdx.y;
    unsigned int tile = blockIdx.x;
    if (gridDim.y > 1u) {
        // Group blocks reading the same weight tile so nearby tokens can share L2.
        const unsigned long long block = (unsigned long long)blockIdx.y * gridDim.x + blockIdx.x;
        tile = block / gridDim.y;
        token = block % gridDim.y;
    }
    unsigned int warp = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int row_base = tile * 16u + warp * 4u;
    if (row_base >= rows) return;

    unsigned int r0 = row_base;
    unsigned int r1 = (row_base + 1u < rows) ? (row_base + 1u) : r0;
    unsigned int r2 = (row_base + 2u < rows) ? (row_base + 2u) : r0;
    unsigned int r3 = (row_base + 3u < rows) ? (row_base + 3u) : r0;

    const float4* in4 = reinterpret_cast<const float4*>(in + token * width);
    const float4* w0 = reinterpret_cast<const float4*>(weights + r0 * width);
    const float4* w1 = reinterpret_cast<const float4*>(weights + r1 * width);
    const float4* w2 = reinterpret_cast<const float4*>(weights + r2 * width);
    const float4* w3 = reinterpret_cast<const float4*>(weights + r3 * width);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    #pragma unroll 1
    for (unsigned int col = lane; col < width4; col += 32u) {
        float4 a = in4[col];
        float4 b0 = w0[col];
        float4 b1 = w1[col];
        float4 b2 = w2[col];
        float4 b3 = w3[col];
        acc0 += (a.x * b0.x + a.y * b0.y) + (a.z * b0.z + a.w * b0.w);
        acc1 += (a.x * b1.x + a.y * b1.y) + (a.z * b1.z + a.w * b1.w);
        acc2 += (a.x * b2.x + a.y * b2.y) + (a.z * b2.z + a.w * b2.w);
        acc3 += (a.x * b3.x + a.y * b3.y) + (a.z * b3.z + a.w * b3.w);
    }

    float val = reduce4_warp(acc0, acc1, acc2, acc3, lane);
    if (lane < 4u && row_base + lane < rows) {
        out[token * rows + row_base + lane] = val;
    }
}
