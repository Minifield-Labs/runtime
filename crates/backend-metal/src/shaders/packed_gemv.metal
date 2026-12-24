// 4-row/SIMD coalesced quantized & dense GEMV for decode (T=1..7) and wide/narrow
// shapes outside Tile8 (e.g. LM head V=12000..42030).
// - 4 SIMDs (128 threads) per TG = 16 output rows per TG.
// - Group-128 aligned lane stride (32 lanes x 4 elements = 1 exact scale group).
// - 256-entry threadgroup byte LUTs for NF4 (float2, 2 KiB) & Ternary (float4, 4 KiB).
// - Exact FP16 bit-cast INT8 decode (zero int->float casts, zero TG SRAM).
// - Butterfly-halving 4-row SIMD reduction (6 shuffles instead of 20) + coalesced stores.

inline float4 gemv_decode_int8_u32(uint w) {
    uint x = w ^ 0x80808080u;
    half2 lo = as_type<half2>((x & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);
    half2 hi = as_type<half2>(((x >> 8u) & 0x00ff00ffu) | 0x64006400u) - half2(1152.0h);
    return float4(float(lo.x), float(hi.x), float(lo.y), float(hi.y));
}

inline float gemv_butterfly_reduce4(float r0, float r1, float r2, float r3, uint lane) {
    bool odd1 = (lane & 1u) != 0u;
    float a0 = (odd1 ? r1 : r0) + simd_shuffle_xor(odd1 ? r0 : r1, 1);
    float a1 = (odd1 ? r3 : r2) + simd_shuffle_xor(odd1 ? r2 : r3, 1);
    bool odd2 = (lane & 2u) != 0u;
    float v = (odd2 ? a1 : a0) + simd_shuffle_xor(odd2 ? a0 : a1, 2);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 8);
    v += simd_shuffle_xor(v, 16);
    return v;
}

inline void gemv_accum_4rows(float4 x,
                             device const uchar *codes,
                             device const float *scales,
                             threadgroup const float4 *ternary_lut,
                             threadgroup const float2 *nf4_lut,
                             uint row_base,
                             uint output_rows,
                             uint num_groups,
                             uint g,
                             uint lane,
                             uint format,
                             thread float &acc0,
                             thread float &acc1,
                             thread float &acc2,
                             thread float &acc3) {
    bool v0 = row_base + 0u < output_rows;
    bool v1 = row_base + 1u < output_rows;
    bool v2 = row_base + 2u < output_rows;
    bool v3 = row_base + 3u < output_rows;

    float s0 = v0 ? scales[(row_base + 0u) * num_groups + g] : 0.0f;
    float s1 = v1 ? scales[(row_base + 1u) * num_groups + g] : 0.0f;
    float s2 = v2 ? scales[(row_base + 2u) * num_groups + g] : 0.0f;
    float s3 = v3 ? scales[(row_base + 3u) * num_groups + g] : 0.0f;

    if (format == 0u) {
        uint row_bytes = num_groups * 32u;
        uint off = g * 32u + lane;
        uchar b0 = v0 ? codes[(row_base + 0u) * row_bytes + off] : 0x55u;
        uchar b1 = v1 ? codes[(row_base + 1u) * row_bytes + off] : 0x55u;
        uchar b2 = v2 ? codes[(row_base + 2u) * row_bytes + off] : 0x55u;
        uchar b3 = v3 ? codes[(row_base + 3u) * row_bytes + off] : 0x55u;
        acc0 += dot(x, ternary_lut[b0]) * s0;
        acc1 += dot(x, ternary_lut[b1]) * s1;
        acc2 += dot(x, ternary_lut[b2]) * s2;
        acc3 += dot(x, ternary_lut[b3]) * s3;
    } else if (format == 1u) {
        device const ushort *c16 = (device const ushort *)codes;
        uint row_u16 = num_groups * 32u;
        uint off = g * 32u + lane;
        ushort w0 = v0 ? c16[(row_base + 0u) * row_u16 + off] : 0x7777u;
        ushort w1 = v1 ? c16[(row_base + 1u) * row_u16 + off] : 0x7777u;
        ushort w2 = v2 ? c16[(row_base + 2u) * row_u16 + off] : 0x7777u;
        ushort w3 = v3 ? c16[(row_base + 3u) * row_u16 + off] : 0x7777u;
        float2 lo0 = nf4_lut[w0 & 0xffu], hi0 = nf4_lut[w0 >> 8u];
        float2 lo1 = nf4_lut[w1 & 0xffu], hi1 = nf4_lut[w1 >> 8u];
        float2 lo2 = nf4_lut[w2 & 0xffu], hi2 = nf4_lut[w2 >> 8u];
        float2 lo3 = nf4_lut[w3 & 0xffu], hi3 = nf4_lut[w3 >> 8u];
        acc0 += ((x.x * lo0.x + x.y * lo0.y) + (x.z * hi0.x + x.w * hi0.y)) * s0;
        acc1 += ((x.x * lo1.x + x.y * lo1.y) + (x.z * hi1.x + x.w * hi1.y)) * s1;
        acc2 += ((x.x * lo2.x + x.y * lo2.y) + (x.z * hi2.x + x.w * hi2.y)) * s2;
        acc3 += ((x.x * lo3.x + x.y * lo3.y) + (x.z * hi3.x + x.w * hi3.y)) * s3;
    } else {
        device const uint *c32 = (device const uint *)codes;
        uint row_u32 = num_groups * 32u;
        uint off = g * 32u + lane;
        uint w0 = v0 ? c32[(row_base + 0u) * row_u32 + off] : 0u;
        uint w1 = v1 ? c32[(row_base + 1u) * row_u32 + off] : 0u;
        uint w2 = v2 ? c32[(row_base + 2u) * row_u32 + off] : 0u;
        uint w3 = v3 ? c32[(row_base + 3u) * row_u32 + off] : 0u;
        acc0 += dot(x, gemv_decode_int8_u32(w0)) * s0;
        acc1 += dot(x, gemv_decode_int8_u32(w1)) * s1;
        acc2 += dot(x, gemv_decode_int8_u32(w2)) * s2;
        acc3 += dot(x, gemv_decode_int8_u32(w3)) * s3;
    }
}

// Params: [tokens, output_rows, input_width, format, fused_activation].
// Grid: (ceil(output_rows/16), tokens, 1), TG: (128, 1, 1).
kernel void packed_linear_gemv(device float *out [[buffer(0)]],
                               device const float *in [[buffer(1)]],
                               device const uchar *codes [[buffer(2)]],
                               device const float *scales [[buffer(3)]],
                               device const float *up [[buffer(4)]],
                               constant Params &p [[buffer(8)]],
                               uint3 tg_pos [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint simd_id [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint output_rows = p.v[1];
    uint input_width = p.v[2];
    uint format = p.v[3];
    bool fused_act = p.v[4] != 0u;
    uint token = tg_pos.y;
    uint row_base = tg_pos.x * 16u + simd_id * 4u;
    uint num_groups = input_width >> 7;

    threadgroup float4 ternary_lut[256];
    threadgroup float2 nf4_lut[256];
    if (format == 0u) {
        for (uint b = tid; b < 256u; b += 128u) {
            ternary_lut[b] = float4(
                float(int(b & 3u) - 1),
                float(int((b >> 2u) & 3u) - 1),
                float(int((b >> 4u) & 3u) - 1),
                float(int((b >> 6u) & 3u) - 1)
            );
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else if (format == 1u) {
        for (uint b = tid; b < 256u; b += 128u) {
            nf4_lut[b] = float2(NF4[b & 15u], NF4[(b >> 4u) & 15u]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base >= output_rows) return;

    device const float4 *in4 = (device const float4 *)(in + token * input_width);
    device const float4 *up4 = (device const float4 *)(up + token * input_width);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma clang loop unroll(disable)
    for (uint g = 0u; g < num_groups; g++) {
        float4 x = in4[g * 32u + lane];
        if (fused_act) {
            float4 u = up4[g * 32u + lane];
            x = float4(silu(x.x) * u.x, silu(x.y) * u.y, silu(x.z) * u.z, silu(x.w) * u.w);
        }
        gemv_accum_4rows(x, codes, scales, ternary_lut, nf4_lut,
                         row_base, output_rows, num_groups, g, lane, format,
                         acc0, acc1, acc2, acc3);
    }

    float res = gemv_butterfly_reduce4(acc0, acc1, acc2, acc3, lane);
    if (lane < 4u && row_base + lane < output_rows) {
        out[token * output_rows + row_base + lane] = res;
    }
}

// Params: [tokens, output_rows, input_width, format_a, format_b, fused_epilogue].
// Grid: (ceil(output_rows/16), tokens, 1), TG: (128, 1, 1).
kernel void packed_pair_gemv(device float *out_a [[buffer(0)]],
                             device float *out_b [[buffer(1)]],
                             device const float *in [[buffer(2)]],
                             device const uchar *codes_a [[buffer(3)]],
                             device const float *scales_a [[buffer(4)]],
                             device const uchar *codes_b [[buffer(5)]],
                             device const float *scales_b [[buffer(6)]],
                             constant Params &p [[buffer(8)]],
                             uint3 tg_pos [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint output_rows = p.v[1];
    uint input_width = p.v[2];
    uint format_a = p.v[3];
    uint format_b = p.v[4];
    bool fused_epilogue = p.v[5] != 0u;
    uint token = tg_pos.y;
    uint row_base = tg_pos.x * 16u + simd_id * 4u;
    uint num_groups = input_width >> 7;

    threadgroup float4 ternary_lut[256];
    threadgroup float2 nf4_lut[256];
    bool need_ternary = (format_a == 0u || format_b == 0u);
    bool need_nf4 = (format_a == 1u || format_b == 1u);
    if (need_ternary) {
        for (uint b = tid; b < 256u; b += 128u) {
            ternary_lut[b] = float4(
                float(int(b & 3u) - 1),
                float(int((b >> 2u) & 3u) - 1),
                float(int((b >> 4u) & 3u) - 1),
                float(int((b >> 6u) & 3u) - 1)
            );
        }
    }
    if (need_nf4) {
        for (uint b = tid; b < 256u; b += 128u) {
            nf4_lut[b] = float2(NF4[b & 15u], NF4[(b >> 4u) & 15u]);
        }
    }
    if (need_ternary || need_nf4) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (row_base >= output_rows) return;

    device const float4 *in4 = (device const float4 *)(in + token * input_width);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
#pragma clang loop unroll(disable)
    for (uint g = 0u; g < num_groups; g++) {
        float4 x = in4[g * 32u + lane];
        gemv_accum_4rows(x, codes_a, scales_a, ternary_lut, nf4_lut,
                         row_base, output_rows, num_groups, g, lane, format_a,
                         a0, a1, a2, a3);
        gemv_accum_4rows(x, codes_b, scales_b, ternary_lut, nf4_lut,
                         row_base, output_rows, num_groups, g, lane, format_b,
                         b0, b1, b2, b3);
    }

    float va = gemv_butterfly_reduce4(a0, a1, a2, a3, lane);
    float vb = gemv_butterfly_reduce4(b0, b1, b2, b3, lane);
    if (lane < 4u && row_base + lane < output_rows) {
        uint out_idx = token * output_rows + row_base + lane;
        if (fused_epilogue) {
            out_a[out_idx] = silu(va) * vb;
        } else {
            out_a[out_idx] = va;
            out_b[out_idx] = vb;
        }
    }
}

// Params: [tokens, output_rows, input_width].
// Grid: (ceil(output_rows/16), tokens, 1), TG: (128, 1, 1).
kernel void dense_linear_gemv(device float *out [[buffer(0)]],
                              device const float *in [[buffer(1)]],
                              device const float *weights [[buffer(2)]],
                              constant Params &p [[buffer(8)]],
                              uint3 tg_pos [[threadgroup_position_in_grid]],
                              uint simd_id [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint output_rows = p.v[1];
    uint input_width = p.v[2];
    uint token = tg_pos.y;
    uint row_base = tg_pos.x * 16u + simd_id * 4u;
    if (row_base >= output_rows) return;

    uint width4 = input_width >> 2;
    device const float4 *in4 = (device const float4 *)(in + token * input_width);
    device const float4 *w4 = (device const float4 *)weights;

    bool v0 = row_base + 0u < output_rows;
    bool v1 = row_base + 1u < output_rows;
    bool v2 = row_base + 2u < output_rows;
    bool v3 = row_base + 3u < output_rows;

    device const float4 *r0 = w4 + (row_base + 0u) * width4;
    device const float4 *r1 = w4 + (row_base + 1u) * width4;
    device const float4 *r2 = w4 + (row_base + 2u) * width4;
    device const float4 *r3 = w4 + (row_base + 3u) * width4;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
#pragma clang loop unroll(disable)
    for (uint k4 = lane; k4 < width4; k4 += 32u) {
        float4 x = in4[k4];
        float4 pw0 = v0 ? r0[k4] : float4(0.0f);
        float4 pw1 = v1 ? r1[k4] : float4(0.0f);
        float4 pw2 = v2 ? r2[k4] : float4(0.0f);
        float4 pw3 = v3 ? r3[k4] : float4(0.0f);
        acc0 += dot(x, pw0);
        acc1 += dot(x, pw1);
        acc2 += dot(x, pw2);
        acc3 += dot(x, pw3);
    }

    float res = gemv_butterfly_reduce4(acc0, acc1, acc2, acc3, lane);
    if (lane < 4u && row_base + lane < output_rows) {
        out[token * output_rows + row_base + lane] = res;
    }
}
