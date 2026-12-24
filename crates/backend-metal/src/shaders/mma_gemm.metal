// Hardware simdgroup_float8x8 prefill GEMM for dense and packed projections.
// - 32x32x32 tile, 4 SIMDs (128 threads) per TG: 2x2 grid of 16x16 per SIMD.
// - Bank-conflict-free padded TG staging ([32][36]) with hardware transpose on B.
// - Register-held group-128 scale reuse across 4 consecutive BK=32 sub-tiles.
// - 256-entry TG byte LUTs (NF4/ternary) & exact FP16 bit-cast INT8 decode.
// - SRAM-aliased epilogue for bounds-checked coalesced writes & fused SwiGLU.

inline void mma_stage_packed_weights(threadgroup float sb[32][36],
                                     device const uchar *codes,
                                     threadgroup const float4 *ternary_lut,
                                     threadgroup const float2 *nf4_lut,
                                     float row_scale,
                                     uint output_rows,
                                     uint input_width,
                                     uint row_base,
                                     uint k_base,
                                     uint format,
                                     uint n_loc,
                                     uint chunk) {
    uint r = row_base + n_loc;
    uint k_loc = chunk * 8u;
    if (r >= output_rows) {
        for (uint i = 0u; i < 8u; i++) sb[n_loc][k_loc + i] = 0.0f;
        return;
    }
    if (format == 0u) {
        // Ternary: 4 weights/byte -> 2 bytes for 8 K-elements.
        uint row_u16 = input_width >> 3;
        ushort packed = ((device const ushort *)codes)[r * row_u16 + (k_base >> 3) + chunk];
        float4 w0 = ternary_lut[packed & 0xffu] * row_scale;
        float4 w1 = ternary_lut[packed >> 8u] * row_scale;
        sb[n_loc][k_loc + 0u] = w0.x;
        sb[n_loc][k_loc + 1u] = w0.y;
        sb[n_loc][k_loc + 2u] = w0.z;
        sb[n_loc][k_loc + 3u] = w0.w;
        sb[n_loc][k_loc + 4u] = w1.x;
        sb[n_loc][k_loc + 5u] = w1.y;
        sb[n_loc][k_loc + 6u] = w1.z;
        sb[n_loc][k_loc + 7u] = w1.w;
    } else if (format == 1u) {
        // NF4: 2 weights/byte -> 4 bytes for 8 K-elements.
        uint row_u32 = input_width >> 3;
        uint packed = ((device const uint *)codes)[r * row_u32 + (k_base >> 3) + chunk];
        float2 p0 = nf4_lut[packed & 0xffu] * row_scale;
        float2 p1 = nf4_lut[(packed >> 8u) & 0xffu] * row_scale;
        float2 p2 = nf4_lut[(packed >> 16u) & 0xffu] * row_scale;
        float2 p3 = nf4_lut[packed >> 24u] * row_scale;
        sb[n_loc][k_loc + 0u] = p0.x;
        sb[n_loc][k_loc + 1u] = p0.y;
        sb[n_loc][k_loc + 2u] = p1.x;
        sb[n_loc][k_loc + 3u] = p1.y;
        sb[n_loc][k_loc + 4u] = p2.x;
        sb[n_loc][k_loc + 5u] = p2.y;
        sb[n_loc][k_loc + 6u] = p3.x;
        sb[n_loc][k_loc + 7u] = p3.y;
    } else {
        // INT8: 1 weight/byte -> 8 bytes (uint2) for 8 K-elements.
        uint row_u32 = input_width >> 2;
        uint base_u32 = r * row_u32 + (k_base >> 2) + chunk * 2u;
        device const uint *c32 = (device const uint *)codes;
        float4 w0 = gemv_decode_int8_u32(c32[base_u32]) * row_scale;
        float4 w1 = gemv_decode_int8_u32(c32[base_u32 + 1u]) * row_scale;
        sb[n_loc][k_loc + 0u] = w0.x;
        sb[n_loc][k_loc + 1u] = w0.y;
        sb[n_loc][k_loc + 2u] = w0.z;
        sb[n_loc][k_loc + 3u] = w0.w;
        sb[n_loc][k_loc + 4u] = w1.x;
        sb[n_loc][k_loc + 5u] = w1.y;
        sb[n_loc][k_loc + 6u] = w1.z;
        sb[n_loc][k_loc + 7u] = w1.w;
    }
}

inline void mma_stage_input_aligned(threadgroup float sa[32][36],
                                    device const float *in,
                                    device const float *up,
                                    uint tokens,
                                    uint input_width,
                                    uint token_base,
                                    uint k_base,
                                    bool fused_act,
                                    uint m_loc,
                                    uint chunk) {
    uint t = token_base + m_loc;
    uint k_loc = chunk * 8u;
    if (t >= tokens) {
        for (uint i = 0u; i < 8u; i++) sa[m_loc][k_loc + i] = 0.0f;
        return;
    }
    uint base_f4 = (t * input_width + k_base + k_loc) >> 2;
    float4 v0 = ((device const float4 *)in)[base_f4];
    float4 v1 = ((device const float4 *)in)[base_f4 + 1u];
    if (fused_act) {
        float4 u0 = ((device const float4 *)up)[base_f4];
        float4 u1 = ((device const float4 *)up)[base_f4 + 1u];
        v0 = float4(silu(v0.x) * u0.x, silu(v0.y) * u0.y, silu(v0.z) * u0.z, silu(v0.w) * u0.w);
        v1 = float4(silu(v1.x) * u1.x, silu(v1.y) * u1.y, silu(v1.z) * u1.z, silu(v1.w) * u1.w);
    }
    sa[m_loc][k_loc + 0u] = v0.x;
    sa[m_loc][k_loc + 1u] = v0.y;
    sa[m_loc][k_loc + 2u] = v0.z;
    sa[m_loc][k_loc + 3u] = v0.w;
    sa[m_loc][k_loc + 4u] = v1.x;
    sa[m_loc][k_loc + 5u] = v1.y;
    sa[m_loc][k_loc + 6u] = v1.z;
    sa[m_loc][k_loc + 7u] = v1.w;
}

inline void mma_accumulate_tile32(threadgroup const float sa[32][36],
                                  threadgroup const float sb[32][36],
                                  uint sg_m,
                                  uint sg_n,
                                  thread simdgroup_float8x8 &c00,
                                  thread simdgroup_float8x8 &c01,
                                  thread simdgroup_float8x8 &c10,
                                  thread simdgroup_float8x8 &c11) {
    for (uint k_sub = 0u; k_sub < 32u; k_sub += 8u) {
        simdgroup_float8x8 a0, a1, b0, b1;
        simdgroup_load(a0, &sa[sg_m + 0u][k_sub], 36u);
        simdgroup_load(a1, &sa[sg_m + 8u][k_sub], 36u);
        simdgroup_load(b0, &sb[sg_n + 0u][k_sub], 36u, ulong2(0u, 0u), true);
        simdgroup_load(b1, &sb[sg_n + 8u][k_sub], 36u, ulong2(0u, 0u), true);
        simdgroup_multiply_accumulate(c00, a0, b0, c00);
        simdgroup_multiply_accumulate(c01, a0, b1, c01);
        simdgroup_multiply_accumulate(c10, a1, b0, c10);
        simdgroup_multiply_accumulate(c11, a1, b1, c11);
    }
}

// Params: [tokens, output_rows, input_width].
// Grid: (ceil(output_rows/32), ceil(tokens/32), 1), TG: (128, 1, 1).
kernel void dense_linear_mma(device float *out [[buffer(0)]],
                             device const float *in [[buffer(1)]],
                             device const float *weights [[buffer(2)]],
                             constant Params &p [[buffer(8)]],
                             uint3 tg_pos [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint tokens = p.v[0];
    uint output_rows = p.v[1];
    uint input_width = p.v[2];
    uint row_base = tg_pos.x * 32u;
    uint token_base = tg_pos.y * 32u;
    uint sg_m = (simd_id >> 1) * 16u;
    uint sg_n = (simd_id & 1u) * 16u;
    uint loc_row = tid >> 2;
    uint chunk = tid & 3u;
    uint k_loc = chunk * 8u;

    threadgroup float sa[32][36];
    threadgroup float sb[32][36];

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint t = token_base + loc_row;
    uint r = row_base + loc_row;
    for (uint k_base = 0u; k_base < input_width; k_base += 32u) {
        if (t < tokens && k_base + k_loc + 8u <= input_width) {
            device const float *src = in + t * input_width + k_base + k_loc;
            for (uint i = 0u; i < 8u; i++) sa[loc_row][k_loc + i] = src[i];
        } else {
            for (uint i = 0u; i < 8u; i++) {
                uint k = k_base + k_loc + i;
                sa[loc_row][k_loc + i] = (t < tokens && k < input_width)
                    ? in[t * input_width + k]
                    : 0.0f;
            }
        }
        if (r < output_rows && k_base + k_loc + 8u <= input_width) {
            device const float *wsrc = weights + r * input_width + k_base + k_loc;
            for (uint i = 0u; i < 8u; i++) sb[loc_row][k_loc + i] = wsrc[i];
        } else {
            for (uint i = 0u; i < 8u; i++) {
                uint k = k_base + k_loc + i;
                sb[loc_row][k_loc + i] = (r < output_rows && k < input_width)
                    ? weights[r * input_width + k]
                    : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_accumulate_tile32(sa, sb, sg_m, sg_n, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sa[sg_m + 0u][sg_n + 0u], 36u);
    simdgroup_store(c01, &sa[sg_m + 0u][sg_n + 8u], 36u);
    simdgroup_store(c10, &sa[sg_m + 8u][sg_n + 0u], 36u);
    simdgroup_store(c11, &sa[sg_m + 8u][sg_n + 8u], 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint m_loc = idx >> 5;
        uint n_loc = idx & 31u;
        uint m_glob = token_base + m_loc;
        uint n_glob = row_base + n_loc;
        if (m_glob < tokens && n_glob < output_rows) {
            out[m_glob * output_rows + n_glob] = sa[m_loc][n_loc];
        }
    }
}

// Params: [tokens, output_rows, input_width, format, fused_activation].
// Grid: (ceil(output_rows/32), ceil(tokens/32), 1), TG: (128, 1, 1).
kernel void packed_linear_mma(device float *out [[buffer(0)]],
                              device const float *in [[buffer(1)]],
                              device const uchar *codes [[buffer(2)]],
                              device const float *scales [[buffer(3)]],
                              device const float *up [[buffer(4)]],
                              constant Params &p [[buffer(8)]],
                              uint3 tg_pos [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint tokens = p.v[0];
    uint output_rows = p.v[1];
    uint input_width = p.v[2];
    uint format = p.v[3];
    bool fused_act = p.v[4] != 0u;
    uint row_base = tg_pos.x * 32u;
    uint token_base = tg_pos.y * 32u;
    uint sg_m = (simd_id >> 1) * 16u;
    uint sg_n = (simd_id & 1u) * 16u;
    uint loc_row = tid >> 2;
    uint chunk = tid & 3u;
    uint num_groups = input_width >> 7;

    threadgroup float sa[32][36];
    threadgroup float sb[32][36];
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

    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = row_base + loc_row;
    float row_scale = 0.0f;
    for (uint k_base = 0u; k_base < input_width; k_base += 32u) {
        if ((k_base & 127u) == 0u) {
            row_scale = (r < output_rows)
                ? scales[r * num_groups + (k_base >> 7)]
                : 0.0f;
        }
        mma_stage_input_aligned(sa, in, up, tokens, input_width, token_base, k_base,
                                fused_act, loc_row, chunk);
        mma_stage_packed_weights(sb, codes, ternary_lut, nf4_lut, row_scale,
                                 output_rows, input_width, row_base, k_base,
                                 format, loc_row, chunk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_accumulate_tile32(sa, sb, sg_m, sg_n, c00, c01, c10, c11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(c00, &sa[sg_m + 0u][sg_n + 0u], 36u);
    simdgroup_store(c01, &sa[sg_m + 0u][sg_n + 8u], 36u);
    simdgroup_store(c10, &sa[sg_m + 8u][sg_n + 0u], 36u);
    simdgroup_store(c11, &sa[sg_m + 8u][sg_n + 8u], 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint m_loc = idx >> 5;
        uint n_loc = idx & 31u;
        uint m_glob = token_base + m_loc;
        uint n_glob = row_base + n_loc;
        if (m_glob < tokens && n_glob < output_rows) {
            out[m_glob * output_rows + n_glob] = sa[m_loc][n_loc];
        }
    }
}

// Params: [tokens, output_rows, input_width, format_a, format_b, fused_epilogue].
// Grid: (ceil(output_rows/32), ceil(tokens/32), 1), TG: (128, 1, 1).
kernel void packed_pair_mma(device float *out_a [[buffer(0)]],
                            device float *out_b [[buffer(1)]],
                            device const float *in [[buffer(2)]],
                            device const uchar *codes_a [[buffer(3)]],
                            device const float *scales_a [[buffer(4)]],
                            device const uchar *codes_b [[buffer(5)]],
                            device const float *scales_b [[buffer(6)]],
                            constant Params &p [[buffer(8)]],
                            uint3 tg_pos [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint simd_id [[simdgroup_index_in_threadgroup]]) {
    uint tokens = p.v[0];
    uint output_rows = p.v[1];
    uint input_width = p.v[2];
    uint format_a = p.v[3];
    uint format_b = p.v[4];
    bool fused_epilogue = p.v[5] != 0u;
    uint row_base = tg_pos.x * 32u;
    uint token_base = tg_pos.y * 32u;
    uint sg_m = (simd_id >> 1) * 16u;
    uint sg_n = (simd_id & 1u) * 16u;
    uint loc_row = tid >> 2;
    uint chunk = tid & 3u;
    uint num_groups = input_width >> 7;

    threadgroup float sa[32][36];
    threadgroup float sb[32][36];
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

    simdgroup_float8x8 ca00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ca01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ca10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 ca11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cb00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cb01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cb10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 cb11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    uint r = row_base + loc_row;
    float scale_a = 0.0f;
    float scale_b = 0.0f;
    for (uint k_base = 0u; k_base < input_width; k_base += 32u) {
        if ((k_base & 127u) == 0u) {
            uint g = k_base >> 7;
            scale_a = (r < output_rows) ? scales_a[r * num_groups + g] : 0.0f;
            scale_b = (r < output_rows) ? scales_b[r * num_groups + g] : 0.0f;
        }
        mma_stage_input_aligned(sa, in, in, tokens, input_width, token_base, k_base,
                                false, loc_row, chunk);
        mma_stage_packed_weights(sb, codes_a, ternary_lut, nf4_lut, scale_a,
                                 output_rows, input_width, row_base, k_base,
                                 format_a, loc_row, chunk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_accumulate_tile32(sa, sb, sg_m, sg_n, ca00, ca01, ca10, ca11);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        mma_stage_packed_weights(sb, codes_b, ternary_lut, nf4_lut, scale_b,
                                 output_rows, input_width, row_base, k_base,
                                 format_b, loc_row, chunk);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mma_accumulate_tile32(sa, sb, sg_m, sg_n, cb00, cb01, cb10, cb11);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // SRAM-aliased epilogue: store A into sa and B into sb.
    simdgroup_store(ca00, &sa[sg_m + 0u][sg_n + 0u], 36u);
    simdgroup_store(ca01, &sa[sg_m + 0u][sg_n + 8u], 36u);
    simdgroup_store(ca10, &sa[sg_m + 8u][sg_n + 0u], 36u);
    simdgroup_store(ca11, &sa[sg_m + 8u][sg_n + 8u], 36u);
    simdgroup_store(cb00, &sb[sg_m + 0u][sg_n + 0u], 36u);
    simdgroup_store(cb01, &sb[sg_m + 0u][sg_n + 8u], 36u);
    simdgroup_store(cb10, &sb[sg_m + 8u][sg_n + 0u], 36u);
    simdgroup_store(cb11, &sb[sg_m + 8u][sg_n + 8u], 36u);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < 1024u; idx += 128u) {
        uint m_loc = idx >> 5;
        uint n_loc = idx & 31u;
        uint m_glob = token_base + m_loc;
        uint n_glob = row_base + n_loc;
        if (m_glob < tokens && n_glob < output_rows) {
            uint out_idx = m_glob * output_rows + n_glob;
            if (fused_epilogue) {
                out_a[out_idx] = silu(sa[m_loc][n_loc]) * sb[m_loc][n_loc];
            } else {
                out_a[out_idx] = sa[m_loc][n_loc];
                out_b[out_idx] = sb[m_loc][n_loc];
            }
        }
    }
}
