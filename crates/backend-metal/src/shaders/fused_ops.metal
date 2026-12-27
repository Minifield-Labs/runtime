// Fused and narrow-SIMD Metal 3 kernels:
// - rms_norm_simd32: 1-SIMD (32 threads) zero-barrier norm for width in [32, 255], width % 32 == 0.
// - add_rms_norm_simd: fused residual add + RMSNorm with 1-barrier dual-SIMD reduction.
// - rms_norm_add and layer_norm: row normalization with post-residual or column bias.
// - qk_norm_rope_simd: fused Q/K head RMSNorm + split-half RoPE (zero barrier, zero TG SRAM).
// - causal_conv_step: fused T=1 depthwise causal gated short-conv + shifted history write.

// Params: [rows, width, epsilon_bits]. Grid: (rows, 1, 1), TG: (32, 1, 1).
kernel void rms_norm_simd32(device float *out [[buffer(0)]],
                            device const float *in [[buffer(1)]],
                            device const float *weights [[buffer(2)]],
                            constant Params &p [[buffer(8)]],
                            uint row [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint width = p.v[1];
    device const float *row_in = in + row * width;
    device float *row_out = out + row * width;
    if (width == 64u) {
        float2 v = ((device const float2 *)row_in)[lane];
        float2 w = ((device const float2 *)weights)[lane];
        float total = simd_sum(v.x * v.x + v.y * v.y);
        float inv_rms = rsqrt(total / 64.0f + as_type<float>(p.v[2]));
        ((device float2 *)row_out)[lane] = v * inv_rms * w;
        return;
    }
    float sum = 0.0f;
    for (uint col = lane; col < width; col += 32u) {
        float v = row_in[col];
        sum += v * v;
    }
    float total = simd_sum(sum);
    float inv_rms = rsqrt(total / float(width) + as_type<float>(p.v[2]));
    for (uint col = lane; col < width; col += 32u) {
        row_out[col] = row_in[col] * inv_rms * weights[col];
    }
}

// Params: [rows, width, epsilon_bits]. Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void add_rms_norm_simd(device float *sum_out [[buffer(0)]],
                              device float *normed_out [[buffer(1)]],
                              device const float *left [[buffer(2)]],
                              device const float *right [[buffer(3)]],
                              device const float *weights [[buffer(4)]],
                              constant Params &p [[buffer(8)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint group [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint width = p.v[1];
    threadgroup float partials[8];
    device const float *l_row = left + row * width;
    device const float *r_row = right + row * width;
    device float *s_row = sum_out + row * width;
    device float *n_row = normed_out + row * width;

    // Fast path: width <= 1024 and multiple of 4 keeps
    // each thread's float4 sum in registers with zero DRAM reload.
    if (width <= 1024u && (width & 3u) == 0u) {
        uint width4 = width >> 2;
        float4 s = float4(0.0f);
        float acc = 0.0f;
        if (tid < width4) {
            s = ((device const float4 *)l_row)[tid] + ((device const float4 *)r_row)[tid];
            ((device float4 *)s_row)[tid] = s;
            acc = (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
        }
        acc = simd_sum(acc);
        if (lane == 0) partials[group] = acc;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total = simd_sum(lane < 8 ? partials[lane] : 0.0f);
        float inv_rms = rsqrt(total / float(width) + as_type<float>(p.v[2]));
        if (tid < width4) {
            ((device float4 *)n_row)[tid] = s * inv_rms * ((device const float4 *)weights)[tid];
        }
        return;
    }

    float acc = 0.0f;
    if ((width & 3u) == 0u) {
        uint width4 = width >> 2;
        device const float4 *l4 = (device const float4 *)l_row;
        device const float4 *r4 = (device const float4 *)r_row;
        device float4 *s4 = (device float4 *)s_row;
        for (uint col = tid; col < width4; col += 256u) {
            float4 s = l4[col] + r4[col];
            s4[col] = s;
            acc += (s.x * s.x + s.y * s.y) + (s.z * s.z + s.w * s.w);
        }
    } else {
        for (uint col = tid; col < width; col += 256u) {
            float s = l_row[col] + r_row[col];
            s_row[col] = s;
            acc += s * s;
        }
    }
    acc = simd_sum(acc);
    if (lane == 0) partials[group] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < 8 ? partials[lane] : 0.0f);
    float inv_rms = rsqrt(total / float(width) + as_type<float>(p.v[2]));
    if ((width & 3u) == 0u) {
        uint width4 = width >> 2;
        device const float4 *s4 = (device const float4 *)s_row;
        device const float4 *w4 = (device const float4 *)weights;
        device float4 *n4 = (device float4 *)n_row;
        for (uint col = tid; col < width4; col += 256u) {
            n4[col] = s4[col] * inv_rms * w4[col];
        }
    } else {
        for (uint col = tid; col < width; col += 256u) {
            n_row[col] = s_row[col] * inv_rms * weights[col];
        }
    }
}

// Params: [rows, width, epsilon_bits]. A row is owned by either one scalar
// thread or one full SIMD group. Only LayerNorm centers the input; RMS uses
// the unmodified input and adds the residual after applying the gain.
template <bool Centered, uint Stride>
inline void affine_norm_row(device float *out, device const float *in,
                            device const float *weights, device const float *shift,
                            constant Params &p, uint row, uint lane) {
    if (row >= p.v[0]) return;
    uint width = p.v[1], base = row * width;
    float mean = 0.0f;
    if (Centered) {
        float sum = 0.0f;
        for (uint col = lane; col < width; col += Stride) sum += in[base + col];
        if (Stride > 1u) sum = simd_sum(sum);
        mean = sum / float(width);
    }
    float squares = 0.0f;
    for (uint col = lane; col < width; col += Stride) {
        float x = in[base + col] - mean;
        squares += x * x;
    }
    if (Stride > 1u) squares = simd_sum(squares);
    float inverse = rsqrt(squares / float(width) + as_type<float>(p.v[2]));
    for (uint col = lane; col < width; col += Stride) {
        float normalized = (in[base + col] - mean) * inverse * weights[col];
        out[base + col] = normalized + shift[Centered ? col : base + col];
    }
}

kernel void rms_norm_add(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                         device const float *weights [[buffer(2)]], device const float *residual [[buffer(3)]],
                         constant Params &p [[buffer(8)]], uint row [[thread_position_in_grid]]) {
    affine_norm_row<false, 1u>(out, in, weights, residual, p, row, 0u);
}

kernel void rms_norm_add_simd32(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                                device const float *weights [[buffer(2)]], device const float *residual [[buffer(3)]],
                                constant Params &p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                                uint lane [[thread_index_in_simdgroup]]) {
    affine_norm_row<false, 32u>(out, in, weights, residual, p, row, lane);
}

kernel void layer_norm(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                       device const float *weights [[buffer(2)]], device const float *bias [[buffer(3)]],
                       constant Params &p [[buffer(8)]], uint row [[thread_position_in_grid]]) {
    affine_norm_row<true, 1u>(out, in, weights, bias, p, row, 0u);
}

kernel void layer_norm_simd32(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                              device const float *weights [[buffer(2)]], device const float *bias [[buffer(3)]],
                              constant Params &p [[buffer(8)]], uint row [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    affine_norm_row<true, 32u>(out, in, weights, bias, p, row, lane);
}

// Params: [tokens, q_heads, kv_heads, head_dim, epsilon_bits].
// Grid: (q_heads + kv_heads, tokens, 1), TG: (32, 1, 1).
// Supports head_dim in {32, 64, 128} with zero TG memory and zero barriers.
kernel void qk_norm_rope_simd(device float *query_out [[buffer(0)]],
                              device float *key_out [[buffer(1)]],
                              device const float *query [[buffer(2)]],
                              device const float *key [[buffer(3)]],
                              device const float *q_weight [[buffer(4)]],
                              device const float *k_weight [[buffer(5)]],
                              device const float *table [[buffer(6)]],
                              constant Params &p [[buffer(8)]],
                              uint3 tg_pos [[threadgroup_position_in_grid]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint tokens = p.v[0];
    uint q_heads = p.v[1];
    uint kv_heads = p.v[2];
    uint head_dim = p.v[3];
    float eps = as_type<float>(p.v[4]);

    uint head_idx = tg_pos.x;
    uint token = tg_pos.y;
    bool is_query = head_idx < q_heads;
    uint row = is_query ? (token * q_heads + head_idx)
                        : (token * kv_heads + (head_idx - q_heads));
    device const float *row_in = (is_query ? query : key) + row * head_dim;
    device float *row_out = (is_query ? query_out : key_out) + row * head_dim;
    device const float *w = is_query ? q_weight : k_weight;

    uint half_dim = head_dim >> 1;
    uint table_base = token * half_dim;
    uint sin_offset = tokens * half_dim;

    if (head_dim == 64u) {
        float x0 = row_in[lane];
        float x1 = row_in[lane + 32u];
        float total = simd_sum(x0 * x0 + x1 * x1);
        float inv_rms = rsqrt(total / 64.0f + eps);
        float n0 = x0 * inv_rms * w[lane];
        float n1 = x1 * inv_rms * w[lane + 32u];
        float c = table[table_base + lane];
        float s = table[sin_offset + table_base + lane];
        row_out[lane] = n0 * c - n1 * s;
        row_out[lane + 32u] = n1 * c + n0 * s;
    } else if (head_dim == 32u) {
        float x0 = lane < 16u ? row_in[lane] : 0.0f;
        float x1 = lane < 16u ? row_in[lane + 16u] : 0.0f;
        float total = simd_sum(x0 * x0 + x1 * x1);
        float inv_rms = rsqrt(total / 32.0f + eps);
        if (lane < 16u) {
            float n0 = x0 * inv_rms * w[lane];
            float n1 = x1 * inv_rms * w[lane + 16u];
            float c = table[table_base + lane];
            float s = table[sin_offset + table_base + lane];
            row_out[lane] = n0 * c - n1 * s;
            row_out[lane + 16u] = n1 * c + n0 * s;
        }
    } else {
        // head_dim == 128: two pairs per lane: (lane, lane+64) and (lane+32, lane+96).
        float x0a = row_in[lane];
        float x1a = row_in[lane + 64u];
        float x0b = row_in[lane + 32u];
        float x1b = row_in[lane + 96u];
        float total = simd_sum((x0a * x0a + x1a * x1a) + (x0b * x0b + x1b * x1b));
        float inv_rms = rsqrt(total / 128.0f + eps);

        float n0a = x0a * inv_rms * w[lane];
        float n1a = x1a * inv_rms * w[lane + 64u];
        float ca = table[table_base + lane];
        float sa = table[sin_offset + table_base + lane];
        row_out[lane] = n0a * ca - n1a * sa;
        row_out[lane + 64u] = n1a * ca + n0a * sa;

        float n0b = x0b * inv_rms * w[lane + 32u];
        float n1b = x1b * inv_rms * w[lane + 96u];
        float cb = table[table_base + lane + 32u];
        float sb = table[sin_offset + table_base + lane + 32u];
        row_out[lane + 32u] = n0b * cb - n1b * sb;
        row_out[lane + 96u] = n1b * cb + n0b * sb;
    }
}

// Params: [hidden, width]. Fused T=1 causal gated short-conv + shifted history write.
kernel void causal_conv_step(device float *out [[buffer(0)]],
                             device float *next_history [[buffer(1)]],
                             device const float *projection [[buffer(2)]],
                             device const float *weights [[buffer(3)]],
                             device const float *history [[buffer(4)]],
                             constant Params &p [[buffer(8)]],
                             uint col [[thread_position_in_grid]]) {
    uint hidden = p.v[0];
    uint width = p.v[1];
    if (col >= hidden) return;

    float b_cur = projection[col];
    float c_cur = projection[hidden + col];
    float x_cur = projection[2u * hidden + col];
    float cur_gated = b_cur * x_cur;

    float sum = 0.0f;
    for (uint tap = 0; tap + 1u < width; tap++) {
        float h = history[tap * hidden + col];
        sum += h * weights[col * width + tap];
        if (tap > 0u) {
            next_history[(tap - 1u) * hidden + col] = h;
        }
    }
    sum += cur_gated * weights[col * width + (width - 1u)];
    if (width > 1u) {
        next_history[(width - 2u) * hidden + col] = cur_gated;
    }
    out[col] = sum * c_cur;
}
