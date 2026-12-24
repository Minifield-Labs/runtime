// Zero-barrier GQA flash attention with online softmax and 4x K/V unrolling.
// One threadgroup owns one (kv_head, query_token) pair across G = H_q / H_kv
// SIMD groups (32 lanes per query head), sharing K/V rows in L1 with zero
// threadgroup memory, zero barriers, and no global scores scratch buffer.

inline float attn_vec_dot(float a, float b) { return a * b; }
inline float attn_vec_dot(float2 a, float2 b) { return a.x * b.x + a.y * b.y; }
inline float attn_vec_dot(float4 a, float4 b) {
    return (a.x * b.x + a.y * b.y) + (a.z * b.z + a.w * b.w);
}

template <typename Vec>
inline void attn_flash_run(device float *out_row,
                           device const float *q_ptr,
                           device const float *key,
                           device const float *value,
                           device const uint *segments,
                           uint token,
                           uint kv_head,
                           uint kv_heads,
                           uint start,
                           uint visible_tokens,
                           uint dimension,
                           bool bidirectional,
                           uint lane) {
    device Vec *out_vec = (device Vec *)out_row;
    if (bidirectional && segments[token] == 0) {
        out_vec[lane] = Vec(0.0f);
        return;
    }

    Vec q_vec = ((device const Vec *)q_ptr)[lane];
    float scale = rsqrt(float(dimension));
    uint kv_stride = kv_heads * 32;
    device const Vec *k_base = ((device const Vec *)key) + kv_head * 32;
    device const Vec *v_base = ((device const Vec *)value) + kv_head * 32;

    float m = -INFINITY;
    float l = 0.0f;
    Vec acc = Vec(0.0f);
    uint src = start;

    if (!bidirectional) {
        for (; src + 3 < visible_tokens; src += 4) {
            float s0 = simd_sum(attn_vec_dot(q_vec, k_base[(src + 0) * kv_stride + lane])) * scale;
            float s1 = simd_sum(attn_vec_dot(q_vec, k_base[(src + 1) * kv_stride + lane])) * scale;
            float s2 = simd_sum(attn_vec_dot(q_vec, k_base[(src + 2) * kv_stride + lane])) * scale;
            float s3 = simd_sum(attn_vec_dot(q_vec, k_base[(src + 3) * kv_stride + lane])) * scale;

            float mn = max(m, max(max(s0, s1), max(s2, s3)));
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
            float w0 = exp(s0 - mn);
            float w1 = exp(s1 - mn);
            float w2 = exp(s2 - mn);
            float w3 = exp(s3 - mn);

            acc = acc * alpha
                + w0 * v_base[(src + 0) * kv_stride + lane]
                + w1 * v_base[(src + 1) * kv_stride + lane]
                + w2 * v_base[(src + 2) * kv_stride + lane]
                + w3 * v_base[(src + 3) * kv_stride + lane];
            l = l * alpha + (w0 + w1) + (w2 + w3);
            m = mn;
        }
        for (; src < visible_tokens; src++) {
            float s = simd_sum(attn_vec_dot(q_vec, k_base[src * kv_stride + lane])) * scale;
            float mn = max(m, s);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
            float w = exp(s - mn);
            acc = acc * alpha + w * v_base[src * kv_stride + lane];
            l = l * alpha + w;
            m = mn;
        }
    } else {
        uint q_seg = segments[token];
        for (; src + 3 < visible_tokens; src += 4) {
            bool m0 = segments[src + 0] == q_seg;
            bool m1 = segments[src + 1] == q_seg;
            bool m2 = segments[src + 2] == q_seg;
            bool m3 = segments[src + 3] == q_seg;
            if (!(m0 || m1 || m2 || m3)) continue;

            float s0 = m0 ? simd_sum(attn_vec_dot(q_vec, k_base[(src + 0) * kv_stride + lane])) * scale : -INFINITY;
            float s1 = m1 ? simd_sum(attn_vec_dot(q_vec, k_base[(src + 1) * kv_stride + lane])) * scale : -INFINITY;
            float s2 = m2 ? simd_sum(attn_vec_dot(q_vec, k_base[(src + 2) * kv_stride + lane])) * scale : -INFINITY;
            float s3 = m3 ? simd_sum(attn_vec_dot(q_vec, k_base[(src + 3) * kv_stride + lane])) * scale : -INFINITY;

            float mn = max(m, max(max(s0, s1), max(s2, s3)));
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
            float w0 = m0 ? exp(s0 - mn) : 0.0f;
            float w1 = m1 ? exp(s1 - mn) : 0.0f;
            float w2 = m2 ? exp(s2 - mn) : 0.0f;
            float w3 = m3 ? exp(s3 - mn) : 0.0f;

            acc = acc * alpha;
            if (m0) acc += w0 * v_base[(src + 0) * kv_stride + lane];
            if (m1) acc += w1 * v_base[(src + 1) * kv_stride + lane];
            if (m2) acc += w2 * v_base[(src + 2) * kv_stride + lane];
            if (m3) acc += w3 * v_base[(src + 3) * kv_stride + lane];
            l = l * alpha + (w0 + w1) + (w2 + w3);
            m = mn;
        }
        for (; src < visible_tokens; src++) {
            if (segments[src] != q_seg) continue;
            float s = simd_sum(attn_vec_dot(q_vec, k_base[src * kv_stride + lane])) * scale;
            float mn = max(m, s);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
            float w = exp(s - mn);
            acc = acc * alpha + w * v_base[src * kv_stride + lane];
            l = l * alpha + w;
            m = mn;
        }
    }

    out_vec[lane] = (l > 0.0f && isfinite(m)) ? (acc / l) : Vec(NAN);
}

// Params: [query_tokens,query_heads,head_dimension,kv_heads,key_tokens,cache_offset,bidirectional,window_size].
// Grid: (kv_heads, query_tokens, 1), Threadgroup: (group_size * 32, 1, 1).
kernel void attention_flash_simd(device float *out [[buffer(0)]],
                                 device const float *query [[buffer(1)]],
                                 device const float *key [[buffer(2)]],
                                 device const float *value [[buffer(3)]],
                                 device const uint *segments [[buffer(4)]],
                                 constant Params &p [[buffer(8)]],
                                 uint3 group [[threadgroup_position_in_grid]],
                                 uint simd_id [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint tokens = p.v[0];
    uint heads = p.v[1];
    uint dimension = p.v[2];
    uint kv_heads = p.v[3];
    uint key_tokens = p.v[4];
    bool bidirectional = p.v[6] != 0;
    uint window = p.v[7];

    // Schedule heaviest causal query tokens first to eliminate tail imbalance.
    uint token = (!bidirectional && tokens > 1) ? (tokens - 1 - group.y) : group.y;
    uint kv_head = group.x;
    uint group_size = heads / kv_heads;
    uint head = kv_head * group_size + simd_id;
    uint q_row = token * heads + head;
    uint visible_tokens = bidirectional ? key_tokens : p.v[5] + token + 1;
    uint start = (!bidirectional && window > 0 && visible_tokens > window) ? (visible_tokens - window) : 0;

    device float *out_row = out + q_row * dimension;
    device const float *q_ptr = query + q_row * dimension;

    if (dimension == 32) {
        attn_flash_run<float>(out_row, q_ptr, key, value, segments,
                              token, kv_head, kv_heads, start, visible_tokens,
                              dimension, bidirectional, lane);
    } else if (dimension == 64) {
        attn_flash_run<float2>(out_row, q_ptr, key, value, segments,
                               token, kv_head, kv_heads, start, visible_tokens,
                               dimension, bidirectional, lane);
    } else {
        attn_flash_run<float4>(out_row, q_ptr, key, value, segments,
                               token, kv_head, kv_heads, start, visible_tokens,
                               dimension, bidirectional, lane);
    }
}
