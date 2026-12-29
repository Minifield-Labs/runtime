// Zero-shared-memory warp-32 GQA FlashAttention (D=32/64/96/128/160) and Split-K
// FlashDecoding for single-token decode and batched verification.
// Supports causal, sliding-window, and bidirectional segmented attention.

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

template <int K>
struct LaneVec {
    float x[K];

    __device__ __forceinline__ static LaneVec zero() {
        LaneVec v;
        #pragma unroll
        for (int i = 0; i < K; i++) v.x[i] = 0.0f;
        return v;
    }

    __device__ __forceinline__ static LaneVec fill(float val) {
        LaneVec v;
        #pragma unroll
        for (int i = 0; i < K; i++) v.x[i] = val;
        return v;
    }

    __device__ __forceinline__ static LaneVec load(const float* base, unsigned int lane) {
        LaneVec v;
        #pragma unroll
        for (int i = 0; i < K; i++) {
            v.x[i] = base[lane + static_cast<unsigned int>(i) * 32u];
        }
        return v;
    }

    __device__ __forceinline__ void store(float* base, unsigned int lane) const {
        #pragma unroll
        for (int i = 0; i < K; i++) {
            base[lane + static_cast<unsigned int>(i) * 32u] = x[i];
        }
    }

    __device__ __forceinline__ float dot(const LaneVec& o) const {
        float s = 0.0f;
        #pragma unroll
        for (int i = 0; i < K; i++) s += x[i] * o.x[i];
        return s;
    }

    __device__ __forceinline__ void scale_inplace(float alpha) {
        #pragma unroll
        for (int i = 0; i < K; i++) x[i] *= alpha;
    }

    __device__ __forceinline__ void add_scaled(float w, const LaneVec& v) {
        #pragma unroll
        for (int i = 0; i < K; i++) x[i] += w * v.x[i];
    }

    __device__ __forceinline__ void scale_add(float alpha, float w, const LaneVec& v) {
        #pragma unroll
        for (int i = 0; i < K; i++) x[i] = x[i] * alpha + w * v.x[i];
    }
};

template <int K>
__device__ __forceinline__ void attn_flash_run(
    float* out_row,
    const float* q_ptr,
    const float* key,
    const float* value,
    const unsigned int* segments,
    unsigned int token,
    unsigned int kv_head,
    unsigned int kv_heads,
    unsigned int start,
    unsigned int visible_tokens,
    bool bidirectional,
    unsigned int lane
) {
    constexpr unsigned int DIM = static_cast<unsigned int>(K) * 32u;
    if (bidirectional && segments[token] == 0u) {
        LaneVec<K>::zero().store(out_row, lane);
        return;
    }

    LaneVec<K> q_vec = LaneVec<K>::load(q_ptr, lane);
    float scale = rsqrtf(static_cast<float>(DIM));
    unsigned int kv_stride = kv_heads * DIM;
    const float* k_base = key + kv_head * DIM;
    const float* v_base = value + kv_head * DIM;

    float neg_inf = cuda_neg_inf();
    float m = neg_inf;
    float l = 0.0f;
    LaneVec<K> acc = LaneVec<K>::zero();
    unsigned int src = start;

    if (!bidirectional) {
        for (; visible_tokens - src >= 4u; src += 4u) {
            float s0 = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 0u) * kv_stride, lane))) * scale;
            float s1 = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 1u) * kv_stride, lane))) * scale;
            float s2 = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 2u) * kv_stride, lane))) * scale;
            float s3 = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 3u) * kv_stride, lane))) * scale;

            float mn = fmaxf(m, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
            float alpha = (m == neg_inf) ? 0.0f : expf(m - mn);
            float w0 = expf(s0 - mn);
            float w1 = expf(s1 - mn);
            float w2 = expf(s2 - mn);
            float w3 = expf(s3 - mn);

            acc.scale_inplace(alpha);
            acc.add_scaled(w0, LaneVec<K>::load(v_base + (src + 0u) * kv_stride, lane));
            acc.add_scaled(w1, LaneVec<K>::load(v_base + (src + 1u) * kv_stride, lane));
            acc.add_scaled(w2, LaneVec<K>::load(v_base + (src + 2u) * kv_stride, lane));
            acc.add_scaled(w3, LaneVec<K>::load(v_base + (src + 3u) * kv_stride, lane));
            l = l * alpha + (w0 + w1) + (w2 + w3);
            m = mn;
        }
        for (; src < visible_tokens; src++) {
            float s = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + src * kv_stride, lane))) * scale;
            float mn = fmaxf(m, s);
            float alpha = (m == neg_inf) ? 0.0f : expf(m - mn);
            float w = expf(s - mn);
            acc.scale_add(alpha, w, LaneVec<K>::load(v_base + src * kv_stride, lane));
            l = l * alpha + w;
            m = mn;
        }
    } else {
        unsigned int q_seg = segments[token];
        for (; visible_tokens - src >= 4u; src += 4u) {
            bool m0 = segments[src + 0u] == q_seg;
            bool m1 = segments[src + 1u] == q_seg;
            bool m2 = segments[src + 2u] == q_seg;
            bool m3 = segments[src + 3u] == q_seg;
            if (!(m0 || m1 || m2 || m3)) continue;

            float s0 = m0 ? warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 0u) * kv_stride, lane))) * scale : neg_inf;
            float s1 = m1 ? warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 1u) * kv_stride, lane))) * scale : neg_inf;
            float s2 = m2 ? warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 2u) * kv_stride, lane))) * scale : neg_inf;
            float s3 = m3 ? warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 3u) * kv_stride, lane))) * scale : neg_inf;

            float mn = fmaxf(m, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
            float alpha = (m == neg_inf) ? 0.0f : expf(m - mn);
            float w0 = m0 ? expf(s0 - mn) : 0.0f;
            float w1 = m1 ? expf(s1 - mn) : 0.0f;
            float w2 = m2 ? expf(s2 - mn) : 0.0f;
            float w3 = m3 ? expf(s3 - mn) : 0.0f;

            acc.scale_inplace(alpha);
            if (m0) acc.add_scaled(w0, LaneVec<K>::load(v_base + (src + 0u) * kv_stride, lane));
            if (m1) acc.add_scaled(w1, LaneVec<K>::load(v_base + (src + 1u) * kv_stride, lane));
            if (m2) acc.add_scaled(w2, LaneVec<K>::load(v_base + (src + 2u) * kv_stride, lane));
            if (m3) acc.add_scaled(w3, LaneVec<K>::load(v_base + (src + 3u) * kv_stride, lane));
            l = l * alpha + (w0 + w1) + (w2 + w3);
            m = mn;
        }
        for (; src < visible_tokens; src++) {
            if (segments[src] != q_seg) continue;
            float s = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + src * kv_stride, lane))) * scale;
            float mn = fmaxf(m, s);
            float alpha = (m == neg_inf) ? 0.0f : expf(m - mn);
            float w = expf(s - mn);
            acc.scale_add(alpha, w, LaneVec<K>::load(v_base + src * kv_stride, lane));
            l = l * alpha + w;
            m = mn;
        }
    }

    if (l > 0.0f && cuda_isfinite(m)) {
        acc.scale_inplace(1.0f / l);
        acc.store(out_row, lane);
    } else {
        LaneVec<K>::fill(cuda_nan()).store(out_row, lane);
    }
}

// Params: [query_tokens,query_heads,head_dimension,kv_heads,key_tokens,cache_offset,bidirectional,window_size].
// Grid: (kv_heads, query_tokens, 1), Block: (group_size * 32, 1, 1).
__device__ __forceinline__ void attention_flash_warp_impl(
    float* out,
    const float* query,
    const float* key,
    const float* value,
    const unsigned int* segments,
    Params p
) {
    unsigned int tokens = p.v[0];
    unsigned int heads = p.v[1];
    unsigned int dimension = p.v[2];
    unsigned int kv_heads = p.v[3];
    bool bidirectional = p.v[6] == 1u;

    // Schedule heaviest causal query tokens first to eliminate tail imbalance.
    unsigned int token = (!bidirectional && tokens > 1u) ? (tokens - 1u - blockIdx.y) : blockIdx.y;
    unsigned int kv_head = blockIdx.x;
    unsigned int group_size = heads / kv_heads;
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int head = kv_head * group_size + warp_id;
    unsigned int q_row = token * heads + head;
    AttentionBounds bounds = attention_bounds(token, p);

    float* out_row = out + q_row * dimension;
    const float* q_ptr = query + q_row * dimension;

    if (dimension == 32u) {
        attn_flash_run<1>(out_row, q_ptr, key, value, segments, token, kv_head, kv_heads, bounds.start, bounds.end, bidirectional, lane);
    } else if (dimension == 64u) {
        attn_flash_run<2>(out_row, q_ptr, key, value, segments, token, kv_head, kv_heads, bounds.start, bounds.end, bidirectional, lane);
    } else if (dimension == 96u) {
        attn_flash_run<3>(out_row, q_ptr, key, value, segments, token, kv_head, kv_heads, bounds.start, bounds.end, bidirectional, lane);
    } else if (dimension == 128u) {
        attn_flash_run<4>(out_row, q_ptr, key, value, segments, token, kv_head, kv_heads, bounds.start, bounds.end, bidirectional, lane);
    } else {
        attn_flash_run<5>(out_row, q_ptr, key, value, segments, token, kv_head, kv_heads, bounds.start, bounds.end, bidirectional, lane);
    }
}

extern "C" __global__ void attention_flash_warp(
    float* out,
    const float* query,
    const float* key,
    const float* value,
    const unsigned int* segments,
    Params p
) {
    attention_flash_warp_impl(out, query, key, value, segments, p);
}

template <int K>
__device__ __forceinline__ void attn_splitk_run(
    float* partial_slot,
    const float* q_ptr,
    const float* key,
    const float* value,
    unsigned int kv_head,
    unsigned int kv_heads,
    unsigned int s_start,
    unsigned int s_end,
    unsigned int lane
) {
    constexpr unsigned int DIM = static_cast<unsigned int>(K) * 32u;
    LaneVec<K> q_vec = LaneVec<K>::load(q_ptr, lane);
    float scale = rsqrtf(static_cast<float>(DIM));
    unsigned int kv_stride = kv_heads * DIM;
    const float* k_base = key + kv_head * DIM;
    const float* v_base = value + kv_head * DIM;

    float neg_inf = cuda_neg_inf();
    float m = neg_inf;
    float l = 0.0f;
    LaneVec<K> acc = LaneVec<K>::zero();
    unsigned int src = s_start;

    for (; src + 3u < s_end; src += 4u) {
        float s0 = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 0u) * kv_stride, lane))) * scale;
        float s1 = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 1u) * kv_stride, lane))) * scale;
        float s2 = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 2u) * kv_stride, lane))) * scale;
        float s3 = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + (src + 3u) * kv_stride, lane))) * scale;

        float mn = fmaxf(m, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = (m == neg_inf) ? 0.0f : expf(m - mn);
        float w0 = expf(s0 - mn);
        float w1 = expf(s1 - mn);
        float w2 = expf(s2 - mn);
        float w3 = expf(s3 - mn);

        acc.scale_inplace(alpha);
        acc.add_scaled(w0, LaneVec<K>::load(v_base + (src + 0u) * kv_stride, lane));
        acc.add_scaled(w1, LaneVec<K>::load(v_base + (src + 1u) * kv_stride, lane));
        acc.add_scaled(w2, LaneVec<K>::load(v_base + (src + 2u) * kv_stride, lane));
        acc.add_scaled(w3, LaneVec<K>::load(v_base + (src + 3u) * kv_stride, lane));
        l = l * alpha + (w0 + w1) + (w2 + w3);
        m = mn;
    }
    for (; src < s_end; src++) {
        float s = warp_sum(q_vec.dot(LaneVec<K>::load(k_base + src * kv_stride, lane))) * scale;
        float mn = fmaxf(m, s);
        float alpha = (m == neg_inf) ? 0.0f : expf(m - mn);
        float w = expf(s - mn);
        acc.scale_add(alpha, w, LaneVec<K>::load(v_base + src * kv_stride, lane));
        l = l * alpha + w;
        m = mn;
    }

    acc.store(partial_slot, lane);
    if (lane == 0u) {
        partial_slot[DIM] = m;
        partial_slot[DIM + 1u] = l;
    }
}

// Params: [query_heads,head_dimension,kv_heads,cache_offset,window,splits,first_query].
// Grid: (kv_heads, splits, long_queries), Block: (group_size * 32, 1, 1).
__device__ __forceinline__ void attention_flash_splitk_impl(
    float* partials,
    const float* query,
    const float* key,
    const float* value,
    Params p
) {
    unsigned int heads = p.v[0];
    unsigned int dimension = p.v[1];
    unsigned int kv_heads = p.v[2];
    unsigned int row = blockIdx.z;
    unsigned int token = p.v[6] + row;
    unsigned int visible_tokens = p.v[3] + token + 1u;
    unsigned int window = p.v[4];
    unsigned int start = window && visible_tokens > window ? visible_tokens - window : 0u;
    unsigned int splits = p.v[5];

    unsigned int kv_head = blockIdx.x;
    unsigned int split = blockIdx.y;
    unsigned int group_size = heads / kv_heads;
    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane = threadIdx.x & 31u;
    unsigned int head = kv_head * group_size + warp_id;

    unsigned int len = visible_tokens - start;
    unsigned int chunk = (len + splits - 1u) / splits;
    unsigned int s_start = start + split * chunk;
    unsigned int s_end = s_start + chunk;
    if (s_start > visible_tokens) s_start = visible_tokens;
    if (s_end > visible_tokens) s_end = visible_tokens;

    unsigned int slot_stride = dimension + 2u;
    float* partial_slot = partials + ((row * splits + split) * heads + head) * slot_stride;
    const float* q_ptr = query + (token * heads + head) * dimension;

    if (dimension == 32u) {
        attn_splitk_run<1>(partial_slot, q_ptr, key, value, kv_head, kv_heads, s_start, s_end, lane);
    } else if (dimension == 64u) {
        attn_splitk_run<2>(partial_slot, q_ptr, key, value, kv_head, kv_heads, s_start, s_end, lane);
    } else if (dimension == 96u) {
        attn_splitk_run<3>(partial_slot, q_ptr, key, value, kv_head, kv_heads, s_start, s_end, lane);
    } else if (dimension == 128u) {
        attn_splitk_run<4>(partial_slot, q_ptr, key, value, kv_head, kv_heads, s_start, s_end, lane);
    } else {
        attn_splitk_run<5>(partial_slot, q_ptr, key, value, kv_head, kv_heads, s_start, s_end, lane);
    }
}

extern "C" __global__ void attention_flash_splitk(
    float* partials,
    const float* query,
    const float* key,
    const float* value,
    Params p
) {
    attention_flash_splitk_impl(partials, query, key, value, p);
}

template <int K>
__device__ __forceinline__ void attn_reduce_run(
    float* out_row,
    const float* partials,
    unsigned int head,
    unsigned int heads,
    unsigned int splits,
    unsigned int lane
) {
    constexpr unsigned int DIM = static_cast<unsigned int>(K) * 32u;
    unsigned int slot_stride = DIM + 2u;
    float neg_inf = cuda_neg_inf();

    float global_m = neg_inf;
    for (unsigned int s = 0u; s < splits; s++) {
        const float* slot = partials + (s * heads + head) * slot_stride;
        float m_s = slot[DIM];
        float l_s = slot[DIM + 1u];
        if (l_s > 0.0f) {
            global_m = fmaxf(global_m, m_s);
        }
    }

    float total_l = 0.0f;
    LaneVec<K> total_acc = LaneVec<K>::zero();
    for (unsigned int s = 0u; s < splits; s++) {
        const float* slot = partials + (s * heads + head) * slot_stride;
        float m_s = slot[DIM];
        float l_s = slot[DIM + 1u];
        if (l_s > 0.0f && cuda_isfinite(m_s)) {
            float w = expf(m_s - global_m);
            total_l += l_s * w;
            total_acc.add_scaled(w, LaneVec<K>::load(slot, lane));
        }
    }

    if (total_l > 0.0f && cuda_isfinite(global_m)) {
        total_acc.scale_inplace(1.0f / total_l);
        total_acc.store(out_row, lane);
    } else {
        LaneVec<K>::fill(cuda_nan()).store(out_row, lane);
    }
}

// Same parameters as attention_flash_splitk. Partials start at local row zero;
// the destination uses the original query row, after any short warp queries.
// Grid: (query_heads, long_queries, 1), Block: (32, 1, 1).
extern "C" __global__ void attention_flash_reduce(
    float* out,
    const float* partials,
    Params p
) {
    unsigned int heads = p.v[0];
    unsigned int dimension = p.v[1];
    unsigned int splits = p.v[5];
    unsigned int row = blockIdx.y;
    unsigned int token = p.v[6] + row;
    unsigned int head = blockIdx.x;
    unsigned int lane = threadIdx.x & 31u;
    partials += row * splits * heads * (dimension + 2u);
    float* out_row = out + (token * heads + head) * dimension;

    if (dimension == 32u) {
        attn_reduce_run<1>(out_row, partials, head, heads, splits, lane);
    } else if (dimension == 64u) {
        attn_reduce_run<2>(out_row, partials, head, heads, splits, lane);
    } else if (dimension == 96u) {
        attn_reduce_run<3>(out_row, partials, head, heads, splits, lane);
    } else if (dimension == 128u) {
        attn_reduce_run<4>(out_row, partials, head, heads, splits, lane);
    } else {
        attn_reduce_run<5>(out_row, partials, head, heads, splits, lane);
    }
}
