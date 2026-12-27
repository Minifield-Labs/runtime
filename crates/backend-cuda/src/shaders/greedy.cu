// One immutable binding for all per-launch inputs. The control copy precedes
// the graph on the same stream; all other parameters describe fixed extents.
struct GreedyControl {
    unsigned int position;
    unsigned int kv_len;
    unsigned int token;
};

extern "C" __global__ void greedy_gather(
    float* out, const float* in, const GreedyControl* step, Params p
) {
    // The validated vocabulary fits in the exact integer range of float.
    float id = static_cast<float>(step->token);
    gather_impl(out, in, &id, p);
}

extern "C" __global__ void greedy_packed_gather(
    float* out, const unsigned char* codes, const float* scales,
    const GreedyControl* step, Params p
) {
    float id = static_cast<float>(step->token);
    packed_gather_impl(out, codes, scales, &id, p);
}

// Shift both table planes by the same row. The sine plane still starts
// capacity * (head_dim / 2) elements after the selected cosine row.
extern "C" __global__ void greedy_rotary(
    float* out, const float* in, const float* table, const GreedyControl* step, Params p
) {
    if (step->position >= p.v[3]) return;
    table += step->position * (p.v[2] / 2u);
    rotary_impl(out, in, table, p.v[3], p);
}

extern "C" __global__ void greedy_qk_norm_rope(
    float* query_out, float* key_out, const float* query, const float* key,
    const float* q_weight, const float* k_weight, const float* table,
    const GreedyControl* step, Params p
) {
    if (step->position >= p.v[5]) return;
    table += step->position * (p.v[3] / 2u);
    qk_norm_rope_impl(query_out, key_out, query, key, q_weight, k_weight, table, p.v[5], p);
}

extern "C" __global__ void greedy_qk_norm_rope_warp(
    float* query_out, float* key_out, const float* query, const float* key,
    const float* q_weight, const float* k_weight, const float* table,
    const GreedyControl* step, Params p
) {
    if (step->position >= p.v[5]) return;
    table += step->position * (p.v[3] / 2u);
    qk_norm_rope_warp_impl(query_out, key_out, query, key, q_weight, k_weight, table, p.v[5], p);
}

__device__ __forceinline__ unsigned int greedy_offset(const GreedyControl* step, unsigned int window) {
    return window && step->kv_len >= window ? window - 1u : step->kv_len;
}

// [kv_width, physical_rows, window]. A saturated window uses the executor's
// compacted working pair; at window one its sole row is always overwritten.
extern "C" __global__ void kv_append(
    float* key_cache, float* value_cache, const float* key, const float* value,
    const GreedyControl* step, Params p
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int offset = greedy_offset(step, p.v[2]);
    if (col >= p.v[0] || offset >= p.v[1]) return;
    unsigned int index = offset * p.v[0] + col;
    key_cache[index] = key[col];
    value_cache[index] = value[col];
}

// In the nonsplit forms p[4] is the fixed physical stride, not the
// visible length. The shared causal bounds helper reads the live offset.
extern "C" __global__ void greedy_attention(
    float* out, const float* query, const float* key, const float* value,
    float* scores, const GreedyControl* step, Params p
) {
    p.v[5] = greedy_offset(step, p.v[7]);
    if (p.v[5] >= p.v[4]) return;
    attention_impl(out, query, key, value, scores, nullptr, p);
}

extern "C" __global__ void greedy_attention_flash_warp(
    float* out, const float* query, const float* key, const float* value,
    const GreedyControl* step, Params p
) {
    p.v[5] = greedy_offset(step, p.v[7]);
    if (p.v[5] >= p.v[4]) return;
    attention_flash_warp_impl(out, query, key, value, nullptr, p);
}

extern "C" __global__ void greedy_attention_flash_splitk(
    float* partials, const float* query, const float* key, const float* value,
    const GreedyControl* step, Params p
) {
    unsigned int offset = greedy_offset(step, p.v[7]);
    if (offset >= p.v[4]) return;
    // Compact histories start at zero, including on a saturated window.
    p.v[3] = offset;
    p.v[4] = 0u;
    attention_flash_splitk_impl(partials, query, key, value, p);
}
