// Packed KV: page tables point at the first layer in each 64-row page.
// All byte products use 64-bit arithmetic; the launch bounds the warp index.
using KvAddress = unsigned long long;

struct KvRow {
    signed char* keys;
    unsigned short* key_scales;
    signed char* values;
    unsigned short* value_scales;
};

__device__ __forceinline__ KvRow kv_row(
    const KvAddress* table, unsigned capacity, unsigned layer, unsigned position,
    unsigned head, unsigned heads, unsigned dim
) {
    unsigned row = position < capacity ? position : position % capacity;
    KvAddress codes = KvAddress(heads) * 64 * dim;
    KvAddress stride = codes + codes / 32;
    KvAddress offset = (KvAddress(head) * 64 + (row & 63u)) * dim;
    KvAddress base = table[row >> 6] + 2 * stride * layer;
    return {
        reinterpret_cast<signed char*>(base + offset),
        reinterpret_cast<unsigned short*>(base + codes + offset / 32),
        reinterpret_cast<signed char*>(base + stride + offset),
        reinterpret_cast<unsigned short*>(base + stride + codes + offset / 32)
    };
}

// Header-free NVRTC conversion. Preserve subnormals and round the scale
// exactly once, before dividing the inputs by its stored representation.
__device__ __forceinline__ float kv_widen(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ signed char kv_code(float x, float scale) {
    if (!(scale > 0.0f)) return 0;
    float q = roundf(__fdiv_rn(x, scale));
    return static_cast<signed char>(fminf(127.0f, fmaxf(-127.0f, q)));
}

__device__ __forceinline__ void kv_pack_group(
    const float* input, signed char* codes, unsigned short* scales, unsigned lane
) {
    float a = input[lane], b = input[lane + 32];
    bool invalid = __any_sync(0xffffffffu, !cuda_isfinite(a) || !cuda_isfinite(b));
    float peak = fmaxf(fabsf(a), fabsf(b));
    #pragma unroll
    for (int delta = 16; delta; delta >>= 1)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, delta));
    float raw = __fdiv_rn(peak, 127.0f);
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(raw));
    if (invalid || bits >= 0x7c00u) bits = 0x7e00u;
    if (lane == 0) *scales = bits;
    float scale = kv_widen(bits);
    codes[lane] = kv_code(a, scale);
    codes[lane + 32] = kv_code(b, scale);
}

__device__ __forceinline__ void kv_append_group(
    const float* keys, const float* values, const KvAddress* table,
    unsigned heads, unsigned dim, unsigned capacity, unsigned layer,
    unsigned start, unsigned input, unsigned token, unsigned group
) {
    unsigned lane = threadIdx.x & 31u;
    unsigned per_head = dim / 64;
    KvRow dst = kv_row(table, capacity, layer, start + token, group / per_head, heads, dim);
    KvAddress src = KvAddress(input + token) * heads * dim + KvAddress(group) * 64;
    unsigned g = group % per_head;
    kv_pack_group(keys + src, dst.keys + 64 * g, dst.key_scales + g, lane);
    kv_pack_group(values + src, dst.values + 64 * g, dst.value_scales + g, lane);
}

extern "C" __global__ void kv_append_int8(
    const float* keys, const float* values, const KvAddress* table, Params p
) {
    unsigned warp = blockIdx.x * 4 + threadIdx.x / 32;
    if (warp >= p.v[0]) return;
    unsigned groups = p.v[1] * (p.v[2] / 64);
    kv_append_group(keys, values, table, p.v[1], p.v[2], p.v[3], p.v[4], p.v[5], p.v[6],
                    warp / groups, warp % groups);
}

extern "C" __global__ void greedy_kv_append_int8(
    const float* keys, const float* values, const KvAddress* table,
    const unsigned* control, Params p
) {
    unsigned warp = blockIdx.x * 4 + threadIdx.x / 32;
    if (warp >= p.v[0]) return;
    kv_append_group(keys, values, table, p.v[1], p.v[2], p.v[3], p.v[4], control[0], 0, 0, warp);
}

extern "C" __global__ void kv_append_int8_indirect(
    const float* keys, const float* values, const unsigned* records, Params p
) {
    unsigned warp = blockIdx.x * 4 + threadIdx.x / 32;
    if (warp >= p.v[0]) return;
    unsigned groups = p.v[1] * (p.v[2] / 64);
    unsigned row = warp / groups;
    unsigned lo = 0, hi = p.v[3];
    while (hi - lo > 1) {
        unsigned mid = lo + (hi - lo) / 2;
        if (records[KvAddress(mid) * 7] <= row) lo = mid;
        else hi = mid;
    }
    const unsigned* rec = records + KvAddress(lo) * 7;
    const KvAddress* table = reinterpret_cast<const KvAddress*>((KvAddress(rec[2]) << 32) | rec[1]);
    kv_append_group(keys, values, table, p.v[1], p.v[2], rec[3], rec[4], rec[5], rec[6],
                    row - rec[0], warp % groups);
}

// One warp owns one query head. Common widths hold Q and the entire online
// accumulator in registers. Arbitrary aligned widths use the destination row
// as the accumulator, without allocating scores or expanding packed history.
template <int K>
__device__ __forceinline__ void kv_attention(
    float* output, const float* query, const KvAddress* table, Params p, unsigned warp
) {
    unsigned lane = threadIdx.x & 31u;
    unsigned heads = p.v[6], kv_heads = p.v[1], dim = p.v[2];
    unsigned token = warp / heads, head = warp % heads;
    unsigned kv_head = head / (heads / kv_heads);
    unsigned end = p.v[5] + token + 1;
    unsigned window = p.v[7];
    unsigned start = window && end > window ? end - window : p.v[10];
    const float* q = query + (KvAddress(p.v[8]) * heads + warp) * dim;
    float* out = output + (KvAddress(p.v[9]) * heads + warp) * dim;
    float q_reg[K ? K : 1], acc[K ? K : 1];
    unsigned n = K ? K : dim / 32;
    for (unsigned i = 0; i < n; ++i) {
        unsigned c = lane + i * 32;
        if constexpr (K != 0) {
            q_reg[i] = q[c];
            acc[i] = 0.0f;
        } else out[c] = 0.0f;
    }
    float scale = rsqrtf(static_cast<float>(dim));
    float highest = cuda_neg_inf(), normalizer = 0.0f;
    #pragma unroll 1
    for (unsigned pos = start; pos < end; ++pos) {
        KvRow row = kv_row(table, p.v[3], p.v[4], pos, kv_head, kv_heads, dim);
        float partial = 0.0f;
        for (unsigned i = 0; i < n; ++i) {
            unsigned c = lane + i * 32;
            float key = float(row.keys[c]) * kv_widen(row.key_scales[i / 2]);
            partial += (K ? q_reg[i] : q[c]) * key;
        }
        float score = warp_sum(partial) * scale;
        float next = fmaxf(highest, score);
        float keep = expf(highest - next);
        float weight = cuda_isfinite(score) ? expf(score - next) : cuda_nan();
        normalizer = normalizer * keep + weight;
        highest = next;
        for (unsigned i = 0; i < n; ++i) {
            unsigned c = lane + i * 32;
            float value = float(row.values[c]) * kv_widen(row.value_scales[i / 2]);
            if constexpr (K != 0) acc[i] = acc[i] * keep + weight * value;
            else out[c] = out[c] * keep + weight * value;
        }
    }
    for (unsigned i = 0; i < n; ++i) {
        unsigned c = lane + i * 32;
        out[c] = (K ? acc[i] : out[c]) / normalizer;
    }
}

__device__ __forceinline__ void kv_attention_dispatch(
    float* output, const float* query, const KvAddress* table, Params p, unsigned warp
) {
    switch (p.v[2]) {
        case 64: kv_attention<2>(output, query, table, p, warp); break;
        case 128: kv_attention<4>(output, query, table, p, warp); break;
        default: kv_attention<0>(output, query, table, p, warp); break;
    }
}

extern "C" __global__ void attention_flash_int8(
    float* output, const float* query, const KvAddress* table, Params p
) {
    unsigned warp = blockIdx.x * 4 + threadIdx.x / 32;
    if (warp >= p.v[0]) return;
    kv_attention_dispatch(output, query, table, p, warp);
}

extern "C" __global__ void greedy_attention_flash_int8(
    float* output, const float* query, const KvAddress* table, const unsigned* control, Params p
) {
    unsigned warp = blockIdx.x * 4 + threadIdx.x / 32;
    if (warp >= p.v[0]) return;
    p.v[5] = control[0];
    kv_attention_dispatch(output, query, table, p, warp);
}
