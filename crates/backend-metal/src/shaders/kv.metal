#ifndef DISABLE_PAGED_KV
// One SIMD group owns a 64-lane group of BOTH streams. A descriptor carries
// the layer base in bytes; each layer page is Kc, Ks, Vc, Vs.
struct KvPage { device char *data; };
struct KvDescriptor {
    uint dim, heads, capacity, layer_base;
    uint start, input_offset, rows, binding;
};

inline float kv_scale(ushort bits) {
    // Preserve half subnormals even on devices that flush half arithmetic.
    return bits < 1024 ? float(bits) * 0x1p-24f : float(as_type<half>(bits));
}

inline void kv_quantize(device char *codes, device ushort *scales, uint group,
                        device const float *src, uint lane) {
    float2 x = float2(src[lane], src[lane + 32]);
    float peak = simd_max(all(isfinite(x)) ? max(abs(x.x), abs(x.y)) : INFINITY);
    float unit = peak / 127.0f;
    ushort bits;
    if (unit >= 65520.0f) bits = 0x7e00; // Non-finite or overflow at the half rounding boundary.
    else if (unit < 0x1p-14f) bits = ushort(rint(unit * 0x1p24f));
    else bits = as_type<ushort>(half(unit));
    if (lane == 0) scales[group] = bits;
    float scale = kv_scale(bits);
    float2 q = bits && bits < 0x7c00 ? clamp(round(x / scale), -127.0f, 127.0f) : float2(0);
    codes[group * 64 + lane] = char(q.x);
    codes[group * 64 + lane + 32] = char(q.y);
}

inline void kv_append_group(device const float *keys, device const float *values,
                            device const KvPage *pool, constant KvDescriptor &d, uint2 id, uint lane) {
    uint groups = d.dim / 64;
    uint head = id.x / groups;
    uint pos = (d.start + id.y) % d.capacity;
    uint group = (head * 64 + pos % 64) * groups + id.x % groups;
    uint source = (d.input_offset + id.y) * (d.heads * d.dim) + id.x * 64;
    uint width = d.heads * d.dim;
    device char *k = pool[pos / 64].data + d.layer_base;
    device char *v = k + width * 66;
    kv_quantize(k, (device ushort *)(k + width * 64), group, keys + source, lane);
    kv_quantize(v, (device ushort *)(v + width * 64), group, values + source, lane);
}

kernel void kv_append_int8(device const float *keys [[buffer(0)]],
                            device const float *values [[buffer(1)]],
                            device const KvPage *pool [[buffer(2)]],
                            constant KvDescriptor &d [[buffer(8)]],
                            uint2 id [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    kv_append_group(keys, values, pool, d, id, lane);
}

// Bind one immutable address directory per slot, not one buffer per page.
kernel void kv_append_int8_indirect(device const float *keys [[buffer(0)]],
                                     device const float *values [[buffer(1)]],
                                     device const KvPage *b0 [[buffer(2)]], device const KvPage *b1 [[buffer(3)]],
                                     device const KvPage *b2 [[buffer(4)]], device const KvPage *b3 [[buffer(5)]],
                                     device const KvPage *b4 [[buffer(6)]], device const KvPage *b5 [[buffer(7)]],
                                     device const KvPage *b6 [[buffer(8)]], device const KvPage *b7 [[buffer(9)]],
                                     constant KvDescriptor *table [[buffer(10)]],
                                     uint3 id [[threadgroup_position_in_grid]],
                                     uint lane [[thread_index_in_simdgroup]]) {
    constant KvDescriptor &d = table[id.z];
    if (id.y >= d.rows) return;
    device const KvPage *pools[8] = {b0,b1,b2,b3,b4,b5,b6,b7};
    kv_append_group(keys, values, pools[d.binding], d, id.xy, lane);
}

// Branch-only copy: scale rows can be two bytes, so don't round the range
// outwards to a float or blit alignment boundary.
kernel void kv_copy_range(device const KvPage *to [[buffer(0)]], device const KvPage *from [[buffer(1)]],
                          constant Params &p [[buffer(8)]], uint3 id [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint dim = p.v[0], width = dim * p.v[1], groups = dim / 64;
    uint pos = (p.v[4] + id.y) % p.v[2];
    device char *dst = to[pos / 64].data;
    device const char *src = from[pos / 64].data;
    uint base = id.z * p.v[3];
    uint group = ((id.x / groups) * 64 + pos % 64) * groups + id.x % groups;
    for (uint stream = 0; stream < 2; ++stream) {
        uint offset = base + stream * width * 66;
        uint code = offset + group * 64 + lane;
        dst[code] = src[code];
        dst[code + 32] = src[code + 32];
        if (lane == 0) {
            uint scale = offset + width * 64 + group * 2;
            dst[scale] = src[scale];
            dst[scale + 1] = src[scale + 1];
        }
    }
}

// One SIMD group per query head, token and 256-column output stripe. Very
// wide heads recompute the dot per stripe to keep register storage bounded.
kernel void attention_flash_int8(device float *out [[buffer(0)]],
                                 device const float *query [[buffer(1)]],
                                 device const KvPage *pool [[buffer(2)]],
                                 constant Params &p [[buffer(8)]],
                                 uint3 id [[threadgroup_position_in_grid]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    uint dim = p.v[0], kv_heads = p.v[1], capacity = p.v[2];
    uint row = p.v[6] - 1 - id.y, heads = p.v[8], window = p.v[9];
    uint end = p.v[4] + row + 1;
    uint first = window && end > window ? end - window : 0;
    uint head = id.x / (heads / kv_heads);
    uint width = kv_heads * dim;
    uint stripe = id.z * 256;
    uint count = min(256u, dim - stripe) / 32;
    device const float *q = query + ((p.v[5] + row) * heads + id.x) * dim;
    device float *result = out + ((p.v[7] + row) * heads + id.x) * dim + stripe;
    float acc[8] = {};
    float m = -INFINITY, norm = 0.0f, factor = rsqrt(float(dim));
    for (uint t = first; t < end; ++t) {
        uint pos = t % capacity;
        uint offset = (head * 64 + pos % 64) * dim;
        device const char *k = pool[pos / 64].data + p.v[3];
        device const char *v = k + width * 66;
        device const ushort *ks = (device const ushort *)(k + width * 64) + offset / 64;
        device const ushort *vs = (device const ushort *)(v + width * 64) + offset / 64;
        float partial = 0.0f;
        for (uint col = 0; col < dim; col += 64) {
            float scale = kv_scale(ks[col / 64]);
            uint i = col + lane;
            partial += q[i] * (float(k[offset + i]) * scale);
            partial += q[i+32] * (float(k[offset + i+32]) * scale);
        }
        float score = simd_sum(partial) * factor;
        // A negative overflow after a finite score would otherwise get zero
        // weight and silently produce a plausible finite row.
        if (!isfinite(score)) {
            for (uint j = 0; j < count; ++j) result[j * 32 + lane] = NAN;
            return;
        }
        float next = max(m, score);
        float adjust = exp(m - next), weight = exp(score - next);
        norm = norm * adjust + weight;
        m = next;
        for (uint j = 0; j < count; ++j) {
            uint i = stripe + j * 32 + lane;
            float value = float(v[offset + i]) * kv_scale(vs[i / 64]);
            acc[j] = acc[j] * adjust + weight * value;
        }
    }
    for (uint j = 0; j < count; ++j) result[j * 32 + lane] = acc[j] / norm;
}
#endif
