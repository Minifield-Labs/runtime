// One warp per row. Keep just the last winning (probability, id) as an
// exclusive upper bound. Positive F32 probability bits sort as unsigned keys.
extern "C" __global__ void softmax_topk(
    float* ids, float* probs, float* fault, const float* logits, Params p
) {
    const unsigned experts = p.v[0], selected = p.v[1], lane = threadIdx.x;
    logits += row_offset(blockIdx.x, experts);
    ids += row_offset(blockIdx.x, selected);
    probs += row_offset(blockIdx.x, selected);

    unsigned key = 0, index = experts;
    for (unsigned i = lane; i < experts; i += 32u)
        argmax_merge(key, index, argmax_key(logits[i]), i);
    warp_argmax(key, index);
    // argmax_key puts every nonfinite value above all finite logits.
    float total = 0.0f;
    const float peak = logits[index];
    if (key != 0xffffffffu) {
        for (unsigned i = lane; i < experts; i += 32u)
            total += expf(logits[i] - peak);
        total = warp_sum(total);
    }

    float mass = 0.0f;
    unsigned cutoff = 0xffffffffu, last = 0;
    if (total > 0.0f && cuda_isfinite(total)) {
        for (unsigned rank = 0; rank < selected; ++rank) {
            key = 0;
            index = experts;
            for (unsigned i = lane; i < experts; i += 32u) {
                unsigned candidate = __float_as_uint(expf(logits[i] - peak) / total);
                if (candidate < cutoff || (candidate == cutoff && i > last))
                    argmax_merge(key, index, candidate, i);
            }
            warp_argmax(key, index);
            cutoff = key;
            last = index;
            mass += __uint_as_float(key);
        }
    }
    if (!(mass > 0.0f) || !cuda_isfinite(mass)) {
        if (lane == 0) atomicExch(fault, 1.0f);
        for (unsigned i = lane; i < selected; i += 32u) ids[i] = probs[i] = cuda_nan();
        return;
    }

    // Compact the winners in ascending expert order, preserving underflow ties.
    unsigned base = 0;
    for (unsigned start = 0; start < experts; start += 32u) {
        unsigned i = start + lane;
        float prob = i < experts ? expf(logits[i] - peak) / total : 0.0f;
        key = __float_as_uint(prob);
        bool keep = i < experts && (key > cutoff || (key == cutoff && i <= last));
        unsigned mask = __ballot_sync(0xffffffffu, keep);
        if (keep) {
            unsigned slot = base + __popc(mask & ((1u << lane) - 1u));
            ids[slot] = static_cast<float>(i);
            probs[slot] = prob / mass;
        }
        base += __popc(mask);
    }
}

// Params: [experts, input row divisor, input width, output width, tiles per route].
// Each of four warps computes a selected dot. Row products use wide addressing.
template <bool Packed>
__device__ __forceinline__ void indexed_dot(
    float* out, float* fault, const float* ids, const float* x,
    const float* dense, const unsigned char* codes, const float* scales, Params p
) {
    const unsigned width = p.v[2], columns = p.v[3], tiles = p.v[4];
    const unsigned route = blockIdx.x / tiles, lane = threadIdx.x & 31u;
    const unsigned col = (blockIdx.x % tiles) * 4u + threadIdx.x / 32u;
    if (col >= columns) return;
    out += row_offset(route, columns) + col;
    const float id = ids[route];
    if (!cuda_isfinite(id) || id < 0.0f || id >= static_cast<float>(p.v[0]) || truncf(id) != id) {
        if (lane == 0) {
            if (col == 0) atomicExch(fault, 1.0f);
            *out = cuda_nan();
        }
        return;
    }
    const unsigned row = static_cast<unsigned>(id) * columns + col;
    x += row_offset(route / p.v[1], width);
    float sum = 0.0f;
    if (Packed) {
        const unsigned groups = width / 128u, sub = lane & 7u;
        const float lut = lane < 16u ? NF4[lane] : 0.0f;
        for (unsigned base = 0; base < groups; base += 4u) {
            unsigned g = base + lane / 8u;
            bool valid = g < groups;
            float4 a, b, c, d;
            load_act16(x, x, false, g * 128u + sub * 16u, valid, a, b, c, d);
            sum += decode_16_row(codes, scales, row, g, sub, groups, width, 1u,
                                 valid, a, b, c, d, lut);
        }
    } else {
        dense += row_offset(row, width);
        for (unsigned long long j = lane; j < width; j += 32u) sum += x[j] * dense[j];
    }
    sum = warp_sum(sum);
    if (lane == 0) {
        if (!cuda_isfinite(sum)) atomicExch(fault, 1.0f);
        *out = sum;
    }
}

extern "C" __global__ void indexed_linear_dense(
    float* out, float* fault, const float* ids, const float* x, const float* weights, Params p
) {
    indexed_dot<false>(out, fault, ids, x, weights, nullptr, nullptr, p);
}

extern "C" __global__ void indexed_linear_nf4(
    float* out, float* fault, const float* ids, const float* x,
    const unsigned char* codes, const float* scales, Params p
) {
    indexed_dot<true>(out, fault, ids, x, nullptr, codes, scales, p);
}

extern "C" __global__ void weighted_rows(
    float* out, float* fault, const float* values, const float* probs, Params p
) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.v[0]) return;
    const unsigned selected = p.v[1], width = p.v[2];
    const unsigned first = (i / width) * selected;
    float sum = 0.0f;
    for (unsigned r = 0; r < selected; ++r)
        sum += probs[first + r] * values[row_offset(first + r, width) + i % width];
    if (!cuda_isfinite(sum)) atomicExch(fault, 1.0f);
    out[i] = sum;
}
