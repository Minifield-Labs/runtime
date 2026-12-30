// Avoid overflowing exp(-x) when a negative gate is still representable.
__device__ __forceinline__ float delta_sigmoid(float x) {
    float e = expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) / (1.0f + e);
}

// Each buffer fits a 32-bit element index, but the virtual concatenation may not.
__device__ __forceinline__ float causal_sample(
    const float* prior, const float* raw, unsigned history, unsigned long long index
) {
    return index < history ? prior[index] : raw[index - history];
}

// Params: raw elements, history elements, channels, taps per channel.
extern "C" __global__ void causal_depthwise_silu(
    float* out, const float* raw, const float* taps, const float* prior, Params p
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.v[0]) return;
    unsigned channels = p.v[2], width = p.v[3];
    unsigned base = (i % channels) * width;
    float sum = 0.0f;
    for (unsigned j = 0; j < width; ++j) {
        unsigned long long index = i + static_cast<unsigned long long>(j) * channels;
        sum += taps[base + j] * causal_sample(prior, raw, p.v[1], index);
    }
    out[i] = sum * delta_sigmoid(sum);
}

extern "C" __global__ void causal_filter_history(
    float* next, const float* raw, const float* prior, Params p
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.v[1]) return;
    next[i] = causal_sample(prior, raw, p.v[1], static_cast<unsigned long long>(p.v[0]) + i);
}

// One warp owns a tile of value columns for the entire sequence. All lanes,
// including the tail, participate in Q/K normalization for every row.
extern "C" __global__ void gated_delta(
    float* out, float* next, const float* filtered, const float* step,
    const float* mix, const float* log_rate, const float* step_bias,
    const float* prior, Params p
) {
    unsigned rows = p.v[0], channels = p.v[1];
    unsigned key_heads = p.v[2], keys = p.v[3], heads = p.v[4], values = p.v[5];
    float epsilon = __uint_as_float(p.v[6]);
    unsigned tiles = p.v[7], head = blockIdx.x / tiles;
    unsigned column = (blockIdx.x % tiles) * 32u + threadIdx.x;
    unsigned key_head = head / (heads / key_heads);
    float root = sqrtf(static_cast<float>(keys));
    float rate = expf(log_rate[head]);
    const float* memory = prior;
    for (unsigned t = 0; t < rows; ++t) {
        const float* row = filtered + t * channels;
        const float* q = row + key_head * keys;
        const float* k = q + key_heads * keys;
        float qq = 0.0f, kk = 0.0f;
        for (unsigned long long j = threadIdx.x; j < keys; j += 32u) {
            qq += q[j] * q[j];
            kk += k[j] * k[j];
        }
        qq = warp_sum(qq) + epsilon;
        kk = warp_sum(kk) + epsilon;
        if (column >= values) continue;
        float inv_q = rsqrtf(qq), inv_k = rsqrtf(kk);
        unsigned gate = t * heads + head;
        float x = step[gate] + step_bias[head];
        float softplus = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
        float exponent = -rate * softplus;
        float beta = delta_sigmoid(mix[gate]);
        // Don't let normalization, sigmoid or exp turn a failed row into finite state.
        bool valid = cuda_isfinite(qq) && cuda_isfinite(kk) && cuda_isfinite(x)
                  && cuda_isfinite(log_rate[head]) && cuda_isfinite(exponent)
                  && cuda_isfinite(mix[gate]);
        float decay = valid ? expf(exponent) : cuda_nan();
        unsigned base = head * keys * values + column;
        float prediction = 0.0f;
        for (unsigned j = 0; j < keys; ++j) {
            float decayed = __fmul_rn(decay, memory[base + j * values]);
            prediction += (k[j] * inv_k) * decayed;
        }
        float v = row[2u * key_heads * keys + head * values + column];
        float correction = beta * (v - prediction);
        float result = 0.0f;
        for (unsigned j = 0; j < keys; ++j) {
            unsigned index = base + j * values;
            float decayed = __fmul_rn(decay, memory[index]);
            float updated = decayed + (k[j] * inv_k) * correction;
            next[index] = updated;
            result += (q[j] * inv_q / root) * updated;
        }
        out[gate * values + column] = result;
        memory = next;
    }
}
