// One block owns one query head. Stream tiles of 32 scores, keeping the
// running numerator in the destination so head width doesn't bound admission.
extern "C" __global__ void relative_attention(
    float* out, const float* query, const float* key, const float* value,
    const float* positions, const float* content_bias, const float* position_bias, Params p
) {
    unsigned rows = p.v[0], memory = p.v[1], heads = p.v[2], dim = p.v[3];
    unsigned width = heads * dim, row = blockIdx.x / heads;
    unsigned head = (blockIdx.x % heads) * dim;
    unsigned lane = threadIdx.x % 32u, warp = threadIdx.x / 32u;
    unsigned long long base = row_offset(row, width) + head;
    float scale = 1.0f / sqrtf(static_cast<float>(dim));
    // The relative shift is anchored at the end of the query block, not memory.
    positions += row_offset(rows - 1u - row, width);
    __shared__ float scores[32], rescale, denominator;
    float maximum = cuda_neg_inf(), total = 0.0f;
    for (unsigned first = 0; first < memory;) {
        unsigned count = min(32u, memory - first);
        for (unsigned j = warp; j < count; j += blockDim.x / 32u) {
            unsigned long long src = row_offset(first + j, width) + head;
            float content = 0.0f, position = 0.0f;
            for (unsigned long long d = lane; d < dim; d += 32u) {
                float q = query[base + d];
                content += (q + content_bias[head + d]) * key[src + d];
                position += (q + position_bias[head + d]) * positions[src + d];
            }
            float score = (warp_sum(content) + warp_sum(position)) * scale;
            // Don't let softmax suppress an overflowed negative score.
            if (lane == 0) scores[j] = cuda_isfinite(score) ? score : cuda_nan();
        }
        __syncthreads();
        if (warp == 0) {
            float score = lane < count ? scores[lane] : cuda_neg_inf();
            float next = fmaxf(maximum, score);
            for (unsigned step = 16; step; step >>= 1) {
                next = fmaxf(next, __shfl_xor_sync(0xffffffffu, next, step));
            }
            float alpha = expf(maximum - next);
            float weight = expf(score - next);
            maximum = next;
            total = total * alpha + warp_sum(weight);
            scores[lane] = weight;
            if (lane == 0) {
                rescale = alpha;
                denominator = total;
            }
        }
        __syncthreads();
        for (unsigned long long d = threadIdx.x; d < dim; d += blockDim.x) {
            float sum = first == 0 ? 0.0f : out[base + d] * rescale;
            for (unsigned j = 0; j < count; ++j) {
                sum += scores[j] * value[row_offset(first + j, width) + head + d];
            }
            out[base + d] = first + count == memory ? sum / denominator : sum;
        }
        __syncthreads();
        first += count;
    }
}
