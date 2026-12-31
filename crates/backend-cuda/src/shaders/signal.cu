// Pointwise params: element count, channel count, optional scalar bits.
extern "C" __global__ void signal_leaky_relu(float* out, const float* in, Params p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.v[0]) return;
    float x = in[i];
    out[i] = x < 0.0f ? x * __uint_as_float(p.v[2]) : x;
}

extern "C" __global__ void signal_mish(float* out, const float* in, Params p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.v[0]) return;
    float x = in[i];
    float softplus = fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
    out[i] = x * tanhf(softplus);
}

extern "C" __global__ void signal_tanh(float* out, const float* in, Params p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.v[0]) out[i] = tanhf(in[i]);
}

extern "C" __global__ void signal_gelu_tanh(float* out, const float* in, Params p) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.v[0]) return;
    float x = in[i];
    float t = 0.7978845608028654f * (x + 0.044715f * (x * x * x));
    out[i] = 0.5f * x * (1.0f + tanhf(t));
}

extern "C" __global__ void signal_snake(
    float* out, const float* in, const float* alpha, Params p
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.v[0]) return;
    float x = in[i], a = alpha[i % p.v[1]];
    float s = sinf(a * x);
    out[i] = x + (s * s) / (a + __uint_as_float(p.v[2]));
}

extern "C" __global__ void modulate_residual_rows(
    float* out, const float* in, const float* skip, const float* gate, Params p
) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < p.v[0]) out[i] = skip[i] + gate[i % p.v[1]] * in[i];
}

// Each lane owns a column. Copy its suffix while reducing the entire input.
extern "C" __global__ void prefix_min_rows(float* out, const float* in, Params p) {
    unsigned c = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned rows = p.v[0], width = p.v[1], prefix = p.v[2];
    if (c >= width) return;
    float minimum = in[c];
    bool invalid = !cuda_isfinite(minimum);
    for (unsigned row = 1; row < rows; ++row) {
        unsigned i = row * width + c;
        float x = in[i];
        invalid |= !cuda_isfinite(x);
        if (x < minimum) minimum = x;
        if (row >= prefix) out[i] = x;
    }
    if (invalid) minimum = cuda_nan();
    for (unsigned row = 0; row < prefix; ++row) out[row * width + c] = minimum;
}

// One warp per row. Use wide induction variables so the last stride can't wrap.
// NaNs skipped by fmaxf still poison the subsequent sums over the same row.
__device__ __forceinline__ float signal_peak(const float* x, unsigned width, unsigned lane) {
    float peak = 0.0f;
    for (unsigned long long c = lane; c < width; c += 32) peak = fmaxf(peak, fabsf(x[c]));
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
    return peak;
}

// Reduction params: row count, channel count, epsilon bits.
extern "C" __global__ void normalize_rows(float* out, const float* in, Params p) {
    unsigned row = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (row >= p.v[0]) return;
    unsigned width = p.v[1], lane = threadIdx.x % 32u;
    in += row * width;
    out += row * width;
    float peak = signal_peak(in, width, lane);
    float divisor = peak == 0.0f ? 1.0f : peak;
    float sum = 0.0f;
    for (unsigned long long c = lane; c < width; c += 32) {
        float x = in[c] / divisor;
        sum += x * x;
    }
    float norm = sqrtf(warp_sum(sum));
    float epsilon = __uint_as_float(p.v[2]);
    bool clamped = norm < epsilon / divisor;
    for (unsigned long long c = lane; c < width; c += 32) {
        out[c] = clamped ? in[c] / epsilon : (in[c] / divisor) / norm;
    }
}

extern "C" __global__ void modulate_normalize_rows(
    float* out, const float* in, const float* shift, const float* scale, Params p
) {
    unsigned row = blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u;
    if (row >= p.v[0]) return;
    unsigned width = p.v[1], lane = threadIdx.x % 32u;
    in += row * width;
    out += row * width;
    // Keep the sum of squared deviations in range even for 2^32 channels.
    // Subtract an anchor before averaging to preserve small row differences.
    float factor = signal_peak(in, width, lane) > 0x1p45f ? 0x1p-88f : 1.0f;
    float anchor = in[0] * factor;
    float sum = 0.0f;
    for (unsigned long long c = lane; c < width; c += 32) sum += in[c] * factor - anchor;
    float mean = warp_sum(sum) / width;
    float squares = 0.0f;
    for (unsigned long long c = lane; c < width; c += 32) {
        float x = (in[c] * factor - anchor) - mean;
        squares += x * x;
    }
    float epsilon = (__uint_as_float(p.v[2]) * factor) * factor;
    float denom = sqrtf(warp_sum(squares) / width + epsilon);
    for (unsigned long long c = lane; c < width; c += 32) {
        float x = (in[c] * factor - anchor) - mean;
        float normalized = denom == 0.0f ? 0.0f : x / denom;
        out[c] = normalized * (1.0f + scale[c]) + shift[c];
    }
}
