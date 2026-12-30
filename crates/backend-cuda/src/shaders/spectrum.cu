// Keep the shared plan and a single frame local to a block. Both transforms
// reduce in double so cancellation and large finite magnitudes survive summation.
__device__ __forceinline__ bool centered_plan(
    float* table, const float* plan, unsigned size, bool invalid
) {
    for (unsigned i = threadIdx.x; i < 3 * size; i += blockDim.x) {
        float value = plan[i];
        table[i] = value;
        invalid |= !cuda_isfinite(value);
    }
    return !__syncthreads_or(invalid);
}

// One block owns all bins of one reflected, windowed frame.
extern "C" __global__ void centered_spectrum(
    float* out, const float* input, const float* plan, Params p
) {
    extern __shared__ float table[];
    const unsigned samples = p.v[0], size = p.v[1], hop = p.v[2];
    const unsigned half_size = size / 2, bins = half_size + 1;
    const auto center = row_offset(blockIdx.x, hop);
    bool invalid = false;
    // With a wide hop the final window can end before the final input sample.
    if (blockIdx.x + 1 == gridDim.x) {
        for (auto i = center + half_size + threadIdx.x; i < samples; i += blockDim.x)
            invalid |= !cuda_isfinite(input[i]);
    }
    const bool valid = centered_plan(table, plan, size, invalid);
    float* frame = table + 3 * size;
    for (unsigned n = threadIdx.x; n < size; n += blockDim.x) {
        const auto padded = center + n;
        auto i = padded < half_size ? half_size - padded : padded - half_size;
        if (i >= samples) i = 2ULL * samples - 2 - i;
        frame[n] = input[i] * table[3 * n];
    }
    __syncthreads();
    out += row_offset(blockIdx.x, 2 * bins);
    for (unsigned k = threadIdx.x; k < bins; k += blockDim.x) {
        double real = 0.0, imag = 0.0;
        unsigned root = 0;
        for (unsigned n = 0; n < size; ++n) {
            const double x = frame[n];
            real += x * table[3 * root + 1];
            imag -= x * table[3 * root + 2];
            root += k;
            if (root >= size) root -= size;
        }
        if (k == 0 || k == half_size) imag = 0.0;
        out[k] = valid ? static_cast<float>(real) : cuda_nan();
        out[bins + k] = valid ? static_cast<float>(imag) : cuda_nan();
    }
}

// Each block owns a disjoint output interval. Convert each overlapping frame's
// polar bins once per block and gather in time order, without global atomics.
extern "C" __global__ void centered_waveform(
    float* out, const float* input, const float* plan, Params p
) {
    extern __shared__ float table[];
    const unsigned frames = p.v[0], size = p.v[1], hop = p.v[2];
    const float limit = __uint_as_float(p.v[3]);
    const float saturation = logf(limit);
    const unsigned half_size = size / 2, bins = half_size + 1;
    const auto samples = row_offset(frames - 1, hop);
    const auto start = row_offset(blockIdx.x, blockDim.x);
    const auto i = start + threadIdx.x;
    if (!centered_plan(table, plan, size, false)) {
        if (i < samples) out[i] = cuda_nan();
        return;
    }
    float* real = table + 3 * size;
    float* imag = real + bins;
    const auto first = start < half_size ? 0 : (start - half_size) / hop + 1;
    const auto last = (start + blockDim.x - 1 + half_size) / hop;
    double sum = 0.0, norm = 0.0;
    for (auto f = first; f <= last && f < frames; ++f) {
        const float* row = input + f * (2 * bins);
        for (unsigned k = threadIdx.x; k < bins; k += blockDim.x) {
            const float log_mag = row[k], angle = row[bins + k];
            // fminf alone would hide a NaN. Invalid phases poison even the
            // real-only endpoints. Saturate extreme finite logits before exp.
            float mag = cuda_nan();
            if (cuda_isfinite(log_mag) && cuda_isfinite(angle))
                mag = log_mag > saturation ? limit : fminf(expf(log_mag), limit);
            const float phase = sinf(angle);
            real[k] = mag * cosf(phase);
            imag[k] = mag * sinf(phase);
        }
        __syncthreads();
        const auto offset = i + half_size - f * hop;
        if (i < samples && offset < size) {
            const unsigned n = static_cast<unsigned>(offset);
            double value = static_cast<double>(real[0]) * table[1];
            unsigned root = n;
            for (unsigned k = 1; k < half_size; ++k) {
                value += 2.0 * (static_cast<double>(real[k]) * table[3 * root + 1]
                              - static_cast<double>(imag[k]) * table[3 * root + 2]);
                root += n;
                if (root >= size) root -= size;
            }
            value += static_cast<double>(real[half_size]) * table[3 * root + 1];
            const double window = table[3 * n];
            sum += (value / size) * window;
            norm += window * window;
        }
        __syncthreads();
    }
    if (i < samples) out[i] = norm > 0.0 ? static_cast<float>(sum / norm) : cuda_nan();
}
