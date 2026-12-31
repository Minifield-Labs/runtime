// One warp per filter. Share its scale across all time steps. Keep each sum
// in storage order: cancellation can change the subsequent threshold decision.
extern "C" __global__ void precise_normalized_elu(
    double* out, const void* input, const float* direction, const float* bias,
    const float* gain, Params p
) {
    const unsigned rows = p.v[0], channels = p.v[1], outputs = p.v[2];
    const unsigned count = p.v[3], kernel = p.v[4], o = blockIdx.x;
    const bool wide = p.v[5] != 0;
    const auto stride = temporal_param(p, 3), dilation = temporal_param(p, 4);
    const auto repeat = temporal_param(p, 5), left = temporal_param(p, 6);
    const auto columns = row_offset(kernel, channels);
    direction += o * columns;
    double scale = 0.0;
    if (threadIdx.x == 0) {
        double squares = 0.0;
        for (unsigned long long j = 0; j < columns; ++j) {
            double v = direction[j];
            squares += v * v;
        }
        scale = squares > 0.0 && isfinite(squares) ? gain[o] / sqrt(squares) : cuda_nan();
    }
    scale = __shfl_sync(~0u, scale, 0);
    for (unsigned long long u = threadIdx.x; u < count; u += blockDim.x) {
        double dot = 0.0;
        for (unsigned k = 0; k < kernel; ++k) {
            const auto pos = u * stride + k * dilation;
            if (pos < left) continue;
            const auto row = (pos - left) / repeat;
            if (row >= rows) break;
            const auto offset = row * channels;
            const float* tap = direction + row_offset(k, channels);
            for (unsigned c = 0; c < channels; ++c) {
                double x = wide ? static_cast<const double*>(input)[offset + c]
                                : static_cast<const float*>(input)[offset + c];
                dot += x * (tap[c] * scale);
            }
        }
        double x = dot + bias[o];
        // Invalid norms also poison wholly padded windows. Do not saturate -inf.
        out[u * outputs + o] = !isfinite(scale) || !isfinite(x) ? cuda_nan()
                              : x >= 0.0 ? x : expm1(x);
    }
}

extern "C" __global__ void precise_absolute(
    float* out, const double* input, const float* weight, const float* bias, Params p
) {
    const unsigned rows = p.v[0], channels = p.v[1], outputs = p.v[2];
    const auto i = row_offset(blockIdx.x, blockDim.x) + threadIdx.x;
    if (i >= row_offset(rows, outputs)) return;
    const auto o = i % outputs;
    input += (i / outputs) * channels;
    weight += o * channels;
    double dot = 0.0;
    for (unsigned c = 0; c < channels; ++c) dot += input[c] * weight[c];
    out[i] = static_cast<float>(fabs(dot + bias[o]));
}

// One ordered scan per partial. Broadcast each frame's sine across the warp
// for the strided, independently indexed noise samples, including on wrap.
extern "C" __global__ void harmonic_source(
    float* out, double* next, const float* pitch, const float* noise,
    const double* prior, Params p
) {
    const unsigned frames = p.v[0], partials = p.v[1], table = p.v[2], h = blockIdx.x;
    const auto start = temporal_param(p, 2);
    const unsigned rate = p.v[6], hop = p.v[7];
    const float threshold = __uint_as_float(p.v[8]), amplitude = __uint_as_float(p.v[9]);
    const float voiced_noise = __uint_as_float(p.v[10]);
    const float unvoiced_noise = amplitude / __uint_as_float(p.v[11]);
    double base = 0.0, sum = 0.0, phase = 0.0;
    if (threadIdx.x == 0 && p.v[3]) {
        base = prior[h];
        if (!(base >= 0.0 && base < 1.0)) base = cuda_nan();
    }
    for (unsigned f = 0; f < frames; ++f) {
        float hz = pitch[f];
        bool voiced = hz > threshold;
        float sine = 0.0f;
        if (threadIdx.x == 0) {
            float cycles = (hz * static_cast<float>(h + 1)) / static_cast<float>(rate);
            sum += hz >= 0.0f ? cycles - floorf(cycles) : cuda_nan();
            double total = base + static_cast<double>(hop) * sum;
            phase = total - floor(total);
            sine = static_cast<float>(sin(6.28318530717958647692 * phase));
        }
        sine = __shfl_sync(~0u, sine, 0);
        float signal = sine * amplitude * static_cast<float>(voiced);
        float gain = voiced ? voiced_noise : unvoiced_noise;
        for (unsigned long long j = threadIdx.x; j < hop; j += blockDim.x) {
            const auto t = row_offset(f, hop) + j;
            const auto row = (start + t) % table;
            float sample = signal + gain * noise[row * partials + h];
            out[t * partials + h] = cuda_isfinite(sample) ? sample : cuda_nan();
        }
    }
    if (threadIdx.x == 0) next[h] = phase;
}
