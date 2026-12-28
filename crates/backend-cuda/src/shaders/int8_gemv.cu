// One aligned warp per 128 contiguous activations. Removing the sign bit
// orders magnitudes as unsigned integers, with infinities and every NaN above
// all finite values. The same warp vote detects poison and computes absmax.
extern "C" __global__ void int8_quantize(
    unsigned* codes, float* scales, const float4* input, const float4* up, Params p
) {
    const unsigned lane = threadIdx.x;
    const unsigned long long pack = 32ull * blockIdx.x + lane;
    float4 x = input[pack];
    if (p.v[0]) {
        float4 u = up[pack];
        x = make_float4(silu_fn(x.x)*u.x, silu_fn(x.y)*u.y,
                        silu_fn(x.z)*u.z, silu_fn(x.w)*u.w);
    }
    unsigned peak = max(max(__float_as_uint(x.x) & 0x7fffffffu, __float_as_uint(x.y) & 0x7fffffffu),
                        max(__float_as_uint(x.z) & 0x7fffffffu, __float_as_uint(x.w) & 0x7fffffffu));
#if __CUDA_ARCH__ >= 800
    peak = __reduce_max_sync(0xffffffffu, peak);
#else
    #pragma unroll
    for (int bit = 16; bit; bit >>= 1)
        peak = max(peak, __shfl_xor_sync(0xffffffffu, peak, bit));
#endif
    if (peak >= 0x7f800000u) {
        codes[pack] = 0;
        if (lane == 0) scales[blockIdx.x] = cuda_nan();
        return;
    }
    const float scale = peak == 0 ? 1.f : fmaxf(__uint_as_float(peak) / 127.f, __int_as_float(1));
    if (lane == 0) scales[blockIdx.x] = scale;
    const float values[4] = {x.x, x.y, x.z, x.w};
    unsigned packed = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int q = __float2int_rn(values[j] / scale);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        packed |= (unsigned(q) & 255u) << (8*j);
    }
    codes[pack] = packed;
}

// Eight lanes each consume 16 signed bytes. Every lane participates in every
// shuffle, including the zero-padded lanes in the last group tile.
__device__ __forceinline__ int int8_group_dot(int4 w, int4 x) {
    int dot = 0;
#if __CUDA_ARCH__ >= 610
    dot = __dp4a(w.x, x.x, dot);
    dot = __dp4a(w.y, x.y, dot);
    dot = __dp4a(w.z, x.z, dot);
    dot = __dp4a(w.w, x.w, dot);
#else
    const int weights[4] = {w.x, w.y, w.z, w.w};
    const int values[4] = {x.x, x.y, x.z, x.w};
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            dot += int((signed char)(weights[i] >> (8*j))) * int((signed char)(values[i] >> (8*j)));
#endif
    // An exact sum is bounded by 128 * 127 * 127. Only subgroup leaders
    // carry the result into the cross-group reduction below.
    #pragma unroll
    for (int bit = 4; bit; bit >>= 1)
        dot += __shfl_down_sync(0xffffffffu, dot, bit, 8);
    return dot;
}

__device__ __forceinline__ float int8_sum_groups(float x) {
    x += __shfl_down_sync(0xffffffffu, x, 16);
    return x + __shfl_down_sync(0xffffffffu, x, 8);
}

// One output column per warp: the four subgroups evaluate different K groups
// in parallel. Keep the weights in registers across all submitted token rows.
template<bool Pair, int Tokens>
__device__ __forceinline__ void int8_gemv_tile(
    float* a, float* b, const int4* x, const float* sx,
    const int4* wa, const float* sa, const int4* wb, const float* sb, Params p
) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned long long row = blockIdx.x * 4ull + (threadIdx.x >> 5);
    const unsigned n = p.v[1], groups = p.v[2] / 128;
    if (row >= n) return;
    float left[Tokens] = {}, right[Tokens] = {};
    #pragma unroll 2
    for (unsigned base = 0; base < groups; base += 4) {
        const unsigned group = base + (lane >> 3);
        const bool live = group < groups;
        const unsigned long long w = row * groups + group;
        const unsigned long long offset = w * 8 + (lane & 7);
        const int4 zero = make_int4(0, 0, 0, 0);
        const int4 first = live ? wa[offset] : zero;
        const float scale_a = live ? sa[w] : 0.f;
        const int4 second = Pair && live ? wb[offset] : zero;
        const float scale_b = Pair && live ? sb[w] : 0.f;
        #pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            const unsigned long long input = (unsigned long long)t * groups + group;
            const int4 values = live ? x[input * 8 + (lane & 7)] : zero;
            const float scale = live ? sx[input] : 0.f;
            left[t] += float(int8_group_dot(first, values)) * (scale * scale_a);
            if (Pair)
                right[t] += float(int8_group_dot(second, values)) * (scale * scale_b);
        }
    }
    #pragma unroll
    for (int t = 0; t < Tokens; ++t) {
        const float l = int8_sum_groups(left[t]);
        const float r = Pair ? int8_sum_groups(right[t]) : 0.f;
        if (lane == 0) {
            const unsigned long long dst = (unsigned long long)t * n + row;
            if (Pair && p.v[5]) a[dst] = silu_fn(l) * r;
            else {
                a[dst] = l;
                if (Pair) b[dst] = r;
            }
        }
    }
}

template<bool Pair>
__device__ __forceinline__ void int8_gemv_body(
    float* a, float* b, const int4* x, const float* sx,
    const int4* wa, const float* sa, const int4* wb, const float* sb, Params p
) {
    // Verification uses decode arithmetic across all rows, including a short final tile.
    const unsigned first = 4u * blockIdx.y;
    const unsigned long long offset = (unsigned long long)first * p.v[1];
    const unsigned long long group = (unsigned long long)first * (p.v[2] / 128u);
    a += offset;
    if (Pair) b += offset;
    x += group * 8;
    sx += group;
    switch (p.v[0] - first) {
        case 1: return int8_gemv_tile<Pair,1>(a,b,x,sx,wa,sa,wb,sb,p);
        case 2: return int8_gemv_tile<Pair,2>(a,b,x,sx,wa,sa,wb,sb,p);
        case 3: return int8_gemv_tile<Pair,3>(a,b,x,sx,wa,sa,wb,sb,p);
        default: return int8_gemv_tile<Pair,4>(a,b,x,sx,wa,sa,wb,sb,p);
    }
}

extern "C" __global__ void int8_linear_dp4a(
    float* a, const int4* x, const float* sx, const int4* wa, const float* sa, Params p
) {
    int8_gemv_body<false>(a, nullptr, x, sx, wa, sa, nullptr, nullptr, p);
}

extern "C" __global__ void int8_pair_dp4a(
    float* a, float* b, const int4* x, const float* sx,
    const int4* wa, const float* sa, const int4* wb, const float* sb, Params p
) {
    int8_gemv_body<true>(a, b, x, sx, wa, sa, wb, sb, p);
}
