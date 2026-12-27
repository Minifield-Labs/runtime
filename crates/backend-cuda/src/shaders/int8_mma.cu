// Each 128-thread block computes [32,64]. A warp covers [16,32] as four
// adjacent m16n8 fragments. Weights [N,K] are column-major [K,N] for MMA.
#if __CUDA_ARCH__ >= 800
__device__ __forceinline__ void int8_mma_step(
    int (&d)[4], int a0, int a1, int a2, int a3, int b0, int b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Eight lanes transfer a contiguous 128-byte row. Pad the shared stride by
// one int4 so an eight-row fragment accesses all 32 banks in parallel.
template<int Rows>
__device__ __forceinline__ void int8_stage_tile(
    int (&tile)[Rows][36], const int4* src, unsigned long long first,
    unsigned limit, unsigned groups, unsigned group
) {
    const unsigned lane = threadIdx.x & 7;
    #pragma unroll
    for (int i = 0; i < Rows; i += 16) {
        const unsigned local = i + (threadIdx.x >> 3);
        const unsigned long long row = first + local;
        const unsigned long long index = (row * groups + group) * 8 + lane;
        reinterpret_cast<int4*>(tile[local])[lane] =
            row < limit ? src[index] : make_int4(0, 0, 0, 0);
    }
}

template<bool Pair>
__device__ __forceinline__ void int8_mma_body(
    float* out, float* other, const int4* x, const float* sx,
    const int4* wa, const float* sa, const int4* wb, const float* sb, Params p
) {
    __shared__ __align__(16) int activations[32][36];
    __shared__ __align__(16) int weights[64][36];
    __shared__ __align__(16) int paired[Pair ? 64 : 1][36];
    const unsigned tokens = p.v[0], columns = p.v[1], groups = p.v[2] / 128;
    const unsigned long long top = blockIdx.y * 32ull, left = blockIdx.x * 64ull;
    const unsigned warp = threadIdx.x >> 5;
    const unsigned g = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
    const unsigned m = (warp >> 1) * 16 + g, n = (warp & 1) * 32;
    float a[4][4] = {}, b[4][4] = {};
    #pragma unroll 1
    for (unsigned group = 0; group < groups; ++group) {
        // Don't overwrite shared data still used by a different warp.
        if (group) __syncthreads();
        int8_stage_tile(activations, x, top, tokens, groups, group);
        int8_stage_tile(weights, wa, left, columns, groups, group);
        if constexpr (Pair) int8_stage_tile(paired, wb, left, columns, groups, group);
        __syncthreads();

        // Keep all 128 signed products exact before multiplying either scale.
        int da[4][4] = {}, db[4][4] = {};
        #pragma unroll
        for (int k = 0; k < 32; k += 8) {
            const unsigned col = k + j;
            const int a0 = activations[m][col], a1 = activations[m+8][col];
            const int a2 = activations[m][col+4], a3 = activations[m+8][col+4];
            #pragma unroll
            for (int f = 0; f < 4; ++f) {
                const unsigned r = n + 8*f + g;
                int8_mma_step(da[f], a0, a1, a2, a3, weights[r][col], weights[r][col+4]);
                if constexpr (Pair)
                    int8_mma_step(db[f], a0, a1, a2, a3, paired[r][col], paired[r][col+4]);
            }
        }
        float input_scale[2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned long long t = top + m + 8*i;
            input_scale[i] = t < tokens ? sx[t * groups + group] : 0.f;
        }
        #pragma unroll
        for (int f = 0; f < 4; ++f) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned long long c = left + n + 8*f + 2*j + h;
                const unsigned long long s = c * groups + group;
                const float scale_a = c < columns ? sa[s] : 0.f;
                const float scale_b = Pair && c < columns ? sb[s] : 0.f;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int d = 2*i + h;
                    a[f][d] += float(da[f][d]) * (input_scale[i] * scale_a);
                    if constexpr (Pair)
                        b[f][d] += float(db[f][d]) * (input_scale[i] * scale_b);
                }
            }
        }
    }
    #pragma unroll
    for (int f = 0; f < 4; ++f) {
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            const unsigned long long t = top + m + 8*(d >> 1);
            const unsigned long long c = left + n + 8*f + 2*j + (d & 1);
            if (t < tokens && c < columns) {
                const unsigned long long dst = t * columns + c;
                if (Pair && p.v[5]) out[dst] = silu_fn(a[f][d]) * b[f][d];
                else {
                    out[dst] = a[f][d];
                    if constexpr (Pair) other[dst] = b[f][d];
                }
            }
        }
    }
}
#endif

extern "C" __global__ void int8_linear_mma(
    float* out, const int4* x, const float* sx, const int4* wa, const float* sa, Params p
) {
#if __CUDA_ARCH__ >= 800
    int8_mma_body<false>(out, nullptr, x, sx, wa, sa, nullptr, nullptr, p);
#else
    // The registry is uniform across devices. Unsupported execution must fail.
    asm volatile("trap;");
#endif
}

extern "C" __global__ void int8_pair_mma(
    float* out, float* other, const int4* x, const float* sx,
    const int4* wa, const float* sa, const int4* wb, const float* sb, Params p
) {
#if __CUDA_ARCH__ >= 800
    int8_mma_body<true>(out, other, x, sx, wa, sa, wb, sb, p);
#else
    asm volatile("trap;");
#endif
}
