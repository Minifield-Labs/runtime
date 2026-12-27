// K32 signed INT8 head. Params: T, V, K, half scales, mask, diagnostics,
// tiles, CTAs, workers, token stride, upper offset, queue offset (all words).
// Header: X[8], error coefficient, fallback, count, eligible, seed key/id, lo*.
using bp_word = unsigned int;
using bp_offset = unsigned long long;
using bp_byte = unsigned char;

__device__ __forceinline__ float bp_scale(const bp_byte* meta, bp_word row, bp_word g, Params p) {
    const bp_byte* scales = meta + 32u * p.v[1];
    bp_offset i = bp_offset(row) * (p.v[2] / 128u) + g;
    return p.v[3] ? f16_bits_to_f32(reinterpret_cast<const unsigned short*>(scales)[i])
                  : reinterpret_cast<const float*>(scales)[i];
}

__device__ __forceinline__ bool bp_allowed(const bp_word* mask, bp_word row, Params p) {
    return row < p.v[1] && (!p.v[4] || ((mask[row >> 5] >> (row & 31u)) & 1u));
}

__device__ __forceinline__ float bp_sum_up(float x) {
    #pragma unroll
    for (int d = 16; d; d >>= 1) x = __fadd_ru(x, __shfl_xor_sync(~0u, x, d));
    return x;
}

__device__ __forceinline__ float bp_square_add(float sum, float x) {
    return __fadd_ru(sum, __fmul_ru(x, x));
}

__device__ __forceinline__ float bp_difference(float a, float b) {
    return __fsub_ru(fmaxf(a, b), fminf(a, b));
}

// The screen rounds one exact integer dot per group by a power of two,
// multiplies by scale, then adds G terms. GEMV has a product, a four-level
// tree, a scale, ceil(G/4) adds and five shuffles. MMA has 256 products and
// their additions (hi + lo), restarted every group, then G scale/add pairs.
// PTX ISA, mma, "Precision and rounding for .f16 floating point operations":
// https://docs.nvidia.com/cuda/archive/12.1.1/parallel-thread-execution/index.html#warp-level-matrix-instructions-mma
// F16 products and accumulation with F32 C/D have at least single precision.
// Do not assume round-to-nearest, normalized intermediates, a particular
// tree, or preservation of half subnormals (charged in D below).
// Within a group let B be the sum of absolute products, increased by all
// preceding absolute errors. The largest magnitude at any node is <= B.
// Even when inputs are aligned to a common exponent e before cancellation,
// a single-precision grid there has spacing 2^(e-23) <= B*2^-23. Rounding
// in either direction or truncating loses at most one whole such spacing.
// Budget a product rounding and BOTH input alignments plus result rounding
// per add: 256*(1+2+1) losses, including each incoming accumulator. This
// covers a multi-input adder too (align each leaf, round once). Each loss
// multiplies B by at most 1+u. Thus the group error is bounded relative
// to the absolute product sum, not the possibly cancelled result. Scale
// each group's bound by |s|, sum, and allow another 2G scale/add losses.
// (1+u)^n-1 <= nu/(1-nu); K<=2^20 ensures nu<1. The screen's two-part
// integer result, when used, costs one more addition before exact binary
// scaling. Its error is relative to that sum (ordinary F32, not MMA).
__device__ __forceinline__ float bp_gamma(bp_word operations, float u) {
    float nu = __fmul_ru(__uint2float_ru(operations), u);
    return __fdiv_ru(nu, __fsub_rd(1.0f, nu));
}

extern "C" __global__ void bitplane_prep(bp_word* arena, const float* input, Params p) {
    bp_word t = blockIdx.x, k = p.v[2], groups = k / 128u;
    bp_word warp = threadIdx.x >> 5, lane = threadIdx.x & 31u;
    bp_word* state = arena + t * p.v[9];
    const float* x = input + bp_offset(t) * k;
    __shared__ float sums[4][8];
    __shared__ bp_word invalid[8];
    // Safe exponents also bound every unscaled sum, including cancellation:
    // K <= 2^20, |x| <= 2^30, |s| <= 2^40, |q| <= 127. The largest
    // scaled absolute sum is below 2^99, far from FP32 overflow.
    bool bad = k > (1u << 20);
    float xx = 0.0f, ee = 0.0f, dd = 0.0f, zz = 0.0f;
    for (bp_word i = lane; i < k / 8u; i += 32u) {
        float a = x[warp * (k / 8u) + i];
        xx = bp_square_add(xx, a);
    }
    for (bp_word g = warp; g < groups; g += 8u) {
        float a[4];
        float peak = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float v = x[g * 128u + 4u * lane + j];
            bool safe = cuda_isfinite(v) && (v == 0.0f || fabsf(v) >= 0x1p-50f)
                     && fabsf(v) <= (p.v[0] >= 8 ? 65504.0f : 0x1p30f);
            bad |= !safe;
            a[j] = safe ? v : 0.0f;
            peak = fmaxf(peak, fabsf(a[j]));
        }
        #pragma unroll
        for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(~0u, peak, d));
        // One exact power of two per 128 values. Clamp the rounded endpoint
        // before packing and measure the error of the actual clamped code.
        float step = peak == 0.0f ? 1.0f : __uint_as_float((__float_as_uint(peak) & 0x7f800000u) - (6u << 23));
        // When the matrix path needs just the first eight M lanes, spend
        // the otherwise idle lower half of the MMA on activation residuals.
        bool refine = p.v[0] == 8;
        bp_word packed = 0, correction = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q = max(-127, min(127, __float2int_rn(a[j] / step)));
            packed |= (bp_word(q) & 255u) << (8 * j);
            float y = float(q) * step;
            if (refine) {
                float unit = step * 0x1p-7f;
                int r = max(-127, min(127, __float2int_rn((a[j] - y) / unit)));
                correction |= (bp_word(r) & 255u) << (8 * j);
                y += float(r) * unit; // (128*q+r) fits in 15 signed bits.
            }
            ee = bp_square_add(ee, bp_difference(a[j], y));
            if (p.v[0] >= 8) {
                unsigned short hi, lo;
                split_fp22(a[j], hi, lo);
                float h = f16_bits_to_f32(hi), l = f16_bits_to_f32(lo);
                // Bound both endpoints of (x - hi) - lo, never round hi+lo.
                float delta = fmaxf(__fsub_ru(__fsub_ru(a[j], h), l), __fsub_ru(l, __fsub_rd(a[j], h)));
                if ((hi & 0x7c00u) == 0u) delta = __fadd_ru(delta, fabsf(h));
                if ((lo & 0x7c00u) == 0u) delta = __fadd_ru(delta, fabsf(l));
                dd = bp_square_add(dd, delta);
                zz = bp_square_add(zz, __fadd_ru(fabsf(h), fabsf(l)));
            }
        }
        bp_word* group = state + 16 + g * (refine ? 65 : 33);
        group[lane] = packed;
        if (!lane) group[32] = __float_as_uint(step);
        if (refine) group[33 + lane] = correction;
    }
    xx = bp_sum_up(xx); ee = bp_sum_up(ee); dd = bp_sum_up(dd); zz = bp_sum_up(zz);
    bp_word failed = __any_sync(~0u, bad);
    if (!lane) {
        state[warp] = __float_as_uint(__fsqrt_ru(xx));
        sums[0][warp] = xx; sums[1][warp] = ee; sums[2][warp] = dd; sums[3][warp] = zz;
        invalid[warp] = failed;
    }
    __syncthreads();
    if (!threadIdx.x) {
        float norm[4] = {};
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            bad |= invalid[j] != 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) norm[i] = __fadd_ru(norm[i], sums[i][j]);
        }
        float X = __fsqrt_ru(norm[0]), E = __fsqrt_ru(norm[1]), D = __fsqrt_ru(norm[2]);
        float Z = p.v[0] >= 8 ? __fsqrt_ru(norm[3]) : X;
        float screen = bp_gamma(2 * groups + 2, 0x1p-23f);
        float exact = p.v[0] >= 8 ? bp_gamma(2 * groups + 1024, 0x1p-23f)
                                  : bp_gamma(2 * groups + 16, 0x1p-23f);
        float coeff = __fadd_ru(__fadd_ru(E, D), __fadd_ru(__fmul_ru(screen, __fadd_ru(X, E)), __fmul_ru(exact, Z)));
        state[8] = __float_as_uint(coeff);
        state[9] = bad || !cuda_isfinite(coeff);
        state[10] = state[11] = state[15] = 0;
    }
}

// Spread four adjacent nibbles into the low halves of four bytes.
__device__ __forceinline__ bp_word bp_spread(bp_word n) {
    n = (n | (n << 8)) & 0x00ff00ffu;
    return (n | (n << 4)) & 0x0f0f0f0fu;
}

__device__ __forceinline__ void bp_integer_dot(int (&sum)[4], const bp_word* a,
    bp_word frag, bp_word group, bp_word j, bp_word tokens, bp_word stride) {
#if __CUDA_ARCH__ >= 800
    const bp_word* x = a + (group < tokens ? group * stride : 0u) + j;
    const bp_word* y = tokens == 8 ? x + 33 : a + (group + 8 < tokens ? (group + 8) * stride : 0u) + j;
    bp_word x0 = group < tokens ? x[0] : 0u, x1 = group < tokens ? x[4] : 0u;
    bool bottom = tokens == 8 || group + 8 < tokens;
    bp_word y0 = bottom ? y[0] : 0u, y1 = bottom ? y[4] : 0u;
    bp_word b0 = (bp_spread(frag & 65535u) << 4) | 0x08080808u;
    bp_word b1 = (bp_spread(frag >> 16) << 4) | 0x08080808u;
    // Each group is exact: 128*127*120 < 2^24, including all partials.
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(sum[0]), "+r"(sum[1]), "+r"(sum[2]), "+r"(sum[3])
        : "r"(x0), "r"(y0), "r"(x1), "r"(y1), "r"(b0), "r"(b1));
#endif
}

struct BpBest { bp_word key, id, lower; };

__device__ __forceinline__ void bp_reduce(BpBest& v, int d) {
    bp_word k = __shfl_xor_sync(~0u, v.key, d), i = __shfl_xor_sync(~0u, v.id, d);
    argmax_merge(v.key, v.id, k, i);
    v.lower = max(v.lower, __shfl_xor_sync(~0u, v.lower, d));
}

// Triangle inequality: |A-P| <= sum_j rho_j X_j + W * coefficient.
// Each potentially flushed FP32 intermediate costs at most 2^-126, amplified
// by at most 2^40 for a later scale. Even charging 16K such operations and
// doubling for subsequent rounding gives <2^-60 in the guarded range.
__device__ __forceinline__ float2 bp_interval(const bp_word* state, float approx,
    float weight, float residual) {
    float error = __fadd_ru(0x1p-60f, __fadd_ru(residual, __fmul_ru(weight, __uint_as_float(state[8]))));
    if (state[9] || !cuda_isfinite(error) || !cuda_isfinite(approx))
        return make_float2(cuda_neg_inf(), -cuda_neg_inf());
    return make_float2(__fsub_rd(approx, error), __fadd_ru(approx, error));
}

extern "C" __global__ void bitplane_screen(bp_word* arena, const bp_word* high,
    const bp_byte* meta, const bp_word* mask, float2* intervals, Params p) {
    bp_word warp = threadIdx.x >> 5, lane = threadIdx.x & 31u, j = lane & 3u, m = lane >> 2;
    bp_word tile = blockIdx.x * 8u + warp, base = tile * 8u;
    bp_word rows = base < p.v[1] ? min(8u, p.v[1] - base) : 0u;
    bp_word k = p.v[2], tokens = p.v[0], groups = k / 128u;
    float acc[4] = {}, ss = 0.0f;
    bool valid = lane < rows, safe = true;
    const bp_offset start = bp_offset(base) * (k / 8u);
    #pragma unroll 1
    for (bp_word g = 0; g < groups; ++g) {
        float s = valid ? bp_scale(meta, base + lane, g, p) : 0.0f;
        safe &= s == 0.0f || (fabsf(s) >= 0x1p-40f && fabsf(s) <= 0x1p40f);
        ss = bp_square_add(ss, s);
        float s0 = __shfl_sync(~0u, s, 2 * j), s1 = __shfl_sync(~0u, s, 2 * j + 1);
        const bp_word* a = arena + 16 + (tokens == 8 ? 65 : 33) * g;
        int sum[4] = {};
        #pragma unroll
        for (bp_word h = 0; h < 4; ++h) {
            bp_word frag = m < rows ? high[start + bp_offset(g * 4 + h) * (4 * rows) + lane] : 0u;
            bp_integer_dot(sum, a + 8 * h, frag, m, j, tokens, p.v[9]);
        }
        float step = m < tokens ? __uint_as_float(a[m * p.v[9] + 32]) : 0.0f;
        float d0 = float(sum[0]), d1 = float(sum[1]);
        if (tokens == 8) {
            d0 += float(sum[2]) * 0x1p-7f;
            d1 += float(sum[3]) * 0x1p-7f;
        }
        acc[0] += (d0 * step) * s0;
        acc[1] += (d1 * step) * s1;
        if (m + 8 < tokens) {
            step = __uint_as_float(a[(m + 8) * p.v[9] + 32]);
            acc[2] += (float(sum[2]) * step) * s0;
            acc[3] += (float(sum[3]) * step) * s1;
        }
    }
    float W = safe ? __fmul_ru(127.0f, __fsqrt_ru(__fmul_ru(128.0f, ss))) : -cuda_neg_inf();
    __shared__ BpBest winners[16][8];
    // Lanes 0..7 own one row's scales and rho. Broadcast to MMA result lanes
    // (four lanes holding eight adjacent output columns for each token).
    float residual[4] = {};
    #pragma unroll
    for (int slice = 0; slice < 8; ++slice) {
        float rho = valid ? reinterpret_cast<const float*>(meta)[(base + lane) * 8 + slice] : 0.0f;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            float z = __shfl_sync(~0u, rho, 2 * j + r);
            if (m < tokens) residual[r] = __fadd_ru(residual[r], __fmul_ru(z, __uint_as_float(arena[m * p.v[9] + slice])));
            if (m + 8 < tokens) residual[2+r] = __fadd_ru(residual[2+r], __fmul_ru(z, __uint_as_float(arena[(m+8) * p.v[9] + slice])));
        }
    }
    for (bp_word half = 0; half < (tokens + 7) / 8; ++half) {
        bp_word t = m + 8 * half;
        bp_word* state = arena + (t < tokens ? t * p.v[9] : 0);
        BpBest best = {0, ~0u, 0};
        bp_word upper = 0, pair = 0;
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            bp_word row = base + 2 * j + r;
            float weight = __shfl_sync(~0u, W, 2 * j + r);
            if (t < tokens && bp_allowed(mask, row, p)) {
                float value = acc[half * 2 + r];
                float2 range = bp_interval(state, value, weight, residual[half * 2 + r]);
#ifdef BITPLANE_INTERVAL_TEST
                if (p.v[13]) intervals[t * p.v[1] + row] = range;
#endif
                if (cuda_isfinite(value)) argmax_merge(best.key, best.id, argmax_key(value), row);
                if (cuda_isfinite(range.x)) best.lower = max(best.lower, argmax_key(range.x));
                bp_word u = cuda_isfinite(range.y) ? argmax_key(range.y) : ~0u;
                upper = max(upper, u);
                // The top 16 bits preserve weak ordering, not strict order.
                // Compare inclusively against the same prefix of lo*: a
                // collision can only add work. Zero is reserved for masked
                // rows; even -FLT_MAX has a nonzero prefix.
                pair |= (u >> 16) << (16 * r);
            }
        }
        if (tokens >= 8 && t < tokens && rows) state[p.v[10] + tile * 4 + j] = pair;
        #pragma unroll
        for (int d = 2; d; d >>= 1) {
            bp_reduce(best, d);
            if (tokens < 8) upper = max(upper, __shfl_xor_sync(~0u, upper, d));
        }
        if (!j && t < tokens) {
            if (tokens < 8 && rows) state[p.v[10] + tile] = upper;
            winners[t][warp] = best;
        }
    }
    __syncthreads();
    bp_word t = threadIdx.x / 8;
    if (t / 4 < (tokens + 3) / 4) {
        BpBest value = {0, ~0u, 0};
        if (t < tokens) value = winners[t][lane & 7u];
        #pragma unroll
        for (int d = 4; d; d >>= 1) bp_reduce(value, d);
        if (t < tokens && !(lane & 7u)) {
            bp_word* dest = arena + t * p.v[9] + p.v[11] + 3 * blockIdx.x;
            dest[0] = value.key; dest[1] = value.id; dest[2] = value.lower;
        }
    }
}

// Exact arithmetic. Only the seed, queued tiles and explicit full-output
// requests reach these accessors. K32 is compact even in the last V tile.
__device__ __forceinline__ bp_word bp_codes4(const bp_byte* codes, bp_word row, bp_word k, Params p) {
    bp_word base = row & ~7u, rows = min(8u, p.v[1] - base);
    bp_offset hi = bp_offset(base) * (p.v[2] / 2) + bp_offset(k / 32) * rows * 16
                 + (row & 7u) * 16 + (k & 12u) + ((k & 16u) >> 3);
    bp_offset lo = (bp_offset(p.v[1]) + row) * (p.v[2] / 2) + k / 2;
    return (bp_spread(*reinterpret_cast<const unsigned short*>(codes + hi)) << 4)
         | bp_spread(*reinterpret_cast<const unsigned short*>(codes + lo));
}

// One aligned B fragment covers both K16 halves; select its four low or
// high halfwords and combine them with one contiguous eight-byte low load.
__device__ __forceinline__ uint4 bp_codes16(const bp_byte* codes, bp_word row, bp_word k, Params p) {
    bp_word base = row & ~7u, rows = min(8u, p.v[1] - base);
    bp_offset hi = bp_offset(base) * (p.v[2] / 2) + bp_offset(k / 32) * rows * 16 + (row & 7u) * 16;
    bp_offset lo = (bp_offset(p.v[1]) + row) * (p.v[2] / 2) + k / 2;
    uint4 h = *reinterpret_cast<const uint4*>(codes + hi);
    uint2 l = *reinterpret_cast<const uint2*>(codes + lo);
    bp_word shift = k & 16u;
    return make_uint4(
        (bp_spread((h.x >> shift) & 65535u) << 4) | bp_spread(l.x & 65535u),
        (bp_spread((h.y >> shift) & 65535u) << 4) | bp_spread(l.x >> 16),
        (bp_spread((h.z >> shift) & 65535u) << 4) | bp_spread(l.y & 65535u),
        (bp_spread((h.w >> shift) & 65535u) << 4) | bp_spread(l.y >> 16));
}

extern "C" __global__ void bitplane_gather(float* out, const bp_byte* codes,
    const bp_byte* meta, const float* ids, Params p) {
    bp_word i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.v[0] * p.v[2]) return;
    float id = ids[i / p.v[2]];
    if (!cuda_isfinite(id) || id < 0.0f || id >= float(p.v[1]) || id != float(bp_word(id))) {
        out[i] = cuda_nan();
        return;
    }
    bp_word k = i % p.v[2], row = bp_word(id);
    bp_word q = bp_codes4(codes, row, k & ~3u, p) >> ((k & 3u) * 8);
    out[i] = float(static_cast<signed char>(q)) * bp_scale(meta, row, k / 128, p);
}

__device__ __forceinline__ bool bp_select(bp_word row, bp_word seed, const bp_word* mask, Params p) {
    return seed == ~0u ? bp_allowed(mask, row, p) : seed == row;
}

template<bool Full>
__device__ __forceinline__ void bp_result(float* output, bp_word token, bp_word row,
    bp_word vocab, float score, bp_word& key, bp_word& id) {
    if (Full) output[bp_offset(token) * vocab + row] = score;
    else argmax_merge(key, id, argmax_key(score), row);
}

// Match packed_linear_gemv's four-output butterfly, including the lane's
// group stride, the 16-element dot tree and the placement of the scale.
template<bool Full>
__device__ __forceinline__ void bp_gemv(const float* input, const bp_byte* codes,
    const bp_byte* meta, const bp_word* mask, Params p, bp_word token, bp_word base,
    bp_word seed, float* output, bp_word& key, bp_word& id) {
    const float* x = input + bp_offset(token) * p.v[2];
    bp_word lane = threadIdx.x & 31u;
    #pragma unroll
    for (int block = 0; block < 2; ++block) {
        bp_word first = base + block * 4;
        float acc[4] = {};
        bool use[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) use[r] = bp_select(first + r, seed, mask, p);
        for (bp_word g = lane >> 3; g < p.v[2] / 128; g += 4) {
            bp_word k = g * 128 + (lane & 7u) * 16;
            float4 a0, a1, a2, a3;
            load_act16(x, x, false, k, true, a0, a1, a2, a3);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (use[r]) {
                    bp_word row = first + r;
                    uint4 q = bp_codes16(codes, row, k, p);
                    acc[r] += dot_int8_u4(q, a0, a1, a2, a3) * bp_scale(meta, row, g, p);
                }
            }
        }
        float value = reduce4_warp(acc[0], acc[1], acc[2], acc[3], lane);
        if (lane < 4 && bp_select(first + lane, seed, mask, p))
            bp_result<Full>(output, token, first + lane, p.v[1], value, key, id);
    }
}

__device__ __forceinline__ bp_word bp_weight_pair(const bp_byte* codes, bp_word row,
    bp_word k, Params p) {
    bp_word bits = bp_codes4(codes, row, k & ~3u, p) >> ((k & 2u) * 8);
    unsigned short lo = f32_to_f16_bits(float(static_cast<signed char>(bits)));
    unsigned short hi = f32_to_f16_bits(float(static_cast<signed char>(bits >> 8)));
    return bp_word(lo) | (bp_word(hi) << 16);
}

__device__ __forceinline__ void bp_activation_pair(const float* input, bp_word token,
    bp_word k, bool valid, Params p, bp_word& hi, bp_word& lo) {
    hi = lo = 0;
    if (valid) {
        unsigned short h0, l0, h1, l1;
        const float* x = input + bp_offset(token) * p.v[2] + k;
        split_fp22(x[0], h0, l0);
        split_fp22(x[1], h1, l1);
        hi = bp_word(h0) | (bp_word(h1) << 16);
        lo = bp_word(l0) | (bp_word(l1) << 16);
    }
}

__device__ __forceinline__ void bp_mma_step(float (&group)[4], uint2 a0, uint2 a1,
    uint2 a2, uint2 a3, bp_word b0, bp_word b1) {
    mma_m16n8k16(group[0], group[1], group[2], group[3], a0.x, a1.x, a2.x, a3.x, b0, b1);
    mma_m16n8k16(group[0], group[1], group[2], group[3], a0.y, a1.y, a2.y, a3.y, b0, b1);
}

__device__ __forceinline__ void bp_group_add(float (&acc)[4], const float (&group)[4], float s0, float s1) {
    acc[0] += group[0] * s0; acc[1] += group[1] * s1;
    acc[2] += group[2] * s0; acc[3] += group[3] * s1;
}

// Same A/B lane coordinates and hi-then-lo sequence as mma_step_32x64.
// A queued token retains its original position in the 16-row fragment;
// no arithmetic depends on other tokens or on the number of survivors.
template<bool Full>
__device__ __forceinline__ void bp_mma(const float* input, const bp_byte* codes,
    const bp_byte* meta, const bp_word* mask, Params p, bp_word token, bp_word base,
    bp_word seed, float* output, bp_word& key, bp_word& id) {
    bp_word lane = threadIdx.x & 31u, j = lane & 3u, m = lane >> 2;
    bp_word t = (token & ~15u) + m;
    bool top = Full ? t < p.v[0] : t == token;
    bool bottom = Full ? t + 8 < p.v[0] : t + 8 == token;
    bool weight = bp_select(base + m, seed, mask, p);
    bp_word c = base + j * 2;
    bool c0 = bp_select(c, seed, mask, p), c1 = bp_select(c + 1, seed, mask, p);
    float acc[4] = {};
    #pragma unroll 1
    for (bp_word g = 0; g < p.v[2] / 128; ++g) {
        float group[4] = {};
        #pragma unroll 2
        for (bp_word step = 0; step < 8; ++step) {
            bp_word k = g * 128 + step * 16 + 2 * j;
            bp_word ah[4], al[4];
            bp_activation_pair(input, t, k, top, p, ah[0], al[0]);
            bp_activation_pair(input, t + 8, k, bottom, p, ah[1], al[1]);
            bp_activation_pair(input, t, k + 8, top, p, ah[2], al[2]);
            bp_activation_pair(input, t + 8, k + 8, bottom, p, ah[3], al[3]);
            bp_word b0 = weight ? bp_weight_pair(codes, base + m, k, p) : 0;
            bp_word b1 = weight ? bp_weight_pair(codes, base + m, k + 8, p) : 0;
            bp_mma_step(group, make_uint2(ah[0], al[0]), make_uint2(ah[1], al[1]),
                        make_uint2(ah[2], al[2]), make_uint2(ah[3], al[3]), b0, b1);
        }
        float s0 = c0 ? bp_scale(meta, c, g, p) : 0.0f;
        float s1 = c1 ? bp_scale(meta, c + 1, g, p) : 0.0f;
        bp_group_add(acc, group, s0, s1);
    }
    if (top && c0) bp_result<Full>(output, t, c, p.v[1], acc[0], key, id);
    if (top && c1) bp_result<Full>(output, t, c + 1, p.v[1], acc[1], key, id);
    if (bottom && c0) bp_result<Full>(output, t + 8, c, p.v[1], acc[2], key, id);
    if (bottom && c1) bp_result<Full>(output, t + 8, c + 1, p.v[1], acc[3], key, id);
}

template<bool Full>
__device__ __forceinline__ void bp_exact_tile(const float* input, const bp_byte* codes,
    const bp_byte* meta, const bp_word* mask, Params p, bp_word token, bp_word tile,
    bp_word seed, float* output, bp_word& key, bp_word& id) {
    if (p.v[0] < 8) bp_gemv<Full>(input, codes, meta, mask, p, token, tile * 8, seed, output, key, id);
    else bp_mma<Full>(input, codes, meta, mask, p, token, tile * 8, seed, output, key, id);
}

extern "C" __global__ void bitplane_linear(float* output, const float* input,
    const bp_byte* codes, const bp_byte* meta, Params p) {
    bp_word tile = blockIdx.x * 4 + threadIdx.x / 32;
    if (tile * 8 >= p.v[1]) return;
    bp_word token = p.v[0] < 8 ? blockIdx.y : blockIdx.y * 16;
    bp_word key = 0, id = ~0u;
    bp_exact_tile<true>(input, codes, meta, nullptr, p, token, tile, ~0u, output, key, id);
}

__device__ __forceinline__ BpBest bp_block_best(BpBest best) {
    __shared__ BpBest partial[8];
    bp_word lane = threadIdx.x & 31u, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int d = 16; d; d >>= 1) bp_reduce(best, d);
    if (!lane) partial[warp] = best;
    __syncthreads();
    if (!warp) {
        best = partial[lane & 7u];
        #pragma unroll
        for (int d = 4; d; d >>= 1) bp_reduce(best, d);
    }
    return best;
}

extern "C" __global__ void bitplane_seed(bp_word* arena, const float* input,
    const bp_byte* codes, const bp_byte* meta, const bp_word* mask, Params p) {
    bp_word* state = arena + blockIdx.x * p.v[9];
    BpBest best = {0, ~0u, 0};
    for (bp_word b = threadIdx.x; b < p.v[7]; b += blockDim.x) {
        const bp_word* src = state + p.v[11] + b * 3;
        argmax_merge(best.key, best.id, src[0], src[1]);
        best.lower = max(best.lower, src[2]);
    }
    best = bp_block_best(best);
    if (threadIdx.x < 32) {
        bp_word key = 0, id = ~0u;
        if (best.key) {
            bp_exact_tile<false>(input, codes, meta, mask, p, blockIdx.x, best.id / 8, best.id, nullptr, key, id);
            warp_argmax(key, id);
        }
        if (!threadIdx.x) {
            state[12] = key;
            state[13] = id;
            state[14] = key == ~0u ? best.lower : max(key, best.lower);
        }
    }
}

// Compact the union of surviving rows once, not one copy of the same B
// fragment per token. Queue N only holds rows with row%8 == N. Every
// entry retains its exact token membership, including per-token fallback.
__device__ __forceinline__ void bp_emit_matrix(bp_word* arena, const float* input, Params p) {
    bp_word tile = blockIdx.x * blockDim.x + threadIdx.x, lane = threadIdx.x & 31u;
    // Quantized activations are dead after screening. Reuse their region
    // for the actual canonical split, once per input rather than per tile.
    bp_word pairs = p.v[2] / 2;
    for (bp_word i = tile; i < p.v[0] * pairs; i += gridDim.x * blockDim.x) {
        bp_word t = i / pairs, k = (i % pairs) * 2;
        uint2 a;
        bp_activation_pair(input, t, k, true, p, a.x, a.y);
        // Stripe the eight K16 steps of a group across the first eight
        // activation regions. At each step the 32 threads now read two
        // contiguous vectors in A fragment order instead of gathering
        // four pairs from each of eight distant token slices. A partial
        // second bank uses only its own remaining token regions.
        bp_word bank = t < 8 ? (k / 16) & 7u : t;
        bp_word pair = t < 8 ? (k / 128) * 64 + (k & 8u) * 4 + t * 4 + (k & 7u) / 2 : k / 2;
        reinterpret_cast<uint2*>(arena + bank * p.v[9] + 16)[pair] = a;
    }
    bp_word membership[8] = {};
    for (bp_word t = 0; t < p.v[0]; ++t) {
        bp_word* state = arena + t * p.v[9];
        bp_word threshold = state[14] >> 16;
        bool eligible = false, selected = false;
        #pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            bp_word packed = tile < p.v[6] ? state[p.v[10] + 4 * tile + pair] : 0;
            eligible |= packed != 0;
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                bp_word key = (packed >> (16 * r)) & 65535u;
                bool keep = key && key >= threshold;
                selected |= keep;
                if (keep) membership[2 * pair + r] |= 1u << t;
            }
        }
        if (p.v[5]) {
            bp_word verified = __ballot_sync(~0u, selected);
            bp_word allowed = __ballot_sync(~0u, eligible);
            if (!lane) {
                atomicAdd(state + 10, __popc(verified));
                atomicAdd(state + 11, __popc(allowed));
            }
        }
    }
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        bp_word* queue = arena + n * p.v[9];
        bp_word selected = __ballot_sync(~0u, membership[n] != 0);
        bp_word offset = 0;
        if (!lane && selected) offset = atomicAdd(queue + 15, __popc(selected));
        offset = __shfl_sync(~0u, offset, 0);
        if (membership[n]) {
            bp_word slot = offset + __popc(selected & ((1u << lane) - 1u));
            queue[p.v[11] + slot * 2] = tile * 8 + n;
            queue[p.v[11] + slot * 2 + 1] = membership[n];
        }
    }
}

extern "C" __global__ void bitplane_emit(bp_word* arena, const float* input, Params p) {
    if (p.v[0] >= 8) {
        bp_emit_matrix(arena, input, p);
        return;
    }
    bp_word tile = blockIdx.x * 256 + threadIdx.x, lane = threadIdx.x & 31u;
    bp_word* state = arena + blockIdx.y * p.v[9];
    bp_word upper = tile < p.v[6] ? state[p.v[10] + tile] : 0;
    bool keep = upper && upper >= state[14];
    bp_word selected = __ballot_sync(~0u, keep);
    bp_word eligible = __ballot_sync(~0u, upper != 0);
    bp_word offset = 0;
    if (!lane) {
        if (selected) offset = atomicAdd(state + 10, __popc(selected));
        if (p.v[5] && eligible) atomicAdd(state + 11, __popc(eligible));
    }
    offset = __shfl_sync(~0u, offset, 0);
    if (keep) state[p.v[11] + offset + __popc(selected & ((1u << lane) - 1))] = tile;
}

// Two adjacent nibble pairs -> two exact F16 weights. XOR the sign bit
// of q into the low mantissa byte of 1024 to form 1024 + (q + 128).
// Subtracting 1152 is exact throughout [-128,127], including positive zero.
__device__ __forceinline__ bp_word bp_half2(bp_word h, bp_word l) {
    bp_word q = ((h & 15u) << 4) | (l & 15u) | ((h & 240u) << 16) | ((l & 240u) << 12);
    bp_word bias = 0x64806480u, bits;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(bits) : "r"(bias ^ q), "r"(bias));
    return bits;
}

__device__ __forceinline__ bp_word bp_column(bp_word value, bp_word column) {
    return __shfl_sync(~0u, value, column * 4);
}

__device__ __forceinline__ void bp_verify_matrix(bp_word* arena, const bp_byte* codes,
    const bp_byte* meta, Params p, bp_word worker) {
    bp_word lane = threadIdx.x & 31u, m = lane >> 2, j = lane & 3u;
    bp_word* state = arena + m * p.v[9];
    bp_word count = state[15], limit = count;
    #pragma unroll
    for (int d = 16; d >= 4; d >>= 1) limit = max(limit, __shfl_xor_sync(~0u, limit, d));
    if (worker >= limit) return;
    bp_word key[2] = {}, id[2] = {~0u, ~0u};
    bp_word width = p.v[2];
    const uint2* a = reinterpret_cast<const uint2*>(arena + 16) + lane;
    bool bottom = m + 8 < p.v[0];
    const uint2* b = bottom ? reinterpret_cast<const uint2*>(state + 16) + 4 * p.v[9] + j : a;
    for (bp_word i = worker; i < limit; i += p.v[8]) {
        const bp_word* entry = state + p.v[11] + 2 * i;
        bp_word row = i < count ? entry[0] : 0u;
        bp_word members = i < count ? entry[1] : 0u;
        bp_word base = row & ~7u, rows = min(8u, p.v[1] - base);
        const bp_word* hi = reinterpret_cast<const bp_word*>(codes)
                          + bp_offset(base) * (width / 8) + 4 * m + j;
        const uint4* lo = reinterpret_cast<const uint4*>(codes)
                        + (bp_offset(p.v[1]) + row) * (width / 32) + j;
        float acc[4] = {};
        #pragma unroll 1
        for (bp_word g = 0; g < width / 128; ++g) {
            float group[4] = {};
            // Four lanes cover the complete low-plane group in one
            // aligned vector load each. Lane h owns bytes for step h.
            uint4 low = members ? lo[4 * g] : make_uint4(0u, 0u, 0u, 0u);
            float scale = members ? bp_scale(meta, row, g, p) : 0.0f;
            float s0 = __shfl_sync(~0u, scale, 8 * j);
            float s1 = __shfl_sync(~0u, scale, 8 * j + 4);
            #pragma unroll
            for (bp_word h = 0; h < 4; ++h) {
                bp_word step = 4 * g + h;
                bp_word high = members ? hi[step * 4 * rows] : 0u;
                bp_word shift = (j & 1u) * 8u;
                bp_word h0 = __shfl_sync(~0u, high, j >> 1, 4) >> shift;
                bp_word h1 = __shfl_sync(~0u, high, (j >> 1) + 2, 4) >> shift;
                bp_word l0 = __shfl_sync(~0u, low.x, h, 4) >> (8 * j);
                bp_word l1 = __shfl_sync(~0u, low.y, h, 4) >> (8 * j);
                bp_word l2 = __shfl_sync(~0u, low.z, h, 4) >> (8 * j);
                bp_word l3 = __shfl_sync(~0u, low.w, h, 4) >> (8 * j);
                const uint2* top = a + g * 64 + h * p.v[9];
                bp_word k = step * 16;
                uint2 z = make_uint2(0u, 0u);
                bp_mma_step(group, top[0], bottom ? b[k] : z, top[32], bottom ? b[k+4] : z,
                            bp_half2(h0, l0), bp_half2(h1, l1));
                top += p.v[9] / 2;
                bp_mma_step(group, top[0], bottom ? b[k+8] : z, top[32], bottom ? b[k+12] : z,
                            bp_half2(h0 >> 16, l2), bp_half2(h1 >> 16, l3));
            }
            bp_group_add(acc, group, s0, s1);
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            bp_word col = bp_column(row, 2 * j + r);
            bp_word active = bp_column(members, 2 * j + r) >> m;
            if (active & 1u) argmax_merge(key[0], id[0], argmax_key(acc[r]), col);
            if (active & 256u) argmax_merge(key[1], id[1], argmax_key(acc[r + 2]), col);
        }
    }
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        #pragma unroll
        for (int d = 2; d; d >>= 1) {
            bp_word k = __shfl_xor_sync(~0u, key[r], d);
            bp_word v = __shfl_xor_sync(~0u, id[r], d);
            argmax_merge(key[r], id[r], k, v);
        }
        if (!j && (!r || bottom)) {
            bp_word* dst = state + 8 * r * p.v[9] + p.v[10] + 2 * worker;
            dst[0] = key[r];
            dst[1] = id[r];
        }
    }
}

extern "C" __global__ void bitplane_exact(bp_word* arena, const float* input,
    const bp_byte* codes, const bp_byte* meta, const bp_word* mask, Params p) {
    bp_word* state = arena + blockIdx.y * p.v[9];
    bp_word worker = blockIdx.x * 4 + threadIdx.x / 32;
    if (p.v[0] >= 8) {
        bp_verify_matrix(arena, codes, meta, p, worker);
        return;
    }
    bp_word count = state[10];
    if (worker >= count) return;
    bp_word key = 0, id = ~0u;
    for (bp_word i = worker; i < count; i += p.v[8]) {
        bp_word tile = state[p.v[11] + i];
        bp_exact_tile<false>(input, codes, meta, mask, p, blockIdx.y, tile, ~0u, nullptr, key, id);
    }
    warp_argmax(key, id);
    if (!(threadIdx.x & 31u)) {
        state[16 + 2 * worker] = key;
        state[17 + 2 * worker] = id;
    }
}

extern "C" __global__ void bitplane_final(float* output, const bp_word* arena,
    float* diagnostics, Params p) {
    const bp_word* state = arena + blockIdx.x * p.v[9];
    BpBest best = {state[12], state[13], 0};
    bp_word count = state[10], offset = 16;
    if (p.v[0] >= 8) {
        count = 0;
        #pragma unroll
        for (int n = 0; n < 8; ++n) count = max(count, arena[n * p.v[9] + 15]);
        offset = p.v[10];
    }
    for (bp_word i = threadIdx.x; i < min(count, p.v[8]); i += blockDim.x)
        argmax_merge(best.key, best.id, state[offset + 2 * i], state[offset + 2 * i + 1]);
    best = bp_block_best(best);
    if (!threadIdx.x) {
        output[blockIdx.x] = !best.key || best.key == ~0u ? cuda_nan() : float(best.id);
        if (p.v[5]) {
            diagnostics[blockIdx.x * 3] = float(state[11]);
            diagnostics[blockIdx.x * 3 + 1] = float(state[10]);
            diagnostics[blockIdx.x * 3 + 2] = float(state[9]);
        }
    }
}
