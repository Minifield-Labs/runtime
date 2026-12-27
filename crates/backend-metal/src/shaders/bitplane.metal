// p: T, V, K, half scales, tiles, workers, masked, diagnostics, test, work words.
// Put Y first so vector loads remain aligned even for an odd tile count.
inline device uint *bp_workspace(device uint *arena, constant Params &p) {
    uint rows = p.v[0] < 8u ? p.v[0] : ((p.v[0]+7u)&~7u);
    return arena + rows*p.v[2];
}
// T headers: X[8], error coefficient, fallback, count, eligible, seed key,
// seed index, threshold, reserved. Then per-row upper keys and per-tile
// winners. The latter are dead after seed, reused for queues and partials.
inline device uint *bp_state(device uint *arena, uint t, constant Params &p) {
    return arena + t * 16u;
}
inline device ushort *bp_upper(device uint *arena, uint t, constant Params &p) {
    return (device ushort *)(arena + p.v[0]*16u) + t*8u*p.v[4];
}
inline device uint *bp_work(device uint *arena, constant Params &p) {
    return arena + p.v[0]*(16u + 4u*p.v[4]);
}
inline device uint *bp_partial(device uint *arena, uint t, constant Params &p) {
    return arena + p.v[9] - (p.v[0]-t)*2u*p.v[5];
}
// Each of the eight original output lanes has a separate queue. Use
// the dead coefficient and spare word of the first eight token headers.
inline device uint *bp_counter(device uint *arena, uint batch, uint r) {
    return arena + 16u*r + (batch ? 15u : 8u);
}

inline uint bp_allowed(uint tile, device const uint *mask, constant Params &p) {
    uint bits = p.v[6] ? (mask[tile >> 2] >> ((tile & 3u) * 8u)) : 255u;
    return bits & ((1u << min(8u, p.v[1] - tile * 8u)) - 1u);
}

inline float bp_scale(device const float *meta, uint index, constant Params &p) {
    device const float *scales = meta + p.v[1] * 8u;
    if (!p.v[3]) return scales[index];
    // Integer expansion of the sign/exponent also preserves negative zero.
    // A binary16 subnormal is an integer times 2^-24, normal in binary32.
    uint bits = ((device const ushort *)scales)[index];
    uint mag = bits & 32767u;
    uint body = mag < 1024u ? as_type<uint>(float(mag) * 0x1p-24f) : ((mag << 13) + (112u << 23));
    return as_type<float>(body | ((bits & 32768u) << 16));
}

// Use five explicit FP32 additions per path, independent of the
// implementation's choice of reduction algorithm for simd_sum(float).
inline float bp_sum(float x) {
    x += simd_shuffle_xor(x,1);
    x += simd_shuffle_xor(x,2);
    x += simd_shuffle_xor(x,4);
    x += simd_shuffle_xor(x,8);
    x += simd_shuffle_xor(x,16);
    return x;
}

// Apple Metal Shading Language Specification, §§2.4, 3.2, 6.8.2,
// 6.9 and 8.1–8.5 (fast math disabled in bridge.rs):
// https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf
//
// §2.4 classifies simdgroup_matrix as a matrix type. Table 6.10 defines
// its multiply-accumulate as D=A*B+C. §3.2 expands matrix multiplication
// componentwise as sums of products, explicitly leaving partial-sum order
// unspecified. Here all four matrices have element type float, including
// the two operands; half conversion is *outside* this expression. For
// each component a K8 step has eight FP32 products, seven additions and
// one addition of C. We need neither an instruction-level alignment model
// nor a correctly rounded whole dot: allow any order, even all eight adds
// in sequence. Table 8.1 requires correctly rounded +, * and fma, so a
// normal scalar result has relative error < 2^-23 even with the toward-zero
// mode permitted by §8.2. Contraction only removes a rounding. §8.5 FTZ
// errors are charged separately in bp_bounds.
//
// A single term passes through one scale multiply, one product with x
// and at most 8*(K/8) additions, including every later matrix step. For
// GEMV and the small-T screen, Table 6.11 expands dot into scalar products
// and adds. Each path has one product, <=32 local adds within its group,
// one rescale, G=K/128 group adds and <=5 butterfly adds. K+2 covers
// both families since K>=256. Thus each path's multiplicative error is
// at most gamma(n)=n*u/(1-n*u), n=K+2, by expanding the product of
// (1+delta_i) factors. For K<=65536, n*u<1/127; 65/64 > 127/126.
// Both n*u and its multiplication by 65/64 are exactly representable.
inline float bp_gamma(uint k) {
    return float(k + 2u) * 0x1p-23f * (65.0f / 64.0f);
}

// One SIMD per K/8 slice. Store the actual widened half used by the screen,
// not a second conversion performed later with potentially different FTZ.
kernel void bitplane_prep(device uint *arena [[buffer(0)]], device const float *x [[buffer(1)]],
                          constant Params &p [[buffer(8)]], uint t [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]], uint j [[simdgroup_index_in_threadgroup]]) {
    uint k = p.v[2];
    device float *y = (device float *)arena + t * k;
    arena = bp_workspace(arena,p);
    float xx = 0, ee = 0;
    bool bad = k > 65536u;
    for (uint i = j * (k / 8u) + lane; i < (j + 1u) * (k / 8u); i += 32u) {
        float a = t < p.v[0] ? x[t*k+i] : 0.0f;
        uint mag = as_type<uint>(a) & 0x7fffffffu;
        bool unsafe_x = mag > as_type<uint>(65504.0f) || (mag && mag < as_type<uint>(0x1p-40f));
        bad |= unsafe_x;
        if (unsafe_x) a = 0;
        float b = float(half(a));
        y[i] = b;
        xx += a * a;
        ee += (a-b) * (a-b);
    }
    if (t >= p.v[0]) return;
    threadgroup float errors[8];
    threadgroup float squares[8];
    threadgroup uint invalid[8];
    device uint *s = bp_state(arena,t,p);
    xx = bp_sum(xx);
    ee = bp_sum(ee);
    bad = simd_any(bad);
    if (!lane) {
        // Nonzero conversion differences are >= 2^-63 in the admitted
        // exponent range. Charge subtraction, square, up to 256 serial adds,
        // two five-add reductions and correctly rounded precise sqrt.
        // 1.001 is above (1-2^-23)^-272, including final inflation
        // rounding. Zero differences stay exactly zero.
        s[j] = as_type<uint>(precise::sqrt(xx) * 1.001f);
        errors[j] = ee;
        squares[j] = xx;
        invalid[j] = uint(bad);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!j) {
        float X = precise::sqrt(bp_sum(lane < 8u ? squares[lane] : 0.0f)) * 1.001f;
        float E = precise::sqrt(bp_sum(lane < 8u ? errors[lane] : 0.0f)) * 1.001f;
        uint unsafe_token = simd_max(lane < 8u ? invalid[lane] : 0u);
        // Cauchy-Schwarz bounds the sum of absolute terms by W*X for
        // packed and W*(X+E) for screen, W=127*sqrt(K)*max|scale|.
        // Add W*E for conversion itself. The scale maximum is applied
        // per row in bp_bounds. Larger K is unconditionally unsafe.
        float gamma = bp_gamma(k);
        float coeff = 127.0f * precise::sqrt(float(k)) * (E + gamma * (X + X + E));
        if (!lane) {
            s[8] = as_type<uint>(coeff * 1.001f);
            s[9] = unsafe_token;
            s[10] = 0;
            s[11] = 0;
        }
    }
}

// Integer neighbors step away from the interval even for negative values.
// Enclose the entire FTZ gap around either zero instead of assuming gradual
// underflow in the subtraction or the final comparison.
inline float bp_outward(float a, bool up) {
    uint bits = as_type<uint>(a);
    if ((bits & 0x7fffffffu) <= 0x00800000u) return up ? 0x1p-125f : -0x1p-125f;
    return as_type<float>((up == (a > 0)) ? bits+1u : bits-1u);
}

inline float2 bp_bounds(float a, float scale, float4 rho0, float4 rho1, device const uint *s) {
    device const float4 *norms = (device const float4 *)s;
    float residual = dot(rho0,norms[0]) + dot(rho1,norms[1]);
    // The exponent guards imply |x|<=2^16, |scale|<=2^32, K<=2^16.
    // Thus all scaled weights, unscaled group dots and absolute partial
    // sums are below 2^72 even with gamma inflation. At most 4K+64 FTZ
    // errors of 2^-126 on each path propagated through at most 8*scale
    // or x and all later sums cost <2^-71. Include bound evaluation itself
    // (8 positive products/adds, coefficient and sqrt rounding) with
    // another 1.001 inflation and an absolute floor larger than that cost.
    float err = (residual + scale * as_type<float>(s[8])) * 1.001f + 0x1p-64f;
    if (s[9] || !isfinite(a) || !isfinite(err) || !isfinite(scale)) return float2(-INFINITY, INFINITY);
    return float2(bp_outward(a-err,false), bp_outward(a+err,true));
}

// Expand the adjacent nibbles into four signed bytes, in K order.
inline uint bp_expand(uint a) {
    a &= 0xffffu;
    a = (a | (a << 8u)) & 0x00ff00ffu;
    return (a | (a << 4u)) & 0x0f0f0f0fu;
}
// Binary16 1024+2*n has a unit mantissa step. Bias the sign nibble
// before subtracting 1039: the odd integer result is exactly h/8. Fold
// the power of two into the scale (exact within the certificate guard).
inline void bp_center8(uint a, thread float4 &lo, thread float4 &hi) {
    uint biased = a ^ 0x88888888u;
    half2 x0 = as_type<half2>(((biased << 1) & 0x001e001eu) | 0x64006400u) - half2(1039.0h);
    half2 x1 = as_type<half2>(((biased >> 3) & 0x001e001eu) | 0x64006400u) - half2(1039.0h);
    half2 x2 = as_type<half2>(((biased >> 7) & 0x001e001eu) | 0x64006400u) - half2(1039.0h);
    half2 x3 = as_type<half2>(((biased >> 11) & 0x001e001eu) | 0x64006400u) - half2(1039.0h);
    lo = float4(half4(x0.x,x1.x,x2.x,x3.x));
    hi = float4(half4(x0.y,x1.y,x2.y,x3.y));
}
inline float bp_guard_scale(float scale) {
    uint b = as_type<uint>(scale) & 0x7fffffffu;
    return (b > as_type<uint>(0x1p32f) || (b && b < as_type<uint>(0x1p-32f))) ? INFINITY : abs(scale);
}

// For a single token, take one full group per iteration with one uint4
// load per lane. The four adjacent rows reuse the same two activation
// vectors; even/odd lanes cover the first/last four output rows.
inline float bp_screen_one(device const uint *high, device const float *meta,
                           device const float *y, uint tile, uint lane,
                           constant Params &p, thread float &max_scale) {
    uint groups = p.v[2]/128u, base = (lane&1u)*4u;
    float4 sums = 0;
#pragma clang loop unroll(disable)
    for (uint g = 0; g < groups; ++g) {
        uint4 packed = ((device const uint4 *)high)[g*32u+lane];
        device const float4 *x = (device const float4 *)y + g*32u + (lane&~1u);
        float4 a = x[0], b = x[1];
        float scale = lane < 8u ? bp_scale(meta,(tile*8u+lane)*groups+g,p) : 0;
        max_scale = max(max_scale,bp_guard_scale(scale));
#pragma clang loop unroll(full)
        for (uint j = 0; j < 4u; ++j) {
            float4 lo, hi;
            bp_center8(packed[j],lo,hi);
            sums[j] += (dot(a,lo)+dot(b,hi))*simd_shuffle(scale,ushort(base+j));
        }
    }
    sums += simd_shuffle_xor(sums,2);
    sums += simd_shuffle_xor(sums,4);
    sums += simd_shuffle_xor(sums,8);
    sums += simd_shuffle_xor(sums,16);
    return simd_shuffle(sums,ushort((lane>>2)&1u))[lane&3u] * 8.0f;
}

// A complete SIMD streams one 8-row tile for ALL tokens. Lane 8*c+r
// owns the K8 word of row r, fragment c. For small batches use vector
// dots; for 8..16, stage the same logical half8x8 B fragments transposed
// on load. Metal 3's homogeneous matrix operation requires widening the
// exact half values *before* multiplication for FP32 accumulation.
kernel void bitplane_screen(device uint *arena [[buffer(0)]], device const uint *high [[buffer(1)]],
                            device const float *meta [[buffer(2)]], device const uint *mask [[buffer(3)]],
#ifdef BITPLANE_INTERVALS
                            device float2 *intervals [[buffer(4)]],
#endif
                            constant Params &p [[buffer(8)]], uint tile [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint T = p.v[0], V = p.v[1], K = p.v[2], n = p.v[4];
    uint r = lane & 7u, c = lane >> 3, row = tile*8u + r;
    uint valid = min(8u, V - tile*8u), allowed = bp_allowed(tile,mask,p);
    device const float *y = (device const float *)arena;
    arena = bp_workspace(arena,p);
    high += tile*K;
    threadgroup float B[8][36];
    threadgroup float scores[128];
    float max_scale = 0;
    float small[7] = {0.0f};
    float first = 0.0f;
    simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    simdgroup_float8x8 a1 = make_filled_simdgroup_matrix<float,8,8>(0.0f);
    bool single = T == 1u && valid == 8u;
    if (single) first = bp_screen_one(high,meta,y,tile,lane,p,max_scale);
#pragma clang loop unroll(disable)
    for (uint g = 0; g < (single ? 0u : K/128u); ++g) {
        float scale = lane < valid ? bp_scale(meta,row*(K/128u)+g,p) : 0.0f;
        max_scale = max(max_scale,bp_guard_scale(scale));
        scale = simd_shuffle(scale,ushort(r)) * 8.0f;
        float dot4[7] = {0.0f};
        float first_dot = 0.0f;
        for (uint chunk = 0; chunk < 4u; ++chunk) {
            uint k = g*128u + chunk*32u;
            uint w = r < valid ? high[(k/8u+c)*valid+r] : 0u;
            float4 h0, h1;
            bp_center8(w,h0,h1);
            if (T < 8u) {
                // Keep decode's lone accumulator out of the dynamically
                // indexed batch array, including in the K loop.
                device const float4 *x = (device const float4 *)(y + k + c*8u);
                first_dot += dot(x[0],h0) + dot(x[1],h1);
                for (uint t = 1; t < T; ++t) {
                    x += K/4u;
                    dot4[t] += dot(x[0],h0) + dot(x[1],h1);
                }
            } else {
                for (uint i = 0; i < 4u; ++i) {
                    B[r][c*8u+i] = h0[i]*scale;
                    B[r][c*8u+i+4u] = h1[i]*scale;
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint j = 0; j < 32u; j += 8u) {
                    simdgroup_float8x8 x, b;
                    simdgroup_load(b, &B[0][j], 36u, ulong2(0), true);
                    simdgroup_load(x, y+k+j, K);
                    simdgroup_multiply_accumulate(a0,x,b,a0);
                    if (T > 8u) {
                        simdgroup_load(x, y+8u*K+k+j, K);
                        simdgroup_multiply_accumulate(a1,x,b,a1);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        if (T < 8u) {
            first += first_dot*scale;
            for (uint t = 1; t < T; ++t) small[t] += dot4[t]*scale;
        }
    }
    if (T >= 8u) {
        simdgroup_store(a0,scores,8u);
        if (T > 8u) simdgroup_store(a1,scores+64,8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    bool active = lane < valid && (allowed & (1u << r));
    float4 rho0 = active ? ((device const float4 *)meta)[2u*row] : float4(0);
    float4 rho1 = active ? ((device const float4 *)meta)[2u*row+1u] : float4(0);
    for (uint t = 0; t < T; ++t) {
        float a;
        if (single) a = first;
        else if (T < 8u) {
            a = t ? small[t] : first;
            a += simd_shuffle_xor(a,8);
            a += simd_shuffle_xor(a,16);
        } else a = scores[t*8u+r];
        device uint *s = bp_state(arena,t,p);
        float2 bounds = bp_bounds(a,max_scale,rho0,rho1,s);
#ifdef BITPLANE_INTERVALS
        if (p.v[8] && active) intervals[t*V+row] = bounds;
#endif
        bool safe = active && all(isfinite(bounds));
        uint key = safe ? argmax_sort_key(a) : 0u;
        uint best = simd_max(key);
        uint id = simd_min(key && key == best ? row : V);
        uint lower = simd_max(safe ? argmax_sort_key(bounds.x) : 0u);
        // Ordered keys already reverse the negatives. Keeping the high
        // 16 bits and comparing to threshold>>16 inclusively is equivalent
        // to rounding each upper to the END of its ordered bucket. Empty
        // key zero is disjoint from all finite keys, even -FLT_MAX.
        if (lane < 8u) {
            uint upper = !active ? 0u : (safe ? argmax_sort_key(bounds.y) : 0xffffffffu);
            bp_upper(arena,t,p)[tile*8u+lane] = ushort(upper >> 16u);
        }
        if (!lane) {
            device uint *peaks = bp_work(arena,p) + t*3u*n;
            peaks[tile] = best;
            peaks[n+tile] = id;
            peaks[2u*n+tile] = lower;
        }
    }
}

// A selected quartet retains exactly its canonical lane and scale group.
inline float4 bp_decode(device const uint *codes, uint tile, uint r, uint col, constant Params &p) {
    uint V = p.v[1], K = p.v[2], valid = min(8u,V-tile*8u);
    uint a = codes[tile*K + (col/8u)*valid+r] >> ((col&4u)*4u);
    device const ushort *lo = (device const ushort *)(codes + V*K/8u);
    uint b = lo[(tile*8u+r)*(K/4u) + col/4u];
    return gemv_decode_int8_u32((bp_expand(a) << 4u) | bp_expand(b));
}

kernel void bitplane_gather(device float4 *out [[buffer(0)]], device const uint *codes [[buffer(1)]],
                            device const float *meta [[buffer(2)]], device const float *ids [[buffer(3)]],
                            constant Params &p [[buffer(8)]], uint i [[thread_position_in_grid]]) {
    uint K = p.v[2], col = (i*4u)%K;
    float raw = ids[(i*4u)/K];
    if (!isfinite(raw) || raw < 0.0f || raw >= 4294967296.0f || raw != float(uint(raw)) || uint(raw) >= p.v[1]) {
        out[i] = float4(NAN);
        return;
    }
    uint row = uint(raw);
    out[i] = bp_decode(codes,row/8u,row%8u,col,p)*bp_scale(meta,row*(K/128u)+col/128u,p);
}

struct BPStage {
    // Match mma_stage_input_aligned and mma_accumulate_tile32: each
    // producer owns eight consecutive K values at a scalar 36-float pitch.
    // Don't alias float4 storage through a scalar pointer for matrix loads.
    float weights[8][36];
    float inputs[8][36];
    float scores[64];
};

template <bool whole_group>
inline void bp_stage_barrier() {
    // Only SIMD 0 participates after the seed reduction. Linear and
    // queue workers own a complete group, including at K-step reuse.
    if (whole_group) threadgroup_barrier(mem_flags::mem_threadgroup);
    else simdgroup_barrier(mem_flags::mem_threadgroup);
}

// One and the same arithmetic family for a seed, a surviving tile and a
// dense full projection. For a sparse MMA keep the token's original row
// of its K8 fragment, padding the other input rows with zeros.
template <bool whole_group, bool grouped = false>
inline void bp_project(threadgroup BPStage &stage, device const float *x, device const uint *codes,
                       device const float *meta, constant Params &p, uint lane, uint tile, uint token,
                       uint allowed, bool dense) {
    uint K = p.v[2], groups = K/128u;
    if (p.v[0] < 8u && popcount(allowed) == 1u) {
        // A single surviving row needs one K stream. Populate all four
        // butterfly inputs with that stream and retain the canonical
        // output lane, so even signed-zero ordering stays unchanged.
        uint r = ctz(allowed);
        float acc = 0.0f;
#pragma clang loop unroll(disable)
        for (uint g = 0; g < groups; ++g) {
            uint col = g*128u+lane*4u;
            float4 a = ((device const float4 *)(x+token*K+col))[0];
            float scale = bp_scale(meta,(tile*8u+r)*groups+g,p);
            acc += dot(a,bp_decode(codes,tile,r,col,p))*scale;
        }
        float value = gemv_butterfly_reduce4(acc,acc,acc,acc,lane);
        if (lane == (r&3u)) stage.scores[r] = value;
    } else if (p.v[0] < 8u) {
        float acc[8] = {0.0f};
#pragma clang loop unroll(disable)
        for (uint g = 0; g < groups; ++g) {
            uint col = g*128u+lane*4u;
            float4 a = ((device const float4 *)(x+token*K+col))[0];
#pragma clang loop unroll(full)
            for (uint r = 0; r < 8u; ++r) {
                if (allowed & (1u<<r)) {
                    float scale = bp_scale(meta,(tile*8u+r)*groups+g,p);
                    acc[r] += dot(a,bp_decode(codes,tile,r,col,p))*scale;
                }
            }
        }
        float a = gemv_butterfly_reduce4(acc[0],acc[1],acc[2],acc[3],lane);
        float b = gemv_butterfly_reduce4(acc[4],acc[5],acc[6],acc[7],lane);
        if (lane < 4u) {
            stage.scores[lane] = a;
            stage.scores[lane+4u] = b;
        }
    } else {
        uint r = lane >> 2, chunk = lane & 3u, offset = chunk * 8u;
        uint token_base = token & ~7u;
        uint tokens = dense || token_base + r == token ? p.v[0] : 0u;
        // A grouped queue item contains its source tile and token mask.
        // Each SIMD producer still stages *its own* original column r.
        bool use_w = grouped ? (tile & 255u) != 0 : (allowed & (1u << r)) != 0;
        if (grouped) tile >>= 8u;
        simdgroup_float8x8 sum = make_filled_simdgroup_matrix<float,8,8>(0.0f);
        float scale = 0.0f;
        for (uint k = 0; k < K; k += 32u) {
            if ((k & 127u) == 0u && use_w)
                scale = bp_scale(meta,(tile*8u+r)*groups+(k>>7),p);
            mma_stage_input_aligned(stage.inputs,x,x,tokens,K,token_base,k,false,r,chunk);
            float4 w0 = use_w ? bp_decode(codes,tile,r,k+offset,p)*scale : float4(0);
            float4 w1 = use_w ? bp_decode(codes,tile,r,k+offset+4u,p)*scale : float4(0);
            stage.weights[r][offset+0u] = w0.x;
            stage.weights[r][offset+1u] = w0.y;
            stage.weights[r][offset+2u] = w0.z;
            stage.weights[r][offset+3u] = w0.w;
            stage.weights[r][offset+4u] = w1.x;
            stage.weights[r][offset+5u] = w1.y;
            stage.weights[r][offset+6u] = w1.z;
            stage.weights[r][offset+7u] = w1.w;
            bp_stage_barrier<whole_group>();
            for (uint j = 0; j < 32u; j += 8u) {
                simdgroup_float8x8 a,b;
                simdgroup_load(a,&stage.inputs[0][j],36u);
                simdgroup_load(b,&stage.weights[0][j],36u,ulong2(0u,0u),true);
                simdgroup_multiply_accumulate(sum,a,b,sum);
            }
            bp_stage_barrier<whole_group>();
        }
        simdgroup_store(sum,stage.scores,8u);
    }
    bp_stage_barrier<whole_group>();
}

kernel void bitplane_linear(device float *out [[buffer(0)]], device const float *x [[buffer(1)]],
                            device const uint *codes [[buffer(2)]], device const float *meta [[buffer(3)]],
                            constant Params &p [[buffer(8)]], uint3 pos [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup BPStage stage;
    uint base = pos.x*8u, rows = min(8u,p.v[1]-base);
    uint token = p.v[0] < 8u ? pos.y : pos.y*8u;
    bp_project<true>(stage,x,codes,meta,p,lane,pos.x,token,(1u<<rows)-1u,true);
    uint count = p.v[0] < 8u ? 1u : min(8u,p.v[0]-token);
    for (uint i = lane; i < count*8u; i += 32u) {
        if ((i&7u) < rows) out[(token+i/8u)*p.v[1]+base+(i&7u)] = stage.scores[i];
    }
}

inline uint2 bp_best(uint2 a, uint2 b) {
    return b.x > a.x || (b.x == a.x && b.y < a.y) ? b : a;
}
inline uint2 bp_reduce(uint2 a) {
    uint key = simd_max(a.x);
    return uint2(key,simd_min(a.x == key ? a.y : 0xffffffffu));
}
inline uint bp_score_index(uint token, uint r, constant Params &p) {
    return (p.v[0] < 8u ? 0u : (token&7u)*8u) + r;
}

kernel void bitplane_seed(device uint *arena [[buffer(0)]], device const float *x [[buffer(1)]],
                          device const uint *codes [[buffer(2)]], device const float *meta [[buffer(3)]],
                          device const uint *mask [[buffer(4)]], constant Params &p [[buffer(8)]],
                          uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    arena = bp_workspace(arena,p);
    device uint *s = bp_state(arena,t,p);
    uint n = p.v[4], lower = 0, eligible = 0;
    uint2 best = uint2(0,p.v[1]);
    device const uint *peaks = bp_work(arena,p) + t*3u*n;
    for (uint i = tid; i < n; i += 256u) {
        eligible += uint(bp_allowed(i,mask,p) != 0);
        lower = max(lower,peaks[2u*n+i]);
        best = bp_best(best,uint2(peaks[i],peaks[n+i]));
    }
    threadgroup uint4 partial[8];
    threadgroup BPStage stage;
    best = bp_reduce(best);
    lower = simd_max(lower);
    eligible = simd_sum(eligible);
    if (!lane) partial[sg] = uint4(best,lower,eligible);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg) return;
    uint4 a = lane < 8u ? partial[lane] : uint4(0,p.v[1],0,0);
    best = bp_reduce(a.xy);
    lower = simd_max(a.z);
    eligible = simd_sum(a.w);
    if (best.x) {
        uint r = best.y&7u;
        bp_project<false>(stage,x,codes,meta,p,lane,best.y/8u,t,1u<<r,false);
        best.x = argmax_sort_key(stage.scores[bp_score_index(t,r,p)]);
        if (best.x != 0xffffffffu) lower = max(lower,best.x);
    }
    if (!lane) {
        s[8] = 0;
        s[15] = 0;
        s[11] = eligible;
        s[12] = best.x;
        s[13] = best.y;
        s[14] = lower;
    }
}

inline uint bp_reserve(device uint *counter, bool keep, uint lane) {
    uint count = simd_sum(uint(keep));
    uint offset = simd_prefix_exclusive_sum(uint(keep));
    uint base = 0;
    if (!lane && count)
        base = atomic_fetch_add_explicit((device atomic_uint *)counter,count,memory_order_relaxed);
    return simd_broadcast_first(base) + offset;
}

kernel void bitplane_emit(device uint *arena [[buffer(0)]], constant Params &p [[buffer(8)]],
                          uint3 pos [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    arena = bp_workspace(arena,p);
    uint n = p.v[4], T = p.v[0], tile = pos.x;
    device uint *queue = bp_work(arena,p);
    uint first = T < 8u ? pos.y : 8u*pos.y;
    uint end = T < 8u ? first+1u : min(T,first+8u);
    uint tokens[8] = {0};
    for (uint t = first; t < end; ++t) {
        device uint *s = bp_state(arena,t,p);
        uint threshold = max(1u,s[14]>>16u);
        uint rows = 0;
        if (tile < n) {
            device const ushort *upper = bp_upper(arena,t,p)+tile*8u;
#pragma clang loop unroll(full)
            for (uint r = 0; r < 8u; ++r) {
                if (upper[r] >= threshold) {
                    rows |= 1u<<r;
                    tokens[r] |= 1u<<(t-first);
                }
            }
        }
        // Count verified source tiles, not the number of packed MMA jobs.
        uint index = bp_reserve(s+10,rows != 0,lane);
        if (T < 8u && rows) queue[first*n+index] = (tile<<8u)|rows;
    }
    if (T >= 8u) {
        // Union across tokens without moving a row from its original
        // matrix column. A row required by several tokens is fetched once.
#pragma clang loop unroll(full)
        for (uint r = 0; r < 8u; ++r) {
            uint index = bp_reserve(bp_counter(arena,pos.y,r),tokens[r] != 0,lane);
            if (tokens[r]) queue[(first+r)*n+index] = (tile<<8u)|tokens[r];
        }
    }
}

inline uint bp_jobs(device uint *arena, uint t, constant Params &p, uint lane) {
    if (p.v[0] < 8u) return bp_state(arena,t,p)[10];
    return simd_max(*bp_counter(arena,t/8u,lane&7u));
}

kernel void bitplane_exact(device uint *arena [[buffer(0)]], device const float *x [[buffer(1)]],
                           device const uint *codes [[buffer(2)]], device const float *meta [[buffer(3)]],
                           constant Params &p [[buffer(8)]], uint3 pos [[threadgroup_position_in_grid]],
                           uint lane [[thread_index_in_simdgroup]]) {
    arena = bp_workspace(arena,p);
    uint n = p.v[4], T = p.v[0];
    uint first = T < 8u ? pos.y : pos.y*8u;
    uint count = bp_jobs(arena,first,p,lane);
    if (pos.x >= count) return;
    device const uint *queue = bp_work(arena,p)+first*n;
    uint2 best = uint2(0,p.v[1]);
    threadgroup BPStage stage;
    if (T < 8u) {
        for (uint i = pos.x; i < count; i += p.v[5]) {
            uint entry = queue[i], tile = entry>>8u;
            bp_project<true>(stage,x,codes,meta,p,lane,tile,first,entry&255u,false);
            if (lane < 8u && (entry & (1u<<lane))) {
                uint key = argmax_sort_key(stage.scores[lane]);
                best = bp_best(best,uint2(key,tile*8u+lane));
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        best = bp_reduce(best);
    } else {
        uint r = lane>>2, col = (lane&3u)*2u;
        uint length = *bp_counter(arena,pos.y,r);
        for (uint i = pos.x; i < count; i += p.v[5]) {
            uint entry = i < length ? queue[r*n+i] : 0u;
            bp_project<true,true>(stage,x,codes,meta,p,lane,entry,first,0u,true);
            // Four lanes per token, two adjacent columns per lane. Only
            // the token/row pairs surviving the bound join the reduction.
            for (uint j = 0; j < 2u; ++j) {
                uint item = simd_shuffle(entry,ushort((col+j)*4u));
                if (item & (1u<<r)) {
                    uint key = argmax_sort_key(stage.scores[lane*2u+j]);
                    best = bp_best(best,uint2(key,(item>>8u)*8u+col+j));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        best = bp_best(best,simd_shuffle_xor(best,1));
        best = bp_best(best,simd_shuffle_xor(best,2));
        first += r;
        if (first >= T || (lane&3u)) return;
    }
    if (T >= 8u || !lane) {
        device uint *parts = bp_partial(arena,first,p);
        parts[pos.x] = best.x;
        parts[p.v[5]+pos.x] = best.y;
    }
}

kernel void bitplane_final(device float *out [[buffer(0)]], device uint *arena [[buffer(1)]],
                           device float *diag [[buffer(2)]], constant Params &p [[buffer(8)]],
                           uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    arena = bp_workspace(arena,p);
    device uint *s = bp_state(arena,t,p);
    device const uint *parts = bp_partial(arena,t,p);
    uint count = min(bp_jobs(arena,t,p,lane),p.v[5]);
    uint2 best = uint2(s[12],s[13]);
    for (uint i = tid; i < count; i += 256u)
        best = bp_best(best,uint2(parts[i],parts[p.v[5]+i]));
    best = bp_reduce(best);
    threadgroup uint2 partial[8];
    if (!lane) partial[sg] = best;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!sg) {
        best = bp_reduce(lane < 8u ? partial[lane] : uint2(0,p.v[1]));
        if (!lane) {
            out[t] = best.x == 0xffffffffu || !best.x ? NAN : float(best.y);
            if (p.v[7]) {
                diag[3u*t] = float(s[11]);
                diag[3u*t+1u] = float(s[10]);
                diag[3u*t+2u] = float(s[9]);
            }
        }
    }
}
