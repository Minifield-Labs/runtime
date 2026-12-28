// Fused and vectorized SM 86 kernels:
// - rms_norm_warp / rms_norm_warp32
// - add_rms_norm_warp / rms_norm_add_warp (sandwich post-norm + residual add)
// - qk_norm_rope_warp (D in {32, 64, 96, 128}, zero SMEM, zero barriers)
// - causal_conv_fused (T=1 in-place gated short conv + history shift, zero scratch)
// - layer_norm_warp (register-cached float4 two-pass LayerNorm)
// - sigmoid_gate_heads_vec4, gelu_vec4, silu_vec4, add_bias_vec4
// - conv2d_3x3_stride2_tiled (17x17 SMEM halo-tiled standard & depthwise Conv2d)

// Params: [rows, width, epsilon_bits]. Grid: (rows, 1, 1), Block: (32, 1, 1).
extern "C" __global__ void rms_norm_warp32(
    float* out,
    const float* in,
    const float* weights,
    Params p
) {
    unsigned int row = blockIdx.x;
    unsigned int width = p.v[1];
    unsigned int lane = threadIdx.x & 31u;
    const float* row_in = in + row * width;
    float* row_out = out + row * width;
    float eps = __uint_as_float(p.v[2]);

    float sum = 0.0f;
    for (unsigned int col = lane; col < width; col += 32u) {
        float v = row_in[col];
        sum += v * v;
    }
    float total = warp_sum(sum);
    float inv_rms = rsqrtf(total / static_cast<float>(width) + eps);
    for (unsigned int col = lane; col < width; col += 32u) {
        row_out[col] = row_in[col] * inv_rms * weights[col];
    }
}

// Params: [rows, width, epsilon_bits]. Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void rms_norm_warp(
    float* out,
    const float* in,
    const float* weights,
    Params p
) {
    unsigned int row = blockIdx.x;
    unsigned int width = p.v[1];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    float eps = __uint_as_float(p.v[2]);

    const float* row_in = in + row * width;
    float* row_out = out + row * width;
    __shared__ float partials[8];

    // Fast register-cached path for width <= 2048 and multiple of 4 (covers H=768, 1024, 2048).
    if (width <= 2048u && (width & 3u) == 0u) {
        unsigned int width4 = width >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        const float4* w4 = reinterpret_cast<const float4*>(weights);
        float4* out4 = reinterpret_cast<float4*>(row_out);
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sum = 0.0f;
        if (tid < width4) {
            v0 = in4[tid];
            sum += (v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w);
        }
        if (tid + 256u < width4) {
            v1 = in4[tid + 256u];
            sum += (v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w);
        }
        sum = warp_sum(sum);
        if (lane == 0u) partials[warp] = sum;
        __syncthreads();
        float total = warp_sum(lane < 8u ? partials[lane] : 0.0f);
        float inv_rms = rsqrtf(total / static_cast<float>(width) + eps);
        if (tid < width4) {
            float4 w = w4[tid];
            out4[tid] = make_float4(v0.x * inv_rms * w.x, v0.y * inv_rms * w.y,
                                    v0.z * inv_rms * w.z, v0.w * inv_rms * w.w);
        }
        if (tid + 256u < width4) {
            float4 w = w4[tid + 256u];
            out4[tid + 256u] = make_float4(v1.x * inv_rms * w.x, v1.y * inv_rms * w.y,
                                           v1.z * inv_rms * w.z, v1.w * inv_rms * w.w);
        }
        return;
    }

    float sum = 0.0f;
    if ((width & 3u) == 0u) {
        unsigned int width4 = width >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        for (unsigned int col = tid; col < width4; col += 256u) {
            float4 v = in4[col];
            sum += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
    } else {
        for (unsigned int col = tid; col < width; col += 256u) {
            float v = row_in[col];
            sum += v * v;
        }
    }
    sum = warp_sum(sum);
    if (lane == 0u) partials[warp] = sum;
    __syncthreads();
    float total = warp_sum(lane < 8u ? partials[lane] : 0.0f);
    float inv_rms = rsqrtf(total / static_cast<float>(width) + eps);
    if ((width & 3u) == 0u) {
        unsigned int width4 = width >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        const float4* w4 = reinterpret_cast<const float4*>(weights);
        float4* out4 = reinterpret_cast<float4*>(row_out);
        for (unsigned int col = tid; col < width4; col += 256u) {
            float4 v = in4[col];
            float4 w = w4[col];
            out4[col] = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                    v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        }
    } else {
        for (unsigned int col = tid; col < width; col += 256u) {
            row_out[col] = row_in[col] * inv_rms * weights[col];
        }
    }
}

// Params: [rows, width, epsilon_bits]. Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void add_rms_norm_warp(
    float* sum_out,
    float* normed_out,
    const float* left,
    const float* right,
    const float* weights,
    Params p
) {
    unsigned int row = blockIdx.x;
    unsigned int width = p.v[1];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    float eps = __uint_as_float(p.v[2]);

    const float* l_row = left + row * width;
    const float* r_row = right + row * width;
    float* s_row = sum_out + row * width;
    float* n_row = normed_out + row * width;
    __shared__ float partials[8];

    if (width <= 2048u && (width & 3u) == 0u) {
        unsigned int width4 = width >> 2;
        const float4* l4 = reinterpret_cast<const float4*>(l_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        const float4* w4 = reinterpret_cast<const float4*>(weights);
        float4* s4 = reinterpret_cast<float4*>(s_row);
        float4* n4 = reinterpret_cast<float4*>(n_row);
        float4 s0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 s1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq = 0.0f;
        if (tid < width4) {
            float4 a = l4[tid];
            float4 b = r4[tid];
            s0 = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            s4[tid] = s0;
            sq += (s0.x * s0.x + s0.y * s0.y) + (s0.z * s0.z + s0.w * s0.w);
        }
        if (tid + 256u < width4) {
            float4 a = l4[tid + 256u];
            float4 b = r4[tid + 256u];
            s1 = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
            s4[tid + 256u] = s1;
            sq += (s1.x * s1.x + s1.y * s1.y) + (s1.z * s1.z + s1.w * s1.w);
        }
        sq = warp_sum(sq);
        if (lane == 0u) partials[warp] = sq;
        __syncthreads();
        float total = warp_sum(lane < 8u ? partials[lane] : 0.0f);
        float inv_rms = rsqrtf(total / static_cast<float>(width) + eps);
        if (tid < width4) {
            float4 w = w4[tid];
            n4[tid] = make_float4(s0.x * inv_rms * w.x, s0.y * inv_rms * w.y,
                                  s0.z * inv_rms * w.z, s0.w * inv_rms * w.w);
        }
        if (tid + 256u < width4) {
            float4 w = w4[tid + 256u];
            n4[tid + 256u] = make_float4(s1.x * inv_rms * w.x, s1.y * inv_rms * w.y,
                                         s1.z * inv_rms * w.z, s1.w * inv_rms * w.w);
        }
        return;
    }

    float sq = 0.0f;
    for (unsigned int col = tid; col < width; col += 256u) {
        float s = l_row[col] + r_row[col];
        s_row[col] = s;
        sq += s * s;
    }
    sq = warp_sum(sq);
    if (lane == 0u) partials[warp] = sq;
    __syncthreads();
    float total = warp_sum(lane < 8u ? partials[lane] : 0.0f);
    float inv_rms = rsqrtf(total / static_cast<float>(width) + eps);
    for (unsigned int col = tid; col < width; col += 256u) {
        n_row[col] = s_row[col] * inv_rms * weights[col];
    }
}

// Params: [rows, width, epsilon_bits]. Grid: (rows, 1, 1), Block: (256, 1, 1).
// Sandwich post-norm + residual add: out = residual + rms_norm(in, weights, eps).
extern "C" __global__ void rms_norm_add_warp(
    float* out,
    const float* residual,
    const float* in,
    const float* weights,
    Params p
) {
    unsigned int row = blockIdx.x;
    unsigned int width = p.v[1];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    float eps = __uint_as_float(p.v[2]);

    const float* r_row = residual + row * width;
    const float* i_row = in + row * width;
    float* o_row = out + row * width;
    __shared__ float partials[8];

    if (width <= 2048u && (width & 3u) == 0u) {
        unsigned int width4 = width >> 2;
        const float4* i4 = reinterpret_cast<const float4*>(i_row);
        const float4* r4 = reinterpret_cast<const float4*>(r_row);
        const float4* w4 = reinterpret_cast<const float4*>(weights);
        float4* o4 = reinterpret_cast<float4*>(o_row);
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sq = 0.0f;
        if (tid < width4) {
            v0 = i4[tid];
            sq += (v0.x * v0.x + v0.y * v0.y) + (v0.z * v0.z + v0.w * v0.w);
        }
        if (tid + 256u < width4) {
            v1 = i4[tid + 256u];
            sq += (v1.x * v1.x + v1.y * v1.y) + (v1.z * v1.z + v1.w * v1.w);
        }
        sq = warp_sum(sq);
        if (lane == 0u) partials[warp] = sq;
        __syncthreads();
        float total = warp_sum(lane < 8u ? partials[lane] : 0.0f);
        float inv_rms = rsqrtf(total / static_cast<float>(width) + eps);
        if (tid < width4) {
            float4 r = r4[tid];
            float4 w = w4[tid];
            o4[tid] = make_float4(r.x + v0.x * inv_rms * w.x, r.y + v0.y * inv_rms * w.y,
                                  r.z + v0.z * inv_rms * w.z, r.w + v0.w * inv_rms * w.w);
        }
        if (tid + 256u < width4) {
            float4 r = r4[tid + 256u];
            float4 w = w4[tid + 256u];
            o4[tid + 256u] = make_float4(r.x + v1.x * inv_rms * w.x, r.y + v1.y * inv_rms * w.y,
                                         r.z + v1.z * inv_rms * w.z, r.w + v1.w * inv_rms * w.w);
        }
        return;
    }

    float sq = 0.0f;
    for (unsigned int col = tid; col < width; col += 256u) {
        float v = i_row[col];
        sq += v * v;
    }
    sq = warp_sum(sq);
    if (lane == 0u) partials[warp] = sq;
    __syncthreads();
    float total = warp_sum(lane < 8u ? partials[lane] : 0.0f);
    float inv_rms = rsqrtf(total / static_cast<float>(width) + eps);
    for (unsigned int col = tid; col < width; col += 256u) {
        o_row[col] = r_row[col] + i_row[col] * inv_rms * weights[col];
    }
}

// Params: [tokens, q_heads, kv_heads, head_dim, epsilon_bits].
// Grid: (q_heads + kv_heads, tokens, 1), Block: (32, 1, 1).
// Zero SMEM, zero barriers for D in {32, 64, 96, 128} with full & partial zero-tail RoPE.
__device__ __forceinline__ void qk_norm_rope_warp_impl(
    float* query_out,
    float* key_out,
    const float* query,
    const float* key,
    const float* q_weight,
    const float* k_weight,
    const float* table,
    unsigned int table_rows,
    Params p
) {
    unsigned int q_heads = p.v[1];
    unsigned int kv_heads = p.v[2];
    unsigned int head_dim = p.v[3];
    float eps = __uint_as_float(p.v[4]);

    unsigned int head_idx = blockIdx.x;
    unsigned int token = blockIdx.y;
    unsigned int lane = threadIdx.x & 31u;
    bool is_query = head_idx < q_heads;
    unsigned int row = is_query ? (token * q_heads + head_idx)
                                : (token * kv_heads + (head_idx - q_heads));
    const float* row_in = (is_query ? query : key) + row * head_dim;
    float* row_out = (is_query ? query_out : key_out) + row * head_dim;
    const float* w = is_query ? q_weight : k_weight;

    unsigned int half_dim = head_dim >> 1;
    unsigned int table_base = token * half_dim;
    unsigned int sin_offset = table_rows * half_dim;

    if (head_dim == 64u) {
        float x0 = row_in[lane];
        float x1 = row_in[lane + 32u];
        float total = warp_sum(x0 * x0 + x1 * x1);
        float inv_rms = rsqrtf(total / 64.0f + eps);
        float n0 = x0 * inv_rms * w[lane];
        float n1 = x1 * inv_rms * w[lane + 32u];
        float c = table[table_base + lane];
        float s = table[sin_offset + table_base + lane];
        row_out[lane] = n0 * c - n1 * s;
        row_out[lane + 32u] = n1 * c + n0 * s;
    } else if (head_dim == 32u) {
        float x0 = lane < 16u ? row_in[lane] : 0.0f;
        float x1 = lane < 16u ? row_in[lane + 16u] : 0.0f;
        float total = warp_sum(x0 * x0 + x1 * x1);
        float inv_rms = rsqrtf(total / 32.0f + eps);
        if (lane < 16u) {
            float n0 = x0 * inv_rms * w[lane];
            float n1 = x1 * inv_rms * w[lane + 16u];
            float c = table[table_base + lane];
            float s = table[sin_offset + table_base + lane];
            row_out[lane] = n0 * c - n1 * s;
            row_out[lane + 16u] = n1 * c + n0 * s;
        }
    } else if (head_dim == 96u) {
        float x0 = row_in[lane];
        float x1 = row_in[lane + 32u];
        float x2 = row_in[lane + 64u];
        float total = warp_sum(x0 * x0 + x1 * x1 + x2 * x2);
        float inv_rms = rsqrtf(total / 96.0f + eps);
        float n0 = x0 * inv_rms * w[lane];
        float n1 = x1 * inv_rms * w[lane + 32u];
        float n2 = x2 * inv_rms * w[lane + 64u];
        float partner_n1 = __shfl_sync(0xffffffffu, n1, lane ^ 16u);
        float partner_n2 = __shfl_sync(0xffffffffu, n2, lane ^ 16u);
        // Pair (lane, lane + 48) for lane in 0..32.
        float b0 = (lane < 16u) ? partner_n1 : partner_n2;
        float c0 = table[table_base + lane];
        float s0 = table[sin_offset + table_base + lane];
        row_out[lane] = n0 * c0 - b0 * s0;
        row_out[lane + 48u] = b0 * c0 + n0 * s0;
        // Pair (lane + 32, lane + 80) for lane in 0..16.
        if (lane < 16u) {
            float c1 = table[table_base + lane + 32u];
            float s1 = table[sin_offset + table_base + lane + 32u];
            row_out[lane + 32u] = n1 * c1 - partner_n2 * s1;
            row_out[lane + 80u] = partner_n2 * c1 + n1 * s1;
        }
    } else {
        // head_dim == 128: two pairs per lane: (lane, lane+64) and (lane+32, lane+96).
        float x0a = row_in[lane];
        float x1a = row_in[lane + 64u];
        float x0b = row_in[lane + 32u];
        float x1b = row_in[lane + 96u];
        float total = warp_sum((x0a * x0a + x1a * x1a) + (x0b * x0b + x1b * x1b));
        float inv_rms = rsqrtf(total / 128.0f + eps);

        float n0a = x0a * inv_rms * w[lane];
        float n1a = x1a * inv_rms * w[lane + 64u];
        float ca = table[table_base + lane];
        float sa = table[sin_offset + table_base + lane];
        row_out[lane] = n0a * ca - n1a * sa;
        row_out[lane + 64u] = n1a * ca + n0a * sa;

        float n0b = x0b * inv_rms * w[lane + 32u];
        float n1b = x1b * inv_rms * w[lane + 96u];
        float cb = table[table_base + lane + 32u];
        float sb = table[sin_offset + table_base + lane + 32u];
        row_out[lane + 32u] = n0b * cb - n1b * sb;
        row_out[lane + 96u] = n1b * cb + n0b * sb;
    }
}

extern "C" __global__ void qk_norm_rope_warp(
    float* query_out,
    float* key_out,
    const float* query,
    const float* key,
    const float* q_weight,
    const float* k_weight,
    const float* table,
    Params p
) {
    qk_norm_rope_warp_impl(query_out, key_out, query, key, q_weight, k_weight, table, p.v[0], p);
}

// Params: [hidden, width]. Fused T=1 in-place causal gated short-conv + history shift.
// Each thread owns one channel exclusively across all history taps -> zero scratch, zero copy.
extern "C" __global__ void causal_conv_fused(
    float* out,
    float* history,
    const float* projection,
    const float* weights,
    Params p
) {
    unsigned int col = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int hidden = p.v[0];
    unsigned int width = p.v[1];
    if (col >= hidden) return;

    float b_cur = projection[col];
    float c_cur = projection[hidden + col];
    float x_cur = projection[2u * hidden + col];
    float cur_gated = b_cur * x_cur;

    float sum = 0.0f;
    for (unsigned int tap = 0u; tap + 1u < width; tap++) {
        float h = history[tap * hidden + col];
        sum += h * weights[col * width + tap];
        if (tap > 0u) {
            history[(tap - 1u) * hidden + col] = h;
        }
    }
    sum += cur_gated * weights[col * width + (width - 1u)];
    if (width > 1u) {
        history[(width - 2u) * hidden + col] = cur_gated;
    }
    out[col] = sum * c_cur;
}

// Params: [rows, width, epsilon_bits]. Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void layer_norm_warp(
    float* out,
    const float* in,
    const float* weight,
    const float* bias,
    Params p
) {
    unsigned int row = blockIdx.x;
    unsigned int width = p.v[1];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;
    float eps = __uint_as_float(p.v[2]);

    const float* row_in = in + row * width;
    float* row_out = out + row * width;
    __shared__ float partials[8];

    if (width <= 2048u && (width & 3u) == 0u) {
        unsigned int width4 = width >> 2;
        const float4* in4 = reinterpret_cast<const float4*>(row_in);
        const float4* w4 = reinterpret_cast<const float4*>(weight);
        const float4* b4 = reinterpret_cast<const float4*>(bias);
        float4* out4 = reinterpret_cast<float4*>(row_out);
        float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float4 v1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        float sum = 0.0f;
        if (tid < width4) {
            v0 = in4[tid];
            sum += (v0.x + v0.y) + (v0.z + v0.w);
        }
        if (tid + 256u < width4) {
            v1 = in4[tid + 256u];
            sum += (v1.x + v1.y) + (v1.z + v1.w);
        }
        sum = warp_sum(sum);
        if (lane == 0u) partials[warp] = sum;
        __syncthreads();
        float mean = warp_sum(lane < 8u ? partials[lane] : 0.0f) / static_cast<float>(width);

        float var_sum = 0.0f;
        if (tid < width4) {
            float dx = v0.x - mean, dy = v0.y - mean, dz = v0.z - mean, dw = v0.w - mean;
            var_sum += (dx * dx + dy * dy) + (dz * dz + dw * dw);
        }
        if (tid + 256u < width4) {
            float dx = v1.x - mean, dy = v1.y - mean, dz = v1.z - mean, dw = v1.w - mean;
            var_sum += (dx * dx + dy * dy) + (dz * dz + dw * dw);
        }
        var_sum = warp_sum(var_sum);
        __syncthreads();
        if (lane == 0u) partials[warp] = var_sum;
        __syncthreads();
        float inv_std = rsqrtf(warp_sum(lane < 8u ? partials[lane] : 0.0f) / static_cast<float>(width) + eps);

        if (tid < width4) {
            float4 w = w4[tid];
            float4 b = b4[tid];
            out4[tid] = make_float4(
                (v0.x - mean) * inv_std * w.x + b.x,
                (v0.y - mean) * inv_std * w.y + b.y,
                (v0.z - mean) * inv_std * w.z + b.z,
                (v0.w - mean) * inv_std * w.w + b.w
            );
        }
        if (tid + 256u < width4) {
            float4 w = w4[tid + 256u];
            float4 b = b4[tid + 256u];
            out4[tid + 256u] = make_float4(
                (v1.x - mean) * inv_std * w.x + b.x,
                (v1.y - mean) * inv_std * w.y + b.y,
                (v1.z - mean) * inv_std * w.z + b.z,
                (v1.w - mean) * inv_std * w.w + b.w
            );
        }
        return;
    }

    float sum = 0.0f;
    for (unsigned int col = tid; col < width; col += 256u) {
        sum += row_in[col];
    }
    sum = warp_sum(sum);
    if (lane == 0u) partials[warp] = sum;
    __syncthreads();
    float mean = warp_sum(lane < 8u ? partials[lane] : 0.0f) / static_cast<float>(width);

    float var_sum = 0.0f;
    for (unsigned int col = tid; col < width; col += 256u) {
        float diff = row_in[col] - mean;
        var_sum += diff * diff;
    }
    var_sum = warp_sum(var_sum);
    __syncthreads();
    if (lane == 0u) partials[warp] = var_sum;
    __syncthreads();
    float inv_std = rsqrtf(warp_sum(lane < 8u ? partials[lane] : 0.0f) / static_cast<float>(width) + eps);

    for (unsigned int col = tid; col < width; col += 256u) {
        row_out[col] = (row_in[col] - mean) * inv_std * weight[col] + bias[col];
    }
}

// Params: [tokens, heads, head_dim4]. Vectorized float4 per-head sigmoid gate.
extern "C" __global__ void sigmoid_gate_heads_vec4(
    float* out,
    const float* in,
    const float* gate,
    Params p
) {
    unsigned int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int head_dim4 = p.v[2];
    unsigned int total4 = p.v[0] * p.v[1] * head_dim4;
    if (idx4 >= total4) return;
    unsigned int head_row = idx4 / head_dim4;
    float s = sigmoid_fn(gate[head_row]);
    float4 v = reinterpret_cast<const float4*>(in)[idx4];
    reinterpret_cast<float4*>(out)[idx4] = make_float4(v.x * s, v.y * s, v.z * s, v.w * s);
}

// Params: [rows, width4]. Vectorized float4 bias add.
extern "C" __global__ void add_bias_vec4(
    float* out,
    const float* in,
    const float* bias,
    Params p
) {
    unsigned int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int width4 = p.v[1];
    if (idx4 >= p.v[0] * width4) return;
    float4 v = reinterpret_cast<const float4*>(in)[idx4];
    float4 b = reinterpret_cast<const float4*>(bias)[idx4 % width4];
    reinterpret_cast<float4*>(out)[idx4] = make_float4(v.x + b.x, v.y + b.y, v.z + b.z, v.w + b.w);
}

// Params: [elements4]. Vectorized float4 exact-erf GELU.
extern "C" __global__ void gelu_vec4(
    float* out,
    const float* in,
    Params p
) {
    unsigned int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= p.v[0]) return;
    float4 v = reinterpret_cast<const float4*>(in)[idx4];
    constexpr float INV_SQRT2 = 0.70710678118654752440f;
    reinterpret_cast<float4*>(out)[idx4] = make_float4(
        0.5f * v.x * (1.0f + erff(v.x * INV_SQRT2)),
        0.5f * v.y * (1.0f + erff(v.y * INV_SQRT2)),
        0.5f * v.z * (1.0f + erff(v.z * INV_SQRT2)),
        0.5f * v.w * (1.0f + erff(v.w * INV_SQRT2))
    );
}

// Params: [elements4]. Vectorized float4 SiLU.
extern "C" __global__ void silu_vec4(
    float* out,
    const float* in,
    Params p
) {
    unsigned int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx4 >= p.v[0]) return;
    float4 v = reinterpret_cast<const float4*>(in)[idx4];
    reinterpret_cast<float4*>(out)[idx4] = make_float4(
        silu_fn(v.x), silu_fn(v.y), silu_fn(v.z), silu_fn(v.w)
    );
}

// Params: [in_channels,out_channels,height,width,out_height,out_width,depthwise,silu].
// Grid: (ceil(out_w/8), ceil(out_h/8), out_c), Block: (8, 8, 1).
// 17x17 shared-memory halo tile per input channel -> zero global bounds checks inside 3x3 loop.
extern "C" __global__ void conv2d_3x3_stride2_tiled(
    float* out,
    const float* in,
    const float* weight,
    const float* bias,
    Params p
) {
    unsigned int in_c = p.v[0];
    unsigned int height = p.v[2];
    unsigned int width = p.v[3];
    unsigned int out_h = p.v[4];
    unsigned int out_w = p.v[5];
    bool depthwise = p.v[6] != 0u;
    bool apply_silu = p.v[7] != 0u;

    unsigned int tx = threadIdx.x;
    unsigned int ty = threadIdx.y;
    unsigned int tid = ty * 8u + tx;
    unsigned int ow_base = blockIdx.x * 8u;
    unsigned int oh_base = blockIdx.y * 8u;
    unsigned int oc = blockIdx.z;
    unsigned int ow = ow_base + tx;
    unsigned int oh = oh_base + ty;

    __shared__ float tile[17][17];
    int ih_origin = static_cast<int>(oh_base) * 2 - 1;
    int iw_origin = static_cast<int>(ow_base) * 2 - 1;

    unsigned int c_start = depthwise ? oc : 0u;
    unsigned int c_end = depthwise ? (oc + 1u) : in_c;

    float acc = bias[oc];
    for (unsigned int ic = c_start; ic < c_end; ic++) {
        const float* in_plane = in + ic * height * width;
        for (unsigned int idx = tid; idx < 289u; idx += 64u) {
            unsigned int sy = idx / 17u;
            unsigned int sx = idx % 17u;
            int ih = ih_origin + static_cast<int>(sy);
            int iw = iw_origin + static_cast<int>(sx);
            float val = 0.0f;
            if (ih >= 0 && ih < static_cast<int>(height) && iw >= 0 && iw < static_cast<int>(width)) {
                val = in_plane[static_cast<unsigned int>(ih) * width + static_cast<unsigned int>(iw)];
            }
            tile[sy][sx] = val;
        }
        __syncthreads();

        if (oh < out_h && ow < out_w) {
            const float* w_ptr = depthwise
                ? (weight + oc * 9u)
                : (weight + (oc * in_c + ic) * 9u);
            unsigned int sy0 = ty * 2u;
            unsigned int sx0 = tx * 2u;
            acc += tile[sy0 + 0u][sx0 + 0u] * w_ptr[0]
                 + tile[sy0 + 0u][sx0 + 1u] * w_ptr[1]
                 + tile[sy0 + 0u][sx0 + 2u] * w_ptr[2]
                 + tile[sy0 + 1u][sx0 + 0u] * w_ptr[3]
                 + tile[sy0 + 1u][sx0 + 1u] * w_ptr[4]
                 + tile[sy0 + 1u][sx0 + 2u] * w_ptr[5]
                 + tile[sy0 + 2u][sx0 + 0u] * w_ptr[6]
                 + tile[sy0 + 2u][sx0 + 1u] * w_ptr[7]
                 + tile[sy0 + 2u][sx0 + 2u] * w_ptr[8];
        }
        if (ic + 1u < c_end) {
            __syncthreads();
        }
    }

    if (oh < out_h && ow < out_w) {
        if (apply_silu) acc = silu_fn(acc);
        out[(oc * out_h + oh) * out_w + ow] = acc;
    }
}
