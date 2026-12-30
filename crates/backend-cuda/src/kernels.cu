// Independent native CUDA baseline compiled via NVRTC with zero external headers.
// Host validation bounds every allocation, shape product, and selector before launch.

struct Params {
    unsigned int v[16];
};

__device__ __constant__ float NF4[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};

__device__ __forceinline__ float cuda_nan() { return __int_as_float(0x7fc00000); }
__device__ __forceinline__ float cuda_neg_inf() { return __int_as_float(0xff800000); }
__device__ __forceinline__ bool cuda_isfinite(float x) {
    return (__float_as_uint(x) & 0x7f800000u) != 0x7f800000u;
}
__device__ __forceinline__ float silu_fn(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_fn(float x) { return 1.0f / (1.0f + expf(-x)); }

// Canonical matrices may span more than 4 GiB even when each dimension fits u32.
__device__ constexpr unsigned long long row_offset(unsigned int row, unsigned int stride) {
    return static_cast<unsigned long long>(row) * stride;
}

// Formats: 0 = 4 ternary codes/byte (LSB first), 1 = 2 NF4 codes/byte,
// 2 = signed two's-complement INT8. All use one scale per 128 weights.
__device__ __forceinline__ float decode_weight(
    const unsigned char* codes,
    const float* scales,
    unsigned int row,
    unsigned int column,
    unsigned int width,
    unsigned int format
) {
    unsigned int code;
    float decoded;
    if (format == 0u) {
        code = (codes[row * (width / 4u) + column / 4u] >> (2u * (column % 4u))) & 3u;
        decoded = static_cast<float>(static_cast<int>(code) - 1);
    } else if (format == 1u) {
        code = (codes[row * (width / 2u) + column / 2u] >> (4u * (column % 2u))) & 15u;
        decoded = NF4[code];
    } else {
        code = codes[row * width + column];
        decoded = static_cast<float>(code < 128u ? static_cast<int>(code) : static_cast<int>(code) - 256);
    }
    return decoded * scales[row * (width / 128u) + column / 128u];
}

// Params: [elements, operation: 0=add, 1=multiply, 2=SwiGLU, 3=scaled add, scale].
extern "C" __global__ void elementwise(
    float* out,
    const float* a,
    const float* b,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= p.v[0]) return;
    if (p.v[1] == 0u) out[index] = a[index] + b[index];
    else if (p.v[1] == 1u) out[index] = a[index] * b[index];
    else if (p.v[1] == 2u) out[index] = silu_fn(a[index]) * b[index];
    else out[index] = a[index] + __uint_as_float(p.v[2]) * b[index];
}

// Params: [rows,columns,dest_row,dest_stride,dest_col,source_row,source_stride,source_col].
extern "C" __global__ void rect_copy(
    float* out,
    const float* in,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int columns = p.v[1];
    if (index >= p.v[0] * columns) return;
    unsigned int row = index / columns;
    unsigned int column = index % columns;
    out[(row + p.v[2]) * p.v[3] + column + p.v[4]] =
        in[(row + p.v[5]) * p.v[6] + column + p.v[7]];
}

// Params: [selected_rows,width,table_rows].
__device__ __forceinline__ void gather_impl(
    float* out,
    const float* in,
    const float* ids,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int width = p.v[1];
    if (index >= p.v[0] * width) return;
    float raw = ids[index / width];
    if (!cuda_isfinite(raw) || raw < 0.0f || raw >= 4294967296.0f) {
        out[index] = cuda_nan();
        return;
    }
    unsigned int row = static_cast<unsigned int>(raw);
    out[index] = (raw != static_cast<float>(row) || row >= p.v[2])
        ? cuda_nan()
        : in[row * width + index % width];
}

extern "C" __global__ void gather(
    float* out,
    const float* in,
    const float* ids,
    Params p
) {
    gather_impl(out, in, ids, p);
}

// Params: [rows,selected_columns,input_width].
extern "C" __global__ void columns(
    float* out,
    const float* in,
    const unsigned int* ids,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int cols = p.v[1];
    if (index < p.v[0] * cols) {
        out[index] = in[(index / cols) * p.v[2] + ids[index % cols]];
    }
}

// Params: [rows,width,masked].
extern "C" __global__ void argmax_rows(
    float* out,
    const float* in,
    const unsigned int* mask,
    Params p
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= p.v[0]) return;
    unsigned int best = 0u;
    float maximum = cuda_neg_inf();
    bool found = false;
    unsigned int width = p.v[1];
    bool masked = p.v[2] != 0u;
    for (unsigned int column = 0u; column < width; column++) {
        if (masked && !(mask[column / 32u] & (1u << (column % 32u)))) continue;
        float value = in[row_offset(row, width) + column];
        if (!cuda_isfinite(value)) {
            out[row] = cuda_nan();
            return;
        }
        if (!found || value > maximum) {
            found = true;
            maximum = value;
            best = column;
        }
    }
    out[row] = found ? static_cast<float>(best) : cuda_nan();
}

// Params: [tokens,output_rows,input_width].
extern "C" __global__ void dense_linear(
    float* out,
    const float* in,
    const float* weights,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    if (index >= p.v[0] * rows) return;
    unsigned int token = index / rows;
    unsigned int row = index % rows;
    float sum = 0.0f;
    const float* in_row = in + token * width;
    const float* w_row = weights + row * width;
    for (unsigned int column = 0u; column < width; column++) {
        sum += in_row[column] * w_row[column];
    }
    out[index] = sum;
}

// Params: [selected_rows,width,table_rows,format]. One thread decodes one packed byte.
__device__ __forceinline__ void packed_gather_impl(
    float* out,
    const unsigned char* codes,
    const float* scales,
    const float* ids,
    Params p
) {
    unsigned long long index = row_offset(blockIdx.x, blockDim.x) + threadIdx.x;
    unsigned int width = p.v[1];
    unsigned int format = p.v[3];
    unsigned int per_byte = (format == 0u) ? 4u : ((format == 1u) ? 2u : 1u);
    unsigned int bytes_per_row = width / per_byte;
    if (index >= row_offset(p.v[0], bytes_per_row)) return;
    unsigned int out_row = index / bytes_per_row;
    unsigned int byte_col = index % bytes_per_row;
    unsigned int col_base = byte_col * per_byte;
    float* dst = out + row_offset(out_row, width) + col_base;

    float raw = ids[out_row];
    if (!cuda_isfinite(raw) || raw < 0.0f || raw >= 4294967296.0f) {
        for (unsigned int c = 0u; c < per_byte; c++) dst[c] = cuda_nan();
        return;
    }
    unsigned int src_row = static_cast<unsigned int>(raw);
    if (raw != static_cast<float>(src_row) || src_row >= p.v[2]) {
        for (unsigned int c = 0u; c < per_byte; c++) dst[c] = cuda_nan();
        return;
    }
    unsigned char packed = codes[row_offset(src_row, bytes_per_row) + byte_col];
    float scale = scales[row_offset(src_row, width / 128u) + col_base / 128u];
    if (format == 0u) {
        dst[0] = static_cast<float>(static_cast<int>(packed & 3u) - 1) * scale;
        dst[1] = static_cast<float>(static_cast<int>((packed >> 2u) & 3u) - 1) * scale;
        dst[2] = static_cast<float>(static_cast<int>((packed >> 4u) & 3u) - 1) * scale;
        dst[3] = static_cast<float>(static_cast<int>((packed >> 6u) & 3u) - 1) * scale;
    } else if (format == 1u) {
        dst[0] = NF4[packed & 15u] * scale;
        dst[1] = NF4[(packed >> 4u) & 15u] * scale;
    } else {
        dst[0] = static_cast<float>(packed < 128u ? static_cast<int>(packed) : static_cast<int>(packed) - 256) * scale;
    }
}

extern "C" __global__ void packed_gather(
    float* out,
    const unsigned char* codes,
    const float* scales,
    const float* ids,
    Params p
) {
    packed_gather_impl(out, codes, scales, ids, p);
}

// Params: [tokens,output_rows,input_width,format,fused_activation].
extern "C" __global__ void packed_linear(
    float* out,
    const float* in,
    const unsigned char* codes,
    const float* scales,
    const float* up,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    if (index >= p.v[0] * rows) return;
    unsigned int token = index / rows;
    unsigned int row = index % rows;
    unsigned int format = p.v[3];
    bool fused = p.v[4] != 0u;
    float sum = 0.0f;
    for (unsigned int column = 0u; column < width; column++) {
        float activation = in[token * width + column];
        if (fused) activation = silu_fn(activation) * up[token * width + column];
        sum += activation * decode_weight(codes, scales, row, column, width, format);
    }
    out[index] = sum;
}

// Params: [tokens,output_rows,input_width,format_a,format_b,fused_epilogue].
extern "C" __global__ void packed_pair(
    float* out_a,
    float* out_b,
    const float* in,
    const unsigned char* codes_a,
    const float* scales_a,
    const unsigned char* codes_b,
    const float* scales_b,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int rows = p.v[1];
    unsigned int width = p.v[2];
    if (index >= p.v[0] * rows) return;
    unsigned int token = index / rows;
    unsigned int row = index % rows;
    unsigned int format_a = p.v[3];
    unsigned int format_b = p.v[4];
    float sum_a = 0.0f;
    float sum_b = 0.0f;
    for (unsigned int column = 0u; column < width; column++) {
        float activation = in[token * width + column];
        sum_a += activation * decode_weight(codes_a, scales_a, row, column, width, format_a);
        sum_b += activation * decode_weight(codes_b, scales_b, row, column, width, format_b);
    }
    if (p.v[5] != 0u) {
        out_a[index] = silu_fn(sum_a) * sum_b;
    } else {
        out_a[index] = sum_a;
        out_b[index] = sum_b;
    }
}

// Params: [normalization_rows,width,epsilon_bits].
extern "C" __global__ void rms_norm(
    float* out,
    const float* in,
    const float* weights,
    Params p
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int width = p.v[1];
    if (row >= p.v[0]) return;
    float sum = 0.0f;
    const float* row_in = in + row * width;
    float* row_out = out + row * width;
    for (unsigned int column = 0u; column < width; column++) {
        float value = row_in[column];
        sum += value * value;
    }
    float eps = __uint_as_float(p.v[2]);
    float inverse_rms = rsqrtf(sum / static_cast<float>(width) + eps);
    for (unsigned int column = 0u; column < width; column++) {
        row_out[column] = row_in[column] * inverse_rms * weights[column];
    }
}

// Params: [rows,width,epsilon_bits].
extern "C" __global__ void add_rms_norm(
    float* sum_out,
    float* normed_out,
    const float* left,
    const float* right,
    const float* weights,
    Params p
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int width = p.v[1];
    if (row >= p.v[0]) return;
    const float* l_row = left + row * width;
    const float* r_row = right + row * width;
    float* s_row = sum_out + row * width;
    float* n_row = normed_out + row * width;
    float sq = 0.0f;
    for (unsigned int column = 0u; column < width; column++) {
        float s = l_row[column] + r_row[column];
        s_row[column] = s;
        sq += s * s;
    }
    float eps = __uint_as_float(p.v[2]);
    float inverse_rms = rsqrtf(sq / static_cast<float>(width) + eps);
    for (unsigned int column = 0u; column < width; column++) {
        n_row[column] = s_row[column] * inverse_rms * weights[column];
    }
}

// Params: [rows,width,epsilon_bits]. Sandwich post-norm + residual add.
extern "C" __global__ void rms_norm_add(
    float* out,
    const float* residual,
    const float* in,
    const float* weights,
    Params p
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int width = p.v[1];
    if (row >= p.v[0]) return;
    const float* r_row = residual + row * width;
    const float* i_row = in + row * width;
    float* o_row = out + row * width;
    float sq = 0.0f;
    for (unsigned int column = 0u; column < width; column++) {
        float v = i_row[column];
        sq += v * v;
    }
    float eps = __uint_as_float(p.v[2]);
    float inverse_rms = rsqrtf(sq / static_cast<float>(width) + eps);
    for (unsigned int column = 0u; column < width; column++) {
        o_row[column] = r_row[column] + i_row[column] * inverse_rms * weights[column];
    }
}

// Params: [tokens,heads,head_dimension]. Host stages portable F64-to-F32 cos/sin table.
__device__ __forceinline__ void rotary_impl(
    float* out,
    const float* in,
    const float* table,
    unsigned int table_rows,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int dimension = p.v[2];
    unsigned int half_dimension = dimension / 2u;
    if (index >= p.v[0] * p.v[1] * half_dimension) return;
    unsigned int row = index / half_dimension;
    unsigned int column = index % half_dimension;
    unsigned int token = row / p.v[1];
    unsigned int table_index = token * half_dimension + column;
    float cosine = table[table_index];
    float sine = table[table_rows * half_dimension + table_index];
    float first = in[row * dimension + column];
    float second = in[row * dimension + column + half_dimension];
    out[row * dimension + column] = first * cosine - second * sine;
    out[row * dimension + column + half_dimension] = second * cosine + first * sine;
}

extern "C" __global__ void rotary(
    float* out,
    const float* in,
    const float* table,
    Params p
) {
    rotary_impl(out, in, table, p.v[0], p);
}

// Params: [pair_count, heads, head_dim, rotary_dim]. One thread owns two outputs.
extern "C" __global__ void prefix_rotary(
    float* out,
    const float* in,
    const float* table,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= p.v[0]) return;
    unsigned int row = index / (p.v[2] / 2u);
    unsigned int column = index % (p.v[2] / 2u);
    unsigned int base = row * p.v[2];
    unsigned int half_prefix = p.v[3] / 2u;
    if (column >= half_prefix) {
        unsigned int tail = base + 2u * column;
        out[tail] = in[tail];
        out[tail + 1u] = in[tail + 1u];
        return;
    }
    unsigned int offset = (row / p.v[1]) * p.v[3] + 2u * column;
    float cosine = table[offset];
    float sine = table[offset + 1u];
    unsigned int first = base + column;
    unsigned int second = first + half_prefix;
    out[first] = in[first] * cosine - in[second] * sine;
    out[second] = in[second] * cosine + in[first] * sine;
}

// Params: [tokens,q_heads,kv_heads,head_dim,epsilon_bits].
__device__ __forceinline__ void qk_norm_rope_impl(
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
    unsigned int tokens = p.v[0];
    unsigned int q_heads = p.v[1];
    unsigned int kv_heads = p.v[2];
    unsigned int head_dim = p.v[3];
    unsigned int total_heads = q_heads + kv_heads;
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tokens * total_heads) return;
    unsigned int token = idx / total_heads;
    unsigned int head_idx = idx % total_heads;
    bool is_query = head_idx < q_heads;
    unsigned int row = is_query ? (token * q_heads + head_idx)
                                : (token * kv_heads + (head_idx - q_heads));
    const float* row_in = (is_query ? query : key) + row * head_dim;
    float* row_out = (is_query ? query_out : key_out) + row * head_dim;
    const float* w = is_query ? q_weight : k_weight;

    float sq = 0.0f;
    for (unsigned int col = 0u; col < head_dim; col++) {
        float v = row_in[col];
        sq += v * v;
    }
    float eps = __uint_as_float(p.v[4]);
    float inv_rms = rsqrtf(sq / static_cast<float>(head_dim) + eps);
    unsigned int half_dim = head_dim / 2u;
    unsigned int table_base = token * half_dim;
    unsigned int sin_offset = table_rows * half_dim;
    for (unsigned int col = 0u; col < half_dim; col++) {
        float n0 = row_in[col] * inv_rms * w[col];
        float n1 = row_in[col + half_dim] * inv_rms * w[col + half_dim];
        float c = table[table_base + col];
        float s = table[sin_offset + table_base + col];
        row_out[col] = n0 * c - n1 * s;
        row_out[col + half_dim] = n1 * c + n0 * s;
    }
}

extern "C" __global__ void qk_norm_rope(
    float* query_out,
    float* key_out,
    const float* query,
    const float* key,
    const float* q_weight,
    const float* k_weight,
    const float* table,
    Params p
) {
    qk_norm_rope_impl(query_out, key_out, query, key, q_weight, k_weight, table, p.v[0], p);
}

// Params: [query_tokens,query_heads,head_dimension,kv_heads,key_tokens,cache_offset,bidirectional,window_size].
struct AttentionBounds {
    unsigned int start;
    unsigned int end;
};

__device__ __forceinline__ AttentionBounds attention_bounds(unsigned int token, const Params& p) {
    // Cross attention has independent source and target lengths.
    if (p.v[6] == 2u) return {0u, p.v[4]};
    // The validated cache offset plus query length fits in key_tokens.
    unsigned int causal_end = p.v[5] + token + 1u;
    unsigned int window = p.v[7];
    unsigned int start = window && causal_end > window ? causal_end - window : 0u;
    unsigned int end = causal_end;
    if (p.v[6] != 0u) {
        end = p.v[4];
        // Clamp before adding, even for a window of UINT_MAX.
        if (window && window < end - token) end = token + window;
    }
    return {start, end};
}

__device__ __forceinline__ void attention_impl(
    float* out,
    const float* query,
    const float* key,
    const float* value,
    float* scores,
    const unsigned int* segments,
    Params p
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tokens = p.v[0];
    unsigned int heads = p.v[1];
    unsigned int dimension = p.v[2];
    unsigned int kv_heads = p.v[3];
    unsigned int key_tokens = p.v[4];
    if (row >= tokens * heads) return;
    unsigned int token = row / heads;
    unsigned int head = row % heads;
    unsigned int kv_head = head / (heads / kv_heads);
    bool bidirectional = p.v[6] == 1u;
    AttentionBounds bounds = attention_bounds(token, p);
    if (bidirectional && segments[token] == 0u) {
        for (unsigned int column = 0u; column < dimension; column++) {
            out[row * dimension + column] = 0.0f;
        }
        return;
    }
    float scale = rsqrtf(static_cast<float>(dimension));
    float maximum = cuda_neg_inf();
    for (unsigned int source = bounds.start; source < bounds.end; source++) {
        if (bidirectional && segments[source] != segments[token]) continue;
        float score = 0.0f;
        const float* q_ptr = query + row * dimension;
        const float* k_ptr = key + (source * kv_heads + kv_head) * dimension;
        for (unsigned int column = 0u; column < dimension; column++) {
            score += q_ptr[column] * k_ptr[column];
        }
        score *= scale;
        scores[row * key_tokens + source] = score;
        maximum = fmaxf(maximum, score);
    }
    float denominator = 0.0f;
    for (unsigned int source = bounds.start; source < bounds.end; source++) {
        if (bidirectional && segments[source] != segments[token]) continue;
        float probability = expf(scores[row * key_tokens + source] - maximum);
        scores[row * key_tokens + source] = probability;
        denominator += probability;
    }
    for (unsigned int column = 0u; column < dimension; column++) {
        float sum = 0.0f;
        for (unsigned int source = bounds.start; source < bounds.end; source++) {
            if (bidirectional && segments[source] != segments[token]) continue;
            sum += scores[row * key_tokens + source]
                * value[(source * kv_heads + kv_head) * dimension + column];
        }
        out[row * dimension + column] = sum / denominator;
    }
}

extern "C" __global__ void attention(
    float* out,
    const float* query,
    const float* key,
    const float* value,
    float* scores,
    const unsigned int* segments,
    Params p
) {
    attention_impl(out, query, key, value, scores, segments, p);
}

// Causal only: one block per query head, one thread per output column.
// Tile independent dots and exponentials, but fold each tile in source order.
extern "C" __global__ void attention_ordered(
    float* out,
    const float* query,
    const float* key,
    const float* value,
    float* scores,
    const unsigned int* segments,
    Params p
) {
    constexpr unsigned int dimension = 256u;
    unsigned int row = blockIdx.x;
    unsigned int column = threadIdx.x;
    unsigned int heads = p.v[1], kv_heads = p.v[3];
    unsigned int kv_head = (row % heads) / (heads / kv_heads);
    AttentionBounds bounds = attention_bounds(row / heads, p);
    float* row_scores = scores + row * p.v[4];
    float scale = rsqrtf(static_cast<float>(dimension));

    __shared__ float q[dimension];
    __shared__ float tile[dimension];
    __shared__ float maximum;
    __shared__ float denominator;
    q[column] = query[row * dimension + column];
    if (column == 0u) {
        maximum = cuda_neg_inf();
        denominator = 0.0f;
    }
    __syncthreads();

    for (unsigned int base = bounds.start; base < bounds.end;) {
        unsigned int count = min(dimension, bounds.end - base);
        if (column < count) {
            unsigned int source = base + column;
            const float* k = key + (source * kv_heads + kv_head) * dimension;
            float score = 0.0f;
            for (unsigned int i = 0u; i < dimension; i++) {
                score += q[i] * k[i];
            }
            score *= scale;
            row_scores[source] = score;
            tile[column] = score;
        }
        __syncthreads();
        if (column == 0u) {
            float peak = maximum;
            for (unsigned int i = 0u; i < count; i++) peak = fmaxf(peak, tile[i]);
            maximum = peak;
        }
        __syncthreads();
        base += count;
    }

    float sum = 0.0f;
    for (unsigned int base = bounds.start; base < bounds.end;) {
        unsigned int count = min(dimension, bounds.end - base);
        if (column < count) {
            tile[column] = expf(row_scores[base + column] - maximum);
        }
        __syncthreads();
        if (column == 0u) {
            float total = denominator;
            for (unsigned int i = 0u; i < count; i++) total += tile[i];
            denominator = total;
        }
        for (unsigned int i = 0u; i < count; i++) {
            sum += tile[i] * value[((base + i) * kv_heads + kv_head) * dimension + column];
        }
        __syncthreads();
        base += count;
    }
    out[row * dimension + column] = sum / denominator;
}

// Params: [tokens,hidden,width,epsilon]. Channels are contiguous within time.
extern "C" __global__ void centered_glu_conv(
    float* out, const float* projection, const float* kernel,
    const float* params, const unsigned int* segments, Params p
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int time = p.v[0], h = p.v[1], width = p.v[2];
    if (i >= time * h) return;
    unsigned int t = i / h, c = i % h;
    unsigned int segment = segments[t];
    if (!segment) { out[i] = 0.0f; return; }
    float sum = params[c];
    for (unsigned int tap = 0; tap < width; ++tap) {
        // Negative coordinates wrap above the checked row count.
        unsigned int source = t + tap - width / 2u;
        if (source >= time || segments[source] != segment) continue;
        unsigned int j = source * 2u * h + c;
        float x = projection[j] * sigmoid_fn(projection[j + h]);
        sum += x * kernel[c * width + tap];
    }
    float norm = (sum - params[h + c]) * rsqrtf(params[2u * h + c] + __uint_as_float(p.v[3]));
    out[i] = silu_fn(norm * params[3u * h + c] + params[4u * h + c]);
}

// Params: [tokens,hidden,width].
extern "C" __global__ void causal_conv(
    float* out,
    const float* projection,
    const float* weights,
    const float* history,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tokens = p.v[0];
    unsigned int hidden = p.v[1];
    unsigned int width = p.v[2];
    if (index >= tokens * hidden) return;
    unsigned int token = index / hidden;
    unsigned int column = index % hidden;
    float sum = 0.0f;
    for (unsigned int tap = 0u; tap < width; tap++) {
        int source = static_cast<int>(token) + static_cast<int>(tap) - static_cast<int>(width - 1u);
        float gated_value;
        if (source < 0) {
            gated_value = history[(source + static_cast<int>(width - 1u)) * static_cast<int>(hidden) + static_cast<int>(column)];
        } else {
            unsigned int src = static_cast<unsigned int>(source);
            gated_value = projection[src * 3u * hidden + column]
                * projection[src * 3u * hidden + 2u * hidden + column];
        }
        sum += gated_value * weights[column * width + tap];
    }
    out[index] = sum * projection[token * 3u * hidden + hidden + column];
}

// Params: [tokens,hidden,history_rows].
extern "C" __global__ void conv_history(
    float* out,
    const float* projection,
    const float* old_hist,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tokens = p.v[0];
    unsigned int hidden = p.v[1];
    unsigned int history_rows = p.v[2];
    if (index >= history_rows * hidden) return;
    int source = static_cast<int>(tokens) + static_cast<int>(index / hidden) - static_cast<int>(history_rows);
    unsigned int column = index % hidden;
    if (source < 0) {
        out[index] = old_hist[(source + static_cast<int>(history_rows)) * static_cast<int>(hidden) + static_cast<int>(column)];
    } else {
        unsigned int src = static_cast<unsigned int>(source);
        out[index] = projection[src * 3u * hidden + column]
            * projection[src * 3u * hidden + 2u * hidden + column];
    }
}

// Params: [tokens,hidden,width].
extern "C" __global__ void centered_conv(
    float* out,
    const float* projection,
    const float* weights,
    const unsigned int* segments,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tokens = p.v[0];
    unsigned int hidden = p.v[1];
    unsigned int width = p.v[2];
    if (index >= tokens * hidden) return;
    unsigned int token = index / hidden;
    unsigned int column = index % hidden;
    if (segments[token] == 0u) {
        out[index] = 0.0f;
        return;
    }
    float sum = 0.0f;
    for (unsigned int tap = 0u; tap < width; tap++) {
        int source = static_cast<int>(token) + static_cast<int>(tap) - static_cast<int>(width / 2u);
        if (source >= 0 && source < static_cast<int>(tokens) && segments[static_cast<unsigned int>(source)] == segments[token]) {
            unsigned int src = static_cast<unsigned int>(source);
            sum += projection[src * 3u * hidden + column]
                * projection[src * 3u * hidden + 2u * hidden + column]
                * weights[column * width + tap];
        }
    }
    out[index] = sum * projection[token * 3u * hidden + hidden + column];
}

// Params: [tokens,heads,head_dim].
extern "C" __global__ void sigmoid_gate_heads(
    float* out,
    const float* in,
    const float* gate,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tokens = p.v[0];
    unsigned int heads = p.v[1];
    unsigned int head_dim = p.v[2];
    unsigned int total = tokens * heads * head_dim;
    if (index >= total) return;
    unsigned int head_row = index / head_dim;
    float s = sigmoid_fn(gate[head_row]);
    out[index] = in[index] * s;
}

// Params: [rows,width,epsilon_bits].
extern "C" __global__ void layer_norm(
    float* out,
    const float* in,
    const float* weight,
    const float* bias,
    Params p
) {
    unsigned int row = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int width = p.v[1];
    if (row >= p.v[0]) return;
    const float* row_in = in + row * width;
    float* row_out = out + row * width;
    float sum = 0.0f;
    for (unsigned int col = 0u; col < width; col++) {
        sum += row_in[col];
    }
    float mean = sum / static_cast<float>(width);
    float var_sum = 0.0f;
    for (unsigned int col = 0u; col < width; col++) {
        float diff = row_in[col] - mean;
        var_sum += diff * diff;
    }
    float eps = __uint_as_float(p.v[2]);
    float inv_std = rsqrtf(var_sum / static_cast<float>(width) + eps);
    for (unsigned int col = 0u; col < width; col++) {
        row_out[col] = (row_in[col] - mean) * inv_std * weight[col] + bias[col];
    }
}

// Params: [rows,width].
extern "C" __global__ void add_bias(
    float* out,
    const float* in,
    const float* bias,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int width = p.v[1];
    if (index >= p.v[0] * width) return;
    out[index] = in[index] + bias[index % width];
}

// Params: [elements].
extern "C" __global__ void gelu(
    float* out,
    const float* in,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= p.v[0]) return;
    float x = in[index];
    out[index] = 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

// Params: [elements].
extern "C" __global__ void silu(
    float* out,
    const float* in,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= p.v[0]) return;
    out[index] = silu_fn(in[index]);
}

// Temporal kernels receive low/high word pairs, starting with the output extent.
__device__ __forceinline__ unsigned long long temporal_param(const Params& p, unsigned int slot) {
    return (static_cast<unsigned long long>(p.v[2 * slot + 1]) << 32) | p.v[2 * slot];
}

extern "C" __global__ void temporal_windows(float* out, const float* in, Params p) {
    const auto index = row_offset(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= temporal_param(p, 0)) return;
    const unsigned int channels = p.v[2], kernel = p.v[3];
    const auto rows = temporal_param(p, 2), first = temporal_param(p, 3);
    const auto stride = temporal_param(p, 4), dilation = temporal_param(p, 5);
    const auto repeat = temporal_param(p, 6), left = temporal_param(p, 7);
    const auto tap = index / channels;
    // The validated tile ends within the padded extent, including the last tap.
    const auto padded = (first + tap / kernel) * stride + (tap % kernel) * dilation;
    float value = 0.0f;
    if (padded >= left) {
        const auto row = (padded - left) / repeat;
        if (row < rows) value = in[row * channels + index % channels];
    }
    out[index] = value;
}

extern "C" __global__ void relu(float* out, const float* in, Params p) {
    const auto index = row_offset(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= temporal_param(p, 0)) return;
    const float x = in[index];
    out[index] = x < 0.0f ? 0.0f : x;
}

extern "C" __global__ void mean_pool_rows(float* out, const float* in, Params p) {
    const auto index = row_offset(blockIdx.x, blockDim.x) + threadIdx.x;
    if (index >= temporal_param(p, 0)) return;
    const auto channels = temporal_param(p, 1), width = temporal_param(p, 2);
    const auto start = (index / channels) * width * channels + index % channels;
    float sum = 0.0f;
    for (unsigned long long i = 0; i < width; ++i) {
        sum = __fadd_rn(sum, in[start + i * channels]);
    }
    out[index] = __fdiv_rn(sum, static_cast<float>(width));
}

// Params: [in_channels,out_channels,height,width,out_height,out_width,depthwise,silu].
extern "C" __global__ void conv2d_3x3_stride2(
    float* out,
    const float* in,
    const float* weight,
    const float* bias,
    Params p
) {
    unsigned int index = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int in_c = p.v[0];
    unsigned int out_c = p.v[1];
    unsigned int height = p.v[2];
    unsigned int width = p.v[3];
    unsigned int out_h = p.v[4];
    unsigned int out_w = p.v[5];
    bool depthwise = p.v[6] != 0u;
    bool apply_silu = p.v[7] != 0u;

    unsigned int spatial = out_h * out_w;
    if (index >= out_c * spatial) return;
    unsigned int oc = index / spatial;
    unsigned int rem = index % spatial;
    unsigned int oh = rem / out_w;
    unsigned int ow = rem % out_w;

    float acc = bias[oc];
    if (depthwise) {
        unsigned int ic = oc;
        for (int kh = 0; kh < 3; kh++) {
            int ih = static_cast<int>(oh) * 2 + kh - 1;
            if (ih < 0 || ih >= static_cast<int>(height)) continue;
            for (int kw = 0; kw < 3; kw++) {
                int iw = static_cast<int>(ow) * 2 + kw - 1;
                if (iw < 0 || iw >= static_cast<int>(width)) continue;
                acc += in[(ic * height + static_cast<unsigned int>(ih)) * width + static_cast<unsigned int>(iw)]
                    * weight[oc * 9u + static_cast<unsigned int>(kh * 3 + kw)];
            }
        }
    } else {
        for (unsigned int ic = 0u; ic < in_c; ic++) {
            for (int kh = 0; kh < 3; kh++) {
                int ih = static_cast<int>(oh) * 2 + kh - 1;
                if (ih < 0 || ih >= static_cast<int>(height)) continue;
                for (int kw = 0; kw < 3; kw++) {
                    int iw = static_cast<int>(ow) * 2 + kw - 1;
                    if (iw < 0 || iw >= static_cast<int>(width)) continue;
                    acc += in[(ic * height + static_cast<unsigned int>(ih)) * width + static_cast<unsigned int>(iw)]
                        * weight[((oc * in_c + ic) * 3u + static_cast<unsigned int>(kh)) * 3u + static_cast<unsigned int>(kw)];
                }
            }
        }
    }
    if (apply_silu) acc = silu_fn(acc);
    out[index] = acc;
}
