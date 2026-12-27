// Independent native Metal baseline. Host validation bounds every allocation,
// shape product and selector before encoding. Cooperative reductions require
// the complete threadgroups and pipeline limits checked by the host.
#include <metal_stdlib>
using namespace metal;
struct Params { uint v[16]; };

constant float NF4[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
    0.07958029955625534f, 0.16093020141124725f, 0.24611230194568634f, 0.33791524171829224f,
    0.44070982933044434f, 0.5626170039176941f, 0.7229568362236023f, 1.0f
};
inline float silu(float x) { return x / (1.0f + exp(-x)); }

// Formats: 0 = 4 ternary codes/byte (LSB first), 1 = 2 NF4 codes/byte,
// 2 = signed two's-complement INT8. All use one scale per 128 weights.
inline float weight(device const uchar *codes, device const float *scales,
                    uint row, uint column, uint width, uint format) {
    uint code;
    float decoded;
    if (format == 0) {
        code = (codes[row * (width / 4) + column / 4] >> (2 * (column % 4))) & 3;
        decoded = float(int(code) - 1);
    } else if (format == 1) {
        code = (codes[row * (width / 2) + column / 2] >> (4 * (column % 2))) & 15;
        decoded = NF4[code];
    } else {
        code = codes[row * width + column];
        decoded = float(code < 128 ? int(code) : int(code) - 256);
    }
    return decoded * scales[row * (width / 128) + column / 128];
}

// Params: [elements, operation: 0=add, 1=multiply, 2=SwiGLU].
kernel void elementwise(device float *out [[buffer(0)]],
                        device const float *a [[buffer(1)]],
                        device const float *b [[buffer(2)]],
                        constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    if (index >= p.v[0]) return;
    if (p.v[1] == 0) out[index] = a[index] + b[index];
    else if (p.v[1] == 1) out[index] = a[index] * b[index];
    else out[index] = silu(a[index]) * b[index];
}

// Params: [tokens * heads, head_dimension]. One sigmoid per packed head.
kernel void sigmoid_gate_heads(device float *out [[buffer(0)]],
                               device const float *in [[buffer(1)]],
                               device const float *gate [[buffer(2)]],
                               constant Params &p [[buffer(8)]], uint head [[thread_position_in_grid]]) {
    if (head >= p.v[0]) return;
    uint dimension = p.v[1], base = head * dimension;
    float scale = 1.0f / (1.0f + exp(-gate[head]));
    for (uint column = 0; column < dimension; column++) {
        out[base + column] = in[base + column] * scale;
    }
}

// Params: [elements, width].
kernel void add_bias(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                     device const float *bias [[buffer(2)]], constant Params &p [[buffer(8)]],
                     uint index [[thread_position_in_grid]]) {
    if (index < p.v[0]) out[index] = in[index] + bias[index % p.v[1]];
}

// Params: [elements]. Evaluate 1 + erf(x / sqrt(2)) via erfc(|x| / sqrt(2))
// to avoid cancellation on the negative tail. Abramowitz & Stegun 7.1.26
// bounds the error of the erfc polynomial by 1.5e-7 before F32 rounding.
kernel void gelu(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                 constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    if (index >= p.v[0]) return;
    float x = in[index], z = fabs(x) * 0.7071067811865475f;
    float t = 1.0f / (1.0f + 0.3275911f * z);
    float poly = ((((1.061405429f * t - 1.453152027f) * t + 1.421413741f) * t
                   - 0.284496736f) * t + 0.254829592f) * t;
    float tail = poly * exp(-z * z);
    out[index] = 0.5f * x * (x < 0.0f ? tail : 2.0f - tail);
}

kernel void silu_elementwise(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                             constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    if (index < p.v[0]) out[index] = silu(in[index]);
}

// Params: [outputs, input_channels, height, width, out_height, out_width, depthwise, silu].
// Each output channel uses all input planes or just its corresponding depthwise plane.
kernel void conv2d_3x3_stride2(device float *out [[buffer(0)]],
                              device const float *in [[buffer(1)]],
                              device const float *weights [[buffer(2)]],
                              device const float *bias [[buffer(3)]],
                              constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    if (index >= p.v[0]) return;
    uint height = p.v[2], width = p.v[3], out_height = p.v[4], out_width = p.v[5];
    uint plane_row = index / out_width;
    uint oc = plane_row / out_height;
    uint cy = 2u * (plane_row % out_height), cx = 2u * (index % out_width);
    uint channels = p.v[6] ? 1u : p.v[1];
    uint first_channel = p.v[6] ? oc : 0u;
    float sum = bias[oc];
    for (uint channel = 0; channel < channels; channel++) {
        uint plane = (first_channel + channel) * height;
        uint filter = (oc * channels + channel) * 9u;
        for (uint ky = 0; ky < 3u; ky++) {
            // A tap before the top or left edge wraps to UINT_MAX and is skipped.
            uint y = cy - 1u + ky;
            if (y >= height) continue;
            for (uint kx = 0; kx < 3u; kx++) {
                uint x = cx - 1u + kx;
                if (x >= width) continue;
                sum += in[(plane + y) * width + x] * weights[filter + ky * 3u + kx];
            }
        }
    }
    out[index] = p.v[7] ? silu(sum) : sum;
}

// Params: [rows,columns,dest_row,dest_stride,dest_col,source_row,source_stride,source_col].
kernel void rect_copy(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                      constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    uint columns = p.v[1];
    if (index >= p.v[0] * columns) return;
    uint row = index / columns, column = index % columns;
    out[(row + p.v[2]) * p.v[3] + column + p.v[4]] =
        in[(row + p.v[5]) * p.v[6] + column + p.v[7]];
}

// Params: [selected_rows,width,table_rows]. Check the exact uint conversion
// range first; table_rows stays integer because its F32 rounding can shrink it.
kernel void gather(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                   device const float *ids [[buffer(2)]], constant Params &p [[buffer(8)]],
                   uint index [[thread_position_in_grid]]) {
    uint width = p.v[1];
    if (index >= p.v[0] * width) return;
    float raw = ids[index / width];
    if (!isfinite(raw) || raw < 0 || raw >= 4294967296.0f) { out[index] = NAN; return; }
    uint row = uint(raw);
    out[index] = (raw != float(row) || row >= p.v[2]) ? NAN : in[row * width + index % width];
}

// Params: [rows,selected_columns,input_width]. Host checks every column id.
kernel void columns(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                    device const uint *ids [[buffer(2)]], constant Params &p [[buffer(8)]],
                    uint index [[thread_position_in_grid]]) {
    uint columns = p.v[1];
    if (index < p.v[0] * columns) out[index] = in[(index / columns) * p.v[2] + ids[index % columns]];
}

// Params: [rows,width,masked]. The 64-bit portable mask is staged as LSB-first uints.
kernel void argmax_rows(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                        device const uint *mask [[buffer(2)]], constant Params &p [[buffer(8)]],
                        uint row [[thread_position_in_grid]]) {
    if (row >= p.v[0]) return;
    uint best = 0;
    float maximum = -INFINITY;
    bool found = false;
    for (uint column = 0; column < p.v[1]; column++) {
        if (p.v[2] && !(mask[column / 32] & (1u << (column % 32)))) continue;
        float value = in[row * p.v[1] + column];
        if (!isfinite(value)) { out[row] = NAN; return; }
        if (!found || value > maximum) { found = true; maximum = value; best = column; }
    }
    out[row] = found ? float(best) : NAN;
}

// Params: [tokens,output_rows,input_width]. One thread reduces one output element.
kernel void dense_linear(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                         device const float *weights [[buffer(2)]], constant Params &p [[buffer(8)]],
                         uint index [[thread_position_in_grid]]) {
    uint rows = p.v[1], width = p.v[2];
    if (index >= p.v[0] * rows) return;
    uint token = index / rows, row = index % rows;
    float sum = 0;
    for (uint column = 0; column < width; column++) sum += in[token * width + column] * weights[row * width + column];
    out[index] = sum;
}

// Params: [selected_rows,width,table_rows,format]. One thread decodes one packed byte.
kernel void packed_gather(device float *out [[buffer(0)]], device const uchar *codes [[buffer(1)]],
                          device const float *scales [[buffer(2)]], device const float *ids [[buffer(3)]],
                          constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    uint width = p.v[1];
    uint format = p.v[3];
    uint per_byte = (format == 0u) ? 4u : ((format == 1u) ? 2u : 1u);
    uint bytes_per_row = width / per_byte;
    if (index >= p.v[0] * bytes_per_row) return;
    uint out_row = index / bytes_per_row;
    uint byte_col = index % bytes_per_row;
    uint col_base = byte_col * per_byte;
    device float *dst = out + out_row * width + col_base;

    float raw = ids[out_row];
    if (!isfinite(raw) || raw < 0.0f || raw >= 4294967296.0f) {
        for (uint c = 0; c < per_byte; c++) dst[c] = NAN;
        return;
    }
    uint src_row = uint(raw);
    if (raw != float(src_row) || src_row >= p.v[2]) {
        for (uint c = 0; c < per_byte; c++) dst[c] = NAN;
        return;
    }
    uchar packed = codes[src_row * bytes_per_row + byte_col];
    float scale = scales[src_row * (width / 128u) + col_base / 128u];
    if (format == 0u) {
        dst[0] = float(int(packed & 3u) - 1) * scale;
        dst[1] = float(int((packed >> 2u) & 3u) - 1) * scale;
        dst[2] = float(int((packed >> 4u) & 3u) - 1) * scale;
        dst[3] = float(int((packed >> 6u) & 3u) - 1) * scale;
    } else if (format == 1u) {
        dst[0] = NF4[packed & 15u] * scale;
        dst[1] = NF4[(packed >> 4u) & 15u] * scale;
    } else {
        dst[0] = float(packed < 128u ? int(packed) : int(packed) - 256) * scale;
    }
}

// Params: [tokens,output_rows,input_width,format,fused_activation].
kernel void packed_linear(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                          device const uchar *codes [[buffer(2)]], device const float *scales [[buffer(3)]],
                          device const float *up [[buffer(4)]], constant Params &p [[buffer(8)]],
                          uint index [[thread_position_in_grid]]) {
    uint rows = p.v[1], width = p.v[2];
    if (index >= p.v[0] * rows) return;
    uint token = index / rows, row = index % rows;
    float sum = 0;
    for (uint column = 0; column < width; column++) {
        float activation = in[token * width + column];
        if (p.v[4]) activation = silu(activation) * up[token * width + column];
        sum += activation * weight(codes, scales, row, column, width, p.v[3]);
    }
    out[index] = sum;
}

// Params: [tokens,output_rows,input_width,format_a,format_b,fused_epilogue].
// A fused epilogue only writes out_a, so aliasing out_b to out_a is intentional.
kernel void packed_pair(device float *out_a [[buffer(0)]], device float *out_b [[buffer(1)]],
                        device const float *in [[buffer(2)]], device const uchar *codes_a [[buffer(3)]],
                        device const float *scales_a [[buffer(4)]], device const uchar *codes_b [[buffer(5)]],
                        device const float *scales_b [[buffer(6)]], constant Params &p [[buffer(8)]],
                        uint index [[thread_position_in_grid]]) {
    uint rows = p.v[1], width = p.v[2];
    if (index >= p.v[0] * rows) return;
    uint token = index / rows, row = index % rows;
    float sum_a = 0, sum_b = 0;
    for (uint column = 0; column < width; column++) {
        float activation = in[token * width + column];
        sum_a += activation * weight(codes_a, scales_a, row, column, width, p.v[3]);
        sum_b += activation * weight(codes_b, scales_b, row, column, width, p.v[4]);
    }
    if (p.v[5]) out_a[index] = silu(sum_a) * sum_b;
    else { out_a[index] = sum_a; out_b[index] = sum_b; }
}

// Params: [normalization_rows,width,epsilon_bits]. Rows may represent tokens or heads.
kernel void rms_norm(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                     device const float *weights [[buffer(2)]], constant Params &p [[buffer(8)]],
                     uint row [[thread_position_in_grid]]) {
    uint width = p.v[1];
    if (row >= p.v[0]) return;
    float sum = 0;
    for (uint column = 0; column < width; column++) { float value = in[row * width + column]; sum += value * value; }
    float inverse_rms = rsqrt(sum / float(width) + as_type<float>(p.v[2]));
    for (uint column = 0; column < width; column++) out[row * width + column] = in[row * width + column] * inverse_rms * weights[column];
}

// Same parameters as rms_norm. Host admits a complete 256-thread group per
// row only for a compiled SIMD width of 32. Uses 1-barrier dual-SIMD reduction
// and float4 vectorization when width % 4 == 0.
kernel void rms_norm_simd(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                          device const float *weights [[buffer(2)]], constant Params &p [[buffer(8)]],
                          uint row [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint group [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
    uint width = p.v[1];
    threadgroup float partials[8];
    device const float *row_in = in + row * width;
    device float *row_out = out + row * width;
    float sum = 0.0f;
    if ((width & 3u) == 0u) {
        uint width4 = width >> 2;
        device const float4 *in4 = (device const float4 *)row_in;
        for (uint column = tid; column < width4; column += 256u) {
            float4 v = in4[column];
            sum += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
        }
    } else {
        for (uint column = tid; column < width; column += 256u) {
            float value = row_in[column];
            sum += value * value;
        }
    }
    sum = simd_sum(sum);
    if (lane == 0) partials[group] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = simd_sum(lane < 8 ? partials[lane] : 0.0f);
    float inverse_rms = rsqrt(total / float(width) + as_type<float>(p.v[2]));
    if ((width & 3u) == 0u) {
        uint width4 = width >> 2;
        device const float4 *in4 = (device const float4 *)row_in;
        device const float4 *w4 = (device const float4 *)weights;
        device float4 *out4 = (device float4 *)row_out;
        for (uint column = tid; column < width4; column += 256u) {
            out4[column] = in4[column] * inverse_rms * w4[column];
        }
    } else {
        for (uint column = tid; column < width; column += 256u) {
            row_out[column] = row_in[column] * inverse_rms * weights[column];
        }
    }
}

// Params: [tokens,heads,head_dimension]. Host stages portable F64-to-F32 cosine
// and sine tables, one value per token and half-dimension. Heads reuse each table.
kernel void rotary(device float *out [[buffer(0)]], device const float *in [[buffer(1)]],
                   device const float *table [[buffer(2)]], constant Params &p [[buffer(8)]],
                   uint index [[thread_position_in_grid]]) {
    uint dimension = p.v[2], half_dimension = dimension / 2;
    if (index >= p.v[0] * p.v[1] * half_dimension) return;
    uint row = index / half_dimension, column = index % half_dimension, token = row / p.v[1];
    uint table_index = token * half_dimension + column;
    float cosine = table[table_index], sine = table[p.v[0] * half_dimension + table_index];
    float first = in[row * dimension + column], second = in[row * dimension + column + half_dimension];
    out[row * dimension + column] = first * cosine - second * sine;
    out[row * dimension + column + half_dimension] = second * cosine + first * sine;
}

// Params: [query_tokens,query_heads,head_dimension,kv_heads,key_tokens,cache_offset,bidirectional,window_size].
// Both kernels iterate [start, end). Complete sequences have zero cache offset;
// clamp the right radius before adding so even a UINT_MAX window cannot wrap.
inline uint2 attention_bounds(constant Params &p, uint token) {
    uint window = p.v[7], end = p.v[5] + token + 1u;
    uint start = window && end > window ? end - window : 0u;
    if (p.v[6]) {
        uint keys = p.v[4];
        end = window ? token + min(window, keys - token) : keys;
    }
    return uint2(start, end);
}

// One thread owns one query/head score row and output row. Scores are disjoint.
kernel void attention(device float *out [[buffer(0)]], device const float *query [[buffer(1)]],
                      device const float *key [[buffer(2)]], device const float *value [[buffer(3)]],
                      device float *scores [[buffer(4)]], device const uint *segments [[buffer(5)]],
                      constant Params &p [[buffer(8)]], uint row [[thread_position_in_grid]]) {
    uint tokens = p.v[0], heads = p.v[1], dimension = p.v[2], kv_heads = p.v[3], key_tokens = p.v[4];
    if (row >= tokens * heads) return;
    uint token = row / heads, head = row % heads, kv_head = head / (heads / kv_heads);
    bool bidirectional = p.v[6] != 0;
    uint2 bounds = attention_bounds(p, token);
    uint start = bounds.x, visible_tokens = bounds.y;
    if (bidirectional && segments[token] == 0) {
        for (uint column = 0; column < dimension; column++) out[row * dimension + column] = 0;
        return;
    }
    float maximum = -INFINITY;
    for (uint source = start; source < visible_tokens; source++) {
        if (bidirectional && segments[source] != segments[token]) continue;
        float score = 0;
        for (uint column = 0; column < dimension; column++) score += query[row * dimension + column] * key[(source * kv_heads + kv_head) * dimension + column];
        score *= rsqrt(float(dimension));
        scores[row * key_tokens + source] = score;
        maximum = max(maximum, score);
    }
    float denominator = 0;
    for (uint source = start; source < visible_tokens; source++) {
        if (bidirectional && segments[source] != segments[token]) continue;
        float probability = exp(scores[row * key_tokens + source] - maximum);
        scores[row * key_tokens + source] = probability;
        denominator += probability;
    }
    for (uint column = 0; column < dimension; column++) {
        float sum = 0;
        for (uint source = start; source < visible_tokens; source++) {
            // Skip the value read too. Multiplying a masked infinity by zero
            // would otherwise contaminate a valid query row with NaN.
            if (bidirectional && segments[source] != segments[token]) continue;
            sum += scores[row * key_tokens + source] * value[(source * kv_heads + kv_head) * dimension + column];
        }
        out[row * dimension + column] = sum / denominator;
    }
}

// Params: [tokens,hidden,width]. Kernel taps run oldest-to-current. A snapshot
// preserves the old history until this pass and the following update are encoded.
kernel void causal_conv(device float *out [[buffer(0)]], device const float *projection [[buffer(1)]],
                        device const float *weights [[buffer(2)]], device const float *history [[buffer(3)]],
                        constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    uint tokens = p.v[0], hidden = p.v[1], width = p.v[2];
    if (index >= tokens * hidden) return;
    uint token = index / hidden, column = index % hidden;
    float sum = 0;
    for (uint tap = 0; tap < width; tap++) {
        int source = int(token) + int(tap) - int(width - 1);
        float gated_value;
        if (source < 0) gated_value = history[(source + int(width - 1)) * hidden + column];
        else gated_value = projection[uint(source) * 3 * hidden + column] * projection[uint(source) * 3 * hidden + 2 * hidden + column];
        sum += gated_value * weights[column * width + tap];
    }
    out[index] = sum * projection[token * 3 * hidden + hidden + column];
}

// Params: [tokens,hidden,history_rows]. Every new history element is independently
// selected from the old snapshot or the newly projected sequence.
kernel void conv_history(device float *out [[buffer(0)]], device const float *projection [[buffer(1)]],
                         device const float *old [[buffer(2)]], constant Params &p [[buffer(8)]],
                         uint index [[thread_position_in_grid]]) {
    uint tokens = p.v[0], hidden = p.v[1], history_rows = p.v[2];
    if (index >= history_rows * hidden) return;
    int source = int(tokens) + int(index / hidden) - int(history_rows);
    uint column = index % hidden;
    out[index] = source < 0 ? old[(source + int(history_rows)) * hidden + column] :
        projection[uint(source) * 3 * hidden + column] * projection[uint(source) * 3 * hidden + 2 * hidden + column];
}

// Params: [tokens,hidden,width]. floor(width/2) left padding also defines the
// even-width crop. Padding and other segments never read projected values.
kernel void centered_conv(device float *out [[buffer(0)]], device const float *projection [[buffer(1)]],
                          device const float *weights [[buffer(2)]], device const uint *segments [[buffer(3)]],
                          constant Params &p [[buffer(8)]], uint index [[thread_position_in_grid]]) {
    uint tokens = p.v[0], hidden = p.v[1], width = p.v[2];
    if (index >= tokens * hidden) return;
    uint token = index / hidden, column = index % hidden;
    if (segments[token] == 0) { out[index] = 0; return; }
    float sum = 0;
    for (uint tap = 0; tap < width; tap++) {
        int source = int(token) + int(tap) - int(width / 2);
        if (source >= 0 && source < int(tokens) && segments[uint(source)] == segments[token]) {
            sum += projection[uint(source) * 3 * hidden + column] * projection[uint(source) * 3 * hidden + 2 * hidden + column] * weights[column * width + tap];
        }
    }
    out[index] = sum * projection[token * 3 * hidden + hidden + column];
}
