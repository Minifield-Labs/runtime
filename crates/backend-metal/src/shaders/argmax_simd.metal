// Sortable-uint SIMD parallel argmax (single-pass for 256 <= width < 4096,
// two-pass 1024-elem/TG multi-TG chunking for width >= 4096).
// IEEE-754 finite floats map monotonically into [0x00800000u, 0xff7fffffu],
// -0.0 and +0.0 both map to 0x80000000u, empty/masked sentinel is 0u,
// and NaN/±Inf map to 0xffffffffu so any allowed non-finite poisons the row.

inline uint argmax_sort_key(float value) {
    uint bits = as_type<uint>(value);
    uint absbits = bits & 0x7fffffffu;
    return (absbits >= 0x7f800000u)
        ? 0xffffffffu
        : ((bits > 0x80000000u) ? ~bits : (absbits | 0x80000000u));
}

// Params: [rows, width, masked]. Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void argmax_rows_simd(device float *out [[buffer(0)]],
                             device const float *in [[buffer(1)]],
                             device const uint *mask [[buffer(2)]],
                             constant Params &p [[buffer(8)]],
                             uint row [[threadgroup_position_in_grid]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint group [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    uint width = p.v[1];
    bool masked = p.v[2] != 0;
    uint best_key = 0u;
    uint best_idx = width;
    device const float *row_in = in + row * width;

    for (uint col = tid; col < width; col += 256u) {
        if (masked && !(mask[col >> 5] & (1u << (col & 31u)))) continue;
        uint key = argmax_sort_key(row_in[col]);
        if (key > best_key) {
            best_key = key;
            best_idx = col;
        }
    }

    threadgroup uint tg_keys[8];
    threadgroup uint tg_idx[8];
    uint simd_peak = simd_max(best_key);
    uint simd_idx = simd_min(best_key == simd_peak ? best_idx : width);
    if (lane == 0) {
        tg_keys[group] = simd_peak;
        tg_idx[group] = simd_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (group == 0) {
        uint k = lane < 8 ? tg_keys[lane] : 0u;
        uint i = lane < 8 ? tg_idx[lane] : width;
        uint final_peak = simd_max(k);
        uint final_idx = simd_min(k == final_peak ? i : width);
        if (lane == 0) {
            out[row] = (final_peak == 0xffffffffu || final_peak == 0u) ? NAN : float(final_idx);
        }
    }
}

// Params: [rows, width, masked, num_blocks]. Grid: (num_blocks, rows, 1), TG: (256, 1, 1).
kernel void argmax_blocks_simd(device uint *partials [[buffer(0)]],
                               device const float *in [[buffer(1)]],
                               device const uint *mask [[buffer(2)]],
                               constant Params &p [[buffer(8)]],
                               uint3 tg_pos [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint group [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    uint width = p.v[1];
    bool masked = p.v[2] != 0;
    uint num_blocks = p.v[3];
    uint block = tg_pos.x;
    uint row = tg_pos.y;
    uint base = block * 1024u;
    uint end = min(base + 1024u, width);

    uint best_key = 0u;
    uint best_idx = width;
    device const float *row_in = in + row * width;

    for (uint col = base + tid; col < end; col += 256u) {
        if (masked && !(mask[col >> 5] & (1u << (col & 31u)))) continue;
        uint key = argmax_sort_key(row_in[col]);
        if (key > best_key) {
            best_key = key;
            best_idx = col;
        }
    }

    threadgroup uint tg_keys[8];
    threadgroup uint tg_idx[8];
    uint simd_peak = simd_max(best_key);
    uint simd_idx = simd_min(best_key == simd_peak ? best_idx : width);
    if (lane == 0) {
        tg_keys[group] = simd_peak;
        tg_idx[group] = simd_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (group == 0) {
        uint k = lane < 8 ? tg_keys[lane] : 0u;
        uint i = lane < 8 ? tg_idx[lane] : width;
        uint final_peak = simd_max(k);
        uint final_idx = simd_min(k == final_peak ? i : width);
        if (lane == 0) {
            uint slot = (row * num_blocks + block) * 2u;
            partials[slot] = final_peak;
            partials[slot + 1u] = final_idx;
        }
    }
}

// Params: [rows, width, num_blocks]. Grid: (rows, 1, 1), TG: (256, 1, 1).
kernel void argmax_final_simd(device float *out [[buffer(0)]],
                              device const uint *partials [[buffer(1)]],
                              constant Params &p [[buffer(8)]],
                              uint row [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint group [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    uint width = p.v[1];
    uint num_blocks = p.v[2];
    uint best_key = 0u;
    uint best_idx = width;
    device const uint *row_partials = partials + row * num_blocks * 2u;

    for (uint block = tid; block < num_blocks; block += 256u) {
        uint k = row_partials[block * 2u];
        uint i = row_partials[block * 2u + 1u];
        if (k > best_key || (k == best_key && i < best_idx)) {
            best_key = k;
            best_idx = i;
        }
    }

    threadgroup uint tg_keys[8];
    threadgroup uint tg_idx[8];
    uint simd_peak = simd_max(best_key);
    uint simd_idx = simd_min(best_key == simd_peak ? best_idx : width);
    if (lane == 0) {
        tg_keys[group] = simd_peak;
        tg_idx[group] = simd_idx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (group == 0) {
        uint k = lane < 8 ? tg_keys[lane] : 0u;
        uint i = lane < 8 ? tg_idx[lane] : width;
        uint final_peak = simd_max(k);
        uint final_idx = simd_min(k == final_peak ? i : width);
        if (lane == 0) {
            out[row] = (final_peak == 0xffffffffu || final_peak == 0u) ? NAN : float(final_idx);
        }
    }
}
