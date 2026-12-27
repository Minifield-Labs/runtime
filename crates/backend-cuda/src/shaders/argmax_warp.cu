// Cooperative warp-32 single-pass and two-pass argmax with exact sortable-uint
// IEEE-754 key ordering, lowest-index tie-breaking, and masked non-finite isolation.

__device__ __forceinline__ unsigned int argmax_key(float v) {
    unsigned int bits = __float_as_uint(v);
    unsigned int absbits = bits & 0x7fffffffu;
    if (absbits >= 0x7f800000u) return 0xffffffffu;
    if (bits > 0x80000000u) return ~bits;
    return absbits | 0x80000000u;
}

__device__ __forceinline__ void argmax_merge(
    unsigned int& best_key,
    unsigned int& best_idx,
    unsigned int other_key,
    unsigned int other_idx
) {
    if (other_key > best_key || (other_key == best_key && other_idx < best_idx)) {
        best_key = other_key;
        best_idx = other_idx;
    }
}

__device__ __forceinline__ void warp_argmax(unsigned int& key, unsigned int& idx) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        unsigned int ok = __shfl_xor_sync(0xffffffffu, key, offset);
        unsigned int oi = __shfl_xor_sync(0xffffffffu, idx, offset);
        argmax_merge(key, idx, ok, oi);
    }
}

// Params: [rows,width,masked].
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void argmax_rows_warp(
    float* out,
    const float* in,
    const unsigned int* mask,
    Params p
) {
    unsigned int row = blockIdx.x;
    unsigned int width = p.v[1];
    bool masked = p.v[2] != 0u;
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    const float* row_in = in + row_offset(row, width);
    unsigned int best_key = 0u;
    unsigned int best_idx = 0xffffffffu;

    for (unsigned int col = tid; col < width; col += 256u) {
        if (masked && !(mask[col >> 5] & (1u << (col & 31u)))) continue;
        unsigned int key = argmax_key(row_in[col]);
        argmax_merge(best_key, best_idx, key, col);
    }

    warp_argmax(best_key, best_idx);
    __shared__ unsigned int sh_key[8];
    __shared__ unsigned int sh_idx[8];
    if (lane == 0u) {
        sh_key[warp] = best_key;
        sh_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0u) {
        unsigned int bk = (lane < 8u) ? sh_key[lane] : 0u;
        unsigned int bi = (lane < 8u) ? sh_idx[lane] : 0xffffffffu;
        warp_argmax(bk, bi);
        if (lane == 0u) {
            out[row] = (bk == 0u || bk == 0xffffffffu) ? cuda_nan() : static_cast<float>(bi);
        }
    }
}

// Params: [rows,width,masked,num_blocks].
// Grid: (rows, num_blocks, 1), Block: (256, 1, 1). Each CTA reduces 1024 elements.
extern "C" __global__ void argmax_blocks_warp(
    unsigned int* partials,
    const float* in,
    const unsigned int* mask,
    Params p
) {
    unsigned int row = blockIdx.x;
    unsigned int block = blockIdx.y;
    unsigned int width = p.v[1];
    bool masked = p.v[2] != 0u;
    unsigned int num_blocks = p.v[3];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    const float* row_in = in + row_offset(row, width);
    unsigned int base = block * 1024u;
    unsigned int best_key = 0u;
    unsigned int best_idx = 0xffffffffu;

    #pragma unroll
    for (unsigned int step = 0u; step < 4u; step++) {
        unsigned int col = base + step * 256u + tid;
        if (col < width) {
            if (!masked || (mask[col >> 5] & (1u << (col & 31u)))) {
                unsigned int key = argmax_key(row_in[col]);
                argmax_merge(best_key, best_idx, key, col);
            }
        }
    }

    warp_argmax(best_key, best_idx);
    __shared__ unsigned int sh_key[8];
    __shared__ unsigned int sh_idx[8];
    if (lane == 0u) {
        sh_key[warp] = best_key;
        sh_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0u) {
        unsigned int bk = (lane < 8u) ? sh_key[lane] : 0u;
        unsigned int bi = (lane < 8u) ? sh_idx[lane] : 0xffffffffu;
        warp_argmax(bk, bi);
        if (lane == 0u) {
            unsigned long long slot = (row_offset(row, num_blocks) + block) * 2u;
            partials[slot] = bk;
            partials[slot + 1u] = bi;
        }
    }
}

// Params: [rows,width,num_blocks].
// Grid: (rows, 1, 1), Block: (256, 1, 1).
extern "C" __global__ void argmax_final_warp(
    float* out,
    const unsigned int* partials,
    Params p
) {
    unsigned int row = blockIdx.x;
    unsigned int num_blocks = p.v[2];
    unsigned int tid = threadIdx.x;
    unsigned int warp = tid >> 5;
    unsigned int lane = tid & 31u;

    const unsigned int* row_partials = partials + row_offset(row, num_blocks) * 2u;
    unsigned int best_key = 0u;
    unsigned int best_idx = 0xffffffffu;

    for (unsigned int b = tid; b < num_blocks; b += 256u) {
        unsigned int key = row_partials[b * 2u];
        unsigned int idx = row_partials[b * 2u + 1u];
        argmax_merge(best_key, best_idx, key, idx);
    }

    warp_argmax(best_key, best_idx);
    __shared__ unsigned int sh_key[8];
    __shared__ unsigned int sh_idx[8];
    if (lane == 0u) {
        sh_key[warp] = best_key;
        sh_idx[warp] = best_idx;
    }
    __syncthreads();

    if (warp == 0u) {
        unsigned int bk = (lane < 8u) ? sh_key[lane] : 0u;
        unsigned int bi = (lane < 8u) ? sh_idx[lane] : 0xffffffffu;
        warp_argmax(bk, bi);
        if (lane == 0u) {
            out[row] = (bk == 0u || bk == 0xffffffffu) ? cuda_nan() : static_cast<float>(bi);
        }
    }
}
