static_assert(sizeof(Params) == 64 && sizeof(Params::v) == 64, "gather params");

extern "C" __global__ void rect_gather(
    float* outK, float* outV,
    const float* k0, const float* v0, const float* k1, const float* v1,
    const float* k2, const float* v2, Params p) {
    // Constant parameter indices keep the by-value descriptor in parameter space.
    const unsigned block = blockIdx.x;
    const bool value = blockIdx.y != 0u;
    const float* in;
    unsigned src, dst, count, first;
    if (block < p.v[3]) {
        in = value ? v0 : k0;
        src = p.v[0]; dst = p.v[1]; count = p.v[2]; first = 0u;
    } else if (block < p.v[7]) {
        in = value ? v1 : k1;
        src = p.v[4]; dst = p.v[5]; count = p.v[6]; first = p.v[3];
    } else {
        in = value ? v2 : k2;
        src = p.v[8]; dst = p.v[9]; count = p.v[10]; first = p.v[7];
    }
    float* out = value ? outV : outK;
    const unsigned i = (block - first) * 256u + threadIdx.x;
    if (p.v[12]) {
        if (i < count / 4u)
            reinterpret_cast<uint4*>(out + dst)[i] = reinterpret_cast<const uint4*>(in + src)[i];
    } else if (i < count) {
        reinterpret_cast<unsigned*>(out + dst)[i] = reinterpret_cast<const unsigned*>(in + src)[i];
    }
}
