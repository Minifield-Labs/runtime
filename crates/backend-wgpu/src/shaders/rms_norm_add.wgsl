struct Params { p: vec4<u32> };
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> residual: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;
var<workgroup> partials: array<f32, 256>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) numw: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let row = flat_wg(wid, numw);
    if (row >= pc.p.y) { return; }
    let width = pc.p.x;
    let base = row * width;
    var squares = 0.0;
    for (var c = lane; c < width; c += 256u) {
        let x = src[base + c];
        squares += x * x;
    }
    partials[lane] = squares;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { partials[lane] += partials[lane + stride]; }
        workgroupBarrier();
    }
    let scale = inverseSqrt(partials[0] / f32(width) + bitcast<f32>(pc.p.z));
    for (var c = lane; c < width; c += 256u) {
        dst[base + c] = residual[base + c] + src[base + c] * scale * weight[c];
    }
}
