struct Params { p: vec4<u32> };
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;
var<workgroup> partials: array<f32, 256>;

fn row_sum(lane: u32, value: f32) -> f32 {
    partials[lane] = value;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride >>= 1u) {
        if (lane < stride) { partials[lane] += partials[lane + stride]; }
        workgroupBarrier();
    }
    return partials[0];
}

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
    var sum = 0.0;
    for (var c = lane; c < width; c += 256u) {
        sum += src[base + c];
    }
    let mean = row_sum(lane, sum) / f32(width);
    // Every lane must read the mean before partials are reused for variance.
    workgroupBarrier();
    var squares = 0.0;
    for (var c = lane; c < width; c += 256u) {
        let delta = src[base + c] - mean;
        squares += delta * delta;
    }
    let variance = row_sum(lane, squares) / f32(width);
    let scale = inverseSqrt(variance + bitcast<f32>(pc.p.z));
    for (var c = lane; c < width; c += 256u) {
        dst[base + c] = (src[base + c] - mean) * scale * weight[c] + bias[c];
    }
}
