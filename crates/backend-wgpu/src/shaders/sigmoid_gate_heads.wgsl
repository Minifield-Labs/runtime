struct Params { p: vec4<u32> };
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> gates: array<f32>;
@group(0) @binding(3) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) numw: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = flat_wg(wid, numw) * 256u + lane;
    if (i >= pc.p.x) { return; }
    let gate = gates[i / pc.p.y];
    let e = exp(-abs(gate));
    let sigmoid = select(e, 1.0, gate >= 0.0) / (1.0 + e);
    dst[i] = src[i] * sigmoid;
}
