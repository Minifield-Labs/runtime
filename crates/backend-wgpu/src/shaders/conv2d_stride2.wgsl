struct Params { p: vec4<u32>, q: vec4<u32> };
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read> weight: array<f32>;
@group(0) @binding(3) var<storage, read> bias: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<f32>;

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) numw: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = flat_wg(wid, numw) * 256u + lane;
    if (i >= pc.q.z) { return; }
    let height = pc.p.y;
    let width = pc.p.z;
    let depthwise = pc.p.w != 0u;
    let ox = i % pc.q.y;
    let oy = (i / pc.q.y) % pc.q.x;
    let oc = i / (pc.q.x * pc.q.y);
    let channels = select(pc.p.x, 1u, depthwise);
    let first = select(0u, oc, depthwise);
    var acc = bias[oc];
    for (var c = 0u; c < channels; c += 1u) {
        let kernel_base = (oc * channels + c) * 9u;
        for (var ky = 0u; ky < 3u; ky += 1u) {
            // Coordinates include a one-cell border. Never load a padded tap.
            let y = 2u * oy + ky;
            if (y == 0u || y > height) { continue; }
            let row = ((first + c) * height + (y - 1u)) * width;
            for (var kx = 0u; kx < 3u; kx += 1u) {
                let x = 2u * ox + kx;
                if (x == 0u || x > width) { continue; }
                acc += src[row + (x - 1u)] * weight[kernel_base + ky * 3u + kx];
            }
        }
    }
    if (pc.q.w != 0u) {
        let e = exp(-abs(acc));
        acc = acc * select(e, 1.0, acc >= 0.0) / (1.0 + e);
    }
    dst[i] = acc;
}
