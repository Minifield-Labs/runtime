struct Params { p: vec4<u32> };
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var<storage, read> src: array<f32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;

// GELU = x * Phi(x), Phi(x) = (1 + erf(x / sqrt(2))) / 2. WGSL has no erf.
fn gelu(x: f32) -> f32 {
    let a = abs(x);
    // Match the scalar reference's saturated erf for |x / sqrt(2)| >= 6.
    if (a >= 8.485281374) { return max(x, 0.0); }
    let xx = x * x;
    let density = 0.3989422804014327 * exp(-0.5 * xx);
    if (a <= 2.0) {
        // Scaled erf series: Phi(x) = 1/2 + x * density * sum x^(2n)/(2n+1)!!.
        // Positive terms avoid cancellation inside the polynomial.
        var series = 1.0;
        for (var d = 29u; d > 1u; d -= 2u) {
            series = 1.0 + series * xx / f32(d);
        }
        return x * (0.5 + x * density * series);
    }
    // Laplace continued fraction for Phi(-a) / density. Evaluate the negative
    // tail directly rather than subtracting a nearly unit erf in f32.
    var fraction = 0.0;
    for (var k = 24u; k > 0u; k -= 1u) {
        fraction = f32(k) / (a + fraction);
    }
    let tail = density / (a + fraction);
    return x * select(tail, 1.0 - tail, x > 0.0);
}

@compute @workgroup_size(256)
fn main(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(num_workgroups) numw: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let i = flat_wg(wid, numw) * 256u + lane;
    if (i >= pc.p.x) { return; }
    let x = src[i];
    if (pc.p.y != 0u) {
        let e = exp(-abs(x));
        dst[i] = x * select(e, 1.0, x >= 0.0) / (1.0 + e);
    } else {
        dst[i] = gelu(x);
    }
}
