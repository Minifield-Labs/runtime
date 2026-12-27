struct Params { p: vec4<u32>, q: vec4<u32> };
@group(0) @binding(0) var<uniform> pc: Params;
@group(0) @binding(1) var<storage, read> query: array<f32>;
@group(0) @binding(2) var<storage, read> key: array<f32>;
@group(0) @binding(3) var<storage, read> value: array<f32>;
@group(0) @binding(4) var<storage, read> segments: array<u32>;
@group(0) @binding(5) var<storage, read_write> dst: array<f32>;
var<workgroup> red: array<vec4<f32>, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) nw: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let flat = flat_wg(wid, nw);
    // Flattened grids can round up. This uniform guard precedes every buffer
    // access and barrier, so padded groups can't touch another row.
    if (flat >= pc.q.z) { return; }
    let heads = pc.p.x;
    let dim = pc.p.y;
    let tokens = pc.p.z;
    let group_size = pc.p.w;
    let lane = lid.x;
    let token = pc.q.x + flat / heads;
    let head = flat % heads;
    let kv_head = head / group_size;
    let kv_width = (heads / group_size) * dim;
    let kv_head_off = kv_head * dim;
    let qbase = token * heads * dim + head * dim;
    let query_segment = segments[token];
    let scale = bitcast<f32>(pc.q.y);

    // The whole workgroup visits exactly |src - token| < window. Clamp
    // before adding/subtracting, even for a window of u32::MAX. Zero means
    // unbounded. Only segment membership remains to mask per key.
    let radius = select(pc.q.w, tokens, pc.q.w == 0u) - 1u;
    let first = token - min(token, radius);
    let end = token + min(tokens - 1u - token, radius) + 1u;

    if (dim <= 64u) {
        let in_dim = lane < dim;
        var q_val = 0.0;
        if (in_dim) { q_val = query[qbase + lane]; }
        var m = -3.402823466e+38;
        var l = 0.0;
        var acc = 0.0;
        var has_any = false;

        var src = first;
        // Round down the window length, not the absolute end. All four
        // lanes stay in range even if the window starts off alignment.
        let end4 = first + ((end - first) & ~3u);
        for (; src < end4; src += 4u) {
            let m0 = (query_segment != 0u) && (segments[src + 0u] == query_segment);
            let m1 = (query_segment != 0u) && (segments[src + 1u] == query_segment);
            let m2 = (query_segment != 0u) && (segments[src + 2u] == query_segment);
            let m3 = (query_segment != 0u) && (segments[src + 3u] == query_segment);

            var p0 = 0.0;
            var p1 = 0.0;
            var p2 = 0.0;
            var p3 = 0.0;
            if (in_dim) {
                if (m0) { p0 = q_val * key[(src + 0u) * kv_width + kv_head_off + lane]; }
                if (m1) { p1 = q_val * key[(src + 1u) * kv_width + kv_head_off + lane]; }
                if (m2) { p2 = q_val * key[(src + 2u) * kv_width + kv_head_off + lane]; }
                if (m3) { p3 = q_val * key[(src + 3u) * kv_width + kv_head_off + lane]; }
            }

            red[lane] = vec4<f32>(p0, p1, p2, p3);
            workgroupBarrier();
            for (var s = 32u; s > 0u; s >>= 1u) {
                if (lane < s) {
                    red[lane] = red[lane] + red[lane + s];
                }
                workgroupBarrier();
            }
            let dots = red[0] * scale;
            workgroupBarrier();

            if (m0 || m1 || m2 || m3) {
                let s0 = select(-3.402823466e+38, dots.x, m0);
                let s1 = select(-3.402823466e+38, dots.y, m1);
                let s2 = select(-3.402823466e+38, dots.z, m2);
                let s3 = select(-3.402823466e+38, dots.w, m3);
                let blk_max = max(max(s0, s1), max(s2, s3));
                let mn = select(blk_max, max(m, blk_max), has_any);
                let alpha = select(0.0, exp(m - mn), has_any);
                let w0 = select(0.0, exp(s0 - mn), m0);
                let w1 = select(0.0, exp(s1 - mn), m1);
                let w2 = select(0.0, exp(s2 - mn), m2);
                let w3 = select(0.0, exp(s3 - mn), m3);
                acc = acc * alpha;
                if (m0 && in_dim) { acc += w0 * value[(src + 0u) * kv_width + kv_head_off + lane]; }
                if (m1 && in_dim) { acc += w1 * value[(src + 1u) * kv_width + kv_head_off + lane]; }
                if (m2 && in_dim) { acc += w2 * value[(src + 2u) * kv_width + kv_head_off + lane]; }
                if (m3 && in_dim) { acc += w3 * value[(src + 3u) * kv_width + kv_head_off + lane]; }
                l = l * alpha + (w0 + w1) + (w2 + w3);
                m = mn;
                has_any = true;
            }
        }

        for (; src < end; src += 1u) {
            let is_active = (query_segment != 0u) && (segments[src] == query_segment);
            var p0 = 0.0;
            if (in_dim && is_active) { p0 = q_val * key[src * kv_width + kv_head_off + lane]; }
            red[lane] = vec4<f32>(p0, 0.0, 0.0, 0.0);
            workgroupBarrier();
            for (var s = 32u; s > 0u; s >>= 1u) {
                if (lane < s) {
                    red[lane].x = red[lane].x + red[lane + s].x;
                }
                workgroupBarrier();
            }
            let tail_dot = red[0].x;
            workgroupBarrier();
            if (is_active) {
                let sc = tail_dot * scale;
                let mn = select(sc, max(m, sc), has_any);
                let alpha = select(0.0, exp(m - mn), has_any);
                let w = exp(sc - mn);
                acc = acc * alpha;
                if (in_dim) { acc += w * value[src * kv_width + kv_head_off + lane]; }
                l = l * alpha + w;
                m = mn;
                has_any = true;
            }
        }

        if (in_dim) {
            if (query_segment == 0u) {
                dst[qbase + lane] = 0.0;
            } else {
                dst[qbase + lane] = acc / l;
            }
        }
        return;
    }

    // General path for head_dim > 64: uses dst row directly for running accumulator.
    for (var d = lane; d < dim; d += 64u) {
        dst[qbase + d] = 0.0;
    }
    var m = -3.402823466e+38;
    var l = 0.0;
    var has_any = false;
    for (var src = first; src < end; src += 1u) {
        let is_active = (query_segment != 0u) && (segments[src] == query_segment);
        var partial = 0.0;
        if (is_active) {
            let kbase = src * kv_width + kv_head_off;
            for (var d = lane; d < dim; d += 64u) {
                partial += query[qbase + d] * key[kbase + d];
            }
        }
        red[lane] = vec4<f32>(partial, 0.0, 0.0, 0.0);
        workgroupBarrier();
        for (var s = 32u; s > 0u; s >>= 1u) {
            if (lane < s) {
                red[lane].x = red[lane].x + red[lane + s].x;
            }
            workgroupBarrier();
        }
        let gen_dot = red[0].x;
        workgroupBarrier();
        if (is_active) {
            let sc = gen_dot * scale;
            let mn = select(sc, max(m, sc), has_any);
            let alpha = select(0.0, exp(m - mn), has_any);
            let w = exp(sc - mn);
            let vbase = src * kv_width + kv_head_off;
            for (var d = lane; d < dim; d += 64u) {
                dst[qbase + d] = dst[qbase + d] * alpha + w * value[vbase + d];
            }
            l = l * alpha + w;
            m = mn;
            has_any = true;
        }
    }
    if (query_segment != 0u) {
        for (var d = lane; d < dim; d += 64u) {
            dst[qbase + d] = dst[qbase + d] / l;
        }
    }
}
