// SSAO (dono: post): GTAO (Jimenez 2016, estrutura do XeGTAO) em resolução cheia ou meia,
// blur bilateral separável e aplicação multiplicativa no HDR com upsample bilateral.
// Saída do AO (Rgba16Float): r = visibilidade, g = distância linear (m), b = peso da luz direta.

const HALF_PI_AO: f32 = 1.5707963;

fn fast_acos(x: f32) -> f32 {
    let ax = min(abs(x), 1.0);
    var r = -0.156583 * ax + HALF_PI_AO;
    r = r * sqrt(1.0 - ax);
    return select(PI - r, r, x >= 0.0);
}

/// Normal em espaço de view reconstruída do depth: em cada eixo usa o vizinho mais coerente
/// (evita normais erradas nas silhuetas).
fn view_normal_at(p: vec2<i32>, c: vec3<f32>) -> vec3<f32> {
    let l = view_pos_at(p + vec2<i32>(-1, 0));
    let r = view_pos_at(p + vec2<i32>(1, 0));
    let u = view_pos_at(p + vec2<i32>(0, -1));
    let d = view_pos_at(p + vec2<i32>(0, 1));
    let dl = c - l;
    let dr = r - c;
    let du = c - u;
    let dd = d - c;
    let hx = select(dr, dl, abs(dl.z) < abs(dr.z));
    let hy = select(dd, du, abs(du.z) < abs(dd.z));
    var n = normalize(cross(hy, hx));
    if (dot(n, -c) < 0.0) {
        n = -n;
    }
    return n;
}

/// Visibilidade do sol barata (1 tap de PCF por hardware na cascata certa): só serve para pesar
/// quanto do pixel é luz direta (o AO de verdade só afeta o ambiente).
fn sun_visibility(wp: vec3<f32>, wn: vec3<f32>) -> f32 {
    if (globals.shadow_params.w < 0.5) {
        return 1.0;
    }
    let count = u32(globals.shadow_params.x);
    let c = shadow_cascade_index(wp);
    if (c >= count) {
        return 1.0;
    }
    let texel = globals.shadow_texel_world[c];
    let p = globals.shadow_view_proj[c] * vec4<f32>(wp + wn * texel * 2.0, 1.0);
    let ndc = p.xyz / p.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(t_shadow, s_shadow, uv, i32(c), ndc.z - globals.shadow_bias.x * 2.0);
}

@fragment
fn fs_gtao(in: FullscreenOut) -> @location(0) vec4<f32> {
    let ao_pix = vec2<u32>(in.pos.xy);
    // texel de resolução cheia que este pixel de AO representa
    let fp = vec2<i32>(floor(in.pos.xy * pp.ssao2.x));
    let d = depth_at(fp);
    if (d <= 0.0) {
        return vec4<f32>(1.0, 1e6, 0.0, 1.0); // céu
    }
    let p = post_view_pos((vec2<f32>(fp) + 0.5) * pp.internal.zw, d);
    let z = -p.z;
    let v = normalize(-p);
    let n = view_normal_at(fp, p);

    let radius = pp.ssao.x;
    // raio projetado em pixels da resolução interna
    let r_px = min(radius * pp.proj.w * 0.5 * pp.internal.y / z, pp.ssao2.y);
    let noise = blue_noise(ao_pix).rg;
    let slices = max(u32(pp.ssao.z), 1u);
    let steps = max(u32(pp.ssao.w), 1u);
    let falloff_range = 0.615 * radius;
    let falloff_from = radius * (1.0 - 0.615);
    let falloff_mul = -1.0 / falloff_range;
    let falloff_add = falloff_from / falloff_range + 1.0;
    let min_s = 1.3 / max(r_px, 1.3);

    var vis = 0.0;
    for (var s = 0u; s < slices; s = s + 1u) {
        let phi = (f32(s) + noise.x) * PI / f32(slices);
        let dir = vec3<f32>(cos(phi), sin(phi), 0.0);
        let omega = vec2<f32>(dir.x, -dir.y); // tela: y desce
        let ortho = dir - dot(dir, v) * v;
        let axis = normalize(cross(ortho, v));
        let proj_n = n - axis * dot(n, axis);
        let proj_len = length(proj_n);
        let sign_n = select(-1.0, 1.0, dot(ortho, proj_n) >= 0.0);
        let cos_n = clamp(dot(proj_n, v) / max(proj_len, 1e-4), 0.0, 1.0);
        let nn = sign_n * fast_acos(cos_n);
        let low0 = cos(nn + HALF_PI_AO);
        let low1 = cos(nn - HALF_PI_AO);
        var hc0 = low0;
        var hc1 = low1;
        let step_noise = fract(noise.y + f32(s) * 0.618034);
        for (var j = 0u; j < steps; j = j + 1u) {
            var t = (f32(j) + step_noise) / f32(steps);
            t = t * t + min_s;
            let off = vec2<i32>(round(omega * t * r_px));
            let s0 = view_pos_at(fp + off);
            let s1 = view_pos_at(fp - off);
            let d0 = s0 - p;
            let d1 = s1 - p;
            let l0 = length(d0);
            let l1 = length(d1);
            let w0 = saturate(l0 * falloff_mul + falloff_add);
            let w1 = saturate(l1 * falloff_mul + falloff_add);
            hc0 = max(hc0, mix(low0, dot(d0 / max(l0, 1e-4), v), w0));
            hc1 = max(hc1, mix(low1, dot(d1 / max(l1, 1e-4), v), w1));
        }
        var h0 = -fast_acos(hc1);
        var h1 = fast_acos(hc0);
        h0 = nn + clamp(h0 - nn, -HALF_PI_AO, HALF_PI_AO);
        h1 = nn + clamp(h1 - nn, -HALF_PI_AO, HALF_PI_AO);
        let sin_n = sin(nn);
        let a0 = (cos_n + 2.0 * h0 * sin_n - cos(2.0 * h0 - nn)) * 0.25;
        let a1 = (cos_n + 2.0 * h1 * sin_n - cos(2.0 * h1 - nn)) * 0.25;
        vis = vis + proj_len * (a0 + a1);
    }
    vis = saturate(vis / f32(slices));
    vis = max(pow(vis, pp.ssao.y), 0.03);

    // peso da luz direta: n·l × sombra (em espaço de mundo)
    let wn = normalize((view.inv_view * vec4<f32>(n, 0.0)).xyz);
    let wp = (view.inv_view * vec4<f32>(p, 1.0)).xyz;
    let ndl = saturate(dot(wn, sun_dir()));
    var direct = 0.0;
    if (ndl > 0.0) {
        direct = ndl * sun_visibility(wp, wn);
    }
    return vec4<f32>(vis, z, direct, 1.0);
}

// Blur bilateral separável (9 taps, gaussiano σ≈2,5 × peso por depth relativo).
fn ao_blur(pix: vec2<i32>, axis: vec2<i32>) -> vec4<f32> {
    let c = textureLoad(t_src, pix, 0);
    if (c.g >= 1e5) {
        return c;
    }
    let m = vec2<i32>(textureDimensions(t_src)) - vec2<i32>(1);
    var g = array<f32, 5>(1.0, 0.923, 0.726, 0.487, 0.278);
    var sum = vec2<f32>(c.r, c.b);
    var wsum = 1.0;
    let inv_tol = 1.0 / (c.g * 0.04 + 0.05);
    for (var i = 1; i <= 4; i = i + 1) {
        for (var sgn = -1; sgn <= 1; sgn = sgn + 2) {
            let q = clamp(pix + axis * (i * sgn), vec2<i32>(0), m);
            let s = textureLoad(t_src, q, 0);
            let w = g[i] * exp(-abs(s.g - c.g) * inv_tol);
            sum = sum + vec2<f32>(s.r, s.b) * w;
            wsum = wsum + w;
        }
    }
    let r = sum / wsum;
    return vec4<f32>(r.x, c.g, r.y, 1.0);
}

@fragment
fn fs_ao_blur_h(in: FullscreenOut) -> @location(0) vec4<f32> {
    return ao_blur(vec2<i32>(in.pos.xy), vec2<i32>(1, 0));
}

@fragment
fn fs_ao_blur_v(in: FullscreenOut) -> @location(0) vec4<f32> {
    return ao_blur(vec2<i32>(in.pos.xy), vec2<i32>(0, 1));
}

// Aplica no HDR com blend multiplicativo (dst × src). Upsample bilateral quando em meia resolução.
@fragment
fn fs_ao_apply(in: FullscreenOut) -> @location(0) vec4<f32> {
    let fp = vec2<i32>(in.pos.xy);
    let d = depth_at(fp);
    if (d <= 0.0) {
        return vec4<f32>(1.0);
    }
    let z = post_linear_depth(d);
    var ao = vec2<f32>(1.0, 0.0);
    if (pp.ssao2.x > 1.5) {
        let hc = in.pos.xy / pp.ssao2.x - 0.5;
        let b = vec2<i32>(floor(hc));
        let f = fract(hc);
        let m = vec2<i32>(textureDimensions(t_src)) - vec2<i32>(1);
        var acc = vec2<f32>(0.0);
        var wsum = 0.0;
        var best = vec2<f32>(1.0, 0.0);
        var best_dz = 1e30;
        let inv_tol = 1.0 / (z * 0.03 + 0.05);
        for (var j = 0; j < 4; j = j + 1) {
            let o = vec2<i32>(j & 1, j >> 1u);
            let s = textureLoad(t_src, clamp(b + o, vec2<i32>(0), m), 0);
            let bx = select(1.0 - f.x, f.x, o.x == 1);
            let by = select(1.0 - f.y, f.y, o.y == 1);
            let dz = abs(s.g - z);
            let w = (bx * by + 1e-3) * exp(-dz * inv_tol);
            acc = acc + vec2<f32>(s.r, s.b) * w;
            wsum = wsum + w;
            if (dz < best_dz) {
                best_dz = dz;
                best = vec2<f32>(s.r, s.b);
            }
        }
        ao = select(best, acc / max(wsum, 1e-8), wsum > 1e-5);
    } else {
        let s = textureLoad(t_src, fp, 0);
        ao = vec2<f32>(s.r, s.b);
    }
    let a = mix(ao.x, 1.0, saturate(ao.y) * pp.ssao2.z);
    return vec4<f32>(a, a, a, 1.0);
}
