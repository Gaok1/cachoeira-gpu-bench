// FXAA + saída final (dono: post). Entrada: LDR perceptual com luma no alpha.
// fs_fxaa: FXAA 3.11 (qualidade, 12 passos de busca) para outro LDR na resolução interna.
// fs_final: FXAA ou CAS (opcional), grão de filme, dither e conversão para o formato da saída
// (inclusive mudança de escala interna → saída).

const FXAA_EDGE_MIN: f32 = 0.0312;
const FXAA_EDGE_MAX: f32 = 0.125;
const FXAA_SUBPIX: f32 = 0.75;

fn ldr_tap(uv: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(t_src, s_linear_clamp, uv, 0.0);
}

fn fxaa_luma(uv: vec2<f32>) -> f32 {
    return textureSampleLevel(t_src, s_linear_clamp, uv, 0.0).a;
}

fn fxaa(uv: vec2<f32>) -> vec3<f32> {
    let ts = 1.0 / vec2<f32>(textureDimensions(t_src));
    let center = ldr_tap(uv);
    let lm = center.a;
    let ln = fxaa_luma(uv + vec2<f32>(0.0, -ts.y));
    let ls = fxaa_luma(uv + vec2<f32>(0.0, ts.y));
    let le = fxaa_luma(uv + vec2<f32>(ts.x, 0.0));
    let lw = fxaa_luma(uv + vec2<f32>(-ts.x, 0.0));
    let lmax = max(lm, max(max(ln, ls), max(le, lw)));
    let lmin = min(lm, min(min(ln, ls), min(le, lw)));
    let lrange = lmax - lmin;
    if (lrange < max(FXAA_EDGE_MIN, lmax * FXAA_EDGE_MAX)) {
        return center.rgb;
    }
    let lnw = fxaa_luma(uv + vec2<f32>(-ts.x, -ts.y));
    let lne = fxaa_luma(uv + vec2<f32>(ts.x, -ts.y));
    let lsw = fxaa_luma(uv + vec2<f32>(-ts.x, ts.y));
    let lse = fxaa_luma(uv + vec2<f32>(ts.x, ts.y));

    // subpixel
    let lavg = (2.0 * (ln + ls + le + lw) + (lnw + lne + lsw + lse)) / 12.0;
    let sub_a = saturate(abs(lavg - lm) / lrange);
    let sub_b = smoothstep(0.0, 1.0, sub_a);
    let subpix = sub_b * sub_b * FXAA_SUBPIX;

    let edge_h = abs(-2.0 * lw + lnw + lsw) + 2.0 * abs(-2.0 * lm + ln + ls) + abs(-2.0 * le + lne + lse);
    let edge_v = abs(-2.0 * ls + lsw + lse) + 2.0 * abs(-2.0 * lm + lw + le) + abs(-2.0 * ln + lnw + lne);
    let horz = edge_h >= edge_v;

    let l1 = select(lw, ln, horz);
    let l2 = select(le, ls, horz);
    let g1 = l1 - lm;
    let g2 = l2 - lm;
    let steep1 = abs(g1) >= abs(g2);
    let grad_scaled = 0.25 * max(abs(g1), abs(g2));
    var step_len = select(ts.x, ts.y, horz);
    var local_avg = 0.0;
    if (steep1) {
        step_len = -step_len;
        local_avg = 0.5 * (l1 + lm);
    } else {
        local_avg = 0.5 * (l2 + lm);
    }
    var cuv = uv;
    if (horz) {
        cuv.y = cuv.y + step_len * 0.5;
    } else {
        cuv.x = cuv.x + step_len * 0.5;
    }
    let off = select(vec2<f32>(0.0, ts.y), vec2<f32>(ts.x, 0.0), horz);
    var uv1 = cuv - off;
    var uv2 = cuv + off;
    var end1 = fxaa_luma(uv1) - local_avg;
    var end2 = fxaa_luma(uv2) - local_avg;
    var done1 = abs(end1) >= grad_scaled;
    var done2 = abs(end2) >= grad_scaled;
    var q = array<f32, 12>(1.0, 1.0, 1.0, 1.0, 1.0, 1.5, 2.0, 2.0, 2.0, 2.0, 4.0, 8.0);
    for (var i = 0; i < 12; i = i + 1) {
        if (done1 && done2) {
            break;
        }
        if (!done1) {
            uv1 = uv1 - off * q[i];
            end1 = fxaa_luma(uv1) - local_avg;
            done1 = abs(end1) >= grad_scaled;
        }
        if (!done2) {
            uv2 = uv2 + off * q[i];
            end2 = fxaa_luma(uv2) - local_avg;
            done2 = abs(end2) >= grad_scaled;
        }
    }
    let dist1 = select(uv.y - uv1.y, uv.x - uv1.x, horz);
    let dist2 = select(uv2.y - uv.y, uv2.x - uv.x, horz);
    let dir1 = dist1 < dist2;
    let dist_final = min(dist1, dist2);
    let thickness = dist1 + dist2;
    let pixel_off = -dist_final / max(thickness, 1e-6) + 0.5;
    let center_smaller = lm < local_avg;
    let correct = (select(end2, end1, dir1) < 0.0) != center_smaller;
    let final_off = max(select(0.0, pixel_off, correct), subpix);
    var fuv = uv;
    if (horz) {
        fuv.y = fuv.y + final_off * step_len;
    } else {
        fuv.x = fuv.x + final_off * step_len;
    }
    return ldr_tap(fuv).rgb;
}

/// Contrast Adaptive Sharpening (AMD FidelityFX CAS, versão sem escala).
fn cas(uv: vec2<f32>) -> vec3<f32> {
    let ts = 1.0 / vec2<f32>(textureDimensions(t_src));
    let a = ldr_tap(uv + vec2<f32>(-ts.x, -ts.y)).rgb;
    let b = ldr_tap(uv + vec2<f32>(0.0, -ts.y)).rgb;
    let c = ldr_tap(uv + vec2<f32>(ts.x, -ts.y)).rgb;
    let d = ldr_tap(uv + vec2<f32>(-ts.x, 0.0)).rgb;
    let e = ldr_tap(uv).rgb;
    let f = ldr_tap(uv + vec2<f32>(ts.x, 0.0)).rgb;
    let g = ldr_tap(uv + vec2<f32>(-ts.x, ts.y)).rgb;
    let h = ldr_tap(uv + vec2<f32>(0.0, ts.y)).rgb;
    let i = ldr_tap(uv + vec2<f32>(ts.x, ts.y)).rgb;
    var mn = min(min(min(d, e), min(f, b)), h);
    let mn2 = min(mn, min(min(a, c), min(g, i)));
    mn = mn + mn2;
    var mx = max(max(max(d, e), max(f, b)), h);
    let mx2 = max(mx, max(max(a, c), max(g, i)));
    mx = mx + mx2;
    var amp = saturate(min(mn, 2.0 - mx) / max(mx, vec3<f32>(1e-5)));
    amp = sqrt(amp);
    let peak = -1.0 / mix(8.0, 5.0, saturate(pp.look.w));
    let w = amp * peak;
    return saturate((b * w + d * w + f * w + h * w + e) / (1.0 + 4.0 * w));
}

@fragment
fn fs_fxaa(in: FullscreenOut) -> @location(0) vec4<f32> {
    let c = fxaa(in.uv);
    return vec4<f32>(c, dot(c, vec3<f32>(0.299, 0.587, 0.114)));
}

@fragment
fn fs_final(in: FullscreenOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    var c: vec3<f32>;
    switch pp.flags.w {
        case 1u: {
            c = fxaa(uv);
        }
        case 2u: {
            c = cas(uv);
        }
        default: {
            c = ldr_tap(uv).rgb;
        }
    }
    let pix = vec2<u32>(in.pos.xy);
    // grão de filme: ruído triangular animado, mais forte nas sombras e médios
    if (pp.look.z > 0.0) {
        let h = pcg3d(vec3<u32>(pix, pp.flags2.x));
        let n = (f32(h.x & 0xffffu) + f32(h.y & 0xffffu)) / 65535.0 - 1.0;
        let lum = dot(c, vec3<f32>(0.299, 0.587, 0.114));
        c = c + vec3<f32>(n * pp.look.z * (1.0 - 0.7 * lum));
    }
    // dither de ±0,5/255 com blue noise (sem banding no céu)
    c = c + vec3<f32>((blue_noise(pix).b - 0.5) / 255.0);
    c = saturate(c);
    if (pp.flags.z != 0u) {
        // o alvo sRGB codifica de novo
        return vec4<f32>(srgb_to_linear(c), 1.0);
    }
    return vec4<f32>(c, 1.0);
}
