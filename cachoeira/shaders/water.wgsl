// Água do lago (dono: water). Malha log-polar centrada na câmera principal (setores culled na CPU),
// deslocada pelas cascatas da FFT (water_fft.wgsl) e pelas ondulações do poço (water_ripples.wgsl).
// Main (fs_water): reflexo planar distorcido (fallback env/céu), refração da cópia da cena com mips
// e absorção pela distância percorrida na água, cáusticas no fundo, espuma (cristas, margem, poço),
// SSS nas cristas e especular do sol (alimenta o bloom). Saída com alpha pré-multiplicado.
// Espelho (fs_water_simple) e cubo (fs_water_cube): versão simplificada sem cópias da cena.

struct WaterParams {
    grid: vec4<f32>,      // centro x, centro z, theta0, dtheta
    grid2: vec4<f32>,     // r_a (1º anel), ln(r1/r_a), começa no centro (0/1), r1
    gridi: vec4<u32>,     // colunas (ângulo), anéis, colunas por setor, círculo completo (0/1)
    tile_size: vec4<f32>,     // tamanho (m) de cada cascata
    wave: vec4<f32>,      // amplitude, choppiness, cascatas, N da FFT
    flags: vec4<u32>,     // refração, cáusticas, espuma, ondulações
    ripple: vec4<f32>,    // origem x, origem z, tamanho (m), mips
    caus: vec4<f32>,      // tile (m), cascata, intensidade, profundidade de foco (m)
    misc: vec4<f32>,      // mips da FFT, força das rajadas, z do impacto, meia largura do impacto
};

@group(2) @binding(0) var<uniform> wp: WaterParams;
@group(2) @binding(1) var t_wdisp: texture_2d_array<f32>;
@group(2) @binding(2) var t_wderiv: texture_2d_array<f32>;
@group(2) @binding(3) var t_wripple: texture_2d_array<f32>;
@group(2) @binding(4) var t_wcaus: texture_2d_array<f32>;
@group(2) @binding(5) var s_wrepeat: sampler;
@group(2) @binding(6) var s_wclamp: sampler;

// absorção (1/m): o vermelho some rápido → turquesa no raso, verde-escuro no fundo
const ABSORB: vec3<f32> = vec3<f32>(0.46, 0.085, 0.11);
// albedo de espalhamento do volume (cor da água funda iluminada)
const SCATTER: vec3<f32> = vec3<f32>(0.010, 0.060, 0.052);
const SSS_COLOR: vec3<f32> = vec3<f32>(0.10, 0.42, 0.34);
const FOAM_ALBEDO: vec3<f32> = vec3<f32>(0.80, 0.84, 0.84);
const F0_WATER: f32 = 0.02;

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) base_xz: vec2<f32>,
    @location(2) height: f32,      // deslocamento vertical (crista > 0)
    @location(3) depth: f32,       // profundidade pelo heightmap (m)
};

// ---------------------------------------------------------------- malha

fn ring_radius(i: u32) -> f32 {
    let n = wp.gridi.y;
    if (wp.grid2.z > 0.5) {
        if (i == 0u) {
            return 0.0;
        }
        return wp.grid2.x * exp(wp.grid2.y * f32(i - 1u) / f32(max(n, 3u) - 2u));
    }
    return wp.grid2.x * exp(wp.grid2.y * f32(i) / f32(max(n, 2u) - 1u));
}

/// Rajadas: modulação lenta das ondas curtas (manchas de vento; quebra a repetição dos tiles).
fn gust(xz: vec2<f32>) -> f32 {
    let w = globals.wind.xy;
    let p = xz * 0.012 - w * globals.time * 0.02;
    let n = value_noise2(p) * 0.65 + value_noise2(p * 2.7 + vec2<f32>(13.1, 7.7)) * 0.35;
    return mix(1.0, 0.3 + 1.4 * n, wp.misc.y);
}

fn cascade_weight(c: u32, g: f32) -> f32 {
    // a cascata maior (swell do lago) não é modulada quando há outras
    return select(g, 1.0, c == 0u && wp.wave.z > 1.5);
}

fn ripple_uv(xz: vec2<f32>) -> vec2<f32> {
    return (xz - wp.ripple.xy) / wp.ripple.z;
}

fn ripple_fade(ru: vec2<f32>) -> f32 {
    let e = min(min(ru.x, ru.y), min(1.0 - ru.x, 1.0 - ru.y));
    return smoothstep(0.0, 0.08, e);
}

@vertex
fn vs_water(@builtin(vertex_index) vid: u32, @builtin(instance_index) sector: u32) -> VOut {
    let cps = wp.gridi.z;
    let col_l = vid % (cps + 1u);
    let ring = vid / (cps + 1u);
    var col = sector * cps + col_l;
    if (wp.gridi.w == 1u && col >= wp.gridi.x) {
        col = col - wp.gridi.x;
    }
    let theta = wp.grid.z + wp.grid.w * f32(col) / f32(wp.gridi.x);
    let r = ring_radius(ring);
    let xz = wp.grid.xy + r * vec2<f32>(cos(theta), sin(theta));
    // tamanho da célula da malha aqui (LOD do deslocamento: não amostra detalhe que a malha não mostra)
    let cell = max(r * wp.grid.w / f32(wp.gridi.x), max(r, wp.grid2.x) * wp.grid2.y / f32(wp.gridi.y));
    let depth = water_depth_at(xz);
    let fade = smoothstep(0.0, 2.5, depth);
    var d = vec3<f32>(0.0);
    let nc = u32(wp.wave.z);
    let g = gust(xz);
    for (var c = 0u; c < nc; c = c + 1u) {
        let lp = wp.tile_size[c];
        let texel = lp / wp.wave.w;
        let lod = clamp(log2(max(cell / texel, 1.0)), 0.0, wp.misc.x - 1.0);
        d += textureSampleLevel(t_wdisp, s_wrepeat, xz / lp, c, lod).xyz * cascade_weight(c, g);
    }
    d *= fade;
    if (wp.flags.w != 0u) {
        let ru = ripple_uv(xz);
        if (all(ru > vec2<f32>(0.0)) && all(ru < vec2<f32>(1.0))) {
            let texel_r = wp.ripple.z / f32(textureDimensions(t_wripple).x);
            let lod_r = clamp(log2(max(cell / texel_r, 1.0)), 0.0, wp.ripple.w - 1.0);
            d.y += textureSampleLevel(t_wripple, s_wclamp, ru, 0, lod_r).x * ripple_fade(ru);
        }
    }
    let p = vec3<f32>(xz.x + d.x, globals.water_level + d.y, xz.y + d.z);
    var o: VOut;
    o.clip = view.view_proj * vec4<f32>(p, 1.0);
    o.world = p;
    o.base_xz = xz;
    o.height = d.y;
    o.depth = depth;
    return o;
}

// ---------------------------------------------------------------- superfície

struct Surface {
    n: vec3<f32>,
    slope: vec2<f32>,
    foam: f32,       // espuma do jacobiano (cristas), acumulada no compute
    ripple_e: f32,   // energia das ondulações
};

/// Todas as amostras com derivada implícita ficam aqui (chamar no topo do fragment).
fn sample_surface(xz: vec2<f32>, fade_n: f32) -> Surface {
    var sl = vec2<f32>(0.0);
    var jac = vec2<f32>(0.0);
    var foam = 0.0;
    let nc = u32(wp.wave.z);
    let g = gust(xz);
    for (var c = 0u; c < nc; c = c + 1u) {
        let uv = xz / wp.tile_size[c];
        let w = cascade_weight(c, g);
        let dv = textureSample(t_wderiv, s_wrepeat, uv, c);
        sl += dv.xy * w;
        jac += dv.zw * w;
        if (wp.flags.z != 0u) {
            foam += textureSample(t_wdisp, s_wrepeat, uv, c).w * w;
        }
    }
    var re = 0.0;
    if (wp.flags.w != 0u) {
        let ru = ripple_uv(xz);
        let rs = textureSample(t_wripple, s_wclamp, ru, 0);
        let inside = select(0.0, 1.0, all(ru > vec2<f32>(0.0)) && all(ru < vec2<f32>(1.0))) * ripple_fade(ru);
        sl += rs.yz * inside;
        re = rs.w * inside;
    }
    sl *= fade_n;
    let j = max(vec2<f32>(1.0) + jac * fade_n, vec2<f32>(0.25));
    var s: Surface;
    s.slope = sl / j;
    s.n = normalize(vec3<f32>(-s.slope.x, 1.0, -s.slope.y));
    s.foam = foam * fade_n;
    s.ripple_e = re;
    return s;
}

fn sun_spec(n: vec3<f32>, v: vec3<f32>, rough: f32) -> vec3<f32> {
    let l = sun_dir();
    let h = normalize(l + v);
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 1e-4);
    let a = rough * rough;
    let spec = d_ggx(max(dot(n, h), 0.0), a) * v_smith_ggx(ndv, ndl, a) * f_schlick_scalar(F0_WATER, max(dot(v, h), 0.0));
    // limita para não estourar o f16 (o bloom pega o resto)
    return min(sun_radiance() * spec * ndl, vec3<f32>(40.0));
}

/// Textura procedural de espuma: renda (bordas de Voronoi) + bolhas, modulada por fbm.
fn foam_pattern(p: vec2<f32>) -> f32 {
    let w = worley2(p);
    let lace = 1.0 - smoothstep(0.02, 0.30, w.y - w.x);
    let blobs = 1.0 - smoothstep(0.08, 0.5, w.x);
    let n = fbm2(p * 0.43, 3) * 0.5 + 0.5;
    return saturate(max(lace, blobs * 0.6) * (0.35 + 1.0 * n));
}

/// Espuma do poço: forte na linha de impacto, rendas levadas pelo fluxo radial (flow map 2 fases).
fn pool_foam(xz: vec2<f32>, energy: f32) -> f32 {
    let zi = wp.misc.z;
    let hw = wp.misc.w;
    let src = vec2<f32>(clamp(xz.x, -hw, hw), zi);
    let dvec = xz - src;
    let d = length(dvec);
    let core = exp(-d * d / 45.0);
    let halo = exp(-d / 20.0);
    if (halo < 0.02 && energy < 0.02) {
        return 0.0;
    }
    let dir = dvec / max(d, 1e-3);
    let t = globals.time * 0.22;
    let ph0 = fract(t);
    let ph1 = fract(t + 0.5);
    let base = xz * 0.55;
    let f0 = foam_pattern(base - dir * ph0 * 3.0);
    let f1 = foam_pattern(base - dir * ph1 * 3.0 + vec2<f32>(17.3, 5.1));
    let pat = mix(f0, f1, abs(ph0 * 2.0 - 1.0));
    return saturate(core * 1.4 + halo * pat * 1.1 + energy * pat * 0.8);
}

/// Espuma da margem: faixa rasa com linhas que vão e voltam.
fn shore_foam(xz: vec2<f32>, depth: f32) -> f32 {
    let band = 1.0 - smoothstep(0.0, 1.1, depth);
    if (band <= 0.0) {
        return 0.0;
    }
    let wobble = value_noise2(xz * 0.35) * 6.0;
    let lines = sin(depth * 8.0 - globals.time * 1.5 + wobble) * 0.5 + 0.5;
    let pat = foam_pattern(xz * 1.3 + vec2<f32>(globals.time * 0.05, 0.0));
    let edge = 1.0 - smoothstep(0.0, 0.12, depth);
    return saturate(band * pat * (0.4 + 0.9 * lines) + edge * 0.7 * pat + edge * 0.25);
}

fn shade_foam(n: vec3<f32>, p: vec3<f32>, v: vec3<f32>, sun_vis: f32) -> vec3<f32> {
    let nf = normalize(vec3<f32>(n.x * 0.4, 1.0, n.z * 0.4));
    return shade_pbr_ex(FOAM_ALBEDO, nf, 0.85, 0.0, 1.0, p, v, sun_vis);
}

// ---------------------------------------------------------------- Main

@fragment
fn fs_water(in: VOut) -> @location(0) vec4<f32> {
    let fade_n = 0.3 + 0.7 * smoothstep(0.0, 1.5, in.depth);
    let su = sample_surface(in.base_xz, fade_n);
    let p = in.world;
    let cam = view.camera_pos.xyz;
    let dist = max(distance(cam, p), 1e-3);
    let v = (cam - p) / dist;
    let uv = screen_uv(in.clip);
    let pix = vec2<i32>(in.clip.xy);
    let l = sun_dir();
    let amb = sky_irradiance(vec3<f32>(0.0, 1.0, 0.0));
    let up = vec3<f32>(0.0, 1.0, 0.0);

    // câmera embaixo d'água: janela de Snell, fora dela reflexão interna total
    if (cam.y < globals.water_level) {
        let nb = -su.n;
        let cosi = saturate(dot(nb, v));
        let sin2t = (1.0 - cosi * cosi) * 1.333 * 1.333;
        let above = textureSampleLevel(t_scene_color, s_linear_clamp, uv + su.n.xz * 0.02, 1.0).rgb;
        let deep = SCATTER * (amb * 2.0 + sun_radiance() * max(l.y, 0.0) * 0.4);
        var col = select(above * (1.0 - f_schlick_scalar(F0_WATER, cosi)), deep, sin2t >= 1.0);
        let tr = exp(-ABSORB * dist);
        col = col * tr + deep * (vec3<f32>(1.0) - tr);
        clip_test(p);
        return vec4<f32>(col, 1.0);
    }

    // normal: longe as ondas viram rugosidade (as mips já tiram a média)
    let n = su.n;
    let ndv = max(dot(n, v), 1e-3);
    let fres = f_schlick_scalar(F0_WATER, ndv);
    let sun_vis = shadow_factor(p, up);

    // --- reflexo
    let r = reflect(-v, n);
    let r_up = normalize(vec3<f32>(r.x, max(r.y, 0.02), r.z));
    var refl: vec3<f32>;
    if (view_is_main() && has_quality(QUALITY_WATER_REFL)) {
        let off = n.xz * clamp(2.6 / dist, 0.006, 0.06);
        let ruv = clamp(reflection_uv(uv + off), vec2<f32>(0.0005), vec2<f32>(0.9995));
        refl = textureSampleLevel(t_water_refl, s_linear_clamp, ruv, 0.0).rgb;
    } else {
        refl = sample_env(r_up, 0.04);
    }

    // --- corpo d'água
    let d0 = textureLoad(t_scene_depth, pix, 0);
    let b0 = world_pos_from_depth(uv, d0);
    let thick0 = max(linear_depth(d0) - linear_depth(in.clip.z), 0.0);
    let vert0 = max(p.y - b0.y, 0.0);
    let scatter = SCATTER * (amb * 0.8 + sun_radiance() * max(l.y, 0.0) * 0.5 * mix(0.35, 1.0, sun_vis));
    var body: vec3<f32>;
    var body_a = 1.0;
    var path = clamp(distance(b0, p), 0.0, 400.0);
    if (wp.flags.x != 0u) {
        // refração: desloca o uv pela normal proporcional à espessura; não puxa o que está na frente
        var ruv = uv + n.xz * (min(thick0, 4.0) * 0.4 / max(dist, 2.0));
        ruv = clamp(ruv, vec2<f32>(0.0), vec2<f32>(1.0));
        let d1 = textureSampleLevel(t_scene_depth, s_nearest_clamp, ruv, 0);
        if (d1 > in.clip.z) {
            ruv = uv;
        }
        let d2 = textureSampleLevel(t_scene_depth, s_nearest_clamp, ruv, 0);
        let bottom = world_pos_from_depth(ruv, d2);
        path = clamp(distance(bottom, p), 0.0, 400.0);
        // água funda/turva: refração mais borrada (mips da cópia)
        let lod = clamp(log2(1.0 + path * 0.45), 0.0, max(globals.misc.y - 1.0, 0.0));
        var refr = textureSampleLevel(t_scene_color, s_linear_clamp, ruv, lod).rgb;

        if (wp.flags.y != 0u) {
            let bd = globals.water_level - bottom.y;
            let focus = smoothstep(0.03, 0.45, bd) * exp(-bd * 0.1) * day_factor();
            if (focus > 0.002 && path < 150.0) {
                let rs = refract(-l, up, 1.0 / 1.333);
                let mean_dir = rs.xz / max(-rs.y, 0.2);
                let q = bottom.xz - (bd - wp.caus.w) * mean_dir;
                // pegada do pixel no fundo, esticada no ângulo rasante (senão a rede de cáusticas vira ruído)
                let foot = (dist + path) * view.resolution.w * 2.0 * view.camera_dir.w / max(abs(v.y), 0.1);
                let texel = wp.caus.x / wp.wave.w;
                let lodc = clamp(log2(max(foot / texel, 1.0)), 0.0, wp.misc.x - 1.0);
                let ci = textureSampleLevel(t_wcaus, s_wrepeat, q / wp.caus.x, 0, lodc).rgb;
                let sh = shadow_factor(bottom, up);
                refr *= vec3<f32>(1.0) + (ci - vec3<f32>(1.0)) * (focus * wp.caus.z * sh);
            }
        }
        let tr = exp(-ABSORB * path);
        body = refr * tr + scatter * (vec3<f32>(1.0) - tr);
    } else {
        // sem refração: o fundo aparece pelo blend (sem distorção nem cor por canal)
        let tr = exp(-ABSORB * path);
        body = scatter * (vec3<f32>(1.0) - tr);
        body_a = 1.0 - dot(tr, vec3<f32>(0.3333));
        if (wp.flags.y != 0u) {
            let bd = globals.water_level - b0.y;
            let focus = smoothstep(0.03, 0.45, bd) * exp(-bd * 0.1) * day_factor();
            let q = b0.xz;
            let ci = textureSampleLevel(t_wcaus, s_wrepeat, q / wp.caus.x, 0, 0.0).rgb;
            let light = sun_radiance() * max(l.y, 0.0) * 0.12;
            body += max(ci - vec3<f32>(1.0), vec3<f32>(0.0)) * light * tr * focus * wp.caus.z * sun_vis;
        }
    }

    // --- luz atravessando as cristas (subsurface aproximado)
    let crest = saturate(in.height / (0.3 * max(wp.wave.x, 0.2)));
    let sss_k = crest * 2.4 * pow(saturate(dot(l, -v)), 4.0) * pow(saturate(0.5 - 0.5 * dot(l, n)), 3.0)
        + 0.25 * crest * pow(saturate(dot(v, n)), 2.0);
    let sss = SSS_COLOR * sun_radiance() * sun_vis * sss_k * 0.35;

    var rgb = (body + sss) * (1.0 - fres) + refl * fres;
    var a = body_a * (1.0 - fres) + fres;

    // --- sol
    let rough = 0.045 + 0.10 * saturate(dist / 350.0);
    rgb += sun_spec(n, v, rough) * sun_vis;

    // --- espuma
    if (wp.flags.z != 0u) {
        let caps = saturate(su.foam * 1.1);
        var f = 0.0;
        if (caps > 0.01) {
            f = caps * (0.25 + 0.75 * foam_pattern(in.base_xz * 1.7));
        }
        let shore_d = min(in.depth, vert0);
        f = max(f, shore_foam(in.base_xz, shore_d));
        f = max(f, pool_foam(in.base_xz, su.ripple_e));
        f = saturate(f);
        if (f > 0.0) {
            rgb = mix(rgb, shade_foam(n, p, v, sun_vis), f);
            a = mix(a, 1.0, f);
        }
    }

    // borda suave na linha d'água
    let edge = saturate(thick0 / 0.12);
    rgb *= edge;
    a *= edge;

    let fg = fog_at(p);
    rgb = rgb * fg.a + fg.rgb * (1.0 - fg.a) * a;
    clip_test(p);
    return vec4<f32>(rgb, a);
}

// ---------------------------------------------------------------- versão simplificada

fn shade_simple(in: VOut, opaque: bool) -> vec4<f32> {
    let fade_n = 0.3 + 0.7 * smoothstep(0.0, 1.5, in.depth);
    let su = sample_surface(in.base_xz, fade_n);
    let p = in.world;
    let cam = view.camera_pos.xyz;
    let dist = max(distance(cam, p), 1e-3);
    let v = (cam - p) / dist;
    let n = su.n;
    let ndv = max(abs(dot(n, v)), 1e-3);
    let fres = f_schlick_scalar(F0_WATER, ndv);
    let r = reflect(-v, n);
    let refl = sample_env(normalize(vec3<f32>(r.x, max(r.y, 0.02), r.z)), 0.06);
    let amb = sky_irradiance(vec3<f32>(0.0, 1.0, 0.0));
    let l = sun_dir();
    let scatter = SCATTER * (amb * 0.8 + sun_radiance() * max(l.y, 0.0) * 0.5);
    // caminho aproximado pela profundidade do heightmap e o ângulo de visão
    let path = in.depth / max(ndv, 0.15);
    let tr = exp(-ABSORB * path);
    var rgb: vec3<f32>;
    var a: f32;
    if (opaque) {
        // sem o que está embaixo: fundo de areia molhada iluminado
        let ground = vec3<f32>(0.30, 0.26, 0.19) * (sun_radiance() * max(l.y, 0.0) * INV_PI + amb);
        rgb = (ground * tr + scatter * (vec3<f32>(1.0) - tr)) * (1.0 - fres) + refl * fres;
        a = 1.0;
    } else {
        rgb = scatter * (vec3<f32>(1.0) - tr) * (1.0 - fres) + refl * fres;
        a = (1.0 - dot(tr, vec3<f32>(0.3333))) * (1.0 - fres) + fres;
    }
    rgb += sun_spec(n, v, 0.08);
    if (wp.flags.z != 0u) {
        let shore = (1.0 - smoothstep(0.0, 0.6, in.depth)) * 0.6;
        let f = saturate(su.foam * 1.2 + shore);
        let foam_col = FOAM_ALBEDO * (sun_radiance() * max(l.y, 0.0) * INV_PI + amb);
        rgb = mix(rgb, foam_col, f);
        a = mix(a, 1.0, f);
    }
    let fg = fog_at(p);
    rgb = rgb * fg.a + fg.rgb * (1.0 - fg.a) * a;
    clip_test(p);
    return vec4<f32>(rgb, a);
}

@fragment
fn fs_water_simple(in: VOut) -> @location(0) vec4<f32> {
    return shade_simple(in, false);
}

@fragment
fn fs_water_cube(in: VOut) -> @location(0) vec4<f32> {
    return shade_simple(in, true);
}
