// Grama (vegetation): render das lâminas geradas em grass_gen.wgsl. Cada lâmina é uma tira de
// triângulos com 2·S+1 vértices (S = segmentos do balde de LOD), curva de Bézier quadrática,
// afinando até a ponta, normal "arredondada" e alargamento quando vista de lado.
// Luz: difuso com wrap, translucência contra o sol, brilho suave, AO na base, sombra das cascatas.

@group(2) @binding(0) var<uniform> gp: GrassParams;
@group(2) @binding(1) var<storage, read> blades: array<Blade>;

struct GrassOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) tnrm: vec3<f32>,                         // normal do terreno
    @location(3) t_side: vec2<f32>,                       // x altura relativa, y lado
    @location(4) @interpolate(flat) col_base: vec3<f32>,
    @location(5) @interpolate(flat) col_tip: vec3<f32>,
    @location(6) @interpolate(flat) attr: vec4<f32>,      // x tipo, y semente, z oclusão da touceira
};

fn width_profile(kind: u32, t: f32) -> f32 {
    if (kind == BLADE_HERB) {
        return pow(max(sin(PI * min(t * 1.05, 1.0)), 0.0), 0.7) * 1.1;
    }
    if (kind == BLADE_FLOWER) {
        // haste fina + "cabeça" de pétalas perto da ponta
        let head = smoothstep(0.78, 0.88, t) * (1.0 - smoothstep(0.93, 1.0, t));
        return 0.35 * (1.0 - t) + head * 4.0;
    }
    return pow(1.0 - t, 0.7) * (1.0 + 0.2 * sin(PI * t));
}

fn blade_colors(kind: u32, seed: f32, base: vec3<f32>) -> array<vec3<f32>, 2> {
    // manchas grandes: verde mais seco ou mais azulado
    let m = value_noise2(base.xz * 0.012);
    let m2 = value_noise2(base.xz * 0.05 + vec2<f32>(11.0, 3.0));
    var c0 = vec3<f32>(0.022, 0.048, 0.011);
    var c1 = vec3<f32>(0.15, 0.23, 0.045);
    let warm = vec3<f32>(0.27, 0.28, 0.065);
    let cool = vec3<f32>(0.075, 0.19, 0.075);
    c1 = mix(c1, warm, smoothstep(0.55, 0.85, m) * 0.6 + (seed - 0.5) * 0.25);
    c1 = mix(c1, cool, smoothstep(0.5, 0.2, m2) * 0.35);
    c1 = c1 * (0.85 + 0.3 * fract(seed * 7.13));
    if (kind == BLADE_DRY) {
        c0 = vec3<f32>(0.07, 0.065, 0.03);
        c1 = vec3<f32>(0.40, 0.33, 0.16) * (0.8 + 0.4 * fract(seed * 3.7));
    } else if (kind == BLADE_HERB) {
        c0 = vec3<f32>(0.018, 0.055, 0.012);
        c1 = vec3<f32>(0.075, 0.19, 0.035) * (0.85 + 0.3 * fract(seed * 5.3));
    } else if (kind == BLADE_FLOWER) {
        c0 = vec3<f32>(0.03, 0.07, 0.015);
        let pick = u32(seed * 4.0) % 4u;
        if (pick == 0u) {
            c1 = vec3<f32>(0.85, 0.55, 0.03);
        } else if (pick == 1u) {
            c1 = vec3<f32>(0.80, 0.80, 0.74);
        } else if (pick == 2u) {
            c1 = vec3<f32>(0.33, 0.11, 0.55);
        } else {
            c1 = vec3<f32>(0.72, 0.13, 0.05);
        }
    }
    return array<vec3<f32>, 2>(c0, c1);
}

fn blade_vertex(idx: u32, vid: u32, segs: u32) -> GrassOut {
    let b = blades[idx];
    let base = b.base;
    let yaw = f32(b.packed & 255u) / 255.0 * TAU;
    let width = f32((b.packed >> 8u) & 255u) / 255.0 * BLADE_MAX_WIDTH;
    let kind = (b.packed >> 16u) & 15u;
    let seed = f32(b.packed >> 20u) / 4095.0;
    let a = unpack2x16float(b.ctrl.x);
    let c = unpack2x16float(b.ctrl.y);
    let d = unpack2x16float(b.ctrl.z);
    let v1 = vec3<f32>(a.x, a.y, c.x);
    let v2 = vec3<f32>(c.y, d.x, d.y);
    let tn = oct_decode(unpack2x16snorm(b.ctrl.w));

    let nseg = max(segs, 1u);
    let level = min(vid / 2u, nseg);
    let t = f32(level) / f32(nseg);
    let side = select(-1.0, 1.0, (vid & 1u) == 1u);
    let omt = 1.0 - t;
    let p = base + 2.0 * omt * t * v1 + t * t * v2;
    let tangent = normalize(2.0 * omt * v1 + 2.0 * t * (v2 - v1) + vec3<f32>(0.0, 1e-4, 0.0));
    let facing = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    let right = vec3<f32>(-facing.z, 0.0, facing.x);
    let half_w = 0.5 * width * width_profile(kind, t);
    var wp = p + right * (side * half_w);

    let n0 = normalize(cross(tangent, right));
    // vista de lado: empurra os vértices no plano da tela para a lâmina não sumir
    let to_cam = view.camera_pos.xyz - base;
    let vdir = to_cam / max(length(to_cam), 1e-3);
    let edge_on = 1.0 - abs(dot(n0, vdir));
    let sr = cross(vdir, vec3<f32>(0.0, 1.0, 0.0));
    let sr_len = length(sr);
    if (sr_len > 1e-3) {
        let srn = sr / sr_len;
        let s = select(-1.0, 1.0, dot(srn, right) >= 0.0);
        wp = wp + srn * (side * s * half_w * edge_on * 0.8);
    }

    var o: GrassOut;
    o.clip = view.view_proj * vec4<f32>(wp, 1.0);
    o.world = wp;
    o.nrm = normalize(n0 + right * (side * 0.45));
    o.tnrm = tn;
    o.t_side = vec2<f32>(t, side);
    let cols = blade_colors(kind, seed, base);
    o.col_base = cols[0];
    o.col_tip = cols[1];
    let clump = value_noise2(base.xz * 0.35 + vec2<f32>(3.7, 8.1));
    o.attr = vec4<f32>(f32(kind), seed, mix(0.75, 1.0, clump), 0.0);
    return o;
}

@vertex
fn vs_near(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> GrassOut {
    return blade_vertex(iid, vid, gp.counts.y);
}

@vertex
fn vs_far(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> GrassOut {
    return blade_vertex(gp.counts.x - 1u - iid, vid, gp.counts.z);
}

// Sombra: sempre com os segmentos do balde "longe" (2·S_longe+1 vértices nos dois baldes).
@vertex
fn vs_shadow_near(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {
    return blade_vertex(iid, vid, gp.counts.z).clip;
}

@vertex
fn vs_shadow_far(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {
    return blade_vertex(gp.counts.x - 1u - iid, vid, gp.counts.z).clip;
}

@fragment
fn fs_grass(in: GrassOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    let wp = in.world;
    var n = normalize(in.nrm);
    if (!ff) {
        n = -n;
    }
    let tn = normalize(in.tnrm);
    let t = in.t_side.x;
    let kind = u32(in.attr.x + 0.5);
    let v = normalize(view.camera_pos.xyz - wp);

    var albedo = mix(in.col_base, in.col_tip, smoothstep(0.0, 1.0, t));
    if (kind == BLADE_FLOWER) {
        let stem = vec3<f32>(0.05, 0.12, 0.025);
        albedo = mix(mix(in.col_base, stem, t), in.col_tip, smoothstep(0.80, 0.86, t));
    } else {
        // nervura central levemente mais clara
        albedo = albedo * (1.0 + 0.12 * (1.0 - abs(in.t_side.y)));
    }

    let l = sun_dir();
    let shadow = shadow_factor(wp, tn);
    let nl = dot(n, l);
    let wrap = max((nl + 0.35) / 1.35, 0.0);
    // luz atravessando a lâmina quando se olha contra o sol
    let back = pow(max(dot(-v, l), 0.0), 3.0);
    let thin = 1.0 - t * 0.3;
    let trans = (back * 1.2 + 0.2 * max(-nl, 0.0)) * thin;
    let trans_col = albedo * vec3<f32>(1.3, 1.45, 0.65);
    let h = normalize(l + v);
    let spec = pow(max(dot(n, h), 0.0), 40.0) * 0.06 * (0.3 + t);
    let sun = sun_radiance() * shadow;
    // AO: base escura, touceira mais densa = mais escura
    let ao = mix(0.22, 1.0, smoothstep(0.0, 0.8, t)) * in.attr.z;
    let amb = sky_irradiance(normalize(mix(n, tn, 0.6))) * albedo * ao * mix(0.6, 1.0, shadow);
    var col = sun * (albedo * INV_PI * wrap * mix(0.5, 1.0, ao) + trans_col * INV_PI * trans + vec3<f32>(spec)) + amb;
    col = apply_fog(col, wp);
    clip_test(wp);
    return vec4<f32>(col, 1.0);
}
