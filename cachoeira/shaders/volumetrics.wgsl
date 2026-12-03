// =====================================================================================
// Névoa volumétrica / god rays (dono: atmosphere), no pós da Main.
// Raymarch da câmera até o depth (`fog_steps` amostras, distribuição quadrática) em resolução
// cheia ou meia (checkerboard min/max do depth), amostrando o shadow map do sol a cada passo
// (`godrays`), a sombra das nuvens e ruído 3D (`fog_noise`). A névoa analítica dos módulos
// (apply_fog) já cobre a parte média; aqui entra a diferença física: fase anisotrópica do sol
// com sombra (feixes de luz) + densidade extra (ruído, névoa da cachoeira) com sua extinção.
// Composição: upsample bilateral (pesos por distância) somando no HDR com blend
// dst·T_extra + src.
// =====================================================================================

@group(3) @binding(10) var t_vol_color: texture_2d<f32>;
@group(3) @binding(11) var t_vol_depth: texture_2d<f32>;

struct VolOut {
    @location(0) color: vec4<f32>,
    @location(1) dist: f32,
};

@vertex
fn vs_vol(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    return fullscreen_vertex(vid, 0.0);
}

/// Sombra do sol (1 tap na cascata certa, sem PCF): é o que desenha os feixes.
fn vol_sun_shadow(p: vec3<f32>) -> f32 {
    if (globals.shadow_params.w < 0.5) {
        return 1.0;
    }
    let count = u32(globals.shadow_params.x);
    let c = shadow_cascade_index(p);
    if (c >= count) {
        return 1.0;
    }
    let q = globals.shadow_view_proj[c] * vec4<f32>(p, 1.0);
    let ndc = q.xyz / q.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(t_shadow, s_shadow, uv, i32(c), ndc.z - 0.0008);
}

/// Transmitância das nuvens até o sol (mapa visto de cima, projetado ao longo do sol).
fn vol_cloud_shadow(p: vec3<f32>) -> f32 {
    if (!atm_has(ATM_CLOUD_SHADOW)) {
        return 1.0;
    }
    let sun = sun_dir();
    let xz = p.xz - sun.xz / max(sun.y, 0.05) * p.y;
    let uv = (xz - atmo.cloud_shadow.xy) / atmo.cloud_shadow.z + 0.5;
    let s = textureSampleLevel(t_cl_shadow, s_atm_clamp, uv, 0.0).r;
    return mix(1.0, s, atmo.cloud_shadow.w);
}

/// Forma da névoa da queda d'água: pluma no poço de impacto + cortina subindo junto da queda.
fn vol_mist_shape(p: vec3<f32>) -> f32 {
    let q = p - vec3<f32>(FALL_IMPACT.x, globals.water_level, FALL_IMPACT.z);
    let y = max(q.y, 0.0);
    let rad = 12.0 + 0.5 * y;
    let plume = exp(-dot(q.xz, q.xz) / (rad * rad)) * exp(-y / 18.0);
    let dz = (p.z - (LIP_CENTER.z + 9.0)) / 9.0;
    let sheet = exp(-(q.x * q.x) / (LIP_HALF_WIDTH * LIP_HALF_WIDTH * 1.6) - dz * dz)
        * smoothstep(LIP_CENTER.y + 2.0, 6.0, p.y) * 0.2;
    return plume + sheet;
}

/// Parte do sol que a névoa analítica (fog_color_dir) já colocou, por unidade de densidade.
fn vol_analytic_sun(rd: vec3<f32>) -> vec3<f32> {
    let mu = max(dot(rd, sun_dir()), 0.0);
    let glow = vec3<f32>(1.0, 0.85, 0.6) * pow(mu, 6.0) * 0.5 * day_factor();
    return atmo.fog_sun.rgb + glow;
}

/// Integra o raio: rgb = luz somada (pode ser negativa: tira o que a névoa analítica pôs onde
/// há sombra), a = transmitância da densidade extra (ruído + névoa da cachoeira).
fn vol_integrate(ro: vec3<f32>, rd: vec3<f32>, len: f32, total: f32, jitter: f32) -> vec4<f32> {
    let sun = sun_dir();
    let cos_t = dot(rd, sun);
    let ph_haze = mix(atm_hg(cos_t, 0.35), atm_hg(cos_t, 0.85), 0.15);
    let ph_mist = mix(atm_hg(cos_t, 0.7), atm_hg(cos_t, -0.25), 0.2);
    let sun_l = globals.sun_color.rgb;
    let analytic = vol_analytic_sun(rd);
    let amb = globals.fog_color.rgb - atmo.fog_sun.rgb;   // parte ambiente (céu) da névoa analítica
    let fog_d = atmo.fog.x;
    let falloff = atmo.fog.y;
    let base_h = atmo.fog.z;
    let godrays = atm_has(ATM_GODRAYS);
    let noise = atm_has(ATM_FOG_NOISE);
    let mist_k = atmo.fog2.x * 0.012;
    let drift = vec3<f32>(globals.wind.x, 0.0, globals.wind.y) * globals.time * 1.5;
    let rise = vec3<f32>(0.0, -globals.time * 2.5, 0.0);
    let n = max(atmo.counts.w, 1u);
    let inv_n = 1.0 / f32(n);
    var L = vec3<f32>(0.0);
    var T = 1.0;
    var tx = 1.0;
    var t_prev = 0.0;
    for (var i = 0u; i < n; i++) {
        let x = (f32(i) + 1.0) * inv_n;
        let t_next = len * x * x;
        let dt = t_next - t_prev;
        let t = t_prev + dt * jitter;
        t_prev = t_next;
        let p = ro + rd * t;
        let sb = fog_d * exp(-falloff * max(p.y - base_h, -40.0));
        var sn = 0.0;
        var sm = mist_k * vol_mist_shape(p);
        if (noise) {
            let nz = textureSampleLevel(t_cl_detail, s_atm_repeat, (p + drift) / 140.0, 0.0);
            sn = sb * atmo.fog2.y * max(nz.r - 0.35, 0.0) * 3.0;
            if (sm > 1e-5) {
                let nm = textureSampleLevel(t_cl_detail, s_atm_repeat, (p + rise) / 45.0, 0.0);
                sm *= 0.1 + 1.8 * nm.g * nm.g;
            }
        }
        let sx = sn + sm;
        let st = sb + sx;
        var vis = vol_cloud_shadow(p);
        if (godrays) {
            vis *= vol_sun_shadow(p);
        }
        let lsun = sun_l * vis;
        let S = sb * (lsun * ph_haze - analytic)
            + sn * (lsun * ph_haze + amb)
            + sm * (lsun * ph_mist + amb);
        let tr = exp(-st * dt);
        L += T * (S - S * tr) / max(st, 1e-7);
        T *= tr;
        tx *= exp(-sx * dt);
    }
    // cauda além do alcance do raymarch: analítica, sem sombra do terreno
    if (total > len) {
        let p = ro + rd * len;
        let sb = fog_d * exp(-falloff * max(p.y - base_h, -40.0));
        let rem = total - len;
        let dy = rd.y * rem;
        var amount = sb * rem;
        if (abs(dy) > 1e-3) {
            amount *= (1.0 - exp(-falloff * dy)) / (falloff * dy);
        }
        let S = sun_l * vol_cloud_shadow(p) * ph_haze - analytic;
        L += T * S * (1.0 - exp(-amount));
    }
    return vec4<f32>(L, tx);
}

@fragment
fn fs_vol_march(in: FullscreenOut) -> VolOut {
    let px = vec2<i32>(in.pos.xy);
    let dims = vec2<i32>(globals.main_resolution.xy);
    var fpx = min(px, dims - 1);
    var d = textureLoad(t_scene_depth, fpx, 0);
    if (atm_has(ATM_HALF_RES)) {
        // checkerboard min/max do depth 2×2 (preserva silhuetas finas no upsample)
        let b = px * 2;
        let p00 = min(b, dims - 1);
        let p10 = min(b + vec2<i32>(1, 0), dims - 1);
        let p01 = min(b + vec2<i32>(0, 1), dims - 1);
        let p11 = min(b + vec2<i32>(1, 1), dims - 1);
        let d00 = textureLoad(t_scene_depth, p00, 0);
        let d10 = textureLoad(t_scene_depth, p10, 0);
        let d01 = textureLoad(t_scene_depth, p01, 0);
        let d11 = textureLoad(t_scene_depth, p11, 0);
        let take_max = ((px.x + px.y) & 1) == 0;
        fpx = p00;
        d = d00;
        if ((take_max && d10 > d) || (!take_max && d10 < d)) { d = d10; fpx = p10; }
        if ((take_max && d01 > d) || (!take_max && d01 < d)) { d = d01; fpx = p01; }
        if ((take_max && d11 > d) || (!take_max && d11 < d)) { d = d11; fpx = p11; }
    }
    let uv = (vec2<f32>(fpx) + 0.5) * globals.main_resolution.zw;
    let ro = view.camera_pos.xyz;
    var rd: vec3<f32>;
    var dist: f32;
    if (d <= 0.0) {
        rd = view_ray(uv);
        dist = atmo.fog2.w;
    } else {
        let v = world_pos_from_depth(uv, d) - ro;
        dist = length(v);
        rd = v / max(dist, 1e-4);
    }
    var total = dist;
    if (atm_has(ATM_WATER_CLAMP) && ro.y > globals.water_level && rd.y < -1e-4) {
        total = min(total, (globals.water_level - ro.y) / rd.y);
    }
    let len = min(total, atmo.fog.w);
    let jitter = blue_noise(vec2<u32>(px)).g;
    var o: VolOut;
    o.color = vol_integrate(ro, rd, len, total, jitter);
    o.dist = dist;
    return o;
}

@fragment
fn fs_vol_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let px = vec2<i32>(in.pos.xy);
    let hdims = vec2<i32>(atmo.vol_size.xy);
    if (!atm_has(ATM_HALF_RES)) {
        return textureLoad(t_vol_color, min(px, hdims - 1), 0);
    }
    let d = textureLoad(t_scene_depth, px, 0);
    let uv = (vec2<f32>(px) + 0.5) * globals.main_resolution.zw;
    var dist = atmo.fog2.w;
    if (d > 0.0) {
        dist = length(world_pos_from_depth(uv, d) - view.camera_pos.xyz);
    }
    let hp = (vec2<f32>(px) + 0.5) * 0.5 - 0.5;
    let b = vec2<i32>(floor(hp));
    let f = hp - floor(hp);
    var acc = vec4<f32>(0.0);
    var wsum = 0.0;
    var best = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    var best_dz = 1e9;
    for (var j = 0; j < 2; j++) {
        for (var i = 0; i < 2; i++) {
            let q = clamp(b + vec2<i32>(i, j), vec2<i32>(0), hdims - 1);
            let c = textureLoad(t_vol_color, q, 0);
            let qd = textureLoad(t_vol_depth, q, 0).r;
            let wx = select(1.0 - f.x, f.x, i == 1);
            let wy = select(1.0 - f.y, f.y, j == 1);
            let dz = abs(qd - dist) / max(dist, 1.0);
            let w = wx * wy / (1.0 + dz * dz * 2500.0) + 1e-5;
            acc += c * w;
            wsum += w;
            if (dz < best_dz) {
                best_dz = dz;
                best = c;
            }
        }
    }
    if (wsum < 0.02) {
        return best;
    }
    return acc / wsum;
}
