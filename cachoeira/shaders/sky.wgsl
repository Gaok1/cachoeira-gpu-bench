// =====================================================================================
// Céu físico (dono: atmosphere). Composição: common + sky.wgsl + clouds.wgsl + volumetrics.wgsl.
// Rayleigh + Mie + ozônio (Hillaire 2020): LUT de transmitância (256×64) e LUT de
// multi-espalhamento (32×32) por compute; o céu é raymarched por pixel com `atmosphere_steps`
// amostras (custo por pixel proporcional). Disco solar com escurecimento de borda, estrelas,
// nuvens (clouds.wgsl) e a névoa do horizonte casando com a névoa analítica (`fog_at`).
// Unidades da atmosfera em km (centro do planeta na origem); mundo em metros.
// =====================================================================================

struct AtmoParams {
    rayleigh: vec4<f32>,      // rgb espalhamento Rayleigh (1/km), w altura de escala (km)
    mie: vec4<f32>,           // x espalhamento, y extinção (1/km), z altura de escala (km), w g
    ozone: vec4<f32>,         // rgb absorção (1/km), w altura do centro da camada (km)
    planet: vec4<f32>,        // x raio do chão, y raio do topo (km), z altura da câmera (km), w iluminância do sol
    sun: vec4<f32>,           // x cos(raio angular do disco), y brilho do disco, z ganho do céu, w noite (0..1)
    counts: vec4<u32>,        // x passos da atmosfera, y passos das nuvens, z passos de luz, w passos da névoa
    flags: vec4<u32>,         // x bits ATM_*, y frame, z histórico das nuvens válido, w quadros acumulados
    clouds: vec4<f32>,        // x base (m), y topo (m), z cobertura, w coef. de extinção (1/m)
    clouds2: vec4<f32>,       // xy deslocamento do vento (m), z erosão de detalhe, w distância máxima (m)
    cloud_shadow: vec4<f32>,  // xy origem (m), z tamanho (m), w intensidade
    fog: vec4<f32>,           // x densidade base (1/m), y queda com a altura, z altura base, w alcance do raymarch (m)
    fog2: vec4<f32>,          // x névoa da cachoeira, y ruído, z -, w distância do céu (m)
    amb_top: vec4<f32>,       // luz ambiente no topo das nuvens
    amb_bottom: vec4<f32>,    // luz ambiente na base das nuvens
    fog_sun: vec4<f32>,       // rgb parte do sol já contida na névoa analítica (por unidade de densidade)
    vol_size: vec4<f32>,      // w, h, 1/w, 1/h do alvo volumétrico
};

const ATM_CLOUDS: u32 = 1u;
const ATM_CLOUD_DETAIL: u32 = 2u;
const ATM_GODRAYS: u32 = 4u;
const ATM_FOG_NOISE: u32 = 8u;
const ATM_HALF_RES: u32 = 16u;
const ATM_SKY_REFL: u32 = 32u;
const ATM_VOLUMETRIC: u32 = 64u;
const ATM_CLOUD_SHADOW: u32 = 128u;
const ATM_WATER_CLAMP: u32 = 256u;

const ATM_TRANS_W: f32 = 256.0;
const ATM_TRANS_H: f32 = 64.0;
const ATM_MS_SIZE: f32 = 32.0;
const ATM_GROUND_ALBEDO: vec3<f32> = vec3<f32>(0.10, 0.11, 0.08);

@group(2) @binding(0) var<uniform> atmo: AtmoParams;
@group(2) @binding(1) var t_atm_transmittance: texture_2d<f32>;
@group(2) @binding(2) var t_atm_multiscatter: texture_2d<f32>;
@group(2) @binding(3) var t_cl_base: texture_3d<f32>;
@group(2) @binding(4) var t_cl_detail: texture_3d<f32>;
@group(2) @binding(5) var t_cl_weather: texture_2d<f32>;
@group(2) @binding(6) var t_cl_shadow: texture_2d<f32>;
@group(2) @binding(7) var s_atm_repeat: sampler;
@group(2) @binding(8) var s_atm_clamp: sampler;

@group(3) @binding(0) var out_transmittance: texture_storage_2d<rgba16float, write>;
@group(3) @binding(1) var out_multiscatter: texture_storage_2d<rgba16float, write>;
@group(3) @binding(2) var out_sky_cube: texture_storage_2d_array<rgba16float, write>;

fn atm_has(bit: u32) -> bool {
    return (atmo.flags.x & bit) != 0u;
}

// ---- meio participante ------------------------------------------------------------------

struct AtmMedium {
    scat_r: vec3<f32>,
    scat_m: f32,
    ext: vec3<f32>,
};

fn atm_medium(h_in: f32) -> AtmMedium {
    let h = max(h_in, 0.0);
    let dr = exp(-h / atmo.rayleigh.w);
    let dm = exp(-h / atmo.mie.z);
    let doz = max(0.0, 1.0 - abs(h - atmo.ozone.w) / 15.0);
    var m: AtmMedium;
    m.scat_r = atmo.rayleigh.rgb * dr;
    m.scat_m = atmo.mie.x * dm;
    m.ext = m.scat_r + vec3<f32>(atmo.mie.y * dm) + atmo.ozone.rgb * doz;
    return m;
}

/// Interseção com esfera centrada na origem (forma numericamente estável). (-1,-1) = não bate.
fn atm_ray_sphere(ro: vec3<f32>, rd: vec3<f32>, radius: f32) -> vec2<f32> {
    let r0 = length(ro);
    let b = dot(ro, rd);
    let c = (r0 - radius) * (r0 + radius);
    let disc = b * b - c;
    if (disc < 0.0) {
        return vec2<f32>(-1.0);
    }
    let s = sqrt(disc);
    var q = -(b + select(-s, s, b >= 0.0));
    if (abs(q) < 1e-12) {
        q = -1e-12;
    }
    let t0 = q;
    let t1 = c / q;
    return vec2<f32>(min(t0, t1), max(t0, t1));
}

fn atm_phase_rayleigh(c: f32) -> f32 {
    return 3.0 / (16.0 * PI) * (1.0 + c * c);
}

/// Cornette-Shanks (Mie).
fn atm_phase_mie(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    let k = 3.0 / (8.0 * PI) * (1.0 - g2) / (2.0 + g2);
    return k * (1.0 + c * c) / pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5);
}

/// Henyey-Greenstein.
fn atm_hg(c: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / (4.0 * PI * pow(max(1.0 + g2 - 2.0 * g * c, 1e-4), 1.5));
}

// ---- LUTs -------------------------------------------------------------------------------

fn atm_unit_to_tex(u: f32, n: f32) -> f32 {
    return 0.5 / n + u * (1.0 - 1.0 / n);
}

fn atm_tex_to_unit(u: f32, n: f32) -> f32 {
    return (u - 0.5 / n) / (1.0 - 1.0 / n);
}

/// (r, mu) → uv da LUT de transmitância (parametrização de Bruneton).
fn atm_trans_uv(r: f32, mu: f32) -> vec2<f32> {
    let rg = atmo.planet.x;
    let rt = atmo.planet.y;
    let H = sqrt((rt - rg) * (rt + rg));
    let rho = sqrt(max((r - rg) * (r + rg), 0.0));
    let disc = r * r * (mu * mu - 1.0) + rt * rt;
    let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
    let d_min = rt - r;
    let d_max = rho + H;
    let x_mu = saturate((d - d_min) / max(d_max - d_min, 1e-4));
    let x_r = saturate(rho / H);
    return vec2<f32>(atm_unit_to_tex(x_mu, ATM_TRANS_W), atm_unit_to_tex(x_r, ATM_TRANS_H));
}

/// Inverso de atm_trans_uv: uv → (r, mu).
fn atm_trans_params(uv: vec2<f32>) -> vec2<f32> {
    let x_mu = saturate(atm_tex_to_unit(uv.x, ATM_TRANS_W));
    let x_r = saturate(atm_tex_to_unit(uv.y, ATM_TRANS_H));
    let rg = atmo.planet.x;
    let rt = atmo.planet.y;
    let H = sqrt((rt - rg) * (rt + rg));
    let rho = H * x_r;
    let r = sqrt(rho * rho + rg * rg);
    let d_min = rt - r;
    let d_max = rho + H;
    let d = d_min + x_mu * (d_max - d_min);
    var mu = 1.0;
    if (d > 1e-5) {
        mu = (H * H - rho * rho - d * d) / (2.0 * r * d);
    }
    return vec2<f32>(r, clamp(mu, -1.0, 1.0));
}

fn atm_transmittance(r: f32, mu: f32) -> vec3<f32> {
    return textureSampleLevel(t_atm_transmittance, s_atm_clamp, atm_trans_uv(r, mu), 0.0).rgb;
}

/// Transmitância até o sol com o planeta bloqueando (penumbra do disco no horizonte).
fn atm_sun_transmittance(r: f32, mu_s: f32) -> vec3<f32> {
    let sin_h = atmo.planet.x / r;
    let cos_h = -sqrt(max(1.0 - sin_h * sin_h, 0.0));
    let vis = smoothstep(-0.006, 0.006, mu_s - cos_h);
    return atm_transmittance(r, mu_s) * vis;
}

fn atm_multiscatter(r: f32, mu_s: f32) -> vec3<f32> {
    let u = atm_unit_to_tex(saturate(mu_s * 0.5 + 0.5), ATM_MS_SIZE);
    let v = atm_unit_to_tex(saturate((r - atmo.planet.x) / (atmo.planet.y - atmo.planet.x)), ATM_MS_SIZE);
    return textureSampleLevel(t_atm_multiscatter, s_atm_clamp, vec2<f32>(u, v), 0.0).rgb;
}

@compute @workgroup_size(8, 8, 1)
fn cs_transmittance(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_transmittance);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let rm = atm_trans_params(uv);
    let r = rm.x;
    let mu = rm.y;
    let ro = vec3<f32>(0.0, r, 0.0);
    let rd = vec3<f32>(sqrt(max(1.0 - mu * mu, 0.0)), mu, 0.0);
    let t_top = max(atm_ray_sphere(ro, rd, atmo.planet.y).y, 0.0);
    let n = 48;
    let dt = t_top / f32(n);
    var tau = vec3<f32>(0.0);
    for (var i = 0; i < n; i++) {
        let p = ro + rd * ((f32(i) + 0.5) * dt);
        tau += atm_medium(length(p) - atmo.planet.x).ext * dt;
    }
    textureStore(out_transmittance, vec2<i32>(id.xy), vec4<f32>(exp(-tau), 1.0));
}

/// Integra um raio para a LUT de multi-espalhamento: (luminância de 2ª ordem, f_ms).
fn atm_ms_ray(ro: vec3<f32>, rd: vec3<f32>, sun: vec3<f32>) -> array<vec3<f32>, 2> {
    var acc: array<vec3<f32>, 2>;
    acc[0] = vec3<f32>(0.0);
    acc[1] = vec3<f32>(0.0);
    let top = atm_ray_sphere(ro, rd, atmo.planet.y);
    if (top.y <= 0.0) {
        return acc;
    }
    var t_max = top.y;
    let gnd = atm_ray_sphere(ro, rd, atmo.planet.x);
    let hit = gnd.x > 0.0;
    if (hit) {
        t_max = gnd.x;
    }
    let n = 20;
    let dt = t_max / f32(n);
    var thr = vec3<f32>(1.0);
    var L = vec3<f32>(0.0);
    var fms = vec3<f32>(0.0);
    let iso = 1.0 / (4.0 * PI);
    for (var i = 0; i < n; i++) {
        let p = ro + rd * ((f32(i) + 0.3) * dt);
        let r = length(p);
        let med = atm_medium(r - atmo.planet.x);
        let ext = max(med.ext, vec3<f32>(1e-7));
        let tr = exp(-ext * dt);
        let scat = med.scat_r + vec3<f32>(med.scat_m);
        let ts = atm_sun_transmittance(r, dot(p, sun) / r);
        let S = scat * ts * iso;
        L += thr * (S - S * tr) / ext;
        fms += thr * (scat - scat * tr) / ext;
        thr *= tr;
    }
    if (hit) {
        let p = ro + rd * t_max;
        let up = normalize(p);
        let mu_s = dot(up, sun);
        L += thr * atm_transmittance(atmo.planet.x, mu_s) * saturate(mu_s) * ATM_GROUND_ALBEDO * INV_PI;
    }
    acc[0] = L;
    acc[1] = fms;
    return acc;
}

@compute @workgroup_size(8, 8, 1)
fn cs_multiscatter(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_multiscatter);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let mu_s = atm_tex_to_unit(uv.x, ATM_MS_SIZE) * 2.0 - 1.0;
    let h = mix(0.01, atmo.planet.y - atmo.planet.x - 0.01, saturate(atm_tex_to_unit(uv.y, ATM_MS_SIZE)));
    let ro = vec3<f32>(0.0, atmo.planet.x + h, 0.0);
    let sun = vec3<f32>(0.0, mu_s, sqrt(max(1.0 - mu_s * mu_s, 0.0)));
    var L = vec3<f32>(0.0);
    var fms = vec3<f32>(0.0);
    // 64 direções uniformes na esfera
    for (var j = 0; j < 8; j++) {
        for (var i = 0; i < 8; i++) {
            let theta = TAU * (f32(i) + 0.5) / 8.0;
            let phi = acos(1.0 - 2.0 * (f32(j) + 0.5) / 8.0);
            let rd = vec3<f32>(cos(theta) * sin(phi), cos(phi), sin(theta) * sin(phi));
            let r = atm_ms_ray(ro, rd, sun);
            L += r[0];
            fms += r[1];
        }
    }
    L /= 64.0;
    fms /= 64.0;
    let psi = L / max(vec3<f32>(1.0) - fms, vec3<f32>(1e-3));
    textureStore(out_multiscatter, vec2<i32>(id.xy), vec4<f32>(psi, 1.0));
}

// ---- céu --------------------------------------------------------------------------------

fn atm_camera_km() -> vec3<f32> {
    return vec3<f32>(0.0, atmo.planet.x + atmo.planet.z, 0.0);
}

struct AtmSky {
    radiance: vec3<f32>,
    transmittance: vec3<f32>,
};

/// Raymarch da atmosfera na direção `rd` com `steps` amostras (distribuição quadrática, mais
/// densa perto da câmera). Radiância já multiplicada pela iluminância do sol.
fn atm_sky(rd: vec3<f32>, steps: u32) -> AtmSky {
    var res: AtmSky;
    res.radiance = vec3<f32>(0.0);
    res.transmittance = vec3<f32>(1.0);
    let ro = atm_camera_km();
    let rg = atmo.planet.x;
    let top = atm_ray_sphere(ro, rd, atmo.planet.y);
    if (top.y <= 0.0) {
        return res;
    }
    var t_max = top.y;
    let gnd = atm_ray_sphere(ro, rd, rg);
    let hit = gnd.x > 0.0;
    if (hit) {
        t_max = gnd.x;
    }
    let sun = sun_dir();
    let cos_t = dot(rd, sun);
    let ph_r = atm_phase_rayleigh(cos_t);
    let ph_m = atm_phase_mie(cos_t, atmo.mie.w);
    let n = max(steps, 1u);
    let inv_n = 1.0 / f32(n);
    var L = vec3<f32>(0.0);
    var T = vec3<f32>(1.0);
    var t_prev = 0.0;
    for (var i = 0u; i < n; i++) {
        let x = (f32(i) + 1.0) * inv_n;
        let t_next = t_max * x * x;
        let dt = t_next - t_prev;
        let t = t_prev + dt * 0.3;
        t_prev = t_next;
        let p = ro + rd * t;
        let r = length(p);
        let med = atm_medium(r - rg);
        let mu_s = dot(p, sun) / r;
        let ts = atm_sun_transmittance(r, mu_s);
        let ms = atm_multiscatter(r, mu_s);
        let scat = med.scat_r + vec3<f32>(med.scat_m);
        let S = (med.scat_r * ph_r + vec3<f32>(med.scat_m * ph_m)) * ts + scat * ms;
        let ext = max(med.ext, vec3<f32>(1e-7));
        let tr = exp(-ext * dt);
        L += T * (S - S * tr) / ext;
        T *= tr;
    }
    if (hit) {
        let p = ro + rd * t_max;
        let mu_s = dot(normalize(p), sun);
        L += T * atm_transmittance(rg, mu_s) * saturate(mu_s) * ATM_GROUND_ALBEDO * INV_PI;
        T = vec3<f32>(0.0);
    }
    res.radiance = L * atmo.planet.w * atmo.sun.z;
    res.transmittance = T;
    return res;
}

/// Disco solar com escurecimento de borda, atenuado pela atmosfera na direção do olhar.
fn atm_sun_disk(rd: vec3<f32>) -> vec3<f32> {
    let sun = sun_dir();
    let cos_t = dot(rd, sun);
    let cos_r = atmo.sun.x;
    if (cos_t < cos_r) {
        return vec3<f32>(0.0);
    }
    let x = saturate((1.0 - cos_t) / max(1.0 - cos_r, 1e-7));   // (raio relativo)²
    let mu = sqrt(1.0 - x);
    let limb = 1.0 - 0.6 * (1.0 - mu) - 0.15 * (1.0 - mu * mu);
    let edge = smoothstep(1.0, 0.8, x);
    let ro = atm_camera_km();
    let tr = atm_sun_transmittance(length(ro), rd.y);
    return tr * atmo.planet.w * atmo.sun.y * limb * edge;
}

/// Estrelas (só à noite): pontos por hash de célula na esfera, com cintilação.
fn atm_stars(rd: vec3<f32>) -> vec3<f32> {
    let night = atmo.sun.w;
    if (night <= 0.001 || rd.y <= 0.0) {
        return vec3<f32>(0.0);
    }
    let q = rd * 260.0;
    let cell = floor(q);
    let h = hash13(cell + vec3<f32>(7.0, 0.0, 0.0));
    if (h < 0.975) {
        return vec3<f32>(0.0);
    }
    let jit = hash33(cell) * 0.6 + 0.2;
    let d = length(q - (cell + jit));
    let mag = pow(hash13(cell + vec3<f32>(3.1, 1.0, 0.0)), 8.0);
    let tw = 0.7 + 0.3 * sin(globals.time * (1.5 + 5.0 * h) + h * 211.0);
    let tint = mix(vec3<f32>(0.70, 0.82, 1.0), vec3<f32>(1.0, 0.86, 0.70), hash13(cell + vec3<f32>(11.0, 5.0, 2.0)));
    let glow = smoothstep(0.32, 0.0, d);
    // brilho difuso do céu noturno (airglow) + estrela
    return tint * (0.06 + 1.6 * mag) * glow * tw * night * smoothstep(0.0, 0.12, rd.y);
}

fn atm_night_glow(rd: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(0.006, 0.011, 0.024) * atmo.sun.w * (0.6 + 0.4 * saturate(1.0 - rd.y));
}

/// Céu completo numa direção: atmosfera + estrelas + disco (opcional) + nuvens + névoa do
/// horizonte (a mesma névoa analítica dos outros módulos, numa distância fixa, para casar a
/// borda do terreno com o céu). rgb = radiância, a = transmitância (nuvens × névoa) para o sol.
fn atm_sky_full(cam: vec3<f32>, rd: vec3<f32>, steps: u32, csteps: u32, lsteps: u32, jitter: f32,
                with_disk: bool, detail: bool) -> vec4<f32> {
    let sky = atm_sky(rd, steps);
    var bg = sky.radiance + (atm_stars(rd) + atm_night_glow(rd)) * sky.transmittance;
    var col = bg;
    if (with_disk) {
        col += atm_sun_disk(rd);
    }
    var occl = 1.0;
    if (atm_has(ATM_CLOUDS) && rd.y > -0.03) {
        let cl = cl_march(cam, rd, csteps, lsteps, jitter, detail);
        let with_clouds = col * cl.color.a + cl.color.rgb;
        // perspectiva aérea: nuvens distantes se dissolvem no céu
        col = mix(bg, with_clouds, cl.fade);
        occl = mix(1.0, cl.color.a, cl.fade);
    }
    let f = fog_at(cam + rd * atmo.fog2.w);
    col = mix(f.rgb, col, f.a);
    return vec4<f32>(col, occl * f.a);
}

// ---- entry points do draw_sky -----------------------------------------------------------

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    return fullscreen_vertex(vid, 0.0);
}

@fragment
fn fs_sky(in: FullscreenOut) -> @location(0) vec4<f32> {
    let uv = screen_uv(in.pos);
    let rd = view_ray(uv);
    let refl = view.view_kind == VIEW_KIND_WATER_REFL || view.view_kind == VIEW_KIND_MIRROR_REFL;
    let full = view.view_kind == VIEW_KIND_MAIN || (refl && atm_has(ATM_SKY_REFL));
    if (!full) {
        // cubo dinâmico e reflexos baratos: sky_cube (já tem nuvens e névoa) + disco solar
        let s = textureSampleLevel(t_sky_cube, s_linear_clamp, cube_dir(rd), 0.0);
        return vec4<f32>(s.rgb + atm_sun_disk(rd) * s.a, 1.0);
    }
    if (!refl) {
        // Main: atmosfera por pixel + nuvens do mapa temporal (cs_cloud_map, já calculado no compute)
        let sky = atm_sky(rd, atmo.counts.x);
        var col = sky.radiance + (atm_stars(rd) + atm_night_glow(rd)) * sky.transmittance + atm_sun_disk(rd);
        if (atm_has(ATM_CLOUDS)) {
            let c = textureSampleLevel(t_cl_map, s_linear_clamp, uv, 0.0);
            col = col * c.a + c.rgb;
        }
        let f = fog_at(view.camera_pos.xyz + rd * atmo.fog2.w);
        return vec4<f32>(mix(f.rgb, col, f.a), 1.0);
    }
    // reflexos planares: raymarch direto (metade dos passos de atmosfera, nuvens com todos os passos)
    let steps = max(atmo.counts.x / 2u, 4u);
    let csteps = atmo.counts.y;
    let lsteps = max(atmo.counts.z / 2u, 2u);
    let jitter = blue_noise(vec2<u32>(in.pos.xy)).r;
    var cam = view.camera_pos.xyz;
    cam.y = max(cam.y, 0.0);
    let c = atm_sky_full(cam, rd, steps, csteps, lsteps, jitter, true, atm_has(ATM_CLOUD_DETAIL));
    return vec4<f32>(c.rgb, 1.0);
}

// ---- sky_cube (ambiente/fallback de todos os módulos) -------------------------------------

@compute @workgroup_size(8, 8, 1)
fn cs_sky_cube(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_sky_cube);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let rd = cube_texel_dir(id.z, uv);
    var cam = view.camera_pos.xyz;
    cam.y = max(cam.y, 0.0);
    let jitter = hash13(vec3<f32>(vec2<f32>(id.xy), f32(id.z)));
    let csteps = max(atmo.counts.y / 2u, 8u);
    let lsteps = max(atmo.counts.z / 2u, 2u);
    let c = atm_sky_full(cam, rd, atmo.counts.x, csteps, lsteps, jitter, false, false);
    textureStore(out_sky_cube, vec2<i32>(id.xy), i32(id.z), c);
}
