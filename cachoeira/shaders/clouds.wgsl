// =====================================================================================
// Nuvens volumétricas (dono: atmosphere). Camada entre atmo.clouds.x e .y (m acima do lago),
// curvatura do planeta por aproximação parabólica (altitude = y + r²/2R). Densidade: mapa de
// clima 2D (cobertura/tipo) × ruído Perlin-Worley 3D (forma, `cloud_noise_res`³) erodido por
// Worley 3D de detalhe. Luz: marcha até o sol (`cloud_light_steps`) com espalhamento múltiplo
// aproximado (3 oitavas, Wrenninge), powder e fase HG de dois lóbulos (silver lining).
// Também: geração das texturas de ruído (compute, uma vez) e o mapa de sombra das nuvens.
// =====================================================================================

const CL_EARTH_R: f32 = 6360000.0;
const CL_BASE_TILE: f32 = 8000.0;      // m por repetição do ruído de forma (horizontal)
const CL_BASE_TILE_Y: f32 = 3500.0;    // idem na vertical
const CL_DETAIL_TILE: f32 = 1200.0;
const CL_WEATHER_TILE: f32 = 20000.0;
const CL_LIGHT_LEN: f32 = 1800.0;      // alcance da marcha de luz (m)
const CL_BRIGHT: f32 = 2.2;
const CL_SHADOW_THICK: f32 = 700.0;     // espessura óptica equivalente (m) da sombra

@group(3) @binding(3) var out_cl_base: texture_storage_3d<rgba8unorm, write>;
@group(3) @binding(4) var out_cl_detail: texture_storage_3d<rgba8unorm, write>;
@group(3) @binding(5) var out_cl_weather: texture_storage_2d<rgba8unorm, write>;
@group(3) @binding(6) var out_cl_shadow: texture_storage_2d<rgba8unorm, write>;
@group(3) @binding(7) var out_cl_map: texture_storage_2d<rgba16float, write>;
@group(3) @binding(8) var t_cl_hist: texture_2d<f32>;
@group(3) @binding(9) var t_cl_map: texture_2d<f32>;

const CL_TEMPORAL_ALPHA: f32 = 0.12;   // peso do quadro novo na acumulação temporal

// ---- ruídos periódicos (texturas que repetem sem costura) --------------------------------

fn cl_hash3i(p: vec3<i32>) -> vec3<f32> {
    return vec3<f32>(pcg3d(bitcast<vec3<u32>>(p))) * U32_TO_UNIT;
}

fn cl_wrap3(i: vec3<i32>, period: i32) -> vec3<i32> {
    let pv = vec3<i32>(period);
    return ((i % pv) + pv) % pv;
}

/// Worley F1 periódico (p em células).
fn cl_worley(p: vec3<f32>, period: i32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    var d = 1e9;
    for (var z = -1; z <= 1; z++) {
        for (var y = -1; y <= 1; y++) {
            for (var x = -1; x <= 1; x++) {
                let o = vec3<i32>(x, y, z);
                let h = cl_hash3i(cl_wrap3(i + o, period));
                let r = vec3<f32>(o) + h - f;
                d = min(d, dot(r, r));
            }
        }
    }
    return sqrt(d);
}

/// fBm de Worley invertido (bolhas) em [0,1], 3 oitavas a partir de `freq` células por tile.
fn cl_worley_fbm(uvw: vec3<f32>, freq: i32) -> f32 {
    let a = 1.0 - saturate(cl_worley(uvw * f32(freq), freq));
    let b = 1.0 - saturate(cl_worley(uvw * f32(freq * 2), freq * 2));
    let c = 1.0 - saturate(cl_worley(uvw * f32(freq * 4), freq * 4));
    return a * 0.625 + b * 0.25 + c * 0.125;
}

fn cl_grad(i: vec3<i32>, period: i32) -> vec3<f32> {
    let h = cl_hash3i(cl_wrap3(i, period) + vec3<i32>(1013, 3011, 7019));
    return normalize(h * 2.0 - 1.0 + vec3<f32>(1e-4));
}

/// Perlin 3D periódico em ~[-1,1].
fn cl_perlin(p: vec3<f32>, period: i32) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = quintic3(f);
    let n000 = dot(cl_grad(i, period), f);
    let n100 = dot(cl_grad(i + vec3<i32>(1, 0, 0), period), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(cl_grad(i + vec3<i32>(0, 1, 0), period), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(cl_grad(i + vec3<i32>(1, 1, 0), period), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(cl_grad(i + vec3<i32>(0, 0, 1), period), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(cl_grad(i + vec3<i32>(1, 0, 1), period), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(cl_grad(i + vec3<i32>(0, 1, 1), period), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(cl_grad(i + vec3<i32>(1, 1, 1), period), f - vec3<f32>(1.0, 1.0, 1.0));
    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z) * 1.1547;
}

fn cl_perlin_fbm(uvw: vec3<f32>, freq: i32, octaves: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var fq = freq;
    for (var o = 0; o < octaves; o++) {
        sum += amp * cl_perlin(uvw * f32(fq), fq);
        norm += amp;
        amp *= 0.5;
        fq *= 2;
    }
    return sum / max(norm, 1e-4);
}

@compute @workgroup_size(4, 4, 4)
fn cs_cloud_base(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_cl_base);
    if (id.x >= size.x || id.y >= size.y || id.z >= size.z) {
        return;
    }
    let uvw = (vec3<f32>(id) + 0.5) / vec3<f32>(size);
    let pf = saturate(cl_perlin_fbm(uvw, 4, 5) * 0.65 + 0.5);
    let w0 = cl_worley_fbm(uvw, 4);
    // Perlin-Worley: Perlin "inflado" pelas bolhas de Worley
    let pw = saturate(remap(pf, 0.0, 1.0, w0, 1.0));
    let g = cl_worley_fbm(uvw, 6);
    let b = cl_worley_fbm(uvw, 12);
    let a = cl_worley_fbm(uvw, 24);
    textureStore(out_cl_base, vec3<i32>(id), vec4<f32>(pw, g, b, a));
}

@compute @workgroup_size(4, 4, 4)
fn cs_cloud_detail(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_cl_detail);
    if (id.x >= size.x || id.y >= size.y || id.z >= size.z) {
        return;
    }
    let uvw = (vec3<f32>(id) + 0.5) / vec3<f32>(size);
    let r = cl_worley_fbm(uvw, 2);
    let g = cl_worley_fbm(uvw, 4);
    let b = cl_worley_fbm(uvw, 8);
    let a = saturate(cl_perlin_fbm(uvw, 3, 4) * 0.7 + 0.5);
    textureStore(out_cl_detail, vec3<i32>(id), vec4<f32>(r, g, b, a));
}

@compute @workgroup_size(8, 8, 1)
fn cs_cloud_weather(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_cl_weather);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let big = cl_perlin_fbm(vec3<f32>(uv, 0.21), 4, 5) * 0.5 + 0.5;
    let cells = cl_worley_fbm(vec3<f32>(uv, 0.5), 5);
    let coverage = saturate(big * 0.75 + cells * 0.6 - 0.18);
    let kind = saturate(cl_perlin_fbm(vec3<f32>(uv, 0.73), 3, 3) * 0.9 + 0.5);
    let wet = saturate(cl_perlin_fbm(vec3<f32>(uv, 0.37), 6, 3) * 0.8 + 0.5);
    textureStore(out_cl_weather, vec2<i32>(id.xy), vec4<f32>(coverage, kind, wet, 1.0));
}

// ---- densidade --------------------------------------------------------------------------

fn cl_altitude(p: vec3<f32>) -> f32 {
    return p.y + dot(p.xz, p.xz) / (2.0 * CL_EARTH_R);
}

fn cl_wind3() -> vec3<f32> {
    return vec3<f32>(atmo.clouds2.x, 0.0, atmo.clouds2.y);
}

/// Forma (sem detalhe), 0..1. Barata: 1 amostra do clima + 1 amostra 3D.
fn cl_density_base(p: vec3<f32>) -> f32 {
    let alt = cl_altitude(p);
    let hf = (alt - atmo.clouds.x) / (atmo.clouds.y - atmo.clouds.x);
    if (hf <= 0.0 || hf >= 1.0) {
        return 0.0;
    }
    let wpos = p + cl_wind3();
    let w = textureSampleLevel(t_cl_weather, s_atm_repeat, wpos.xz / CL_WEATHER_TILE, 0.0);
    let cov = saturate((w.r - 0.5) * 1.6 + atmo.clouds.z);
    if (cov <= 0.0) {
        return 0.0;
    }
    // perfil vertical: base achatada, topo arredondado; o tipo (w.g) decide a altura das torres
    let top = mix(0.35, 1.0, w.g);
    let prof = saturate(remap(hf, 0.0, 0.08, 0.0, 1.0)) * saturate(remap(hf, top * 0.55, top, 1.0, 0.0));
    if (prof <= 0.0) {
        return 0.0;
    }
    let uvw = vec3<f32>(wpos.x / CL_BASE_TILE, alt / CL_BASE_TILE_Y, wpos.z / CL_BASE_TILE);
    let n = textureSampleLevel(t_cl_base, s_atm_repeat, uvw, 0.0);
    let low = n.g * 0.625 + n.b * 0.25 + n.a * 0.125;
    var base = saturate(remap(n.r, low - 1.0, 1.0, 0.0, 1.0)) * prof;
    base = saturate(remap(base, 1.0 - cov, 1.0, 0.0, 1.0)) * cov;
    return base * (0.75 + 0.5 * w.b);
}

/// Erosão de detalhe (Worley alto) aplicada a uma densidade base > 0.
fn cl_density_detail(p: vec3<f32>, base: f32) -> f32 {
    let alt = cl_altitude(p);
    let hf = saturate((alt - atmo.clouds.x) / (atmo.clouds.y - atmo.clouds.x));
    let d = textureSampleLevel(t_cl_detail, s_atm_repeat, (p + cl_wind3() * 1.6 + vec3<f32>(0.0, -globals.time * 3.0, 0.0)) / CL_DETAIL_TILE, 0.0);
    let hfn = d.r * 0.625 + d.g * 0.25 + d.b * 0.125;
    // fiapos na base, bolhas no topo
    let m = mix(hfn, 1.0 - hfn, saturate(hf * 6.0));
    return saturate(remap(base, m * atmo.clouds2.z, 1.0, 0.0, 1.0));
}

fn cl_density(p: vec3<f32>, detail: bool) -> f32 {
    let b = cl_density_base(p);
    if (b <= 0.0 || !detail) {
        return b;
    }
    return cl_density_detail(p, b);
}

/// Densidade sem a leitura de detalhe, mas com a erosão média aplicada quando o detalhe está
/// ligado (a parte fina da forma some, como nas nuvens visíveis). Para luz distante e sombra.
fn cl_density_cheap(p: vec3<f32>, detail: bool) -> f32 {
    let b = cl_density_base(p);
    if (b <= 0.0 || !detail) {
        return b;
    }
    return saturate(remap(b, 0.45 * atmo.clouds2.z, 1.0, 0.0, 1.0));
}

// ---- interseção com a camada --------------------------------------------------------------

/// Raízes de altitude(t) = h (a > 0: convexa). xy = intervalo onde altitude <= h, z = 1 se existe.
fn cl_roots(ro: vec3<f32>, rd: vec3<f32>, h: f32) -> vec3<f32> {
    let a = max(dot(rd.xz, rd.xz) / (2.0 * CL_EARTH_R), 1e-12);
    let b = rd.y + dot(ro.xz, rd.xz) / CL_EARTH_R;
    let c = cl_altitude(ro) - h;
    let disc = b * b - 4.0 * a * c;
    if (disc < 0.0) {
        return vec3<f32>(0.0);
    }
    let s = sqrt(disc);
    var q = -0.5 * (b + select(-s, s, b >= 0.0));
    if (abs(q) < 1e-20) {
        q = -1e-20;
    }
    let t0 = q / a;
    let t1 = c / q;
    return vec3<f32>(min(t0, t1), max(t0, t1), 1.0);
}

/// Primeiro trecho do raio dentro da camada [base, topo], limitado a `max_dist`. y <= x = vazio.
fn cl_segment(ro: vec3<f32>, rd: vec3<f32>, max_dist: f32) -> vec2<f32> {
    let top = cl_roots(ro, rd, atmo.clouds.y);
    if (top.z < 0.5) {
        return vec2<f32>(1.0, 0.0);
    }
    var s = max(top.x, 0.0);
    var e = min(top.y, max_dist);
    if (e <= s) {
        return vec2<f32>(1.0, 0.0);
    }
    let bot = cl_roots(ro, rd, atmo.clouds.x);
    if (bot.z > 0.5) {
        // abaixo da base (bot.x, bot.y) fica de fora
        if (s < bot.x) {
            e = min(e, bot.x);
        } else {
            s = max(s, bot.y);
        }
    }
    return vec2<f32>(s, e);
}

// ---- iluminação -------------------------------------------------------------------------

/// Fase de dois lóbulos (frente forte = silver lining, um pouco de retroespalhamento).
fn cl_phase(c: f32, k: f32) -> f32 {
    return mix(atm_hg(c, -0.2 * k), atm_hg(c, 0.82 * k), 0.72);
}

/// Profundidade óptica (sem o coeficiente) de p até o sol, passos crescendo com a distância.
fn cl_light_od(p: vec3<f32>, sun: vec3<f32>, n: u32, detail: bool) -> f32 {
    var od = 0.0;
    var t_prev = 0.0;
    let nf = f32(max(n, 1u));
    for (var k = 0u; k < n; k++) {
        let x = (f32(k) + 1.0) / nf;
        let t_next = CL_LIGHT_LEN * x * x;
        let q = p + sun * (0.5 * (t_prev + t_next));
        var d = 0.0;
        if (k < 2u) {
            d = cl_density(q, detail);
        } else {
            d = cl_density_cheap(q, detail);
        }
        od += d * (t_next - t_prev);
        t_prev = t_next;
    }
    return od;
}

struct ClOut {
    color: vec4<f32>,   // rgb luz espalhada, a transmitância
    fade: f32,          // 1 = nuvem perto, 0 = dissolvida no céu (distância)
};

/// Raymarch das nuvens com `steps` amostras ao longo do trecho dentro da camada.
fn cl_march(ro: vec3<f32>, rd: vec3<f32>, steps: u32, light_steps: u32, jitter: f32, detail: bool) -> ClOut {
    var res: ClOut;
    res.color = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    res.fade = 0.0;
    let max_dist = atmo.clouds2.w;
    let seg = cl_segment(ro, rd, max_dist);
    if (seg.y <= seg.x) {
        return res;
    }
    let sun = sun_dir();
    let n = max(steps, 1u);
    let dt = (seg.y - seg.x) / f32(n);
    let cos_t = dot(rd, sun);
    // luz do sol na altura das nuvens (a atmosfera avermelha: nuvens rosadas depois do pôr do sol)
    let mid_km = 0.0005 * (atmo.clouds.x + atmo.clouds.y);
    let sun_l = atm_sun_transmittance(atmo.planet.x + mid_km, sun.y) * atmo.planet.w * CL_BRIGHT;
    let ph0 = cl_phase(cos_t, 1.0);
    let ph1 = cl_phase(cos_t, 0.5);
    let ph2 = cl_phase(cos_t, 0.25);
    let sigma = atmo.clouds.w;
    let back = 0.5 - 0.5 * cos_t;
    var T = 1.0;
    var L = vec3<f32>(0.0);
    var wsum = 0.0;
    var tsum = 0.0;
    var t = seg.x + dt * jitter;
    for (var i = 0u; i < n; i++) {
        let p = ro + rd * t;
        var dens = cl_density_base(p);
        if (dens > 0.0) {
            if (detail) {
                dens = cl_density_detail(p, dens);
            }
            if (dens > 0.0) {
                let hf = saturate((cl_altitude(p) - atmo.clouds.x) / (atmo.clouds.y - atmo.clouds.x));
                let od = cl_light_od(p, sun, light_steps, detail) * sigma;
                let se = dens * sigma;
                // espalhamento múltiplo aproximado: oitavas com menos extinção e fase mais isotrópica
                let lum = exp(-od) * ph0 + 0.7 * exp(-od * 0.25) * ph1 + 0.6 * exp(-od * 0.04) * ph2;
                // powder: bordas finas escurecem quando vistas de costas para o sol
                let powder = mix(1.0, 1.0 - exp(-se * 150.0), back * 0.6);
                let amb = mix(atmo.amb_bottom.rgb, atmo.amb_top.rgb, hf);
                let S = se * (sun_l * lum * powder + amb);
                let tr = exp(-se * dt);
                let a = T * (1.0 - tr);
                L += T * (S - S * tr) / max(se, 1e-7);
                wsum += a;
                tsum += a * t;
                T *= tr;
                if (T < 0.01) {
                    break;
                }
            }
        }
        t += dt;
    }
    let t_avg = select(seg.x, tsum / max(wsum, 1e-6), wsum > 1e-4);
    res.color = vec4<f32>(L, T);
    res.fade = exp(-t_avg / 32000.0) * (1.0 - smoothstep(max_dist * 0.55, max_dist, t_avg));
    return res;
}

// ---- sombra das nuvens (mapa 2D visto de cima, ao longo do sol) ---------------------------

@compute @workgroup_size(8, 8, 1)
fn cs_cloud_shadow(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_cl_shadow);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let xz = atmo.cloud_shadow.xy + (uv - 0.5) * atmo.cloud_shadow.z;
    let sun = sun_dir();
    var T = 1.0;
    if (sun.y > 0.03) {
        // fatias horizontais do corpo das nuvens ao longo do sol (custo ∝ passos de luz): a sombra
        // tem a forma das nuvens vistas de baixo, em vez de integrar o caminho inclinado inteiro
        // (que com sol baixo sempre cruza alguma nuvem e escurece o vale todo)
        let p0 = vec3<f32>(xz.x, 0.0, xz.y);
        let n = max(atmo.counts.z, 3u);
        var od = 0.0;
        for (var i = 0u; i < n; i++) {
            let hf = mix(0.12, 0.5, (f32(i) + 0.5) / f32(n));
            let alt = mix(atmo.clouds.x, atmo.clouds.y, hf);
            od += cl_density_cheap(p0 + sun * (alt / sun.y), atm_has(ATM_CLOUD_DETAIL));
        }
        T = exp(-od / f32(n) * atmo.clouds.w * CL_SHADOW_THICK);
    }
    textureStore(out_cl_shadow, vec2<i32>(id.xy), vec4<f32>(T, T, T, 1.0));
}

// ---- mapa de nuvens da Main (compute, meia resolução opcional, acumulação temporal) ---------

/// Para cada pixel do mapa: nuvens na direção do pixel da câmera principal, guardadas como
/// rgb = luz × fade, a = 1 − fade·(1 − T) (composição: céu·a + rgb). Jitter animado por quadro e
/// histórico reprojetado pela direção (nuvens estão a km: a translação da câmera é desprezível),
/// então o ruído do raymarch some em ~10 quadros sem custo extra por quadro.
@compute @workgroup_size(8, 8, 1)
fn cs_cloud_map(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(out_cl_map);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let rd = view_ray(uv);
    var cam = view.camera_pos.xyz;
    cam.y = max(cam.y, 0.0);
    var res = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    if (rd.y > -0.03) {
        let jitter = blue_noise_animated(id.xy).r;
        let cl = cl_march(cam, rd, atmo.counts.y, atmo.counts.z, jitter, atm_has(ATM_CLOUD_DETAIL));
        res = vec4<f32>(cl.color.rgb * cl.fade, 1.0 - cl.fade * (1.0 - cl.color.a));
    }
    if (atmo.flags.z != 0u) {
        let pc = view.prev_view_proj * vec4<f32>(view.camera_pos.xyz + rd * 10000.0, 1.0);
        if (pc.w > 0.0) {
            let ndc = pc.xy / pc.w;
            let puv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (all(puv >= vec2<f32>(0.0)) && all(puv <= vec2<f32>(1.0))) {
                let h = textureSampleLevel(t_cl_hist, s_linear_clamp, puv, 0.0);
                // média progressiva logo depois de um reset, depois média exponencial
                let alpha = max(1.0 / f32(atmo.flags.w + 1u), CL_TEMPORAL_ALPHA);
                res = mix(h, res, alpha);
            }
        }
    }
    textureStore(out_cl_map, vec2<i32>(id.xy), res);
}
