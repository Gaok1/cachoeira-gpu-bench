// =====================================================================================
// mirror.wgsl (dono: mirror)
// Monólito: face espelhada lendo t_mirror_refl com reflection_uv (sujeira na borda, fresnel
// sutil), moldura metálica escovada com chanfros, plinto de granito em dois degraus.
// Esferas: env_cube com paralaxe corrigida + GGX por amostragem de importância filtrada,
// inter-reflexos por ray tracing analítico entre esferas, vidro escurecido com dispersão.
// Decal de oclusão de contato no passe transparente (lê t_scene_depth).
// =====================================================================================

const MAT_FRAME: u32 = 0u;
const MAT_FACE: u32 = 1u;
const MAT_STONE: u32 = 2u;
const NO_HIT: u32 = 0xffffffffu;
// manter em sincronia com mirror.rs
const FRAME_BORDER: f32 = 0.36;
const FRAME_LIP: f32 = 0.085;
const AO_REACH: f32 = 3.0;
const ENV_PROXY_RADIUS: f32 = 160.0;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) mat: u32,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) @interpolate(flat) mat: u32,
};

struct SphereInst {
    center_radius: vec4<f32>,
    f0_kind: vec4<f32>,     // rgb: F0 (metal) ou absorção por metro (vidro); w: 0 metal, 1 vidro
    params: vec4<f32>,      // x rugosidade, y IOR, z dispersão, w livre
};

struct MirrorParams {
    face_center: vec4<f32>,   // xyz centro da face espelhada, w largura
    right: vec4<f32>,         // xyz eixo horizontal da face, w altura
    up: vec4<f32>,            // xyz eixo vertical, w espessura da laje
    normal: vec4<f32>,        // xyz normal da face, w altura do chão sob o monólito
    plinth: vec4<f32>,        // xyz centro do topo do plinto, w altura do topo acima do chão
    plinth_ext: vec4<f32>,    // x/y meias-extensões do degrau de baixo (normal/right), z/w do bloco de cima
    decal_c: vec4<f32>,       // AABB do decal de oclusão do plinto: centro
    decal_h: vec4<f32>,       // meias-extensões
    cube: vec4<f32>,          // xyz centro do env_cube, w chão das esferas (proxy de paralaxe)
    counts: vec4<u32>,        // x esferas, y rebatidas, z amostras do env, w oitavas de detalhe
    misc: vec4<f32>,          // x sujeira, y resolução do env_cube, z tempo, w força da oclusão de contato
};

@group(2) @binding(0) var<storage, read> spheres: array<SphereInst>;
@group(2) @binding(1) var<uniform> mp: MirrorParams;

fn detail_octaves() -> i32 {
    return i32(mp.counts.w);
}

// =====================================================================================
// Monólito
// =====================================================================================

@vertex
fn vs_mono(v: VIn) -> VOut {
    var o: VOut;
    o.clip = view.view_proj * vec4<f32>(v.pos, 1.0);
    o.world = v.pos;
    o.normal = v.normal;
    o.mat = v.mat;
    return o;
}

@vertex
fn vs_mono_shadow(v: VIn) -> @builtin(position) vec4<f32> {
    return view.view_proj * vec4<f32>(v.pos, 1.0);
}

/// Coordenadas locais do monólito: x ao longo de right, y ao longo de up, z à frente da face.
fn mono_local(p: vec3<f32>) -> vec3<f32> {
    let d = p - mp.face_center.xyz;
    return vec3<f32>(dot(d, mp.right.xyz), dot(d, mp.up.xyz), dot(d, mp.normal.xyz));
}

/// Máscara de sujeira da face (0 limpo .. 1 sujo): borda irregular, escorridos do topo,
/// poeira na base e marcas de mão.
fn face_dirt(l: vec2<f32>) -> f32 {
    let oct = detail_octaves();
    let hw = mp.face_center.w * 0.5;
    let hh = mp.right.w * 0.5;
    let e = min(hw - abs(l.x), hh - abs(l.y));
    let n1 = fbm2(l * 1.3 + vec2<f32>(11.3, 4.1), oct) * 0.5 + 0.5;
    let edge = 1.0 - smoothstep(0.02, 0.3 + 0.6 * n1, e);
    let n2 = fbm2(vec2<f32>(l.x * 6.0, l.y * 0.22 + 3.0), max(oct - 1, 0)) * 0.5 + 0.5;
    let drip = smoothstep(0.58, 0.82, n2) * smoothstep(-0.3 * hh, hh, l.y) * 0.45;
    let above_base = l.y + hh;
    let base = (1.0 - smoothstep(0.0, 1.2, above_base)) * (0.35 + 0.65 * n1);
    let w = worley2(vec2<f32>(l.x, above_base) * 2.6 + vec2<f32>(5.0, 1.0));
    let hands = (1.0 - smoothstep(0.1, 0.32, w.x))
        * (1.0 - smoothstep(0.5, 1.6, abs(above_base - 0.9)))
        * (1.0 - smoothstep(1.2, 2.6, abs(l.x))) * 0.35;
    return saturate((edge * 0.9 + drip + base * 0.55 + hands) * mp.misc.x);
}

fn shade_face(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, frag: vec4<f32>) -> vec3<f32> {
    let l = mono_local(p);
    let dirt = face_dirt(l.xy);
    // vidro prateado (~92%, leve tom verde-azulado) + fresnel da lâmina de vidro da frente
    let ndv = saturate(dot(n, v));
    let fres = 0.04 + 0.96 * pow(1.0 - ndv, 5.0);
    let tint = vec3<f32>(0.905, 0.935, 0.93);
    let refl_k = mix(tint, vec3<f32>(1.0), fres) * (1.0 - dirt * 0.45);
    let dirt_lit = apply_fog(shade_pbr(vec3<f32>(0.40, 0.37, 0.32), n, 0.85, 0.0, 1.0, p, v), p);
    if (view_is_main() && has_quality(QUALITY_MIRROR_REFL)) {
        // reflexo planar real; a névoa do caminho câmera→espelho→cena já está nele
        let uv = reflection_uv(screen_uv(frag));
        var refl = textureSampleLevel(t_mirror_refl, s_linear_clamp, uv, 0.0).rgb;
        if (dirt > 0.04) {
            // a sujeira espalha o reflexo: disco de 8 leituras extras girado por pixel
            let radius = dirt * dirt * 0.012;
            let ang0 = interleaved_gradient_noise(frag.xy, 0u) * TAU;
            let aspect = vec2<f32>(view.resolution.y * view.resolution.z, 1.0);
            var acc = refl;
            for (var i = 0u; i < 8u; i = i + 1u) {
                let a = ang0 + f32(i) * 2.39996;
                let rr = radius * sqrt((f32(i) + 0.5) / 8.0);
                let o = vec2<f32>(cos(a), sin(a)) * rr * aspect;
                acc += textureSampleLevel(t_mirror_refl, s_linear_clamp, uv + o, 0.0).rgb;
            }
            refl = acc / 9.0;
        }
        return refl * refl_k + dirt_lit * dirt * 0.55;
    }
    // views secundárias: o reflexo vem do env_cube/sky_cube
    let refl = sample_env(reflect(-v, n), dirt * 0.5);
    return apply_fog(refl * refl_k, p) + dirt_lit * dirt * 0.55;
}

fn shade_frame(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, fw: f32) -> vec3<f32> {
    let oct = detail_octaves();
    let l = mono_local(p);
    let ln = vec3<f32>(dot(n, mp.right.xyz), dot(n, mp.up.xyz), dot(n, mp.normal.xyz));
    // escovado: riscos ao longo da barra em que o pixel está
    var along = l.x;
    var across = l.y + l.z;
    if (abs(ln.x) > 0.5) {
        along = l.y;
        across = l.z;
    } else if (abs(ln.y) > 0.5) {
        along = l.x;
        across = l.z;
    } else if (abs(l.x) > mp.face_center.w * 0.5 - 0.02) {
        along = l.y;
        across = l.x;
    }
    let fine = 1.0 - smoothstep(0.0006, 0.004, fw);
    let coarse = 1.0 - smoothstep(0.003, 0.02, fw);
    let brushed = (value_noise2(vec2<f32>(along * 0.6, across * 180.0)) - 0.5) * coarse
        + (value_noise2(vec2<f32>(along * 2.5, across * 900.0)) - 0.5) * fine * 0.6;
    let blotch = fbm2(l.xy * 0.9 + vec2<f32>(l.z * 3.0, 1.7), oct) * 0.5 + 0.5;
    let f0 = vec3<f32>(0.155, 0.16, 0.172) * (1.0 + 0.35 * brushed) * (0.88 + 0.24 * blotch);
    var rough = clamp(0.24 + 0.22 * brushed + 0.12 * (blotch - 0.5), 0.08, 0.6);
    // poeira assentada nas superfícies viradas para cima
    let dust = smoothstep(0.6, 0.95, n.y) * smoothstep(0.35, 0.75, blotch);
    let albedo = mix(f0, vec3<f32>(0.33, 0.30, 0.26), dust * 0.7);
    let metallic = 1.0 - dust * 0.8;
    rough = mix(rough, 0.9, dust);
    // a base da moldura encosta no plinto: um pouco de oclusão
    let h = l.y + mp.right.w * 0.5 + FRAME_BORDER;
    let ao = mix(0.55, 1.0, smoothstep(0.0, 0.6, h));
    let c = shade_pbr(albedo, n, rough, metallic, ao, p, v);
    return apply_fog(c, p);
}

fn shade_stone(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, fw: f32) -> vec3<f32> {
    let oct = detail_octaves();
    // rocha do terreno (layer 0) em triplanar, para casar com o resto da cena
    let w = triplanar_weights(n, 6.0);
    let s = 0.45;
    let mx = sample_material(0, p.zy * s, dpx.zy * s, dpy.zy * s);
    let my = sample_material(0, p.xz * s, dpx.xz * s, dpy.xz * s);
    let mz = sample_material(0, p.xy * s, dpx.xy * s, dpy.xy * s);
    var albedo = mx.albedo * w.x + my.albedo * w.y + mz.albedo * w.z;
    var rough = mx.roughness * w.x + my.roughness * w.y + mz.roughness * w.z;
    var ao = mx.ao * w.x + my.ao * w.y + mz.ao * w.z;
    // granito apicoado: variação lenta (fbm) + grãos escuros (worley)
    let g = fbm3(p * 1.7, oct) * 0.5 + 0.5;
    let grain = worley3(p * 38.0).x;
    let speck = (1.0 - smoothstep(0.05, 0.25, grain)) * (1.0 - smoothstep(0.004, 0.02, fw));
    var stone = vec3<f32>(0.43, 0.41, 0.38) * (0.8 + 0.34 * g);
    stone = mix(stone, vec3<f32>(0.12, 0.115, 0.11), speck * 0.55);
    albedo = mix(albedo, stone, 0.65);
    rough = clamp(rough * 0.4 + 0.5 + 0.1 * g, 0.3, 0.95);
    // base úmida e musgo perto do chão
    let h = p.y - mp.normal.w;
    let low = 1.0 - smoothstep(0.0, 0.5, h);
    let moss_n = smoothstep(0.5, 0.72, fbm3(p * 0.8 + vec3<f32>(3.0), max(oct - 2, 1)) * 0.5 + 0.5);
    albedo = mix(albedo, albedo * 0.55, low * 0.6);
    albedo = mix(albedo, vec3<f32>(0.10, 0.16, 0.05), low * moss_n * 0.8);
    // oclusão no topo do plinto em volta da moldura
    let lc = mono_local(p);
    let hw = mp.face_center.w * 0.5 + FRAME_BORDER;
    let q = vec2<f32>(max(abs(lc.x) - hw, 0.0), max(max(-mp.up.w - lc.z, lc.z - FRAME_LIP), 0.0));
    let top = smoothstep(0.5, 0.9, n.y);
    ao *= mix(1.0, mix(0.45, 1.0, smoothstep(0.0, 0.6, length(q))), top);
    // aresta inferior encostando no chão
    ao *= mix(0.6, 1.0, smoothstep(0.0, 0.35, h));
    let c = shade_pbr(albedo, n, rough, 0.0, ao, p, v);
    return apply_fog(c, p);
}

@fragment
fn fs_mono(in: VOut) -> @location(0) vec4<f32> {
    // derivadas em fluxo uniforme (antes de qualquer desvio)
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let fw = max(length(dpx), length(dpy));
    let n = normalize(in.normal);
    let v = normalize(view.camera_pos.xyz - in.world);
    var c: vec3<f32>;
    if (in.mat == MAT_FACE) {
        c = shade_face(in.world, n, v, in.clip);
    } else if (in.mat == MAT_STONE) {
        c = shade_stone(in.world, n, v, dpx, dpy, fw);
    } else {
        c = shade_frame(in.world, n, v, fw);
    }
    clip_test(in.world);
    return vec4<f32>(c, 1.0);
}

// =====================================================================================
// Esferas
// =====================================================================================

struct SOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) @interpolate(flat) inst: u32,
};

@vertex
fn vs_sphere(v: VIn, @builtin(instance_index) ii: u32) -> SOut {
    let s = spheres[ii].center_radius;
    let wp = s.xyz + v.pos * s.w;
    var o: SOut;
    o.clip = view.view_proj * vec4<f32>(wp, 1.0);
    o.world = wp;
    o.inst = ii;
    return o;
}

@vertex
fn vs_sphere_shadow(v: VIn, @builtin(instance_index) ii: u32) -> @builtin(position) vec4<f32> {
    let s = spheres[ii].center_radius;
    return view.view_proj * vec4<f32>(s.xyz + v.pos * s.w, 1.0);
}

/// Primeira interseção (t > 1 mm) do raio com a esfera; -1 se não houver.
fn mr_ray_sphere(ro: vec3<f32>, rd: vec3<f32>, s: vec4<f32>) -> f32 {
    let oc = ro - s.xyz;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - s.w * s.w;
    let h = b * b - c;
    if (h < 0.0) {
        return -1.0;
    }
    let t = -b - sqrt(h);
    return select(-1.0, t, t > 1e-3);
}

struct Hit {
    t: f32,
    idx: u32,
};

/// Ray tracing analítico contra todas as esferas (menos `skip`).
fn mr_trace(ro: vec3<f32>, rd: vec3<f32>, skip: u32) -> Hit {
    var hit = Hit(1e9, NO_HIT);
    let count = min(mp.counts.x, arrayLength(&spheres));
    for (var i = 0u; i < count; i = i + 1u) {
        if (i == skip) {
            continue;
        }
        let t = mr_ray_sphere(ro, rd, spheres[i].center_radius);
        if (t > 0.0 && t < hit.t) {
            hit = Hit(t, i);
        }
    }
    return hit;
}

fn mr_env_ok() -> bool {
    return has_quality(QUALITY_ENV_CUBE) && globals.env_cube_center.w > 0.5
        && !view_is(VIEW_KIND_CUBE) && !view_is(VIEW_KIND_SHADOW);
}

/// Direção de consulta do env_cube com paralaxe corrigida: proxy = chão plano do grupo de
/// esferas (raios descendo) + esfera grande em volta do centro do cubo.
fn mr_env_dir(p: vec3<f32>, r: vec3<f32>) -> vec3<f32> {
    let c = mp.cube.xyz;
    let oc = p - c;
    let b = dot(oc, r);
    let cc = dot(oc, oc) - ENV_PROXY_RADIUS * ENV_PROXY_RADIUS;
    var t = -b + sqrt(max(b * b - cc, 0.0));
    if (r.y < -1e-3) {
        let tp = (mp.cube.w - p.y) / r.y;
        if (tp > 0.0) {
            t = min(t, tp);
        }
    }
    return normalize(oc + r * t);
}

fn mr_env_lod(dir: vec3<f32>, lod: f32) -> vec3<f32> {
    if (mr_env_ok()) {
        return textureSampleLevel(t_env_cube, s_linear_clamp, cube_dir(dir), lod).rgb;
    }
    let k = max(globals.misc.x - 1.0, 0.0) / max(globals.env_cube_mips - 1.0, 1.0);
    return sample_sky(dir, lod * k);
}

fn mr_max_lod() -> f32 {
    if (mr_env_ok()) {
        return max(globals.env_cube_mips - 1.0, 0.0);
    }
    return max(globals.misc.x - 1.0, 0.0);
}

/// Uma leitura do env (paralaxe corrigida) com mip pela rugosidade.
fn mr_env_rough(p: vec3<f32>, r: vec3<f32>, rough: f32) -> vec3<f32> {
    return mr_env_lod(mr_env_dir(p, r), rough * mr_max_lod());
}

fn mr_hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>((f32(i) + 0.5) / f32(n), f32(reverseBits(i)) * 2.3283064365386963e-10);
}

fn mr_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 1.0, 0.0), abs(n.y) < 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

/// Especular de ambiente por amostragem de importância GGX filtrada (Křivánek & Colbert):
/// `count` leituras do env_cube por pixel, mip de cada uma escolhido pelo pdf.
fn mr_env_glossy(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, rough: f32, count: u32, noise: vec2<f32>) -> vec3<f32> {
    if (count <= 1u) {
        return mr_env_rough(p, reflect(-v, n), rough);
    }
    let a = max(rough * rough, 2e-4);
    let res = max(mp.misc.y, 1.0);
    let omega_p = 4.0 * PI / (6.0 * res * res);
    let max_lod = mr_max_lod();
    let tf = mr_basis(n);
    var acc = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var i = 0u; i < count; i = i + 1u) {
        let xi = fract(mr_hammersley(i, count) + noise);
        let phi = TAU * xi.x;
        let ct = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
        let st = sqrt(max(1.0 - ct * ct, 0.0));
        let h = tf * vec3<f32>(st * cos(phi), st * sin(phi), ct);
        let vdh = max(dot(v, h), 1e-4);
        let l = 2.0 * vdh * h - v;
        let ndl = dot(n, l);
        if (ndl > 0.0) {
            // D sem o epsilon do d_ggx do common: com rugosidade ~0 ele achatava o pico do pdf e o
            // mip ia ao máximo (cromo parecia plástico branco)
            let dd = ct * ct * (a * a - 1.0) + 1.0;
            let d = a * a / max(PI * dd * dd, 1e-30);
            let pdf = d * ct / (4.0 * vdh);
            let omega_s = 1.0 / (f32(count) * max(pdf, 1e-6));
            // +1,5 de viés: sem TAA, poucas amostras viram pontilhado; o mip mais alto suaviza
            let lod = clamp(0.5 * log2(omega_s / omega_p) + 1.5, 0.0, max_lod);
            acc += mr_env_lod(mr_env_dir(p, l), lod) * ndl;
            wsum += ndl;
        }
    }
    if (wsum <= 0.0) {
        return mr_env_rough(p, reflect(-v, n), rough);
    }
    return acc / wsum;
}

/// Especular do sol (GGX), com piso de rugosidade para não virar um pixel infinito.
fn mr_sun_spec(n: vec3<f32>, v: vec3<f32>, f0: vec3<f32>, rough: f32, shadow: f32) -> vec3<f32> {
    let l = sun_dir();
    let ndl = dot(n, l);
    if (ndl <= 0.0 || shadow <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(v + l);
    let r = max(rough, 0.05);
    let a = r * r;
    let ndv = max(dot(n, v), 1e-4);
    let spec = d_ggx(saturate(dot(n, h)), a) * v_smith_ggx(ndv, ndl, a) * f_schlick(f0, saturate(dot(v, h)));
    return min(spec * sun_radiance() * ndl * shadow, vec3<f32>(64.0));
}

/// Transmissão por uma esfera de vidro maciça: duas refrações, absorção de Beer-Lambert
/// pela corda e dispersão (um IOR por canal).
fn mr_glass_transmit(p: vec3<f32>, n: vec3<f32>, v: vec3<f32>, s: SphereInst) -> vec3<f32> {
    let c = s.center_radius.xyz;
    let ior = s.params.y;
    let disp = s.params.z;
    let lod = s.params.x * mr_max_lod();
    var col = vec3<f32>(0.0);
    for (var k = 0; k < 3; k = k + 1) {
        let eta = ior + (f32(k) - 1.0) * disp;
        let d1 = refract(-v, n, 1.0 / eta);
        let t = max(-2.0 * dot(p - c, d1), 0.0);
        let q = p + d1 * t;
        let nq = normalize(q - c);
        var d2 = refract(d1, -nq, eta);
        if (dot(d2, d2) < 1e-6) {
            d2 = reflect(d1, -nq);
        }
        let absorb = exp(-s.f0_kind.rgb * t);
        let e = mr_env_lod(mr_env_dir(q, d2), lod);
        col[k] = e[k] * absorb[k];
    }
    return col;
}

/// Cor vista ao longo do raio refletido que sai de `p0` (esfera `self_i`): rebate em até
/// `counts.y` esferas (ray tracing analítico) e termina no env_cube. Sem esfera no caminho,
/// usa `glossy` (o especular de ambiente já filtrado do pixel).
fn mr_reflected(p0: vec3<f32>, r0: vec3<f32>, self_i: u32, rough0: f32, glossy: vec3<f32>) -> vec3<f32> {
    let bounces = mp.counts.y;
    if (bounces == 0u) {
        return glossy;
    }
    var p = p0;
    var r = r0;
    var skip = self_i;
    var rough = rough0;
    var thr = vec3<f32>(1.0);
    var acc = vec3<f32>(0.0);
    for (var b = 0u; b < bounces; b = b + 1u) {
        let hit = mr_trace(p, r, skip);
        if (hit.idx == NO_HIT) {
            if (b == 0u) {
                return glossy;
            }
            return acc + thr * mr_env_rough(p, r, rough);
        }
        let s = spheres[hit.idx];
        let hp = p + r * hit.t;
        let hn = normalize(hp - s.center_radius.xyz);
        let ndv = max(dot(hn, -r), 1e-3);
        let rh = s.params.x;
        if (s.f0_kind.w > 0.5) {
            let f = f_schlick_scalar(0.04, ndv);
            acc += thr * mr_glass_transmit(hp, hn, -r, s) * (1.0 - f);
            thr *= f;
        } else {
            thr *= env_brdf_approx(s.f0_kind.rgb, rh, ndv);
        }
        p = hp;
        r = reflect(r, hn);
        skip = hit.idx;
        rough = max(rough, rh);
    }
    return acc + thr * mr_env_rough(p, r, rough);
}

@fragment
fn fs_sphere(in: SOut) -> @location(0) vec4<f32> {
    let s = spheres[in.inst];
    let c = s.center_radius.xyz;
    // ponto exato na esfera analítica (a malha é só a casca rasterizada)
    let ro = view.camera_pos.xyz;
    let rd = normalize(in.world - ro);
    var p = in.world;
    let oc = ro - c;
    let b = dot(oc, rd);
    let h = b * b - (dot(oc, oc) - s.center_radius.w * s.center_radius.w);
    if (h > 0.0 && (view.flags & VIEW_FLAG_ORTHO) == 0u) {
        let t = -b - sqrt(h);
        if (t > 0.0) {
            p = ro + rd * t;
        }
    }
    let n = normalize(p - c);
    let v = normalize(ro - p);
    let ndv = max(dot(n, v), 1e-4);
    let rough = clamp(s.params.x, 0.0, 1.0);
    let noise = blue_noise(vec2<u32>(in.clip.xy)).xy;
    let glossy = mr_env_glossy(p, n, v, rough, max(mp.counts.z, 1u), noise);
    let refl = mr_reflected(p, reflect(-v, n), in.inst, rough, glossy);
    let shadow = shadow_factor(p, n);
    var col: vec3<f32>;
    if (s.f0_kind.w > 0.5) {
        let f = f_schlick_scalar(0.04, ndv);
        let trans = mr_glass_transmit(p, n, v, s);
        col = refl * f + trans * (1.0 - f) + mr_sun_spec(n, v, vec3<f32>(0.04), rough, shadow);
    } else {
        let f0 = s.f0_kind.rgb;
        col = refl * env_brdf_approx(f0, rough, ndv) + mr_sun_spec(n, v, f0, rough, shadow);
    }
    col = apply_fog(col, p);
    clip_test(p);
    return vec4<f32>(col, 1.0);
}

// =====================================================================================
// Decal de oclusão de contato (passe transparente da Main, blend multiplicativo)
// =====================================================================================

struct DOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) @interpolate(flat) inst: u32,
};

// cubo [-1,1]³ (cantos pelo bit: x=1, y=2, z=4), faces CCW vistas de fora
const DECAL_CUBE: array<u32, 36> = array<u32, 36>(
    0u, 4u, 6u, 0u, 6u, 2u,
    1u, 3u, 7u, 1u, 7u, 5u,
    0u, 1u, 5u, 0u, 5u, 4u,
    2u, 6u, 7u, 2u, 7u, 3u,
    0u, 2u, 3u, 0u, 3u, 1u,
    4u, 5u, 7u, 4u, 7u, 6u,
);

@vertex
fn vs_decal(@builtin(vertex_index) vid: u32, @builtin(instance_index) ii: u32) -> DOut {
    var tbl = DECAL_CUBE;
    let k = tbl[vid % 36u];
    let corner = vec3<f32>(f32(k & 1u), f32((k >> 1u) & 1u), f32((k >> 2u) & 1u)) * 2.0 - 1.0;
    var c = mp.decal_c.xyz;
    var hext = mp.decal_h.xyz;
    if (ii < mp.counts.x) {
        let s = spheres[ii].center_radius;
        c = s.xyz;
        hext = vec3<f32>(s.w * AO_REACH);
    }
    var o: DOut;
    o.clip = view.view_proj * vec4<f32>(c + corner * hext, 1.0);
    o.inst = ii;
    return o;
}

@fragment
fn fs_decal(in: DOut) -> @location(0) vec4<f32> {
    let d = textureLoad(t_scene_depth, vec2<i32>(in.clip.xy), 0);
    if (d <= 0.0) {
        discard;
    }
    let p = world_pos_from_depth(screen_uv(in.clip), d);
    // só no chão (terreno e o que estiver rente a ele), fora d'água
    let th = terrain_height(p.xz);
    if (abs(p.y - th) > 0.35 || p.y < globals.water_level - 0.05) {
        discard;
    }
    let n = terrain_normal(p.xz);
    var occ = 0.0;
    if (in.inst < mp.counts.x) {
        // oclusão analítica de uma esfera (cosseno × ângulo sólido)
        let s = spheres[in.inst].center_radius;
        let di = s.xyz - p;
        let l = length(di);
        let hr = l / s.w;
        occ = saturate(dot(n, di / l)) / (hr * hr);
        occ *= 1.0 - smoothstep(AO_REACH * 0.6, AO_REACH, hr);
    } else {
        // plinto: pela distância até a pegada do degrau de baixo
        let q = p - mp.plinth.xyz;
        let lq = vec2<f32>(dot(q, mp.normal.xyz), dot(q, mp.right.xyz));
        let dd = length(max(abs(lq) - mp.plinth_ext.xy, vec2<f32>(0.0)));
        occ = (1.0 - smoothstep(0.0, 1.6, dd)) * 0.6;
    }
    let k = 1.0 - saturate(occ) * mp.misc.w;
    return vec4<f32>(vec3<f32>(k), 1.0);
}
