// Terreno (dono: terrain): malha em patches de 32 m com LOD contínuo (CDLOD: vértices ímpares
// "morfam" para a grade mais grossa perto do fim de cada faixa) + saia contra frestas;
// displacement pelo heightmap. Material por pixel: splat macro (grama/areia/cascalho/umidade,
// rocha = resto) quebrado por ruído, top-K camadas com mistura por altura, triplanar com normais
// whiteout, POM opcional, ruído de detalhe procedural, umidade animada perto da queda.
// Variantes: terrain.rs prefixa `const TRIPLANAR/POM/LAYERS/DETAIL_OCTAVES/WETNESS` (um shader
// por combinação, recriado quando o setting muda): o código desligado nem existe no pipeline.
// (Constantes override não servem: o process_overrides do naga invalida o simplex3 do common.)

struct TerrainParams {
    patch_size: f32,     // m por patch
    lod_range: f32,      // fim da faixa do LOD 0 (m); <= 0 = sem LOD
    skirt: f32,          // profundidade base da saia (m)
    pom_scale: f32,      // profundidade do POM (fração do tile)
    patch_quads: u32,    // quads por lado no LOD 0
    patches: u32,        // patches por lado
    max_level: u32,
    pom_steps: u32,
    tile: f32,           // m por repetição das texturas de material
    pom_distance: f32,   // POM só até essa distância (m)
    wet_strength: f32,
    detail_strength: f32,
};

@group(2) @binding(0) var<uniform> tp: TerrainParams;
@group(2) @binding(1) var t_tnormal: texture_2d<f32>;   // (nx, nz, AO de horizonte, curvatura)
@group(2) @binding(2) var t_splat: texture_2d<f32>;     // (grama, areia, cascalho, umidade)

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

fn lod_camera() -> vec3<f32> {
    if (view.view_kind == VIEW_KIND_SHADOW) {
        return globals.main_camera_pos.xyz;
    }
    return view.camera_pos.xyz;
}

// Sombras usam o mesmo LOD da view principal (mesma câmera, fator 1): geometria idêntica à
// que recebe a sombra, sem manchas de auto-sombra no paredão.
fn lod_factor() -> f32 {
    if (view.view_kind == VIEW_KIND_SHADOW) {
        return 1.0;
    }
    return view.lod_scale;
}

fn terrain_vertex(vid: u32, inst: u32) -> vec3<f32> {
    let px = inst & 0xffu;
    let pz = (inst >> 8u) & 0xffu;
    let level = (inst >> 16u) & 0xffu;
    let n = max(tp.patch_quads >> level, 1u);
    let side = n + 3u;
    let ix = vid % side;
    let iz = vid / side;
    let gx = u32(clamp(i32(ix) - 1, 0, i32(n)));
    let gz = u32(clamp(i32(iz) - 1, 0, i32(n)));
    let skirt = ix == 0u || iz == 0u || ix == side - 1u || iz == side - 1u;
    let spacing = tp.patch_size / f32(n);
    let origin = vec2<f32>(-TERRAIN_HALF) + vec2<f32>(f32(px), f32(pz)) * tp.patch_size;
    var xz = origin + vec2<f32>(f32(gx), f32(gz)) * spacing;
    var h = terrain_height(xz);
    if (tp.lod_range > 0.0 && level < tp.max_level) {
        let d = distance(lod_camera(), vec3<f32>(xz.x, h, xz.y)) * lod_factor();
        let range_end = tp.lod_range * exp2(f32(level));
        let m = clamp((d / range_end - 0.72) / 0.22, 0.0, 1.0);
        if (m > 0.0) {
            let odd = vec2<f32>(f32(gx & 1u), f32(gz & 1u));
            xz = xz - odd * spacing * m;
            h = terrain_height(xz);
        }
    }
    if (skirt) {
        h -= tp.skirt + spacing * 0.75;
    }
    return vec3<f32>(xz.x, h, xz.y);
}

@vertex
fn vs_main(@builtin(vertex_index) vid: u32, @location(0) inst: u32) -> VsOut {
    let wp = terrain_vertex(vid, inst);
    var o: VsOut;
    o.world = wp;
    o.clip = view.view_proj * vec4<f32>(wp, 1.0);
    return o;
}

@vertex
fn vs_shadow(@builtin(vertex_index) vid: u32, @location(0) inst: u32) -> @builtin(position) vec4<f32> {
    let wp = terrain_vertex(vid, inst);
    return view.view_proj * vec4<f32>(wp, 1.0);
}

// ---------------------------------------------------------------------------------------------
// Material

fn tex_uv(xz: vec2<f32>) -> vec2<f32> {
    return (xz + vec2<f32>(TERRAIN_HALF)) / TERRAIN_SIZE;
}

/// Normal tangente da projeção `axis` (0 = x, 1 = y, 2 = z) para o mundo (whiteout, Golus).
fn tangent_to_world(tn: vec3<f32>, n: vec3<f32>, axis: u32) -> vec3<f32> {
    switch axis {
        case 0u: {
            let t = vec3<f32>(tn.xy + n.zy, abs(tn.z) * n.x);
            return t.zyx;
        }
        case 1u: {
            let t = vec3<f32>(tn.xy + n.xz, abs(tn.z) * n.y);
            return t.xzy;
        }
        default: {
            return vec3<f32>(tn.xy + n.xy, abs(tn.z) * n.z);
        }
    }
}

fn sgn(x: f32) -> f32 {
    return select(-1.0, 1.0, x >= 0.0);
}

/// Vetor de visão no espaço da projeção (u, v, para fora).
fn view_tangent(v: vec3<f32>, n: vec3<f32>, axis: u32) -> vec3<f32> {
    switch axis {
        case 0u: { return vec3<f32>(v.z, v.y, v.x * sgn(n.x)); }
        case 1u: { return vec3<f32>(v.x, v.z, v.y * sgn(n.y)); }
        default: { return vec3<f32>(v.x, v.y, v.z * sgn(n.z)); }
    }
}

fn mat_height(layer: i32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> f32 {
    return textureSampleGrad(t_material_height, s_material, uv, layer, ddx, ddy).r;
}

struct PomOut {
    uv: vec2<f32>,
    shadow: f32,
};

/// Parallax occlusion mapping: marcha no mapa de altura da camada dominante, refina linearmente
/// e faz uma sombra suave em direção ao sol (mesmo número de passos / 4).
fn pom(layer: i32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>, vt: vec3<f32>, lt: vec3<f32>, fade: f32) -> PomOut {
    let steps = max(tp.pom_steps, 2u);
    let fs = f32(steps);
    let depth = tp.pom_scale * fade;
    let delta = -vt.xy / max(vt.z, 0.2) * depth / fs;
    var cur = uv;
    var ray = 1.0;
    var h = mat_height(layer, cur, ddx, ddy);
    var prev_h = h;
    for (var i = 0u; i < steps; i = i + 1u) {
        if (ray <= h) {
            break;
        }
        prev_h = h;
        cur += delta;
        ray -= 1.0 / fs;
        h = mat_height(layer, cur, ddx, ddy);
    }
    let after = h - ray;
    let before = prev_h - (ray + 1.0 / fs);
    let w = clamp(after / (after - before + 1e-5), 0.0, 1.0);
    var o: PomOut;
    o.uv = mix(cur, cur - delta, w);
    // auto-sombra do relevo
    o.shadow = 1.0;
    if (lt.z > 0.05) {
        let hs = mat_height(layer, o.uv, ddx, ddy);
        let sdelta = lt.xy / max(lt.z, 0.2) * depth / fs;
        var occl = 0.0;
        let ssteps = max(steps / 4u, 2u);
        for (var i = 1u; i <= ssteps; i = i + 1u) {
            let t = f32(i);
            let sh = mat_height(layer, o.uv + sdelta * t, ddx, ddy);
            occl = max(occl, (sh - (hs + t / fs)) * 6.0 * (1.0 - t / f32(ssteps + 1u)));
        }
        o.shadow = clamp(1.0 - occl, 0.25, 1.0);
    }
    return o;
}

/// Ruído de detalhe procedural (simplex 3D em oitavas), com fade abaixo do pixel.
fn detail_noise(p: vec3<f32>, footprint: f32) -> f32 {
    var sum = 0.0;
    var amp = 1.0;
    var freq = 0.55;
    var q = p;
    for (var o = 0; o < DETAIL_OCTAVES; o = o + 1) {
        let fade = 1.0 - smoothstep(0.3, 0.6, footprint * freq);
        sum += simplex3(q * freq) * amp * fade;
        amp *= 0.55;
        freq *= 2.03;
        q = q.yzx + vec3<f32>(3.1, 7.7, 1.3);
    }
    return sum;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let wp = in.world;
    // derivadas no topo (fluxo uniforme)
    let dpx = dpdx(wp);
    let dpy = dpdy(wp);
    let footprint = max(length(dpx), length(dpy));
    let inv_tile = 1.0 / tp.tile;

    let tuv = tex_uv(wp.xz);
    let tn = textureSampleLevel(t_tnormal, s_linear_clamp, tuv, 0.0);
    var splat = textureSampleLevel(t_splat, s_linear_clamp, tuv, 0.0);
    var ng = normalize(vec3<f32>(tn.x, sqrt(max(1.0 - tn.x * tn.x - tn.y * tn.y, 0.0)), tn.y));
    // paredão: normal e splat de 1 m amostrados no xz alternam entre o texel do poço e o do topo
    // ao longo dos triângulos da face ("dentes" claros/escuros na base). Na face usa a normal de
    // uma janela de 4 m e umidade só pela altura (linha d'água) e pelo spray da queda.
    if (1.0 - ng.y > 0.25) {
        let e = 2.0;
        let gx = terrain_height(wp.xz + vec2<f32>(e, 0.0)) - terrain_height(wp.xz - vec2<f32>(e, 0.0));
        let gz = terrain_height(wp.xz + vec2<f32>(0.0, e)) - terrain_height(wp.xz - vec2<f32>(0.0, e));
        let grad = vec2<f32>(gx, gz) / (2.0 * e);
        let fb = smoothstep(0.9, 2.0, length(grad));
        if (fb > 0.0) {
            let waterline = 1.0 - smoothstep(0.4, 2.4, wp.y - globals.water_level);
            let spray = max(
                1.0 - smoothstep(10.0, 34.0, length(wp.xz - vec2<f32>(0.0, -170.0))),
                (1.0 - smoothstep(16.0, 26.0, abs(wp.x))) * (1.0 - smoothstep(-162.0, -152.0, wp.z)));
            splat = mix(splat, vec4<f32>(0.0, 0.0, 0.0, max(waterline, spray)), fb);
            ng = normalize(mix(ng, normalize(vec3<f32>(-grad.x, 1.0, -grad.y)), fb));
        }
    }
    // AO/curvatura vêm de texels de 1 m: num paredão quase vertical eles esticam em "ovais";
    // lá o relevo fica por conta do material
    let face = smoothstep(0.55, 0.85, 1.0 - ng.y);
    let terrain_ao = mix(tn.z, max(tn.z, 0.72), face);
    let curv = tn.w * (1.0 - face);
    let cam = view.camera_pos.xyz;
    let to_cam = cam - wp;
    let dist = length(to_cam);
    let v = to_cam / max(dist, 1e-4);
    let l = sun_dir();

    // ---- ruído de detalhe (oitavas = knob): 1 simplex 3D por oitava; relevo pelo gradiente
    // de superfície a partir das derivadas de tela (bump mapping de Mikkelsen) ----------------
    var n = ng;
    let face_m = smoothstep(0.45, 0.8, 1.0 - ng.y);
    {
        let mq = wp * vec3<f32>(0.16, 0.07, 0.16);
        let macro_h = (simplex3(mq) * 1.05 + simplex3(mq * 2.7 + vec3<f32>(5.0, 1.0, 3.0)) * 0.45) * face_m;
        let mx_ = dpdx(macro_h);
        let my_ = dpdy(macro_h);
        let r1 = cross(dpy, ng);
        let r2 = cross(ng, dpx);
        let det = dot(dpx, r1);
        let grad = sgn(det) * (mx_ * r1 + my_ * r2);
        n = normalize(abs(det) * ng - grad);
    }
    var detail = 0.0;
    if (DETAIL_OCTAVES > 0) {
        detail = detail_noise(wp, footprint);
        let hx = dpdx(detail) * tp.detail_strength;
        let hy = dpdy(detail) * tp.detail_strength;
        let r1 = cross(dpy, n);
        let r2 = cross(n, dpx);
        let det = dot(dpx, r1);
        let grad = sgn(det) * (hx * r1 + hy * r2);
        n = normalize(abs(det) * n - grad);
    }

    // ---- pesos de material (splat macro + quebra por ruído) ------------------------------------
    let macro_n = value_noise2(wp.xz * 0.045) * 0.6 + value_noise2(wp.xz * 0.21) * 0.4;
    let brk = value_noise2(wp.xz * 0.8 + vec2<f32>(13.0, 7.0));
    var w: array<f32, 5>;
    w[1] = splat.r;
    w[2] = splat.g;
    w[4] = splat.b;
    w[0] = max(1.0 - splat.r - splat.g - splat.b, 0.0);
    var wet = 0.0;
    var film = 0.0;
    if (WETNESS) {
        wet = clamp(splat.a * tp.wet_strength + (macro_n - 0.5) * 0.25, 0.0, 1.0);
        // água corrente nos paredões perto da queda: filetes que escorrem (animado)
        let near_fall = (1.0 - smoothstep(10.0, 26.0, length(wp.xz - vec2<f32>(0.0, -174.0)))) * smoothstep(0.35, 0.7, 1.0 - ng.y);
        if (near_fall > 0.0) {
            let flow = value_noise2(vec2<f32>((wp.x + wp.z) * 1.7, wp.y * 0.18 + globals.time * 1.9))
                * value_noise2(vec2<f32>((wp.x - wp.z) * 0.6, wp.y * 0.07 + globals.time * 0.8));
            film = near_fall * smoothstep(0.3, 0.55, flow);
            wet = max(wet, near_fall * 0.45 + film * 0.55);
        }
        // rocha encharcada vira a camada 3 (rocha molhada escura)
        let wr = smoothstep(0.25, 0.85, wet + (brk - 0.5) * 0.45 + (macro_n - 0.5) * 0.3);
        w[3] = w[0] * wr;
        w[0] = w[0] * (1.0 - wr);
    } else {
        w[3] = 0.0;
    }
    // debaixo d'água: sem grama
    let under = smoothstep(0.2, -0.6, wp.y - globals.water_level);
    w[4] += w[1] * under;
    w[1] *= 1.0 - under;
    // bordas irregulares: cada camada com fase própria de ruído
    var wsum = 0.0;
    for (var i = 0; i < 5; i = i + 1) {
        let ph = fract(brk + f32(i) * 0.37 + macro_n * 0.5);
        w[i] = max(w[i] * (0.75 + 0.5 * ph), 0.0);
        wsum += w[i];
    }
    // top-K (K = camadas por pixel)
    var sel_l: array<i32, 4>;
    var sel_w: array<f32, 4>;
    var used: array<bool, 5>;
    var ksum = 0.0;
    for (var k = 0u; k < LAYERS; k = k + 1u) {
        var best = -1.0;
        var bi = 0;
        for (var i = 0; i < 5; i = i + 1) {
            if (!used[i] && w[i] > best) {
                best = w[i];
                bi = i;
            }
        }
        used[bi] = true;
        sel_l[k] = bi;
        sel_w[k] = max(best, 0.0);
        ksum += sel_w[k];
    }
    for (var k = 0u; k < LAYERS; k = k + 1u) {
        sel_w[k] = select(sel_w[k] / ksum, select(0.0, 1.0, k == 0u), ksum < 1e-4);
    }

    // ---- projeções (triplanar ou eixo dominante) ------------------------------------------------
    var puv: array<vec2<f32>, 3>;
    var pdx: array<vec2<f32>, 3>;
    var pdy: array<vec2<f32>, 3>;
    var pw: array<f32, 3>;
    var pax: array<u32, 3>;
    var np = 1u;
    let uv_x = wp.zy * inv_tile;
    let uv_y = wp.xz * inv_tile + vec2<f32>(0.31, 0.17);
    let uv_z = wp.xy * inv_tile + vec2<f32>(0.53, 0.0);
    if (TRIPLANAR) {
        np = 3u;
        let tw = triplanar_weights(ng, 6.0);
        puv[0] = uv_x; pdx[0] = dpx.zy * inv_tile; pdy[0] = dpy.zy * inv_tile; pw[0] = tw.x; pax[0] = 0u;
        puv[1] = uv_y; pdx[1] = dpx.xz * inv_tile; pdy[1] = dpy.xz * inv_tile; pw[1] = tw.y; pax[1] = 1u;
        puv[2] = uv_z; pdx[2] = dpx.xy * inv_tile; pdy[2] = dpy.xy * inv_tile; pw[2] = tw.z; pax[2] = 2u;
    } else {
        let an = abs(ng);
        pw[0] = 1.0;
        if (an.y >= an.x && an.y >= an.z) {
            puv[0] = uv_y; pdx[0] = dpx.xz * inv_tile; pdy[0] = dpy.xz * inv_tile; pax[0] = 1u;
        } else if (an.x >= an.z) {
            puv[0] = uv_x; pdx[0] = dpx.zy * inv_tile; pdy[0] = dpy.zy * inv_tile; pax[0] = 0u;
        } else {
            puv[0] = uv_z; pdx[0] = dpx.xy * inv_tile; pdy[0] = dpy.xy * inv_tile; pax[0] = 2u;
        }
    }

    // ---- POM na camada dominante --------------------------------------------------------------
    var pom_shadow = 1.0;
    if (POM) {
        let fade = 1.0 - smoothstep(tp.pom_distance * 0.6, tp.pom_distance, dist);
        if (fade > 0.0 && view_is_main()) {
            var ps = 0.0;
            for (var p = 0u; p < np; p = p + 1u) {
                if (pw[p] > 0.04) {
                    let r = pom(sel_l[0], puv[p], pdx[p], pdy[p], view_tangent(v, ng, pax[p]), view_tangent(l, ng, pax[p]), fade);
                    puv[p] = r.uv;
                    ps += r.shadow * pw[p];
                } else {
                    ps += pw[p];
                }
            }
            pom_shadow = ps;
        }
    }

    // ---- amostragem das camadas ----------------------------------------------------------------
    var la: array<vec3<f32>, 4>;
    var ln: array<vec3<f32>, 4>;
    var lr: array<f32, 4>;
    var lo: array<f32, 4>;
    var lh: array<f32, 4>;
    for (var k = 0u; k < LAYERS; k = k + 1u) {
        var a = vec3<f32>(0.0);
        var nn = vec3<f32>(0.0);
        var r = 0.0;
        var ao = 0.0;
        var hh = 0.0;
        for (var p = 0u; p < np; p = p + 1u) {
            let m = sample_material(sel_l[k], puv[p], pdx[p], pdy[p]);
            a += m.albedo * pw[p];
            nn += tangent_to_world(m.normal, n, pax[p]) * pw[p];
            r += m.roughness * pw[p];
            ao += m.ao * pw[p];
            hh += m.height * pw[p];
        }
        la[k] = a;
        ln[k] = nn;
        lr[k] = r;
        lo[k] = ao;
        lh[k] = hh;
    }
    // mistura por altura (areia preenche entre seixos, grama cobre o solo...)
    var mx = -1e9;
    for (var k = 0u; k < LAYERS; k = k + 1u) {
        mx = max(mx, lh[k] + sel_w[k] * 2.5);
    }
    var bsum = 0.0;
    var bw: array<f32, 4>;
    for (var k = 0u; k < LAYERS; k = k + 1u) {
        bw[k] = max(lh[k] + sel_w[k] * 2.5 - mx + 0.3, 0.0);
        bsum += bw[k];
    }
    var albedo = vec3<f32>(0.0);
    var nsum = vec3<f32>(0.0);
    var rough = 0.0;
    var mat_ao = 0.0;
    var rock_amt = 0.0;
    var grass_amt = 0.0;
    for (var k = 0u; k < LAYERS; k = k + 1u) {
        let b = bw[k] / max(bsum, 1e-5);
        albedo += la[k] * b;
        nsum += ln[k] * b;
        rough += lr[k] * b;
        mat_ao += lo[k] * b;
        rock_amt += select(0.0, b, sel_l[k] == 0 || sel_l[k] == 3);
        grass_amt += select(0.0, b, sel_l[k] == 1);
    }
    var nf = normalize(nsum + n * 1e-3);

    // ---- variação macro: estratos de cor nos paredões, manchas escorridas, tons por região ------
    let steep = smoothstep(0.35, 0.8, 1.0 - ng.y);
    let band_y = (wp.y + value_noise2(wp.xz * 0.02) * 6.0) / 8.5;
    let band = floor(band_y);
    let bh = hash11(band * 1.37 + 0.5);
    let band_tint = mix(vec3<f32>(1.0), mix(vec3<f32>(1.12, 0.98, 0.82), vec3<f32>(0.8, 0.8, 0.84), step(0.55, bh)), smoothstep(0.25, 0.75, abs(bh - 0.5) * 2.0));
    let varnish = smoothstep(0.45, 0.8, value_noise2(vec2<f32>((wp.x + wp.z) * 0.35, wp.y * 0.025)));
    albedo = mix(albedo, albedo * band_tint * (1.0 - varnish * 0.45 * steep), rock_amt);
    albedo *= 0.82 + 0.36 * macro_n;
    // grande escala: campos secos (oliva/palha) x verdes; rocha quente x fria
    let big = value_noise2(wp.xz * 0.0065 + vec2<f32>(3.0, 1.0)) * 0.65 + value_noise2(wp.xz * 0.019) * 0.35;
    let mid = value_noise2(wp.xz * 0.06 + vec2<f32>(1.0, 9.0));
    let dry = smoothstep(0.38, 0.68, big * 0.8 + mid * 0.3 + (1.0 - terrain_ao) * 0.3 - wet * 0.5 + curv * -0.8);
    albedo = mix(albedo, albedo * mix(vec3<f32>(0.85, 1.0, 0.8), vec3<f32>(1.55, 1.2, 0.6), dry), grass_amt);
    let hue = value_noise2(wp.xz * 0.004 + vec2<f32>(7.0, 2.0));
    albedo = mix(albedo, albedo * mix(vec3<f32>(0.86, 0.88, 0.92), vec3<f32>(1.08, 0.96, 0.84), hue), rock_amt);
    albedo *= 1.0 + detail * 0.06;
    // ravinas (côncavas) um pouco mais escuras e úmidas; cristas mais claras/secas
    albedo *= 1.0 - clamp(curv * 1.5, -0.12, 0.25);

    // ---- umidade ---------------------------------------------------------------------------------
    if (WETNESS) {
        let wsurf = max(wet, under);
        // material molhado: albedo escurece (porosidade), rugosidade cai, normal achata (filme d'água)
        // molhado = mais escuro, não mais espelhado (rugosidade >= 0,5)
        albedo *= mix(1.0, mix(0.5, 0.65, rock_amt), wsurf);
        rough = mix(rough, 0.58, wsurf);
        rough = mix(rough, 0.5, film);
        nf = normalize(mix(nf, ng, wsurf * 0.25));
    } else {
        albedo *= 1.0 - under * 0.35;
    }

    // seco: fosco (>= 0,85); molhado: >= 0,5
    rough = max(rough, mix(0.85, 0.5, max(wet, under)));

    // ---- iluminação --------------------------------------------------------------------------------
    let shadow = shadow_factor(wp, ng) * pom_shadow;
    let ao = mat_ao * mix(0.25, 1.0, terrain_ao);
    var col = shade_pbr_ex(albedo, nf, rough, 0.0, ao, wp, v, shadow);

    // (cáusticas do fundo: a água aplica na refração; aqui não, para não dobrar)
    col = apply_fog(col, wp);
    clip_test(wp);
    return vec4<f32>(col, 1.0);
}
