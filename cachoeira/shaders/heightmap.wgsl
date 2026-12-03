// Heightmap procedural (dono: terrain). Roda uma vez no startup, em 3 passes de compute:
//   hm_base   -> layout macro (vale do lago, paredão, platô suspenso, cânion, montanhas) + máscaras
//   hm_detail -> erosão aparente (ravinas alinhadas ao declive), estratos/terraços, micro relevo,
//                e reaplica as restrições exatas (lip, leito do rio, planos do espelho e das esferas)
//   hm_derive -> normal + AO de horizonte + curvatura (rgba16f) e splat de materiais (rgba8)
// Layout do mundo: SPEC §3 (constantes em common.wgsl / world.rs).

@group(2) @binding(0) var hm_src: texture_2d<f32>;                                  // detail/derive: entrada
@group(2) @binding(1) var hm_out: texture_storage_2d<rgba32float, write>;           // base: altura + máscaras
@group(2) @binding(2) var hm_height_out: texture_storage_2d<r32float, write>;       // detail: altura final
@group(2) @binding(3) var hm_normal_out: texture_storage_2d<rgba16float, write>;    // derive: (nx, nz, ao, curvatura)
@group(2) @binding(4) var hm_splat_out: texture_storage_2d<rgba8unorm, write>;      // derive: (grama, areia, cascalho, umidade)

// poço de impacto: água funda da base do paredão até z ≈ -140, |x| <= ~25 (pedidos water/waterfall)
const HM_IMPACT: vec2<f32> = vec2<f32>(0.0, -162.0);
const HM_POOL_R: vec2<f32> = vec2<f32>(36.0, 16.0);

fn hm_smax(a: f32, b: f32, k: f32) -> f32 {
    let h = clamp(0.5 + 0.5 * (b - a) / k, 0.0, 1.0);
    return mix(a, b, h) + k * h * (1.0 - h);
}

fn hm_sd_capsule(p: vec2<f32>, a: vec2<f32>, b: vec2<f32>) -> f32 {
    let pa = p - a;
    let ba = b - a;
    let h = clamp(dot(pa, ba) / dot(ba, ba), 0.0, 1.0);
    return length(pa - ba * h);
}

fn hm_texel_pos(i: vec2<i32>, dims: vec2<u32>) -> vec2<f32> {
    let texel = TERRAIN_SIZE / f32(dims.x);
    return vec2<f32>(-TERRAIN_HALF) + (vec2<f32>(i) + 0.5) * texel;
}

fn hm_load(i: vec2<i32>) -> vec4<f32> {
    let d = vec2<i32>(textureDimensions(hm_src)) - 1;
    return textureLoad(hm_src, clamp(i, vec2<i32>(0), d), 0);
}

// Linha do topo do paredão (z da borda) e largura da face. Compartilhado pelos passes.
fn hm_cliff_z(x: f32) -> f32 {
    let ax = abs(x);
    let calm = smoothstep(16.0, 34.0, ax);
    let bend = max(ax - 78.0, 0.0);
    var z = CLIFF_Z - 1.0 + bend * bend / 230.0;
    // contrafortes e reentrâncias, caneluras verticais (longe do lip)
    z += (perlin2(vec2<f32>(x * 0.043, 1.3)) * 6.0 + perlin2(vec2<f32>(x * 0.11, 4.1)) * 2.4) * calm;
    z += perlin2(vec2<f32>(x * 0.29, 7.7)) * 1.2 * calm;
    return z;
}

// Centro do rio: reto até z = -450 (o módulo da cachoeira assume o canal em x = 0), depois serpenteia na garganta.
fn hm_river_x(z: f32) -> f32 {
    let up = max(-(z + 450.0), 0.0);
    return sin(up * 0.012) * min(up * 0.25, 40.0);
}

fn gw0(z: f32) -> f32 {
    return smoothstep(-440.0, -480.0, z);
}

struct HmLayout {
    h: f32,
    detail: f32,   // onde a erosão/detalhe pode agir (0..1)
    terrace: f32,  // terraços de estratos (0..1)
    relief: f32,   // amplitude das ravinas (m)
};

fn hm_layout(p: vec2<f32>) -> HmLayout {
    let ax = abs(p.x);
    let z = p.y;
    // warp de domínio grande: formas orgânicas
    let wq = vec2<f32>(fbm2(p * 0.0019 + vec2<f32>(1.7, 9.2), 4), fbm2(p * 0.0019 + vec2<f32>(8.3, 2.8), 4));
    let q = p + wq * 85.0;

    // ---- vale baixo (lago e vale aberto ao sul) -------------------------------------------
    let e = length((p - LAKE_CENTER) / LAKE_RADII);
    let rolling = fbm2(q * 0.0045, 5) * 14.0 + (1.0 - abs(perlin2(q * 0.0023 + vec2<f32>(3.1, 7.4)))) * 10.0
        + fbm2(q * 0.016 + vec2<f32>(2.0, 5.0), 3) * 3.5;
    let outcrop = pow(ridged_fbm2(q * 0.0085 + vec2<f32>(6.3, 2.1), 4), 3.0) * 24.0 * smoothstep(1.35, 2.1, e);
    var low = 2.6 + max(e - 1.0, 0.0) * 10.0 + rolling * smoothstep(1.08, 1.6, e) + outcrop + max(z - 150.0, 0.0) * 0.03;
    // poço de impacto da cachoeira
    let pe = length((p - HM_IMPACT) / HM_POOL_R);
    low = min(low, mix(-12.0, 4.0, smoothstep(0.35, 1.4, pe)));
    // tálus (cones de detrito) no pé do paredão, longe do poço
    let calm = smoothstep(16.0, 34.0, ax);
    let cz = hm_cliff_z(p.x);
    let dn = cz - z;                                   // > 0 no platô
    let face_w = mix(3.2, 13.0, calm);
    let foot = -dn - face_w;                           // m ao sul do pé da face
    let talus_h = 7.0 + 7.0 * value_noise2(vec2<f32>(p.x * 0.05, 3.0));
    let talus = talus_h - max(foot, 0.0) * 0.62;
    low = mix(low, max(low, talus), smoothstep(22.0, 42.0, ax) * smoothstep(-2.0, 0.0, -dn));
    // lago: bacia elíptica, praias suaves ao sul e oeste
    let e2 = e + fbm2(q * 0.0062, 4) * 0.085 + fbm2(p * 0.021 + vec2<f32>(4.0, 9.0), 3) * 0.022;
    let dir = normalize(p - LAKE_CENTER + vec2<f32>(1e-3));
    let sw = clamp(0.5 + 0.5 * dot(dir, normalize(vec2<f32>(-1.0, 1.0))), 0.0, 1.0);
    let beach = smoothstep(0.35, 0.85, sw);
    let kb = mix(2.5, 1.55, beach);
    let below = -LAKE_DEPTH * (1.0 - pow(min(e2, 1.0), kb));
    let above = (e2 - 1.0) * mix(75.0, 21.0, beach);
    let lake_h = select(above, below, e2 < 1.0) + fbm2(p * 0.04, 3) * 0.5 * smoothstep(1.0, 0.8, e2);
    low = min(low, lake_h);
    // península do espelho (leste) e restinga das esferas (oeste)
    let dm = hm_sd_capsule(p, vec2<f32>(86.0, -20.0), vec2<f32>(205.0, -8.0));
    let head_top = 2.3 + fbm2(q * 0.05, 3) * 0.9 + pow(value_noise2(p * 0.09), 3.0) * 2.2;
    let head_t = 1.0 - smoothstep(9.0, 21.0, dm + perlin2(p * 0.07) * 4.0);
    low = mix(low, max(low, head_top), head_t);
    let ds2 = hm_sd_capsule(p, vec2<f32>(-46.0, 35.0), vec2<f32>(-205.0, 44.0));
    let spit_top = 1.25 + fbm2(q * 0.04, 3) * 0.3;
    let spit_t = 1.0 - smoothstep(12.0, 28.0, ds2 + perlin2(p * 0.05) * 5.0);
    low = mix(low, max(low, spit_top), spit_t);

    // ---- platô suspenso (norte) e cristas do cânion (leste/oeste) ----------------------------
    let rim_var = perlin2(vec2<f32>(p.x * 0.018, 1.7)) * 3.0 * smoothstep(28.0, 70.0, ax);
    var plateau = PLATEAU_HEIGHT + rim_var + (fbm2(q * 0.0065, 5) * 6.5 + fbm2(q * 0.03, 3) * 1.2) * smoothstep(-190.0, -250.0, z)
        + max(-(z + 240.0), 0.0) * 0.06;
    // afloramentos de rocha no platô
    plateau += pow(ridged_fbm2(q * 0.011 + vec2<f32>(4.0, 1.0), 4), 3.0) * 14.0 * smoothstep(45.0, 110.0, ax);
    let ridge_d = ax + fbm2(q * 0.003, 3) * 55.0 - max(z - 40.0, 0.0) * 0.42;
    let ridge_t = smoothstep(175.0, 360.0, ridge_d);
    let ridges = 92.0 + 92.0 * ridged_fbm2(q * 0.0031 + vec2<f32>(1.3, 5.9), 5) + fbm2(q * 0.012, 3) * 6.0;
    var high = mix(plateau, max(plateau, ridges), ridge_t);

    // montanhas ao norte (de onde o rio sai por uma garganta)
    let north_t = smoothstep(-480.0, -760.0, z + fbm2(q * 0.003, 3) * 90.0);
    let mtn_n = 120.0 + 270.0 * ridged_fbm2(q * 0.0021 + vec2<f32>(7.1, 3.3), 5);
    high = mix(high, max(high, mtn_n), north_t);

    // canal do rio no platô (leito ~50 m no lip, sobe 1,6 m até z = -450) e garganta além
    let rx = hm_river_x(z);
    let rd = abs(p.x - rx);
    let half_w = RIVER_WIDTH * 0.5;
    let upstream = max(-(z + 450.0), 0.0);
    let far_lip = smoothstep(-184.0, -200.0, z);
    let bed = RIVER_BED + clamp(-(z - CLIFF_Z), 0.0, 275.0) * 0.0058 + upstream * 0.11
        - 1.1 * (1.0 - smoothstep(0.0, half_w, rd))
        + (perlin2(vec2<f32>(z * 0.07, p.x * 0.12)) * 0.35 + perlin2(p * 0.3) * 0.12) * far_lip;
    let bank_noise = (perlin2(vec2<f32>(z * 0.045, 2.0)) * 2.6 + perlin2(vec2<f32>(z * 0.16, 5.0)) * 1.0) * far_lip;
    let bank_w = 8.5 + perlin2(vec2<f32>(z * 0.03, 8.0)) * 3.0;
    let bank = smoothstep(half_w - 1.0, half_w + bank_w + upstream * 0.05, rd + bank_noise);
    // o rio corre num vale raso (margens baixas), não numa vala
    let valley = bed + 3.2 + pow(max(rd - half_w - 1.0, 0.0), 1.25) * 0.12 + perlin2(p * 0.04) * 0.8 * far_lip;
    let high_v = mix(high, min(high, valley), smoothstep(-174.0, -180.0, z) * (1.0 - gw0(z)));
    let chan = mix(bed, high_v, bank);
    let gorge = mix(bed, bed + max(rd - half_w, 0.0) * mix(0.9, 1.6, smoothstep(-450.0, -650.0, z)), bank);
    let gw = gw0(z);
    let carved = mix(chan, min(high, gorge), gw);
    let chan_t = smoothstep(-160.0, -178.0, z);   // não corta o vale baixo
    high = mix(high, min(high, carved), chan_t);

    // ---- paredão (headwall, quase vertical perto do lip) e paredes laterais ------------------
    let t_head = clamp((dn + face_w) / face_w, 0.0, 1.0);
    let x_wall = 222.0 + max(z - 40.0, 0.0) * 0.42 + fbm2(q * 0.004, 4) * 38.0;
    let ds = ax - x_wall;
    let side_w = 60.0 + max(z, 0.0) * 0.1;
    let t_side = smoothstep(-0.25 * side_w, side_w, ds);
    var h = mix(low, high, max(t_head, t_side));

    // ---- montanhas distantes ao sul e anel na borda do terreno -----------------------------
    let south_t = smoothstep(520.0, 920.0, z + fbm2(q * 0.003, 3) * 120.0);
    let mtn_s = 150.0 + 250.0 * ridged_fbm2(q * 0.0022 + vec2<f32>(3.7, 1.1), 5);
    h = mix(h, max(h, mtn_s), south_t);
    let edge = max(abs(p.x), abs(z)) + fbm2(q * 0.004, 3) * 60.0;
    let edge_t = smoothstep(800.0, 1010.0, edge);
    let mtn_e = 160.0 + 240.0 * ridged_fbm2(q * 0.0026 + vec2<f32>(9.4, 6.2), 5);
    h = mix(h, max(h, mtn_e), edge_t);

    // ---- máscaras -----------------------------------------------------------------------------
    var o: HmLayout;
    o.h = h;
    let lake_mask = smoothstep(0.92, 1.08, e2);
    let flats = max(1.0 - smoothstep(MIRROR_FLAT_RADIUS, MIRROR_FLAT_RADIUS + 14.0, length(p - MIRROR_BASE_XZ)),
                    1.0 - smoothstep(SPHERES_FLAT_RADIUS, SPHERES_FLAT_RADIUS + 14.0, length(p - SPHERES_CENTER_XZ)));
    let lip_zone = (1.0 - smoothstep(16.0, 26.0, ax)) * (1.0 - smoothstep(8.0, 20.0, abs(dn + 2.0)));
    let river_zone = (1.0 - smoothstep(half_w + 3.0, half_w + 14.0, rd)) * smoothstep(-165.0, -185.0, z);
    let far_mtn = max(north_t, max(south_t, edge_t));
    o.detail = lake_mask * (1.0 - flats) * (1.0 - lip_zone) * (1.0 - river_zone * 0.85) * (1.0 - spit_t) * (1.0 - head_t * 0.6);
    // estratos: paredões e paredes do cânion (não perto do lip, não no lago); leves nas montanhas
    let headwall = (1.0 - smoothstep(25.0, 70.0, abs(dn))) * (1.0 - smoothstep(150.0, 230.0, ax));
    let patchy = mix(smoothstep(-0.3, 0.35, fbm2(p * 0.0035 + vec2<f32>(11.0, 3.0), 3)), 1.0, headwall);
    o.terrace = (1.0 - lip_zone) * smoothstep(0.98, 1.1, e2) * (1.0 - river_zone) * (1.0 - 0.7 * far_mtn) * patchy;
    // amplitude das ravinas: maior nas montanhas
    let mountain = max(ridge_t, far_mtn);
    o.relief = mix(2.2, 11.0, mountain) * (0.5 + 0.5 * smoothstep(15.0, 60.0, h));
    return o;
}

@compute @workgroup_size(8, 8)
fn hm_base(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hm_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let p = hm_texel_pos(vec2<i32>(gid.xy), dims);
    let l = hm_layout(p);
    textureStore(hm_out, vec2<i32>(gid.xy), vec4<f32>(l.h, l.detail, l.terrace, l.relief));
}

// ---------------------------------------------------------------------------------------------
// Erosão aparente: ruído direcional (Clay John, "eroded terrain noise"). Listras alinhadas ao
// declive viram ravinas que se ramificam somando oitavas com a direção corrigida pela derivada.

fn hm_erosion(p: vec2<f32>, dir: vec2<f32>) -> vec3<f32> {
    let ip = floor(p);
    let fp = fract(p);
    var va = vec3<f32>(0.0);
    var wt = 0.0;
    for (var i = -2; i <= 1; i = i + 1) {
        for (var j = -2; j <= 1; j = j + 1) {
            let o = vec2<f32>(f32(i), f32(j));
            let hh = hash22(ip - o) * 0.5;
            let pp = fp + o - hh;
            let d = dot(pp, pp);
            let w = exp(-d * 2.0);
            wt += w;
            let mag = dot(pp, dir) * TAU;
            va += vec3<f32>(cos(mag), -sin(mag) * dir) * w;
        }
    }
    return va / wt;
}

// Terraços irregulares (estratos horizontais): degraus de 6–11 m.
fn hm_terrace(h: f32, p: vec2<f32>) -> f32 {
    let stepn = 8.5 + perlin2(p * 0.0035 + vec2<f32>(2.0, 8.0)) * 2.5;
    let off = perlin2(p * 0.006) * 2.5;
    let k = (h + off) / stepn;
    let fl = floor(k);
    let fr = k - fl;
    // borda superior quase vertical, patamar levemente inclinado
    let s = pow(smoothstep(0.0, 1.0, fr), 3.2);
    return (fl + mix(s, fr, 0.18)) * stepn - off;
}

@compute @workgroup_size(8, 8)
fn hm_detail(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hm_height_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let i = vec2<i32>(gid.xy);
    let p = hm_texel_pos(i, dims);
    let b = hm_load(i);
    var h = b.x;
    let detail = b.y;
    let terrace = b.z;
    let relief = b.w;

    // gradiente da forma macro (diferenças centrais em 3 m, suavizado)
    let gx = (hm_load(i + vec2<i32>(3, 0)).x - hm_load(i - vec2<i32>(3, 0)).x) / 6.0;
    let gz = (hm_load(i + vec2<i32>(0, 3)).x - hm_load(i - vec2<i32>(0, 3)).x) / 6.0;
    let g = vec2<f32>(gx, gz);
    let slope = length(g);

    // ravinas: só em encostas, mais fortes no alto
    if (detail > 0.001) {
        // paredões quase verticais ficam com os terraços (ravina em face vertical vira buraco)
        let steep = smoothstep(0.08, 0.7, slope) * (1.0 - smoothstep(1.6, 3.5, slope));
        var dir = vec2<f32>(g.y, -g.x) / (slope + 1e-4);
        var acc = vec3<f32>(0.0);
        var a = 1.0;
        var f = 1.0 / 46.0;
        for (var o = 0; o < 6; o = o + 1) {
            let er = hm_erosion(p * f, dir + vec2<f32>(acc.z, -acc.y) * 0.9);
            acc += er * a * vec3<f32>(1.0, f * 40.0, f * 40.0);
            a *= 0.46;
            f *= 2.0;
        }
        // vales mais lisos (sedimento), cristas mais recortadas
        let valley = smoothstep(-0.4, 0.5, acc.x);
        h += acc.x * relief * detail * steep * mix(0.55, 1.0, valley);
    }

    // estratos nos paredões e paredes do cânion
    if (terrace > 0.001) {
        let steep_t = smoothstep(0.55, 1.4, slope);
        h = mix(h, hm_terrace(h, p), terrace * steep_t * smoothstep(8.0, 20.0, h));
    }

    // micro relevo (rochas soltas, montículos); suave no lago
    h += fbm2(p * 0.085 + vec2<f32>(5.0, 3.0), 3) * 0.35 * detail;

    // restrições exatas (outros módulos dependem delas)
    let dm = length(p - MIRROR_BASE_XZ);
    h = mix(h, 1.7, 1.0 - smoothstep(MIRROR_FLAT_RADIUS - 3.0, MIRROR_FLAT_RADIUS, dm));
    let dsph = length(p - SPHERES_CENTER_XZ);
    h = mix(h, 1.2, 1.0 - smoothstep(SPHERES_FLAT_RADIUS - 3.0, SPHERES_FLAT_RADIUS, dsph));
    textureStore(hm_height_out, i, vec4<f32>(h, 0.0, 0.0, 0.0));
}

// ---------------------------------------------------------------------------------------------
// Derivados: normal, AO de horizonte, curvatura e splat de materiais.

fn hm_h(i: vec2<i32>) -> f32 {
    return hm_load(i).x;
}

@compute @workgroup_size(8, 8)
fn hm_derive(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(hm_normal_out);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let i = vec2<i32>(gid.xy);
    let p = hm_texel_pos(i, dims);
    let h = hm_h(i);

    // normal (Sobel 3×3, 1 m)
    let h00 = hm_h(i + vec2<i32>(-1, -1));
    let h10 = hm_h(i + vec2<i32>(0, -1));
    let h20 = hm_h(i + vec2<i32>(1, -1));
    let h01 = hm_h(i + vec2<i32>(-1, 0));
    let h21 = hm_h(i + vec2<i32>(1, 0));
    let h02 = hm_h(i + vec2<i32>(-1, 1));
    let h12 = hm_h(i + vec2<i32>(0, 1));
    let h22 = hm_h(i + vec2<i32>(1, 1));
    let dx = ((h20 + 2.0 * h21 + h22) - (h00 + 2.0 * h01 + h02)) / 8.0;
    let dz = ((h02 + 2.0 * h12 + h22) - (h00 + 2.0 * h10 + h20)) / 8.0;
    let n = normalize(vec3<f32>(-dx, 1.0, -dz));

    // AO de horizonte: 8 direções, passos crescentes até ~120 m
    var vis = 0.0;
    for (var d = 0; d < 8; d = d + 1) {
        let ang = f32(d) * (TAU / 8.0) + 0.39;
        let dv = vec2<f32>(cos(ang), sin(ang));
        var max_t = 0.0;
        var dist = 1.5;
        for (var s = 0; s < 11; s = s + 1) {
            let hs = hm_h(i + vec2<i32>(round(dv * dist)));
            max_t = max(max_t, (hs - h) / dist);
            dist *= 1.55;
        }
        // seno do ângulo do horizonte
        vis += 1.0 - max_t / sqrt(1.0 + max_t * max_t);
    }
    let ao = clamp(vis / 8.0, 0.0, 1.0);

    // curvatura (laplaciano em 2 escalas): > 0 côncavo (ravina), < 0 convexo (crista)
    let c2 = (hm_h(i + vec2<i32>(2, 0)) + hm_h(i - vec2<i32>(2, 0)) + hm_h(i + vec2<i32>(0, 2)) + hm_h(i - vec2<i32>(0, 2))) * 0.25 - h;
    let c8 = (hm_h(i + vec2<i32>(8, 0)) + hm_h(i - vec2<i32>(8, 0)) + hm_h(i + vec2<i32>(0, 8)) + hm_h(i - vec2<i32>(0, 8))) * 0.25 - h;
    let curv = clamp(c2 * 0.6 + c8 * 0.12, -1.0, 1.0);

    textureStore(hm_normal_out, i, vec4<f32>(n.x, n.z, ao, curv));

    // ---- splat (macro, 1 m): r grama/musgo, g areia, b cascalho, a umidade; rocha = resto ----
    let slope = 1.0 - n.y;
    let nz = fbm2(p * 0.03, 3);
    let nz2 = fbm2(p * 0.11 + vec2<f32>(7.0, 1.0), 2);
    let ax = abs(p.x);
    let convex = -curv;

    let lowland = 1.0 - smoothstep(60.0, 140.0, h);
    var rock = smoothstep(0.27 + lowland * 0.08, 0.43 + lowland * 0.1, slope + nz * 0.07 + convex * 0.25);
    rock = max(rock, smoothstep(150.0, 230.0, h + nz * 40.0) * smoothstep(0.08, 0.25, slope));
    rock = max(rock, smoothstep(0.05, 0.25, convex) * smoothstep(0.12, 0.25, slope));

    let e = length((p - LAKE_CENTER) / LAKE_RADII);
    let dir = normalize(p - LAKE_CENTER + vec2<f32>(1e-3));
    let sw = clamp(0.5 + 0.5 * dot(dir, normalize(vec2<f32>(-1.0, 1.0))), 0.0, 1.0);
    let beach = smoothstep(0.35, 0.85, sw);
    // areia: praias, restinga, fundo raso
    let sand_top = mix(0.35, 3.4, beach) + nz * 0.8;
    var sand = (1.0 - smoothstep(sand_top, sand_top + mix(0.6, 1.8, beach), h)) * smoothstep(1.5, 1.0, e);
    let spit = 1.0 - smoothstep(14.0, 26.0, hm_sd_capsule(p, vec2<f32>(-46.0, 35.0), vec2<f32>(-205.0, 44.0)));
    sand = max(sand, spit * (1.0 - smoothstep(1.6, 3.0, h)));
    sand *= 1.0 - smoothstep(0.25, 0.45, slope);

    // cascalho: tálus no pé dos paredões, leito/margens do rio, poço, encostas médias, promontório do espelho
    let cz = hm_cliff_z(p.x);
    let dn = cz - p.y;
    let talus = smoothstep(-70.0, -14.0, dn) * (1.0 - smoothstep(-2.0, 2.0, dn)) * smoothstep(0.05, 0.3, slope);
    let rd = abs(p.x - hm_river_x(p.y));
    let river = (1.0 - smoothstep(RIVER_WIDTH * 0.5 + 1.0, RIVER_WIDTH * 0.5 + 8.0, rd)) * smoothstep(-172.0, -182.0, p.y);
    let pool = 1.0 - smoothstep(0.9, 1.6, length((p - HM_IMPACT) / HM_POOL_R));
    let headland = (1.0 - smoothstep(10.0, 24.0, hm_sd_capsule(p, vec2<f32>(86.0, -20.0), vec2<f32>(205.0, -8.0))))
        * smoothstep(MIRROR_FLAT_RADIUS - 2.0, MIRROR_FLAT_RADIUS + 6.0, length(p - MIRROR_BASE_XZ));
    var gravel = max(max(talus, river), max(pool, headland * 0.7));
    gravel = max(gravel, smoothstep(0.16, 0.3, slope + nz2 * 0.08) * (1.0 - rock) * 0.8);
    gravel = max(gravel, smoothstep(0.35, 0.8, curv * 3.0) * smoothstep(0.08, 0.2, slope) * 0.6);
    // fundo do lago: areia no raso, cascalho/lodo no fundo e perto das margens rochosas
    let under = smoothstep(0.3, -1.0, h);
    sand = mix(sand, max(sand, 0.65 + nz * 0.3), under * beach);
    gravel = mix(gravel, max(gravel, 0.55 - nz * 0.3), under * (1.0 - beach));

    // umidade: spray da cachoeira, rio, linha d'água do lago
    let d_fall = length(p - vec2<f32>(0.0, -170.0));
    // spray real: base da queda e a face logo atrás da lâmina
    var wet = 1.0 - smoothstep(10.0, 30.0 + nz * 8.0, d_fall);
    wet = max(wet, (1.0 - smoothstep(16.0, 26.0, ax)) * smoothstep(-20.0, 0.0, dn) * (1.0 - smoothstep(0.0, 4.0, dn)));
    wet = max(wet, river);
    wet = max(wet, (1.0 - smoothstep(0.15, 0.9 + nz * 0.3, h)) * smoothstep(-0.5, 0.0, h));
    wet = max(wet, under);

    // grama: o que sobra em terreno não íngreme; musgo nas ravinas úmidas
    var grass = (1.0 - rock) * (1.0 - smoothstep(0.3, 0.42, slope));
    grass *= smoothstep(0.85, 1.6, h + nz * 0.5);
    grass = max(grass * (1.0 - smoothstep(170.0, 260.0, h + nz * 40.0)), wet * (1.0 - rock) * 0.5 * (1.0 - under));

    // normaliza: grama/areia/cascalho dividem o que não é rocha (o resto vira terra/cascalho)
    let soft = max(1.0 - rock, 0.0);
    let gs = clamp(sand, 0.0, 1.0);
    let gg0 = gravel * (1.0 - gs);
    let gr = clamp(grass, 0.0, 1.0) * (1.0 - gs) * (1.0 - gg0 * 0.7);
    let gg = gg0 + max(1.0 - (gs + gg0 + gr), 0.0);
    let wsplat = vec3<f32>(gr, gs, gg) / max(gs + gg + gr, 1e-3) * soft;
    textureStore(hm_splat_out, i, vec4<f32>(wsplat, clamp(wet, 0.0, 1.0)));
}
