// Geração procedural dos materiais do terreno (dono: terrain). 5 layers tileáveis (repeat):
//   0 rocha estratificada · 1 musgo/grama · 2 areia com seixos · 3 rocha molhada escura · 4 cascalho/terra
// Cada layer é um módulo separado (materials.rs prefixa `const MG_LAYER: u32`): shaders menores.
// Saída em buffers (u32 empacotado) copiados para as texturas: albedo rgba8 sRGB, normal rgba8
// (xy normal em espaço tangente, z AO, w rugosidade) e altura r8 (POM). mg_generate gera o mip 0 por
// tiles; mg_downsample gera cada mip a partir do anterior (albedo em linear, normal renormalizada
// com rugosidade de Toksvig). Todo ruído é periódico em [0,1)² (frequências inteiras).

struct MgParams {
    origin: vec2<u32>,    // texel inicial do tile no mip de destino
    size: vec2<u32>,      // tamanho do tile
    mip_size: u32,        // lado do mip de destino
    layer: u32,
    pitch_rgba: u32,      // u32 por linha nos buffers de albedo/normal
    pitch_h: u32,         // u32 por linha no buffer de altura (4 texels por u32)
    base_res: f32,        // lado do mip 0 (controle de oitavas)
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(2) @binding(0) var<uniform> mg: MgParams;
@group(2) @binding(1) var<storage, read_write> mg_albedo: array<u32>;
@group(2) @binding(2) var<storage, read_write> mg_normal: array<u32>;
@group(2) @binding(3) var<storage, read_write> mg_height: array<u32>;
@group(2) @binding(4) var mg_src_albedo: texture_2d_array<f32>;   // mip anterior (view sRGB: lê linear)
@group(2) @binding(5) var mg_src_normal: texture_2d_array<f32>;
@group(2) @binding(6) var mg_src_height: texture_2d_array<f32>;

// ---------------------------------------------------------------------------------------------
// Ruídos periódicos

fn mg_wrap(i: vec2<i32>, period: vec2<i32>) -> vec2<i32> {
    return ((i % period) + period) % period;
}

fn mg_hu(i: vec2<i32>, period: vec2<i32>, seed: u32) -> u32 {
    let w = mg_wrap(i, period);
    return pcg3d(vec3<u32>(bitcast<vec2<u32>>(w), seed * 0x9E3779B9u + 17u)).x;
}

fn mg_hf(i: vec2<i32>, period: vec2<i32>, seed: u32) -> f32 {
    return f32(mg_hu(i, period, seed)) * U32_TO_UNIT;
}

fn mg_u2f(h: u32) -> f32 {
    return f32(h) * U32_TO_UNIT;
}

/// Value noise periódico em [0,1].
fn mg_value(p: vec2<f32>, period: vec2<i32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mg_hf(i, period, seed);
    let b = mg_hf(i + vec2<i32>(1, 0), period, seed);
    let c = mg_hf(i + vec2<i32>(0, 1), period, seed);
    let d = mg_hf(i + vec2<i32>(1, 1), period, seed);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn mg_grad(i: vec2<i32>, period: vec2<i32>, seed: u32) -> vec2<f32> {
    let a = mg_hf(i, period, seed) * TAU;
    return vec2<f32>(cos(a), sin(a));
}

/// Perlin periódico em ~[-1,1].
fn mg_perlin(p: vec2<f32>, period: vec2<i32>, seed: u32) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = quintic2(f);
    let va = dot(mg_grad(i, period, seed), f);
    let vb = dot(mg_grad(i + vec2<i32>(1, 0), period, seed), f - vec2<f32>(1.0, 0.0));
    let vc = dot(mg_grad(i + vec2<i32>(0, 1), period, seed), f - vec2<f32>(0.0, 1.0));
    let vd = dot(mg_grad(i + vec2<i32>(1, 1), period, seed), f - vec2<f32>(1.0, 1.0));
    return mix(mix(va, vb, u.x), mix(vc, vd, u.x), u.y) * 1.41421356;
}

/// fBm periódico: `uv` em [0,1), frequência base inteira, oitavas dobram a frequência.
fn mg_fbm(uv: vec2<f32>, freq: vec2<i32>, octaves: i32, gain: f32, seed: u32) -> f32 {
    var f = freq;
    var amp = 0.5;
    var sum = 0.0;
    var norm = 0.0;
    for (var o = 0; o < octaves; o = o + 1) {
        sum += amp * mg_perlin(uv * vec2<f32>(f), f, seed + u32(o) * 7u);
        norm += amp;
        f = f * 2;
        amp *= gain;
    }
    return sum / max(norm, 1e-4);
}

/// fBm ridged periódico em [0,1].
fn mg_ridged(uv: vec2<f32>, freq: vec2<i32>, octaves: i32, seed: u32) -> f32 {
    var f = freq;
    var amp = 0.5;
    var sum = 0.0;
    var norm = 0.0;
    var prev = 1.0;
    for (var o = 0; o < octaves; o = o + 1) {
        var n = 1.0 - abs(mg_perlin(uv * vec2<f32>(f), f, seed + u32(o) * 13u));
        n = n * n;
        sum += amp * n * prev;
        norm += amp;
        prev = clamp(n * 1.5, 0.0, 1.0);
        f = f * 2;
        amp *= 0.5;
    }
    return sum / max(norm, 1e-4);
}

struct MgCell {
    f1: f32,
    f2: f32,
    id: u32,
    off: vec2<f32>,   // vetor do ponto até o centro da célula mais próxima
};

/// Worley periódico (F1, F2, id da célula mais próxima).
fn mg_worley(p: vec2<f32>, period: vec2<i32>, seed: u32, jitter: f32) -> MgCell {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    var c: MgCell;
    c.f1 = 8.0;
    c.f2 = 8.0;
    c.id = 0u;
    c.off = vec2<f32>(0.0);
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let o = vec2<i32>(x, y);
            let h = mg_hu(i + o, period, seed);
            let jp = vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) * (1.0 / 65535.0);
            let r = vec2<f32>(o) + mix(vec2<f32>(0.5), jp, jitter) - f;
            let d = dot(r, r);
            if (d < c.f1) {
                c.f2 = c.f1;
                c.f1 = d;
                c.id = h;
                c.off = r;
            } else if (d < c.f2) {
                c.f2 = d;
            }
        }
    }
    c.f1 = sqrt(c.f1);
    c.f2 = sqrt(c.f2);
    return c;
}

/// Oitavas até ~2 texels para uma frequência base.
fn mg_oct(res: f32, base: f32) -> i32 {
    return clamp(i32(floor(log2(max(res / (base * 2.0), 1.0)))), 1, 11);
}

struct MgOut {
    albedo: vec3<f32>,   // linear
    height: f32,         // 0..1
    rough: f32,
    ao: f32,
};

// ---------------------------------------------------------------------------------------------
// 0. Rocha estratificada: camadas (bandas em v) de dureza e cor diferentes, juntas verticais,
//    pites, liquens. Nos paredões (triplanar lateral) v = altura do mundo: estratos horizontais.

fn mg_rock_shape(uv: vec2<f32>, res: f32, seed: u32, smooth_k: f32) -> MgOut {
    let oc = mg_oct(res, 6.0);
    let w = vec2<f32>(mg_fbm(uv, vec2<i32>(3), 4, 0.5, seed + 1u), mg_fbm(uv, vec2<i32>(3), 4, 0.5, seed + 2u)) * 0.05;
    let q = uv + w;
    // estratos: 6 bandas por tile, espessura irregular
    let bv = q.y * 3.0 + mg_fbm(q, vec2<i32>(2, 1), 3, 0.5, seed + 3u) * 0.35;
    let bi = floor(bv);
    let bf = bv - bi;
    let band = i32(bi);
    let bh = mg_hf(vec2<i32>(band, 0), vec2<i32>(3, 1), seed + 4u);
    let bh2 = mg_hf(vec2<i32>(band, 1), vec2<i32>(3, 1), seed + 5u);
    // perfil da camada: topo arredondado, base recuada (camadas mais duras saltam mais)
    let lip = smoothstep(0.0, 0.1 + 0.1 * bh2, bf) * (1.0 - 0.65 * smoothstep(0.78, 1.0, bf));
    // juntas verticais deslocadas por camada
    let jc = mg_worley(vec2<f32>(q.x * 7.0 + bh * 17.0, q.y * 3.0), vec2<i32>(7, 3), seed + 6u, 0.9);
    let joint = (1.0 - smoothstep(0.0, 0.07, jc.f2 - jc.f1)) * step(0.25, bh2);
    // relevo fino
    let fine = mg_fbm(q, vec2<i32>(6), oc, 0.56, seed + 7u);
    let rid = mg_ridged(q, vec2<i32>(4), max(oc - 1, 1), seed + 8u);
    let grain = mg_fbm(q, vec2<i32>(96), max(oc - 4, 1), 0.5, seed + 9u);
    // pites (dissolução)
    let pc = mg_worley(q * 26.0, vec2<i32>(26), seed + 10u, 1.0);
    let pit = (1.0 - smoothstep(0.08, 0.3, pc.f1)) * step(0.72, mg_u2f(pc.id));

    var o: MgOut;
    o.height = clamp(0.42 + lip * (0.16 + 0.22 * bh) + fine * 0.16 * smooth_k + rid * 0.12 * smooth_k
        + grain * 0.04 * smooth_k - joint * 0.32 - pit * 0.1, 0.0, 1.0);
    // cor por camada: cinza, ocre, avermelhada, escura
    let c_grey = vec3<f32>(0.24, 0.22, 0.20);
    let c_ochre = vec3<f32>(0.30, 0.23, 0.15);
    let c_red = vec3<f32>(0.28, 0.18, 0.13);
    let c_dark = vec3<f32>(0.15, 0.14, 0.13);
    var col = mix(c_grey, c_ochre, smoothstep(0.3, 0.7, bh) * 0.7);
    col = mix(col, c_red, smoothstep(0.75, 0.9, bh2) * 0.45);
    col = mix(col, c_dark, smoothstep(0.85, 0.97, bh) * 0.4);
    // variação, oxidação escorrendo (ao longo de v), juntas e pites escuros
    let stain = mg_fbm(vec2<f32>(q.x, q.y * 0.25), vec2<i32>(12, 1), 4, 0.5, seed + 11u);
    col *= 0.82 + 0.36 * (fine * 0.5 + 0.5);
    col = mix(col, col * vec3<f32>(0.75, 0.68, 0.62), smoothstep(0.1, 0.5, stain) * 0.6);
    col *= 1.0 - joint * 0.3 - pit * 0.3;
    // líquen nas partes salientes
    let lic = mg_value(q * 22.0, vec2<i32>(22), seed + 12u) * mg_value(q * 7.0, vec2<i32>(7), seed + 13u);
    let lichen = smoothstep(0.32, 0.45, lic) * smoothstep(0.45, 0.7, o.height);
    col = mix(col, mix(vec3<f32>(0.40, 0.40, 0.36), vec3<f32>(0.30, 0.32, 0.17), step(0.5, bh2)), lichen * 0.35);
    o.albedo = col;
    o.rough = clamp(0.9 + grain * 0.06 - lichen * 0.03, 0.86, 1.0);
    o.ao = clamp(1.0 - joint * 0.6 - pit * 0.45 - (1.0 - lip) * 0.18, 0.0, 1.0);
    return o;
}

fn mg_rock(uv: vec2<f32>, res: f32) -> MgOut {
    return mg_rock_shape(uv, res, 100u, 1.0);
}

// 3. Rocha molhada escura: mesma família, arredondada pela água, escura, algas e filetes brilhantes.
fn mg_wet_rock(uv: vec2<f32>, res: f32) -> MgOut {
    var o = mg_rock_shape(uv + vec2<f32>(0.37, 0.61), res, 300u, 0.55);
    let oc = mg_oct(res, 8.0);
    // filetes de água (ao longo de v) e algas
    let streak = mg_fbm(vec2<f32>(uv.x, uv.y * 0.2), vec2<i32>(24, 1), 4, 0.55, 301u);
    let film = smoothstep(0.05, 0.45, streak);
    let algae = smoothstep(0.1, 0.6, mg_fbm(uv, vec2<i32>(5), oc, 0.55, 302u)) * (1.0 - smoothstep(0.55, 0.8, o.height));
    var col = o.albedo * vec3<f32>(0.32, 0.33, 0.32);
    col = mix(col, vec3<f32>(0.035, 0.055, 0.025), algae * 0.8);
    col = mix(col, col * 0.7, film * 0.5);
    o.albedo = col;
    o.rough = clamp(mix(0.64, 0.5, film) + algae * 0.08, 0.5, 1.0);
    return o;
}

// ---------------------------------------------------------------------------------------------
// 1. Musgo / grama: solo escuro, almofadas de musgo, folhas de grama e palha espalhadas.

fn mg_blades(uv: vec2<f32>, freq: i32, seed: u32) -> vec2<f32> {
    let p = uv * f32(freq);
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    var best = 0.0;
    var tone = 0.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let o = vec2<i32>(x, y);
            let h = mg_hu(i + o, vec2<i32>(freq), seed);
            let h2 = pcg(h);
            let c = vec2<f32>(o) + vec2<f32>(f32(h & 0xffffu), f32(h >> 16u)) * (1.0 / 65535.0) - f;
            let ang = mg_u2f(h2) * TAU;
            let d = vec2<f32>(cos(ang), sin(ang));
            let len = 0.35 + 0.35 * mg_u2f(pcg(h2));
            let t = clamp(dot(-c, d), -len, len);
            let dist = length(-c - d * t);
            let width = 0.035 + 0.03 * mg_u2f(pcg(h2 + 1u));
            var w = 1.0 - smoothstep(0.0, width, dist);
            w *= 1.0 - pow(abs(t) / len, 2.0);
            if (w > best) {
                best = w;
                tone = mg_u2f(pcg(h2 ^ 0x5bd1e995u));
            }
        }
    }
    return vec2<f32>(best, tone);
}

fn mg_grass(uv: vec2<f32>, res: f32) -> MgOut {
    let oc = mg_oct(res, 8.0);
    let soil_n = mg_fbm(uv, vec2<i32>(8), oc, 0.55, 401u);
    let cl = mg_worley(uv * 9.0, vec2<i32>(9), 402u, 1.0);
    let patches = mg_fbm(uv, vec2<i32>(3), 4, 0.5, 406u);
    let cushion = clamp((1.0 - smoothstep(0.1, 1.1, cl.f1)) * 0.5 + 0.55 + patches * 0.6, 0.0, 1.0);
    let moss_n = mg_fbm(uv, vec2<i32>(32), max(oc - 2, 1), 0.6, 403u);
    let b1 = mg_blades(uv, 36, 404u);
    let b2 = mg_blades(uv, 68, 405u);
    let blade = max(b1.x, b2.x * 0.9) * 0.8;
    let btone = select(b2.y, b1.y, b1.x >= b2.x * 0.9);

    let soil = vec3<f32>(0.085, 0.065, 0.045) * (0.8 + 0.4 * (soil_n * 0.5 + 0.5));
    let moss_a = vec3<f32>(0.070, 0.105, 0.032);
    let moss_b = vec3<f32>(0.140, 0.160, 0.060);
    let moss = mix(moss_a, moss_b, smoothstep(-0.3, 0.6, moss_n)) * (0.9 + 0.2 * mg_u2f(pcg(cl.id)));
    let green = vec3<f32>(0.10, 0.19, 0.04);
    let straw = vec3<f32>(0.32, 0.27, 0.13);
    let blade_col = mix(green, straw, smoothstep(0.55, 0.95, btone));

    var o: MgOut;
    let m = smoothstep(0.25, 0.6, cushion + moss_n * 0.2);
    var col = mix(soil, moss, m);
    col = mix(col, blade_col, blade * 0.9);
    o.albedo = col;
    o.height = clamp(0.3 + patches * 0.18 + cushion * 0.12 + moss_n * 0.08 + blade * 0.3, 0.0, 1.0);
    o.rough = clamp(0.93 - blade * 0.05 + soil_n * 0.03, 0.86, 1.0);
    o.ao = clamp(0.55 + 0.45 * smoothstep(0.1, 0.7, o.height), 0.0, 1.0);
    return o;
}

// ---------------------------------------------------------------------------------------------
// 2. Areia com seixos: grão fino, marcas de ondulação, seixos arredondados de várias cores.

fn mg_pebbles(uv: vec2<f32>, freq: i32, seed: u32, density: f32) -> vec4<f32> {
    // (altura do domo, máscara, tom, contato)
    let c = mg_worley(uv * f32(freq), vec2<i32>(freq), seed, 0.85);
    let h = c.id;
    let present = step(1.0 - density, mg_u2f(pcg(h)));
    // seixo elíptico: distorce o offset por um eixo aleatório
    let ang = mg_u2f(pcg(h ^ 0x27d4eb2du)) * PI;
    let ax = vec2<f32>(cos(ang), sin(ang));
    let r = vec2<f32>(dot(c.off, ax), dot(c.off, vec2<f32>(-ax.y, ax.x)) * 1.45);
    let rad = 0.3 + 0.14 * mg_u2f(pcg(h ^ 0x165667b1u));
    let d = length(r) / rad;
    let dome = sqrt(max(1.0 - d * d, 0.0)) * present;
    let mask = (1.0 - smoothstep(0.92, 1.0, d)) * present;
    let contact = (1.0 - smoothstep(1.0, 1.35, d)) * (1.0 - mask) * present;
    return vec4<f32>(dome, mask, mg_u2f(pcg(h ^ 0x9e3779b9u)), contact);
}

fn mg_pebble_color(t: f32) -> vec3<f32> {
    if (t < 0.3) {
        return vec3<f32>(0.26, 0.25, 0.24);       // cinza
    } else if (t < 0.55) {
        return vec3<f32>(0.33, 0.24, 0.16);       // marrom
    } else if (t < 0.75) {
        return vec3<f32>(0.10, 0.10, 0.10);       // basalto
    } else if (t < 0.9) {
        return vec3<f32>(0.52, 0.48, 0.42);       // quartzo claro
    }
    return vec3<f32>(0.36, 0.17, 0.12);           // jaspe avermelhado
}

fn mg_sand(uv: vec2<f32>, res: f32) -> MgOut {
    let oc = mg_oct(res, 16.0);
    let grain = mg_fbm(uv, vec2<i32>(128), max(oc - 3, 1), 0.65, 501u);
    let speck = mg_value(uv * 512.0, vec2<i32>(512), 502u);
    let warp = mg_fbm(uv, vec2<i32>(3), 3, 0.5, 503u);
    let ripple = sin((uv.x + uv.y * 0.35 + warp * 0.08) * TAU * 11.0) * 0.5 + 0.5;
    let big = mg_pebbles(uv, 9, 504u, 0.45);
    let small = mg_pebbles(uv, 23, 505u, 0.35);
    let use_big = big.y > 0.01;
    let peb = select(small, big, use_big);
    let tone_n = mg_fbm(uv, vec2<i32>(6), 3, 0.5, 506u);

    var sand_col = vec3<f32>(0.44, 0.37, 0.27) * (0.9 + 0.18 * tone_n);
    sand_col *= 0.92 + 0.12 * grain + 0.1 * (speck - 0.5);
    // minerais escuros espalhados
    sand_col = mix(sand_col, vec3<f32>(0.12, 0.11, 0.10), step(0.93, speck) * 0.6);
    let pcol = mg_pebble_color(peb.z) * (0.85 + 0.25 * mg_fbm(uv * 3.0, vec2<i32>(48), 3, 0.5, 507u));
    var o: MgOut;
    o.albedo = mix(sand_col * (1.0 - peb.w * 0.35), pcol, peb.y);
    let hs = 0.22 + ripple * 0.06 + grain * 0.03;
    o.height = clamp(max(hs, peb.x * select(0.55, 0.85, use_big) + 0.15 * peb.y), 0.0, 1.0);
    o.rough = mix(0.92 + grain * 0.04, 0.86 + 0.06 * peb.z, peb.y);
    o.ao = clamp(1.0 - peb.w * 0.55, 0.0, 1.0);
    return o;
}

// ---------------------------------------------------------------------------------------------
// 4. Cascalho / terra: terra batida com pedras angulosas em 3 escalas.

fn mg_gravel(uv: vec2<f32>, res: f32) -> MgOut {
    let oc = mg_oct(res, 8.0);
    let dirt_n = mg_fbm(uv, vec2<i32>(10), oc, 0.55, 601u);
    var height = 0.2 + dirt_n * 0.06;
    var col = vec3<f32>(0.19, 0.15, 0.11) * (0.85 + 0.3 * (dirt_n * 0.5 + 0.5));
    var ao = 1.0;
    var rough = 0.93;
    var freq = 14;
    for (var s = 0; s < 3; s = s + 1) {
        let c = mg_worley(uv * f32(freq), vec2<i32>(freq), 610u + u32(s), 0.9);
        let present = step(0.25 + 0.15 * f32(s), mg_u2f(pcg(c.id)));
        // pedras angulosas: borda pela diferença F2 - F1 (células de Voronoi)
        let edge = smoothstep(0.02, 0.22, c.f2 - c.f1);
        let top = edge * (0.75 + 0.25 * mg_u2f(pcg(c.id ^ 0x68e31da4u))) * present;
        let sh = 0.3 + top * (0.62 - 0.12 * f32(s));
        let t = mg_u2f(pcg(c.id ^ 0x1b56c4e9u));
        let scol = mix(vec3<f32>(0.30, 0.28, 0.26), vec3<f32>(0.38, 0.30, 0.22), t) * (0.6 + 0.5 * mg_u2f(pcg(c.id ^ 0xb5297a4du)));
        if (sh > height) {
            ao = min(ao, 1.0);
            col = mix(col, scol, smoothstep(0.0, 0.3, edge) * present);
            rough = mix(rough, 0.87, present);
            height = sh;
        } else {
            ao = min(ao, 1.0 - (1.0 - edge) * present * 0.3);
        }
        freq = freq * 2;
    }
    var o: MgOut;
    o.albedo = col;
    o.height = clamp(height, 0.0, 1.0);
    o.rough = rough;
    o.ao = clamp(ao * (0.6 + 0.4 * smoothstep(0.15, 0.6, height)), 0.0, 1.0);
    return o;
}

fn mg_eval(layer_unused: u32, uv: vec2<f32>, res: f32) -> MgOut {
    switch MG_LAYER {
        case 0u: { return mg_rock(uv, res); }
        case 1u: { return mg_grass(uv, res); }
        case 2u: { return mg_sand(uv, res); }
        case 3u: { return mg_wet_rock(uv, res); }
        default: { return mg_gravel(uv, res); }
    }
}

// Profundidade física do relevo (fração do tile) por layer: controla a força da normal.
fn mg_bump(layer: u32) -> f32 {
    switch layer {
        case 0u: { return 0.05; }
        case 1u: { return 0.02; }
        case 2u: { return 0.018; }
        case 3u: { return 0.04; }
        default: { return 0.03; }
    }
}

@compute @workgroup_size(16, 8)
fn mg_generate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let groups_x = (mg.size.x + 3u) / 4u;
    if (gid.x >= groups_x || gid.y >= mg.size.y) {
        return;
    }
    let res = f32(mg.mip_size);
    let ty = mg.origin.y + gid.y;
    let du = 1.0 / res;
    let bump = mg_bump(MG_LAYER) * res;
    var hv = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let lx = gid.x * 4u + k;
        if (lx < mg.size.x) {
            let tx = mg.origin.x + lx;
            let uv = (vec2<f32>(f32(tx), f32(ty)) + 0.5) / res;
            // centro + vizinhos (+u, +v) para a normal, num laço (o shader fica 3× menor)
            var s: MgOut;
            var hn = vec2<f32>(0.0);
            for (var e = 0u; e < 3u; e = e + 1u) {
                let off = vec2<f32>(select(0.0, du, e == 1u), select(0.0, du, e == 2u));
                let r = mg_eval(mg.layer, uv + off, mg.base_res);
                if (e == 0u) {
                    s = r;
                } else {
                    hn[e - 1u] = r.height;
                }
            }
            let n = normalize(vec3<f32>(-(hn.x - s.height) * bump, -(hn.y - s.height) * bump, 1.0));
            let idx = gid.y * mg.pitch_rgba + lx;
            mg_albedo[idx] = pack4x8unorm(vec4<f32>(linear_to_srgb(clamp(s.albedo, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0));
            mg_normal[idx] = pack4x8unorm(vec4<f32>(n.xy * 0.5 + 0.5, s.ao, s.rough));
            hv[k] = s.height;
        }
    }
    mg_height[gid.y * mg.pitch_h + gid.x] = pack4x8unorm(hv);
}

@compute @workgroup_size(16, 8)
fn mg_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
    let groups_x = (mg.size.x + 3u) / 4u;
    if (gid.x >= groups_x || gid.y >= mg.size.y) {
        return;
    }
    let layer = i32(mg.layer);
    let src_max = vec2<i32>(textureDimensions(mg_src_albedo)) - 1;
    let ty = i32(mg.origin.y + gid.y);
    var hv = vec4<f32>(0.0);
    for (var k = 0u; k < 4u; k = k + 1u) {
        let lx = gid.x * 4u + k;
        if (lx < mg.size.x) {
            let tx = i32(mg.origin.x + lx);
            let base = vec2<i32>(tx, ty) * 2;
            var a = vec3<f32>(0.0);
            var nsum = vec3<f32>(0.0);
            var ao = 0.0;
            var r2 = 0.0;
            var h = 0.0;
            for (var j = 0; j < 4; j = j + 1) {
                let c = min(base + vec2<i32>(j & 1, j >> 1), src_max);
                a += textureLoad(mg_src_albedo, c, layer, 0).rgb;
                let nn = textureLoad(mg_src_normal, c, layer, 0);
                nsum += decode_normal_xy(nn.xy);
                ao += nn.z;
                r2 += nn.w * nn.w;
                h += textureLoad(mg_src_height, c, layer, 0).r;
            }
            a *= 0.25;
            nsum *= 0.25;
            // Toksvig: normais divergentes -> mais rugosidade (evita brilho serrilhado de longe)
            let len = max(length(nsum), 1e-4);
            let rough = sqrt(clamp(r2 * 0.25 + (1.0 - len) * 1.6, 0.0, 1.0));
            let n = nsum / len;
            let idx = gid.y * mg.pitch_rgba + lx;
            mg_albedo[idx] = pack4x8unorm(vec4<f32>(linear_to_srgb(clamp(a, vec3<f32>(0.0), vec3<f32>(1.0))), 1.0));
            mg_normal[idx] = pack4x8unorm(vec4<f32>(n.xy * 0.5 + 0.5, ao * 0.25, rough));
            hv[k] = h * 0.25;
        }
    }
    mg_height[gid.y * mg.pitch_h + gid.x] = pack4x8unorm(hv);
}
