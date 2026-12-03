// Biblioteca da cachoeira (dono: waterfall). Vai entre o common.wgsl e cada shader do módulo
// (waterfall.wgsl, particles.wgsl, particles_sim.wgsl): parâmetros, partícula, trajetória da
// lâmina, perfil do rio, fases de espalhamento e arco-íris.

struct WfParams {
    counts: vec4<u32>,   // x partículas ativas, y subpassos, z flags (WF_FLAG_*), w frame
    init: vec4<u32>,     // x início do init, y quantidade, z semente, w 1 a cada N gotas vira névoa
    sim: vec4<f32>,      // x dt do frame, y tempo (com wrap), z tamanho das partículas, w alpha por densidade
    sheet: vec4<f32>,    // x camadas, y oitavas do ruído, z colunas da malha, w linhas da malha
    misc: vec4<f32>,     // x z inicial do rio, y z final do rio, z colunas do rio, w linhas do rio
    extra: vec4<f32>,    // x alpha da névoa por densidade, y passos da névoa volumétrica, z densidade dela, w livre
    river: array<vec4<f32>, 32>, // 64 pontos (centro x, nível y) do z inicial até o lip
};

@group(2) @binding(0) var<uniform> wf: WfParams;

// Partícula: 32 bytes.
struct Particle {
    pos: vec3<f32>,
    age: f32,
    vel: vec3<f32>,
    info: u32,           // bits 0-1 tipo, 2-9 luz do sol (sombra), 10-31 semente
};

const PT_DEAD: u32 = 0u;
const PT_FALL: u32 = 1u;
const PT_SPLASH: u32 = 2u;
const PT_MIST: u32 = 3u;

const WF_FLAG_MIST: u32 = 1u;
const WF_FLAG_RIVER: u32 = 2u;
const WF_FLAG_ENABLED: u32 = 4u;

/// Esta partícula vira névoa ao bater? (1 a cada N: a população de névoa fica limitada a ~30 mil
/// para o overdraw não explodir com milhões de partículas.)
fn wf_mist_candidate(idx: u32) -> bool {
    return wf_flag(WF_FLAG_MIST) && (idx % max(wf.init.w, 1u)) == 0u;
}

// lâmina: começa um pouco antes do lip (sobre o rio) e termina abaixo da água
const SHEET_T0: f32 = -0.3;
const SHEET_T1: f32 = 3.32;

// rio: velocidade longe e na borda (m/s), distância de aceleração (m)
const RIVER_S_FAR: f32 = 2.2;
const RIVER_S_LIP: f32 = 5.5;
const RIVER_ACCEL_L: f32 = 22.0;
const RIVER_HALF: f32 = 26.0; // meia largura da faixa desenhada (m)

fn wf_flag(bit: u32) -> bool {
    return (wf.counts.z & bit) != 0u;
}

fn wf_time() -> f32 {
    return wf.sim.y;
}

// ---- partícula -------------------------------------------------------------------------

fn pt_type(info: u32) -> u32 {
    return info & 3u;
}

fn pt_light(info: u32) -> f32 {
    return f32((info >> 2u) & 255u) / 255.0;
}

fn pt_seed(info: u32) -> u32 {
    return info >> 10u;
}

fn pt_pack(kind: u32, light: f32, seed: u32) -> u32 {
    let l = u32(clamp(light, 0.0, 1.0) * 255.0 + 0.5);
    return (kind & 3u) | (l << 2u) | ((seed & 0x3fffffu) << 10u);
}

/// Número pseudoaleatório [0,1) estável por (semente, canal).
fn pt_rand(seed: u32, k: u32) -> f32 {
    return f32(pcg(seed * 0x9E3779B9u + k * 0x85EBCA6Bu + 0x68E31DA4u)) * U32_TO_UNIT;
}

/// Vida (s) de respingo e névoa (a gota que cai vive até bater).
fn pt_life(kind: u32, seed: u32) -> f32 {
    let r = pt_rand(seed, 7u);
    if (kind == PT_SPLASH) {
        return 0.6 + 1.4 * r;
    }
    if (kind == PT_MIST) {
        return 4.0 + 5.5 * r;
    }
    return 8.0;
}

// ---- lâmina (trajetória balística a partir do lip) --------------------------------------

/// Velocidade horizontal (z) da lâmina: centro mais rápido (mais fundo), bordas grudam no paredão.
fn sheet_vz(s: f32, layer: f32) -> f32 {
    return FALL_SPEED0 * (1.0 - 0.24 * s * s) + 0.3 * layer;
}

/// Abertura lateral: a lâmina se espalha um pouco ao cair.
fn sheet_spread(t: f32, layer: f32) -> f32 {
    return 1.0 + 0.05 * max(t, 0.0) + 0.04 * layer;
}

/// Ponto da lâmina: s em [-1,1] ao longo do lip, t = tempo de queda (s), camada.
fn sheet_point(s: f32, t: f32, layer: f32) -> vec3<f32> {
    let tt = max(t, 0.0);
    let x = LIP_CENTER.x + s * LIP_HALF_WIDTH * sheet_spread(t, layer);
    let y = LIP_CENTER.y - 0.5 * GRAVITY * tt * tt + 0.05 * layer;
    let z = LIP_CENTER.z + sheet_vz(s, layer) * t + 0.12 * layer;
    return vec3<f32>(x, y, z);
}

/// Normal da lâmina (para fora do paredão): perpendicular à tangente (0, -g t, vz).
fn sheet_normal(s: f32, t: f32, layer: f32) -> vec3<f32> {
    let tt = max(t, 0.0);
    return normalize(vec3<f32>(0.0, sheet_vz(s, layer), GRAVITY * tt));
}

// ---- rio -------------------------------------------------------------------------------

/// (centro x, nível y) do rio em z (interpolado dos 64 pontos achados na CPU).
fn river_at(z: f32) -> vec2<f32> {
    let f = clamp((z - wf.misc.x) / (wf.misc.y - wf.misc.x), 0.0, 1.0) * 63.0;
    let i0 = u32(floor(f));
    let i1 = min(i0 + 1u, 63u);
    let t = f - floor(f);
    let a4 = wf.river[i0 >> 1u];
    let b4 = wf.river[i1 >> 1u];
    let a = select(a4.xy, a4.zw, (i0 & 1u) == 1u);
    let b = select(b4.xy, b4.zw, (i1 & 1u) == 1u);
    return mix(a, b, t);
}

/// Tempo (s) que a água leva de uma distância d (m, rio acima) até o lip.
/// 1/v(d) = 1/v_far + (1/v_lip - 1/v_far) e^(-d/L)  ⇒ τ(d) = d/v_far + L (1/v_lip - 1/v_far)(1 - e^(-d/L)).
fn river_tau(d: f32) -> f32 {
    let k = 1.0 / RIVER_S_LIP - 1.0 / RIVER_S_FAR;
    return d / RIVER_S_FAR + RIVER_ACCEL_L * k * (1.0 - exp(-d / RIVER_ACCEL_L));
}

fn river_speed(d: f32) -> f32 {
    let inv = 1.0 / RIVER_S_FAR + (1.0 / RIVER_S_LIP - 1.0 / RIVER_S_FAR) * exp(-d / RIVER_ACCEL_L);
    return 1.0 / inv;
}

// ---- espalhamento ----------------------------------------------------------------------

/// Henyey-Greenstein normalizada para 1 = isotrópico.
fn wf_hg(cos_t: f32, g: f32) -> f32 {
    let g2 = g * g;
    return (1.0 - g2) / pow(max(1.0 + g2 - 2.0 * g * cos_t, 1e-4), 1.5);
}

/// Espectro visível suave: 0 violeta → 1 vermelho (0 fora da faixa).
fn wf_spectral(x: f32) -> vec3<f32> {
    let r = smoothstep(0.45, 0.75, x) - smoothstep(0.95, 1.15, x)
        + 0.35 * smoothstep(-0.1, 0.1, x) * (1.0 - smoothstep(0.1, 0.3, x));
    let g = smoothstep(0.2, 0.5, x) - smoothstep(0.55, 0.85, x);
    let b = smoothstep(-0.15, 0.1, x) - smoothstep(0.25, 0.5, x);
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

/// Arco-íris visto na direção `dir` (câmera → ponto): primário ~41–42°, secundário ~50–53°
/// em volta do ponto antissolar. Resultado sem unidade (multiplicar pela luz do sol).
fn wf_rainbow(dir: vec3<f32>) -> vec3<f32> {
    let c = clamp(dot(dir, -sun_dir()), -1.0, 1.0);
    let ang = degrees(acos(c));
    let x1 = (ang - 40.4) / 2.1;
    let x2 = (53.8 - ang) / 3.4;
    var col = wf_spectral(x1) + wf_spectral(x2) * 0.22;
    // dentro do primário as gotas devolvem mais luz branca; faixa escura de Alexander entre os arcos
    col += vec3<f32>(0.10) * (1.0 - smoothstep(34.0, 40.6, ang)) * smoothstep(8.0, 26.0, ang);
    let above = smoothstep(-0.02, 0.06, sun_dir().y);
    // sutil: o arco aparece na névoa sem dominar a cena
    return col * above * 0.4;
}
