// Pós-processamento (dono: post): tipos e helpers comuns a todos os passes do post.
// Composição: common.wgsl + post_common.wgsl + (post_frag.wgsl) + arquivo do pass.

struct PostParams {
    internal: vec4<f32>,   // w, h, 1/w, 1/h da resolução interna
    output: vec4<f32>,     // w, h, 1/w, 1/h da saída
    ao_size: vec4<f32>,    // resolução do alvo de AO
    dof_size: vec4<f32>,   // resolução do gather do DOF
    proj: vec4<f32>,       // x 1/P00, y 1/P11, z near, w P11
    ssao: vec4<f32>,       // x raio (m), y intensidade (expoente), z fatias, w passos por lado
    ssao2: vec4<f32>,      // x escala do AO (1 cheia, 2 meia), y raio máx (px), z peso do sol, w -
    dof: vec4<f32>,        // x foco manual (m), y escala do CoC (px do DOF), z CoC máx (px do DOF), w amostras
    mb: vec4<f32>,         // x amostras, y obturador, z comprimento máx (fração da altura), w 1 = corte de câmera
    bloom: vec4<f32>,      // x força, y mips, z raio do tent (texels), w ligado
    expo: vec4<f32>,       // x exposição manual, y compensação (auto), z velocidade de adaptação, w dt
    expo2: vec4<f32>,      // x log2 mínimo do histograma, y faixa log2, z chave, w 1 = corte (sem adaptação)
    look: vec4<f32>,       // x aberração cromática, y vinheta, z grão, w nitidez (CAS)
    flags: vec4<u32>,      // x tonemapper, y visualização, z saída sRGB, w modo do pass final
    flags2: vec4<u32>,     // x frame, y auto-exposição, z auto-foco, w ssao ligado
};

// Estado escrito pelo compute (exposição adaptada, foco) e copiado para um uniform.
struct PostState {
    exposure: f32,
    avg_log_lum: f32,
    focus: f32,
    exposure_valid: f32,
    target_exposure: f32,
    target_focus: f32,
    focus_valid: f32,
    _p0: f32,
};

const TONEMAP_ACES: u32 = 0u;
const TONEMAP_AGX: u32 = 1u;
const TONEMAP_AGX_PUNCHY: u32 = 2u;

const DEBUG_FINAL: u32 = 0u;
const DEBUG_SSAO: u32 = 1u;
const DEBUG_COC: u32 = 2u;
const DEBUG_BLOOM: u32 = 3u;

const FINAL_PLAIN: u32 = 0u;
const FINAL_FXAA: u32 = 1u;
const FINAL_CAS: u32 = 2u;

@group(2) @binding(0) var<uniform> pp: PostParams;

/// Distância (m) ao longo do forward a partir do depth reverse-Z (far infinito).
fn post_linear_depth(d: f32) -> f32 {
    return pp.proj.z / max(d, 1e-7);
}

/// Posição em espaço de view (mão direita, -Z para frente) a partir do uv de tela e do depth.
fn post_view_pos(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let z = post_linear_depth(d);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return vec3<f32>(ndc.x * pp.proj.x * z, ndc.y * pp.proj.y * z, -z);
}

/// NaN/Inf viram preto: um pixel ruim não pode contaminar bloom, DOF e exposição.
fn post_sanitize(c: vec3<f32>) -> vec3<f32> {
    let bad = (c != c) | (abs(c) > vec3<f32>(60000.0));
    return select(max(c, vec3<f32>(0.0)), vec3<f32>(0.0), any(bad));
}
