// Pós-processamento (dono: post): bindings dos passes de tela cheia (layout universal do group 2)
// e helpers que leem depth/estado.

@group(2) @binding(1) var t_src: texture_2d<f32>;
@group(2) @binding(2) var t_aux: texture_2d<f32>;
@group(2) @binding(3) var t_depth: texture_depth_2d;
@group(2) @binding(4) var<uniform> ps: PostState;
@group(2) @binding(5) var t_aux2: texture_2d<f32>;

@vertex
fn vs_post(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    return fullscreen_vertex(vid, 0.0);
}

/// Depth (resolução interna) com clamp na borda.
fn depth_at(p: vec2<i32>) -> f32 {
    let m = vec2<i32>(textureDimensions(t_depth)) - vec2<i32>(1);
    return textureLoad(t_depth, clamp(p, vec2<i32>(0), m), 0);
}

/// Posição em espaço de view do texel `p` (resolução interna).
fn view_pos_at(p: vec2<i32>) -> vec3<f32> {
    let m = vec2<i32>(textureDimensions(t_depth)) - vec2<i32>(1);
    let q = clamp(p, vec2<i32>(0), m);
    let d = textureLoad(t_depth, q, 0);
    return post_view_pos((vec2<f32>(q) + 0.5) * pp.internal.zw, d);
}

/// Exposição efetiva (auto: medida pelo histograma × compensação; manual: fixa).
fn post_exposure() -> f32 {
    if (pp.flags2.y != 0u && ps.exposure_valid > 0.5) {
        return ps.exposure * pp.expo.y;
    }
    return pp.expo.x;
}

/// Distância de foco atual (auto-foco medido no compute ou manual).
fn post_focus() -> f32 {
    if (pp.flags2.z != 0u && ps.focus_valid > 0.5) {
        return ps.focus;
    }
    return pp.dof.x;
}

/// CoC com sinal (px do alvo do DOF) pela lente fina: ∝ (1/foco − 1/z). Negativo = antes do foco.
/// Paisagem distante fica nítida; close-ups ganham bokeh forte.
fn coc_from_depth(d: f32) -> f32 {
    let z = post_linear_depth(d);
    return clamp(pp.dof.y * (1.0 / post_focus() - 1.0 / z), -pp.dof.z, pp.dof.z);
}
