// Motion blur de câmera (dono: post): reprojeta cada pixel com prev_view_proj e borra ao longo
// do vetor de velocidade em tela (N amostras com jitter, sem early-out: o custo é sempre N leituras).

@fragment
fn fs_motion_blur(in: FullscreenOut) -> @location(0) vec4<f32> {
    let fp = vec2<i32>(in.pos.xy);
    let uv = in.pos.xy * pp.internal.zw;
    // céu (depth 0) vira um ponto muito distante: só a rotação da câmera conta
    let d = max(depth_at(fp), 1e-6);
    let wp = world_pos_from_depth(uv, d);
    let prev = view.prev_view_proj * vec4<f32>(wp, 1.0);
    var vel = vec2<f32>(0.0);
    if (prev.w > 1e-4 && pp.mb.w < 0.5) {
        let puv = vec2<f32>(prev.x / prev.w * 0.5 + 0.5, 0.5 - prev.y / prev.w * 0.5);
        vel = (uv - puv) * pp.mb.y;
    }
    // limita o comprimento em pixels
    let vpx = vel * pp.internal.xy;
    let lpx = length(vpx);
    let max_px = pp.mb.z * pp.internal.y;
    if (lpx > max_px) {
        vel = vel * (max_px / lpx);
    }
    let n = max(u32(pp.mb.x), 1u);
    let jitter = interleaved_gradient_noise(in.pos.xy, pp.flags2.x) - 0.5;
    var acc = vec3<f32>(0.0);
    for (var i = 0u; i < n; i = i + 1u) {
        let t = (f32(i) + 0.5 + jitter) / f32(n) - 0.5;
        acc = acc + textureSampleLevel(t_src, s_linear_clamp, uv + vel * t, 0.0).rgb;
    }
    return vec4<f32>(post_sanitize(acc / f32(n)), 1.0);
}
