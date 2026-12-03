// Profundidade de campo (dono: post): bokeh por gather num disco de Vogel ("scatter as gather"
// com clamp de fundo, à la Gustafsson), CoC físico-artístico a partir do depth, auto-foco por compute.
// prep: cor + CoC (alpha) no alvo do DOF · gather: N amostras · composite (meia res): mistura com o nítido.

const GOLDEN_ANGLE: f32 = 2.39996323;

@fragment
fn fs_dof_prep(in: FullscreenOut) -> @location(0) vec4<f32> {
    let uv = in.pos.xy * pp.dof_size.zw;
    var color: vec3<f32>;
    var d: f32;
    if (pp.internal.x > pp.dof_size.x * 1.5) {
        // meia resolução: bilinear no centro do bloco 2×2 = média box; depth = o mais próximo
        color = textureSampleLevel(t_src, s_linear_clamp, uv, 0.0).rgb;
        let fp = vec2<i32>(in.pos.xy) * 2;
        d = max(max(depth_at(fp), depth_at(fp + vec2<i32>(1, 0))), max(depth_at(fp + vec2<i32>(0, 1)), depth_at(fp + vec2<i32>(1, 1))));
    } else {
        let fp = vec2<i32>(in.pos.xy);
        color = textureLoad(t_src, fp, 0).rgb;
        d = depth_at(fp);
    }
    return vec4<f32>(post_sanitize(color), coc_from_depth(d));
}

fn dof_gather(pix: vec2<f32>) -> vec4<f32> {
    let ts = pp.dof_size.zw;
    let uv = pix * ts;
    let center = textureSampleLevel(t_src, s_linear_clamp, uv, 0.0);
    let c_size = abs(center.a);
    let n = max(u32(pp.dof.w), 1u);
    let max_r = pp.dof.z;
    let rot = blue_noise(vec2<u32>(pix)).r * TAU;
    // espaçamento médio entre amostras: suaviza a borda de cobertura de cada amostra
    let soft = max(max_r / sqrt(f32(n)), 0.5) * 0.5;
    var acc = center.rgb;
    var tot = 1.0;
    var amount = c_size;
    var amount_w = 1.0;
    for (var i = 0u; i < n; i = i + 1u) {
        let fi = f32(i) + 0.5;
        let r = max_r * sqrt(fi / f32(n));
        let th = fi * GOLDEN_ANGLE + rot;
        let o = vec2<f32>(cos(th), sin(th)) * r;
        let s = textureSampleLevel(t_src, s_linear_clamp, uv + o * ts, 0.0);
        var s_size = abs(s.a);
        // fundo (mais longe que o centro) não vaza sobre o que está em foco
        if (s.a > center.a) {
            s_size = min(s_size, c_size * 2.0);
        }
        let m = smoothstep(r - soft, r + soft, s_size);
        acc = acc + mix(acc / tot, s.rgb, m);
        tot = tot + 1.0;
        amount = amount + s_size * m;
        amount_w = amount_w + m;
    }
    return vec4<f32>(acc / tot, amount / amount_w);
}

// Resolução cheia: escreve direto no HDR de saída.
@fragment
fn fs_dof_gather_full(in: FullscreenOut) -> @location(0) vec4<f32> {
    return vec4<f32>(dof_gather(in.pos.xy).rgb, 1.0);
}

// Meia resolução: rgb borrado + "quanto borrou" (px do DOF) para a composição.
@fragment
fn fs_dof_gather_half(in: FullscreenOut) -> @location(0) vec4<f32> {
    return dof_gather(in.pos.xy);
}

@fragment
fn fs_dof_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let fp = vec2<i32>(in.pos.xy);
    let sharp = textureLoad(t_src, fp, 0).rgb;
    let uv = in.pos.xy * pp.internal.zw;
    let blur = textureSampleLevel(t_aux, s_linear_clamp, uv, 0.0);
    let coc = abs(coc_from_depth(depth_at(fp)));
    let k = smoothstep(0.3, 1.0, max(coc, blur.a));
    return vec4<f32>(mix(sharp, blur.rgb, k), 1.0);
}
