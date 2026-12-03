// Bloom (dono: post): cadeia de mips estilo Call of Duty: Advanced Warfare (Jimenez 2014).
// Down: filtro de 13 amostras (Karis average no primeiro nível contra fireflies).
// Up: tent 3×3 somado (blend aditivo) no nível de cima.

fn bloom_tap(uv: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(t_src, s_linear_clamp, uv, 0.0).rgb;
}

fn karis_w(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + luminance(c));
}

fn bloom_down13(uv: vec2<f32>, karis: bool) -> vec3<f32> {
    let ts = 1.0 / vec2<f32>(textureDimensions(t_src));
    let a = bloom_tap(uv + ts * vec2<f32>(-2.0, -2.0));
    let b = bloom_tap(uv + ts * vec2<f32>(0.0, -2.0));
    let c = bloom_tap(uv + ts * vec2<f32>(2.0, -2.0));
    let d = bloom_tap(uv + ts * vec2<f32>(-1.0, -1.0));
    let e = bloom_tap(uv + ts * vec2<f32>(1.0, -1.0));
    let f = bloom_tap(uv + ts * vec2<f32>(-2.0, 0.0));
    let g = bloom_tap(uv);
    let h = bloom_tap(uv + ts * vec2<f32>(2.0, 0.0));
    let i = bloom_tap(uv + ts * vec2<f32>(-1.0, 1.0));
    let j = bloom_tap(uv + ts * vec2<f32>(1.0, 1.0));
    let k = bloom_tap(uv + ts * vec2<f32>(-2.0, 2.0));
    let l = bloom_tap(uv + ts * vec2<f32>(0.0, 2.0));
    let m = bloom_tap(uv + ts * vec2<f32>(2.0, 2.0));
    if (karis) {
        let g0 = (d + e + i + j) * 0.25;
        let g1 = (a + b + f + g) * 0.25;
        let g2 = (b + c + g + h) * 0.25;
        let g3 = (f + g + k + l) * 0.25;
        let g4 = (g + h + l + m) * 0.25;
        let w0 = karis_w(g0) * 0.5;
        let w1 = karis_w(g1) * 0.125;
        let w2 = karis_w(g2) * 0.125;
        let w3 = karis_w(g3) * 0.125;
        let w4 = karis_w(g4) * 0.125;
        return (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / (w0 + w1 + w2 + w3 + w4);
    }
    return (d + e + i + j) * 0.125 + (a + c + k + m) * 0.03125 + (b + f + h + l) * 0.0625 + g * 0.125;
}

@fragment
fn fs_bloom_down_karis(in: FullscreenOut) -> @location(0) vec4<f32> {
    return vec4<f32>(post_sanitize(bloom_down13(in.uv, true)), 1.0);
}

@fragment
fn fs_bloom_down(in: FullscreenOut) -> @location(0) vec4<f32> {
    return vec4<f32>(bloom_down13(in.uv, false), 1.0);
}

@fragment
fn fs_bloom_up(in: FullscreenOut) -> @location(0) vec4<f32> {
    let ts = pp.bloom.z / vec2<f32>(textureDimensions(t_src));
    let uv = in.uv;
    let a = bloom_tap(uv + vec2<f32>(-ts.x, -ts.y));
    let b = bloom_tap(uv + vec2<f32>(0.0, -ts.y));
    let c = bloom_tap(uv + vec2<f32>(ts.x, -ts.y));
    let d = bloom_tap(uv + vec2<f32>(-ts.x, 0.0));
    let e = bloom_tap(uv);
    let f = bloom_tap(uv + vec2<f32>(ts.x, 0.0));
    let g = bloom_tap(uv + vec2<f32>(-ts.x, ts.y));
    let h = bloom_tap(uv + vec2<f32>(0.0, ts.y));
    let i = bloom_tap(uv + vec2<f32>(ts.x, ts.y));
    let r = (e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i)) * (1.0 / 16.0);
    return vec4<f32>(r, 0.0);
}
