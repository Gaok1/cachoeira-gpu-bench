// Gerador de mips da fundação: box 2x2 com textureLoad (qualquer formato de cor).
@group(0) @binding(0) var src: texture_2d<f32>;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    let uv = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    var o: VsOut;
    o.pos = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(src, 0));
    let base = vec2<i32>(in.pos.xy) * 2;
    let m = dims - vec2<i32>(1);
    let a = textureLoad(src, min(base, m), 0);
    let b = textureLoad(src, min(base + vec2<i32>(1, 0), m), 0);
    let c = textureLoad(src, min(base + vec2<i32>(0, 1), m), 0);
    let d = textureLoad(src, min(base + vec2<i32>(1, 1), m), 0);
    return (a + b + c + d) * 0.25;
}
