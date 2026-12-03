// Mips das texturas da água (dono: water): box 2×2 de um nível para o próximo, todas as layers.
// Criado sem o common (shader::create_raw); bindings no group 0 do próprio layout.

@group(0) @binding(0) var mip_src: texture_2d_array<f32>;
@group(0) @binding(1) var mip_dst: texture_storage_2d_array<rgba16float, write>;

@compute @workgroup_size(8, 8, 1)
fn downsample(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(mip_dst);
    if (id.x >= size.x || id.y >= size.y) {
        return;
    }
    let l = i32(id.z);
    let p = vec2<i32>(id.xy) * 2;
    let a = textureLoad(mip_src, p, l, 0);
    let b = textureLoad(mip_src, p + vec2<i32>(1, 0), l, 0);
    let c = textureLoad(mip_src, p + vec2<i32>(0, 1), l, 0);
    let d = textureLoad(mip_src, p + vec2<i32>(1, 1), l, 0);
    textureStore(mip_dst, vec2<i32>(id.xy), l, (a + b + c + d) * 0.25);
}
