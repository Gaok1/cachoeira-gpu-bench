// =====================================================================================
// common.wgsl (fundação). Prefixado em TODOS os shaders por shader.rs (common + específico).
// Groups 0 e 1 são reservados; módulos usam @group(2) em diante.
// Depth das views de cor: reverse-Z com far infinito (near = 1, longe = 0).
// Shadow map: Z normal (perto = 0, longe = 1).
// =====================================================================================

const PI: f32 = 3.14159265359;
const TAU: f32 = 6.28318530718;
const INV_PI: f32 = 0.31830988618;

// ---- mundo (espelho de src/world.rs) ------------------------------------------------
const TERRAIN_SIZE: f32 = 2048.0;
const TERRAIN_HALF: f32 = 1024.0;
const WATER_LEVEL: f32 = 0.0;
const LAKE_CENTER: vec2<f32> = vec2<f32>(0.0, -20.0);
const LAKE_RADII: vec2<f32> = vec2<f32>(170.0, 140.0);
const LAKE_DEPTH: f32 = 14.0;
const CLIFF_Z: f32 = -175.0;
const CLIFF_HALF_WIDTH: f32 = 90.0;
const PLATEAU_HEIGHT: f32 = 55.0;
const RIVER_WIDTH: f32 = 28.0;
const RIVER_BED: f32 = 50.0;
const RIVER_END_Z: f32 = -450.0;
const LIP_CENTER: vec3<f32> = vec3<f32>(0.0, 52.0, -176.0);
const LIP_HALF_WIDTH: f32 = 13.0;
const FALL_SPEED0: f32 = 4.0;
const FALL_IMPACT: vec3<f32> = vec3<f32>(0.0, 0.0, -160.0);
const GRAVITY: f32 = 9.81;
const MIRROR_BASE_XZ: vec2<f32> = vec2<f32>(95.0, -20.0);
const MIRROR_FLAT_RADIUS: f32 = 14.0;
const SPHERES_CENTER_XZ: vec2<f32> = vec2<f32>(-70.0, 35.0);
const SPHERES_FLAT_RADIUS: f32 = 16.0;

// ---- tipos de view / flags (espelho de src/view.rs) -----------------------------------
const VIEW_KIND_MAIN: u32 = 0u;
const VIEW_KIND_WATER_REFL: u32 = 1u;
const VIEW_KIND_MIRROR_REFL: u32 = 2u;
const VIEW_KIND_CUBE: u32 = 3u;
const VIEW_KIND_SHADOW: u32 = 4u;

const VIEW_FLAG_REFLECTION: u32 = 1u;   // projeção espelhada diag(-1,1,1,1)
const VIEW_FLAG_CHEAP: u32 = 2u;        // view secundária
const VIEW_FLAG_ORTHO: u32 = 4u;        // ortográfica (sombra)
const VIEW_FLAG_REVERSE_Z: u32 = 8u;

const QUALITY_SHADOWS: u32 = 1u;
const QUALITY_WATER_REFL: u32 = 2u;
const QUALITY_MIRROR_REFL: u32 = 4u;
const QUALITY_ENV_CUBE: u32 = 8u;
const QUALITY_WIREFRAME: u32 = 16u;
const QUALITY_SKY_CUBE: u32 = 32u;
const QUALITY_CAUSTICS: u32 = 64u;
const QUALITY_WATER_DATA: u32 = 128u;
const QUALITY_REFL_DETAIL_HIGH: u32 = 256u;
const QUALITY_REFL_DETAIL_MAX: u32 = 512u;

// ---- group 0: por view ---------------------------------------------------------------
struct ViewUniform {
    view: mat4x4<f32>,
    proj: mat4x4<f32>,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,   // frame anterior (motion blur; só na Main)
    inv_view: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,         // xyz câmera DESTE view (refletida nos reflexos), w = near
    camera_dir: vec4<f32>,         // xyz forward, w = tan(fov_y/2) (0 na ortográfica)
    clip_plane: vec4<f32>,         // descarta dot(vec4(p,1), plane) < 0; (0,0,0,1) = sem clip
    resolution: vec4<f32>,         // w, h, 1/w, 1/h do alvo deste view
    jitter: vec4<f32>,             // xy atual, zw anterior (NDC)
    near: f32,
    view_kind: u32,                // VIEW_KIND_*
    flags: u32,                    // VIEW_FLAG_*
    index: u32,                    // face do cubo / cascata
    lod_scale: f32,                // 1 na Main; maior = pode ser mais barato
    mirror_x: f32,                 // -1 se projeção espelhada
    _pad0: f32,
    _pad1: f32,
};

struct Globals {
    time: f32,
    dt: f32,
    frame: u32,
    render_scale: f32,
    sun_dir: vec4<f32>,            // xyz direção PARA o sol, w = elevação (rad)
    sun_color: vec4<f32>,          // rgb cor*intensidade, w intensidade
    sky_ambient: vec4<f32>,
    ground_ambient: vec4<f32>,
    fog_color: vec4<f32>,          // rgb, w = opacidade máxima
    fog_params: vec4<f32>,         // x densidade, y queda com altura, z altura base, w início (m)
    wind: vec4<f32>,               // xy direção (xz), z força, w rajada
    shadow_view_proj: array<mat4x4<f32>, 4>,
    shadow_splits: vec4<f32>,      // fim de cada cascata (distância ao longo da câmera principal)
    shadow_params: vec4<f32>,      // x cascatas, y raio PCF (texels), z 1/res, w 1 = ligado
    shadow_bias: vec4<f32>,        // x constante, y por inclinação, z normal offset (texels), w texel c0 (m)
    shadow_texel_world: vec4<f32>, // tamanho do texel (m) de cada cascata
    main_resolution: vec4<f32>,    // resolução interna principal w,h,1/w,1/h
    output_resolution: vec4<f32>,
    main_camera_pos: vec4<f32>,    // câmera principal (útil nas views secundárias)
    main_camera_dir: vec4<f32>,
    exposure: f32,
    water_level: f32,
    quality_flags: u32,            // QUALITY_*
    env_cube_mips: f32,
    env_cube_center: vec4<f32>,    // w = 1 se env_cube válido
    mirror_plane: vec4<f32>,       // (n, d) da face do espelho
    mirror_center: vec4<f32>,      // xyz centro da face, w largura
    misc: vec4<f32>,               // x mips do sky_cube, y mips da cópia de cor
    user: array<vec4<f32>, 8>,     // 0 water, 1 waterfall, 2 atmosphere, 3 post, 4 vegetation, 5 terrain, 6 mirror, 7 livre
};

@group(0) @binding(0) var<uniform> view: ViewUniform;
@group(0) @binding(1) var<uniform> globals: Globals;

// ---- group 1: recursos compartilhados --------------------------------------------------
@group(1) @binding(0) var t_heightmap: texture_2d<f32>;            // R32Float, não filtrável (textureLoad)
@group(1) @binding(1) var t_material_albedo: texture_2d_array<f32>; // sRGB; 0 rocha 1 grama/musgo 2 areia 3 rocha molhada 4 cascalho
@group(1) @binding(2) var t_material_normal: texture_2d_array<f32>; // xy normal, z AO, w rugosidade
@group(1) @binding(3) var t_material_height: texture_2d_array<f32>; // altura (POM), canal r
@group(1) @binding(4) var s_material: sampler;                      // repeat, linear, mips, anisotropia
@group(1) @binding(5) var t_shadow: texture_depth_2d_array;         // 4 cascatas, Z normal
@group(1) @binding(6) var s_shadow: sampler_comparison;             // LessEqual, linear
@group(1) @binding(7) var s_linear_clamp: sampler;
@group(1) @binding(8) var t_env_cube: texture_cube<f32>;            // cubemap dinâmico (amostrar com cube_dir)
@group(1) @binding(9) var t_sky_cube: texture_cube<f32>;            // só céu (amostrar com cube_dir)
@group(1) @binding(10) var t_scene_color: texture_2d<f32>;          // cópia do HDR pós-opaco, com mips
@group(1) @binding(11) var t_scene_depth: texture_depth_2d;         // cópia do depth pós-opaco
@group(1) @binding(12) var t_water_refl: texture_2d<f32>;           // amostrar com reflection_uv
@group(1) @binding(13) var t_mirror_refl: texture_2d<f32>;          // amostrar com reflection_uv
@group(1) @binding(14) var t_blue_noise: texture_2d<f32>;           // 128², rgba8
@group(1) @binding(15) var s_linear_repeat: sampler;
@group(1) @binding(16) var s_nearest_clamp: sampler;                // não filtrante
@group(1) @binding(17) var t_caustics: texture_2d<f32>;             // instalada pela água (senão preto)
@group(1) @binding(18) var t_water_data: texture_2d<f32>;           // instalada pela água (senão zero)
@group(1) @binding(19) var t_aux0: texture_2d<f32>;                 // sombra das nuvens (atmosphere), ver cloud_shadow_factor
@group(1) @binding(20) var t_aux1: texture_2d<f32>;                 // splat do terreno (terrain), ver terrain_splat
@group(1) @binding(21) var t_aux_array: texture_2d_array<f32>;

// =====================================================================================
// Utilidades gerais
// =====================================================================================

fn has_quality(bit: u32) -> bool {
    return (globals.quality_flags & bit) != 0u;
}

fn view_is(kind: u32) -> bool {
    return view.view_kind == kind;
}

fn view_is_cheap() -> bool {
    return (view.flags & VIEW_FLAG_CHEAP) != 0u;
}

fn remap(x: f32, a: f32, b: f32, c: f32, d: f32) -> f32 {
    return c + (x - a) * (d - c) / (b - a);
}

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn sun_dir() -> vec3<f32> {
    return globals.sun_dir.xyz;
}

fn sun_radiance() -> vec3<f32> {
    return globals.sun_color.rgb;
}

/// Triângulo de tela cheia: posição em clip (z = 0 = far no reverse-Z).
fn fullscreen_position(vid: u32) -> vec4<f32> {
    let uv = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    return vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
}

/// UV do triângulo de tela cheia (origem no canto superior esquerdo).
fn fullscreen_uv(vid: u32) -> vec2<f32> {
    let uv = vec2<f32>(f32((vid << 1u) & 2u), f32(vid & 2u));
    return vec2<f32>(uv.x, 1.0 - uv.y);
}

/// Saída padrão de um vertex de tela cheia.
struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

/// Triângulo de tela cheia com depth `z` no clip (0 = far no reverse-Z; use 0 para o céu).
fn fullscreen_vertex(vid: u32, z: f32) -> FullscreenOut {
    var o: FullscreenOut;
    let p = fullscreen_position(vid);
    o.pos = vec4<f32>(p.xy, z, 1.0);
    o.uv = fullscreen_uv(vid);
    return o;
}

fn view_is_main() -> bool {
    return view.view_kind == VIEW_KIND_MAIN;
}

/// UV de tela [0,1] a partir de @builtin(position) do fragment.
fn screen_uv(frag_coord: vec4<f32>) -> vec2<f32> {
    return frag_coord.xy * view.resolution.zw;
}

/// Projeta um ponto do mundo no view atual: xy = uv de tela, z = depth do NDC.
fn project_to_screen(world_pos: vec3<f32>) -> vec3<f32> {
    let c = view.view_proj * vec4<f32>(world_pos, 1.0);
    let ndc = c.xyz / c.w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

/// Distância (ao longo do forward) a partir do depth reverse-Z com far infinito.
fn linear_depth(d: f32) -> f32 {
    return view.near / max(d, 1e-7);
}

/// Posição no mundo a partir do uv de tela e do depth (reverse-Z) do view atual.
fn world_pos_from_depth(uv: vec2<f32>, d: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = view.inv_view_proj * ndc;
    return w.xyz / w.w;
}

/// Direção (mundo) do raio de câmera que passa pelo uv de tela.
fn view_ray_dir(uv: vec2<f32>) -> vec3<f32> {
    let p = world_pos_from_depth(uv, 1.0); // plano near
    return normalize(p - view.camera_pos.xyz);
}

/// Alias de view_ray_dir.
fn view_ray(uv: vec2<f32>) -> vec3<f32> {
    return view_ray_dir(uv);
}

/// UV para amostrar t_water_refl / t_mirror_refl: o reflexo é renderizado com X espelhado no clip.
fn reflection_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(1.0 - uv.x, uv.y);
}

/// Descarta fragmentos atrás do plano de clip do view (reflexos planares).
/// Chame depois de calcular derivadas implícitas (textureSample/dpdx) ou use só Grad/Level.
fn clip_test(world_pos: vec3<f32>) {
    if (dot(vec4<f32>(world_pos, 1.0), view.clip_plane) < 0.0) {
        discard;
    }
}

/// Direção para amostrar env_cube/sky_cube (as faces são renderizadas com o mundo espelhado em X).
fn cube_dir(d: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(-d.x, d.y, d.z);
}

/// Direção REAL (mundo) guardada no texel (face, uv) de um cubemap desta engine
/// (env_cube/sky_cube). Use para preencher cubos por compute: escreva lá a cor da direção retornada.
/// uv com origem no canto superior esquerdo da face. Inverso de cube_dir.
fn cube_texel_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let sc = uv.x * 2.0 - 1.0;
    let tc = uv.y * 2.0 - 1.0;
    var r: vec3<f32>;
    switch face {
        case 0u: { r = vec3<f32>(1.0, -tc, -sc); }
        case 1u: { r = vec3<f32>(-1.0, -tc, sc); }
        case 2u: { r = vec3<f32>(sc, 1.0, tc); }
        case 3u: { r = vec3<f32>(sc, -1.0, -tc); }
        case 4u: { r = vec3<f32>(sc, -tc, 1.0); }
        default: { r = vec3<f32>(-sc, -tc, -1.0); }
    }
    return cube_dir(normalize(r));
}

/// Blue noise estável por pixel (rgba = 4 canais independentes).
fn blue_noise(pixel: vec2<u32>) -> vec4<f32> {
    return textureLoad(t_blue_noise, vec2<i32>(pixel % vec2<u32>(128u)), 0);
}

/// Blue noise animado por frame (sequência R2).
fn blue_noise_animated(pixel: vec2<u32>) -> vec4<f32> {
    let n = blue_noise(pixel);
    let f = f32(globals.frame % 64u);
    return fract(n + f * vec4<f32>(0.61803398875, 0.75487766625, 0.56984029100, 0.41421356237));
}

fn interleaved_gradient_noise(pixel: vec2<f32>, frame: u32) -> f32 {
    let p = pixel + 5.588238 * f32(frame % 64u);
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// =====================================================================================
// Hash e ruídos
// =====================================================================================

fn pcg(v: u32) -> u32 {
    let state = v * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn pcg3d(v_in: vec3<u32>) -> vec3<u32> {
    var v = v_in * 1664525u + vec3<u32>(1013904223u);
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

const U32_TO_UNIT: f32 = 2.3283064365386963e-10;

fn hash11(p: f32) -> f32 {
    return f32(pcg(bitcast<u32>(p))) * U32_TO_UNIT;
}

fn hash12(p: vec2<f32>) -> f32 {
    return f32(pcg3d(vec3<u32>(bitcast<vec2<u32>>(p), 0x9e3779b9u)).x) * U32_TO_UNIT;
}

fn hash22(p: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg3d(vec3<u32>(bitcast<vec2<u32>>(p), 0x85ebca6bu)).xy) * U32_TO_UNIT;
}

fn hash13(p: vec3<f32>) -> f32 {
    return f32(pcg3d(bitcast<vec3<u32>>(p)).x) * U32_TO_UNIT;
}

fn hash33(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(pcg3d(bitcast<vec3<u32>>(p))) * U32_TO_UNIT;
}

/// Hash de inteiros (instâncias, ids) em [0,1).
fn hash_u32(x: u32) -> f32 {
    return f32(pcg(x)) * U32_TO_UNIT;
}

fn quintic2(f: vec2<f32>) -> vec2<f32> {
    return f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
}

fn quintic3(f: vec3<f32>) -> vec3<f32> {
    return f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
}

/// Value noise 2D em [0,1].
fn value_noise2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash12(i);
    let b = hash12(i + vec2<f32>(1.0, 0.0));
    let c = hash12(i + vec2<f32>(0.0, 1.0));
    let d = hash12(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

/// Value noise 3D em [0,1].
fn value_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = hash13(i);
    let n100 = hash13(i + vec3<f32>(1.0, 0.0, 0.0));
    let n010 = hash13(i + vec3<f32>(0.0, 1.0, 0.0));
    let n110 = hash13(i + vec3<f32>(1.0, 1.0, 0.0));
    let n001 = hash13(i + vec3<f32>(0.0, 0.0, 1.0));
    let n101 = hash13(i + vec3<f32>(1.0, 0.0, 1.0));
    let n011 = hash13(i + vec3<f32>(0.0, 1.0, 1.0));
    let n111 = hash13(i + vec3<f32>(1.0, 1.0, 1.0));
    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

/// Value noise 2D com derivadas analíticas: (valor em [-1,1], d/dx, d/dy). Base para "erosion noise".
fn value_noise2_deriv(p: vec2<f32>) -> vec3<f32> {
    let i = floor(p);
    let f = fract(p);
    let u = quintic2(f);
    let du = 30.0 * f * f * (f * (f - 2.0) + 1.0);
    let a = hash12(i) * 2.0 - 1.0;
    let b = hash12(i + vec2<f32>(1.0, 0.0)) * 2.0 - 1.0;
    let c = hash12(i + vec2<f32>(0.0, 1.0)) * 2.0 - 1.0;
    let d = hash12(i + vec2<f32>(1.0, 1.0)) * 2.0 - 1.0;
    let k1 = b - a;
    let k2 = c - a;
    let k4 = a - b - c + d;
    return vec3<f32>(a + k1 * u.x + k2 * u.y + k4 * u.x * u.y, du * vec2<f32>(k1 + k4 * u.y, k2 + k4 * u.x));
}

fn grad2(i: vec2<f32>) -> vec2<f32> {
    let a = hash12(i) * TAU;
    return vec2<f32>(cos(a), sin(a));
}

/// Gradient (Perlin) noise 2D em ~[-1,1].
fn perlin2(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = quintic2(f);
    let va = dot(grad2(i), f);
    let vb = dot(grad2(i + vec2<f32>(1.0, 0.0)), f - vec2<f32>(1.0, 0.0));
    let vc = dot(grad2(i + vec2<f32>(0.0, 1.0)), f - vec2<f32>(0.0, 1.0));
    let vd = dot(grad2(i + vec2<f32>(1.0, 1.0)), f - vec2<f32>(1.0, 1.0));
    return mix(mix(va, vb, u.x), mix(vc, vd, u.x), u.y) * 1.41421356;
}

fn grad3(i: vec3<f32>) -> vec3<f32> {
    return normalize(hash33(i) * 2.0 - 1.0 + vec3<f32>(1e-4));
}

/// Gradient (Perlin) noise 3D em ~[-1,1].
fn perlin3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = quintic3(f);
    let n000 = dot(grad3(i), f);
    let n100 = dot(grad3(i + vec3<f32>(1.0, 0.0, 0.0)), f - vec3<f32>(1.0, 0.0, 0.0));
    let n010 = dot(grad3(i + vec3<f32>(0.0, 1.0, 0.0)), f - vec3<f32>(0.0, 1.0, 0.0));
    let n110 = dot(grad3(i + vec3<f32>(1.0, 1.0, 0.0)), f - vec3<f32>(1.0, 1.0, 0.0));
    let n001 = dot(grad3(i + vec3<f32>(0.0, 0.0, 1.0)), f - vec3<f32>(0.0, 0.0, 1.0));
    let n101 = dot(grad3(i + vec3<f32>(1.0, 0.0, 1.0)), f - vec3<f32>(1.0, 0.0, 1.0));
    let n011 = dot(grad3(i + vec3<f32>(0.0, 1.0, 1.0)), f - vec3<f32>(0.0, 1.0, 1.0));
    let n111 = dot(grad3(i + vec3<f32>(1.0, 1.0, 1.0)), f - vec3<f32>(1.0, 1.0, 1.0));
    let x00 = mix(n000, n100, u.x);
    let x10 = mix(n010, n110, u.x);
    let x01 = mix(n001, n101, u.x);
    let x11 = mix(n011, n111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z) * 1.1547;
}

fn mod289_3(x: vec3<f32>) -> vec3<f32> {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
}

fn mod289_4(x: vec4<f32>) -> vec4<f32> {
    return x - floor(x * (1.0 / 289.0)) * 289.0;
}

fn permute4(x: vec4<f32>) -> vec4<f32> {
    return mod289_4(((x * 34.0) + 10.0) * x);
}

/// Simplex noise 3D em ~[-1,1] (Gustavson/Ashima).
fn simplex3(v: vec3<f32>) -> f32 {
    let C = vec2<f32>(1.0 / 6.0, 1.0 / 3.0);
    let D = vec4<f32>(0.0, 0.5, 1.0, 2.0);
    var i = floor(v + dot(v, C.yyy));
    let x0 = v - i + dot(i, C.xxx);
    let g = step(x0.yzx, x0.xyz);
    let l = 1.0 - g;
    let i1 = min(g.xyz, l.zxy);
    let i2 = max(g.xyz, l.zxy);
    let x1 = x0 - i1 + C.xxx;
    let x2 = x0 - i2 + C.yyy;
    let x3 = x0 - D.yyy;
    i = mod289_3(i);
    let p = permute4(permute4(permute4(
        i.z + vec4<f32>(0.0, i1.z, i2.z, 1.0))
        + i.y + vec4<f32>(0.0, i1.y, i2.y, 1.0))
        + i.x + vec4<f32>(0.0, i1.x, i2.x, 1.0));
    let n_ = 0.142857142857;
    let ns = n_ * D.wyz - D.xzx;
    let j = p - 49.0 * floor(p * ns.z * ns.z);
    let x_ = floor(j * ns.z);
    let y_ = floor(j - 7.0 * x_);
    let xs = x_ * ns.x + ns.yyyy;
    let ys = y_ * ns.x + ns.yyyy;
    let h = 1.0 - abs(xs) - abs(ys);
    let b0 = vec4<f32>(xs.xy, ys.xy);
    let b1 = vec4<f32>(xs.zw, ys.zw);
    let s0 = floor(b0) * 2.0 + 1.0;
    let s1 = floor(b1) * 2.0 + 1.0;
    let sh = -step(h, vec4<f32>(0.0));
    let a0 = b0.xzyw + s0.xzyw * sh.xxyy;
    let a1 = b1.xzyw + s1.xzyw * sh.zzww;
    var p0 = vec3<f32>(a0.xy, h.x);
    var p1 = vec3<f32>(a0.zw, h.y);
    var p2 = vec3<f32>(a1.xy, h.z);
    var p3 = vec3<f32>(a1.zw, h.w);
    let norm = 1.79284291400159 - 0.85373472095314 * vec4<f32>(dot(p0, p0), dot(p1, p1), dot(p2, p2), dot(p3, p3));
    p0 = p0 * norm.x;
    p1 = p1 * norm.y;
    p2 = p2 * norm.z;
    p3 = p3 * norm.w;
    var m = max(0.5 - vec4<f32>(dot(x0, x0), dot(x1, x1), dot(x2, x2), dot(x3, x3)), vec4<f32>(0.0));
    m = m * m;
    return 105.0 * dot(m * m, vec4<f32>(dot(p0, x0), dot(p1, x1), dot(p2, x2), dot(p3, x3)));
}

const FBM_ROT: mat2x2<f32> = mat2x2<f32>(vec2<f32>(0.8, 0.6), vec2<f32>(-0.6, 0.8));

/// fBm 2D (Perlin), normalizado para ~[-1,1].
fn fbm2(p_in: vec2<f32>, octaves: i32) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        sum += amp * perlin2(p);
        norm += amp;
        p = FBM_ROT * p * 2.03 + vec2<f32>(17.1, 9.7);
        amp *= 0.5;
    }
    return sum / max(norm, 1e-4);
}

/// fBm ridged 2D em [0,1] (cristas afiadas, montanhas).
fn ridged_fbm2(p_in: vec2<f32>, octaves: i32) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var prev = 1.0;
    for (var i = 0; i < octaves; i = i + 1) {
        var n = 1.0 - abs(perlin2(p));
        n = n * n;
        sum += amp * n * prev;
        norm += amp;
        prev = clamp(n * 1.6, 0.0, 1.0);
        p = FBM_ROT * p * 2.07 + vec2<f32>(3.3, 11.9);
        amp *= 0.5;
    }
    return sum / max(norm, 1e-4);
}

/// fBm 3D (simplex), ~[-1,1].
fn fbm3(p_in: vec3<f32>, octaves: i32) -> f32 {
    var p = p_in;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    for (var i = 0; i < octaves; i = i + 1) {
        sum += amp * simplex3(p);
        norm += amp;
        p = p * 2.02 + vec3<f32>(5.3, 1.7, 9.1);
        amp *= 0.5;
    }
    return sum / max(norm, 1e-4);
}

/// Worley 2D: (F1, F2) em células unitárias.
fn worley2(p: vec2<f32>) -> vec2<f32> {
    let i = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var y = -1; y <= 1; y = y + 1) {
        for (var x = -1; x <= 1; x = x + 1) {
            let o = vec2<f32>(f32(x), f32(y));
            let r = o + hash22(i + o) - f;
            let d = dot(r, r);
            if (d < d1) {
                d2 = d1;
                d1 = d;
            } else if (d < d2) {
                d2 = d;
            }
        }
    }
    return sqrt(vec2<f32>(d1, d2));
}

/// Worley 3D: (F1, F2).
fn worley3(p: vec3<f32>) -> vec2<f32> {
    let i = floor(p);
    let f = fract(p);
    var d1 = 8.0;
    var d2 = 8.0;
    for (var z = -1; z <= 1; z = z + 1) {
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let o = vec3<f32>(f32(x), f32(y), f32(z));
                let r = o + hash33(i + o) - f;
                let d = dot(r, r);
                if (d < d1) {
                    d2 = d1;
                    d1 = d;
                } else if (d < d2) {
                    d2 = d;
                }
            }
        }
    }
    return sqrt(vec2<f32>(d1, d2));
}

// =====================================================================================
// Terreno (heightmap do group 1)
// =====================================================================================

fn heightmap_texel(i: vec2<i32>) -> f32 {
    return textureLoad(t_heightmap, i, 0).r;
}

/// Altura do terreno em xz (bilinear manual; centro do texel (i,j) em -1024 + i + 0,5).
fn terrain_height(xz: vec2<f32>) -> f32 {
    let dims_u = textureDimensions(t_heightmap, 0);
    let dims = vec2<f32>(dims_u);
    let texel = TERRAIN_SIZE / dims.x;
    let f = clamp((xz + vec2<f32>(TERRAIN_HALF)) / texel - 0.5, vec2<f32>(0.0), dims - 1.0);
    let i0 = vec2<i32>(floor(f));
    let maxi = vec2<i32>(dims_u) - 1;
    let i1 = min(i0 + 1, maxi);
    let t = f - floor(f);
    let a = heightmap_texel(i0);
    let b = heightmap_texel(vec2<i32>(i1.x, i0.y));
    let c = heightmap_texel(vec2<i32>(i0.x, i1.y));
    let d = heightmap_texel(i1);
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

/// Normal do terreno por diferenças centrais (passo `e` em metros; 1 m = resolução do heightmap).
fn terrain_normal_eps(xz: vec2<f32>, e: f32) -> vec3<f32> {
    let hl = terrain_height(xz - vec2<f32>(e, 0.0));
    let hr = terrain_height(xz + vec2<f32>(e, 0.0));
    let hd = terrain_height(xz - vec2<f32>(0.0, e));
    let hu = terrain_height(xz + vec2<f32>(0.0, e));
    return normalize(vec3<f32>(hl - hr, 2.0 * e, hd - hu));
}

fn terrain_normal(xz: vec2<f32>) -> vec3<f32> {
    return terrain_normal_eps(xz, 1.0);
}

/// Profundidade da água sobre o terreno (0 fora d'água).
fn water_depth_at(xz: vec2<f32>) -> f32 {
    return max(globals.water_level - terrain_height(xz), 0.0);
}

/// Pesos de material do terreno (terrain instala em t_aux1): r grama/musgo, g areia, b cascalho/terra,
/// a umidade (spray da queda, rio, linha d'água); rocha = 1 - r - g - b. Zero antes da instalação.
fn terrain_splat(xz: vec2<f32>) -> vec4<f32> {
    return textureSampleLevel(t_aux1, s_linear_clamp, (xz + vec2<f32>(TERRAIN_HALF)) / TERRAIN_SIZE, 0.0);
}

// =====================================================================================
// Materiais
// =====================================================================================

struct MaterialSample {
    albedo: vec3<f32>,   // linear
    normal: vec3<f32>,   // espaço tangente (z para fora)
    ao: f32,
    roughness: f32,
    height: f32,
};

fn decode_normal_xy(xy: vec2<f32>) -> vec3<f32> {
    let n = xy * 2.0 - 1.0;
    return vec3<f32>(n, sqrt(max(1.0 - dot(n, n), 0.0)));
}

/// Amostra uma layer de material com gradientes explícitos (seguro em fluxo não uniforme).
fn sample_material(layer: i32, uv: vec2<f32>, ddx: vec2<f32>, ddy: vec2<f32>) -> MaterialSample {
    let a = textureSampleGrad(t_material_albedo, s_material, uv, layer, ddx, ddy);
    let n = textureSampleGrad(t_material_normal, s_material, uv, layer, ddx, ddy);
    let h = textureSampleGrad(t_material_height, s_material, uv, layer, ddx, ddy);
    var m: MaterialSample;
    m.albedo = a.rgb;
    m.normal = decode_normal_xy(n.xy);
    m.ao = n.z;
    m.roughness = n.w;
    m.height = h.r;
    return m;
}

/// Pesos do mapeamento triplanar (soma 1). `sharpness` ~4–8.
fn triplanar_weights(n: vec3<f32>, sharpness: f32) -> vec3<f32> {
    var w = pow(abs(n), vec3<f32>(sharpness));
    w = w / max(w.x + w.y + w.z, 1e-5);
    return w;
}

/// Mistura de normais (Reoriented Normal Mapping): base e detalhe em espaço tangente.
fn blend_normals_rnm(base: vec3<f32>, detail: vec3<f32>) -> vec3<f32> {
    let t = base + vec3<f32>(0.0, 0.0, 1.0);
    let u = detail * vec3<f32>(-1.0, -1.0, 1.0);
    return normalize(t * dot(t, u) / t.z - u);
}

/// Aplica normal de espaço tangente com uma base TBN.
fn apply_tangent_normal(tn: vec3<f32>, t: vec3<f32>, b: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    return normalize(tn.x * t + tn.y * b + tn.z * n);
}

// =====================================================================================
// Céu / ambiente
// =====================================================================================

/// Fator de dia (0 noite, 1 dia) pela intensidade do sol.
fn day_factor() -> f32 {
    return clamp(globals.sun_color.w / 7.0, 0.0, 1.0);
}

/// Céu analítico barato (fallback quando o sky_cube ainda não foi preenchido). Sem disco solar.
fn sky_fallback(dir: vec3<f32>) -> vec3<f32> {
    let sun = sun_dir();
    let up = clamp(dir.y, -1.0, 1.0);
    let zenith = vec3<f32>(0.16, 0.34, 0.78) * 1.25;
    let horizon = vec3<f32>(0.66, 0.76, 0.90) * 1.35;
    let t = pow(1.0 - max(up, 0.0), 4.0);
    var col = mix(zenith, horizon, t);
    // abaixo do horizonte: escurece para o tom do chão
    let below = smoothstep(0.0, -0.25, up);
    col = mix(col, globals.ground_ambient.rgb * 1.5 + horizon * 0.25, below);
    let mu = max(dot(dir, sun), 0.0);
    let glow = pow(mu, 8.0) * 0.6 + pow(mu, 64.0) * 1.5;
    col += vec3<f32>(1.0, 0.78, 0.55) * glow * max(sun.y + 0.1, 0.0);
    // pôr do sol avermelha o horizonte
    let low = 1.0 - smoothstep(0.0, 0.35, sun.y);
    col = mix(col, col * vec3<f32>(1.25, 0.85, 0.6), low * t);
    return col * (0.05 + 0.95 * day_factor());
}

/// Céu na direção `dir` (mundo). Usa o sky_cube quando válido.
fn sample_sky(dir: vec3<f32>, lod: f32) -> vec3<f32> {
    if (has_quality(QUALITY_SKY_CUBE) && !view_is(VIEW_KIND_SHADOW)) {
        return textureSampleLevel(t_sky_cube, s_linear_clamp, cube_dir(dir), lod).rgb;
    }
    return sky_fallback(dir);
}

/// Irradiância difusa aproximada (céu borrado + hemisfério).
fn sky_irradiance(n: vec3<f32>) -> vec3<f32> {
    let hemi = mix(globals.ground_ambient.rgb, globals.sky_ambient.rgb, n.y * 0.5 + 0.5);
    if (has_quality(QUALITY_SKY_CUBE)) {
        let lod = max(globals.misc.x - 2.0, 0.0);
        let s = textureSampleLevel(t_sky_cube, s_linear_clamp, cube_dir(n), lod).rgb;
        // abaixo do horizonte o chão reflete menos
        let g = mix(globals.ground_ambient.rgb, s, smoothstep(-0.4, 0.2, n.y));
        return mix(hemi, g, 0.7);
    }
    return hemi;
}

/// Reflexo de ambiente: cubemap dinâmico (rugosidade → mip) com fallback para o céu.
fn sample_env(dir: vec3<f32>, roughness: f32) -> vec3<f32> {
    let env_ok = has_quality(QUALITY_ENV_CUBE) && globals.env_cube_center.w > 0.5 && !view_is(VIEW_KIND_CUBE) && !view_is(VIEW_KIND_SHADOW);
    if (env_ok) {
        let lod = roughness * max(globals.env_cube_mips - 1.0, 0.0);
        return textureSampleLevel(t_env_cube, s_linear_clamp, cube_dir(dir), lod).rgb;
    }
    let sky_lod = roughness * max(globals.misc.x - 1.0, 0.0);
    return sample_sky(dir, sky_lod);
}

// =====================================================================================
// PBR
// =====================================================================================

fn d_ggx(ndh: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = ndh * ndh * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d + 1e-7);
}

/// Visibilidade Smith-GGX correlacionada (= G / (4 n·l n·v)).
fn v_smith_ggx(ndv: f32, ndl: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = ndl * sqrt(ndv * ndv * (1.0 - a2) + a2);
    let gl = ndv * sqrt(ndl * ndl * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn f_schlick(f0: vec3<f32>, vdh: f32) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vdh, 5.0);
}

fn f_schlick_roughness(f0: vec3<f32>, ndv: f32, roughness: f32) -> vec3<f32> {
    return f0 + (max(vec3<f32>(1.0 - roughness), f0) - f0) * pow(1.0 - ndv, 5.0);
}

fn f_schlick_scalar(f0: f32, vdh: f32) -> f32 {
    return f0 + (1.0 - f0) * pow(1.0 - vdh, 5.0);
}

/// Alias de v_smith_ggx.
fn v_smith_ggx_correlated(ndv: f32, ndl: f32, a: f32) -> f32 {
    return v_smith_ggx(ndv, ndl, a);
}

/// BRDF de ambiente analítico (Karis, mobile).
fn env_brdf_approx(f0: vec3<f32>, roughness: f32, ndv: f32) -> vec3<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = roughness * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * ndv)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + ab.y;
}

/// Iluminação completa com sombra explícita (0..1) e luz direta escalável.
fn shade_pbr_ex(albedo: vec3<f32>, n: vec3<f32>, roughness_in: f32, metallic: f32, ao: f32,
                world_pos: vec3<f32>, v: vec3<f32>, shadow: f32) -> vec3<f32> {
    let roughness = clamp(roughness_in, 0.04, 1.0);
    let a = roughness * roughness;
    let l = sun_dir();
    let h = normalize(l + v);
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 1e-4);
    let ndh = max(dot(n, h), 0.0);
    let vdh = max(dot(v, h), 0.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metallic);

    let F = f_schlick(f0, vdh);
    let spec = d_ggx(ndh, a) * v_smith_ggx(ndv, ndl, a) * F;
    let kd = (vec3<f32>(1.0) - F) * (1.0 - metallic);
    let direct = (kd * albedo * INV_PI + spec) * sun_radiance() * ndl * shadow;

    let fr = f_schlick_roughness(f0, ndv, roughness);
    let kd_amb = (vec3<f32>(1.0) - fr) * (1.0 - metallic);
    let diffuse_amb = kd_amb * albedo * sky_irradiance(n);
    let r = reflect(-v, n);
    // horizonte: evita refletir "por baixo" do chão
    let horizon = clamp(1.0 + dot(r, n), 0.0, 1.0);
    let spec_amb = sample_env(r, roughness) * env_brdf_approx(f0, roughness, ndv) * horizon * horizon;
    // ambiente perde um pouco na sombra (oclusão grosseira do céu)
    let amb_occ = mix(0.55, 1.0, shadow);
    return direct + (diffuse_amb + spec_amb) * ao * amb_occ;
}

/// Iluminação PBR padrão: sol (com sombra em cascata) + ambiente do céu + especular de ambiente.
/// `v` = direção do ponto PARA a câmera (normalize(view.camera_pos.xyz - world_pos)).
fn shade_pbr(albedo: vec3<f32>, n: vec3<f32>, roughness: f32, metallic: f32, ao: f32,
             world_pos: vec3<f32>, v: vec3<f32>) -> vec3<f32> {
    let shadow = shadow_factor(world_pos, n);
    return shade_pbr_ex(albedo, n, roughness, metallic, ao, world_pos, v, shadow);
}

// =====================================================================================
// Sombras (cascatas, Z normal)
// =====================================================================================

/// Índice da cascata para um ponto (pela distância ao longo da câmera principal); 4 = fora.
fn shadow_cascade_index(world_pos: vec3<f32>) -> u32 {
    let count = u32(globals.shadow_params.x);
    let d = dot(world_pos - globals.main_camera_pos.xyz, globals.main_camera_dir.xyz);
    var c = 0u;
    loop {
        if (c >= count || d <= globals.shadow_splits[c]) {
            break;
        }
        c = c + 1u;
    }
    return c;
}

fn shadow_sample_cascade(world_pos: vec3<f32>, n: vec3<f32>, c: u32) -> f32 {
    let l = sun_dir();
    let ndl = clamp(dot(n, l), 0.0, 1.0);
    let texel = globals.shadow_texel_world[c];
    // normal offset proporcional ao texel da cascata
    let offset = n * texel * globals.shadow_bias.z * (1.0 - ndl * 0.5);
    let p = globals.shadow_view_proj[c] * vec4<f32>(world_pos + offset, 1.0);
    let ndc = p.xyz / p.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0) {
        return 1.0;
    }
    let slope = sqrt(max(1.0 - ndl * ndl, 0.0)) / max(ndl, 0.05);
    let z = ndc.z - globals.shadow_bias.x - globals.shadow_bias.y * min(slope, 8.0) * globals.shadow_params.z;
    let r = i32(globals.shadow_params.y);
    let ts = globals.shadow_params.z;
    var sum = 0.0;
    var cnt = 0.0;
    for (var y = -r; y <= r; y = y + 1) {
        for (var x = -r; x <= r; x = x + 1) {
            let o = vec2<f32>(f32(x), f32(y)) * ts;
            sum += textureSampleCompareLevel(t_shadow, s_shadow, uv + o, i32(c), z);
            cnt += 1.0;
        }
    }
    return sum / max(cnt, 1.0);
}

/// Sombra das cascatas (1 = iluminado). Cascatas + PCF (raio dos Globals) + bias por inclinação.
fn shadow_factor_cascades(world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    if (globals.shadow_params.w < 0.5 || view_is(VIEW_KIND_SHADOW)) {
        return 1.0;
    }
    if (dot(n, sun_dir()) <= -0.05) {
        return 0.0;
    }
    let count = u32(globals.shadow_params.x);
    let c = shadow_cascade_index(world_pos);
    if (c >= count) {
        return 1.0;
    }
    var s = shadow_sample_cascade(world_pos, n, c);
    // mistura com a próxima cascata perto da borda
    let d = dot(world_pos - globals.main_camera_pos.xyz, globals.main_camera_dir.xyz);
    let end = globals.shadow_splits[c];
    let start = select(0.0, globals.shadow_splits[max(c, 1u) - 1u], c > 0u);
    let blend = smoothstep(end - (end - start) * 0.12, end, d);
    if (blend > 0.0) {
        var next = 1.0;
        if (c + 1u < count) {
            next = shadow_sample_cascade(world_pos, n, c + 1u);
        }
        s = mix(s, next, blend);
    }
    return s;
}

/// Transmitância das nuvens até o sol (mapa 2D do atmosphere em t_aux0).
/// globals.user[2] = (origem x, origem z, 1/tamanho, intensidade); w = 0 desliga.
fn cloud_shadow_factor(world_pos: vec3<f32>) -> f32 {
    let cs = globals.user[2];
    if (cs.w <= 0.0 || view_is(VIEW_KIND_SHADOW)) {
        return 1.0;
    }
    let sun = sun_dir();
    // o mapa guarda a transmitância a partir de y = 0: projeta o ponto ao longo do sol até lá
    let xz = world_pos.xz - sun.xz / max(sun.y, 0.05) * world_pos.y;
    let uv = (xz - cs.xy) * cs.z + 0.5;
    let t = textureSampleLevel(t_aux0, s_linear_clamp, uv, 0.0).r;
    return mix(1.0, t, cs.w);
}

/// Fator de sombra do sol (1 = iluminado): cascatas × nuvens.
fn shadow_factor(world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    return shadow_factor_cascades(world_pos, n) * cloud_shadow_factor(world_pos);
}

// =====================================================================================
// Névoa analítica (altura + distância). Parâmetros nos Globals (atmosphere ajusta).
// =====================================================================================

/// Cor da névoa olhando na direção `dir` (cor base + brilho na direção do sol).
fn fog_color_dir(dir: vec3<f32>) -> vec3<f32> {
    let mu = max(dot(dir, sun_dir()), 0.0);
    let sun_glow = vec3<f32>(1.0, 0.85, 0.6) * pow(mu, 6.0) * 0.5 * day_factor();
    return globals.fog_color.rgb + sun_glow;
}

/// rgb = cor da névoa (in-scatter) já com brilho do sol, a = transmitância (1 = sem névoa).
fn fog_at(world_pos: vec3<f32>) -> vec4<f32> {
    let cam = view.camera_pos.xyz;
    let d = world_pos - cam;
    let dist = length(d);
    let density = globals.fog_params.x;
    let falloff = max(globals.fog_params.y, 1e-5);
    let start = globals.fog_params.w;
    let eff = max(dist - start, 0.0);
    let h0 = cam.y - globals.fog_params.z;
    let dy = d.y * (eff / max(dist, 1e-4));
    var amount = density * exp(-falloff * h0) * eff;
    if (abs(dy) > 1e-3) {
        amount *= (1.0 - exp(-falloff * dy)) / (falloff * dy);
    }
    let trans = max(exp(-amount), 1.0 - globals.fog_color.w);
    let dir = d / max(dist, 1e-4);
    return vec4<f32>(fog_color_dir(dir), trans);
}

/// Aplica a névoa analítica a uma cor opaca.
fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    let f = fog_at(world_pos);
    return mix(f.rgb, color, f.a);
}

// =====================================================================================
// Tonemapping
// =====================================================================================

/// ACES fitted (Stephen Hill): RRT + ODT.
fn aces_fitted(c: vec3<f32>) -> vec3<f32> {
    let m1 = mat3x3<f32>(
        vec3<f32>(0.59719, 0.07600, 0.02840),
        vec3<f32>(0.35458, 0.90834, 0.13383),
        vec3<f32>(0.04823, 0.01566, 0.83777));
    let m2 = mat3x3<f32>(
        vec3<f32>(1.60475, -0.10208, -0.00327),
        vec3<f32>(-0.53108, 1.10813, -0.07276),
        vec3<f32>(-0.07367, -0.00605, 1.07602));
    let v = m1 * c;
    let a = v * (v + 0.0245786) - 0.000090537;
    let b = v * (0.983729 * v + 0.4329510) + 0.238081;
    return clamp(m2 * (a / b), vec3<f32>(0.0), vec3<f32>(1.0));
}

/// ACES aproximado (Narkowicz), mais barato.
fn aces_approx(x_in: vec3<f32>) -> vec3<f32> {
    let x = x_in * 0.6;
    return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Linear → sRGB (para saídas que não são *Srgb).
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}
