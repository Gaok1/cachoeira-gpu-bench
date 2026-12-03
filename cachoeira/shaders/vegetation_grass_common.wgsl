// Tipos compartilhados entre grass_gen.wgsl (compute) e grass.wgsl (render). Dono: vegetation.

// Lâmina gerada por frame (32 B). Curva de Bézier quadrática: p0 = base, p1 = base + v1, p2 = base + v2.
struct Blade {
    base: vec3<f32>,
    packed: u32,        // 0-7 orientação, 8-15 largura, 16-19 tipo, 20-31 semente
    ctrl: vec4<u32>,    // x: v1.xy, y: (v1.z, v2.x), z: v2.yz (pack2x16float), w: normal do terreno (oct snorm)
};

// Um "slot" de geração (view principal, reflexo da água, reflexo do espelho).
struct GrassParams {
    planes: array<vec4<f32>, 6>,
    cam: vec4<f32>,       // xyz câmera do slot, w raio R
    lattice: vec4<f32>,   // x espaçamento da grade (m), y raio de densidade cheia, z densidade mínima, w distância do LOD
    origin: vec4<i32>,    // x ix0, y iz0, z nx, w nz
    shape: vec4<f32>,     // x altura (m), y multiplicador de vento, z fração de flores, w largura base (m)
    counts: vec4<u32>,    // x capacidade, y segmentos perto, z segmentos longe, w slot
    misc: vec4<f32>,      // x tempo, y rajada
};

const BLADE_GRASS: u32 = 0u;
const BLADE_HERB: u32 = 1u;
const BLADE_FLOWER: u32 = 2u;
const BLADE_DRY: u32 = 3u;
const BLADE_MAX_WIDTH: f32 = 0.16;

fn oct_wrap(v: vec2<f32>) -> vec2<f32> {
    return (vec2<f32>(1.0) - abs(v.yx)) * select(vec2<f32>(-1.0), vec2<f32>(1.0), v >= vec2<f32>(0.0));
}

fn oct_encode(n: vec3<f32>) -> vec2<f32> {
    var p = n.xz / (abs(n.x) + abs(n.y) + abs(n.z));
    if (n.y < 0.0) {
        p = oct_wrap(p);
    }
    return p;
}

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, 1.0 - abs(e.x) - abs(e.y), e.y);
    if (n.y < 0.0) {
        let xz = oct_wrap(n.xz);
        n = vec3<f32>(xz.x, n.y, xz.y);
    }
    return normalize(n);
}
