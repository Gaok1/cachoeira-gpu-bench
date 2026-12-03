// Ondulações do poço da cachoeira (dono: water): equação de onda 2D em compute (leapfrog),
// excitada pela turbulência da linha de impacto e por gotas aleatórias em volta do poço.
// Estado (h, h_anterior) em storage buffers (ping-pong); saída para o render em Rgba16Float:
// (h, ∂h/∂x, ∂h/∂z, energia) com mips. Margem (terreno acima da água) reflete; borda do domínio absorve.

struct RippleParams {
    res: u32,
    frame: u32,
    drops: u32,
    frozen: u32,         // 1 = tempo pausado (copia o estado sem avançar)
    origin: vec2<f32>,   // canto (x, z) do domínio
    size: f32,           // lado do domínio (m)
    dt: f32,
    c2: f32,             // (c·dt/dx)²
    damping: f32,
    time: f32,
    _pad: f32,
    impact: vec4<f32>,   // x z do impacto, y meia largura, z turbulência (m), w força das gotas (m)
    hm: vec4<f32>,       // x nível da água
};

@group(2) @binding(0) var<uniform> rp: RippleParams;
@group(2) @binding(1) var<storage, read> state_in: array<vec2<f32>>;
@group(2) @binding(2) var<storage, read_write> state_out: array<vec2<f32>>;
@group(2) @binding(3) var rip_heightmap: texture_2d<f32>;
@group(2) @binding(4) var ripple_out: texture_storage_2d_array<rgba16float, write>;

fn rip_idx(i: vec2<i32>) -> u32 {
    let m = i32(rp.res) - 1;
    let c = clamp(i, vec2<i32>(0), vec2<i32>(m));
    return u32(c.y) * rp.res + u32(c.x);
}

/// Altura do terreno (bilinear manual, mesma convenção de terrain_height).
fn rip_ground(xz: vec2<f32>) -> f32 {
    let dims_u = textureDimensions(rip_heightmap, 0);
    let dims = vec2<f32>(dims_u);
    if (dims.x < 2.0) {
        return -100.0;
    }
    let texel = TERRAIN_SIZE / dims.x;
    let f = clamp((xz + vec2<f32>(TERRAIN_HALF)) / texel - 0.5, vec2<f32>(0.0), dims - 1.0);
    let i0 = vec2<i32>(floor(f));
    let i1 = min(i0 + 1, vec2<i32>(dims_u) - 1);
    let t = f - floor(f);
    let a = textureLoad(rip_heightmap, i0, 0).r;
    let b = textureLoad(rip_heightmap, vec2<i32>(i1.x, i0.y), 0).r;
    let c = textureLoad(rip_heightmap, vec2<i32>(i0.x, i1.y), 0).r;
    let d = textureLoad(rip_heightmap, i1, 0).r;
    return mix(mix(a, b, t.x), mix(c, d, t.x), t.y);
}

fn forcing(w: vec2<f32>, dx: f32) -> f32 {
    var f = 0.0;
    // turbulência contínua onde a lâmina bate
    let dz = (w.y - rp.impact.x) / 3.0;
    let ax = max(abs(w.x) - rp.impact.y, 0.0) / 2.5;
    let mask = exp(-(dz * dz + ax * ax));
    if (mask > 0.01) {
        let n = value_noise3(vec3<f32>(w * 1.4, rp.time * 6.0)) - 0.5;
        let n2 = value_noise3(vec3<f32>(w * 3.1 + 7.0, rp.time * 11.0)) - 0.5;
        f += (n + 0.5 * n2) * rp.impact.z * mask;
    }
    // gotas: concentradas no impacto, cauda até ~35 m
    let radius = max(0.28, 1.7 * dx);
    let inv_r2 = 1.0 / (radius * radius);
    for (var k = 0u; k < rp.drops; k = k + 1u) {
        let hv = pcg3d(vec3<u32>(rp.frame, k, 0x51ed27u));
        let r = vec3<f32>(hv) * U32_TO_UNIT;
        let ang = r.x * TAU;
        let dist = r.y * r.y * 34.0;
        let base = vec2<f32>((r.z * 2.0 - 1.0) * rp.impact.y, rp.impact.x);
        let c = base + vec2<f32>(cos(ang), sin(ang)) * dist;
        let d2 = dot(w - c, w - c) * inv_r2;
        if (d2 < 9.0) {
            let strength = 0.35 + 0.65 * fract(r.x * 37.13 + r.z * 11.7);
            f -= rp.impact.w * strength * exp(-d2);
        }
    }
    return f;
}

@compute @workgroup_size(8, 8, 1)
fn simulate(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= rp.res || id.y >= rp.res) {
        return;
    }
    let i = vec2<i32>(id.xy);
    let s = state_in[rip_idx(i)];
    let h = s.x;
    let hp = s.y;
    let hl = state_in[rip_idx(i - vec2<i32>(1, 0))].x;
    let hr = state_in[rip_idx(i + vec2<i32>(1, 0))].x;
    let hd = state_in[rip_idx(i - vec2<i32>(0, 1))].x;
    let hu = state_in[rip_idx(i + vec2<i32>(0, 1))].x;
    let dx = rp.size / f32(rp.res);
    let w = rp.origin + (vec2<f32>(id.xy) + 0.5) * dx;

    // esponja nas bordas do domínio (absorve em vez de refletir)
    let e = f32(min(min(id.x, id.y), min(rp.res - 1u - id.x, rp.res - 1u - id.y))) / f32(rp.res);
    let sponge = 1.0 - smoothstep(0.0, 0.07, e);

    var next = vec2<f32>(h, hp);
    if (rp.frozen == 0u) {
        let lap = hl + hr + hd + hu - 4.0 * h;
        var hn = (2.0 * h - hp + rp.c2 * lap) * (1.0 - rp.damping - sponge * 0.1);
        hn += forcing(w, dx);
        // terra firme: parede refletora
        if (rip_ground(w) > rp.hm.x - 0.05) {
            hn = 0.0;
        }
        next = vec2<f32>(clamp(hn, -2.0, 2.0), h);
    }
    state_out[rip_idx(i)] = next;

    let gx = (hr - hl) / (2.0 * dx);
    let gz = (hu - hd) / (2.0 * dx);
    let energy = saturate(abs(h - hp) / max(rp.dt, 1e-3) * 1.5 + abs(h) * 2.0);
    textureStore(ripple_out, i, 0, vec4<f32>(h, gx, gz, energy) * (1.0 - sponge));
}
