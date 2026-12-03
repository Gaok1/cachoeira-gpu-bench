// Geração da grama (vegetation), todo frame: uma thread por ponto de uma grade presa ao mundo
// em volta da câmera do slot. Cada ponto passa por: raio + afinamento com a distância, frustum,
// altura do terreno (nada abaixo d'água), inclinação/areia/umidade/manchas e, se sobreviver,
// vira uma lâmina (Bézier com vento e rajadas já avaliados aqui) num buffer de lâminas com dois
// baldes de LOD: perto (todos os segmentos, cresce do início) e longe (cresce do fim).
// args: [perto: vc, ic, fv, fi][longe: vc, ic, fv, fi][total, -, -, -]

@group(2) @binding(0) var<uniform> gp: GrassParams;
@group(2) @binding(1) var<storage, read_write> blades_out: array<Blade>;
@group(2) @binding(2) var<storage, read_write> gargs: array<atomic<u32>>;

var<workgroup> wg_near: atomic<u32>;
var<workgroup> wg_far: atomic<u32>;
var<workgroup> wg_base_near: u32;
var<workgroup> wg_base_far: u32;
var<workgroup> wg_ok: u32;

struct GenResult {
    blade: Blade,
    bucket: u32,   // 0 nada, 1 perto, 2 longe
};

fn rand01(h: u32) -> f32 {
    return f32(h & 0xffffu) / 65535.0;
}

fn grassiness(p: vec3<f32>, n: vec3<f32>) -> f32 {
    // densidade de grama do splat do terreno (rocha/areia/cascalho já descontados)
    var g = terrain_splat(p.xz).r;
    let slope = 1.0 - n.y;
    g = g * (1.0 - smoothstep(0.24, 0.40, slope));
    // cumes altos ficam ralos
    g = g * (1.0 - 0.85 * smoothstep(150.0, 230.0, p.y));
    // spray da cachoeira: o musgo do splat fica sem lâminas
    let d_fall = length(p.xz - vec2<f32>(FALL_IMPACT.x, FALL_IMPACT.z - 8.0));
    g = g * smoothstep(30.0, 58.0, d_fall);
    // leito do rio no platô
    if (p.z < CLIFF_Z - 2.0 && p.y < RIVER_BED + 1.3) {
        g = 0.0;
    }
    // clareiras e touceiras
    let patches = value_noise2(p.xz * 0.04 + vec2<f32>(7.3, 1.9));
    g = g * mix(0.25, 1.0, smoothstep(0.22, 0.5, patches));
    return clamp(g, 0.0, 1.0);
}

fn make_blade(ix: i32, iz: i32) -> GenResult {
    var r: GenResult;
    r.bucket = 0u;
    var h = pcg((bitcast<u32>(ix) * 1664525u) ^ pcg(bitcast<u32>(iz) + 0x9e3779b9u));
    let r0 = rand01(h);
    let r1 = rand01(h >> 16u);
    h = pcg(h);
    let r2 = rand01(h);
    let r3 = rand01(h >> 16u);
    h = pcg(h);
    let r4 = rand01(h);
    let r5 = rand01(h >> 16u);
    h = pcg(h);
    let r6 = rand01(h);
    let r7 = rand01(h >> 16u);
    let seed_bits = pcg(h) >> 20u;

    let s = gp.lattice.x;
    let xz = (vec2<f32>(f32(ix), f32(iz)) + vec2<f32>(r0, r1)) * s;
    let cam = gp.cam.xyz;
    let radius = gp.cam.w;
    let d2 = length(xz - cam.xz);
    if (d2 > radius) {
        return r;
    }
    // afinamento com a distância (densidade cheia até lattice.y)
    let keep = clamp(gp.lattice.y / max(d2, 1e-3), gp.lattice.z, 1.0);
    if (r2 > keep) {
        return r;
    }
    // coluna vertical contra o frustum antes de ler o heightmap
    for (var i = 0u; i < 6u; i = i + 1u) {
        let pl = gp.planes[i];
        let a = dot(pl.xyz, vec3<f32>(xz.x, -20.0, xz.y)) + pl.w;
        let b = dot(pl.xyz, vec3<f32>(xz.x, 450.0, xz.y)) + pl.w;
        if (max(a, b) < -1.5) {
            return r;
        }
    }
    let ground = terrain_height(xz);
    if (ground < WATER_LEVEL + 0.25) {
        return r;
    }
    let p = vec3<f32>(xz.x, ground, xz.y);
    let d3 = distance(p, cam);
    if (d3 > radius) {
        return r;
    }
    // touceiras: altura em manchas
    let clump = value_noise2(xz * 0.35 + vec2<f32>(3.7, 8.1));
    var height = gp.shape.x * (0.55 + 0.8 * r3) * (0.65 + 0.6 * clump);
    // some suavemente na borda do raio e perto do limiar de afinamento (sem estalo)
    height = height * smoothstep(radius, radius * 0.85, d3) * smoothstep(0.0, 0.15, (keep - r2) / keep);
    if (height < 0.02) {
        return r;
    }
    // esfera da lâmina contra o frustum
    let center = p + vec3<f32>(0.0, height * 0.5, 0.0);
    let br = height * 0.7 + 0.2;
    for (var i = 0u; i < 6u; i = i + 1u) {
        let pl = gp.planes[i];
        if (dot(pl.xyz, center) + pl.w < -br) {
            return r;
        }
    }
    let e = 0.6;
    let hx = terrain_height(xz + vec2<f32>(e, 0.0));
    let hz = terrain_height(xz + vec2<f32>(0.0, e));
    let n = normalize(vec3<f32>(ground - hx, e, ground - hz));
    if (r4 > grassiness(p, n)) {
        return r;
    }

    // tipo: flores em prados (manchas), ervas largas, palha seca
    var kind = BLADE_GRASS;
    let meadow = value_noise2(xz * 0.03 + vec2<f32>(3.1, 4.4));
    let dry_zone = value_noise2(xz * 0.012 + vec2<f32>(9.2, 2.6));
    if (r6 < gp.shape.z * smoothstep(0.45, 0.8, meadow) * 2.5) {
        kind = BLADE_FLOWER;
    } else if (r6 > 0.94) {
        kind = BLADE_HERB;
    } else if (r7 < smoothstep(0.55, 0.85, dry_zone) * 0.6) {
        kind = BLADE_DRY;
    }
    var width = gp.shape.w * (0.7 + 0.6 * r7);
    var lean = 0.12 + 0.42 * r5;
    if (kind == BLADE_HERB) {
        width = width * 2.6;
        height = height * 0.55;
        lean = lean * 1.4;
    } else if (kind == BLADE_FLOWER) {
        width = width * 0.6;
        height = height * (0.85 + 0.35 * r3);
        lean = lean * 0.4;
    }
    // compensa a densidade menor longe com lâminas mais largas
    width = min(width / sqrt(keep), BLADE_MAX_WIDTH);

    // vento: direção global + rajadas que viajam com o vento + tremulação por lâmina
    let yaw = r5 * TAU;
    let facing = vec3<f32>(cos(yaw), 0.0, sin(yaw));
    var bend = vec3<f32>(0.0);
    let ws = globals.wind.z * gp.shape.y;
    if (ws > 0.0) {
        let wdir = normalize(globals.wind.xy + vec2<f32>(1e-5, 0.0));
        let t = gp.misc.x;
        let q = xz * 0.045 - wdir * t * 1.7;
        let g1 = value_noise2(q);
        let g2 = value_noise2(q * 2.9 + vec2<f32>(13.1, 7.7));
        let gust = smoothstep(0.3, 0.95, g1 * 0.65 + g2 * 0.35);
        let phase = r5 * TAU + dot(xz, wdir) * 0.7;
        let flutter = sin(t * (2.2 + r3 * 1.8) + phase);
        let amount = ws * (0.10 + 0.8 * gust * (0.6 + gp.misc.y)) + ws * 0.07 * flutter;
        let side = vec3<f32>(-wdir.y, 0.0, wdir.x) * sin(t * 1.3 + phase * 1.7) * 0.07 * ws;
        bend = vec3<f32>(wdir.x, 0.0, wdir.y) * amount + side;
        if (kind == BLADE_FLOWER) {
            bend = bend * 0.6;
        }
    }
    var v2 = vec3<f32>(0.0, height, 0.0) + facing * (lean * height) + bend * height;
    v2.y = max(v2.y, height * 0.08);
    // ponto de controle e conservação de comprimento (Jahrmann & Wimmer 2017)
    let lproj = length(v2.xz);
    var v1 = vec3<f32>(0.0, height * max(1.0 - lproj / height, 0.05 * max(lproj / height, 1.0)), 0.0);
    let l0 = length(v2);
    let l1 = length(v1) + length(v2 - v1);
    let len = (2.0 * l0 + l1) / 3.0;
    let kk = height / max(len, 1e-4);
    v1 = v1 * kk;
    v2 = v1 + (v2 - v1) * kk;

    var b: Blade;
    b.base = p;
    let wq = u32(clamp(width / BLADE_MAX_WIDTH, 0.0, 1.0) * 255.0);
    b.packed = (u32(r5 * 255.0) & 255u) | (wq << 8u) | (kind << 16u) | (seed_bits << 20u);
    b.ctrl = vec4<u32>(
        pack2x16float(v1.xy),
        pack2x16float(vec2<f32>(v1.z, v2.x)),
        pack2x16float(v2.yz),
        pack2x16snorm(oct_encode(n)),
    );
    r.blade = b;
    r.bucket = select(2u, 1u, d3 < gp.lattice.w);
    return r;
}

@compute @workgroup_size(8, 8)
fn generate(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li == 0u) {
        atomicStore(&wg_near, 0u);
        atomicStore(&wg_far, 0u);
    }
    workgroupBarrier();
    var res: GenResult;
    res.bucket = 0u;
    var local_i = 0u;
    if (gid.x < u32(gp.origin.z) && gid.y < u32(gp.origin.w)) {
        res = make_blade(gp.origin.x + i32(gid.x), gp.origin.y + i32(gid.y));
        if (res.bucket == 1u) {
            local_i = atomicAdd(&wg_near, 1u);
        } else if (res.bucket == 2u) {
            local_i = atomicAdd(&wg_far, 1u);
        }
    }
    workgroupBarrier();
    if (li == 0u) {
        let nn = atomicLoad(&wg_near);
        let nf = atomicLoad(&wg_far);
        var ok = 0u;
        if (nn + nf > 0u) {
            // orçamento: o workgroup entra inteiro ou fica de fora
            let t = atomicAdd(&gargs[8], nn + nf);
            if (t + nn + nf <= gp.counts.x) {
                ok = 1u;
                wg_base_near = atomicAdd(&gargs[1], nn);
                wg_base_far = atomicAdd(&gargs[5], nf);
            }
        }
        wg_ok = ok;
    }
    workgroupBarrier();
    if (wg_ok == 1u && res.bucket != 0u) {
        if (res.bucket == 1u) {
            blades_out[wg_base_near + local_i] = res.blade;
        } else {
            blades_out[gp.counts.x - 1u - (wg_base_far + local_i)] = res.blade;
        }
    }
}
