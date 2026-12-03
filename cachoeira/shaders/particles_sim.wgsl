// Simulação das partículas da cachoeira (dono: waterfall). Compute, uma thread por partícula:
// emissão no lip com jitter, gravidade, arrasto quadrático, turbulência 3D que cresce na queda,
// colisão com a água e com o heightmap → respingo ou névoa, reciclagem. Subpassos em registrador.
// Groups 0/1 = view principal (globals, heightmap, shadow map do frame anterior).

@group(2) @binding(1) var<storage, read_write> particles: array<Particle>;

fn wf_wind() -> vec3<f32> {
    let w = globals.wind;
    return vec3<f32>(w.x, 0.0, w.y) * w.z;
}

fn ground_at(p: vec3<f32>) -> f32 {
    return max(terrain_height(p.xz), globals.water_level);
}

fn next_seed(old: u32, idx: u32) -> u32 {
    return pcg(old ^ (wf.counts.w * 0x27d4eb2du) ^ (idx * 0x165667b1u)) & 0x3fffffu;
}

/// Turbulência barata: 3 ruídos de valor 3D deslocados, rolando com o tempo.
fn turbulence(p: vec3<f32>, t: f32) -> vec3<f32> {
    let q = p * vec3<f32>(0.45, 0.22, 0.45) + vec3<f32>(0.0, t * 1.3, t * 0.4);
    return vec3<f32>(
        value_noise3(q),
        value_noise3(q + vec3<f32>(17.3, 3.1, 9.7)),
        value_noise3(q + vec3<f32>(-7.9, 23.3, 5.1))) * 2.0 - 1.0;
}

/// Nova gota no lip: espalhada pela largura (mais densa no meio, como a lâmina, que afina nas
/// bordas), velocidade da lâmina + jitter.
fn spawn_fall(seed: u32) -> Particle {
    let r0 = pt_rand(seed, 0u) * 2.0 - 1.0;
    let s = sign(r0) * pow(abs(r0), 1.5);
    var p: Particle;
    p.pos = vec3<f32>(
        LIP_CENTER.x + s * LIP_HALF_WIDTH,
        LIP_CENTER.y + (pt_rand(seed, 1u) - 0.4) * 0.5,
        LIP_CENTER.z - 0.2 + pt_rand(seed, 2u) * 0.5);
    let vz = sheet_vz(s, 0.0) + (pt_rand(seed, 3u) - 0.4) * 1.1;
    p.vel = vec3<f32>(s * 0.45 + (pt_rand(seed, 4u) - 0.5) * 0.5, (pt_rand(seed, 5u) - 0.3) * 0.8, vz);
    p.age = 0.0;
    p.info = pt_pack(PT_FALL, 1.0, seed);
    return p;
}

/// Gota bateu (água ou rocha): vira névoa (candidatas), respingo, ou recicla.
fn impact(p_in: Particle, prev: vec3<f32>, idx: u32, on_rock: bool) -> Particle {
    var p = p_in;
    let seed = next_seed(pt_seed(p.info), idx);
    let light = pt_light(p.info);
    let speed = length(p.vel);
    let ang = pt_rand(seed, 13u) * TAU;
    // a água espalha para longe do paredão (+z)
    let away = normalize(vec3<f32>(cos(ang), 0.0, sin(ang)) + vec3<f32>(0.0, 0.0, 0.7));
    var base = p.pos;
    var up = vec3<f32>(0.0, 1.0, 0.0);
    if (on_rock) {
        // volta para fora da rocha e usa a normal do terreno
        base = prev;
        up = terrain_normal(prev.xz);
    } else {
        base.y = globals.water_level;
    }
    let r = pt_rand(seed, 11u);
    if (wf_mist_candidate(idx)) {
        p.pos = base + up * (0.4 + pt_rand(seed, 14u) * 1.6);
        // pluma: sai mais para cima do que para os lados
        p.vel = away * (1.0 + 3.5 * pt_rand(seed, 15u)) + up * (2.0 + 4.0 * pt_rand(seed, 16u));
        p.age = 0.0;
        p.info = pt_pack(PT_MIST, light, seed);
    } else if (r < 0.8) {
        let out_speed = speed * (0.12 + 0.36 * pt_rand(seed, 17u));
        let cone = normalize(away * (0.25 + 1.0 * pt_rand(seed, 18u)) + up * (0.8 + 0.6 * pt_rand(seed, 19u)));
        p.pos = base + up * 0.06;
        p.vel = cone * out_speed;
        p.age = 0.0;
        p.info = pt_pack(PT_SPLASH, light, seed);
    } else {
        p = spawn_fall(seed);
    }
    return p;
}

fn step_particle(p_in: Particle, idx: u32, dt: f32, t: f32) -> Particle {
    var p = p_in;
    let kind = pt_type(p.info);
    let seed = pt_seed(p.info);
    let prev = p.pos;
    p.age += dt;
    if (kind == PT_FALL) {
        let size_r = pt_rand(seed, 9u);
        // gotas pequenas freiam mais (spray que se solta da lâmina)
        let drag = mix(0.004, 0.05, size_r * size_r);
        let rel = p.vel - wf_wind();
        var a = vec3<f32>(0.0, -GRAVITY, 0.0) - drag * rel * length(rel);
        // a lâmina se desfaz: turbulência cresce com o tempo de queda
        // (a coluna d'água fica coesa em cima; spray solto embaixo)
        let k = 0.25 + 3.0 * smoothstep(0.8, 3.0, p.age);
        a += turbulence(p.pos, t) * k * mix(0.4, 1.6, size_r);
        p.vel += a * dt;
        p.pos += p.vel * dt;
        let th = terrain_height(p.pos.xz);
        if (p.pos.y < max(th, globals.water_level)) {
            p = impact(p, prev, idx, th > globals.water_level);
        }
    } else if (kind == PT_SPLASH) {
        let rel = p.vel - wf_wind();
        let a = vec3<f32>(0.0, -GRAVITY, 0.0) - 0.07 * rel * length(rel) + turbulence(p.pos * 2.0, t) * 1.5;
        p.vel += a * dt;
        p.pos += p.vel * dt;
        let th = terrain_height(p.pos.xz);
        if (th > p.pos.y + 0.5) {
            // entrou na rocha: rebate sem atravessar
            p.pos = prev;
            p.vel = reflect(p.vel, terrain_normal(prev.xz)) * 0.3;
        }
        if ((p.pos.y < max(th, globals.water_level) && p.vel.y < 0.0) || p.age > pt_life(PT_SPLASH, seed)) {
            p = spawn_fall(next_seed(seed, idx));
        }
    } else if (kind == PT_MIST) {
        // névoa: relaxa para o vento + subida lenta, turbulência larga
        let life = pt_life(PT_MIST, seed);
        let goal = wf_wind() * 0.4 + vec3<f32>(0.0, 0.7 + 1.4 * pt_rand(seed, 12u), 0.0)
            + turbulence(p.pos * 0.35, t * 0.5) * 2.4;
        p.vel += (goal - p.vel) * (1.0 - exp(-0.9 * dt));
        p.pos += p.vel * dt;
        let th = terrain_height(p.pos.xz);
        if (th > p.pos.y + 1.0) {
            p.pos = prev;
            p.vel = reflect(p.vel, terrain_normal(prev.xz)) * 0.2;
        }
        let g = max(th, globals.water_level) + 0.5;
        if (p.pos.y < g) {
            p.pos.y = g;
            p.vel.y = abs(p.vel.y) * 0.3;
        }
        if (p.age > life) {
            p = spawn_fall(next_seed(seed, idx));
        }
    } else {
        p = spawn_fall(next_seed(seed ^ 0x5bd1e995u, idx));
    }
    // fora da área útil ou presa: recicla
    let q = p.pos;
    if (abs(q.x) > 420.0 || q.z > 250.0 || q.z < -700.0 || q.y > 260.0 || q.y < -20.0 || p.age > 14.0) {
        p = spawn_fall(next_seed(pt_seed(p.info) ^ 0x2545f491u, idx));
    }
    return p;
}

/// Sol visível no ponto (1 amostra com comparação = 2×2 PCF de graça). Shadow map do frame anterior.
fn sun_visibility(p: vec3<f32>) -> f32 {
    if (globals.shadow_params.w < 0.5) {
        return 1.0;
    }
    let count = u32(globals.shadow_params.x);
    let c = shadow_cascade_index(p);
    if (c >= count) {
        return 1.0;
    }
    let s = globals.shadow_view_proj[c] * vec4<f32>(p, 1.0);
    let ndc = s.xyz / s.w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || ndc.z > 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(t_shadow, s_shadow, uv, i32(c), ndc.z - 0.0015);
}

@compute @workgroup_size(256)
fn cs_simulate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= wf.counts.x) {
        return;
    }
    var p = particles[idx];
    let n = max(wf.counts.y, 1u);
    let dt = wf.sim.x / f32(n);
    let t = wf_time();
    if (dt > 0.0) {
        for (var i = 0u; i < n; i = i + 1u) {
            p = step_particle(p, idx, dt, t + dt * f32(i));
        }
    }
    p.info = pt_pack(pt_type(p.info), sun_visibility(p.pos), pt_seed(p.info));
    particles[idx] = p;
}

/// Estado inicial já em regime: gotas espalhadas ao longo da queda, névoa e respingos no poço.
@compute @workgroup_size(256)
fn cs_init(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= wf.init.y) {
        return;
    }
    let idx = wf.init.x + gid.x;
    if (idx >= wf.counts.x) {
        return;
    }
    let seed = pcg(idx * 0x9E3779B9u ^ wf.init.z) & 0x3fffffu;
    var p = spawn_fall(seed);
    let r = pt_rand(seed, 20u);
    let mist_ok = wf_mist_candidate(idx);
    let impact_c = vec2<f32>(LIP_CENTER.x, LIP_CENTER.z + FALL_SPEED0 * 3.2);
    if (mist_ok && r < 0.66) {
        let life = pt_life(PT_MIST, seed);
        let age = pt_rand(seed, 21u) * life;
        let ang = pt_rand(seed, 22u) * TAU;
        let rad = 2.0 + (2.0 + age * 3.0) * pt_rand(seed, 23u);
        let xz = impact_c + vec2<f32>(cos(ang) * rad * 1.5, abs(sin(ang)) * rad);
        let g = max(terrain_height(xz), globals.water_level);
        p.pos = vec3<f32>(xz.x, g + 0.6 + age * (0.5 + 1.1 * pt_rand(seed, 12u)), xz.y);
        p.vel = vec3<f32>(0.0, 0.8, 0.0) + wf_wind() * 0.8;
        p.age = age;
        p.info = pt_pack(PT_MIST, 1.0, seed);
    } else if (!mist_ok && r < 0.12) {
        let life = pt_life(PT_SPLASH, seed);
        let age = pt_rand(seed, 21u) * life * 0.6;
        let ang = pt_rand(seed, 22u) * TAU;
        let v0 = normalize(vec3<f32>(cos(ang), 1.3, sin(ang) * 0.5 + 0.7)) * (3.0 + 8.0 * pt_rand(seed, 23u));
        let x0 = vec3<f32>((pt_rand(seed, 24u) * 2.0 - 1.0) * LIP_HALF_WIDTH, globals.water_level + 0.1, impact_c.y + (pt_rand(seed, 25u) - 0.5) * 4.0);
        p.pos = x0 + v0 * age + vec3<f32>(0.0, -0.5 * GRAVITY * age * age, 0.0);
        p.pos.y = max(p.pos.y, ground_at(p.pos) + 0.1);
        p.vel = v0 + vec3<f32>(0.0, -GRAVITY * age, 0.0);
        p.age = age;
        p.info = pt_pack(PT_SPLASH, 1.0, seed);
    } else {
        let tf = pt_rand(seed, 21u) * 3.25;
        let q = p.pos + p.vel * tf + vec3<f32>(0.0, -0.5 * GRAVITY * tf * tf, 0.0);
        let th = terrain_height(q.xz);
        // trajetória que entrou na rocha: começa no lip mesmo
        if (th < q.y) {
            p.pos = vec3<f32>(q.x, max(q.y, globals.water_level + 0.05), q.z);
            p.vel = p.vel + vec3<f32>(0.0, -GRAVITY * tf, 0.0);
            p.age = tf;
        }
    }
    particles[idx] = p;
}
