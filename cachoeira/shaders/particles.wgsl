// Render das partículas da cachoeira (dono: waterfall). Vertex pulling do storage buffer
// (6 vértices por partícula, sem instância): gotas e respingos viram billboards esticados pela
// velocidade; névoa vira nuvem suave girando. Luz do sol com espalhamento para frente
// (Henyey-Greenstein), sombra calculada na simulação, arco-íris na névoa, névoa analítica,
// soft particles com a cópia de depth e alpha pré-multiplicado (sem ordenação).
// instance_index = passo de amostragem (1 na Main; >1 nos reflexos desenha 1 a cada N).

@group(2) @binding(1) var<storage, read> particles: array<Particle>;

struct POut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) @interpolate(flat) params: vec4<f32>, // x alpha, y tipo, z espessura (m), w semente
};

fn degenerate() -> POut {
    var o: POut;
    o.clip = vec4<f32>(2.0, 2.0, -1.0, 1.0);
    o.uv = vec2<f32>(0.0);
    o.color = vec3<f32>(0.0);
    o.params = vec4<f32>(0.0);
    return o;
}

fn any_perp(dir: vec3<f32>) -> vec3<f32> {
    var r = cross(dir, vec3<f32>(0.0, 1.0, 0.0));
    if (dot(r, r) < 1e-6) {
        r = cross(dir, vec3<f32>(1.0, 0.0, 0.0));
    }
    return normalize(r);
}

@vertex
fn vs_particle(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> POut {
    let stride = max(inst, 1u);
    let pi = (vid / 6u) * stride;
    if (pi >= wf.counts.x) {
        return degenerate();
    }
    let p = particles[pi];
    let kind = pt_type(p.info);
    if (kind == PT_DEAD) {
        return degenerate();
    }
    let cam = view.camera_pos.xyz;
    let d = p.pos - cam;
    let dist = length(d);
    if (dist < 0.25) {
        return degenerate();
    }
    let dir = d / dist;

    let c0 = view.view_proj * vec4<f32>(p.pos, 1.0);
    if (c0.w < view.near * 2.0) {
        return degenerate();
    }

    let seed = pt_seed(p.info);
    let rnd = pt_rand(seed, 30u);
    let size = wf.sim.z;
    // menos partículas desenhadas nos reflexos: compensa a opacidade
    let dens = wf.sim.w * sqrt(f32(stride));

    var half_a: f32;
    var half_b: f32;
    var alpha: f32;
    var ax_a: vec3<f32>;
    var ax_b: vec3<f32>;
    if (kind == PT_MIST) {
        let life = pt_life(PT_MIST, seed);
        let x = clamp(p.age / life, 0.0, 1.0);
        let r = (1.1 + 2.4 * rnd) * (0.5 + 0.5 * size) * (0.45 + 0.9 * sqrt(x));
        half_a = r;
        half_b = r;
        // população de névoa é limitada: normaliza pela contagem dela, não pelo total
        alpha = 0.05 * wf.extra.x * sqrt(f32(stride)) * smoothstep(0.0, 0.1, x) * (1.0 - smoothstep(0.5, 1.0, x));
        let right = any_perp(dir);
        let up = cross(right, dir);
        let ang = rnd * TAU + p.age * (rnd - 0.5) * 0.7;
        ax_a = right * cos(ang) + up * sin(ang);
        ax_b = up * cos(ang) - right * sin(ang);
    } else {
        let r = select(0.09 + 0.22 * rnd, 0.05 + 0.11 * rnd, kind == PT_SPLASH) * size;
        // estica na velocidade projetada na tela (rastro de ~1/35 s)
        let vp = p.vel - dot(p.vel, dir) * dir;
        let vl = length(vp);
        ax_a = select(any_perp(dir), vp / max(vl, 1e-4), vl > 1e-3);
        ax_b = normalize(cross(dir, ax_a));
        half_a = r + vl * 0.028;
        half_b = r;
        if (kind == PT_SPLASH) {
            let x = clamp(p.age / pt_life(PT_SPLASH, seed), 0.0, 1.0);
            alpha = 0.6 * dens * (1.0 - x * x);
        } else {
            // a lâmina já desenha o miolo: a gota só aparece quando se solta dela (na frente ou
            // além da borda) ou quando a queda se desfaz embaixo
            let tf = sqrt(max(2.0 * (LIP_CENTER.y - p.pos.y) / GRAVITY, 0.0));
            // parte cheia da lâmina (~85% do lip, ver sheet_look)
            let ext = LIP_HALF_WIDTH * 0.85 * sheet_spread(tf, 0.0);
            let s_est = clamp((p.pos.x - LIP_CENTER.x) / ext, -1.0, 1.0);
            let sep_front = p.pos.z - (LIP_CENTER.z + sheet_vz(s_est, 0.0) * tf);
            let sep_side = abs(p.pos.x - LIP_CENTER.x) - ext;
            let sep = max(sep_front - 0.4, sep_side + 0.3);
            let loose = max(smoothstep(0.0, 1.6, sep), smoothstep(1.0, 2.9, p.age) * 0.6);
            // aparecem aos poucos depois do lip: sem linha dura no topo da queda
            alpha = 0.24 * dens * loose * smoothstep(0.0, 0.45, p.age);
        }
        // rastro longo cobre mais área: dilui
        alpha *= sqrt(r / half_a) / max(sqrt(size), 0.5);
        // gota invisível (dentro da lâmina) não vai para o rasterizador
        if (alpha < 0.003) {
            return degenerate();
        }
    }

    // limita o tamanho na tela (overdraw máximo perto da câmera)
    let proj_s = max(abs(view.proj[0][0]), abs(view.proj[1][1]));
    let max_r = select(0.3, 0.16, kind == PT_MIST) * c0.w / max(proj_s, 1e-3);
    let sc = min(1.0, max_r / max(half_a, half_b));
    half_a *= sc;
    half_b *= sc;
    // fora do frustum: não gasta luz
    let r_clip = max(half_a, half_b) * proj_s * 1.2;
    if (abs(c0.x) > c0.w + r_clip || abs(c0.y) > c0.w + r_clip) {
        return degenerate();
    }

    // luz
    let light = pt_light(p.info);
    let cos_t = dot(dir, sun_dir());
    let sun = sun_radiance() * light;
    let amb = sky_irradiance(vec3<f32>(0.0, 1.0, 0.0)) * 0.85 + globals.ground_ambient.rgb * 0.15;
    var col: vec3<f32>;
    if (kind == PT_MIST) {
        let ph = min(mix(wf_hg(cos_t, 0.65), wf_hg(cos_t, -0.15), 0.35), 14.0);
        col = sun * (0.06 + 0.24 * ph) + amb * 0.9 + wf_rainbow(dir) * sun * 0.16;
    } else {
        let ph = min(mix(wf_hg(cos_t, 0.8), wf_hg(cos_t, -0.3), 0.45), 20.0);
        col = 0.92 * (sun * (0.12 + 0.2 * ph) + amb * 0.85);
        if (kind == PT_SPLASH) {
            col += wf_rainbow(dir) * sun * 0.08;
        }
    }
    let f = fog_at(p.pos);
    col = col * f.a + f.rgb * (1.0 - f.a);

    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, -1.0), vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0), vec2<f32>(1.0, 1.0), vec2<f32>(-1.0, 1.0));
    let c = quad[vid % 6u];
    let world = p.pos + ax_a * (c.x * half_a) + ax_b * (c.y * half_b);

    var o: POut;
    o.clip = view.view_proj * vec4<f32>(world, 1.0);
    o.uv = c;
    o.color = col;
    o.params = vec4<f32>(alpha, f32(kind), max(half_b, 0.05), rnd);
    return o;
}

@fragment
fn fs_particle(in: POut) -> @location(0) vec4<f32> {
    let r2 = dot(in.uv, in.uv);
    if (r2 >= 1.0) {
        discard;
    }
    let kind = u32(in.params.y + 0.5);
    let fall = 1.0 - r2;
    var shape: f32;
    if (kind == PT_MIST) {
        // nuvem: borda bem suave + ruído (cada partícula com um recorte diferente)
        let q = in.uv * 2.2 + vec2<f32>(in.params.w * 37.0, in.params.w * 11.0);
        shape = fall * fall * (0.25 + 1.3 * value_noise2(q));
    } else {
        shape = fall * fall;
    }
    var a = in.params.x * shape;
    // soft particles: some perto da geometria (só na Main, a cópia de depth é dela)
    if (view_is_main()) {
        let sd = textureLoad(t_scene_depth, vec2<i32>(in.clip.xy), 0);
        let scene_lin = linear_depth(sd);
        let part_lin = linear_depth(in.clip.z);
        a *= saturate((scene_lin - part_lin) / in.params.z);
        a *= saturate((part_lin - 0.3) * 0.8);
    }
    a = min(a, 1.0);
    if (a < 0.002) {
        discard;
    }
    return vec4<f32>(in.color * a, a);
}
