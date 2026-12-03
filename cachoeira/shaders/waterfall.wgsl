// Lâmina d'água, rio no platô e espuma do poço (dono: waterfall).
// Lâmina: malha em grade seguindo a trajetória balística a partir do lip, uma instância por camada
// (de trás para a frente). Ruído de fluxo advectado: a "fase" de cada ponto é o instante em que a
// água passou pelo lip (tempo − tempo de queda), então as estrias descem com a água e esticam ao
// acelerar. O rio usa a mesma marca (tempo + tempo até o lip), então o padrão continua na queda.

// =====================================================================================
// Grade
// =====================================================================================

fn grid_corner(vid: u32, nx: u32) -> vec2<u32> {
    let q = vid / 6u;
    var offs = array<vec2<u32>, 6>(
        vec2<u32>(0u, 0u), vec2<u32>(1u, 0u), vec2<u32>(1u, 1u),
        vec2<u32>(0u, 0u), vec2<u32>(1u, 1u), vec2<u32>(0u, 1u));
    return vec2<u32>(q % nx, q / nx) + offs[vid % 6u];
}

fn sun_spec_ggx(n: vec3<f32>, v: vec3<f32>, rough: f32, f0: f32) -> f32 {
    let l = sun_dir();
    let h = normalize(l + v);
    let ndl = max(dot(n, l), 0.0);
    let ndv = max(dot(n, v), 1e-4);
    let a = rough * rough;
    return d_ggx(max(dot(n, h), 0.0), a) * v_smith_ggx(ndv, ndl, a) * f_schlick_scalar(f0, max(dot(v, h), 0.0)) * ndl;
}

const FOAM_ALBEDO: vec3<f32> = vec3<f32>(0.90, 0.93, 0.95);

/// Espuma iluminada: difusa com wrap + translucidez quando o sol está atrás + céu.
fn foam_light(n: vec3<f32>, v: vec3<f32>, back_n: vec3<f32>, shadow: f32) -> vec3<f32> {
    let l = sun_dir();
    let wrap = saturate((dot(n, l) + 0.45) / 1.45);
    let through = pow(saturate(dot(-v, l)), 3.0) * saturate(dot(back_n, l) + 0.3) * 1.4;
    let sun = sun_radiance() * shadow;
    return FOAM_ALBEDO * (sun * (wrap + through) * INV_PI + sky_irradiance(n) * 0.95);
}

// =====================================================================================
// Lâmina
// =====================================================================================

struct SOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) nrm: vec3<f32>,
    @location(2) st: vec3<f32>,   // x lateral na origem (-1..1), y tempo de queda (s), z camada
};

/// Ondulação da lâmina (advectada com a água), cresce com a queda.
fn sheet_wobble(s: f32, t: f32, layer: f32) -> f32 {
    let ph = wf_time() - t;
    let n1 = value_noise2(vec2<f32>(s * 3.5 + layer * 11.0, ph * 0.9)) - 0.5;
    let n2 = value_noise2(vec2<f32>(s * 9.0 + layer * 5.0, ph * 2.3)) - 0.5;
    return (n1 * 0.9 + n2 * 0.35) * (0.06 + 0.45 * max(t, 0.0));
}

fn sheet_vertex(vid: u32, layer: f32) -> SOut {
    let nx = u32(wf.sheet.z);
    let ny = u32(wf.sheet.w);
    let g = grid_corner(vid, nx);
    let s = f32(g.x) / f32(nx) * 2.0 - 1.0;
    let v = f32(g.y) / f32(ny);
    // mais linhas perto do lip (curvatura maior)
    let t = mix(SHEET_T0, SHEET_T1, pow(v, 1.35));
    let n = sheet_normal(s, t, layer);
    var p = sheet_point(s, t, layer) + n * sheet_wobble(s, t, layer);
    let ph = wf_time() - t;
    p.x += (value_noise2(vec2<f32>(s * 1.2 + layer * 3.0, ph * 0.55)) - 0.5) * 1.3 * max(t, 0.0);
    // crista irregular: ondula ao longo do lip (bojos que andam devagar) e os ombros caem antes,
    // em vez de uma borda reta e dura
    let crest_w = smoothstep(-0.05, 0.3, t) * (1.0 - smoothstep(0.5, 1.4, t));
    let und = value_noise2(vec2<f32>(s * 4.2 + layer * 2.0, wf_time() * 0.35)) - 0.5
        + (value_noise2(vec2<f32>(s * 11.0, wf_time() * 0.8 + 3.0)) - 0.5) * 0.4;
    p.y += und * 1.4 * crest_w;
    p.z += und * 0.8 * crest_w;
    p.y -= smoothstep(0.6, 1.0, abs(s)) * 0.9 * smoothstep(-0.05, 0.45, t);
    // o heightmap pode mudar: empurra a lâmina para fora do paredão se ela entrar na rocha
    if (t > 0.0) {
        for (var k = 0; k < 8; k = k + 1) {
            if (p.y < 6.0 || terrain_height(p.xz) < p.y - 0.3) {
                break;
            }
            p.z += 0.6;
        }
    }
    var o: SOut;
    o.world = p;
    o.nrm = n;
    o.st = vec3<f32>(s, t, layer);
    o.clip = view.view_proj * vec4<f32>(p, 1.0);
    return o;
}

@vertex
fn vs_sheet(@builtin(vertex_index) vid: u32, @builtin(instance_index) inst: u32) -> SOut {
    return sheet_vertex(vid, f32(inst));
}

struct SheetLook {
    cov: f32,        // cobertura (alpha)
    foam: f32,       // 0 água vítrea, 1 espuma branca
    dens: f32,       // densidade da espuma (escurece os vales: autossombra)
    dlat: f32,       // derivada do ruído por metro lateral
    dflow: f32,      // derivada por segundo de fase
};

/// Ruído de fluxo da lâmina: estrias (alta frequência lateral, baixa ao longo do fluxo).
fn sheet_look(s: f32, t: f32, layer: f32, wy: f32, octaves: i32) -> SheetLook {
    let ph = wf_time() - t;
    let lay = layer * 17.31;
    // coluna de origem com warp lento: as estrias serpenteiam em vez de formar um pente
    let x0 = s * LIP_HALF_WIDTH + (value_noise2(vec2<f32>(s * 2.0 + lay, ph * 0.25)) - 0.5) * 3.0;
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var dsum = vec2<f32>(0.0);
    var fq = vec2<f32>(0.5, 1.3);
    for (var i = 0; i < octaves; i = i + 1) {
        let fi = f32(i);
        let q = vec2<f32>(x0 * fq.x + lay + fi * 3.7, ph * fq.y + fi * 1.9);
        let nd = value_noise2_deriv(q);
        sum += amp * nd.x;
        dsum += amp * nd.yz * fq;
        norm += amp;
        amp *= 0.55;
        fq *= vec2<f32>(2.1, 1.8);
    }
    let streak = sum / max(norm, 1e-4);           // ~[-1,1]
    let st = saturate(streak * 0.85 + 0.5);       // contraste esticado [0,1]
    let ridge = 1.0 - abs(streak);                // cordões finos nos cruzamentos de zero
    let strands = mix(st, ridge * ridge, 0.35);
    let c1 = value_noise2(vec2<f32>(x0 * 0.3 + lay * 0.7, ph * 0.45));
    let c2 = value_noise2(vec2<f32>(x0 * 1.1 + lay, ph * 1.6 + 4.0));
    let c3 = value_noise2(vec2<f32>(x0 * 0.8 + lay + 9.0, ph * 0.35));
    let e = abs(s);

    // aeração: vítrea e lisa no lip, vira espuma branca em cordões ao cair
    let aer = smoothstep(0.12, 1.5, t);
    var foam = aer * smoothstep(0.2, 0.7, strands * 0.8 + aer * 0.3)
        + (1.0 - aer) * smoothstep(0.62, 0.95, st) * 0.8;
    // bordas espumosas
    let edge = smoothstep(0.55, 0.92, e + (c1 - 0.5) * 0.3);
    foam = saturate(foam + edge);
    // crista: água branca em manchas rolando sobre o lip (não um painel de vidro liso)
    let crest = 1.0 - smoothstep(0.08, 0.45, t);
    let cn = value_noise2(vec2<f32>(x0 * 0.55 + lay, ph * 1.1 + 2.0));
    foam = max(foam, crest * smoothstep(0.2, 0.6, cn * 0.7 + st * 0.5));

    // onde a espuma é fina deixa ver a rocha; embaixo a lâmina se rompe em cordões
    var cov = mix(1.0, 0.55 + 0.45 * smoothstep(0.1, 0.6, strands), aer * 0.8);
    let gaps = smoothstep(1.1, 3.1, t) * 0.5;
    let clump = value_noise2(vec2<f32>(x0 * 0.7 + lay, ph * 3.2));
    let m = c1 * 0.3 + st * 0.4 + clump * 0.3;
    cov *= smoothstep(gaps - 0.1, gaps + 0.1, m + 0.1);
    // borda recortada, com fios soltos: a parte cheia estreita logo abaixo do lip (as bordas
    // viram cordões e gotas), então a lâmina não fica um painel largo
    let lim = mix(0.97, 0.8, smoothstep(0.2, 1.4, t)) + (c3 - 0.5) * 0.08;
    cov *= 1.0 - smoothstep(lim - 0.14, lim, e + (c2 - 0.5) * 0.3 + (c1 - 0.5) * 0.15);
    cov *= mix(1.0, smoothstep(0.3, 0.6, c3), smoothstep(0.55, 0.85, e) * aer);
    // entra suave sobre o rio e some na água do poço
    cov *= smoothstep(SHEET_T0, SHEET_T0 + 0.22, t);
    cov *= smoothstep(-0.4, 0.6, wy);
    if (layer > 0.5) {
        // véus externos: só espuma, em cortinas parciais
        let veil = smoothstep(0.3, 0.8, value_noise2(vec2<f32>(x0 * 0.16 + lay, ph * 0.3 + lay)));
        cov *= foam * veil * (0.75 - 0.12 * layer) * smoothstep(0.1, 0.8, t);
        foam = 1.0;
    }

    var o: SheetLook;
    o.cov = saturate(cov);
    o.foam = foam;
    o.dens = mix(0.38, 1.0, smoothstep(0.05, 0.8, strands));
    o.dlat = dsum.x / max(norm, 1e-4);
    o.dflow = dsum.y / max(norm, 1e-4);
    return o;
}

/// Normal perturbada pelas estrias (lateral = x, fluxo = descendo a lâmina).
fn sheet_detail_normal(ng: vec3<f32>, lk: SheetLook, t: f32, layer: f32, s: f32) -> vec3<f32> {
    let lat = vec3<f32>(1.0, 0.0, 0.0);
    let flow = normalize(cross(lat, ng)); // para baixo/para fora
    let speed = length(vec2<f32>(sheet_vz(s, layer), GRAVITY * max(t, 0.0)));
    // fase cai 1 por segundo de queda: d/dmetro = -d/dfase / velocidade
    let gl = lk.dlat;
    let gf = -lk.dflow / max(speed, 1.0);
    let k = mix(0.18, 0.5, lk.foam);
    return normalize(ng - lat * gl * k - flow * gf * k * 3.0);
}

@fragment
fn fs_sheet(in: SOut) -> @location(0) vec4<f32> {
    let s = in.st.x;
    let t = in.st.y;
    let layer = in.st.z;
    let is_main = view_is_main();
    let octaves = select(2, i32(wf.sheet.y), is_main);
    let lk = sheet_look(s, t, layer, in.world.y, octaves);
    if (lk.cov < 0.003) {
        discard;
    }
    let p = in.world;
    let v = normalize(view.camera_pos.xyz - p);
    var ng = normalize(in.nrm);
    if (dot(ng, v) < 0.0) {
        ng = -ng;
    }
    let n = sheet_detail_normal(ng, lk, t, layer, s);
    let shadow = shadow_factor(p, ng);
    let foam_col = foam_light(n, v, -ng, shadow) * lk.dens;

    var col: vec3<f32>;
    var alpha = lk.cov;
    if (layer > 0.5) {
        col = foam_col + sun_radiance() * shadow * sun_spec_ggx(n, v, 0.45, 0.02) * 0.5;
    } else {
        let ndv = max(dot(n, v), 1e-3);
        let fres = f_schlick_scalar(0.02, ndv);
        let refl = sample_env(reflect(-v, n), 0.08);
        let spec = sun_radiance() * shadow * sun_spec_ggx(n, v, mix(0.07, 0.4, lk.foam), 0.02);
        var behind: vec3<f32>;
        if (is_main) {
            // refração: lê a cópia da cena deslocada pela normal (só o que está atrás da lâmina)
            let uv = screen_uv(in.clip);
            let dn = (view.view * vec4<f32>(n - ng, 0.0)).xy;
            var ruv = uv + vec2<f32>(dn.x, -dn.y) * 0.06;
            let dr = textureSampleLevel(t_scene_depth, s_nearest_clamp, ruv, 0);
            if (dr > in.clip.z) {
                ruv = uv;
            }
            let lod = min(1.5, globals.misc.y - 1.0);
            behind = textureSampleLevel(t_scene_color, s_linear_clamp, ruv, max(lod, 0.0)).rgb;
        } else {
            behind = vec3<f32>(0.02, 0.06, 0.06) * sky_irradiance(vec3<f32>(0.0, 1.0, 0.0));
            alpha *= mix(0.7, 1.0, lk.foam);
        }
        // água fina esverdeada
        let tint = vec3<f32>(0.5, 0.72, 0.66);
        let glass = behind * tint * (1.0 - fres) + refl * fres;
        col = mix(glass, foam_col, lk.foam) + spec;
    }
    let f = fog_at(p);
    col = col * f.a + f.rgb * (1.0 - f.a);
    clip_test(p);
    return vec4<f32>(col * alpha, alpha);
}

/// Sombra: a espuma densa projeta sombra no paredão e no poço; água vítrea deixa passar.
@fragment
fn fs_sheet_shadow(in: SOut) {
    let lk = sheet_look(in.st.x, in.st.y, in.st.z, in.world.y, 2);
    let dither = interleaved_gradient_noise(in.clip.xy, 0u);
    if (lk.cov * (0.25 + 0.75 * lk.foam) < 0.35 + 0.4 * dither) {
        discard;
    }
}

/// Faces do cubemap (sem passe transparente): versão opaca com alpha test.
@fragment
fn fs_sheet_cube(in: SOut) -> @location(0) vec4<f32> {
    let lk = sheet_look(in.st.x, in.st.y, in.st.z, in.world.y, 2);
    if (lk.cov * (0.4 + 0.6 * lk.foam) < 0.5) {
        discard;
    }
    let p = in.world;
    let v = normalize(view.camera_pos.xyz - p);
    var ng = normalize(in.nrm);
    if (dot(ng, v) < 0.0) {
        ng = -ng;
    }
    let col = foam_light(ng, v, -ng, 1.0);
    return vec4<f32>(apply_fog(col, p), 1.0);
}

// =====================================================================================
// Espuma do poço (disco sobre a água no impacto)
// =====================================================================================

struct FOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

fn pool_center() -> vec2<f32> {
    return vec2<f32>(LIP_CENTER.x, LIP_CENTER.z + FALL_SPEED0 * 3.15);
}

@vertex
fn vs_pool(@builtin(vertex_index) vid: u32) -> FOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0),
        vec2<f32>(1.0, 0.0), vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 1.0));
    let c = corners[vid] * 2.0 - 1.0;
    let xz = pool_center() + c * vec2<f32>(40.0, 28.0);
    let p = vec3<f32>(xz.x, globals.water_level + 0.05, xz.y);
    var o: FOut;
    o.world = p;
    o.clip = view.view_proj * vec4<f32>(p, 1.0);
    return o;
}

@fragment
fn fs_pool(in: FOut) -> @location(0) vec4<f32> {
    let p = in.world;
    let depth = water_depth_at(p.xz);
    if (depth <= 0.01) {
        discard;
    }
    let c = pool_center();
    let rel = p.xz - c;
    // elipse achatada ao longo do lip = linha de impacto
    let d = length(rel / vec2<f32>(LIP_HALF_WIDTH * 1.2, 4.5));
    let tm = wf_time();
    // espuma fervendo: células que se afastam do impacto
    let away = normalize(rel + vec2<f32>(0.0, 3.0));
    let w = worley2(p.xz * 0.32 - away * tm * 1.2);
    let net = 1.0 - smoothstep(0.04, 0.3, w.y - w.x);
    let n = value_noise2(p.xz * 0.12 + vec2<f32>(tm * 0.21, -tm * 0.17));
    let n2 = value_noise2(p.xz * 0.55 - away * tm * 0.8);
    let core = 1.0 - smoothstep(0.55, 1.5, d + (n2 - 0.5) * 0.5);
    let ring = 1.0 - smoothstep(0.9, 4.0, d + (n - 0.5) * 1.6);
    var foam = saturate(core * (0.75 + 0.25 * n2) + ring * net * (0.35 + 0.7 * n));
    foam *= smoothstep(0.01, 0.35, depth);
    if (foam < 0.004) {
        discard;
    }
    let v = normalize(view.camera_pos.xyz - p);
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let shadow = shadow_factor(p, up);
    var col = foam_light(up, v, -up, shadow);
    let f = fog_at(p);
    col = col * f.a + f.rgb * (1.0 - f.a);
    clip_test(p);
    let a = foam * 0.92;
    return vec4<f32>(col * a, a);
}

// =====================================================================================
// Rio no platô
// =====================================================================================

struct ROut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs_river(@builtin(vertex_index) vid: u32) -> ROut {
    let nx = u32(wf.misc.z);
    let nz = u32(wf.misc.w);
    let g = grid_corner(vid, nx);
    let a = f32(g.x) / f32(nx) * 2.0 - 1.0;
    let fz = f32(g.y) / f32(nz);
    // mais linhas perto do lip
    let z = mix(wf.misc.x, wf.misc.y, 1.0 - pow(1.0 - fz, 1.7));
    let rv = river_at(z);
    let d = max(LIP_CENTER.z - z, 0.0);
    // curva para dentro da queda nos últimos metros
    let y = rv.y - 0.12 * (1.0 - smoothstep(0.0, 2.5, d));
    let p = vec3<f32>(rv.x + a * RIVER_HALF, y, z);
    var o: ROut;
    o.world = p;
    o.clip = view.view_proj * vec4<f32>(p, 1.0);
    return o;
}

const RIVER_ABSORB: vec3<f32> = vec3<f32>(0.42, 0.16, 0.12);
const RIVER_DEEP: vec3<f32> = vec3<f32>(0.012, 0.04, 0.035);

@fragment
fn fs_river(in: ROut) -> @location(0) vec4<f32> {
    let p = in.world;
    let bed = terrain_height(p.xz);
    let depth = p.y - bed;
    let rv = river_at(p.z);
    let lat = p.x - rv.x;
    let d = max(LIP_CENTER.z - p.z, 0.0);
    // superfície vista de baixo, fundo demais (pendurada sobre o paredão) ou fora do lip: some
    let lim = LIP_HALF_WIDTH + 1.0 + d * 0.9;
    if (depth <= 0.0 || depth > 8.0 || view.camera_pos.y < p.y || abs(lat) > lim) {
        discard;
    }
    let is_main = view_is_main();
    let label = wf_time() + river_tau(d);
    let sp = river_speed(d);
    let rapids = 1.0 - smoothstep(0.0, 40.0, d);

    // ondinhas advectadas (alongadas no fluxo) + ondas paradas da corredeira
    var dh = vec2<f32>(0.0);
    var amp = 0.06 + 0.1 * rapids;
    var fr = vec2<f32>(0.45, 0.32);
    let octaves = select(2, 4, is_main);
    for (var i = 0; i < octaves; i = i + 1) {
        let fi = f32(i);
        let q = vec2<f32>(lat * fr.x + fi * 7.1, label * RIVER_S_FAR * fr.y + fi * 3.3);
        let nd = value_noise2_deriv(q);
        dh += amp * vec2<f32>(nd.y * fr.x, -nd.z * fr.y * RIVER_S_FAR / sp);
        amp *= 0.55;
        fr *= vec2<f32>(2.2, 2.0);
    }
    let sw = value_noise2_deriv(p.xz * vec2<f32>(0.55, 0.9) + vec2<f32>(3.0, 0.0));
    dh += sw.yz * vec2<f32>(0.55, 0.9) * 0.06 * rapids;
    let n = normalize(vec3<f32>(-dh.x, 1.0, -dh.y));

    // espuma nas margens e na corredeira perto da borda
    let fn1 = value_noise2(vec2<f32>(lat * 0.7, label * RIVER_S_FAR * 0.45));
    let fn2 = value_noise2(vec2<f32>(lat * 2.1 + 3.0, label * RIVER_S_FAR * 1.3));
    let bank = 1.0 - smoothstep(0.05, 0.7, depth);
    var foam = bank * smoothstep(0.35, 0.8, fn1 * 0.6 + fn2 * 0.4) * 0.55;
    // corredeira: estrias brancas que engrossam até a borda da queda
    let lip_k = 1.0 - smoothstep(0.0, 14.0, d);
    foam += rapids * smoothstep(0.55 - 0.35 * lip_k, 0.85, fn1 * 0.6 + fn2 * 0.4) * (0.2 + 0.8 * lip_k);
    foam = saturate(foam);

    let v = normalize(view.camera_pos.xyz - p);
    let ndv = max(dot(n, v), 1e-3);
    let fres = f_schlick_scalar(0.02, ndv);
    let refl = sample_env(reflect(-v, n), 0.05);
    let up = vec3<f32>(0.0, 1.0, 0.0);
    let shadow = shadow_factor(p, up);
    let amb = sky_irradiance(up);

    var body: vec3<f32>;
    var alpha = smoothstep(0.0, 0.25, depth) * (1.0 - smoothstep(lim - 1.5, lim, abs(lat)));
    if (is_main) {
        let uv = screen_uv(in.clip);
        let pix = vec2<i32>(in.clip.xy);
        let thick0 = max(linear_depth(textureLoad(t_scene_depth, pix, 0)) - linear_depth(in.clip.z), 0.0);
        var ruv = uv + n.xz * 0.04 * saturate(thick0 * 0.3);
        let d2 = textureSampleLevel(t_scene_depth, s_nearest_clamp, ruv, 0);
        if (d2 > in.clip.z) {
            ruv = uv;
        }
        let thick = max(linear_depth(textureSampleLevel(t_scene_depth, s_nearest_clamp, ruv, 0)) - linear_depth(in.clip.z), 0.0);
        let refr = textureSampleLevel(t_scene_color, s_linear_clamp, ruv, 0.0).rgb;
        let trans = exp(-RIVER_ABSORB * thick);
        body = refr * trans + RIVER_DEEP * amb * (1.0 - trans);
    } else {
        let trans = exp(-RIVER_ABSORB * depth * 1.5);
        body = RIVER_DEEP * amb * (1.0 - trans) + vec3<f32>(0.05, 0.06, 0.05) * amb * trans;
        alpha *= 0.92;
    }
    var col = mix(body, refl, fres);
    col += sun_radiance() * shadow * sun_spec_ggx(n, v, 0.07, 0.02);
    col = mix(col, foam_light(n, v, -up, shadow), foam);
    let f = fog_at(p);
    col = col * f.a + f.rgb * (1.0 - f.a);
    clip_test(p);
    return vec4<f32>(col * alpha, alpha);
}

// =====================================================================================
// Névoa volumétrica do poço: raymarch barato numa caixa em volta do impacto. Desenha a caixa
// sem teste de depth, fica só com as faces de trás (achadas pela interseção do raio) e limita o
// raio pela cópia de depth e pela superfície da água. Uma passada por pixel, sem overdraw.
// =====================================================================================

const MIST_BOX_MIN: vec3<f32> = vec3<f32>(-44.0, -0.5, -186.0);
const MIST_BOX_MAX: vec3<f32> = vec3<f32>(44.0, 34.0, -126.0);

struct MOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
};

@vertex
fn vs_mist(@builtin(vertex_index) vid: u32) -> MOut {
    var tri = array<u32, 36>(
        0u, 2u, 6u, 0u, 6u, 4u,   1u, 5u, 7u, 1u, 7u, 3u,
        0u, 4u, 5u, 0u, 5u, 1u,   2u, 3u, 7u, 2u, 7u, 6u,
        0u, 1u, 3u, 0u, 3u, 2u,   4u, 6u, 7u, 4u, 7u, 5u);
    let c = tri[vid];
    let k = vec3<f32>(f32(c & 1u), f32((c >> 1u) & 1u), f32((c >> 2u) & 1u));
    let p = mix(MIST_BOX_MIN, MIST_BOX_MAX, k);
    var o: MOut;
    o.world = p;
    o.clip = view.view_proj * vec4<f32>(p, 1.0);
    return o;
}

/// Densidade da névoa (1/m): núcleo achatado ao longo da linha de impacto, abre e afina ao subir,
/// recortado por ruído 3D que sobe com o tempo.
fn mist_density(p: vec3<f32>) -> f32 {
    let c = pool_center();
    let h = max(p.y - globals.water_level, 0.0);
    let spread = 1.0 + h * 0.07;
    let r = length(vec2<f32>(p.x - c.x, p.z - c.y) / (vec2<f32>(LIP_HALF_WIDTH + 7.0, 8.0) * spread));
    let base = exp(-h / 7.5) * (1.0 - smoothstep(0.35, 1.5, r));
    if (base < 0.01) {
        return 0.0;
    }
    let tm = wf_time();
    let q = p * 0.12 + vec3<f32>(0.0, -tm * 0.4, tm * 0.06);
    let n = value_noise3(q) * 0.65 + value_noise3(q * 2.4 + vec3<f32>(7.0, 1.0, 3.0)) * 0.35;
    return base * smoothstep(0.2, 0.85, n) * 0.4 * wf.extra.z;
}

@fragment
fn fs_mist(in: MOut) -> @location(0) vec4<f32> {
    let cam = view.camera_pos.xyz;
    let dv = in.world - cam;
    let t_frag = length(dv);
    let dir = dv / t_frag;
    let sgn = select(vec3<f32>(-1.0), vec3<f32>(1.0), dir >= vec3<f32>(0.0));
    let inv = sgn / max(abs(dir), vec3<f32>(1e-6));
    let t0 = (MIST_BOX_MIN - cam) * inv;
    let t1 = (MIST_BOX_MAX - cam) * inv;
    let tmin = min(t0, t1);
    let tmax = max(t0, t1);
    let t_enter = max(max(max(tmin.x, tmin.y), tmin.z), 0.0);
    let t_exit = min(min(tmax.x, tmax.y), tmax.z);
    // só a face de trás de cada pixel faz o raymarch
    if (t_exit <= t_enter || t_frag < 0.5 * (t_enter + t_exit)) {
        discard;
    }
    var t_end = t_exit;
    let sd = textureLoad(t_scene_depth, vec2<i32>(in.clip.xy), 0);
    if (sd > 0.0) {
        let wp = world_pos_from_depth(screen_uv(in.clip), sd);
        t_end = min(t_end, length(wp - cam));
    }
    if (dir.y < -1e-4) {
        t_end = min(t_end, (globals.water_level - cam.y) / dir.y);
    }
    if (t_end <= t_enter + 0.01) {
        discard;
    }
    let steps = max(i32(wf.extra.y), 1);
    let dt = (t_end - t_enter) / f32(steps);
    let jitter = interleaved_gradient_noise(in.clip.xy, globals.frame);
    let l = sun_dir();
    let ph = min(mix(wf_hg(dot(dir, l), 0.6), wf_hg(dot(dir, l), -0.2), 0.3), 10.0);
    let sun = sun_radiance();
    let amb = sky_irradiance(vec3<f32>(0.0, 1.0, 0.0));
    let light_col = sun * (0.05 + 0.2 * ph) + amb * 0.85 + wf_rainbow(dir) * sun * 0.2;
    var trans = 1.0;
    var acc = vec3<f32>(0.0);
    for (var i = 0; i < steps; i = i + 1) {
        let p = cam + dir * (t_enter + (f32(i) + jitter) * dt);
        let a = 1.0 - exp(-mist_density(p) * dt);
        // embaixo da névoa a luz chega mais fraca (autossombra grosseira pela altura)
        let shade = mix(0.65, 1.0, smoothstep(0.0, 14.0, p.y - globals.water_level));
        acc += trans * a * light_col * shade;
        trans *= 1.0 - a;
        if (trans < 0.02) {
            break;
        }
    }
    let alpha = 1.0 - trans;
    if (alpha < 0.002) {
        discard;
    }
    let f = fog_at(cam + dir * (0.5 * (t_enter + t_end)));
    let col = acc * f.a + f.rgb * (1.0 - f.a) * alpha;
    return vec4<f32>(col, alpha);
}
