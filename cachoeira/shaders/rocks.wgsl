// Rochas (vegetation). Duas partes no mesmo módulo:
//  * cull_rocks (compute): para cada instância e cada view ativa do frame (main, reflexos, 6 faces
//    do cubo, cascatas de sombra) testa o frustum, escolhe o LOD pelo tamanho em tela e anexa o
//    índice numa lista por (view, LOD), com contadores agregados por workgroup; os contadores
//    são o instance_count dos draws indiretos.
//  * vs_rock/fs_rock: vertex pulling (variante + LOD) e material triplanar com musgo e umidade.

struct RockInstance {
    pos_scale: vec4<f32>,   // xyz posição, w escala
    quat: vec4<f32>,
    stretch: vec3<f32>,
    info: u32,              // 0-7 variante, 8-15 semente, 16-19 zona, 20-27 musgo
};

struct RockVertex {
    pos: vec4<f32>,         // xyz, w = cavidade
    nrm: vec4<f32>,
};

const CULL_SLOTS: u32 = 13u;
const ROCK_LODS: u32 = 4u;
const CULL_COUNTERS: u32 = 52u;   // CULL_SLOTS * ROCK_LODS

struct CullSlot {
    planes: array<vec4<f32>, 6>,
    cam: vec4<f32>,         // xyz referência do LOD, w = px por metro a 1 m de distância
    lod: vec4<f32>,         // x limiar do LOD0 (px), y tamanho mínimo (px), z LOD extra, w distância máx.
};

struct CullParams {
    slots: array<CullSlot, 13>,
    vradius: array<vec4<f32>, 2>,
    count: u32,
    mask: u32,
    cap: u32,
    _pad: u32,
};

struct RockParams {
    lod_base: vec4<u32>,
    lod_verts: vec4<u32>,
    misc: vec4<f32>,        // x musgo, y umidade, z intensidade do normal map, w -
};

// compute (cull)
@group(2) @binding(0) var<uniform> cull: CullParams;
@group(2) @binding(1) var<storage, read> c_instances: array<RockInstance>;
@group(2) @binding(2) var<storage, read_write> c_visible: array<u32>;
@group(2) @binding(3) var<storage, read_write> c_args: array<atomic<u32>>;

// render
@group(2) @binding(4) var<uniform> rp: RockParams;
@group(2) @binding(5) var<storage, read> instances: array<RockInstance>;
@group(2) @binding(6) var<storage, read> rverts: array<RockVertex>;
@group(2) @binding(7) var<storage, read> visible: array<u32>;   // região (view, LOD) via offset dinâmico

fn quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// =============================================================================================
// Culling + LOD

var<workgroup> wg_count: array<atomic<u32>, 52>;
var<workgroup> wg_base: array<u32, 52>;

@compute @workgroup_size(128)
fn cull_rocks(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    if (li < CULL_COUNTERS) {
        atomicStore(&wg_count[li], 0u);
    }
    workgroupBarrier();

    let i = gid.x;
    var codes: array<u32, 13>;
    for (var s = 0u; s < CULL_SLOTS; s = s + 1u) {
        codes[s] = 0xffffffffu;
    }
    if (i < cull.count) {
        let inst = c_instances[i];
        let variant = inst.info & 255u;
        let vr = cull.vradius[variant / 4u][variant % 4u];
        let st = inst.stretch;
        let radius = inst.pos_scale.w * vr * max(st.x, max(st.y, st.z));
        let c = inst.pos_scale.xyz;
        for (var s = 0u; s < CULL_SLOTS; s = s + 1u) {
            if ((cull.mask & (1u << s)) == 0u) {
                continue;
            }
            let sl = cull.slots[s];
            var inside = true;
            for (var p = 0u; p < 6u; p = p + 1u) {
                let pl = sl.planes[p];
                if (dot(pl.xyz, c) + pl.w < -radius) {
                    inside = false;
                    break;
                }
            }
            if (!inside) {
                continue;
            }
            let d = max(distance(c, sl.cam.xyz), 0.1);
            if (d - radius > sl.lod.w) {
                continue;
            }
            let px = radius * sl.cam.w / d;
            if (px < sl.lod.y) {
                continue;
            }
            var lod = 3u;
            if (px >= sl.lod.x) {
                lod = 0u;
            } else if (px >= sl.lod.x * 0.4) {
                lod = 1u;
            } else if (px >= sl.lod.x * 0.15) {
                lod = 2u;
            }
            lod = min(lod + u32(sl.lod.z), ROCK_LODS - 1u);
            let k = s * ROCK_LODS + lod;
            let local_i = atomicAdd(&wg_count[k], 1u);
            codes[s] = (lod << 24u) | local_i;
        }
    }
    workgroupBarrier();
    if (li < CULL_COUNTERS) {
        let n = atomicLoad(&wg_count[li]);
        var b = 0u;
        if (n > 0u) {
            b = atomicAdd(&c_args[li * 5u + 1u], n);
        }
        wg_base[li] = b;
    }
    workgroupBarrier();
    if (i < cull.count) {
        for (var s = 0u; s < CULL_SLOTS; s = s + 1u) {
            let code = codes[s];
            if (code == 0xffffffffu) {
                continue;
            }
            let lod = code >> 24u;
            let k = s * ROCK_LODS + lod;
            c_visible[k * cull.cap + wg_base[k] + (code & 0xffffffu)] = i | (lod << 24u);
        }
    }
}

// =============================================================================================
// Render

struct RockOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) obj: vec3<f32>,                         // coordenadas de textura (objeto)
    @location(2) obj_n: vec3<f32>,                       // normal no espaço do objeto (com stretch)
    @location(3) @interpolate(flat) quat: vec4<f32>,
    @location(4) @interpolate(flat) attr: vec4<f32>,     // x musgo, y semente, z escala, w zona
    @location(5) ao: f32,
};

struct RockGeo {
    world: vec3<f32>,
    local_m: vec3<f32>,
    obj_n: vec3<f32>,
    cavity: f32,
    inst: RockInstance,
};

fn rock_geometry(vid: u32, iid: u32) -> RockGeo {
    let entry_v = visible[iid];
    let inst = instances[entry_v & 0xffffffu];
    let lod = entry_v >> 24u;
    let variant = inst.info & 255u;
    let rec = rverts[rp.lod_base[lod] + variant * rp.lod_verts[lod] + vid];
    var g: RockGeo;
    g.local_m = rec.pos.xyz * inst.stretch * inst.pos_scale.w;
    g.world = inst.pos_scale.xyz + quat_rotate(inst.quat, g.local_m);
    g.obj_n = normalize(rec.nrm.xyz / inst.stretch);
    g.cavity = rec.pos.w;
    g.inst = inst;
    return g;
}

@vertex
fn vs_rock(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> RockOut {
    let g = rock_geometry(vid, iid);
    let inst = g.inst;
    let scale = inst.pos_scale.w;
    let seed = f32((inst.info >> 8u) & 255u) / 255.0;
    var o: RockOut;
    o.clip = view.view_proj * vec4<f32>(g.world, 1.0);
    o.world = g.world;
    // densidade de textura ~ terreno nas grandes, mais fina nos seixos
    let tex_k = 0.42 / clamp(scale, 0.3, 1.0);
    o.obj = g.local_m * tex_k + vec3<f32>(seed * 17.3, seed * 5.1, seed * 11.7);
    o.obj_n = g.obj_n;
    o.quat = inst.quat;
    o.attr = vec4<f32>(f32((inst.info >> 20u) & 255u) / 255.0, seed, scale, f32((inst.info >> 16u) & 15u));
    // contato com o chão escurece a parte enterrada/rente ao terreno
    let gh = terrain_height(g.world.xz);
    let contact = smoothstep(0.0, 0.25 * scale + 0.06, g.world.y - gh);
    o.ao = g.cavity * mix(0.4, 1.0, contact);
    return o;
}

@vertex
fn vs_rock_shadow(@builtin(vertex_index) vid: u32, @builtin(instance_index) iid: u32) -> @builtin(position) vec4<f32> {
    let g = rock_geometry(vid, iid);
    return view.view_proj * vec4<f32>(g.world, 1.0);
}

// relevo procedural barato: altura de ruído + gradiente de superfície pelas derivadas de tela
// (uma avaliação por pixel em vez de quatro)
fn rock_bump_h(p: vec3<f32>) -> f32 {
    return value_noise3(p * 6.0) * 0.7 + value_noise3(p * 15.0) * 0.3;
}

fn perturb_normal(n: vec3<f32>, dpx: vec3<f32>, dpy: vec3<f32>, dhx: f32, dhy: f32, k: f32) -> vec3<f32> {
    let r1 = cross(dpy, n);
    let r2 = cross(n, dpx);
    let det = dot(dpx, r1);
    if (abs(det) < 1e-12) {
        return n;
    }
    let grad = (r1 * dhx + r2 * dhy) / det;
    return normalize(n - k * grad);
}

fn tn_decode(s: vec4<f32>, k: f32) -> vec3<f32> {
    var t = s.xy * 2.0 - 1.0;
    t = t * k;
    return vec3<f32>(t, sqrt(max(1.0 - dot(t, t), 0.0)));
}

@fragment
fn fs_rock(in: RockOut) -> @location(0) vec4<f32> {
    // gradientes no topo (fluxo uniforme)
    let uv_x = in.obj.zy;
    let uv_y = in.obj.xz;
    let uv_z = in.obj.xy;
    let dxx = dpdx(uv_x);
    let dyx = dpdy(uv_x);
    let dxy = dpdx(uv_y);
    let dyy = dpdy(uv_y);
    let dxz = dpdx(uv_z);
    let dyz = dpdy(uv_z);
    let bump_h = rock_bump_h(in.obj);
    let dhx = dpdx(bump_h);
    let dhy = dpdy(bump_h);
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);

    let wp = in.world;
    let on = normalize(in.obj_n);
    let w = triplanar_weights(on, 4.0);
    let seed = in.attr.y;

    // rocha triplanar (albedo + normal + AO + rugosidade do material)
    let ax = textureSampleGrad(t_material_albedo, s_material, uv_x, 0, dxx, dyx).rgb;
    let ay = textureSampleGrad(t_material_albedo, s_material, uv_y, 0, dxy, dyy).rgb;
    let az = textureSampleGrad(t_material_albedo, s_material, uv_z, 0, dxz, dyz).rgb;
    let nx = textureSampleGrad(t_material_normal, s_material, uv_x, 0, dxx, dyx);
    let ny = textureSampleGrad(t_material_normal, s_material, uv_y, 0, dxy, dyy);
    let nz = textureSampleGrad(t_material_normal, s_material, uv_z, 0, dxz, dyz);
    var albedo = ax * w.x + ay * w.y + az * w.z;
    let mat_ao = nx.z * w.x + ny.z * w.y + nz.z * w.z;
    var rough = nx.w * w.x + ny.w * w.y + nz.w * w.z;

    // whiteout triplanar no espaço do objeto
    let k = rp.misc.z;
    var tx = tn_decode(nx, k);
    var ty = tn_decode(ny, k);
    var tz = tn_decode(nz, k);
    tx = vec3<f32>(tx.xy + on.zy, abs(tx.z) * on.x);
    ty = vec3<f32>(ty.xy + on.xz, abs(ty.z) * on.y);
    tz = vec3<f32>(tz.xy + on.xy, abs(tz.z) * on.z);
    let n_obj = normalize(tx.zyx * w.x + ty.xzy * w.y + tz.xyz * w.z);
    var n = normalize(quat_rotate(in.quat, n_obj));
    // altura do relevo em metros (proporcional à densidade de textura da rocha)
    n = perturb_normal(n, dpx, dpy, dhx, dhy, 0.1 * clamp(in.attr.z, 0.3, 1.0));

    // detalhe procedural: manchas, veios e grãos (dá vida mesmo com texturas simples)
    let macro_n = value_noise3(in.obj * 1.1) * 1.4 - 0.7 + (value_noise3(in.obj * 2.7) - 0.5) * 0.6;
    let veins = 0.5 + 0.5 * sin(in.obj.y * 7.0 + macro_n * 4.0 + seed * 20.0);
    let grain = value_noise3(in.obj * 23.0);
    albedo = albedo * (0.82 + 0.34 * (macro_n * 0.5 + 0.5)) * (0.94 + 0.1 * veins);
    albedo = albedo * mix(1.0, 1.25, smoothstep(0.78, 0.95, grain));
    // tom por instância (cinza frio, ocre, avermelhado)
    let tint_i = u32(seed * 3.0) % 3u;
    var tint = vec3<f32>(0.93, 0.97, 1.02);
    if (tint_i == 1u) {
        tint = vec3<f32>(1.06, 0.98, 0.86);
    } else if (tint_i == 2u) {
        tint = vec3<f32>(1.08, 0.92, 0.84);
    }
    albedo = albedo * tint;

    // musgo no topo (projeção de cima, mancha por ruído)
    let mnoise = value_noise3(wp * 0.9 + vec3<f32>(seed * 9.0));
    var moss = smoothstep(0.5, 0.85, n.y + (mnoise - 0.5) * 0.7) * in.attr.x * rp.misc.x;
    let moss_alb = textureSampleGrad(t_material_albedo, s_material, uv_y * 1.7, 1, dxy * 1.7, dyy * 1.7).rgb
        * vec3<f32>(0.85, 1.0, 0.75) * (0.7 + 0.5 * mnoise);

    // umidade: spray da cachoeira e linha d'água (mais escuro, não espelhado)
    let d_fall = length(wp.xz - vec2<f32>(FALL_IMPACT.x, FALL_IMPACT.z - 8.0));
    let wet_fall = (1.0 - smoothstep(25.0, 60.0, d_fall)) * (1.0 - smoothstep(8.0, 30.0, wp.y));
    let wet_line = 1.0 - smoothstep(0.05, 0.5, wp.y - WATER_LEVEL);
    let wet = clamp(max(wet_fall, wet_line), 0.0, 1.0) * rp.misc.y;
    moss = moss * (1.0 - wet_line) * (1.0 - wet_fall * 0.6);
    albedo = mix(albedo, moss_alb, moss);
    let wet_alb = textureSampleGrad(t_material_albedo, s_material, uv_y, 3, dxy, dyy).rgb;
    albedo = mix(albedo, mix(albedo * 0.5, wet_alb, 0.3), wet);
    // submersa: alga escura esverdeada
    let under = smoothstep(-0.05, -0.6, wp.y - WATER_LEVEL);
    albedo = mix(albedo, albedo * vec3<f32>(0.55, 0.7, 0.55), under);

    // rugosidade: seca >= 0,85; molhada >= 0,5
    rough = max(mix(max(rough, 0.86), 0.55, wet), 0.5);
    rough = mix(rough, 0.95, moss);

    let ao = clamp(in.ao * mix(1.0, mat_ao, 0.7), 0.0, 1.0);
    let v = normalize(view.camera_pos.xyz - wp);
    var col = shade_pbr(albedo, n, rough, 0.0, ao, wp, v);
    col = apply_fog(col, wp);
    clip_test(wp);
    return vec4<f32>(col, 1.0);
}
