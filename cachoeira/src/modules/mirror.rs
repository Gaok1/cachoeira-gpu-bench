//! Espelho monólito + esferas (dono: mirror).
//!
//! Monólito: moldura metálica escovada com chanfros (perfil varrido em volta da face, com um
//! lábio que fica à frente do plano e aparece no próprio reflexo), face espelhada que lê
//! `t_mirror_refl` com `reflection_uv` (sujeira na borda, fresnel sutil) e plinto de granito
//! em dois degraus. Esferas de cromo/ouro/vidro: env_cube com paralaxe corrigida e GGX por
//! amostragem de importância, inter-reflexos por ray tracing analítico entre esferas, extras
//! orbitando, sombras e oclusão de contato por decal (lê o depth da cena no transparente).

use std::cell::Cell;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::modules::{FrameCx, Module, ModuleStats, PrepareCx};
use crate::pipeline::{self, GeometryPipeline, ShadowPipeline, entry};
use crate::settings::{Load, Preset, checkbox, slider_f32, slider_u32};
use crate::shader;
use crate::view::{View, ViewKind};
use crate::world::{MirrorFrame, SPHERE_RADII};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MirrorSettings {
    pub monolith_enabled: bool,
    pub spheres_enabled: bool,
    /// Esferas espelhadas extras orbitando (0–64).
    pub sphere_count_extra: u32,
    /// Rugosidade das esferas extras (0–1).
    pub roughness_variation: f32,
    /// Segmentos da malha de cada esfera (16–512; anéis = metade). Views secundárias usam a metade.
    pub sphere_segments: u32,
    /// Rebatidas de reflexo entre esferas (ray tracing analítico no fragment, 0–4).
    pub reflection_bounces: u32,
    /// Leituras do env_cube por pixel das esferas (GGX por amostragem de importância, 1–64).
    pub env_samples: u32,
    /// Oitavas do ruído procedural do monólito (0–10).
    pub surface_octaves: u32,
    /// Sujeira na face do espelho (0–1).
    pub dirt: f32,
    /// Oclusão de contato (decal) sob as esferas e o plinto.
    pub contact_ao: bool,
}

impl Default for MirrorSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl MirrorSettings {
    pub fn preset(p: Preset) -> Self {
        Self {
            monolith_enabled: true,
            spheres_enabled: true,
            sphere_count_extra: p.pick([0, 4, 8, 16, 32, 64]),
            roughness_variation: 0.35,
            sphere_segments: p.pick([24, 48, 96, 128, 256, 384]),
            reflection_bounces: p.pick([0, 1, 2, 2, 3, 4]),
            env_samples: p.pick([1, 1, 4, 8, 16, 32]),
            surface_octaves: p.pick([2, 3, 5, 6, 8, 10]),
            dirt: 0.5,
            contact_ao: p.level() >= Preset::Medio.level(),
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        checkbox(
            ui,
            "Monólito espelhado",
            &mut self.monolith_enabled,
            "Espelho perfeito de 10 × 16 m. Ligado (e na tela), a cena inteira é renderizada de novo do ponto de vista refletido, na resolução de “Escala do reflexo do espelho”.",
            Some(Load::Geometry),
        );
        ui.add_enabled_ui(self.monolith_enabled, |ui| {
            slider_u32(
                ui,
                "Detalhe procedural do monólito",
                &mut self.surface_octaves,
                0..=10,
                "Oitavas de ruído calculadas por pixel no metal escovado da moldura, no granito do plinto e na sujeira da face.",
                Some(Load::Alu),
            );
            slider_f32(
                ui,
                "Sujeira no espelho",
                &mut self.dirt,
                0.0..=1.0,
                "Visual: poeira na borda, escorridos e marcas de mão. Onde há sujeira o reflexo é borrado com 9 leituras em vez de 1 (custo pequeno).",
                None,
            );
        });
        checkbox(
            ui,
            "Esferas cromadas",
            &mut self.spheres_enabled,
            "Cromo, ouro e vidro escurecido refletindo o cubemap dinâmico; entram também nas sombras e nos reflexos planares.",
            Some(Load::Texture),
        );
        ui.add_enabled_ui(self.spheres_enabled, |ui| {
            slider_u32(
                ui,
                "Esferas extras",
                &mut self.sphere_count_extra,
                0..=64,
                "Esferas orbitando o grupo. Cada uma é mais uma instância da malha em todas as views (principal, sombras, reflexos), amostra o cubemap e entra no laço de inter-reflexos de cada pixel.",
                Some(Load::Geometry),
            );
            slider_u32(
                ui,
                "Segmentos por esfera",
                &mut self.sphere_segments,
                16..=512,
                "Tesselação da malha: triângulos por esfera ≈ segmentos². Na view principal; sombras e reflexos usam a metade.",
                Some(Load::Geometry),
            );
            slider_u32(
                ui,
                "Amostras do cubemap",
                &mut self.env_samples,
                1..=64,
                "Leituras do env_cube por pixel das esferas (GGX por amostragem de importância, mip escolhido pelo pdf).",
                Some(Load::Texture),
            );
            slider_u32(
                ui,
                "Rebatidas entre esferas",
                &mut self.reflection_bounces,
                0..=4,
                "Ray tracing analítico no fragment: cada rebatida testa o raio refletido contra todas as esferas (as esferas se refletem umas nas outras).",
                Some(Load::Alu),
            );
            slider_f32(
                ui,
                "Variação de rugosidade",
                &mut self.roughness_variation,
                0.0..=1.0,
                "Visual: rugosidade das esferas extras (lê mips mais altos do cubemap). Quase não muda o custo.",
                None,
            );
        });
        checkbox(
            ui,
            "Oclusão de contato",
            &mut self.contact_ao,
            "Decal no passe transparente que escurece o chão sob as esferas e o plinto lendo o depth da cena (custo baixo).",
            Some(Load::FillRate),
        );
    }
}

// ---------------------------------------------------------------------------------------------
// Dados de GPU

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Vertex {
    pos: [f32; 3],
    normal: [f32; 3],
    mat: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SphereInst {
    center_radius: [f32; 4],
    /// rgb: F0 (metal) ou absorção por metro (vidro); w: 0 metal, 1 vidro.
    f0_kind: [f32; 4],
    /// x rugosidade, y IOR, z dispersão.
    params: [f32; 4],
}

/// Espelho de `struct MirrorParams` do mirror.wgsl.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    face_center: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    normal: [f32; 4],
    plinth: [f32; 4],
    plinth_ext: [f32; 4],
    decal_c: [f32; 4],
    decal_h: [f32; 4],
    cube: [f32; 4],
    counts: [u32; 4],
    misc: [f32; 4],
}

const MAX_SPHERES: usize = 3 + 64;
const MAT_FRAME: u32 = 0;
const MAT_FACE: u32 = 1;
const MAT_STONE: u32 = 2;
// manter em sincronia com mirror.wgsl
const FRAME_BORDER: f32 = 0.36;
const FRAME_LIP: f32 = 0.085;
const CONTACT_AO_STRENGTH: f32 = 0.8;

/// Multiplica o HDR pela cor do fragment (decal de oclusão).
const BLEND_MULTIPLY: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::Src,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

// ---------------------------------------------------------------------------------------------
// Geometria (CPU)

#[derive(Default)]
struct MeshBuilder {
    v: Vec<Vertex>,
    idx: Vec<u32>,
}

impl MeshBuilder {
    /// Quad com normal plana `n`; o winding é ajustado para ficar CCW visto do lado de `n`.
    fn quad(&mut self, p: [Vec3; 4], n: Vec3, mat: u32) {
        let geo = (p[1] - p[0]).cross(p[2] - p[0]) + (p[2] - p[0]).cross(p[3] - p[0]);
        let order: [usize; 4] = if geo.dot(n) >= 0.0 { [0, 1, 2, 3] } else { [0, 3, 2, 1] };
        let base = self.v.len() as u32;
        for i in order {
            self.v.push(Vertex { pos: p[i].to_array(), normal: n.to_array(), mat });
        }
        self.idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }

    /// Varre um perfil (d, z) em volta de um retângulo: centro, eixos `a`/`b` com meias-extensões
    /// `ha`/`hb`, altura ao longo de `a × b`. d = afastamento para fora da borda, z = altura.
    /// Cantos em meia-esquadria (chanfros contínuos).
    #[allow(clippy::too_many_arguments)]
    fn sweep_rect(&mut self, center: Vec3, a: Vec3, b: Vec3, ha: f32, hb: f32, profile: &[(f32, f32)], mat: u32) {
        let c = a.cross(b);
        let signs = [(1.0f32, 1.0f32), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)];
        let outs = [b, -a, -b, a];
        let corner = |k: usize, d: f32, z: f32| {
            let (sa, sb) = signs[k];
            center + a * (sa * (ha + d)) + b * (sb * (hb + d)) + c * z
        };
        for side in 0..4 {
            let (k0, k1) = (side, (side + 1) % 4);
            for w in profile.windows(2) {
                let ((d0, z0), (d1, z1)) = (w[0], w[1]);
                let n = (outs[side] * -(z1 - z0) + c * (d1 - d0)).normalize();
                self.quad([corner(k0, d0, z0), corner(k1, d0, z0), corner(k1, d1, z1), corner(k0, d1, z1)], n, mat);
            }
        }
    }

    /// Tampa retangular no plano (a, b) com normal `n`.
    #[allow(clippy::too_many_arguments)]
    fn cap(&mut self, center: Vec3, a: Vec3, b: Vec3, ha: f32, hb: f32, n: Vec3, mat: u32) {
        self.quad([center - a * ha - b * hb, center + a * ha - b * hb, center + a * ha + b * hb, center - a * ha + b * hb], n, mat);
    }
}

/// Dados do plinto que o shader usa (oclusão, decal).
#[derive(Clone, Copy, Default)]
struct PlinthInfo {
    top: Vec3,
    top_h: f32,
    lower: (f32, f32),
    upper: (f32, f32),
    box_c: Vec3,
    box_h: Vec3,
}

/// Monólito: moldura (perfil varrido + tampa de trás), plinto em dois degraus e, por último,
/// a face espelhada (o reflexo do espelho desenha só até `face_start`).
fn build_monolith(m: &MirrorFrame) -> (MeshBuilder, u32, PlinthInfo) {
    let mut b = MeshBuilder::default();
    let (r, u, n) = (m.right, m.up, m.normal);
    let (hw, hh, t) = (m.width * 0.5, m.height * 0.5, m.thickness);
    let fb = FRAME_BORDER;
    // perfil da moldura: chanfro interno, lábio à frente do vidro, chanfro externo, lateral, traseira
    let profile = [
        (-0.012, 0.0),
        (0.045, FRAME_LIP),
        (fb - 0.06, FRAME_LIP),
        (fb, 0.03),
        (fb, -t + 0.03),
        (fb - 0.03, -t),
    ];
    b.sweep_rect(m.face_center, r, u, hw, hh, &profile, MAT_FRAME);
    b.cap(m.face_center - n * t, r, u, hw + fb - 0.03, hh + fb - 0.03, -n, MAT_FRAME);

    // plinto: a moldura assenta (2 cm enterrada) no bloco de cima; degrau largo embaixo
    let slab = m.face_center - n * (t * 0.5);
    let top_y = m.ground_y + m.plinth - fb + 0.02;
    let top_h = top_y - m.ground_y;
    let bury = 0.8;
    let top = Vec3::new(slab.x, top_y, slab.z);
    let (ha, hb) = (t * 0.5 + 0.75, hw + fb + 0.55);
    b.sweep_rect(top, n, r, ha, hb, &[(-0.05, 0.0), (0.0, -0.05), (0.0, -top_h - bury)], MAT_STONE);
    b.cap(top, n, r, ha - 0.05, hb - 0.05, u, MAT_STONE);
    let step_h = 0.3;
    let low = Vec3::new(slab.x, m.ground_y + step_h, slab.z);
    let (ha2, hb2) = (ha + 0.5, hb + 0.5);
    b.sweep_rect(low, n, r, ha2, hb2, &[(-0.035, 0.0), (0.0, -0.035), (0.0, -step_h - bury)], MAT_STONE);
    b.cap(low, n, r, ha2 - 0.035, hb2 - 0.035, u, MAT_STONE);

    let face_start = b.idx.len() as u32;
    b.cap(m.face_center, r, u, hw, hh, n, MAT_FACE);

    let reach = 1.8;
    let (ea, eb) = (ha2 + reach, hb2 + reach);
    let plinth = PlinthInfo {
        top,
        top_h,
        lower: (ha2, hb2),
        upper: (ha, hb),
        box_c: Vec3::new(slab.x, m.ground_y, slab.z),
        box_h: Vec3::new(n.x.abs() * ea + r.x.abs() * eb, 1.5, n.z.abs() * ea + r.z.abs() * eb),
    };
    (b, face_start, plinth)
}

/// Esfera UV unitária (CCW de fora), índices já com o deslocamento de vértice. Devolve (primeiro índice, contagem).
fn push_uv_sphere(v: &mut Vec<Vertex>, idx: &mut Vec<u32>, segs: u32) -> (u32, u32) {
    let rings = (segs / 2).max(4);
    let base = v.len() as u32;
    let first = idx.len() as u32;
    for j in 0..=rings {
        let th = j as f32 / rings as f32 * std::f32::consts::PI;
        for i in 0..=segs {
            let ph = i as f32 / segs as f32 * std::f32::consts::TAU;
            let p = Vec3::new(th.sin() * ph.cos(), th.cos(), th.sin() * ph.sin());
            v.push(Vertex { pos: p.to_array(), normal: p.to_array(), mat: 0 });
        }
    }
    let row = segs + 1;
    for j in 0..rings {
        for i in 0..segs {
            let a = base + j * row + i;
            let b = a + 1;
            let c = a + row;
            let d = c + 1;
            // sem triângulos degenerados nos polos
            if j != 0 {
                idx.extend_from_slice(&[a, b, c]);
            }
            if j != rings - 1 {
                idx.extend_from_slice(&[b, d, c]);
            }
        }
    }
    (first, idx.len() as u32 - first)
}

fn hash01(i: u32) -> f32 {
    let mut x = i.wrapping_mul(0x9E37_79B9) ^ 0x85EB_CA6B;
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x as f32 / u32::MAX as f32
}

/// Paleta das extras: (F0 ou absorção, vidro?, rugosidade base).
const EXTRA_MATERIALS: [([f32; 3], bool, f32); 8] = [
    ([0.95, 0.95, 0.96], false, 0.015), // cromo
    ([1.0, 0.766, 0.336], false, 0.05), // ouro
    ([0.955, 0.638, 0.538], false, 0.06), // cobre
    ([0.98, 0.74, 0.66], false, 0.04),  // ouro rosé
    ([0.32, 0.52, 0.98], false, 0.08),  // titânio anodizado azul
    ([0.62, 0.38, 0.95], false, 0.08),  // anodizado violeta
    ([0.22, 0.22, 0.24], false, 0.03),  // cromo negro
    ([0.45, 0.10, 0.14], true, 0.02),   // vidro verde-água
];

// ---------------------------------------------------------------------------------------------
// Recursos

struct MonolithMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    count: u32,
    face_start: u32,
    bytes: u64,
}

struct SphereMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    lod0: (u32, u32),
    lod1: (u32, u32),
    segments: u32,
    bytes: u64,
}

struct Res {
    mono: wgpu::RenderPipeline,
    mono_shadow: wgpu::RenderPipeline,
    sphere: wgpu::RenderPipeline,
    sphere_shadow: wgpu::RenderPipeline,
    decal: wgpu::RenderPipeline,
    instances: wgpu::Buffer,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    monolith: Option<MonolithMesh>,
    monolith_gen: u64,
    plinth: PlinthInfo,
    sphere_mesh: Option<SphereMesh>,
}

pub struct Mirror {
    res: Option<Res>,
    sphere_count: u32,
    group_center: Vec3,
    group_radius: f32,
    tris: Cell<u64>,
    draws: Cell<u32>,
}

impl Mirror {
    pub fn new() -> Self {
        Self {
            res: None,
            sphere_count: 0,
            group_center: Vec3::ZERO,
            group_radius: 0.0,
            tris: Cell::new(0),
            draws: Cell::new(0),
        }
    }

    fn count(&self, tris: u64) {
        self.tris.set(self.tris.get() + tris);
        self.draws.set(self.draws.get() + 1);
    }

    fn draw_monolith(&self, pass: &mut wgpu::RenderPass<'_>, r: &Res, pipeline: &wgpu::RenderPipeline, view: &View, with_face: bool) {
        let Some(m) = &r.monolith else { return };
        let fc = r.plinth.top;
        if !view.frustum.contains_sphere(fc + Vec3::Y * 8.0, 12.5) {
            return;
        }
        let end = if with_face { m.count } else { m.face_start };
        pass.set_pipeline(pipeline);
        view.bind(pass);
        pass.set_bind_group(2, &r.bind_group, &[]);
        pass.set_vertex_buffer(0, m.vb.slice(..));
        pass.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(0..end, 0, 0..1);
        self.count(end as u64 / 3);
    }

    fn draw_spheres(&self, pass: &mut wgpu::RenderPass<'_>, r: &Res, pipeline: &wgpu::RenderPipeline, view: &View, full_detail: bool) {
        let n = self.sphere_count;
        let Some(m) = &r.sphere_mesh else { return };
        if n == 0 || !view.frustum.contains_sphere(self.group_center, self.group_radius) {
            return;
        }
        let (first, count) = if full_detail { m.lod0 } else { m.lod1 };
        pass.set_pipeline(pipeline);
        view.bind(pass);
        pass.set_bind_group(2, &r.bind_group, &[]);
        pass.set_vertex_buffer(0, m.vb.slice(..));
        pass.set_index_buffer(m.ib.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(first..first + count, 0, 0..n);
        self.count((count / 3) as u64 * n as u64);
    }

    /// Instâncias deste frame: as 3 principais (cromo, ouro, vidro escurecido flutuando) e as extras
    /// em três anéis orbitando o centro do cubemap.
    fn build_instances(cx: &FrameCx) -> Vec<SphereInst> {
        let s = &cx.settings.mirror;
        let t = cx.time as f32;
        let c = cx.world.sphere_centers(t);
        let r = SPHERE_RADII;
        let mut inst = Vec::with_capacity(MAX_SPHERES);
        let metal = |p: Vec3, rad: f32, f0: [f32; 3], rough: f32| SphereInst {
            center_radius: [p.x, p.y, p.z, rad],
            f0_kind: [f0[0], f0[1], f0[2], 0.0],
            params: [rough, 1.5, 0.0, 0.0],
        };
        inst.push(metal(c[0], r[0], [0.95, 0.95, 0.96], 0.012));
        inst.push(metal(c[1], r[1], [1.0, 0.766, 0.336], 0.06));
        // vidro escurecido (fumê): absorção por metro, IOR 1,5 com dispersão
        inst.push(SphereInst {
            center_radius: [c[2].x, c[2].y, c[2].z, r[2]],
            f0_kind: [0.55, 0.45, 0.34, 1.0],
            params: [0.015, 1.5, 0.018, 0.0],
        });

        let center = cx.world.cubemap_center();
        let n = s.sphere_count_extra.min(64);
        let radii = [12.5f32, 15.5, 18.5];
        let speeds = [0.10f32, -0.075, 0.06];
        let heights = [3.6f32, 5.4, 2.3];
        for i in 0..n {
            let ring = (i % 3) as usize;
            let slot = i / 3;
            let in_ring = (n + 2 - ring as u32) / 3;
            let a = slot as f32 / in_ring.max(1) as f32 * std::f32::consts::TAU + t * speeds[ring] + ring as f32 * 0.7;
            let x = center.x + a.cos() * radii[ring];
            let z = center.z + a.sin() * radii[ring];
            let bob = (t * 0.9 + i as f32 * 1.7).sin() * 0.45;
            let y = cx.world.ground_or_water(x, z) + heights[ring] + bob;
            let rad = 0.45 + 0.6 * hash01(i * 3 + 1);
            let (col, glass, base_rough) = EXTRA_MATERIALS[(hash01(i * 3 + 2) * 8.0) as usize % 8];
            let rough = (base_rough + hash01(i * 3 + 3) * s.roughness_variation * 0.8).min(1.0);
            inst.push(SphereInst {
                center_radius: [x, y, z, rad],
                f0_kind: [col[0], col[1], col[2], if glass { 1.0 } else { 0.0 }],
                params: [rough, 1.5, 0.012, 0.0],
            });
        }
        inst
    }
}

impl Default for Mirror {
    fn default() -> Self {
        Self::new()
    }
}

const ATTRS: [wgpu::VertexAttribute; 3] = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Uint32];

fn vertex_layout() -> wgpu::VertexBufferLayout<'static> {
    wgpu::VertexBufferLayout {
        array_stride: std::mem::size_of::<Vertex>() as u64,
        step_mode: wgpu::VertexStepMode::Vertex,
        attributes: &ATTRS,
    }
}

impl Module for Mirror {
    fn name(&self) -> &'static str {
        "mirror"
    }

    fn prepare(&mut self, cx: &mut PrepareCx) {
        self.tris.set(0);
        self.draws.set(0);
        let gpu = cx.gpu;
        if self.res.is_none() {
            let module = shader::create(gpu, "mirror", include_str!("../../shaders/mirror.wgsl"));
            let bgl = pipeline::bind_group_layout(gpu, "mirror", &[entry::storage_ro(0), entry::uniform(1)]);
            let extra = [&bgl];
            let vl = [vertex_layout()];
            let mono = GeometryPipeline::new("mirror monolith", &module, "vs_mono", "fs_mono").buffers(&vl).extra(&extra).build(gpu, cx.shared);
            let mono_shadow = ShadowPipeline::new("mirror monolith shadow", &module, "vs_mono_shadow").buffers(&vl).extra(&extra).build(gpu, cx.shared);
            let sphere = GeometryPipeline::new("mirror spheres", &module, "vs_sphere", "fs_sphere").buffers(&vl).extra(&extra).build(gpu, cx.shared);
            let sphere_shadow = ShadowPipeline::new("mirror spheres shadow", &module, "vs_sphere_shadow").buffers(&vl).extra(&extra).build(gpu, cx.shared);
            // decal: faces de trás da caixa, passa onde a cena está à frente delas (reverse-Z: LessEqual)
            let mut decal = GeometryPipeline::new("mirror contact ao", &module, "vs_decal", "fs_decal")
                .extra(&extra)
                .cull(Some(wgpu::Face::Front))
                .transparent(BLEND_MULTIPLY);
            decal.depth_compare = wgpu::CompareFunction::LessEqual;
            let decal = decal.build(gpu, cx.shared);
            let instances = gpu.buffer(
                "mirror spheres",
                (MAX_SPHERES * std::mem::size_of::<SphereInst>()) as u64,
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            );
            let params = gpu.uniform_buffer("mirror params", &<Params as bytemuck::Zeroable>::zeroed());
            let bind_group = pipeline::bind_group(gpu, "mirror", &bgl, &[instances.as_entire_binding(), params.as_entire_binding()]);
            self.res = Some(Res {
                mono,
                mono_shadow,
                sphere,
                sphere_shadow,
                decal,
                instances,
                params,
                bind_group,
                monolith: None,
                monolith_gen: u64::MAX,
                plinth: PlinthInfo::default(),
                sphere_mesh: None,
            });
        }
        let r = self.res.as_mut().unwrap();

        // o monólito depende da altura do chão (heightmap)
        if r.monolith_gen != cx.world.generation {
            r.monolith_gen = cx.world.generation;
            let (b, face_start, plinth) = build_monolith(&cx.world.mirror());
            let vb = gpu.buffer_init("monolith vb", bytemuck::cast_slice(&b.v), wgpu::BufferUsages::VERTEX);
            let ib = gpu.buffer_init("monolith ib", bytemuck::cast_slice(&b.idx), wgpu::BufferUsages::INDEX);
            let bytes = (b.v.len() * std::mem::size_of::<Vertex>() + b.idx.len() * 4) as u64;
            r.monolith = Some(MonolithMesh { vb, ib, count: b.idx.len() as u32, face_start, bytes });
            r.plinth = plinth;
        }

        // malha das esferas: só recria quando a tesselação muda
        let segs = (cx.settings.mirror.sphere_segments.clamp(16, 512) / 4) * 4;
        if r.sphere_mesh.as_ref().map(|m| m.segments) != Some(segs) {
            let mut v = Vec::new();
            let mut idx = Vec::new();
            let lod0 = push_uv_sphere(&mut v, &mut idx, segs);
            let lod1 = push_uv_sphere(&mut v, &mut idx, (segs / 2).max(12));
            let vb = gpu.buffer_init("mirror sphere vb", bytemuck::cast_slice(&v), wgpu::BufferUsages::VERTEX);
            let ib = gpu.buffer_init("mirror sphere ib", bytemuck::cast_slice(&idx), wgpu::BufferUsages::INDEX);
            let bytes = (v.len() * std::mem::size_of::<Vertex>() + idx.len() * 4) as u64;
            r.sphere_mesh = Some(SphereMesh { vb, ib, lod0, lod1, segments: segs, bytes });
        }
    }

    fn compute(&mut self, cx: &FrameCx, _enc: &mut wgpu::CommandEncoder) {
        let Some(r) = &self.res else { return };
        let s = &cx.settings.mirror;
        let inst = if s.spheres_enabled { Self::build_instances(cx) } else { Vec::new() };
        let center = cx.world.cubemap_center();
        let radius = inst
            .iter()
            .map(|i| (Vec3::from_slice(&i.center_radius[..3]) - center).length() + i.center_radius[3])
            .fold(0.0f32, f32::max);
        if !inst.is_empty() {
            cx.gpu.write_slice(&r.instances, 0, &inst);
        }
        self.sphere_count = inst.len() as u32;
        self.group_center = center;
        self.group_radius = radius;

        let m = cx.world.mirror();
        let p = &r.plinth;
        let v4 = |v: Vec3, w: f32| [v.x, v.y, v.z, w];
        let params = Params {
            face_center: v4(m.face_center, m.width),
            right: v4(m.right, m.height),
            up: v4(m.up, m.thickness),
            normal: v4(m.normal, m.ground_y),
            plinth: v4(p.top, p.top_h),
            plinth_ext: [p.lower.0, p.lower.1, p.upper.0, p.upper.1],
            decal_c: v4(p.box_c, 0.0),
            decal_h: v4(p.box_h, 0.0),
            cube: v4(center, cx.world.spheres_ground()),
            counts: [
                self.sphere_count,
                s.reflection_bounces.min(4),
                s.env_samples.clamp(1, 64),
                s.surface_octaves.min(10),
            ],
            misc: [s.dirt.clamp(0.0, 1.0), cx.targets.env_cube_res as f32, cx.time as f32, CONTACT_AO_STRENGTH],
        };
        cx.gpu.write(&r.params, &params);
    }

    fn draw_shadow(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(r) = &self.res else { return };
        if cx.settings.mirror.monolith_enabled {
            self.draw_monolith(pass, r, &r.mono_shadow, view, true);
        }
        self.draw_spheres(pass, r, &r.sphere_shadow, view, false);
    }

    fn draw_opaque(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(r) = &self.res else { return };
        let main = view.is_main();
        if cx.settings.mirror.monolith_enabled {
            // no próprio reflexo só a moldura/plinto à frente do plano (o clip corta o resto)
            let with_face = view.kind != ViewKind::MirrorReflection;
            let sc = if main { cx.profiler.begin_pass(pass, "mirror:monolith") } else { crate::profiler::Scope::NONE };
            self.draw_monolith(pass, r, &r.mono, view, with_face);
            cx.profiler.end_pass(pass, sc);
        }
        // esferas não entram no cubemap que elas mesmas refletem
        if !view.kind.is_cube() && cx.view_wants_objects(view) {
            let sc = if main { cx.profiler.begin_pass(pass, "mirror:spheres") } else { crate::profiler::Scope::NONE };
            self.draw_spheres(pass, r, &r.sphere, view, main);
            cx.profiler.end_pass(pass, sc);
        }
    }

    fn draw_transparent(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(r) = &self.res else { return };
        let s = &cx.settings.mirror;
        // o depth copiado só vale para a view principal
        if !view.is_main() || !s.contact_ao {
            return;
        }
        let plinth = (s.monolith_enabled && r.monolith.is_some()) as u32;
        let n = self.sphere_count + plinth;
        if n == 0 {
            return;
        }
        let sc = cx.profiler.begin_pass(pass, "mirror:contact_ao");
        pass.set_pipeline(&r.decal);
        view.bind(pass);
        pass.set_bind_group(2, &r.bind_group, &[]);
        pass.draw(0..36, 0..n);
        cx.profiler.end_pass(pass, sc);
        self.count(12 * n as u64);
    }

    fn stats(&self) -> ModuleStats {
        let mesh_bytes = self.res.as_ref().map_or(0, |r| {
            r.monolith.as_ref().map_or(0, |m| m.bytes) + r.sphere_mesh.as_ref().map_or(0, |m| m.bytes)
        });
        ModuleStats {
            triangles: self.tris.get(),
            draw_calls: self.draws.get(),
            instances: self.sphere_count as u64,
            vram_bytes: (MAX_SPHERES * std::mem::size_of::<SphereInst>() + std::mem::size_of::<Params>()) as u64 + mesh_bytes,
            ..Default::default()
        }
    }
}
