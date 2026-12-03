//! Vegetação (dono: vegetation).
//!
//! Rochas: malhas procedurais na CPU (8 variantes, 4 LODs, `vegetation/rockgen.rs`), até 200 k
//! instâncias posicionadas por hash sobre o heightmap. Todo frame um compute faz culling por
//! frustum + LOD por tamanho em tela para TODAS as views do frame (principal, reflexos, faces do
//! cubo, cascatas de sombra) e escreve listas + argumentos de draw indireto.
//!
//! Grama: todo frame um compute (`grass_gen.wgsl`) varre uma grade presa ao mundo em volta da
//! câmera, descarta o que está fora do frustum/raio/terreno errado e escreve as lâminas visíveis
//! (com vento e rajadas já avaliados) em dois baldes de LOD; o render é draw indirect de tiras.
//!
//! Contagens reais (triângulos, instâncias) vêm de um readback assíncrono dos argumentos
//! indiretos (anel de 3 buffers, sem bloquear o frame).

mod rockgen;

use std::cell::Cell;
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use glam::{Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::gpu::Gpu;
use crate::modules::{FrameCx, Module, ModuleStats, PrepareCx};
use crate::pipeline::{self, GeometryPipeline, ShadowPipeline, entry};
use crate::settings::{Load, Preset, checkbox, slider_count, slider_f32, slider_u32};
use crate::shader;
use crate::view::{View, ViewKind};
use rockgen::{LODS, RockShapes, VARIANTS};

// =============================================================================================
// Configurações

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VegetationSettings {
    /// Instâncias de rocha (0–200 000).
    pub rocks_count: u32,
    /// Subdivisão da icosfera no LOD mais detalhado (0–5).
    pub rock_subdiv: u32,
    /// Multiplicador das distâncias de LOD / corte por tamanho em tela.
    pub rock_lod_bias: f32,
    pub rock_shadows: bool,
    pub grass_enabled: bool,
    /// Orçamento de lâminas visíveis geradas por frame.
    pub grass_count: u32,
    pub grass_distance: f32,
    /// Segmentos por lâmina perto da câmera (3–9).
    pub grass_segments: u32,
    /// Até onde as lâminas usam todos os segmentos (m).
    pub grass_lod_distance: f32,
    pub grass_height: f32,
    pub grass_shadows: bool,
    pub wind_strength: f32,
}

impl Default for VegetationSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl VegetationSettings {
    pub fn preset(p: Preset) -> Self {
        Self {
            rocks_count: p.pick([2_000, 8_000, 20_000, 50_000, 100_000, 200_000]),
            rock_subdiv: p.pick([1, 2, 3, 3, 4, 5]),
            rock_lod_bias: p.pick([0.6, 0.8, 1.0, 1.2, 1.3, 1.4]),
            rock_shadows: true,
            grass_enabled: true,
            grass_count: p.pick([150_000, 400_000, 900_000, 1_600_000, 2_800_000, 4_000_000]),
            grass_distance: p.pick([40.0, 55.0, 80.0, 110.0, 150.0, 220.0]),
            grass_segments: p.pick([3, 4, 5, 6, 8, 9]),
            grass_lod_distance: p.pick([8.0, 12.0, 18.0, 30.0, 50.0, 90.0]),
            grass_height: 0.55,
            grass_shadows: p.level() >= Preset::Alto.level(),
            wind_strength: 1.0,
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Rochas").strong());
        slider_count(
            ui,
            "Rochas",
            &mut self.rocks_count,
            0..=200_000,
            "Instâncias de rocha (margens, base do paredão, poço da cachoeira, rio, encostas). Todas passam pelo culling em compute a cada frame, em todas as views; as visíveis viram draws indiretos.",
            Some(Load::Geometry),
        );
        slider_u32(
            ui,
            "Subdivisão das rochas",
            &mut self.rock_subdiv,
            0..=5,
            "Nível da icosfera do LOD mais detalhado; cada nível multiplica os triângulos por 4 (5 = 20 480 triângulos por rocha). Os LODs seguintes usam 1, 2 e 3 níveis a menos.",
            Some(Load::Geometry),
        );
        slider_f32(
            ui,
            "Detalhe das rochas (LOD)",
            &mut self.rock_lod_bias,
            0.25..=4.0,
            "Multiplica a distância de cada LOD e reduz o corte de rochas pequenas em tela: maior = mais triângulos e mais rochas desenhadas.",
            Some(Load::Geometry),
        );
        checkbox(
            ui,
            "Sombras das rochas",
            &mut self.rock_shadows,
            "Desenha as rochas em cada cascata de sombra (culling e LOD próprios por cascata).",
            Some(Load::Geometry),
        );
        ui.separator();
        ui.label(egui::RichText::new("Grama").strong());
        checkbox(
            ui,
            "Grama",
            &mut self.grass_enabled,
            "Lâminas geradas por compute a cada frame em volta da câmera, desenhadas com draw indirect.",
            Some(Load::Compute),
        );
        ui.add_enabled_ui(self.grass_enabled, |ui| {
            slider_count(
                ui,
                "Lâminas de grama",
                &mut self.grass_count,
                0..=4_000_000,
                "Orçamento de lâminas visíveis por frame (buffer de 32 B por lâmina). A densidade é calculada para caber no orçamento: o compute testa de 2 a 5× esse número de pontos e cada lâmina vira 2·S+1 vértices.",
                Some(Load::Geometry),
            );
            slider_f32(
                ui,
                "Distância da grama (m)",
                &mut self.grass_distance,
                10.0..=300.0,
                "Raio em volta da câmera onde o orçamento de lâminas é espalhado. Mais longe = grama até mais longe, porém menos densa perto; o custo total segue o nº de lâminas, não este raio.",
                None,
            );
            slider_u32(
                ui,
                "Segmentos por lâmina",
                &mut self.grass_segments,
                3..=9,
                "Segmentos da curva de cada lâmina perto da câmera (2·S+1 vértices, 2·S−1 triângulos). Longe cai para ~1/3.",
                Some(Load::Geometry),
            );
            slider_f32(
                ui,
                "Distância do LOD (m)",
                &mut self.grass_lod_distance,
                2.0..=150.0,
                "Até onde as lâminas usam todos os segmentos; depois disso usam ~1/3 deles.",
                Some(Load::Geometry),
            );
            slider_f32(
                ui,
                "Altura da grama (m)",
                &mut self.grass_height,
                0.15..=1.5,
                "Lâminas mais altas cobrem mais tela: mais pixels sombreados (sombra em cascata + translucência) e mais overdraw.",
                Some(Load::FillRate),
            );
            checkbox(
                ui,
                "Sombras da grama",
                &mut self.grass_shadows,
                "Desenha as lâminas na primeira cascata de sombra (auto-sombreamento da grama).",
                Some(Load::Geometry),
            );
            slider_f32(
                ui,
                "Vento",
                &mut self.wind_strength,
                0.0..=3.0,
                "Força do vento: curvatura, rajadas e tremulação avaliadas por lâmina no compute a cada frame (0 = sem cálculo de vento).",
                Some(Load::Alu),
            );
            let d = grass_density(self.grass_count, self.grass_distance, 1.6);
            ui.label(
                egui::RichText::new(format!("≈ {:.0} lâminas/m² perto da câmera", d.d0))
                    .small()
                    .weak(),
            );
        });
    }
}

// =============================================================================================
// Estruturas de GPU

const MAX_ROCKS: usize = 200_000;
/// 0 main, 1 reflexo da água, 2 reflexo do espelho, 3..9 faces do cubo, 9..13 cascatas.
const CULL_SLOTS: usize = 13;
const SLOT_WATER: usize = 1;
const SLOT_MIRROR: usize = 2;
const SLOT_CUBE: usize = 3;
const SLOT_SHADOW: usize = 9;
const CULL_WG: u32 = 128;
const ROCK_ARGS_BYTES: u64 = (CULL_SLOTS * LODS * 20) as u64;
/// Limiar (px de raio em tela) do LOD0 com detalhe 1,0.
const ROCK_LOD0_PX: f32 = 110.0;

const GRASS_SLOTS: usize = 3;
const GRASS_ARGS_BYTES: u64 = 48;
const BLADE_BYTES: u64 = 32;

const READBACK_RING: usize = 3;
const READBACK_BYTES: u64 = ROCK_ARGS_BYTES + GRASS_SLOTS as u64 * GRASS_ARGS_BYTES;

const GRASS_COMMON: &str = include_str!("../../shaders/vegetation_grass_common.wgsl");

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CullSlot {
    planes: [[f32; 4]; 6],
    cam: [f32; 4],
    lod: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct CullParams {
    slots: [CullSlot; CULL_SLOTS],
    vradius: [[f32; 4]; 2],
    count: u32,
    mask: u32,
    cap: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RockParams {
    lod_base: [u32; 4],
    lod_verts: [u32; 4],
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GrassParams {
    planes: [[f32; 4]; 6],
    cam: [f32; 4],
    lattice: [f32; 4],
    origin: [i32; 4],
    shape: [f32; 4],
    counts: [u32; 4],
    misc: [f32; 4],
}

/// Densidade da grama: cheia até `r_full`, depois cai com 1/r até `w_min`.
#[derive(Clone, Copy)]
struct GrassDensity {
    d0: f32,
    r_full: f32,
    w_min: f32,
}

/// Escolhe a densidade (lâminas/m²) para que o setor visível (ângulo `hfov`, raio R) tenha
/// ~`count` lâminas: count = d0 · hfov · ∫ w(r) r dr.
fn grass_density(count: u32, radius: f32, hfov: f32) -> GrassDensity {
    let r = radius.max(1.0);
    let r_full = (r * 0.3).max(r.min(12.0));
    let w_min = 0.2;
    let r_m = r_full / w_min;
    let integral = if r <= r_full {
        r * r * 0.5
    } else if r <= r_m {
        r_full * r_full * 0.5 + r_full * (r - r_full)
    } else {
        r_full * r_full * 0.5 + r_full * (r_m - r_full) + w_min * (r * r - r_m * r_m) * 0.5
    };
    let d0 = (count as f32 / (hfov.max(0.3) * integral.max(1.0))).min(4000.0);
    GrassDensity { d0, r_full, w_min }
}

struct RockMeshGpu {
    verts: wgpu::Buffer,
    indices: wgpu::Buffer,
    subdiv: u32,
    lod_tris: [u32; LODS],
    args_template: Vec<u32>,
    bytes: u64,
}

struct RockInstGpu {
    buffer: wgpu::Buffer,
    count: u32,
    generation: u64,
}

struct RockVisGpu {
    buffer: wgpu::Buffer,
    cap: u32,
}

struct Rocks {
    cull_pipe: wgpu::ComputePipeline,
    draw: wgpu::RenderPipeline,
    draw_wire: Option<wgpu::RenderPipeline>,
    shadow: wgpu::RenderPipeline,
    module: wgpu::ShaderModule,
    cull_bgl: wgpu::BindGroupLayout,
    draw_bgl: wgpu::BindGroupLayout,
    cull_params: wgpu::Buffer,
    rock_params: wgpu::Buffer,
    args: wgpu::Buffer,
    shapes: RockShapes,
    mesh: Option<RockMeshGpu>,
    inst: Option<RockInstGpu>,
    vis: Option<RockVisGpu>,
    bind_groups: Option<(wgpu::BindGroup, wgpu::BindGroup)>,
    /// Slots culled neste frame (bitmask).
    mask: u32,
}

struct GrassSlot {
    cap: u32,
    params: wgpu::Buffer,
    /// Só referenciado pelos bind groups.
    #[allow(dead_code)]
    blades: wgpu::Buffer,
    args: wgpu::Buffer,
    shadow_args: wgpu::Buffer,
    gen_bg: wgpu::BindGroup,
    draw_bg: wgpu::BindGroup,
    active: bool,
    segs: (u32, u32),
}

struct Grass {
    gen_pipe: wgpu::ComputePipeline,
    near: wgpu::RenderPipeline,
    far: wgpu::RenderPipeline,
    shadow_near: wgpu::RenderPipeline,
    shadow_far: wgpu::RenderPipeline,
    gen_bgl: wgpu::BindGroupLayout,
    draw_bgl: wgpu::BindGroupLayout,
    slots: Vec<Option<GrassSlot>>,
    applied: Option<(u32, bool)>,
}

/// O que foi desenhado no frame do readback (para converter contadores em triângulos).
#[derive(Clone, Copy, Default)]
struct DrawInfo {
    rock_mask: u32,
    lod_tris: [u32; LODS],
    grass_active: [bool; GRASS_SLOTS],
    grass_segs: [(u32, u32); GRASS_SLOTS],
    grass_shadow: bool,
}

const RB_FREE: u8 = 0;
const RB_COPIED: u8 = 1;
const RB_MAPPING: u8 = 2;
const RB_READY: u8 = 3;
const RB_ERROR: u8 = 4;

struct Readback {
    buffer: wgpu::Buffer,
    state: Arc<AtomicU8>,
    info: DrawInfo,
}

#[derive(Clone, Copy, Default)]
struct Counted {
    triangles: u64,
    rocks_main: u64,
    blades_main: u64,
}

pub struct Vegetation {
    rocks: Option<Rocks>,
    grass: Option<Grass>,
    readback: Vec<Readback>,
    counted: Counted,
    vram: u64,
    draws: Cell<u32>,
    dispatches: u32,
}

impl Vegetation {
    pub fn new() -> Self {
        Self { rocks: None, grass: None, readback: Vec::new(), counted: Counted::default(), vram: 0, draws: Cell::new(0), dispatches: 0 }
    }
}

impl Default for Vegetation {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================================
// Criação

fn dyn_storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: true,
            min_binding_size: None,
        },
        count: None,
    }
}

fn build_rocks(gpu: &Gpu, cx: &PrepareCx) -> Rocks {
    let module = shader::create(gpu, "rocks", include_str!("../../shaders/rocks.wgsl"));
    let cull_bgl = pipeline::bind_group_layout(
        gpu,
        "rocks cull",
        &[entry::uniform(0), entry::storage_ro(1), entry::storage(2, false), entry::storage(3, false)],
    );
    let draw_bgl = pipeline::bind_group_layout(
        gpu,
        "rocks draw",
        &[entry::uniform(4), entry::storage_ro(5), entry::storage_ro(6), dyn_storage_entry(7)],
    );
    let cull_layout = pipeline::layout(gpu, "rocks cull", &[None, None, Some(&cull_bgl)]);
    let cull_pipe = pipeline::compute_pipeline(gpu, "rocks cull", &module, "cull_rocks", &cull_layout);
    let extra = [&draw_bgl];
    let draw = GeometryPipeline::new("rocks", &module, "vs_rock", "fs_rock").extra(&extra).build(gpu, cx.shared);
    let shadow = ShadowPipeline::new("rocks shadow", &module, "vs_rock_shadow").extra(&extra).build(gpu, cx.shared);
    let cull_params = gpu.buffer("rocks cull params", std::mem::size_of::<CullParams>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let rock_params = gpu.buffer("rocks params", std::mem::size_of::<RockParams>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let args = gpu.buffer(
        "rocks indirect",
        ROCK_ARGS_BYTES,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let t0 = std::time::Instant::now();
    let shapes = RockShapes::new();
    log::info!("vegetation: formas das rochas em {:.0} ms", t0.elapsed().as_secs_f64() * 1e3);
    Rocks {
        cull_pipe,
        draw,
        draw_wire: None,
        shadow,
        module,
        cull_bgl,
        draw_bgl,
        cull_params,
        rock_params,
        args,
        shapes,
        mesh: None,
        inst: None,
        vis: None,
        bind_groups: None,
        mask: 0,
    }
}

fn build_grass(gpu: &Gpu, cx: &PrepareCx) -> Grass {
    let gen_module = shader::create_parts(gpu, "grass_gen", &[GRASS_COMMON, include_str!("../../shaders/grass_gen.wgsl")]);
    let draw_module = shader::create_parts(gpu, "grass", &[GRASS_COMMON, include_str!("../../shaders/grass.wgsl")]);
    let gen_bgl = pipeline::bind_group_layout(gpu, "grass gen", &[entry::uniform(0), entry::storage(1, false), entry::storage(2, false)]);
    let draw_bgl = pipeline::bind_group_layout(gpu, "grass draw", &[entry::uniform(0), entry::storage_ro(1)]);
    let gen_layout = pipeline::scene_layout(gpu, cx.shared, "grass gen", &[&gen_bgl]);
    let gen_pipe = pipeline::compute_pipeline(gpu, "grass gen", &gen_module, "generate", &gen_layout);
    let extra = [&draw_bgl];
    let strip = |label: &str, vs: &str| {
        let mut p = GeometryPipeline::new(label, &draw_module, vs, "fs_grass").extra(&extra).cull(None);
        p.topology = wgpu::PrimitiveTopology::TriangleStrip;
        p.build(gpu, cx.shared)
    };
    let shadow_strip = |label: &str, vs: &str| {
        let mut p = ShadowPipeline::new(label, &draw_module, vs).extra(&extra);
        p.topology = wgpu::PrimitiveTopology::TriangleStrip;
        p.build(gpu, cx.shared)
    };
    Grass {
        gen_pipe,
        near: strip("grass near", "vs_near"),
        far: strip("grass far", "vs_far"),
        shadow_near: shadow_strip("grass shadow near", "vs_shadow_near"),
        shadow_far: shadow_strip("grass shadow far", "vs_shadow_far"),
        gen_bgl,
        draw_bgl,
        slots: (0..GRASS_SLOTS).map(|_| None).collect(),
        applied: None,
    }
}

fn make_grass_slot(gpu: &Gpu, g: &Grass, label: &str, cap: u32) -> GrassSlot {
    let cap = cap.max(64);
    let params = gpu.buffer(&format!("{label} params"), std::mem::size_of::<GrassParams>() as u64, wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST);
    let blades = gpu.buffer(&format!("{label} blades"), cap as u64 * BLADE_BYTES, wgpu::BufferUsages::STORAGE);
    let args = gpu.buffer(
        &format!("{label} indirect"),
        GRASS_ARGS_BYTES,
        wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
    );
    let shadow_args = gpu.buffer(&format!("{label} shadow indirect"), 16, wgpu::BufferUsages::INDIRECT | wgpu::BufferUsages::COPY_DST);
    let gen_bg = pipeline::bind_group(gpu, label, &g.gen_bgl, &[params.as_entire_binding(), blades.as_entire_binding(), args.as_entire_binding()]);
    let draw_bg = pipeline::bind_group(gpu, label, &g.draw_bgl, &[params.as_entire_binding(), blades.as_entire_binding()]);
    GrassSlot { cap, params, blades, args, shadow_args, gen_bg, draw_bg, active: false, segs: (1, 1) }
}

/// Px por metro a 1 m de distância (escala da projeção em y).
fn proj_scale(v: &View) -> f32 {
    v.size.1 as f32 * 0.5 * v.proj.y_axis.y.abs()
}

/// Extensão xz do frustum truncado na profundidade `r` (reverse-Z infinito: z_ndc = near / profundidade).
fn frustum_xz_bounds(v: &View, r: f32) -> (Vec2, Vec2) {
    let inv = v.uniform.inv_view_proj;
    let z = v.uniform.near.max(1e-3) / r.max(1.0);
    let c = Vec2::new(v.camera_pos.x, v.camera_pos.z);
    let mut mn = c;
    let mut mx = c;
    for (x, y) in [(-1.0, -1.0), (1.0, -1.0), (-1.0, 1.0), (1.0, 1.0)] {
        let p = inv.project_point3(Vec3::new(x, y, z));
        let q = Vec2::new(p.x, p.z);
        if q.is_finite() {
            mn = mn.min(q);
            mx = mx.max(q);
        }
    }
    (mn.max(c - Vec2::splat(r)), mx.min(c + Vec2::splat(r)))
}

impl Vegetation {
    fn prepare_rocks(&mut self, cx: &mut PrepareCx) {
        let gpu = cx.gpu;
        let s = &cx.settings.vegetation;
        if self.rocks.is_none() {
            self.rocks = Some(build_rocks(gpu, cx));
        }
        let r = self.rocks.as_mut().unwrap();
        let mut rebind = false;

        if cx.settings.general.wireframe && r.draw_wire.is_none() && gpu.caps.wireframe {
            let extra = [&r.draw_bgl];
            r.draw_wire = Some(GeometryPipeline::new("rocks wire", &r.module, "vs_rock", "fs_rock").extra(&extra).wireframe(true).build(gpu, cx.shared));
        }

        let subdiv = s.rock_subdiv.min(rockgen::MAX_SUBDIV);
        if r.mesh.as_ref().is_none_or(|m| m.subdiv != subdiv) {
            let m = rockgen::build_meshes(&r.shapes, subdiv);
            let verts = gpu.buffer_init("rock vertices", bytemuck::cast_slice(&m.vertices), wgpu::BufferUsages::STORAGE);
            let indices = gpu.buffer_init("rock indices", bytemuck::cast_slice(&m.indices), wgpu::BufferUsages::INDEX);
            let params = RockParams { lod_base: m.lod_base, lod_verts: m.lod_verts, misc: [1.0, 1.0, 1.0, 0.0] };
            gpu.write(&r.rock_params, &params);
            let mut lod_tris = [0; LODS];
            let mut args_template = Vec::with_capacity(CULL_SLOTS * LODS * 5);
            for _slot in 0..CULL_SLOTS {
                for lod in 0..LODS {
                    args_template.extend_from_slice(&[m.lod_index_count[lod], 0, m.lod_first_index[lod], 0, 0]);
                }
            }
            for lod in 0..LODS {
                lod_tris[lod] = m.lod_index_count[lod] / 3;
            }
            let bytes = (m.vertices.len() * std::mem::size_of::<rockgen::RockVertex>() + m.indices.len() * 4) as u64;
            r.mesh = Some(RockMeshGpu { verts, indices, subdiv, lod_tris, args_template, bytes });
            rebind = true;
        }

        if cx.world.has_heightmap() && r.inst.as_ref().is_none_or(|i| i.generation != cx.world.generation) {
            let t0 = std::time::Instant::now();
            let list = rockgen::place_rocks(cx.world, &r.shapes, MAX_ROCKS);
            log::info!("vegetation: {} rochas posicionadas em {:.0} ms", list.len(), t0.elapsed().as_secs_f64() * 1e3);
            let buffer = gpu.buffer_init("rock instances", bytemuck::cast_slice(&list), wgpu::BufferUsages::STORAGE);
            r.inst = Some(RockInstGpu { buffer, count: list.len() as u32, generation: cx.world.generation });
            rebind = true;
        }

        // listas visíveis: uma região por (view, LOD), alinhada ao offset dinâmico
        let align = (gpu.limits.min_storage_buffer_offset_alignment as u32 / 4).max(64);
        let wanted = s.rocks_count.min(r.inst.as_ref().map_or(0, |i| i.count));
        let cap = wanted.max(1).div_ceil(align) * align;
        if r.vis.as_ref().is_none_or(|v| v.cap != cap) {
            let size = (CULL_SLOTS * LODS) as u64 * cap as u64 * 4;
            let buffer = gpu.buffer("rock visible", size, wgpu::BufferUsages::STORAGE);
            r.vis = Some(RockVisGpu { buffer, cap });
            rebind = true;
        }

        if (rebind || r.bind_groups.is_none())
            && let (Some(mesh), Some(inst), Some(vis)) = (&r.mesh, &r.inst, &r.vis)
        {
            let cull_bg = pipeline::bind_group(
                gpu,
                "rocks cull",
                &r.cull_bgl,
                &[r.cull_params.as_entire_binding(), inst.buffer.as_entire_binding(), vis.buffer.as_entire_binding(), r.args.as_entire_binding()],
            );
            let draw_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("rocks draw"),
                layout: &r.draw_bgl,
                entries: &[
                    wgpu::BindGroupEntry { binding: 4, resource: r.rock_params.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 5, resource: inst.buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 6, resource: mesh.verts.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &vis.buffer,
                            offset: 0,
                            size: wgpu::BufferSize::new(vis.cap as u64 * 4),
                        }),
                    },
                ],
            });
            r.bind_groups = Some((cull_bg, draw_bg));
        }
    }

    fn prepare_grass(&mut self, cx: &mut PrepareCx) {
        let gpu = cx.gpu;
        let s = &cx.settings.vegetation;
        if self.grass.is_none() {
            self.grass = Some(build_grass(gpu, cx));
        }
        let g = self.grass.as_mut().unwrap();
        let refl = cx.settings.render.reflections_detail == crate::settings::ReflectionDetail::Maximo;
        let count = if s.grass_enabled { s.grass_count } else { 0 };
        let want = (count, refl);
        if g.applied != Some(want) {
            g.applied = Some(want);
            let mut slots: Vec<Option<GrassSlot>> = (0..GRASS_SLOTS).map(|_| None).collect();
            if count > 0 {
                slots[0] = Some(make_grass_slot(gpu, g, "grass main", count));
                if refl {
                    // reflexos: metade do raio e metade do orçamento (só baldes "longe")
                    let c = (count / 2).max(1024);
                    slots[SLOT_WATER] = Some(make_grass_slot(gpu, g, "grass water refl", c));
                    slots[SLOT_MIRROR] = Some(make_grass_slot(gpu, g, "grass mirror refl", c));
                }
            }
            g.slots = slots;
        }
    }

    fn update_vram(&mut self) {
        let mut v = 0u64;
        if let Some(r) = &self.rocks {
            v += ROCK_ARGS_BYTES + std::mem::size_of::<CullParams>() as u64;
            if let Some(m) = &r.mesh {
                v += m.bytes;
            }
            if let Some(i) = &r.inst {
                v += i.count as u64 * std::mem::size_of::<rockgen::RockInstance>() as u64;
            }
            if let Some(vis) = &r.vis {
                v += (CULL_SLOTS * LODS) as u64 * vis.cap as u64 * 4;
            }
        }
        if let Some(g) = &self.grass {
            for sl in g.slots.iter().flatten() {
                v += sl.cap as u64 * BLADE_BYTES + GRASS_ARGS_BYTES + 16 + std::mem::size_of::<GrassParams>() as u64;
            }
        }
        v += READBACK_RING as u64 * READBACK_BYTES;
        self.vram = v;
    }

    /// Recolhe readbacks prontos e pede o map dos copiados no frame anterior (nunca bloqueia).
    fn poll_readback(&mut self, gpu: &Gpu) {
        if self.readback.is_empty() {
            for i in 0..READBACK_RING {
                let buffer = gpu.buffer(&format!("vegetation readback {i}"), READBACK_BYTES, wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST);
                self.readback.push(Readback { buffer, state: Arc::new(AtomicU8::new(RB_FREE)), info: DrawInfo::default() });
            }
        }
        let _ = gpu.device.poll(wgpu::PollType::Poll);
        let mut newest: Option<Counted> = None;
        for rb in &mut self.readback {
            match rb.state.load(Ordering::Acquire) {
                RB_COPIED => {
                    rb.state.store(RB_MAPPING, Ordering::Release);
                    let st = rb.state.clone();
                    rb.buffer.slice(..).map_async(wgpu::MapMode::Read, move |res| {
                        st.store(if res.is_ok() { RB_READY } else { RB_ERROR }, Ordering::Release);
                    });
                }
                RB_READY => {
                    let words: Vec<u32> = match rb.buffer.slice(..).get_mapped_range() {
                        Ok(v) => bytemuck::cast_slice::<u8, u32>(&v).to_vec(),
                        Err(_) => Vec::new(),
                    };
                    rb.buffer.unmap();
                    rb.state.store(RB_FREE, Ordering::Release);
                    if words.len() * 4 >= READBACK_BYTES as usize {
                        newest = Some(count_from_words(&words, &rb.info));
                    }
                }
                RB_ERROR => {
                    rb.buffer.unmap();
                    rb.state.store(RB_FREE, Ordering::Release);
                }
                _ => {}
            }
        }
        if let Some(c) = newest {
            self.counted = c;
        }
    }
}

fn count_from_words(w: &[u32], info: &DrawInfo) -> Counted {
    let mut c = Counted::default();
    for slot in 0..CULL_SLOTS {
        if info.rock_mask & (1 << slot) == 0 {
            continue;
        }
        for lod in 0..LODS {
            let n = w[(slot * LODS + lod) * 5 + 1] as u64;
            c.triangles += n * info.lod_tris[lod] as u64;
            if slot == 0 {
                c.rocks_main += n;
            }
        }
    }
    let base = (ROCK_ARGS_BYTES / 4) as usize;
    for s in 0..GRASS_SLOTS {
        if !info.grass_active[s] {
            continue;
        }
        let o = base + s * (GRASS_ARGS_BYTES / 4) as usize;
        let near = w[o + 1] as u64;
        let far = w[o + 5] as u64;
        let (sn, sf) = info.grass_segs[s];
        c.triangles += near * (2 * sn as u64 - 1) + far * (2 * sf as u64 - 1);
        if s == 0 {
            c.blades_main = near + far;
            if info.grass_shadow {
                c.triangles += (near + far) * (2 * sf as u64 - 1);
            }
        }
    }
    c
}

// =============================================================================================
// Module

impl Module for Vegetation {
    fn name(&self) -> &'static str {
        "vegetation"
    }

    fn prepare(&mut self, cx: &mut PrepareCx) {
        self.draws.set(0);
        self.poll_readback(cx.gpu);
        self.prepare_rocks(cx);
        self.prepare_grass(cx);
        self.update_vram();
    }

    fn compute(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        let s = &cx.settings.vegetation;
        let main = &cx.views.main;
        let mut info = DrawInfo::default();
        self.dispatches = 0;

        // ---- rochas: culling + LOD para todas as views do frame
        if let Some(r) = self.rocks.as_mut() {
            r.mask = 0;
            if let (Some(mesh), Some(inst), Some(vis), Some((cull_bg, _))) = (&r.mesh, &r.inst, &r.vis, &r.bind_groups) {
                let count = s.rocks_count.min(inst.count).min(vis.cap);
                if count > 0 {
                    let bias = s.rock_lod_bias.clamp(0.1, 8.0);
                    let mut p: CullParams = bytemuck::Zeroable::zeroed();
                    let mut mask = 0u32;
                    let main_scale = proj_scale(main);
                    let mut put = |slot: usize, v: &View, shadow: bool| {
                        let mut planes = v.frustum.planes;
                        let (cam, scale, offset, min_px) = if shadow {
                            // casters atrás do near da ortográfica ainda projetam sombra
                            planes[4] = Vec4::new(0.0, 0.0, 0.0, 1.0);
                            (main.camera_pos, main_scale, 1.0, 2.5 / bias)
                        } else {
                            (v.camera_pos, proj_scale(v) / v.uniform.lod_scale.max(0.1), 0.0, 0.7 / bias)
                        };
                        p.slots[slot] = CullSlot {
                            planes: planes.map(|q| q.to_array()),
                            cam: [cam.x, cam.y, cam.z, scale],
                            lod: [ROCK_LOD0_PX / bias, min_px, offset, 4000.0],
                        };
                        mask |= 1 << slot;
                    };
                    put(0, main, false);
                    if let Some(v) = &cx.views.water_refl
                        && cx.view_wants_objects(v)
                    {
                        put(SLOT_WATER, v, false);
                    }
                    if let Some(v) = &cx.views.mirror_refl
                        && cx.view_wants_objects(v)
                    {
                        put(SLOT_MIRROR, v, false);
                    }
                    for (i, v) in cx.views.cube.iter().enumerate().take(6) {
                        if cx.view_wants_objects(v) {
                            put(SLOT_CUBE + i, v, false);
                        }
                    }
                    if s.rock_shadows {
                        for (i, v) in cx.views.shadow.iter().enumerate().take(4) {
                            put(SLOT_SHADOW + i, v, true);
                        }
                    }
                    let rad = r.shapes.radius;
                    p.vradius = [[rad[0], rad[1], rad[2], rad[3]], [rad[4], rad[5], rad[6], rad[7]]];
                    p.count = count;
                    p.mask = mask;
                    p.cap = vis.cap;
                    cx.gpu.write(&r.cull_params, &p);
                    cx.gpu.write_slice(&r.args, 0, &mesh.args_template);
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("rocks cull"),
                        timestamp_writes: cx.profiler.compute_pass_writes("vegetation:rocks_cull"),
                    });
                    pass.set_pipeline(&r.cull_pipe);
                    pass.set_bind_group(2, cull_bg, &[]);
                    pass.dispatch_workgroups(count.div_ceil(CULL_WG), 1, 1);
                    drop(pass);
                    self.dispatches += 1;
                    r.mask = mask;
                    info.rock_mask = mask;
                    info.lod_tris = mesh.lod_tris;
                }
            }
        }

        // ---- grama: geração por frame (main + reflexos no detalhe Máximo)
        if let Some(g) = self.grass.as_mut() {
            for sl in g.slots.iter_mut().flatten() {
                sl.active = false;
            }
            if s.grass_enabled && s.grass_count > 0 {
                let hfov = 2.0 * ((1.0 / main.proj.y_axis.y.abs().max(1e-3)) * main.size.0 as f32 / main.size.1.max(1) as f32).atan();
                let radius = s.grass_distance.max(5.0);
                let dens = grass_density(s.grass_count, radius, hfov);
                let spacing = 1.0 / dens.d0.max(1e-4).sqrt();
                let seg_near = s.grass_segments.clamp(1, 16);
                let seg_far = (seg_near.div_ceil(3)).max(1);
                // câmera alta demais: nenhuma lâmina alcança o raio
                let cam = main.camera_pos;
                let ground = cx.world.height_at(cam.x, cam.z).max(crate::world::WATER_LEVEL);
                let reachable = cam.y - ground < radius;
                let views: [(usize, Option<&View>); GRASS_SLOTS] = [
                    (0, Some(main)),
                    (SLOT_WATER, cx.views.water_refl.as_ref().filter(|v| cx.view_wants_detail(v))),
                    (SLOT_MIRROR, cx.views.mirror_refl.as_ref().filter(|v| cx.view_wants_detail(v))),
                ];
                let mut jobs: Vec<(usize, u32, u32)> = Vec::new();
                for (slot, v) in views {
                    let (Some(v), Some(sl)) = (v, g.slots[slot].as_mut()) else { continue };
                    if !reachable {
                        continue;
                    }
                    let (r_slot, lod_dist, segs) = if slot == 0 {
                        (radius, s.grass_lod_distance, (seg_near, seg_far))
                    } else {
                        (radius * 0.5, 0.0, (seg_far, seg_far))
                    };
                    let (mn, mx) = frustum_xz_bounds(v, r_slot);
                    let ix0 = (mn.x / spacing).floor() as i32;
                    let iz0 = (mn.y / spacing).floor() as i32;
                    let nx = ((mx.x / spacing).ceil() as i32 - ix0 + 1).clamp(0, 65_535 * 8);
                    let nz = ((mx.y / spacing).ceil() as i32 - iz0 + 1).clamp(0, 65_535 * 8);
                    if nx == 0 || nz == 0 {
                        continue;
                    }
                    let vc = v.camera_pos;
                    let gpar = GrassParams {
                        planes: v.frustum.planes.map(|q| q.to_array()),
                        cam: [vc.x, vc.y, vc.z, r_slot],
                        lattice: [spacing, dens.r_full, dens.w_min, lod_dist],
                        origin: [ix0, iz0, nx, nz],
                        shape: [s.grass_height.max(0.05), s.wind_strength.max(0.0), 0.025, 0.042],
                        counts: [sl.cap, segs.0, segs.1, slot as u32],
                        misc: [cx.time as f32, cx.globals.wind.w, 0.0, 0.0],
                    };
                    cx.gpu.write(&sl.params, &gpar);
                    let args: [u32; 12] = [2 * segs.0 + 1, 0, 0, 0, 2 * segs.1 + 1, 0, 0, 0, 0, 0, 0, 0];
                    cx.gpu.write_slice(&sl.args, 0, &args);
                    jobs.push((slot, (nx as u32).div_ceil(8), (nz as u32).div_ceil(8)));
                    sl.active = true;
                    sl.segs = segs;
                    info.grass_active[slot] = true;
                    info.grass_segs[slot] = segs;
                }
                if !jobs.is_empty() {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("grass gen"),
                        timestamp_writes: cx.profiler.compute_pass_writes("vegetation:grass_gen"),
                    });
                    pass.set_pipeline(&g.gen_pipe);
                    main.bind_compute(&mut pass);
                    for (slot, wx, wz) in &jobs {
                        if let Some(sl) = &g.slots[*slot] {
                            pass.set_bind_group(2, &sl.gen_bg, &[]);
                            pass.dispatch_workgroups(*wx, *wz, 1);
                            self.dispatches += 1;
                        }
                    }
                }
                // sombra: o balde "perto" é redesenhado com os segmentos do balde "longe"
                if let Some(sl) = g.slots[0].as_ref()
                    && sl.active
                {
                    let shadow_args: [u32; 4] = [2 * sl.segs.1 + 1, 0, 0, 0];
                    cx.gpu.write_slice(&sl.shadow_args, 0, &shadow_args);
                    enc.copy_buffer_to_buffer(&sl.args, 4, &sl.shadow_args, 4, Some(4));
                    info.grass_shadow = s.grass_shadows && !cx.views.shadow.is_empty();
                }
            }
        }

        // ---- readback assíncrono das contagens
        if let Some(rb) = self.readback.iter_mut().find(|rb| rb.state.load(Ordering::Acquire) == RB_FREE) {
            if let Some(r) = &self.rocks {
                enc.copy_buffer_to_buffer(&r.args, 0, &rb.buffer, 0, Some(ROCK_ARGS_BYTES));
            }
            if let Some(g) = &self.grass {
                for (i, sl) in g.slots.iter().enumerate() {
                    if let Some(sl) = sl
                        && sl.active
                    {
                        enc.copy_buffer_to_buffer(&sl.args, 0, &rb.buffer, ROCK_ARGS_BYTES + i as u64 * GRASS_ARGS_BYTES, Some(GRASS_ARGS_BYTES));
                    }
                }
            }
            rb.info = info;
            rb.state.store(RB_COPIED, Ordering::Release);
        }
    }

    fn draw_shadow(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let ViewKind::Shadow(c) = view.kind else { return };
        self.draw_rocks(pass, view, SLOT_SHADOW + c as usize, true, false);
        if c == 0
            && cx.settings.vegetation.grass_shadows
            && let Some(g) = &self.grass
            && let Some(sl) = &g.slots[0]
            && sl.active
        {
            view.bind(pass);
            pass.set_bind_group(2, &sl.draw_bg, &[]);
            pass.set_pipeline(&g.shadow_near);
            pass.draw_indirect(&sl.shadow_args, 0);
            pass.set_pipeline(&g.shadow_far);
            pass.draw_indirect(&sl.args, 16);
            self.draws.set(self.draws.get() + 2);
        }
    }

    fn draw_opaque(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let slot = match view.kind {
            ViewKind::Main => 0,
            ViewKind::WaterReflection => SLOT_WATER,
            ViewKind::MirrorReflection => SLOT_MIRROR,
            ViewKind::CubeFace(f) => SLOT_CUBE + f as usize,
            ViewKind::Shadow(_) => return,
        };
        let main = view.is_main();
        let wire = main && cx.settings.general.wireframe;
        let sc = if main { cx.profiler.begin_pass(pass, "vegetation:rocks") } else { crate::profiler::Scope::NONE };
        self.draw_rocks(pass, view, slot, false, wire);
        if main {
            cx.profiler.end_pass(pass, sc);
        }
        // grama: principal e, no detalhe Máximo, reflexos planares (cubo nunca)
        if slot <= SLOT_MIRROR
            && let Some(g) = &self.grass
            && let Some(sl) = &g.slots[slot]
            && sl.active
        {
            let sc = if main { cx.profiler.begin_pass(pass, "vegetation:grass") } else { crate::profiler::Scope::NONE };
            view.bind(pass);
            pass.set_bind_group(2, &sl.draw_bg, &[]);
            if slot == 0 {
                pass.set_pipeline(&g.near);
                pass.draw_indirect(&sl.args, 0);
                self.draws.set(self.draws.get() + 1);
            }
            pass.set_pipeline(&g.far);
            pass.draw_indirect(&sl.args, 16);
            self.draws.set(self.draws.get() + 1);
            if main {
                cx.profiler.end_pass(pass, sc);
            }
        }
    }

    fn stats(&self) -> ModuleStats {
        ModuleStats {
            triangles: self.counted.triangles,
            instances: self.counted.rocks_main + self.counted.blades_main,
            particles: 0,
            draw_calls: self.draws.get(),
            dispatches: self.dispatches,
            vram_bytes: self.vram,
        }
    }
}

impl Vegetation {
    fn draw_rocks(&self, pass: &mut wgpu::RenderPass<'_>, view: &View, slot: usize, shadow: bool, wire: bool) {
        let Some(r) = &self.rocks else { return };
        if r.mask & (1 << slot) == 0 {
            return;
        }
        let (Some(mesh), Some(vis), Some((_, draw_bg))) = (&r.mesh, &r.vis, &r.bind_groups) else { return };
        let pipe = if shadow {
            &r.shadow
        } else if wire {
            r.draw_wire.as_ref().unwrap_or(&r.draw)
        } else {
            &r.draw
        };
        pass.set_pipeline(pipe);
        view.bind(pass);
        pass.set_index_buffer(mesh.indices.slice(..), wgpu::IndexFormat::Uint32);
        for lod in 0..LODS {
            let k = slot * LODS + lod;
            let off = (k as u64 * vis.cap as u64 * 4) as u32;
            pass.set_bind_group(2, draw_bg, &[off]);
            pass.draw_indexed_indirect(&r.args, k as u64 * 20);
        }
        self.draws.set(self.draws.get() + LODS as u32);
    }
}

const _: () = assert!(VARIANTS == 8);
