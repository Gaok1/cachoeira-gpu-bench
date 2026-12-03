//! Cachoeira (dono: waterfall): lâmina d'água balística em camadas com ruído de fluxo e bordas
//! espumosas (refrativa), partículas em compute (gotas → respingo/névoa ao bater), espuma no poço,
//! rio no platô fluindo até o lip e arco-íris na névoa.
//!
//! Shaders: `waterfall_common.wgsl` (biblioteca) + `waterfall.wgsl` (lâmina, poço, rio),
//! `particles_sim.wgsl` (compute) e `particles.wgsl` (billboards).

use std::cell::Cell;

use serde::{Deserialize, Serialize};

use crate::modules::{FrameCx, GlobalsCx, Module, ModuleStats, PrepareCx};
use crate::pipeline::{self, BLEND_PREMULTIPLIED, GeometryPipeline, ShadowPipeline, entry};
use crate::settings::{Load, Preset, checkbox, slider_count, slider_f32, slider_u32};
use crate::shader;
use crate::view::{Globals, View, ViewKind};
use crate::world::{self, World};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterfallSettings {
    pub enabled: bool,
    /// Partículas simuladas (0–4 M).
    pub particle_count: u32,
    /// Escala do tamanho dos billboards (0,2–4).
    pub particle_size: f32,
    /// Integrações por frame (1–8).
    pub substeps: u32,
    /// Névoa no impacto (gotas que viram nuvens grandes + volume em raymarch).
    pub mist: bool,
    /// Passos do raymarch da névoa volumétrica (4–48).
    pub mist_steps: u32,
    /// Camadas da lâmina (1–4).
    pub sheet_layers: u32,
    /// Oitavas do ruído de fluxo da lâmina (1–6).
    pub sheet_detail: u32,
    /// Rio no platô.
    pub river: bool,
}

impl Default for WaterfallSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl WaterfallSettings {
    pub fn preset(p: Preset) -> Self {
        Self {
            enabled: true,
            particle_count: p.pick([50_000, 200_000, 500_000, 1_000_000, 2_000_000, 4_000_000]),
            particle_size: p.pick([0.6, 0.8, 1.0, 1.15, 1.3, 1.6]),
            substeps: p.pick([1, 1, 2, 2, 4, 8]),
            mist: p.level() >= Preset::Medio.level(),
            mist_steps: p.pick([6, 8, 12, 16, 24, 32]),
            sheet_layers: p.pick([1, 2, 2, 3, 4, 4]),
            sheet_detail: p.pick([2, 3, 4, 5, 6, 6]),
            river: p.level() >= Preset::Medio.level(),
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        checkbox(
            ui,
            "Cachoeira",
            &mut self.enabled,
            "Lâmina d'água, partículas, névoa, espuma do poço e rio. Desligado, o módulo sai do frame e libera o buffer de partículas.",
            None,
        );
        ui.add_enabled_ui(self.enabled, |ui| {
            slider_count(
                ui,
                "Partículas",
                &mut self.particle_count,
                0..=MAX_PARTICLES,
                "Gotas, respingos e névoa simulados em compute a cada frame (32 bytes cada: 4 M = 128 MB de VRAM). \
                 Escala o compute da simulação, os vértices dos billboards (6 por partícula) e o overdraw.",
                Some(Load::Compute),
            );
            slider_f32(
                ui,
                "Tamanho das partículas",
                &mut self.particle_size,
                0.2..=4.0,
                "Raio dos billboards (a névoa cresce pela metade). A área na tela cresce com o quadrado: \
                 mais pixels com blending e mais leituras de depth para as soft particles.",
                Some(Load::FillRate),
            );
            slider_u32(
                ui,
                "Subpassos de simulação",
                &mut self.substeps,
                1..=8,
                "Integrações por partícula por frame. Cada uma calcula gravidade, arrasto, turbulência 3D \
                 (3 ruídos 3D) e colisão com o heightmap (4 leituras).",
                Some(Load::Compute),
            );
            checkbox(
                ui,
                "Névoa no impacto",
                &mut self.mist,
                "Parte das gotas (1/64, entre 1,5 e 8 mil) vira nuvem grande e lenta ao bater na água, com arco-íris quando o \
                 sol está atrás da câmera. Poucas partículas, mas enormes na tela: overdraw pesado com blending.",
                Some(Load::FillRate),
            );
            ui.add_enabled_ui(self.mist, |ui| {
                slider_u32(
                    ui,
                    "Passos da névoa volumétrica",
                    &mut self.mist_steps,
                    4..=48,
                    "Amostras do raymarch da nuvem do poço por pixel (2 ruídos 3D cada), na área da caixa em volta do impacto.",
                    Some(Load::Alu),
                );
            });
            slider_u32(
                ui,
                "Camadas da lâmina",
                &mut self.sheet_layers,
                1..=4,
                "Cada camada é mais uma lâmina transparente cobrindo a queda inteira, com ruído de fluxo, \
                 sombra em cascata e luz por pixel (a primeira também refrata a cena).",
                Some(Load::FillRate),
            );
            slider_u32(
                ui,
                "Detalhe do fluxo",
                &mut self.sheet_detail,
                1..=6,
                "Oitavas do ruído de fluxo calculadas por pixel em cada camada da lâmina (estrias, espuma e normal).",
                Some(Load::Alu),
            );
            checkbox(
                ui,
                "Rio no platô",
                &mut self.river,
                "Água correndo até a borda: ondas advectadas, corredeira, espuma nas margens, refração e \
                 absorção (lê as cópias de cor e de depth).",
                Some(Load::Alu),
            );
            let mb = self.particle_count as f64 * PARTICLE_BYTES as f64 / (1024.0 * 1024.0);
            ui.weak(format!("Buffer de partículas: {mb:.0} MB"));
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Constantes

pub const MAX_PARTICLES: u32 = 4_000_000;
/// Teto aceito via `--set` (dispatch 1D de 256 por grupo).
const HARD_MAX_PARTICLES: u32 = 8_000_000;
const PARTICLE_BYTES: u64 = 32;
/// Granularidade da capacidade do buffer (evita realocar a cada passo do slider).
const CAPACITY_STEP: u32 = 1 << 18;
/// Partículas por draw call (mantém cada draw curto).
const DRAW_CHUNK: u32 = 1 << 20;
const WORKGROUP: u32 = 256;

const SHEET_NX: u32 = 128;
const SHEET_NY: u32 = 192;
const RIVER_NX: u32 = 40;
const RIVER_NZ: u32 = 360;
const RIVER_Z0: f32 = -1000.0;
const RIVER_POINTS: usize = 64;

/// Densidade de referência: com mais partículas cada uma fica mais transparente (o visual fica mais
/// fino, não estoura em branco), mas toda a carga continua proporcional à contagem.
const REF_PARTICLES: f32 = 300_000.0;
/// Candidatas a névoa: 1/64 das partículas, entre 1,5 e 8 mil (≈2/3 delas estão em névoa a cada
/// instante). São poucas mas enormes na tela; o teto segura o overdraw com milhões de partículas.
const MIST_FRACTION: u32 = 64;
const MIST_MIN: u32 = 1_500;
const MIST_MAX: u32 = 8_000;
const REF_MIST: f32 = 4_000.0;

const FLAG_MIST: u32 = 1;
const FLAG_RIVER: u32 = 2;
const FLAG_ENABLED: u32 = 4;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct WfParams {
    counts: [u32; 4],
    init: [u32; 4],
    sim: [f32; 4],
    sheet: [f32; 4],
    misc: [f32; 4],
    extra: [f32; 4],
    river: [[f32; 4]; 32],
}

// ---------------------------------------------------------------------------------------------
// Recursos

struct Pipelines {
    bgl_sim: wgpu::BindGroupLayout,
    bgl_draw: wgpu::BindGroupLayout,
    params: wgpu::Buffer,
    sheet_bg: wgpu::BindGroup,
    sim_init: wgpu::ComputePipeline,
    sim_step: wgpu::ComputePipeline,
    particles: wgpu::RenderPipeline,
    sheet: wgpu::RenderPipeline,
    sheet_shadow: wgpu::RenderPipeline,
    sheet_cube: wgpu::RenderPipeline,
    pool: wgpu::RenderPipeline,
    river: wgpu::RenderPipeline,
    mist: wgpu::RenderPipeline,
}

struct ParticleBuffer {
    _buffer: wgpu::Buffer,
    capacity: u32,
    sim_bg: wgpu::BindGroup,
    draw_bg: wgpu::BindGroup,
}

#[derive(Default)]
struct Counters {
    triangles: Cell<u64>,
    draws: Cell<u32>,
    dispatches: Cell<u32>,
}

impl Counters {
    fn reset(&self) {
        self.triangles.set(0);
        self.draws.set(0);
        self.dispatches.set(0);
    }
    fn draw(&self, tris: u64) {
        self.triangles.set(self.triangles.get() + tris);
        self.draws.set(self.draws.get() + 1);
    }
}

pub struct Waterfall {
    pipes: Option<Pipelines>,
    buf: Option<ParticleBuffer>,
    /// Partículas ativas (as que a simulação e o draw cobrem).
    active: u32,
    /// Faixa ainda não inicializada (início, quantidade).
    pending_init: Option<(u32, u32)>,
    init_seed: u32,
    river_pts: [[f32; 4]; 32],
    river_gen: u64,
    frame: u32,
    counters: Counters,
}

impl Waterfall {
    pub fn new() -> Self {
        Self {
            pipes: None,
            buf: None,
            active: 0,
            pending_init: None,
            init_seed: 0x1234_5678,
            river_pts: default_river(),
            river_gen: u64::MAX,
            frame: 0,
            counters: Counters::default(),
        }
    }

    fn build_pipelines(cx: &PrepareCx) -> Pipelines {
        let gpu = cx.gpu;
        let lib = include_str!("../../shaders/waterfall_common.wgsl");
        let m_sheet = shader::create_parts(gpu, "waterfall", &[lib, include_str!("../../shaders/waterfall.wgsl")]);
        let m_sim = shader::create_parts(gpu, "waterfall sim", &[lib, include_str!("../../shaders/particles_sim.wgsl")]);
        let m_part = shader::create_parts(gpu, "waterfall particles", &[lib, include_str!("../../shaders/particles.wgsl")]);

        let bgl_sheet = pipeline::bind_group_layout(gpu, "waterfall", &[entry::uniform(0)]);
        let bgl_sim = pipeline::bind_group_layout(gpu, "waterfall sim", &[entry::uniform(0), entry::storage(1, false)]);
        let bgl_draw = pipeline::bind_group_layout(gpu, "waterfall particles", &[entry::uniform(0), entry::storage_ro(1)]);

        let params = gpu.uniform_buffer("waterfall params", &WfParams::zeroed());
        let sheet_bg = pipeline::bind_group(gpu, "waterfall", &bgl_sheet, &[params.as_entire_binding()]);

        let sim_layout = pipeline::scene_layout(gpu, cx.shared, "waterfall sim", &[&bgl_sim]);
        let sim_init = pipeline::compute_pipeline(gpu, "waterfall init", &m_sim, "cs_init", &sim_layout);
        let sim_step = pipeline::compute_pipeline(gpu, "waterfall sim", &m_sim, "cs_simulate", &sim_layout);

        let ex_draw = [&bgl_draw];
        let particles = GeometryPipeline::new("waterfall particles", &m_part, "vs_particle", "fs_particle")
            .extra(&ex_draw)
            .cull(None)
            .transparent(BLEND_PREMULTIPLIED)
            .build(gpu, cx.shared);

        let ex = [&bgl_sheet];
        let sheet = GeometryPipeline::new("waterfall sheet", &m_sheet, "vs_sheet", "fs_sheet")
            .extra(&ex)
            .cull(None)
            .transparent(BLEND_PREMULTIPLIED)
            .build(gpu, cx.shared);
        let sheet_shadow = ShadowPipeline::new("waterfall sheet shadow", &m_sheet, "vs_sheet")
            .extra(&ex)
            .fs("fs_sheet_shadow")
            .build(gpu, cx.shared);
        let sheet_cube = GeometryPipeline::new("waterfall sheet cube", &m_sheet, "vs_sheet", "fs_sheet_cube")
            .extra(&ex)
            .cull(None)
            .build(gpu, cx.shared);
        let pool = GeometryPipeline::new("waterfall pool", &m_sheet, "vs_pool", "fs_pool")
            .extra(&ex)
            .cull(None)
            .transparent(BLEND_PREMULTIPLIED)
            .build(gpu, cx.shared);
        let river = GeometryPipeline::new("waterfall river", &m_sheet, "vs_river", "fs_river")
            .extra(&ex)
            .cull(None)
            .transparent(BLEND_PREMULTIPLIED)
            .build(gpu, cx.shared);

        // caixa da névoa: sem teste de depth (o shader corta pela cópia de depth)
        let mut mist_gp = GeometryPipeline::new("waterfall mist", &m_sheet, "vs_mist", "fs_mist")
            .extra(&ex)
            .cull(None)
            .transparent(BLEND_PREMULTIPLIED);
        mist_gp.depth_compare = wgpu::CompareFunction::Always;
        let mist = mist_gp.build(gpu, cx.shared);

        Pipelines {
            bgl_sim,
            bgl_draw,
            params,
            sheet_bg,
            sim_init,
            sim_step,
            particles,
            sheet,
            sheet_shadow,
            sheet_cube,
            pool,
            river,
            mist,
        }
    }

    /// Ajusta o buffer de partículas à contagem pedida (realoca só quando a capacidade não serve).
    fn update_particles(&mut self, cx: &PrepareCx, wanted: u32) {
        let gpu = cx.gpu;
        let Some(p) = &self.pipes else { return };
        let max_by_limits = (gpu.limits.max_storage_buffer_binding_size as u64 / PARTICLE_BYTES)
            .min(gpu.limits.max_buffer_size / PARTICLE_BYTES)
            .min(HARD_MAX_PARTICLES as u64) as u32;
        let wanted = wanted.min(max_by_limits);
        if wanted == 0 {
            self.buf = None;
            self.active = 0;
            self.pending_init = None;
            return;
        }
        let cap_needed = wanted.div_ceil(CAPACITY_STEP) * CAPACITY_STEP;
        let realloc = match &self.buf {
            None => true,
            Some(b) => b.capacity < wanted || b.capacity > cap_needed * 4,
        };
        if realloc {
            let size = cap_needed as u64 * PARTICLE_BYTES;
            let (buffer, err) = gpu.oom_scope(|| gpu.buffer("waterfall particles", size, wgpu::BufferUsages::STORAGE));
            if let Some(e) = err {
                log::error!("waterfall: sem memória para {wanted} partículas ({e}); desligando as partículas");
                self.buf = None;
                self.active = 0;
                self.pending_init = None;
                return;
            }
            let sim_bg = pipeline::bind_group(gpu, "waterfall sim", &p.bgl_sim, &[p.params.as_entire_binding(), buffer.as_entire_binding()]);
            let draw_bg = pipeline::bind_group(gpu, "waterfall particles", &p.bgl_draw, &[p.params.as_entire_binding(), buffer.as_entire_binding()]);
            self.buf = Some(ParticleBuffer { _buffer: buffer, capacity: cap_needed, sim_bg, draw_bg });
            self.active = wanted;
            self.pending_init = Some((0, wanted));
        } else if wanted != self.active {
            // cresceu dentro da capacidade: inicializa só a faixa nova (a cena não "pisca")
            if wanted > self.active {
                let start = match self.pending_init {
                    Some((s, _)) => s.min(self.active),
                    None => self.active,
                };
                self.pending_init = Some((start, wanted - start));
            }
            self.active = wanted;
        }
    }

    fn draw_particles(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View, stride: u32) {
        let (Some(p), Some(b)) = (&self.pipes, &self.buf) else { return };
        if self.active == 0 {
            return;
        }
        let scope = cx.profiler.begin_pass(pass, "waterfall:particles");
        pass.set_pipeline(&p.particles);
        view.bind(pass);
        pass.set_bind_group(2, &b.draw_bg, &[]);
        let n = self.active.div_ceil(stride);
        let mut start = 0;
        while start < n {
            let end = (start + DRAW_CHUNK).min(n);
            pass.draw(start * 6..end * 6, stride..stride + 1);
            self.counters.draw(2 * (end - start) as u64);
            start = end;
        }
        cx.profiler.end_pass(pass, scope);
    }

    fn draw_sheet(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View, layers: u32) {
        let Some(p) = &self.pipes else { return };
        let scope = cx.profiler.begin_pass(pass, "waterfall:sheet");
        pass.set_pipeline(&p.sheet);
        view.bind(pass);
        pass.set_bind_group(2, &p.sheet_bg, &[]);
        pass.draw(0..SHEET_NX * SHEET_NY * 6, 0..layers);
        self.counters.draw(2 * (SHEET_NX * SHEET_NY) as u64 * layers as u64);
        cx.profiler.end_pass(pass, scope);
    }

    fn draw_pool(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(p) = &self.pipes else { return };
        let scope = cx.profiler.begin_pass(pass, "waterfall:pool");
        pass.set_pipeline(&p.pool);
        view.bind(pass);
        pass.set_bind_group(2, &p.sheet_bg, &[]);
        pass.draw(0..6, 0..1);
        self.counters.draw(2);
        cx.profiler.end_pass(pass, scope);
    }

    fn draw_mist(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(p) = &self.pipes else { return };
        let scope = cx.profiler.begin_pass(pass, "waterfall:mist");
        pass.set_pipeline(&p.mist);
        view.bind(pass);
        pass.set_bind_group(2, &p.sheet_bg, &[]);
        pass.draw(0..36, 0..1);
        self.counters.draw(12);
        cx.profiler.end_pass(pass, scope);
    }

    fn draw_river(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(p) = &self.pipes else { return };
        let scope = cx.profiler.begin_pass(pass, "waterfall:river");
        pass.set_pipeline(&p.river);
        view.bind(pass);
        pass.set_bind_group(2, &p.sheet_bg, &[]);
        pass.draw(0..RIVER_NX * RIVER_NZ * 6, 0..1);
        self.counters.draw(2 * (RIVER_NX * RIVER_NZ) as u64);
        cx.profiler.end_pass(pass, scope);
    }
}

impl Default for Waterfall {
    fn default() -> Self {
        Self::new()
    }
}

impl WfParams {
    fn zeroed() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

/// Rio padrão (antes do heightmap): reto em x = 0 no nível do lip.
fn default_river() -> [[f32; 4]; 32] {
    let y = world::LIP_CENTER.y;
    [[world::LIP_CENTER.x, y, world::LIP_CENTER.x, y]; 32]
}

/// Acha o canal do rio no heightmap da CPU (do lip para montante, seguindo o fundo) e o nível
/// d'água (no lip = altura do lip; rio acima nunca desce). Roda só quando o heightmap muda.
fn find_river(world: &World) -> [[f32; 4]; 32] {
    if !world.has_heightmap() {
        return default_river();
    }
    let n = RIVER_POINTS;
    let z1 = world::LIP_CENTER.z;
    let dz = (z1 - RIVER_Z0) / (n - 1) as f32;
    let mut center = vec![0.0f32; n];
    let mut bed = vec![0.0f32; n];
    let mut prev = world::LIP_CENTER.x;
    for k in (0..n).rev() {
        // um pouco a montante do lip para não cair na face do paredão
        let z = (RIVER_Z0 + dz * k as f32).min(z1 - 1.5);
        let mut best = (f32::MAX, prev);
        let mut x = prev - 40.0;
        while x <= prev + 40.0 {
            let h = world.height_at(x, z) + 0.01 * (x - prev).abs();
            if h < best.0 {
                best = (h, x);
            }
            x += 1.0;
        }
        let hmin = world.height_at(best.1, z);
        // centro = média das colunas do fundo (canal de fundo chato)
        let (mut sx, mut sw) = (0.0f32, 0.0f32);
        let mut x = best.1 - 30.0;
        while x <= best.1 + 30.0 {
            if world.height_at(x, z) < hmin + 0.8 {
                sx += x;
                sw += 1.0;
            }
            x += 1.0;
        }
        let c = if sw > 0.0 { sx / sw } else { best.1 };
        center[k] = c;
        bed[k] = hmin;
        prev = c;
    }
    // suaviza o centro
    let raw = center.clone();
    for k in 1..n - 1 {
        center[k] = 0.25 * raw[k - 1] + 0.5 * raw[k] + 0.25 * raw[k + 1];
    }
    center[n - 1] = world::LIP_CENTER.x;
    let mut level = vec![0.0f32; n];
    level[n - 1] = world::LIP_CENTER.y.max(bed[n - 1] + 0.6);
    for k in (0..n - 1).rev() {
        level[k] = (level[k + 1] + 0.0012 * dz).max(bed[k] + 1.6);
    }
    let mut out = [[0.0f32; 4]; 32];
    for (i, o) in out.iter_mut().enumerate() {
        *o = [center[2 * i], level[2 * i], center[2 * i + 1], level[2 * i + 1]];
    }
    out
}

impl Module for Waterfall {
    fn name(&self) -> &'static str {
        "waterfall"
    }

    fn prepare(&mut self, cx: &mut PrepareCx) {
        self.counters.reset();
        if self.pipes.is_none() {
            self.pipes = Some(Self::build_pipelines(cx));
        }
        let s = &cx.settings.waterfall;
        let wanted = if s.enabled { s.particle_count } else { 0 };
        self.update_particles(cx, wanted);
        if self.river_gen != cx.world.generation {
            self.river_gen = cx.world.generation;
            self.river_pts = find_river(cx.world);
        }
    }

    fn update_globals(&mut self, cx: &GlobalsCx, g: &mut Globals) {
        // slot 1: impacto (x, z), ligado, névoa — para a água (ondulações) e a atmosfera
        let s = &cx.settings.waterfall;
        let impact_z = world::LIP_CENTER.z + world::FALL_SPEED0 * 3.2;
        g.user[1] = glam::Vec4::new(
            world::LIP_CENTER.x,
            impact_z,
            if s.enabled { 1.0 } else { 0.0 },
            if s.enabled && s.mist { 1.0 } else { 0.0 },
        );
    }

    fn compute(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        let Some(p) = &self.pipes else { return };
        let s = &cx.settings.waterfall;
        self.frame = self.frame.wrapping_add(1);

        let mut flags = 0;
        if s.enabled {
            flags |= FLAG_ENABLED;
        }
        if s.mist {
            flags |= FLAG_MIST;
        }
        if s.river {
            flags |= FLAG_RIVER;
        }
        let (init_start, init_count) = self.pending_init.unwrap_or((0, 0));
        if init_count > 0 {
            self.init_seed = self.init_seed.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        }
        let n = self.active.max(1) as f32;
        let density = (REF_PARTICLES / n).powf(0.6).clamp(0.12, 1.6);
        let mist_target = (self.active / MIST_FRACTION).clamp(MIST_MIN, MIST_MAX);
        let mist_every = (self.active / mist_target).max(4);
        let mist_n = (self.active / mist_every).max(1) as f32 * 0.66;
        let mist_density = (REF_MIST / mist_n).powf(0.7).clamp(0.4, 2.5);
        let params = WfParams {
            counts: [self.active, s.substeps.clamp(1, 16), flags, self.frame],
            init: [init_start, init_count, self.init_seed, mist_every],
            // dt limitado (engasgo da janela não explode a simulação); tempo com wrap para o ruído
            sim: [cx.dt.clamp(0.0, 1.0 / 20.0), (cx.time % 600.0) as f32, s.particle_size.clamp(0.05, 8.0), density],
            sheet: [s.sheet_layers.clamp(1, 4) as f32, s.sheet_detail.clamp(1, 8) as f32, SHEET_NX as f32, SHEET_NY as f32],
            misc: [RIVER_Z0, world::LIP_CENTER.z, RIVER_NX as f32, RIVER_NZ as f32],
            extra: [mist_density, s.mist_steps.clamp(1, 64) as f32, 1.0, 0.0],
            river: self.river_pts,
        };
        cx.gpu.write(&p.params, &params);

        if !s.enabled || self.active == 0 {
            return;
        }
        let Some(b) = &self.buf else { return };
        let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("waterfall sim"), timestamp_writes: None });
        cx.views.main.bind_compute(&mut pass);
        pass.set_bind_group(2, &b.sim_bg, &[]);
        if init_count > 0 {
            let scope = cx.profiler.begin_cpass(&mut pass, "waterfall:init");
            pass.set_pipeline(&p.sim_init);
            pass.dispatch_workgroups(init_count.div_ceil(WORKGROUP), 1, 1);
            cx.profiler.end_cpass(&mut pass, scope);
            self.counters.dispatches.set(self.counters.dispatches.get() + 1);
            self.pending_init = None;
        }
        let scope = cx.profiler.begin_cpass(&mut pass, "waterfall:sim");
        pass.set_pipeline(&p.sim_step);
        pass.dispatch_workgroups(self.active.div_ceil(WORKGROUP), 1, 1);
        cx.profiler.end_cpass(&mut pass, scope);
        self.counters.dispatches.set(self.counters.dispatches.get() + 1);
    }

    fn draw_shadow(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(p) = &self.pipes else { return };
        if !cx.settings.waterfall.enabled {
            return;
        }
        // só as cascatas que alcançam a queda (a lâmina tem ~30 m)
        let lip = world::LIP_CENTER;
        if !view.frustum.contains_aabb(glam::Vec3::new(lip.x - 20.0, -1.0, lip.z - 2.0), glam::Vec3::new(lip.x + 20.0, lip.y + 1.0, lip.z + 18.0)) {
            return;
        }
        pass.set_pipeline(&p.sheet_shadow);
        view.bind(pass);
        pass.set_bind_group(2, &p.sheet_bg, &[]);
        pass.draw(0..SHEET_NX * SHEET_NY * 6, 0..1);
        self.counters.draw(2 * (SHEET_NX * SHEET_NY) as u64);
    }

    fn draw_opaque(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        // faces do cubo não têm passe transparente: lâmina opaca com alpha test
        let Some(p) = &self.pipes else { return };
        if !cx.settings.waterfall.enabled || !view.kind.is_cube() || !cx.view_wants_objects(view) {
            return;
        }
        pass.set_pipeline(&p.sheet_cube);
        view.bind(pass);
        pass.set_bind_group(2, &p.sheet_bg, &[]);
        pass.draw(0..SHEET_NX * SHEET_NY * 6, 0..1);
        self.counters.draw(2 * (SHEET_NX * SHEET_NY) as u64);
    }

    fn draw_transparent(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let s = &cx.settings.waterfall;
        if !s.enabled || self.pipes.is_none() {
            return;
        }
        let lip = world::LIP_CENTER;
        let fall_visible = view.frustum.contains_aabb(
            glam::Vec3::new(lip.x - 45.0, -1.0, lip.z - 4.0),
            glam::Vec3::new(lip.x + 45.0, lip.y + 25.0, lip.z + 50.0),
        );
        match view.kind {
            ViewKind::Main => {
                if s.river {
                    self.draw_river(cx, pass, view);
                }
                if fall_visible {
                    self.draw_pool(cx, pass, view);
                    self.draw_sheet(cx, pass, view, s.sheet_layers.clamp(1, 4));
                    if s.mist {
                        self.draw_mist(cx, pass, view);
                    }
                }
                // partículas podem ir longe com o vento: não corta pelo frustum da queda
                self.draw_particles(cx, pass, view, 1);
            }
            ViewKind::WaterReflection | ViewKind::MirrorReflection => {
                if !cx.view_wants_objects(view) {
                    return;
                }
                if s.river && view.kind == ViewKind::MirrorReflection {
                    self.draw_river(cx, pass, view);
                }
                if fall_visible {
                    self.draw_pool(cx, pass, view);
                    self.draw_sheet(cx, pass, view, 1);
                    if cx.view_wants_detail(view) {
                        self.draw_particles(cx, pass, view, 4);
                    }
                }
            }
            _ => {}
        }
    }

    fn stats(&self) -> ModuleStats {
        let vram = self.buf.as_ref().map_or(0, |b| b.capacity as u64 * PARTICLE_BYTES);
        ModuleStats {
            triangles: self.counters.triangles.get(),
            instances: 0,
            particles: self.active as u64,
            draw_calls: self.counters.draws.get(),
            dispatches: self.counters.dispatches.get(),
            vram_bytes: vram + std::mem::size_of::<WfParams>() as u64,
        }
    }
}
