//! Água do lago (dono: water).
//!
//! Compute por frame (`compute`):
//! - FFT de Tessendorf (JONSWAP com fetch de lago, dispersão em profundidade finita, 1–3 cascatas,
//!   64–1024): h(k,t) + IFFT em memória compartilhada (linhas, depois colunas) → deslocamento choppy,
//!   derivadas para normais e espuma do jacobiano acumulada no tempo; mips por compute.
//! - Cáusticas: 1/|det J| do mapa de raios do sol refratados pela cascata fina (RGB com dispersão).
//! - Ondulações: equação de onda 2D no poço da cachoeira, excitada pelo impacto (turbulência + gotas).
//!
//! Desenho: malha log-polar (`mesh_res` colunas × `mesh_res` anéis) centrada na câmera principal e
//! recortada ao retângulo do lago; 16 setores com culling por view. Main = shading completo no passe
//! transparente (escreve depth); reflexo do espelho e faces do cubo = versão simplificada.
//! Instala `t_caustics` e `t_water_data` (ondulações) no group 1 para outros módulos.

use std::cell::Cell;

use glam::{Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::gpu::{self, Gpu};
use crate::modules::{FrameCx, GlobalsCx, Module, ModuleStats, PrepareCx};
use crate::pipeline::{self, BLEND_PREMULTIPLIED, GeometryPipeline, entry};
use crate::settings::{Load, Preset, checkbox, slider_f32, slider_u32, slider_u32_pow2};
use crate::shader;
use crate::view::{self, Globals, View, ViewKind};
use crate::world::{self, World};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WaterSettings {
    pub enabled: bool,
    /// Tamanho da FFT (64–1024, potência de 2).
    pub fft_size: u32,
    /// Cascatas de FFT (1–3).
    pub cascades: u32,
    /// Resolução da malha (128–2048): colunas × anéis da malha log-polar.
    pub mesh_res: u32,
    pub refraction: bool,
    pub caustics: bool,
    pub foam: bool,
    pub ripples: bool,
    pub ripple_res: u32,
    pub wave_amplitude: f32,
    pub choppiness: f32,
}

impl Default for WaterSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl WaterSettings {
    pub fn preset(p: Preset) -> Self {
        Self {
            enabled: true,
            fft_size: p.pick([64, 128, 256, 512, 512, 1024]),
            cascades: p.pick([1, 2, 3, 3, 3, 3]),
            mesh_res: p.pick([128, 256, 512, 1024, 2048, 2048]),
            refraction: p.level() >= Preset::Medio.level(),
            caustics: p.level() >= Preset::Medio.level(),
            foam: p.level() >= Preset::Medio.level(),
            ripples: p.level() >= Preset::Medio.level(),
            ripple_res: p.pick([128, 256, 256, 512, 1024, 1024]),
            wave_amplitude: 1.0,
            choppiness: 1.0,
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        checkbox(
            ui,
            "Água",
            &mut self.enabled,
            "Lago com ondas FFT, reflexo, refração, cáusticas, espuma e ondulações. Desligado: nenhum compute nem desenho da água.",
            None,
        );
        ui.add_enabled_ui(self.enabled, |ui| {
            slider_u32_pow2(
                ui,
                "Tamanho da FFT",
                &mut self.fft_size,
                64,
                1024,
                "Grade do espectro de Tessendorf por cascata (N² log N por frame, em memória compartilhada). Mais = ondas curtas mais finas.",
                Some(Load::Compute),
            );
            slider_u32(
                ui,
                "Cascatas da FFT",
                &mut self.cascades,
                1..=3,
                "Escalas de onda sobrepostas (cada uma é uma FFT inteira e mais 2 amostras de textura por vértice e por pixel).",
                Some(Load::Compute),
            );
            slider_u32_pow2(
                ui,
                "Resolução da malha",
                &mut self.mesh_res,
                128,
                2048,
                "Malha radial densa perto da câmera: colunas × anéis (2048 ≈ 8 M triângulos antes do culling). Cada vértice lê o deslocamento de todas as cascatas.",
                Some(Load::Geometry),
            );
            checkbox(
                ui,
                "Refração",
                &mut self.refraction,
                "Lê a cópia da cena e do depth com distorção, borra pelos mips conforme a profundidade e absorve cor por canal. Desligado: o fundo aparece por blend, sem distorção.",
                Some(Load::Texture),
            );
            checkbox(
                ui,
                "Cáusticas",
                &mut self.caustics,
                "Compute do jacobiano dos raios do sol refratados (RGB com dispersão) + amostra e sombra extra por pixel no fundo raso.",
                Some(Load::Alu),
            );
            checkbox(
                ui,
                "Espuma",
                &mut self.foam,
                "Espuma das cristas (jacobiano), da margem e do poço da cachoeira: Voronoi + fbm procedurais por pixel.",
                Some(Load::Alu),
            );
            checkbox(
                ui,
                "Ondulações (ripples)",
                &mut self.ripples,
                "Equação de onda em compute no poço, excitada pelo impacto da cachoeira.",
                Some(Load::Compute),
            );
            ui.add_enabled_ui(self.ripples, |ui| {
                slider_u32_pow2(
                    ui,
                    "Resolução das ondulações",
                    &mut self.ripple_res,
                    128,
                    1024,
                    "Grade da simulação (96 m de lado): custo cresce com o quadrado.",
                    Some(Load::Compute),
                );
            });
            slider_f32(ui, "Amplitude das ondas", &mut self.wave_amplitude, 0.0..=3.0, "Escala a altura das ondas (visual, sem custo).", None);
            slider_f32(ui, "Choppiness", &mut self.choppiness, 0.0..=2.5, "Deslocamento horizontal que afia as cristas e gera espuma (visual, sem custo).", None);
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Constantes

/// Setores angulares da malha (culling por view).
const SECTORS: u32 = 16;
/// Domínio das ondulações (canto x, z e lado), em volta do poço.
const RIPPLE_ORIGIN: Vec2 = Vec2::new(-48.0, -190.0);
const RIPPLE_SIZE: f32 = 96.0;
/// Período do loop das ondas (ω quantizado em múltiplos de 2π/loop).
const LOOP_SECONDS: f64 = 256.0;
/// Vento/fetch do espectro (lago numa tarde de brisa).
const WIND_SPEED: f32 = 7.0;
const FETCH_M: f32 = 2000.0;
const SPREAD_EXP: f32 = 8.0; // 2s em cos^2s(Δθ/2)
const LAKE_DEPTH_SPECTRUM: f32 = 12.0;
const CAUSTIC_DEPTH: f32 = 4.0;
const WAVE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// z onde a lâmina da cachoeira bate na água (trajetória balística a partir do lip).
fn impact_z() -> f32 {
    let t = (2.0 * (world::LIP_CENTER.y - world::WATER_LEVEL) / world::GRAVITY).sqrt();
    world::LIP_CENTER.z + world::FALL_SPEED0 * t
}

/// Tamanho das cascatas (m), escolhido pelo número de cascatas.
fn cascade_patches(cascades: u32) -> [f32; 4] {
    match cascades {
        1 => [47.0, 0.0, 0.0, 0.0],
        2 => [113.0, 11.3, 0.0, 0.0],
        _ => [173.0, 31.0, 7.3, 0.0],
    }
}

/// Bandas de número de onda de cada cascata (sem contar a mesma onda duas vezes).
fn cascade_bands(n: u32, cascades: u32, patch: &[f32; 4]) -> ([f32; 4], [f32; 4]) {
    let mut lo = [0.0f32; 4];
    let mut hi = [1e9f32; 4];
    for c in 1..cascades as usize {
        // a cascata c começa em 4 ciclos por tile, sem passar do Nyquist da anterior
        let nyq_prev = std::f32::consts::PI * n as f32 / patch[c - 1];
        let b = (4.0 * std::f32::consts::TAU / patch[c]).min(0.9 * nyq_prev);
        hi[c - 1] = b;
        lo[c] = b;
    }
    (lo, hi)
}

/// Normalização de cos^e(θ/2) em [-π, π].
fn spread_norm(e: f32) -> f32 {
    let steps = 2048;
    let mut sum = 0.0f64;
    for i in 0..steps {
        let t = -std::f64::consts::PI + (i as f64 + 0.5) * std::f64::consts::TAU / steps as f64;
        sum += (t * 0.5).cos().abs().powf(e as f64);
    }
    (1.0 / (sum * std::f64::consts::TAU / steps as f64)) as f32
}

// ---------------------------------------------------------------------------------------------
// Uniforms (espelho dos structs WGSL)

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct RenderParams {
    grid: [f32; 4],
    grid2: [f32; 4],
    gridi: [u32; 4],
    patch: [f32; 4],
    wave: [f32; 4],
    flags: [u32; 4],
    ripple: [f32; 4],
    caus: [f32; 4],
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct FftParams {
    n: u32,
    log2n: u32,
    cascades: u32,
    frame: u32,
    time: f32,
    dt: f32,
    choppy: f32,
    amplitude: f32,
    patch: [f32; 4],
    k_lo: [f32; 4],
    k_hi: [f32; 4],
    wind: [f32; 4],
    spec: [f32; 4],
    misc: [f32; 4],
    foam: [f32; 4],
    sun: [f32; 4],
    caus: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct RippleParams {
    res: u32,
    frame: u32,
    drops: u32,
    frozen: u32,
    origin: [f32; 2],
    size: f32,
    dt: f32,
    c2: f32,
    damping: f32,
    time: f32,
    _pad: f32,
    impact: [f32; 4],
    hm: [f32; 4],
}

// ---------------------------------------------------------------------------------------------
// Recursos

/// Layouts, pipelines independentes de settings, uniforms, samplers e dummy.
struct Statics {
    render_bgl: wgpu::BindGroupLayout,
    fft_bgl: wgpu::BindGroupLayout,
    caus_bgl: wgpu::BindGroupLayout,
    mip_bgl: wgpu::BindGroupLayout,
    rip_bgl: wgpu::BindGroupLayout,
    main_pipe: wgpu::RenderPipeline,
    wire_pipe: Option<wgpu::RenderPipeline>,
    simple_pipe: wgpu::RenderPipeline,
    cube_pipe: wgpu::RenderPipeline,
    mip_pipe: wgpu::ComputePipeline,
    rip_pipe: wgpu::ComputePipeline,
    render_params: wgpu::Buffer,
    fft_params: wgpu::Buffer,
    rip_params: wgpu::Buffer,
    samp_repeat: wgpu::Sampler,
    samp_clamp: wgpu::Sampler,
    dummy: wgpu::TextureView,
}

/// Um passo de mip: bind group (src mip m-1, dst mip m) + tamanho do dispatch.
struct MipStep {
    bg: wgpu::BindGroup,
    groups: [u32; 3],
}

struct FftRes {
    n: u32,
    cascades: u32,
    init_pipe: wgpu::ComputePipeline,
    rows_pipe: wgpu::ComputePipeline,
    cols_pipe: wgpu::ComputePipeline,
    assemble_pipe: wgpu::ComputePipeline,
    caus_pipe: wgpu::ComputePipeline,
    _h0: wgpu::Buffer,
    _data: wgpu::Buffer,
    _foam: wgpu::Buffer,
    _disp: wgpu::Texture,
    _deriv: wgpu::Texture,
    disp_view: wgpu::TextureView,
    deriv_view: wgpu::TextureView,
    bg: wgpu::BindGroup,
    mips: Vec<MipStep>,
    mip_levels: u32,
    init_pending: bool,
    wind_dir: Vec2,
    vram: u64,
}

struct CausticsRes {
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    view_d2: wgpu::TextureView,
    bg: wgpu::BindGroup,
    mips: Vec<MipStep>,
    vram: u64,
}

struct RippleRes {
    res: u32,
    _state: [wgpu::Buffer; 2],
    _tex: wgpu::Texture,
    view: wgpu::TextureView,
    view_d2: wgpu::TextureView,
    bgs: [wgpu::BindGroup; 2],
    heightmap: wgpu::TextureView,
    mips: Vec<MipStep>,
    mip_levels: u32,
    parity: usize,
    vram: u64,
}

struct MeshRes {
    res: u32,
    cols_per_sector: u32,
    index: wgpu::Buffer,
    index_count: u32,
    tris_per_sector: u64,
}

/// Parâmetros da malha log-polar deste frame (CPU, para culling por setor).
#[derive(Clone, Copy, Debug)]
struct Grid {
    center: Vec2,
    theta0: f32,
    dtheta: f32,
    r_a: f32,
    r1: f32,
    from_center: bool,
    full: bool,
}

impl Default for Grid {
    fn default() -> Self {
        Self { center: Vec2::ZERO, theta0: 0.0, dtheta: std::f32::consts::TAU, r_a: 0.5, r1: 400.0, from_center: true, full: true }
    }
}

pub struct Water {
    statics: Option<Statics>,
    fft: Option<FftRes>,
    caustics: Option<CausticsRes>,
    ripples: Option<RippleRes>,
    mesh: Option<MeshRes>,
    render_bg: Option<wgpu::BindGroup>,
    render_bg_dirty: bool,
    lake: (Vec2, Vec2),
    lake_gen: u64,
    grid: Grid,
    ymax: f32,
    triangles: Cell<u64>,
    draws: Cell<u32>,
    dispatches: u32,
}

impl Default for Water {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers

fn bind_group_at(gpu: &Gpu, label: &str, layout: &wgpu::BindGroupLayout, entries: &[(u32, wgpu::BindingResource<'_>)]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> =
        entries.iter().map(|(b, r)| wgpu::BindGroupEntry { binding: *b, resource: r.clone() }).collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}

fn storage_tex(binding: u32) -> wgpu::BindGroupLayoutEntry {
    entry::storage_texture(binding, WAVE_FORMAT, wgpu::StorageTextureAccess::WriteOnly, wgpu::TextureViewDimension::D2Array)
}

fn wave_texture(gpu: &Gpu, label: &str, size: u32, layers: u32) -> (wgpu::Texture, u32) {
    let mips = gpu::mip_count(size, size);
    let t = gpu.texture_layers(
        label,
        (size, size),
        layers,
        WAVE_FORMAT,
        mips,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    );
    (t, mips)
}

fn array_view(t: &wgpu::Texture, label: &str) -> wgpu::TextureView {
    gpu::full_view(t, wgpu::TextureViewDimension::D2Array, label)
}

/// View de um mip só (D2Array) para escrita storage.
fn mip_array_view(t: &wgpu::Texture, mip: u32, label: &str) -> wgpu::TextureView {
    gpu::mip_view(t, mip, wgpu::TextureViewDimension::D2Array, label)
}

/// View D2 (layer 0, todos os mips) para instalar no group 1.
fn d2_view(t: &wgpu::Texture, label: &str) -> wgpu::TextureView {
    t.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_array_layer: 0,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

fn mip_steps(gpu: &Gpu, bgl: &wgpu::BindGroupLayout, t: &wgpu::Texture) -> Vec<MipStep> {
    let mips = t.mip_level_count();
    let layers = t.depth_or_array_layers();
    (1..mips)
        .map(|m| {
            let src = mip_array_view(t, m - 1, "water mip src");
            let dst = mip_array_view(t, m, "water mip dst");
            let bg = pipeline::bind_group(
                gpu,
                "water mip",
                bgl,
                &[wgpu::BindingResource::TextureView(&src), wgpu::BindingResource::TextureView(&dst)],
            );
            let w = (t.width() >> m).max(1);
            let h = (t.height() >> m).max(1);
            MipStep { bg, groups: [w.div_ceil(8), h.div_ceil(8), layers] }
        })
        .collect()
}

fn run_mips(pass: &mut wgpu::ComputePass<'_>, pipe: &wgpu::ComputePipeline, steps: &[MipStep]) -> u32 {
    pass.set_pipeline(pipe);
    for s in steps {
        pass.set_bind_group(0, &s.bg, &[]);
        pass.dispatch_workgroups(s.groups[0], s.groups[1], s.groups[2]);
    }
    steps.len() as u32
}

fn wrap_pi(a: f32) -> f32 {
    let t = std::f32::consts::TAU;
    let mut x = (a + std::f32::consts::PI).rem_euclid(t) - std::f32::consts::PI;
    if x <= -std::f32::consts::PI {
        x += t;
    }
    x
}

/// Retângulo (xz) do lago a partir do heightmap da CPU: tudo abaixo do nível da água perto do lago.
fn scan_lake(world: &World) -> (Vec2, Vec2) {
    let default = (Vec2::new(-215.0, -200.0), Vec2::new(215.0, 165.0));
    if !world.has_heightmap() {
        return default;
    }
    let mut mn = Vec2::splat(f32::MAX);
    let mut mx = Vec2::splat(f32::MIN);
    let mut z = -340.0f32;
    while z <= 340.0 {
        let mut x = -340.0f32;
        while x <= 340.0 {
            if world.height_at(x, z) < world::WATER_LEVEL + 0.25 {
                mn = mn.min(Vec2::new(x, z));
                mx = mx.max(Vec2::new(x, z));
            }
            x += 2.0;
        }
        z += 2.0;
    }
    if mn.x > mx.x {
        return default;
    }
    (mn - Vec2::splat(6.0), mx + Vec2::splat(6.0))
}

// ---------------------------------------------------------------------------------------------

impl Water {
    pub fn new() -> Self {
        Self {
            statics: None,
            fft: None,
            caustics: None,
            ripples: None,
            mesh: None,
            render_bg: None,
            render_bg_dirty: true,
            lake: scan_lake(&World::new()),
            lake_gen: u64::MAX,
            grid: Grid::default(),
            ymax: 4.0,
            triangles: Cell::new(0),
            draws: Cell::new(0),
            dispatches: 0,
        }
    }

    fn create_statics(gpu: &Gpu, shared: &crate::shared::SharedResources) -> Statics {
        let d2a = wgpu::TextureViewDimension::D2Array;
        let render_bgl = pipeline::bind_group_layout(
            gpu,
            "water render",
            &[
                entry::uniform(0),
                entry::texture(1, d2a, true),
                entry::texture(2, d2a, true),
                entry::texture(3, d2a, true),
                entry::texture(4, d2a, true),
                entry::sampler(5, wgpu::SamplerBindingType::Filtering),
                entry::sampler(6, wgpu::SamplerBindingType::Filtering),
            ],
        );
        let fft_bgl = pipeline::bind_group_layout(
            gpu,
            "water fft",
            &[
                entry::uniform(0),
                entry::storage(1, false),
                entry::storage(2, false),
                entry::storage(3, false),
                storage_tex(4),
                storage_tex(5),
            ],
        );
        let caus_bgl = pipeline::bind_group_layout(
            gpu,
            "water caustics",
            &[
                entry::uniform(0),
                entry::texture(6, d2a, true),
                entry::sampler(7, wgpu::SamplerBindingType::Filtering),
                storage_tex(8),
            ],
        );
        let mip_bgl = pipeline::bind_group_layout(gpu, "water mips", &[entry::texture(0, d2a, false), storage_tex(1)]);
        let rip_bgl = pipeline::bind_group_layout(
            gpu,
            "water ripples",
            &[
                entry::uniform(0),
                entry::storage_ro(1),
                entry::storage(2, false),
                entry::texture_2d_unfilterable(3),
                storage_tex(4),
            ],
        );

        let module = shader::create(gpu, "water", include_str!("../../shaders/water.wgsl"));
        let extra = [&render_bgl];
        let mut main = GeometryPipeline::new("water", &module, "vs_water", "fs_water")
            .extra(&extra)
            .cull(None)
            .transparent(BLEND_PREMULTIPLIED);
        // escreve depth: partículas/névoa/DOF depois enxergam a superfície
        main.depth_write = true;
        let main_pipe = main.build(gpu, shared);
        let wire_pipe = gpu.caps.wireframe.then(|| {
            let mut w = GeometryPipeline::new("water wire", &module, "vs_water", "fs_water")
                .extra(&extra)
                .cull(None)
                .transparent(BLEND_PREMULTIPLIED)
                .wireframe(true);
            w.depth_write = true;
            w.build(gpu, shared)
        });
        let simple_pipe = GeometryPipeline::new("water simple", &module, "vs_water", "fs_water_simple")
            .extra(&extra)
            .cull(None)
            .transparent(BLEND_PREMULTIPLIED)
            .build(gpu, shared);
        let cube_pipe = GeometryPipeline::new("water cube", &module, "vs_water", "fs_water_cube")
            .extra(&extra)
            .cull(None)
            .build(gpu, shared);

        let mip_module = shader::create_raw(gpu, "water_mips", include_str!("../../shaders/water_mips.wgsl").to_string());
        let mip_layout = pipeline::layout(gpu, "water mips", &[Some(&mip_bgl)]);
        let mip_pipe = pipeline::compute_pipeline(gpu, "water mips", &mip_module, "downsample", &mip_layout);

        let rip_module = shader::create(gpu, "water_ripples", include_str!("../../shaders/water_ripples.wgsl"));
        let rip_layout = pipeline::layout(gpu, "water ripples", &[None, None, Some(&rip_bgl)]);
        let rip_pipe = pipeline::compute_pipeline(gpu, "water ripples", &rip_module, "simulate", &rip_layout);

        let render_params = gpu.uniform_buffer("water render params", &RenderParams::default());
        let fft_params = gpu.uniform_buffer("water fft params", &FftParams::default());
        let rip_params = gpu.uniform_buffer("water ripple params", &RippleParams::default());
        let samp_repeat = gpu.sampler("water repeat", wgpu::AddressMode::Repeat, wgpu::FilterMode::Linear, 16);
        let samp_clamp = gpu.sampler("water clamp", wgpu::AddressMode::ClampToEdge, wgpu::FilterMode::Linear, 4);
        let dummy_tex = gpu.texture_layers(
            "water dummy",
            (1, 1),
            1,
            WAVE_FORMAT,
            1,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let dummy = array_view(&dummy_tex, "water dummy");

        Statics {
            render_bgl,
            fft_bgl,
            caus_bgl,
            mip_bgl,
            rip_bgl,
            main_pipe,
            wire_pipe,
            simple_pipe,
            cube_pipe,
            mip_pipe,
            rip_pipe,
            render_params,
            fft_params,
            rip_params,
            samp_repeat,
            samp_clamp,
            dummy,
        }
    }

    fn create_fft(gpu: &Gpu, st: &Statics, n: u32, cascades: u32) -> FftRes {
        let log2 = n.trailing_zeros();
        let threads = (n / 2).clamp(32, 256).min(gpu.limits.max_compute_invocations_per_workgroup.max(32));
        let src = format!(
            "const FFT_N: u32 = {n}u;\nconst FFT_LOG2: u32 = {log2}u;\nconst FFT_THREADS: u32 = {threads}u;\n{}",
            include_str!("../../shaders/water_fft.wgsl")
        );
        let module = shader::create(gpu, &format!("water_fft {n}"), &src);
        let layout = pipeline::layout(gpu, "water fft", &[None, None, Some(&st.fft_bgl)]);
        let caus_layout = pipeline::layout(gpu, "water caustics", &[None, None, Some(&st.caus_bgl)]);
        let init_pipe = pipeline::compute_pipeline(gpu, "water fft init", &module, "init_spectrum", &layout);
        let rows_pipe = pipeline::compute_pipeline(gpu, "water fft rows", &module, "fft_rows", &layout);
        let cols_pipe = pipeline::compute_pipeline(gpu, "water fft cols", &module, "fft_cols", &layout);
        let assemble_pipe = pipeline::compute_pipeline(gpu, "water fft assemble", &module, "assemble", &layout);
        let caus_pipe = pipeline::compute_pipeline(gpu, "water caustics", &module, "caustics", &caus_layout);

        let cells = (n as u64) * (n as u64) * cascades as u64;
        let st_usage = wgpu::BufferUsages::STORAGE;
        let h0 = gpu.buffer("water h0", cells * 16, st_usage);
        let data = gpu.buffer("water fft data", cells * 2 * 16, st_usage);
        let foam = gpu.buffer("water foam state", cells * 4, st_usage);
        let (disp, mip_levels) = wave_texture(gpu, "water disp", n, cascades);
        let (deriv, _) = wave_texture(gpu, "water deriv", n, cascades);
        let disp_view = array_view(&disp, "water disp");
        let deriv_view = array_view(&deriv, "water deriv");
        let disp_mip0 = mip_array_view(&disp, 0, "water disp mip0");
        let deriv_mip0 = mip_array_view(&deriv, 0, "water deriv mip0");
        use wgpu::BindingResource as R;
        let bg = pipeline::bind_group(
            gpu,
            "water fft",
            &st.fft_bgl,
            &[
                st.fft_params.as_entire_binding(),
                h0.as_entire_binding(),
                data.as_entire_binding(),
                foam.as_entire_binding(),
                R::TextureView(&disp_mip0),
                R::TextureView(&deriv_mip0),
            ],
        );
        let mut mips = mip_steps(gpu, &st.mip_bgl, &disp);
        mips.extend(mip_steps(gpu, &st.mip_bgl, &deriv));
        let tex_bytes = 2 * gpu::texture_bytes(n, n, cascades, mip_levels, 8);
        let vram = cells * (16 + 32 + 4) + tex_bytes;
        log::info!("água: FFT {n}² × {cascades} cascata(s), {threads} threads/grupo, {:.1} MB", vram as f64 / 1048576.0);
        FftRes {
            n,
            cascades,
            init_pipe,
            rows_pipe,
            cols_pipe,
            assemble_pipe,
            caus_pipe,
            _h0: h0,
            _data: data,
            _foam: foam,
            _disp: disp,
            _deriv: deriv,
            disp_view,
            deriv_view,
            bg,
            mips,
            mip_levels,
            init_pending: true,
            wind_dir: Vec2::ZERO,
            vram,
        }
    }

    fn create_caustics(gpu: &Gpu, st: &Statics, fft: &FftRes) -> CausticsRes {
        let n = fft.n;
        let (tex, mips) = wave_texture(gpu, "water caustics", n, 1);
        let view = array_view(&tex, "water caustics");
        let view_d2 = d2_view(&tex, "water caustics d2");
        let mip0 = mip_array_view(&tex, 0, "water caustics mip0");
        use wgpu::BindingResource as R;
        let bg = bind_group_at(
            gpu,
            "water caustics",
            &st.caus_bgl,
            &[
                (0, st.fft_params.as_entire_binding()),
                (6, R::TextureView(&fft.deriv_view)),
                (7, R::Sampler(&st.samp_repeat)),
                (8, R::TextureView(&mip0)),
            ],
        );
        let steps = mip_steps(gpu, &st.mip_bgl, &tex);
        CausticsRes { vram: gpu::texture_bytes(n, n, 1, mips, 8), _tex: tex, view, view_d2, bg, mips: steps }
    }

    fn create_ripples(gpu: &Gpu, st: &Statics, res: u32, heightmap: &wgpu::TextureView) -> RippleRes {
        let cells = (res as u64) * (res as u64);
        let usage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        let a = gpu.buffer("water ripple state a", cells * 8, usage);
        let b = gpu.buffer("water ripple state b", cells * 8, usage);
        let (tex, mip_levels) = wave_texture(gpu, "water ripples", res, 1);
        let view = array_view(&tex, "water ripples");
        let view_d2 = d2_view(&tex, "water ripples d2");
        let bgs = Self::ripple_bind_groups(gpu, st, &a, &b, &tex, heightmap);
        let mips = mip_steps(gpu, &st.mip_bgl, &tex);
        RippleRes {
            res,
            vram: cells * 16 + gpu::texture_bytes(res, res, 1, mip_levels, 8),
            _state: [a, b],
            _tex: tex,
            view,
            view_d2,
            bgs,
            heightmap: heightmap.clone(),
            mips,
            mip_levels,
            parity: 0,
        }
    }

    fn ripple_bind_groups(
        gpu: &Gpu,
        st: &Statics,
        a: &wgpu::Buffer,
        b: &wgpu::Buffer,
        tex: &wgpu::Texture,
        heightmap: &wgpu::TextureView,
    ) -> [wgpu::BindGroup; 2] {
        let mip0 = mip_array_view(tex, 0, "water ripples mip0");
        use wgpu::BindingResource as R;
        let mk = |src: &wgpu::Buffer, dst: &wgpu::Buffer| {
            pipeline::bind_group(
                gpu,
                "water ripples",
                &st.rip_bgl,
                &[
                    st.rip_params.as_entire_binding(),
                    src.as_entire_binding(),
                    dst.as_entire_binding(),
                    R::TextureView(heightmap),
                    R::TextureView(&mip0),
                ],
            )
        };
        [mk(a, b), mk(b, a)]
    }

    fn create_mesh(gpu: &Gpu, res: u32) -> MeshRes {
        let n_a = res.max(SECTORS * 4);
        let n_r = res.max(8);
        let cps = n_a / SECTORS;
        let mut idx: Vec<u32> = Vec::with_capacity((cps * (n_r - 1) * 6) as usize);
        for i in 0..n_r - 1 {
            for j in 0..cps {
                let v00 = i * (cps + 1) + j;
                let v10 = v00 + cps + 1;
                idx.extend_from_slice(&[v00, v10, v00 + 1, v00 + 1, v10, v10 + 1]);
            }
        }
        let index = gpu.buffer_init("water mesh indices", bytemuck::cast_slice(&idx), wgpu::BufferUsages::INDEX);
        MeshRes { res, cols_per_sector: cps, index_count: idx.len() as u32, tris_per_sector: (idx.len() / 3) as u64, index }
    }

    fn rebuild_render_bg(&mut self, gpu: &Gpu) {
        let (Some(st), Some(fft)) = (&self.statics, &self.fft) else {
            self.render_bg = None;
            return;
        };
        use wgpu::BindingResource as R;
        let ripple = self.ripples.as_ref().map(|r| &r.view).unwrap_or(&st.dummy);
        let caus = self.caustics.as_ref().map(|c| &c.view).unwrap_or(&st.dummy);
        self.render_bg = Some(pipeline::bind_group(
            gpu,
            "water render",
            &st.render_bgl,
            &[
                st.render_params.as_entire_binding(),
                R::TextureView(&fft.disp_view),
                R::TextureView(&fft.deriv_view),
                R::TextureView(ripple),
                R::TextureView(caus),
                R::Sampler(&st.samp_repeat),
                R::Sampler(&st.samp_clamp),
            ],
        ));
        self.render_bg_dirty = false;
    }

    /// Malha log-polar deste frame: círculo completo com a câmera sobre o lago, senão só o setor
    /// angular/anel que cobre o retângulo do lago.
    fn update_grid(&mut self, cam: Vec3) {
        let (bmin, bmax) = self.lake;
        let snap = 0.25;
        let c = (Vec2::new(cam.x, cam.z) / snap).round() * snap;
        let height = (cam.y - world::WATER_LEVEL).abs();
        let r_detail = (0.05 * height).max(0.4);
        let corners = [bmin, Vec2::new(bmax.x, bmin.y), bmax, Vec2::new(bmin.x, bmax.y)];
        let r_far = corners.iter().map(|k| (*k - c).length()).fold(0.0f32, f32::max) + 4.0;
        let inside = c.x > bmin.x && c.x < bmax.x && c.y > bmin.y && c.y < bmax.y;
        self.grid = if inside {
            Grid {
                center: c,
                theta0: 0.0,
                dtheta: std::f32::consts::TAU,
                r_a: r_detail.min(r_far * 0.25),
                r1: r_far,
                from_center: true,
                full: true,
            }
        } else {
            let r_near = (c.clamp(bmin, bmax) - c).length();
            let ctr = (bmin + bmax) * 0.5;
            let ac = (ctr.y - c.y).atan2(ctr.x - c.x);
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for k in corners {
                let d = wrap_pi((k.y - c.y).atan2(k.x - c.x) - ac);
                lo = lo.min(d);
                hi = hi.max(d);
            }
            let margin = 0.03;
            Grid {
                center: c,
                theta0: ac + lo - margin,
                dtheta: (hi - lo + 2.0 * margin).min(std::f32::consts::TAU),
                r_a: (r_near - 3.0).max(r_detail).min(r_far * 0.5),
                r1: r_far,
                from_center: false,
                full: false,
            }
        };
    }

    fn sector_visibility(&self, view: &View) -> [bool; SECTORS as usize] {
        let g = &self.grid;
        let mut vis = [false; SECTORS as usize];
        let step = g.dtheta / SECTORS as f32;
        let rin = if g.from_center { 0.0 } else { g.r_a };
        let rout = g.r1 / (step * 0.5).cos().max(0.3) + 8.0;
        let y = self.ymax;
        for (s, v) in vis.iter_mut().enumerate() {
            let a = g.theta0 + step * s as f32;
            let b = a + step;
            let da = Vec2::new(a.cos(), a.sin());
            let db = Vec2::new(b.cos(), b.sin());
            let p2 = [g.center + da * rin, g.center + db * rin, g.center + da * rout, g.center + db * rout];
            let mut pts = [Vec3::ZERO; 8];
            for (i, p) in p2.iter().enumerate() {
                pts[i * 2] = Vec3::new(p.x, world::WATER_LEVEL - y, p.y);
                pts[i * 2 + 1] = Vec3::new(p.x, world::WATER_LEVEL + y, p.y);
            }
            *v = view.frustum.contains_any_polygon(&pts);
        }
        vis
    }

    fn draw_water(&self, pass: &mut wgpu::RenderPass<'_>, view: &View, pipe: &wgpu::RenderPipeline) {
        let (Some(mesh), Some(bg)) = (&self.mesh, &self.render_bg) else { return };
        let vis = self.sector_visibility(view);
        if !vis.iter().any(|v| *v) {
            return;
        }
        pass.set_pipeline(pipe);
        view.bind(pass);
        pass.set_bind_group(2, bg, &[]);
        pass.set_index_buffer(mesh.index.slice(..), wgpu::IndexFormat::Uint32);
        let mut s = 0u32;
        while s < SECTORS {
            if !vis[s as usize] {
                s += 1;
                continue;
            }
            let start = s;
            while s < SECTORS && vis[s as usize] {
                s += 1;
            }
            pass.draw_indexed(0..mesh.index_count, 0, start..s);
            self.draws.set(self.draws.get() + 1);
            self.triangles.set(self.triangles.get() + mesh.tris_per_sector * (s - start) as u64);
        }
    }

    fn drop_all(&mut self, cx: &mut PrepareCx) {
        if self.caustics.take().is_some() {
            cx.shared.set_caustics(None);
        }
        if self.ripples.take().is_some() {
            cx.shared.set_water_data(None);
        }
        self.fft = None;
        self.mesh = None;
        self.render_bg = None;
        self.render_bg_dirty = true;
    }
}

impl Module for Water {
    fn name(&self) -> &'static str {
        "water"
    }

    fn prepare(&mut self, cx: &mut PrepareCx) {
        self.triangles.set(0);
        self.draws.set(0);
        let gpu = cx.gpu;
        let s = cx.settings.water.clone();
        if !s.enabled {
            if self.fft.is_some() || self.mesh.is_some() {
                self.drop_all(cx);
            }
            return;
        }
        if self.statics.is_none() {
            self.statics = Some(Self::create_statics(gpu, cx.shared));
        }
        if cx.world.generation != self.lake_gen {
            self.lake = scan_lake(cx.world);
            self.lake_gen = cx.world.generation;
            log::info!("água: lago em x {:.0}..{:.0}, z {:.0}..{:.0}", self.lake.0.x, self.lake.1.x, self.lake.0.y, self.lake.1.y);
        }
        let st = self.statics.as_ref().unwrap();

        // FFT (recria com N/cascatas; as cáusticas dependem das texturas dela)
        let n = s.fft_size.clamp(64, 1024).next_power_of_two();
        let cascades = s.cascades.clamp(1, 3);
        if self.fft.as_ref().is_none_or(|f| f.n != n || f.cascades != cascades) {
            self.fft = None;
            if self.caustics.take().is_some() {
                cx.shared.set_caustics(None);
            }
            self.fft = Some(Self::create_fft(gpu, st, n, cascades));
            self.render_bg_dirty = true;
        }
        let fft = self.fft.as_ref().unwrap();

        // cáusticas
        if s.caustics && self.caustics.is_none() {
            let c = Self::create_caustics(gpu, st, fft);
            cx.shared.set_caustics(Some(c.view_d2.clone()));
            self.caustics = Some(c);
            self.render_bg_dirty = true;
        } else if !s.caustics && self.caustics.take().is_some() {
            cx.shared.set_caustics(None);
            self.render_bg_dirty = true;
        }

        // ondulações (refaz os bind groups se o heightmap compartilhado mudar)
        let rres = s.ripple_res.clamp(128, 1024).next_power_of_two();
        if s.ripples {
            if self.ripples.as_ref().is_none_or(|r| r.res != rres) {
                let r = Self::create_ripples(gpu, st, rres, &cx.shared.heightmap);
                cx.shared.set_water_data(Some(r.view_d2.clone()));
                self.ripples = Some(r);
                self.render_bg_dirty = true;
            } else if let Some(r) = self.ripples.as_mut()
                && r.heightmap != cx.shared.heightmap
            {
                r.bgs = Self::ripple_bind_groups(gpu, st, &r._state[0], &r._state[1], &r._tex, &cx.shared.heightmap);
                r.heightmap = cx.shared.heightmap.clone();
            }
        } else if self.ripples.take().is_some() {
            cx.shared.set_water_data(None);
            self.render_bg_dirty = true;
        }

        // malha
        let mres = s.mesh_res.clamp(128, 2048).next_power_of_two();
        if self.mesh.as_ref().is_none_or(|m| m.res != mres) {
            self.mesh = Some(Self::create_mesh(gpu, mres));
        }

        if self.render_bg_dirty || self.render_bg.is_none() {
            self.rebuild_render_bg(gpu);
        }
    }

    fn update_globals(&mut self, cx: &GlobalsCx, g: &mut Globals) {
        if !cx.settings.water.enabled {
            return;
        }
        let tile = self.fft.as_ref().map(|f| cascade_patches(f.cascades)[(f.cascades - 1) as usize]).unwrap_or(0.0);
        g.user[0] = Vec4::new(RIPPLE_ORIGIN.x, RIPPLE_ORIGIN.y, RIPPLE_SIZE, tile);
        if self.caustics.is_some() {
            g.quality_flags |= view::QUALITY_CAUSTICS;
        }
        if self.ripples.is_some() {
            g.quality_flags |= view::QUALITY_WATER_DATA;
        }
    }

    fn compute(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        let s = &cx.settings.water;
        self.dispatches = 0;
        if !s.enabled {
            return;
        }
        let main_cam = cx.views.main.camera_pos;
        self.update_grid(main_cam);
        let (Some(st), Some(fft), Some(mesh)) = (&self.statics, &mut self.fft, &self.mesh) else { return };
        let gpu = cx.gpu;
        let n = fft.n;
        let cascades = fft.cascades;
        let patch = cascade_patches(cascades);
        let (k_lo, k_hi) = cascade_bands(n, cascades, &patch);
        let amplitude = s.wave_amplitude.clamp(0.0, 5.0);
        let choppy = s.choppiness.clamp(0.0, 4.0);
        let dt = cx.dt.clamp(0.0, 0.1);
        let frozen = cx.dt <= 0.0;

        // vento do espectro = vento global (regera o espectro se a direção mudar)
        let wind = Vec2::new(cx.globals.wind.x, cx.globals.wind.y);
        let wind = if wind.length_squared() > 1e-6 { wind.normalize() } else { Vec2::X };
        if fft.wind_dir.dot(wind) < 0.995 {
            fft.wind_dir = wind;
            fft.init_pending = true;
        }
        // JONSWAP com fetch limitado (Hasselmann et al.)
        let g = world::GRAVITY;
        let chi = FETCH_M * g / (WIND_SPEED * WIND_SPEED);
        let alpha = 0.076 * chi.powf(-0.22);
        let omega_p = 22.0 * (g * g / (WIND_SPEED * FETCH_M)).powf(1.0 / 3.0);
        let sun = cx.sun_dir();
        let sun_c = Vec3::new(sun.x, sun.y.max(0.08), sun.z).normalize();
        let fp = FftParams {
            n,
            log2n: n.trailing_zeros(),
            cascades,
            frame: cx.frame as u32,
            time: (cx.time.rem_euclid(LOOP_SECONDS)) as f32,
            dt: if frozen { 0.0 } else { dt },
            choppy,
            amplitude,
            patch,
            k_lo,
            k_hi,
            wind: [wind.x, wind.y, WIND_SPEED, SPREAD_EXP],
            spec: [alpha, omega_p, 3.3, spread_norm(SPREAD_EXP)],
            misc: [LAKE_DEPTH_SPECTRUM, (std::f64::consts::TAU / LOOP_SECONDS) as f32, 0.004, 1.0],
            foam: [0.48, 2.2, 0.9, 0.0],
            sun: [sun_c.x, sun_c.y, sun_c.z, CAUSTIC_DEPTH],
            caus: [(cascades - 1) as f32, 6.0, 0.0, 0.0],
        };
        gpu.write(&st.fft_params, &fp);

        // malha + render
        let g2 = &self.grid;
        let rip_mips = self.ripples.as_ref().map(|r| r.mip_levels).unwrap_or(1);
        let rp = RenderParams {
            grid: [g2.center.x, g2.center.y, g2.theta0, g2.dtheta],
            grid2: [g2.r_a, (g2.r1 / g2.r_a).ln().max(1e-3), if g2.from_center { 1.0 } else { 0.0 }, g2.r1],
            gridi: [mesh.cols_per_sector * SECTORS, mesh.res.max(8), mesh.cols_per_sector, g2.full as u32],
            patch,
            wave: [amplitude, choppy, cascades as f32, n as f32],
            flags: [s.refraction as u32, self.caustics.is_some() as u32, s.foam as u32, self.ripples.is_some() as u32],
            ripple: [RIPPLE_ORIGIN.x, RIPPLE_ORIGIN.y, RIPPLE_SIZE, rip_mips as f32],
            caus: [patch[(cascades - 1) as usize], (cascades - 1) as f32, 0.9, CAUSTIC_DEPTH],
            misc: [fft.mip_levels as f32, 0.85, impact_z(), world::LIP_HALF_WIDTH],
        };
        gpu.write(&st.render_params, &rp);
        self.ymax = 1.5 + 2.5 * amplitude;

        let mut dispatches = 0u32;
        // ---- FFT
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("water fft"),
                timestamp_writes: cx.profiler.compute_pass_writes("water:fft"),
            });
            pass.set_bind_group(2, &fft.bg, &[]);
            let g8 = n.div_ceil(8);
            if fft.init_pending {
                pass.set_pipeline(&fft.init_pipe);
                pass.dispatch_workgroups(g8, g8, cascades);
                fft.init_pending = false;
                dispatches += 1;
            }
            pass.set_pipeline(&fft.rows_pipe);
            pass.dispatch_workgroups(n, 2, cascades);
            pass.set_pipeline(&fft.cols_pipe);
            pass.dispatch_workgroups(n, 2, cascades);
            pass.set_pipeline(&fft.assemble_pipe);
            pass.dispatch_workgroups(g8, g8, cascades);
            dispatches += 3;
            dispatches += run_mips(&mut pass, &st.mip_pipe, &fft.mips);
        }

        // ---- cáusticas
        if let Some(c) = &self.caustics {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("water caustics"),
                timestamp_writes: cx.profiler.compute_pass_writes("water:caustics"),
            });
            pass.set_pipeline(&fft.caus_pipe);
            pass.set_bind_group(2, &c.bg, &[]);
            pass.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), 1);
            dispatches += 1;
            dispatches += run_mips(&mut pass, &st.mip_pipe, &c.mips);
        }

        // ---- ondulações
        if let Some(r) = &mut self.ripples {
            let dx = RIPPLE_SIZE / r.res as f32;
            let sim_dt = dt.min(1.0 / 30.0);
            let speed = 1.6; // m/s
            let courant = (speed * sim_dt / dx).min(0.68);
            let rpar = RippleParams {
                res: r.res,
                frame: cx.frame as u32,
                drops: 18,
                frozen: frozen as u32,
                origin: RIPPLE_ORIGIN.to_array(),
                size: RIPPLE_SIZE,
                dt: sim_dt.max(1e-3),
                c2: courant * courant,
                damping: 0.004,
                time: (cx.time.rem_euclid(1000.0)) as f32,
                _pad: 0.0,
                impact: [impact_z(), world::LIP_HALF_WIDTH, 0.018 * (sim_dt * 60.0), 0.05],
                hm: [world::WATER_LEVEL, 0.0, 0.0, 0.0],
            };
            gpu.write(&st.rip_params, &rpar);
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("water ripples"),
                timestamp_writes: cx.profiler.compute_pass_writes("water:ripples"),
            });
            pass.set_pipeline(&st.rip_pipe);
            pass.set_bind_group(2, &r.bgs[r.parity], &[]);
            pass.dispatch_workgroups(r.res.div_ceil(8), r.res.div_ceil(8), 1);
            r.parity ^= 1;
            dispatches += 1;
            dispatches += run_mips(&mut pass, &st.mip_pipe, &r.mips);
        }
        self.dispatches = dispatches;
    }

    fn draw_opaque(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        // faces do cubo não têm passe transparente: versão simples opaca (as esferas refletem o lago)
        if !cx.settings.water.enabled || !view.kind.is_cube() {
            return;
        }
        let Some(st) = &self.statics else { return };
        self.draw_water(pass, view, &st.cube_pipe);
    }

    fn draw_transparent(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        if !cx.settings.water.enabled {
            return;
        }
        let Some(st) = &self.statics else { return };
        match view.kind {
            ViewKind::Main => {
                let pipe = match (&st.wire_pipe, cx.settings.general.wireframe) {
                    (Some(w), true) => w,
                    _ => &st.main_pipe,
                };
                self.draw_water(pass, view, pipe);
            }
            // o espelho vê o lago: versão simplificada (env/céu, profundidade pelo heightmap)
            ViewKind::MirrorReflection => self.draw_water(pass, view, &st.simple_pipe),
            _ => {}
        }
    }

    fn stats(&self) -> ModuleStats {
        let vram = self.fft.as_ref().map(|f| f.vram).unwrap_or(0)
            + self.caustics.as_ref().map(|c| c.vram).unwrap_or(0)
            + self.ripples.as_ref().map(|r| r.vram).unwrap_or(0)
            + self.mesh.as_ref().map(|m| m.index_count as u64 * 4).unwrap_or(0);
        ModuleStats {
            triangles: self.triangles.get(),
            instances: 0,
            particles: 0,
            draw_calls: self.draws.get(),
            dispatches: self.dispatches,
            vram_bytes: vram,
        }
    }
}
