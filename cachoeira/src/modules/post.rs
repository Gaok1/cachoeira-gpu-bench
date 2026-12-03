//! Pós-processamento (dono: post): SSAO (GTAO), DOF bokeh com auto-foco, motion blur de câmera,
//! auto-exposição por histograma em compute, bloom em cadeia de mips (13-tap / tent), tonemap
//! ACES/AgX, aberração cromática, vinheta, grão, CAS e FXAA. Com tudo desligado ainda faz tonemap +
//! saída no formato do output.
//!
//! Ordem no frame:
//! - `after_opaque`: GTAO → blur H → blur V → aplica (×) no HDR.
//! - `post`: [auto-foco] [histograma → exposição] → cópia do estado p/ uniform → DOF → motion blur →
//!   bloom ↓↑ → tonemap (LDR interno) → [FXAA] → final (FXAA/CAS + grão + dither → saída).
//!
//! Nada volta para a CPU: exposição e foco medidos ficam num buffer da GPU. Pipelines são criados
//! uma vez; texturas/bind groups só mudam com os alvos (resize/escala) ou com as opções de meia res.

use std::time::Instant;

use glam::Vec3;
use serde::{Deserialize, Serialize};

use crate::gpu::{self, Gpu, HDR_FORMAT};
use crate::modules::{FrameCx, GlobalsCx, Module, ModuleStats, PrepareCx};
use crate::pipeline::{self, entry};
use crate::settings::{Load, Preset, checkbox, slider_f32, slider_u32};
use crate::shader;
use crate::shared::SharedResources;
use crate::targets::Targets;
use crate::view::{Globals, View};

// ---------------------------------------------------------------------------------------------
// Settings

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum Tonemapper {
    #[default]
    Aces,
    Agx,
    AgxPunchy,
}

impl Tonemapper {
    pub fn label(self) -> &'static str {
        match self {
            Tonemapper::Aces => "ACES",
            Tonemapper::Agx => "AgX",
            Tonemapper::AgxPunchy => "AgX punchy",
        }
    }
    fn code(self) -> u32 {
        match self {
            Tonemapper::Aces => 0,
            Tonemapper::Agx => 1,
            Tonemapper::AgxPunchy => 2,
        }
    }
}

/// Visualização de depuração do pós.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PostView {
    #[default]
    Final,
    Ssao,
    Foco,
    Bloom,
}

impl PostView {
    pub fn label(self) -> &'static str {
        match self {
            PostView::Final => "Final",
            PostView::Ssao => "SSAO",
            PostView::Foco => "Foco (CoC)",
            PostView::Bloom => "Bloom",
        }
    }
    fn code(self) -> u32 {
        match self {
            PostView::Final => 0,
            PostView::Ssao => 1,
            PostView::Foco => 2,
            PostView::Bloom => 3,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PostSettings {
    pub ssao: bool,
    /// Amostras por pixel do GTAO (fatias × passos × 2 lados).
    pub ssao_samples: u32,
    pub ssao_radius: f32,
    pub ssao_half_res: bool,
    /// Expoente da visibilidade (só visual).
    pub ssao_intensity: f32,
    pub bloom: bool,
    pub bloom_intensity: f32,
    pub bloom_mips: u32,
    pub dof: bool,
    pub dof_samples: u32,
    pub dof_half_res: bool,
    pub focus_distance: f32,
    pub auto_focus: bool,
    pub aperture: f32,
    pub motion_blur: bool,
    pub mb_samples: u32,
    /// Fração do intervalo do frame em que o "obturador" fica aberto (0,5 = 180°).
    pub mb_strength: f32,
    pub auto_exposure: bool,
    /// Exposição em EV: compensação com auto-exposição, absoluta (relativa à base) sem.
    pub exposure: f32,
    /// Velocidade de adaptação da auto-exposição (1/s).
    pub exposure_speed: f32,
    pub tonemapper: Tonemapper,
    pub fxaa: bool,
    pub sharpen: f32,
    pub chromatic_aberration: f32,
    pub vignette: f32,
    pub film_grain: f32,
    pub debug_view: PostView,
}

impl Default for PostSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl PostSettings {
    pub fn preset(p: Preset) -> Self {
        Self {
            ssao: p.level() >= Preset::Medio.level(),
            ssao_samples: p.pick([4, 8, 12, 16, 32, 64]),
            ssao_radius: 1.5,
            ssao_half_res: p.level() <= Preset::Alto.level(),
            ssao_intensity: 1.5,
            bloom: true,
            bloom_intensity: 0.6,
            bloom_mips: p.pick([4, 5, 6, 6, 7, 8]),
            dof: p.level() >= Preset::Ultra.level(),
            dof_samples: p.pick([8, 16, 24, 32, 64, 128]),
            dof_half_res: p.level() <= Preset::Ultra.level(),
            focus_distance: 60.0,
            auto_focus: true,
            aperture: 0.6,
            motion_blur: p.level() >= Preset::Ultra.level(),
            mb_samples: p.pick([4, 6, 8, 12, 24, 32]),
            mb_strength: 0.5,
            auto_exposure: true,
            exposure: 0.0,
            exposure_speed: 1.5,
            tonemapper: Tonemapper::Aces,
            fxaa: true,
            sharpen: p.pick([0.0, 0.2, 0.3, 0.3, 0.4, 0.4]),
            chromatic_aberration: 0.08,
            vignette: 0.25,
            film_grain: 0.02,
            debug_view: PostView::Final,
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let head = |ui: &mut egui::Ui, t: &str| {
            ui.add_space(4.0);
            ui.label(egui::RichText::new(t).strong());
        };

        head(ui, "Oclusão de ambiente");
        checkbox(
            ui,
            "SSAO (GTAO)",
            &mut self.ssao,
            "Ground-truth AO em espaço de tela: varre o depth em fatias ao redor de cada pixel, \
             faz blur bilateral em 2 passes e escurece o HDR (mais nas áreas sem sol direto).",
            Some(Load::Texture),
        );
        ui.add_enabled_ui(self.ssao, |ui| {
            slider_u32(
                ui,
                "Amostras SSAO",
                &mut self.ssao_samples,
                4..=64,
                "Amostras por pixel = fatias × passos × 2 lados (4 = 1×2×2 … 64 = 8×4×2). \
                 Cada amostra é uma leitura de depth + reconstrução de posição.",
                Some(Load::Texture),
            );
            slider_f32(
                ui,
                "Raio SSAO (m)",
                &mut self.ssao_radius,
                0.1..=6.0,
                "Raio do hemisfério em metros. Raio maior espalha as leituras pela tela \
                 (pior uso do cache de textura) e escurece áreas maiores.",
                Some(Load::Texture),
            );
            checkbox(
                ui,
                "SSAO em meia resolução",
                &mut self.ssao_half_res,
                "Calcula o AO em 1/4 dos pixels e reconstrói com upsample bilateral. \
                 Desligar = 4× o trabalho do GTAO e do blur.",
                Some(Load::FillRate),
            );
            slider_f32(ui, "Intensidade SSAO", &mut self.ssao_intensity, 0.0..=4.0, "Expoente da oclusão. Só visual, sem custo.", None);
        });

        head(ui, "Bloom");
        checkbox(
            ui,
            "Bloom",
            &mut self.bloom,
            "Cadeia de mips em meia resolução: downsample de 13 amostras (filtro do CoD: Advanced Warfare, \
             Karis average no 1º nível) e upsample tent 3×3 com blending aditivo.",
            Some(Load::FillRate),
        );
        ui.add_enabled_ui(self.bloom, |ui| {
            slider_f32(ui, "Intensidade do bloom", &mut self.bloom_intensity, 0.0..=2.0, "Mistura do bloom com a cena. Só visual, sem custo.", None);
            slider_u32(
                ui,
                "Mips do bloom",
                &mut self.bloom_mips,
                2..=8,
                "Níveis da cadeia (halo mais largo). Cada nível a mais = 1 pass de down + 1 de up \
                 com 1/4 dos pixels do anterior.",
                Some(Load::FillRate),
            );
        });

        head(ui, "Profundidade de campo");
        checkbox(
            ui,
            "Profundidade de campo (bokeh)",
            &mut self.dof,
            "Bokeh por gather num disco de Vogel com CoC calculado do depth: prepara cor+CoC, \
             junta N amostras por pixel e compõe com a imagem nítida.",
            Some(Load::Texture),
        );
        ui.add_enabled_ui(self.dof, |ui| {
            slider_u32(
                ui,
                "Amostras DOF",
                &mut self.dof_samples,
                8..=128,
                "Leituras por pixel no gather do bokeh (custo linear). Poucas = bokeh granulado.",
                Some(Load::Texture),
            );
            checkbox(
                ui,
                "DOF em meia resolução",
                &mut self.dof_half_res,
                "Gather em 1/4 dos pixels + composição em resolução cheia. Desligar = 4× o gather.",
                Some(Load::FillRate),
            );
            checkbox(
                ui,
                "Auto-foco",
                &mut self.auto_focus,
                "Compute pequeno mede o depth no centro da tela e ajusta o foco suavemente (sem readback).",
                Some(Load::Compute),
            );
            ui.add_enabled_ui(!self.auto_focus, |ui| {
                ui.add(egui::Slider::new(&mut self.focus_distance, 1.0..=1000.0).logarithmic(true).text("Distância de foco (m)"))
                    .on_hover_text("Distância em foco quando o auto-foco está desligado. Só visual.");
            });
            slider_f32(
                ui,
                "Abertura",
                &mut self.aperture,
                0.0..=4.0,
                "Tamanho do bokeh (círculo de confusão). Visual; raios grandes espalham as leituras \
                 e pioram o cache de textura.",
                Some(Load::Texture),
            );
        });

        head(ui, "Motion blur");
        checkbox(
            ui,
            "Motion blur de câmera",
            &mut self.motion_blur,
            "Reprojeta cada pixel com a matriz do frame anterior e borra ao longo do movimento da câmera. \
             Sempre faz N leituras por pixel, mesmo parado.",
            Some(Load::Texture),
        );
        ui.add_enabled_ui(self.motion_blur, |ui| {
            slider_u32(ui, "Amostras de motion blur", &mut self.mb_samples, 4..=32, "Leituras por pixel ao longo do vetor de velocidade.", Some(Load::Texture));
            slider_f32(ui, "Obturador", &mut self.mb_strength, 0.0..=1.0, "Fração do frame com o obturador aberto (0,5 = 180°). Só visual.", None);
        });

        head(ui, "Exposição e tonemap");
        checkbox(
            ui,
            "Auto-exposição",
            &mut self.auto_exposure,
            "Histograma de log-luminância de todos os pixels em compute (atomics em memória compartilhada), \
             média com corte de percentis e adaptação temporal. Tudo na GPU.",
            Some(Load::Compute),
        );
        slider_f32(
            ui,
            "Exposição (EV)",
            &mut self.exposure,
            -5.0..=5.0,
            "Com auto-exposição: compensação em stops. Sem: exposição fixa. Só visual.",
            None,
        );
        ui.add_enabled_ui(self.auto_exposure, |ui| {
            slider_f32(ui, "Velocidade de adaptação", &mut self.exposure_speed, 0.1..=10.0, "Quão rápido o olho se adapta (1/s). Só visual.", None);
        });
        ui.horizontal(|ui| {
            ui.label("Tonemap").on_hover_text("Curva HDR → tela. ACES: contraste de cinema. AgX: cores mais naturais nos realces. Custo ALU desprezível.");
            for t in [Tonemapper::Aces, Tonemapper::Agx, Tonemapper::AgxPunchy] {
                ui.selectable_value(&mut self.tonemapper, t, t.label());
            }
        });

        head(ui, "Lente e acabamento");
        slider_f32(
            ui,
            "Aberração cromática",
            &mut self.chromatic_aberration,
            0.0..=1.0,
            "Separa R e B nas bordas. 2 leituras extras por pixel no tonemap (0 = desliga).",
            Some(Load::Texture),
        );
        slider_f32(ui, "Vinheta", &mut self.vignette, 0.0..=1.0, "Escurece os cantos (lei do cos⁴). ALU desprezível.", None);
        slider_f32(ui, "Grão de filme", &mut self.film_grain, 0.0..=0.3, "Ruído animado por pixel na saída. ALU desprezível.", None);

        head(ui, "Antialiasing e nitidez");
        checkbox(
            ui,
            "FXAA",
            &mut self.fxaa,
            "FXAA 3.11: detecta bordas pela luma e busca o fim da borda (até 12 passos). \
             Com CAS ligado vira um pass próprio em resolução interna.",
            Some(Load::Texture),
        );
        slider_f32(
            ui,
            "Nitidez (CAS)",
            &mut self.sharpen,
            0.0..=1.0,
            "Contrast Adaptive Sharpening (AMD): 9 leituras por pixel da saída. 0 = desliga o filtro.",
            Some(Load::Texture),
        );

        head(ui, "Depuração");
        ui.horizontal_wrapped(|ui| {
            ui.label("Visualizar").on_hover_text("Mostra só um componente do pós (AO, círculo de confusão ou bloom).");
            for v in [PostView::Final, PostView::Ssao, PostView::Foco, PostView::Bloom] {
                ui.selectable_value(&mut self.debug_view, v, v.label());
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// GPU

const POST_COMMON: &str = include_str!("../../shaders/post_common.wgsl");
const POST_FRAG: &str = include_str!("../../shaders/post_frag.wgsl");
const POST_SSAO: &str = include_str!("../../shaders/post_ssao.wgsl");
const POST_DOF: &str = include_str!("../../shaders/post_dof.wgsl");
const POST_MB: &str = include_str!("../../shaders/post_motion_blur.wgsl");
const POST_BLOOM: &str = include_str!("../../shaders/post_bloom.wgsl");
const POST_TONEMAP: &str = include_str!("../../shaders/post_tonemap.wgsl");
const POST_FINAL: &str = include_str!("../../shaders/post_final.wgsl");
const POST_EXPOSURE: &str = include_str!("../../shaders/post_exposure.wgsl");

const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const DOF_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const BLOOM_MAX_MIPS: u32 = 8;

/// Faixa do histograma em log2(luminância).
const HIST_LOG_MIN: f32 = -12.0;
const HIST_LOG_RANGE: f32 = 22.0;
/// Luminância média alvo da auto-exposição.
const EXPOSURE_KEY: f32 = 0.16;
/// Exposição manual com 0 EV (calibrada para o dia).
const MANUAL_EXPOSURE_BASE: f32 = 0.3;

/// dst × src (aplica o AO no HDR sem ping-pong).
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

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct PostParams {
    internal: [f32; 4],
    output: [f32; 4],
    ao_size: [f32; 4],
    dof_size: [f32; 4],
    proj: [f32; 4],
    ssao: [f32; 4],
    ssao2: [f32; 4],
    dof: [f32; 4],
    mb: [f32; 4],
    bloom: [f32; 4],
    expo: [f32; 4],
    expo2: [f32; 4],
    look: [f32; 4],
    flags: [u32; 4],
    flags2: [u32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostState {
    exposure: f32,
    avg_log_lum: f32,
    focus: f32,
    exposure_valid: f32,
    target_exposure: f32,
    target_focus: f32,
    focus_valid: f32,
    _p0: f32,
}

fn size4(w: u32, h: u32) -> [f32; 4] {
    let (w, h) = (w.max(1) as f32, h.max(1) as f32);
    [w, h, 1.0 / w, 1.0 / h]
}

/// Pipelines, layouts e buffers fixos (criados uma vez).
struct Pipes {
    bgl: wgpu::BindGroupLayout,
    cbgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    final_module: wgpu::ShaderModule,
    final_format: wgpu::TextureFormat,

    gtao: wgpu::RenderPipeline,
    ao_blur_h: wgpu::RenderPipeline,
    ao_blur_v: wgpu::RenderPipeline,
    ao_apply: wgpu::RenderPipeline,
    dof_prep: wgpu::RenderPipeline,
    dof_gather_full: wgpu::RenderPipeline,
    dof_gather_half: wgpu::RenderPipeline,
    dof_composite: wgpu::RenderPipeline,
    motion_blur: wgpu::RenderPipeline,
    bloom_down_karis: wgpu::RenderPipeline,
    bloom_down: wgpu::RenderPipeline,
    bloom_up: wgpu::RenderPipeline,
    tonemap: wgpu::RenderPipeline,
    fxaa: wgpu::RenderPipeline,
    final_pass: wgpu::RenderPipeline,
    cs_histogram: wgpu::ComputePipeline,
    cs_exposure: wgpu::ComputePipeline,
    cs_focus: wgpu::ComputePipeline,

    params: wgpu::Buffer,
    state: wgpu::Buffer,
    state_ubo: wgpu::Buffer,
    hist: wgpu::Buffer,
    dummy: wgpu::TextureView,
}

impl Pipes {
    fn new(gpu: &Gpu, shared: &SharedResources, output_format: wgpu::TextureFormat) -> Self {
        let d2 = wgpu::TextureViewDimension::D2;
        let bgl = pipeline::bind_group_layout(
            gpu,
            "post",
            &[
                entry::uniform(0),
                entry::texture_2d(1),
                entry::texture_2d(2),
                entry::depth_texture(3, d2),
                entry::uniform(4),
                entry::texture_2d(5),
            ],
        );
        let cbgl = pipeline::bind_group_layout(
            gpu,
            "post compute",
            &[
                entry::uniform(0),
                entry::texture_2d(1),
                entry::storage(2, false),
                entry::storage(3, false),
                entry::depth_texture(4, d2),
            ],
        );
        let layout = pipeline::scene_layout(gpu, shared, "post", &[&bgl]);
        let clayout = pipeline::scene_layout(gpu, shared, "post compute", &[&cbgl]);

        let frag = |label: &str, src: &str| shader::create_parts(gpu, label, &[POST_COMMON, POST_FRAG, src]);
        let m_ssao = frag("post_ssao", POST_SSAO);
        let m_dof = frag("post_dof", POST_DOF);
        let m_mb = frag("post_motion_blur", POST_MB);
        let m_bloom = frag("post_bloom", POST_BLOOM);
        let m_tonemap = frag("post_tonemap", POST_TONEMAP);
        let m_final = frag("post_final", POST_FINAL);
        let m_expo = shader::create_parts(gpu, "post_exposure", &[POST_COMMON, POST_EXPOSURE]);

        let fs = |label: &str, m: &wgpu::ShaderModule, entry_point: &str, format: wgpu::TextureFormat, blend: Option<wgpu::BlendState>| {
            pipeline::fullscreen_pipeline(gpu, label, m, "vs_post", entry_point, &layout, format, blend)
        };
        let cs = |label: &str, entry_point: &str| pipeline::compute_pipeline(gpu, label, &m_expo, entry_point, &clayout);

        let state0 = PostState {
            exposure: MANUAL_EXPOSURE_BASE,
            avg_log_lum: 0.0,
            focus: 60.0,
            exposure_valid: 0.0,
            target_exposure: MANUAL_EXPOSURE_BASE,
            target_focus: 60.0,
            focus_valid: 0.0,
            _p0: 0.0,
        };
        let state = gpu.buffer_init(
            "post state",
            bytemuck::bytes_of(&state0),
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC | wgpu::BufferUsages::COPY_DST,
        );
        let state_ubo = gpu.uniform_buffer("post state ubo", &state0);
        let hist = gpu.buffer_init("post histogram", &[0u8; 1024], wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST);
        let dummy_tex = gpu.texture_2d("post dummy", (1, 1), wgpu::TextureFormat::Rgba8Unorm, 1, wgpu::TextureUsages::TEXTURE_BINDING);
        let dummy = gpu::full_view(&dummy_tex, d2, "post dummy");

        Self {
            gtao: fs("post gtao", &m_ssao, "fs_gtao", AO_FORMAT, None),
            ao_blur_h: fs("post ao blur h", &m_ssao, "fs_ao_blur_h", AO_FORMAT, None),
            ao_blur_v: fs("post ao blur v", &m_ssao, "fs_ao_blur_v", AO_FORMAT, None),
            ao_apply: fs("post ao apply", &m_ssao, "fs_ao_apply", HDR_FORMAT, Some(BLEND_MULTIPLY)),
            dof_prep: fs("post dof prep", &m_dof, "fs_dof_prep", DOF_FORMAT, None),
            dof_gather_full: fs("post dof gather", &m_dof, "fs_dof_gather_full", HDR_FORMAT, None),
            dof_gather_half: fs("post dof gather half", &m_dof, "fs_dof_gather_half", DOF_FORMAT, None),
            dof_composite: fs("post dof composite", &m_dof, "fs_dof_composite", HDR_FORMAT, None),
            motion_blur: fs("post motion blur", &m_mb, "fs_motion_blur", HDR_FORMAT, None),
            bloom_down_karis: fs("post bloom down0", &m_bloom, "fs_bloom_down_karis", BLOOM_FORMAT, None),
            bloom_down: fs("post bloom down", &m_bloom, "fs_bloom_down", BLOOM_FORMAT, None),
            bloom_up: fs("post bloom up", &m_bloom, "fs_bloom_up", BLOOM_FORMAT, Some(pipeline::BLEND_ADDITIVE)),
            tonemap: fs("post tonemap", &m_tonemap, "fs_tonemap", LDR_FORMAT, None),
            fxaa: fs("post fxaa", &m_final, "fs_fxaa", LDR_FORMAT, None),
            final_pass: fs("post final", &m_final, "fs_final", output_format, None),
            cs_histogram: cs("post histogram", "cs_histogram"),
            cs_exposure: cs("post exposure", "cs_exposure"),
            cs_focus: cs("post focus", "cs_focus"),
            final_module: m_final,
            final_format: output_format,
            params: gpu.uniform_buffer("post params", &PostParams::default()),
            state,
            state_ubo,
            hist,
            dummy,
            bgl,
            cbgl,
            layout,
        }
    }

    fn rebuild_final(&mut self, gpu: &Gpu, format: wgpu::TextureFormat) {
        self.final_pass = pipeline::fullscreen_pipeline(gpu, "post final", &self.final_module, "vs_post", "fs_final", &self.layout, format, None);
        self.final_format = format;
    }

    /// Bind group do layout universal dos passes de tela cheia.
    fn bind(&self, gpu: &Gpu, label: &str, src: &wgpu::TextureView, aux: &wgpu::TextureView, depth: &wgpu::TextureView, aux2: &wgpu::TextureView) -> wgpu::BindGroup {
        pipeline::bind_group(
            gpu,
            label,
            &self.bgl,
            &[
                self.params.as_entire_binding(),
                wgpu::BindingResource::TextureView(src),
                wgpu::BindingResource::TextureView(aux),
                wgpu::BindingResource::TextureView(depth),
                self.state_ubo.as_entire_binding(),
                wgpu::BindingResource::TextureView(aux2),
            ],
        )
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct ResKey {
    generation: u64,
    ao_half: bool,
    dof_half: bool,
}

struct Tex2 {
    _texture: wgpu::Texture,
    view: wgpu::TextureView,
}

/// Texturas próprias e bind groups (dependem dos alvos e das opções de meia resolução).
struct Res {
    key: ResKey,
    ao_size: (u32, u32),
    dof_size: (u32, u32),
    ao_a: Tex2,
    ao_b: Tex2,
    dof_a: Tex2,
    dof_b: Tex2,
    ldr_a: Tex2,
    ldr_b: Tex2,
    _bloom: wgpu::Texture,
    bloom_views: Vec<wgpu::TextureView>,
    bloom_levels: u32,

    bg_gtao: wgpu::BindGroup,
    bg_blur_h: wgpu::BindGroup,
    bg_blur_v: wgpu::BindGroup,
    bg_ao_apply: wgpu::BindGroup,
    bg_dof_prep: wgpu::BindGroup,
    bg_dof_gather: wgpu::BindGroup,
    bg_dof_comp: wgpu::BindGroup,
    /// [lendo hdr, lendo hdr_scratch]
    bg_mb: [wgpu::BindGroup; 2],
    bg_bloom_down0: [wgpu::BindGroup; 2],
    /// índice m-1 → desce para o nível m
    bg_bloom_down: Vec<wgpu::BindGroup>,
    /// índice m → sobe do nível m+1 para o m
    bg_bloom_up: Vec<wgpu::BindGroup>,
    bg_tonemap: [wgpu::BindGroup; 2],
    bg_fxaa: wgpu::BindGroup,
    /// [lendo ldr_a, lendo ldr_b]
    bg_final: [wgpu::BindGroup; 2],
    bg_compute: wgpu::BindGroup,
    vram: u64,
}

impl Res {
    fn new(gpu: &Gpu, p: &Pipes, t: &Targets, key: ResKey) -> Self {
        let (iw, ih) = t.internal_size;
        let half = |v: u32| v.div_ceil(2).max(1);
        let ao_size = if key.ao_half { (half(iw), half(ih)) } else { (iw, ih) };
        let dof_size = if key.dof_half { (half(iw), half(ih)) } else { (iw, ih) };
        let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
        let tex = |label: &str, size: (u32, u32), format: wgpu::TextureFormat| {
            let texture = gpu.texture_2d(label, size, format, 1, usage);
            let view = gpu::full_view(&texture, wgpu::TextureViewDimension::D2, label);
            Tex2 { _texture: texture, view }
        };
        let ao_a = tex("post ao a", ao_size, AO_FORMAT);
        let ao_b = tex("post ao b", ao_size, AO_FORMAT);
        let dof_a = tex("post dof a", dof_size, DOF_FORMAT);
        let dof_b = tex("post dof b", dof_size, DOF_FORMAT);
        let ldr_a = tex("post ldr a", (iw, ih), LDR_FORMAT);
        let ldr_b = tex("post ldr b", (iw, ih), LDR_FORMAT);

        let bloom_base = (half(iw), half(ih));
        let bloom_levels = BLOOM_MAX_MIPS.min(gpu::mip_count(bloom_base.0, bloom_base.1)).max(1);
        let bloom = gpu.texture_2d("post bloom", bloom_base, BLOOM_FORMAT, bloom_levels, usage);
        let bloom_views: Vec<_> = (0..bloom_levels).map(|m| gpu::mip_view(&bloom, m, wgpu::TextureViewDimension::D2, "post bloom mip")).collect();

        let hdr = &t.hdr.view;
        let scr = &t.hdr_scratch.view;
        let depth = &t.depth.view;
        let dm = &p.dummy;
        let bg = |label: &str, src: &wgpu::TextureView, aux: &wgpu::TextureView, aux2: &wgpu::TextureView| p.bind(gpu, label, src, aux, depth, aux2);

        let bg_compute = pipeline::bind_group(
            gpu,
            "post compute",
            &p.cbgl,
            &[
                p.params.as_entire_binding(),
                wgpu::BindingResource::TextureView(hdr),
                p.hist.as_entire_binding(),
                p.state.as_entire_binding(),
                wgpu::BindingResource::TextureView(depth),
            ],
        );

        let vram = gpu::texture_bytes(ao_size.0, ao_size.1, 1, 1, 8) * 2
            + gpu::texture_bytes(dof_size.0, dof_size.1, 1, 1, 8) * 2
            + gpu::texture_bytes(iw, ih, 1, 1, 4) * 2
            + gpu::texture_bytes(bloom_base.0, bloom_base.1, 1, bloom_levels, 8)
            + 1024
            + 64;

        Self {
            key,
            ao_size,
            dof_size,
            bg_gtao: bg("post gtao", dm, dm, dm),
            bg_blur_h: bg("post ao blur h", &ao_a.view, dm, dm),
            bg_blur_v: bg("post ao blur v", &ao_b.view, dm, dm),
            bg_ao_apply: bg("post ao apply", &ao_a.view, dm, dm),
            bg_dof_prep: bg("post dof prep", hdr, dm, dm),
            bg_dof_gather: bg("post dof gather", &dof_a.view, dm, dm),
            bg_dof_comp: bg("post dof composite", hdr, &dof_b.view, dm),
            bg_mb: [bg("post mb hdr", hdr, dm, dm), bg("post mb scratch", scr, dm, dm)],
            bg_bloom_down0: [bg("post bloom down0 hdr", hdr, dm, dm), bg("post bloom down0 scratch", scr, dm, dm)],
            bg_bloom_down: (1..bloom_levels as usize).map(|m| bg("post bloom down", &bloom_views[m - 1], dm, dm)).collect(),
            bg_bloom_up: (0..bloom_levels.saturating_sub(1) as usize).map(|m| bg("post bloom up", &bloom_views[m + 1], dm, dm)).collect(),
            bg_tonemap: [
                bg("post tonemap hdr", hdr, &bloom_views[0], &ao_a.view),
                bg("post tonemap scratch", scr, &bloom_views[0], &ao_a.view),
            ],
            bg_fxaa: bg("post fxaa", &ldr_a.view, dm, dm),
            bg_final: [bg("post final a", &ldr_a.view, dm, dm), bg("post final b", &ldr_b.view, dm, dm)],
            bg_compute,
            vram,
            ao_a,
            ao_b,
            dof_a,
            dof_b,
            ldr_a,
            ldr_b,
            _bloom: bloom,
            bloom_views,
            bloom_levels,
        }
    }
}

/// Um pass de tela cheia (triângulo único) com groups 0/1 da view principal + group 2 do post.
fn fullscreen(
    enc: &mut wgpu::CommandEncoder,
    label: &str,
    target: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
    pipe: &wgpu::RenderPipeline,
    main: &View,
    bg: &wgpu::BindGroup,
) {
    let mut pass = pipeline::begin_color_pass(enc, label, target, load);
    pass.set_pipeline(pipe);
    main.bind(&mut pass);
    pass.set_bind_group(2, bg, &[]);
    pass.draw(0..3, 0..1);
}

const CLEAR: wgpu::LoadOp<wgpu::Color> = wgpu::LoadOp::Clear(wgpu::Color::BLACK);

pub struct Post {
    pipes: Option<Pipes>,
    res: Option<Res>,
    last_cam: Option<(Vec3, Vec3)>,
    last_time: f64,
    last_instant: Option<Instant>,
    /// FXAA em pass próprio (quando FXAA e CAS estão ligados juntos).
    fxaa_pass: bool,
    passes: u32,
    dispatches: u32,
}

impl Post {
    pub fn new() -> Self {
        Self { pipes: None, res: None, last_cam: None, last_time: 0.0, last_instant: None, fxaa_pass: false, passes: 0, dispatches: 0 }
    }

    /// Escreve os parâmetros do frame (um write_buffer pequeno; nada é recriado).
    fn update_params(&mut self, cx: &FrameCx) {
        let (Some(p), Some(r)) = (&self.pipes, &self.res) else { return };
        let s = &cx.settings.post;
        let t = cx.targets;
        let (iw, ih) = t.internal_size;
        let (ow, oh) = t.output_size;
        let main = cx.main_view();

        // corte de câmera (troca de shot, teleporte, tempo voltando): adapta exposição/foco na hora
        // e zera o motion blur deste frame
        let cam = main.camera_pos;
        let fwd = main.forward;
        let cut = match self.last_cam {
            None => true,
            Some((pc, pf)) => (cam - pc).length() > 25.0 || fwd.dot(pf) < 0.8,
        } || cx.time + 1e-9 < self.last_time;
        self.last_cam = Some((cam, fwd));
        self.last_time = cx.time;
        let now = Instant::now();
        let wall = self.last_instant.map(|i| now.duration_since(i).as_secs_f32()).unwrap_or(0.0);
        self.last_instant = Some(now);
        let dt = if cx.dt > 0.0 { cx.dt } else { wall }.clamp(0.0, 0.25);

        let samples = s.ssao_samples.clamp(4, 64);
        let slices = (samples / 8).max(1);
        let steps = (samples / (2 * slices)).max(1);
        let ao_scale = if r.key.ao_half { 2.0 } else { 1.0 };
        let dof_h = r.dof_size.1 as f32;
        let ev = 2f32.powf(s.exposure.clamp(-10.0, 10.0));
        let cas_on = s.sharpen > 0.001;
        self.fxaa_pass = s.fxaa && cas_on;
        let final_mode = if cas_on {
            2
        } else if s.fxaa {
            1
        } else {
            0
        };
        let bloom_levels = s.bloom_mips.clamp(1, r.bloom_levels);
        let p00 = main.proj.x_axis.x;
        let p11 = main.proj.y_axis.y;

        let params = PostParams {
            internal: size4(iw, ih),
            output: size4(ow, oh),
            ao_size: size4(r.ao_size.0, r.ao_size.1),
            dof_size: size4(r.dof_size.0, r.dof_size.1),
            proj: [1.0 / p00, 1.0 / p11, main.uniform.near, p11],
            ssao: [s.ssao_radius.max(0.05), s.ssao_intensity.max(0.0), slices as f32, steps as f32],
            ssao2: [ao_scale, 0.12 * ih as f32, 0.75, 0.0],
            // CoC (px) = abertura × 0,1·altura × (1/foco − 1/z): ~f/0.8 numa 35 mm com abertura 0,6
            dof: [
                s.focus_distance.max(0.1),
                s.aperture.max(0.0) * 0.1 * dof_h,
                0.022 * dof_h,
                s.dof_samples.clamp(8, 128) as f32,
            ],
            mb: [s.mb_samples.clamp(4, 32) as f32, s.mb_strength.max(0.0), 0.06, if cut { 1.0 } else { 0.0 }],
            bloom: [s.bloom_intensity.max(0.0) * 0.08, bloom_levels as f32, 1.0, if s.bloom { 1.0 } else { 0.0 }],
            expo: [MANUAL_EXPOSURE_BASE * ev, ev, s.exposure_speed.max(0.01), dt],
            expo2: [HIST_LOG_MIN, HIST_LOG_RANGE, EXPOSURE_KEY, if cut { 1.0 } else { 0.0 }],
            look: [s.chromatic_aberration.max(0.0), s.vignette.clamp(0.0, 1.0), s.film_grain.max(0.0), s.sharpen.clamp(0.0, 1.0)],
            flags: [s.tonemapper.code(), s.debug_view.code(), t.output_is_srgb as u32, final_mode],
            flags2: [cx.frame as u32, s.auto_exposure as u32, (s.dof && s.auto_focus) as u32, s.ssao as u32],
        };
        cx.gpu.write(&p.params, &params);
    }
}

impl Default for Post {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Post {
    fn name(&self) -> &'static str {
        "post"
    }

    fn prepare(&mut self, cx: &mut PrepareCx) {
        let gpu = cx.gpu;
        if self.pipes.is_none() {
            self.pipes = Some(Pipes::new(gpu, cx.shared, cx.targets.output_format));
        }
        let p = self.pipes.as_mut().unwrap();
        if p.final_format != cx.targets.output_format {
            p.rebuild_final(gpu, cx.targets.output_format);
        }
        let s = &cx.settings.post;
        let key = ResKey { generation: cx.targets.generation, ao_half: s.ssao_half_res, dof_half: s.dof_half_res };
        if self.res.as_ref().map(|r| r.key) != Some(key) {
            self.res = Some(Res::new(gpu, p, cx.targets, key));
        }
    }

    fn update_globals(&mut self, cx: &GlobalsCx, g: &mut Globals) {
        let s = &cx.settings.post;
        let ev = 2f32.powf(s.exposure.clamp(-10.0, 10.0));
        // a exposição automática vive só na GPU; aqui vai a manual (referência para quem quiser)
        g.exposure = MANUAL_EXPOSURE_BASE * ev;
        g.user[3] = glam::Vec4::new(if s.auto_exposure { 1.0 } else { 0.0 }, s.exposure, s.focus_distance, 0.0);
    }

    fn compute(&mut self, cx: &FrameCx, _enc: &mut wgpu::CommandEncoder) {
        // primeiro hook do frame: zera contadores e escreve os parâmetros (vale para o frame todo)
        self.passes = 0;
        self.dispatches = 0;
        self.update_params(cx);
    }

    fn after_opaque(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        if !cx.settings.post.ssao {
            return;
        }
        let (Some(p), Some(r)) = (&self.pipes, &self.res) else { return };
        let main = cx.main_view();
        let sc = cx.profiler.begin(enc, "post:ssao");
        fullscreen(enc, "post gtao", &r.ao_a.view, CLEAR, &p.gtao, main, &r.bg_gtao);
        fullscreen(enc, "post ao blur h", &r.ao_b.view, CLEAR, &p.ao_blur_h, main, &r.bg_blur_h);
        fullscreen(enc, "post ao blur v", &r.ao_a.view, CLEAR, &p.ao_blur_v, main, &r.bg_blur_v);
        fullscreen(enc, "post ao apply", &cx.targets.hdr.view, wgpu::LoadOp::Load, &p.ao_apply, main, &r.bg_ao_apply);
        cx.profiler.end(enc, sc);
        self.passes += 4;
    }

    fn post(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        let (Some(p), Some(r)) = (&self.pipes, &self.res) else { return };
        let s = &cx.settings.post;
        let t = cx.targets;
        let main = cx.main_view();
        let prof = cx.profiler;
        let (iw, ih) = t.internal_size;
        let mut passes = 0u32;
        let mut dispatches = 0u32;

        // 1. medições em compute (auto-foco antes do DOF; histograma do HDR já com a atmosfera)
        let need_focus = s.dof && s.auto_focus;
        if s.auto_exposure || need_focus {
            let sc = prof.begin(enc, "post:exposure");
            {
                let mut cp = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("post measure"), timestamp_writes: None });
                main.bind_compute(&mut cp);
                cp.set_bind_group(2, &r.bg_compute, &[]);
                if need_focus {
                    cp.set_pipeline(&p.cs_focus);
                    cp.dispatch_workgroups(1, 1, 1);
                    dispatches += 1;
                }
                if s.auto_exposure {
                    cp.set_pipeline(&p.cs_histogram);
                    cp.dispatch_workgroups(iw.div_ceil(16), ih.div_ceil(16), 1);
                    cp.set_pipeline(&p.cs_exposure);
                    cp.dispatch_workgroups(1, 1, 1);
                    dispatches += 2;
                }
            }
            enc.copy_buffer_to_buffer(&p.state, 0, &p.state_ubo, 0, std::mem::size_of::<PostState>() as u64);
            prof.end(enc, sc);
        }

        // ping-pong do HDR: false = dado atual em hdr, true = em hdr_scratch
        let mut in_scratch = false;
        let hdr_of = |scratch: bool| if scratch { &t.hdr_scratch.view } else { &t.hdr.view };

        // 2. profundidade de campo (hdr → scratch)
        if s.dof {
            let sc = prof.begin(enc, "post:dof");
            fullscreen(enc, "post dof prep", &r.dof_a.view, CLEAR, &p.dof_prep, main, &r.bg_dof_prep);
            if r.key.dof_half {
                fullscreen(enc, "post dof gather", &r.dof_b.view, CLEAR, &p.dof_gather_half, main, &r.bg_dof_gather);
                fullscreen(enc, "post dof composite", &t.hdr_scratch.view, CLEAR, &p.dof_composite, main, &r.bg_dof_comp);
                passes += 3;
            } else {
                fullscreen(enc, "post dof gather", &t.hdr_scratch.view, CLEAR, &p.dof_gather_full, main, &r.bg_dof_gather);
                passes += 2;
            }
            prof.end(enc, sc);
            in_scratch = true;
        }

        // 3. motion blur de câmera
        if s.motion_blur {
            let sc = prof.begin(enc, "post:motion_blur");
            fullscreen(enc, "post motion blur", hdr_of(!in_scratch), CLEAR, &p.motion_blur, main, &r.bg_mb[in_scratch as usize]);
            prof.end(enc, sc);
            in_scratch = !in_scratch;
            passes += 1;
        }
        let cur = in_scratch as usize;

        // 4. bloom: down 13-tap até o menor nível, depois tent somando de volta
        if s.bloom {
            let levels = s.bloom_mips.clamp(1, r.bloom_levels) as usize;
            let sc = prof.begin(enc, "post:bloom");
            fullscreen(enc, "post bloom down", &r.bloom_views[0], CLEAR, &p.bloom_down_karis, main, &r.bg_bloom_down0[cur]);
            for m in 1..levels {
                fullscreen(enc, "post bloom down", &r.bloom_views[m], CLEAR, &p.bloom_down, main, &r.bg_bloom_down[m - 1]);
            }
            for m in (0..levels.saturating_sub(1)).rev() {
                fullscreen(enc, "post bloom up", &r.bloom_views[m], wgpu::LoadOp::Load, &p.bloom_up, main, &r.bg_bloom_up[m]);
            }
            prof.end(enc, sc);
            passes += (levels * 2 - 1) as u32;
        }

        // 5. tonemap (+ CA, exposição, vinheta) → LDR interno
        let sc = prof.begin(enc, "post:tonemap");
        fullscreen(enc, "post tonemap", &r.ldr_a.view, CLEAR, &p.tonemap, main, &r.bg_tonemap[cur]);
        prof.end(enc, sc);
        passes += 1;

        // 6. FXAA (pass próprio só quando o CAS também está ligado) e saída final
        let mut src = 0;
        if self.fxaa_pass {
            let sc = prof.begin(enc, "post:fxaa");
            fullscreen(enc, "post fxaa", &r.ldr_b.view, CLEAR, &p.fxaa, main, &r.bg_fxaa);
            prof.end(enc, sc);
            src = 1;
            passes += 1;
        }
        let sc = prof.begin(enc, "post:final");
        fullscreen(enc, "post final", cx.output, CLEAR, &p.final_pass, main, &r.bg_final[src]);
        prof.end(enc, sc);
        passes += 1;

        self.passes += passes;
        self.dispatches += dispatches;
    }

    fn stats(&self) -> ModuleStats {
        ModuleStats {
            triangles: self.passes as u64,
            draw_calls: self.passes,
            dispatches: self.dispatches,
            vram_bytes: self.res.as_ref().map(|r| r.vram).unwrap_or(0),
            ..Default::default()
        }
    }
}
