//! Trait `Module`, contextos de frame/prepare e registro dos módulos em ordem fixa.

pub mod atmosphere;
pub mod materials;
pub mod mirror;
pub mod post;
pub mod terrain;
pub mod vegetation;
pub mod water;
pub mod waterfall;

use crate::camera::Camera;
use crate::gpu::Gpu;
use crate::pipeline::MipGen;
use crate::profiler::{GpuTimings, Profiler};
use crate::settings::Settings;
use crate::shared::SharedResources;
use crate::targets::Targets;
use crate::view::{Globals, View, ViewKind};
use crate::world::World;

/// Estatísticas que cada módulo reporta (somadas pela fundação para o HUD).
#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct ModuleStats {
    /// Triângulos desenhados por frame (todas as views).
    pub triangles: u64,
    pub instances: u64,
    pub particles: u64,
    pub draw_calls: u32,
    pub dispatches: u32,
    /// VRAM alocada pelo módulo (bytes, aproximado).
    pub vram_bytes: u64,
}

impl std::ops::AddAssign for ModuleStats {
    fn add_assign(&mut self, o: Self) {
        self.triangles += o.triangles;
        self.instances += o.instances;
        self.particles += o.particles;
        self.draw_calls += o.draw_calls;
        self.dispatches += o.dispatches;
        self.vram_bytes += o.vram_bytes;
    }
}

/// Todas as views do frame. Só as ativas neste frame estão preenchidas.
pub struct Views {
    pub main: View,
    pub water_refl: Option<View>,
    pub mirror_refl: Option<View>,
    /// 6 faces quando o cubemap foi atualizado neste frame.
    pub cube: Vec<View>,
    /// Uma por cascata ativa.
    pub shadow: Vec<View>,
}

impl Views {
    pub fn get(&self, kind: ViewKind) -> Option<&View> {
        match kind {
            ViewKind::Main => Some(&self.main),
            ViewKind::WaterReflection => self.water_refl.as_ref(),
            ViewKind::MirrorReflection => self.mirror_refl.as_ref(),
            ViewKind::CubeFace(i) => self.cube.get(i as usize),
            ViewKind::Shadow(i) => self.shadow.get(i as usize),
        }
    }
}

/// Contexto de frame (somente leitura) entregue a compute/draw/post.
pub struct FrameCx<'a> {
    pub gpu: &'a Gpu,
    pub settings: &'a Settings,
    /// Globals deste frame (o que foi enviado para a GPU).
    pub globals: &'a Globals,
    /// Tempo da animação (s), dt da animação (s) e índice do frame.
    pub time: f64,
    pub dt: f32,
    pub frame: u64,
    pub shared: &'a SharedResources,
    pub targets: &'a Targets,
    /// Para escopos internos ("modulo:detalhe"). Métodos recebem &self.
    pub profiler: &'a Profiler,
    /// Último resultado do profiler (alguns frames atrás), útil para auto-calibração.
    pub timings: &'a GpuTimings,
    pub world: &'a World,
    pub views: &'a Views,
    pub camera: &'a Camera,
    pub mipgen: &'a MipGen,
    /// Alvo final LDR deste frame (swapchain ou textura headless), formato `targets.output_format`.
    pub output: &'a wgpu::TextureView,
}

impl FrameCx<'_> {
    pub fn main_view(&self) -> &View {
        &self.views.main
    }
    pub fn sun_dir(&self) -> glam::Vec3 {
        self.globals.sun_dir.truncate()
    }
    /// Este view deve desenhar coisas "caras" (grama, partículas)? Segue reflections_detail.
    pub fn view_wants_detail(&self, view: &View) -> bool {
        use crate::settings::ReflectionDetail as D;
        match view.kind {
            ViewKind::Main => true,
            ViewKind::Shadow(_) => true,
            _ => self.settings.render.reflections_detail == D::Maximo,
        }
    }
    /// Este view deve desenhar objetos além de terreno + céu? (reflections_detail >= Alto)
    pub fn view_wants_objects(&self, view: &View) -> bool {
        use crate::settings::ReflectionDetail as D;
        match view.kind {
            ViewKind::Main | ViewKind::Shadow(_) => true,
            _ => self.settings.render.reflections_detail != D::Baixo,
        }
    }
}

/// Contexto de prepare (mutável): recriar recursos, instalar coisas em SharedResources.
pub struct PrepareCx<'a> {
    pub gpu: &'a Gpu,
    pub settings: &'a Settings,
    pub shared: &'a mut SharedResources,
    pub targets: &'a Targets,
    pub world: &'a mut World,
    pub mipgen: &'a MipGen,
    pub profiler: &'a Profiler,
    pub timings: &'a GpuTimings,
    /// Os alvos foram recriados desde o último prepare (resize/escala/resolução).
    pub targets_changed: bool,
    pub frame: u64,
    pub time: f64,
    /// Primeira chamada (startup).
    pub first: bool,
}

/// Contexto para ajustar os Globals antes do upload.
pub struct GlobalsCx<'a> {
    pub settings: &'a Settings,
    pub world: &'a World,
    pub time: f64,
    pub frame: u64,
}

/// Um subsistema da cena. A fundação chama os hooks na ordem do grafo de frame (§4).
/// Todos os hooks de desenho recebem o pass já aberto com o alvo certo; o módulo liga o
/// próprio pipeline, chama `view.bind(pass)` (groups 0/1) e os próprios groups 2+.
pub trait Module {
    /// Nome curto ("terrain", "water", ...). Usado nos labels do profiler.
    fn name(&self) -> &'static str;

    /// Todo frame antes de tudo. Recrie recursos/pipelines só quando settings/alvos mudarem.
    fn prepare(&mut self, cx: &mut PrepareCx) {
        let _ = cx;
    }

    /// Ajusta os Globals (névoa, exposição, vento, slots `user[]`) antes do upload.
    fn update_globals(&mut self, cx: &GlobalsCx, g: &mut Globals) {
        let _ = (cx, g);
    }

    /// Compute do frame (FFT, simulação, geração de instâncias, burner...).
    fn compute(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        let _ = (cx, enc);
    }

    /// Depth-only no layer da cascata (Z normal, LessEqual). Pipeline de `ShadowPipeline`.
    fn draw_shadow(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let _ = (cx, pass, view);
    }

    /// Geometria opaca (Main, reflexos, faces do cubo). Pipeline de `GeometryPipeline`.
    fn draw_opaque(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let _ = (cx, pass, view);
    }

    /// Céu (depois do opaco, depth 0 = far com GreaterEqual sem escrever).
    fn draw_sky(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let _ = (cx, pass, view);
    }

    /// Depois do opaco principal, antes das cópias (SSAO aplica no HDR).
    fn after_opaque(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        let _ = (cx, enc);
    }

    /// Transparentes (Main e, se o módulo quiser, reflexos): depth test sem write.
    fn draw_transparent(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let _ = (cx, pass, view);
    }

    /// Pós-processamento (atmosphere compõe no HDR; post escreve em `cx.output`).
    fn post(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        let _ = (cx, enc);
    }

    fn stats(&self) -> ModuleStats {
        ModuleStats::default()
    }
}

/// Cria os módulos na ordem fixa de registro.
/// compute: water, waterfall, vegetation, compute(stress). post: atmosphere, post.
pub fn create_modules() -> Vec<Box<dyn Module>> {
    vec![
        Box::new(terrain::Terrain::new()),
        Box::new(water::Water::new()),
        Box::new(waterfall::Waterfall::new()),
        Box::new(vegetation::Vegetation::new()),
        Box::new(mirror::Mirror::new()),
        Box::new(atmosphere::Atmosphere::new()),
        Box::new(crate::stress::Stress::new()),
        Box::new(post::Post::new()),
    ]
}
