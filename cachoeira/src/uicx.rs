//! Interface fundação ↔ UI (dono: fundação). A UI (`ui/mod.rs`) recebe `UiCx` e devolve ações.
//! Também tem o pintor de egui sobre o output (usado pela janela e pelo headless `--ui`).

use crate::bench::{BenchConfig, BenchController};
use crate::camera::Camera;
use crate::gpu::{AdapterSummary, GpuCaps};
use crate::modules::ModuleStats;
use crate::profiler::GpuTimings;
use crate::sensors::SensorSnapshot;
use crate::settings::{Preset, Settings};
use crate::stats::Stats;

/// Ações que a UI pede ao app (executadas depois do frame da UI).
#[derive(Clone, Debug)]
pub enum UiAction {
    Screenshot,
    ToggleFullscreen,
    ToggleUi,
    Quit,
    ApplyPreset(Preset),
    StartBenchmark(BenchConfig),
    StartStress,
    StopBench,
    /// Índice em camera::SHOT_NAMES.
    GoToShot(usize),
    CycleCamera,
}

/// Informações do frame para a UI.
#[derive(Clone, Debug, Default)]
pub struct FrameInfoUi {
    pub frame: u64,
    pub output_size: (u32, u32),
    pub internal_size: (u32, u32),
    pub present_mode: String,
    /// FPS suavizado e frametime (ms) de CPU.
    pub fps: f32,
    pub frame_ms: f32,
    /// Tempo de CPU gasto codificando o frame (ms).
    pub cpu_encode_ms: f32,
    /// Erros de validação do wgpu até agora.
    pub validation_errors: u64,
    pub water_refl: bool,
    pub mirror_refl: bool,
    pub cube_updated: bool,
    pub shadow_cascades: u32,
    pub time: f64,
    pub headless: bool,
}

/// Estado da proteção térmica (aplicada pelo app).
#[derive(Clone, Debug, Default)]
pub struct SafetyState {
    /// Limite atingido: preset Baixo aplicado, burner/ballast desligados.
    pub throttled: bool,
    /// +5 °C acima do limite: render pausado.
    pub render_paused: bool,
    pub power_warning: bool,
    pub message: Option<String>,
}

pub struct UiCx<'a> {
    pub settings: &'a mut Settings,
    pub stats: &'a Stats,
    pub sensors: &'a SensorSnapshot,
    pub timings: &'a GpuTimings,
    pub timestamps_supported: bool,
    pub adapter: &'a AdapterSummary,
    pub caps: GpuCaps,
    pub module_stats: &'a ModuleStats,
    pub per_module_stats: &'a [(&'static str, ModuleStats)],
    pub bench: &'a mut BenchController,
    pub actions: &'a mut Vec<UiAction>,
    pub info: &'a FrameInfoUi,
    pub camera: &'a Camera,
    pub safety: &'a SafetyState,
    /// Estado persistente da própria UI (definido em ui/mod.rs).
    pub state: &'a mut crate::ui::UiState,
    /// MB alocados pelo ballast (o pedido pode não caber).
    pub ballast_allocated_mb: u32,
}

/// Renderer de egui sobre uma textura (swapchain ou headless).
pub struct EguiPainter {
    pub renderer: egui_wgpu::Renderer,
}

impl EguiPainter {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        Self { renderer: egui_wgpu::Renderer::new(device, format, egui_wgpu::RendererOptions::default()) }
    }

    /// Tessela e desenha `output` por cima de `target` (LoadOp::Load). Devolve command buffers extras.
    pub fn paint(
        &mut self,
        ctx: &egui::Context,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        enc: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        size: (u32, u32),
        output: egui::FullOutput,
    ) -> Vec<wgpu::CommandBuffer> {
        let ppp = output.pixels_per_point;
        let jobs = ctx.tessellate(output.shapes, ppp);
        let screen = egui_wgpu::ScreenDescriptor { size_in_pixels: [size.0, size.1], pixels_per_point: ppp };
        for (id, deltas) in &output.textures_delta.set {
            for delta in deltas.iter() {
                self.renderer.update_texture(device, queue, *id, delta);
            }
        }
        let cmds = self.renderer.update_buffers(device, queue, enc, &jobs, &screen);
        {
            let pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut pass = pass.forget_lifetime();
            self.renderer.render(&mut pass, &jobs, &screen);
        }
        for id in &output.textures_delta.free {
            self.renderer.free_texture(id);
        }
        cmds
    }
}
