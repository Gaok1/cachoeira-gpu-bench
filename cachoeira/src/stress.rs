//! Módulo "compute" (fundação): burner de FMA calibrado + VRAM ballast.
//!
//! Burner: `burner_load` 100 % ≈ `BURN_MS_AT_FULL` ms de FMA puro por frame, dividido em dispatches
//! de ~`TARGET_DISPATCH_MS` (nunca passa de ~8 ms cada, evita TDR). As iterações por dispatch são
//! recalibradas com o tempo medido pelo profiler (escopo "compute:burner").
//! Ballast: aloca `vram_ballast_mb` em blocos de até 1 GiB e varre tudo (lê+escreve) `ballast_passes`
//! vezes por frame.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::gpu::Gpu;
use crate::modules::{FrameCx, Module, ModuleStats, PrepareCx};
use crate::pipeline::{self, bind_group, bind_group_layout, entry};
use crate::settings::{Load, Preset, checkbox, slider_f32, slider_u32};
use crate::shader;

pub const BURN_MS_AT_FULL: f32 = 50.0;
pub const TARGET_DISPATCH_MS: f32 = 4.0;
const BURNER_GROUPS_X: u32 = 4096;
const MAX_ITER: u32 = 200_000;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct StressSettings {
    pub burner_enabled: bool,
    /// 0–100 %.
    pub burner_load: f32,
    pub vram_ballast_mb: u32,
    pub ballast_passes: u32,
}

impl Default for StressSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl StressSettings {
    pub fn preset(p: Preset) -> Self {
        match p {
            Preset::Insano => Self { burner_enabled: true, burner_load: 35.0, vram_ballast_mb: 3072, ballast_passes: 1 },
            _ => Self { burner_enabled: false, burner_load: 25.0, vram_ballast_mb: 0, ballast_passes: 1 },
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        checkbox(ui, "Burner de FMA", &mut self.burner_enabled, "Dispatches de compute com FMA puro (sem memória).", Some(Load::Alu));
        ui.add_enabled_ui(self.burner_enabled, |ui| {
            slider_f32(ui, "Carga do burner (%)", &mut self.burner_load, 0.0..=100.0,
                &format!("100 % ≈ {BURN_MS_AT_FULL:.0} ms de FMA por frame, em dispatches de ~{TARGET_DISPATCH_MS:.0} ms."), Some(Load::Compute));
        });
        ui.add(egui::Slider::new(&mut self.vram_ballast_mb, 0..=12000).step_by(256.0).text("VRAM ballast (MB)"))
            .on_hover_text("Aloca essa memória e varre tudo por compute a cada frame.\nEstressa: banda de VRAM");
        slider_u32(ui, "Varreduras do ballast", &mut self.ballast_passes, 1..=8, "Quantas vezes por frame o ballast é lido e escrito.", Some(Load::Vram));
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    iterations: u32,
    seed: u32,
    elements: u32,
    pass_index: u32,
}

struct Chunk {
    _buffer: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    elements: u32,
}

pub struct Stress {
    bgl: Option<wgpu::BindGroupLayout>,
    burner: Option<wgpu::ComputePipeline>,
    ballast: Option<wgpu::ComputePipeline>,
    burner_params: Option<wgpu::Buffer>,
    burner_bg: Option<wgpu::BindGroup>,
    chunks: Vec<Chunk>,
    allocated_mb: u32,
    alloc_error: Option<String>,
    requested_mb: Option<u32>,
    iterations: u32,
    dispatches: u32,
    history: VecDeque<(u64, f32)>,
    calibrated_frame: u64,
    stats: ModuleStats,
}

impl Default for Stress {
    fn default() -> Self {
        Self::new()
    }
}

impl Stress {
    pub fn new() -> Self {
        Self {
            bgl: None,
            burner: None,
            ballast: None,
            burner_params: None,
            burner_bg: None,
            chunks: Vec::new(),
            allocated_mb: 0,
            alloc_error: None,
            requested_mb: None,
            iterations: 256,
            dispatches: 0,
            history: VecDeque::new(),
            calibrated_frame: u64::MAX,
            stats: ModuleStats::default(),
        }
    }

    /// MB realmente alocados pelo ballast.
    pub fn allocated_mb(&self) -> u32 {
        self.allocated_mb
    }

    pub fn alloc_error(&self) -> Option<&str> {
        self.alloc_error.as_deref()
    }

    fn allocate(&mut self, gpu: &Gpu, mb: u32) {
        self.chunks.clear();
        self.allocated_mb = 0;
        self.alloc_error = None;
        if mb == 0 {
            return;
        }
        let bgl = self.bgl.as_ref().unwrap();
        let chunk_max = gpu.max_storage_chunk() & !0xffff;
        let mut remaining = mb as u64 * 1024 * 1024;
        let mut i = 0;
        while remaining > 0 {
            let size = remaining.min(chunk_max);
            let (buf, err) = gpu.oom_scope(|| {
                gpu.buffer(&format!("ballast {i}"), size, wgpu::BufferUsages::STORAGE)
            });
            if let Some(e) = err {
                log::warn!("ballast: parou em {} MB ({e})", self.allocated_mb);
                self.alloc_error = Some(e);
                break;
            }
            let elements = (size / 16) as u32;
            let params = gpu.uniform_buffer("ballast params", &Params { iterations: 0, seed: 0, elements, pass_index: 0 });
            let bg = bind_group(gpu, "ballast", bgl, &[params.as_entire_binding(), buf.as_entire_binding()]);
            // o uniform fica vivo pelo bind group
            self.chunks.push(Chunk { _buffer: buf, bind_group: bg, elements });
            self.allocated_mb += (size / (1024 * 1024)) as u32;
            remaining -= size;
            i += 1;
        }
    }
}

impl Module for Stress {
    fn name(&self) -> &'static str {
        "compute"
    }

    fn prepare(&mut self, cx: &mut PrepareCx) {
        let gpu = cx.gpu;
        if self.burner.is_none() {
            let sm = shader::create(gpu, "stress", include_str!("../shaders/stress.wgsl"));
            let bgl = bind_group_layout(gpu, "stress", &[entry::uniform(0), entry::storage(1, false)]);
            let layout = pipeline::layout(gpu, "stress", &[None, None, Some(&bgl)]);
            self.burner = Some(pipeline::compute_pipeline(gpu, "stress burner", &sm, "burner", &layout));
            self.ballast = Some(pipeline::compute_pipeline(gpu, "stress ballast", &sm, "ballast", &layout));
            let params = gpu.uniform_buffer("burner params", &Params { iterations: self.iterations, seed: 1, elements: 0, pass_index: 0 });
            let sink = gpu.buffer("burner sink", 1 << 20, wgpu::BufferUsages::STORAGE);
            self.burner_bg = Some(bind_group(gpu, "burner", &bgl, &[params.as_entire_binding(), sink.as_entire_binding()]));
            self.burner_params = Some(params);
            self.bgl = Some(bgl);
        }
        // realoca só quando o valor pedido muda (se faltar memória, fica com o que coube)
        let want = cx.settings.stress.vram_ballast_mb.min(15000);
        if self.requested_mb != Some(want) {
            self.requested_mb = Some(want);
            self.allocate(gpu, want);
        }

        // calibração do burner pelo tempo medido (alguns frames atrás)
        if cx.timings.frame != self.calibrated_frame
            && let Some(ms) = cx.timings.get("compute:burner")
            && let Some(&(_, n)) = self.history.iter().find(|(f, _)| *f == cx.timings.frame)
            && n > 0.0
            && ms > 0.01
        {
            self.calibrated_frame = cx.timings.frame;
            let per = ms / n;
            let ratio = (TARGET_DISPATCH_MS / per).clamp(0.5, 2.0);
            self.iterations = ((self.iterations as f32 * ratio) as u32).clamp(16, MAX_ITER);
        }
        while self.history.len() > 16 {
            self.history.pop_front();
        }
    }

    fn compute(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        let s = &cx.settings.stress;
        self.dispatches = 0;
        if s.burner_enabled && s.burner_load > 0.0 {
            let target_ms = s.burner_load.clamp(0.0, 100.0) / 100.0 * BURN_MS_AT_FULL;
            let n = ((target_ms / TARGET_DISPATCH_MS).ceil() as u32).clamp(1, 64);
            let params = Params { iterations: self.iterations, seed: cx.frame as u32, elements: 0, pass_index: 0 };
            cx.gpu.write(self.burner_params.as_ref().unwrap(), &params);
            // a última fração do alvo usa menos grupos
            let frac = (target_ms - (n - 1) as f32 * TARGET_DISPATCH_MS) / TARGET_DISPATCH_MS;
            for k in 0..n {
                let groups = if k + 1 == n { ((BURNER_GROUPS_X as f32 * frac.clamp(0.05, 1.0)) as u32).max(1) } else { BURNER_GROUPS_X };
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("burner"),
                    timestamp_writes: cx.profiler.compute_pass_writes("compute:burner"),
                });
                pass.set_pipeline(self.burner.as_ref().unwrap());
                pass.set_bind_group(2, self.burner_bg.as_ref().unwrap(), &[]);
                pass.dispatch_workgroups(groups, 1, 1);
            }
            self.dispatches += n;
            self.history.push_back((cx.frame, (n - 1) as f32 + frac.clamp(0.05, 1.0)));
        }
        if !self.chunks.is_empty() {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("ballast"),
                timestamp_writes: cx.profiler.compute_pass_writes("compute:ballast"),
            });
            pass.set_pipeline(self.ballast.as_ref().unwrap());
            for _ in 0..s.ballast_passes.clamp(1, 16) {
                for c in &self.chunks {
                    let total = c.elements.div_ceil(256);
                    let x = total.min(65535);
                    let y = total.div_ceil(x);
                    pass.set_bind_group(2, &c.bind_group, &[]);
                    pass.dispatch_workgroups(x, y, 1);
                    self.dispatches += 1;
                }
            }
        }
        self.stats = ModuleStats {
            dispatches: self.dispatches,
            vram_bytes: self.allocated_mb as u64 * 1024 * 1024 + (1 << 20),
            ..Default::default()
        };
    }

    fn stats(&self) -> ModuleStats {
        self.stats
    }
}
