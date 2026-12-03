//! Modo headless: render offscreen, shots nomeados, screenshots PNG, medição, `--bench`,
//! relatório (stdout + JSON) e código de saída 2 se houve erro de validação/compilação.

use std::collections::VecDeque;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use serde::Serialize;

use crate::Cli;
use crate::bench::{BenchConfig, BenchController, BenchEvent, BenchMode, BenchResult};
use crate::camera::{self, Camera};
use crate::gpu::{self, AdapterSummary, Gpu, GpuOptions, HEADLESS_OUTPUT_FORMAT};
use crate::modules::ModuleStats;
use crate::profiler::GpuTimings;
use crate::renderer::Renderer;
use crate::sensors::{SensorSnapshot, Sensors};
use crate::settings::Settings;
use crate::stats::{Stats, summarize};
use crate::uicx::{EguiPainter, FrameInfoUi, SafetyState, UiCx};

/// Passo de tempo fixo da animação (screenshots determinísticos).
pub const FIXED_DT: f32 = 1.0 / 60.0;
/// Frames renderizados em cada shot antes da captura (cubemap, céu, profiler assentam).
const SHOT_SETTLE_FRAMES: u32 = 6;

#[derive(Default, Serialize)]
pub struct Report {
    pub adapter: AdapterSummary,
    pub resolution: [u32; 2],
    pub internal_resolution: [u32; 2],
    pub preset: String,
    pub frames: usize,
    pub avg_fps: f32,
    pub low1_fps: f32,
    pub cpu_frame_ms: f32,
    pub cpu_encode_ms: f32,
    pub gpu_frame_ms: f32,
    pub gpu_modules_ms: Vec<(String, f32)>,
    pub gpu_stages_ms: Vec<(String, f32)>,
    pub gpu_details_ms: Vec<(String, f32)>,
    pub module_stats: Vec<(String, ModuleStats)>,
    pub total_stats: ModuleStats,
    pub vram_used_mb: Option<f32>,
    pub vram_total_mb: Option<f32>,
    pub sensors: SensorSnapshot,
    pub validation_errors: u64,
    pub oom_errors: u64,
    pub screenshots: Vec<String>,
    pub bench: Option<BenchResult>,
}

/// Média de vários GpuTimings (labels somados por frame, médias entre frames).
#[derive(Default)]
struct TimingAcc {
    n: u32,
    last_frame: u64,
    total: f32,
    modules: Vec<(String, f32)>,
    stages: Vec<(String, f32)>,
    details: Vec<(String, f32)>,
}

impl TimingAcc {
    fn push(&mut self, t: &GpuTimings) {
        if !t.valid || (self.n > 0 && t.frame == self.last_frame) {
            return;
        }
        self.last_frame = t.frame;
        self.n += 1;
        self.total += t.total_ms;
        let add = |dst: &mut Vec<(String, f32)>, src: &Vec<(String, f32)>| {
            for (k, v) in src {
                match dst.iter_mut().find(|(n, _)| n == k) {
                    Some((_, a)) => *a += v,
                    None => dst.push((k.clone(), *v)),
                }
            }
        };
        add(&mut self.modules, &t.modules);
        add(&mut self.stages, &t.stages);
        add(&mut self.details, &t.details);
    }
    fn avg(&self, v: &[(String, f32)]) -> Vec<(String, f32)> {
        let n = self.n.max(1) as f32;
        let mut out: Vec<(String, f32)> = v.iter().map(|(k, s)| (k.clone(), s / n)).collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }
}

struct Headless {
    gpu: Gpu,
    renderer: Renderer,
    settings: Settings,
    camera: Camera,
    time: f64,
    in_flight: VecDeque<wgpu::SubmissionIndex>,
    ui: Option<(egui::Context, EguiPainter, crate::ui::UiState)>,
    stats: Stats,
    sensors: Sensors,
    bench: BenchController,
    actions: Vec<crate::uicx::UiAction>,
    last_cpu_encode: f32,
}

impl Headless {
    /// Renderiza um frame (tempo da animação = self.time) e submete. Mantém no máx. 2 frames em voo.
    fn frame(&mut self, dt: f32) {
        let mut enc = self.renderer.encode(&self.gpu, &self.settings, &self.camera, self.time, dt, None);
        self.last_cpu_encode = self.renderer.last_frame.cpu_encode_ms;
        let mut extra = Vec::new();
        if let Some((ctx, painter, state)) = &mut self.ui {
            let size = self.renderer.targets.output_size;
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(egui::Pos2::ZERO, egui::vec2(size.0 as f32, size.1 as f32))),
                ..Default::default()
            };
            let (total, per) = self.renderer.module_stats();
            let timings = self.renderer.timings().clone();
            let sensors = self.sensors.latest();
            let info = FrameInfoUi {
                frame: self.renderer.frame,
                output_size: size,
                internal_size: self.renderer.targets.internal_size,
                present_mode: "headless".into(),
                fps: self.stats.fps.last().unwrap_or(0.0) as f32,
                frame_ms: self.stats.frame_ms.last().unwrap_or(0.0) as f32,
                cpu_encode_ms: self.last_cpu_encode,
                validation_errors: gpu::error_count(),
                time: self.time,
                headless: true,
                ..Default::default()
            };
            let safety = SafetyState::default();
            let mut cx = UiCx {
                settings: &mut self.settings,
                stats: &self.stats,
                sensors: &sensors,
                timings: &timings,
                timestamps_supported: self.renderer.profiler.supported(),
                adapter: &self.gpu.summary,
                caps: self.gpu.caps,
                module_stats: &total,
                per_module_stats: &per,
                bench: &mut self.bench,
                actions: &mut self.actions,
                info: &info,
                camera: &self.camera,
                safety: &safety,
                state,
                ballast_allocated_mb: 0,
            };
            let out = ctx.run_pass(raw, |ctx| crate::ui::draw(ctx, &mut cx));
            let view = self.renderer.targets.headless_view().clone();
            extra = painter.paint(ctx, &self.gpu.device, &self.gpu.queue, &mut enc, &view, size, out);
            self.actions.clear();
        }
        let idx = self.renderer.finish(&self.gpu, enc, extra);
        self.in_flight.push_back(idx);
        while self.in_flight.len() > 2 {
            let i = self.in_flight.pop_front().unwrap();
            let _ = self.gpu.device.poll(wgpu::PollType::Wait { submission_index: Some(i), timeout: None });
        }
    }

    fn sync(&mut self) {
        self.in_flight.clear();
        self.gpu.wait_idle();
    }

    fn save_png(&mut self, path: &Path) -> Result<()> {
        self.sync();
        let tex = self.renderer.targets.headless_output.as_ref().context("sem saída headless")?.texture.clone();
        let data = self.gpu.read_texture_blocking(&tex, 4);
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).ok();
        }
        write_png(path, tex.width(), tex.height(), &data)?;
        log::info!("screenshot: {}", path.display());
        Ok(())
    }
}

pub fn write_png(path: &Path, w: u32, h: u32, rgba: &[u8]) -> Result<()> {
    let f = std::fs::File::create(path).with_context(|| format!("criar {}", path.display()))?;
    let mut enc = png::Encoder::new(std::io::BufWriter::new(f), w, h);
    enc.set_color(png::ColorType::Rgba);
    enc.set_depth(png::BitDepth::Eight);
    let mut wr = enc.write_header()?;
    wr.write_image_data(rgba)?;
    Ok(())
}

fn shot_path(target: &Path, shot: &str, many: bool) -> PathBuf {
    let is_png = target.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"));
    if !many && is_png {
        target.to_path_buf()
    } else {
        target.join(format!("{}.png", shot.replace('@', "_")))
    }
}

pub fn run(cli: &Cli, settings: Settings) -> Result<i32> {
    let opts = GpuOptions { backend: cli.backend_choice(), adapter: cli.adapter.clone() };
    let instance = Gpu::create_instance(&opts, None);
    let gpu = Gpu::new(instance, &opts, None)?;
    let size = (cli.width.unwrap_or(1920).max(16), cli.height.unwrap_or(1080).max(16));
    let start = Instant::now();
    let mut renderer = Renderer::new(&gpu, &settings, size, HEADLESS_OUTPUT_FORMAT, true);
    let t0 = cli.time.unwrap_or(0.0);
    renderer.prepare(&gpu, &settings, t0);
    let mut camera = Camera::default();
    camera.build_path(&renderer.world);
    camera.apply_shot(&camera::default_start(&renderer.world));
    // depuração do voo: heightmap cru (f32) e amostras da trajetória (t x y z tx ty tz)
    if let Ok(p) = std::env::var("CACHOEIRA_DUMP_HEIGHTS") {
        std::fs::write(&p, bytemuck::cast_slice::<f32, u8>(renderer.world.heights()))?;
    }
    if let Ok(p) = std::env::var("CACHOEIRA_DUMP_PATH") {
        let len = camera.cinematic_length();
        let mut out = String::new();
        for i in 0..2000 {
            let t = len * i as f32 / 2000.0;
            if let Some((a, b)) = camera.cinematic_at(t) {
                out += &format!("{t:.2} {:.1} {:.1} {:.1} {:.1} {:.1} {:.1}\n", a.x, a.y, a.z, b.x, b.y, b.z);
            }
        }
        std::fs::write(&p, out)?;
    }
    let sensors = Sensors::start(gpu.info.device, std::time::Duration::from_millis(250), start);
    let ui = cli.ui.then(|| (egui::Context::default(), EguiPainter::new(&gpu.device, HEADLESS_OUTPUT_FORMAT), crate::ui::UiState::default()));
    let mut bench = BenchController::new();
    bench.gpu_name = gpu.summary.name.clone();
    bench.resolution = [size.0, size.1];
    let mut h = Headless {
        gpu,
        renderer,
        settings,
        camera,
        time: t0,
        in_flight: VecDeque::new(),
        ui,
        stats: Stats::new(120.0),
        sensors,
        bench,
        actions: Vec::new(),
        last_cpu_encode: 0.0,
    };
    let mut report = Report::default();

    // aquecimento
    for _ in 0..cli.warmup {
        h.frame(FIXED_DT);
        h.time += FIXED_DT as f64;
    }

    // shots
    if let Some(shot) = &cli.shot {
        // "all", nomes separados por vírgula e "cine@T" (voo cinemático no instante T s)
        let names: Vec<String> = shot
            .split(',')
            .map(str::trim)
            .filter(|n| !n.is_empty())
            .flat_map(|n| {
                if n == "all" {
                    camera::SHOT_NAMES.iter().map(|s| s.to_string()).collect::<Vec<_>>()
                } else {
                    vec![n.to_string()]
                }
            })
            .collect();
        let many = names.len() > 1;
        for name in &names {
            if let Some(t) = name.strip_prefix("cine@") {
                let t: f32 = t.parse().with_context(|| format!("tempo inválido em '{name}'"))?;
                h.camera.mode = crate::settings::CameraMode::Cinematica;
                h.camera.cine_time = t;
                h.camera.set_cinematic(t);
                h.camera.fov_deg = h.settings.general.fov_deg;
            } else {
                let s = camera::shot_by_name(&h.renderer.world, name).with_context(|| format!("shot desconhecido '{name}' (opções: {:?} ou cine@SEGUNDOS)", camera::SHOT_NAMES))?;
                h.camera.apply_shot(&s);
            }
            h.time = t0;
            for _ in 0..SHOT_SETTLE_FRAMES {
                h.frame(FIXED_DT);
                h.time += FIXED_DT as f64;
            }
            if let Some(target) = &cli.screenshot {
                let p = shot_path(target, name, many);
                h.save_png(&p)?;
                report.screenshots.push(p.display().to_string());
            }
        }
        if many {
            h.camera.apply_shot(&camera::default_start(&h.renderer.world));
        }
    }

    // medição
    let mut acc = TimingAcc::default();
    let mut frame_ms = Vec::with_capacity(cli.frames as usize);
    let mut encode_ms = 0.0f32;
    h.sync();
    let mut last = Instant::now();
    for _ in 0..cli.frames {
        h.frame(FIXED_DT);
        h.time += FIXED_DT as f64;
        let now = Instant::now();
        let ms = (now - last).as_secs_f32() * 1000.0;
        last = now;
        frame_ms.push(ms);
        encode_ms += h.last_cpu_encode;
        h.stats.push_frame(start.elapsed().as_secs_f64(), ms, h.renderer.timings());
        acc.push(h.renderer.timings());
    }
    h.sync();
    h.renderer.profiler.flush(&h.gpu.device);
    acc.push(h.renderer.timings());
    if cli.shot.is_none()
        && let Some(target) = &cli.screenshot
    {
        let p = shot_path(target, "frame", false);
        h.save_png(&p)?;
        report.screenshots.push(p.display().to_string());
    }

    // benchmark
    if let Some(secs) = cli.bench {
        let cfg = BenchConfig { preset: None, render_scale: None, duration_s: secs.max(1.0), warmup_s: 5.0_f32.min(secs * 0.5) };
        let Headless { settings, camera, bench, .. } = &mut h;
        bench.start(BenchMode::Benchmark, cfg, settings, camera);
        let mut last = Instant::now();
        loop {
            let now = Instant::now();
            let dt = (now - last).as_secs_f32().max(1e-4);
            last = now;
            let timings = h.renderer.timings().clone();
            let sens = h.sensors.latest();
            let ev = h.bench.tick(start.elapsed().as_secs_f64(), dt, &mut h.settings, &mut h.camera, &timings, &sens);
            h.time = h.bench.animation_time().unwrap_or(h.time);
            if let BenchEvent::Finished(r) = ev {
                report.bench = Some(*r);
                break;
            }
            h.frame(dt);
        }
        h.sync();
    }

    // relatório
    let summary = summarize(&frame_ms);
    let (total, per) = h.renderer.module_stats();
    let sensors_now = Sensors::read_now(h.gpu.info.device);
    report.adapter = h.gpu.summary.clone();
    report.resolution = [size.0, size.1];
    report.internal_resolution = [h.renderer.targets.internal_size.0, h.renderer.targets.internal_size.1];
    report.preset = cli.preset.clone().unwrap_or_else(|| "alto".into());
    report.frames = summary.frames;
    report.avg_fps = summary.avg_fps;
    report.low1_fps = summary.low1_fps;
    report.cpu_frame_ms = summary.avg_ms;
    report.cpu_encode_ms = encode_ms / cli.frames.max(1) as f32;
    report.gpu_frame_ms = acc.total / acc.n.max(1) as f32;
    report.gpu_modules_ms = acc.avg(&acc.modules);
    report.gpu_stages_ms = acc.avg(&acc.stages);
    report.gpu_details_ms = acc.avg(&acc.details);
    report.module_stats = per.iter().map(|(n, s)| (n.to_string(), *s)).collect();
    report.total_stats = total;
    report.vram_used_mb = sensors_now.vram_used_mb();
    report.vram_total_mb = sensors_now.vram_total_mb();
    report.sensors = sensors_now;
    report.validation_errors = gpu::error_count();
    report.oom_errors = gpu::oom_count();
    print_report(&report);
    if let Some(p) = &cli.json {
        if let Some(d) = p.parent() {
            std::fs::create_dir_all(d).ok();
        }
        std::fs::write(p, serde_json::to_string_pretty(&report)?)?;
    }
    Ok(if report.validation_errors > 0 { 2 } else { 0 })
}

fn print_report(r: &Report) {
    println!("== Cachoeira · GPU Bench (headless) ==");
    println!("GPU: {} ({} · {} {})", r.adapter.name, r.adapter.backend, r.adapter.driver, r.adapter.driver_info);
    println!(
        "Resolução: {}×{} (interna {}×{}) · preset {}",
        r.resolution[0], r.resolution[1], r.internal_resolution[0], r.internal_resolution[1], r.preset
    );
    println!(
        "FPS médio: {:.1} · 1% low {:.1} · CPU frame {:.2} ms · CPU encode {:.2} ms · GPU frame {:.2} ms",
        r.avg_fps, r.low1_fps, r.cpu_frame_ms, r.cpu_encode_ms, r.gpu_frame_ms
    );
    println!("GPU por módulo (ms):");
    for (k, v) in &r.gpu_modules_ms {
        println!("  {k:<14} {v:>8.3}");
    }
    println!("GPU por estágio (ms):");
    for (k, v) in &r.gpu_stages_ms {
        println!("  {k:<14} {v:>8.3}");
    }
    if !r.gpu_details_ms.is_empty() {
        println!("Detalhes (ms):");
        for (k, v) in &r.gpu_details_ms {
            println!("  {k:<22} {v:>8.3}");
        }
    }
    println!(
        "Estatísticas: {:.2} M triângulos · {} draws · {} dispatches · {} instâncias · {:.0} MB (módulos+alvos)",
        r.total_stats.triangles as f64 / 1e6,
        r.total_stats.draw_calls,
        r.total_stats.dispatches,
        r.total_stats.instances,
        r.total_stats.vram_bytes as f64 / 1048576.0
    );
    if let (Some(u), Some(t)) = (r.vram_used_mb, r.vram_total_mb) {
        println!("VRAM (sysfs): {u:.0} / {t:.0} MB");
    }
    if let Some(b) = &r.bench {
        println!(
            "Benchmark: pontuação {} · FPS {:.1} · mín {:.1} · 1% {:.1} · 0,1% {:.1} · p99 {:.2} ms",
            b.score, b.frames.avg_fps, b.frames.min_fps, b.frames.low1_fps, b.frames.low01_fps, b.frames.p99_ms
        );
    }
    for s in &r.screenshots {
        println!("screenshot: {s}");
    }
    println!("Erros de validação: {} (OOM: {})", r.validation_errors, r.oom_errors);
}
