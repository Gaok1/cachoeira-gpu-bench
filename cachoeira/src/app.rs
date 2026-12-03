//! Janela (winit 0.30 ApplicationHandler): surface, input, atalhos, câmera, egui, bench,
//! proteção térmica e screenshots (F12).

use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window, WindowId};

use crate::Cli;
use crate::audio::AmbientAudio;
use crate::bench::{BenchConfig, BenchController, BenchEvent, BenchMode};
use crate::camera::{self, Camera, CameraInput};
use crate::gpu::{self, Gpu, GpuOptions};
use crate::renderer::Renderer;
use crate::sensors::{SensorSnapshot, Sensors};
use crate::settings::{CameraMode, PresentModeSetting, Preset, Settings};
use crate::stats::Stats;
use crate::stress::Stress;
use crate::uicx::{EguiPainter, FrameInfoUi, SafetyState, UiAction, UiCx};

pub fn run(cli: Cli, settings: Settings) -> Result<()> {
    let event_loop = EventLoop::new().context("criar event loop (rode dentro do nix-shell)")?;
    event_loop.set_control_flow(ControlFlow::Poll);
    let mut app = App { cli, settings: Some(settings), state: None, error: None };
    event_loop.run_app(&mut app)?;
    match app.error {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

struct App {
    cli: Cli,
    settings: Option<Settings>,
    state: Option<Running>,
    error: Option<anyhow::Error>,
}

#[derive(Default)]
struct Keys {
    w: bool,
    a: bool,
    s: bool,
    d: bool,
    q: bool,
    e: bool,
    shift: bool,
    looking: bool,
    mouse: (f64, f64),
    wheel: f32,
}

struct Running {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    present_setting: PresentModeSetting,
    gpu: Gpu,
    renderer: Renderer,
    settings: Settings,
    camera: Camera,
    keys: Keys,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    painter: EguiPainter,
    ui_state: crate::ui::UiState,
    stats: Stats,
    sensors: Sensors,
    sensor_snap: SensorSnapshot,
    bench: BenchController,
    safety: SafetyState,
    actions: Vec<UiAction>,
    start: Instant,
    last_frame: Instant,
    anim_time: f64,
    fps_smooth: f32,
    screenshot_requested: bool,
    fullscreen: bool,
    audio: AmbientAudio,
}

impl App {
    fn init(&mut self, el: &ActiveEventLoop) -> Result<Running> {
        let settings = self.settings.take().unwrap_or_default();
        let w = self.cli.width.unwrap_or(1600);
        let h = self.cli.height.unwrap_or(900);
        let attrs = Window::default_attributes()
            .with_title("Cachoeira · GPU Bench")
            .with_inner_size(winit::dpi::PhysicalSize::new(w, h));
        let window = Arc::new(el.create_window(attrs).context("criar janela")?);
        let opts = GpuOptions { backend: self.cli.backend_choice(), adapter: self.cli.adapter.clone() };
        let instance = Gpu::create_instance(&opts, Some(Box::new(el.owned_display_handle())));
        let surface = instance.create_surface(window.clone()).context("criar surface")?;
        let gpu = Gpu::new(instance, &opts, Some(&surface))?;
        let size = window.inner_size();
        let caps = surface.get_capabilities(&gpu.adapter);
        let mut config = surface
            .get_default_config(&gpu.adapter, size.width.max(1), size.height.max(1))
            .context("surface sem configuração compatível")?;
        config.format = caps.formats.iter().copied().find(|f| f.is_srgb()).unwrap_or(config.format);
        if caps.usages.contains(wgpu::TextureUsages::COPY_SRC) {
            config.usage |= wgpu::TextureUsages::COPY_SRC;
        }
        config.present_mode = pick_present(&caps, settings.render.present_mode);
        config.desired_maximum_frame_latency = 2;
        surface.configure(&gpu.device, &config);

        let mut renderer = Renderer::new(&gpu, &settings, (config.width, config.height), config.format, false);
        renderer.prepare(&gpu, &settings, 0.0);
        let mut camera = Camera::default();
        camera.build_path(&renderer.world);
        camera.apply_shot(&camera::default_start(&renderer.world));

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            Some(gpu.limits.max_texture_dimension_2d as usize),
        );
        let painter = EguiPainter::new(&gpu.device, config.format);
        let start = Instant::now();
        let sensors = Sensors::start(gpu.info.device, Duration::from_millis(250), start);
        let mut bench = BenchController::new();
        bench.gpu_name = gpu.summary.name.clone();
        let present_setting = settings.render.present_mode;
        Ok(Running {
            window,
            surface,
            config,
            present_setting,
            gpu,
            renderer,
            settings,
            camera,
            keys: Keys::default(),
            egui_ctx,
            egui_state,
            painter,
            ui_state: crate::ui::UiState::default(),
            stats: Stats::new(120.0),
            sensors,
            sensor_snap: SensorSnapshot::default(),
            bench,
            safety: SafetyState::default(),
            actions: Vec::new(),
            start,
            last_frame: Instant::now(),
            anim_time: 0.0,
            fps_smooth: 0.0,
            screenshot_requested: false,
            fullscreen: false,
            audio: AmbientAudio::new(),
        })
    }
}

fn pick_present(caps: &wgpu::SurfaceCapabilities, want: PresentModeSetting) -> wgpu::PresentMode {
    let order: &[wgpu::PresentMode] = match want {
        PresentModeSetting::Imediato => &[wgpu::PresentMode::Immediate, wgpu::PresentMode::Mailbox, wgpu::PresentMode::Fifo],
        PresentModeSetting::Mailbox => &[wgpu::PresentMode::Mailbox, wgpu::PresentMode::Immediate, wgpu::PresentMode::Fifo],
        PresentModeSetting::VSync => &[wgpu::PresentMode::Fifo],
    };
    order.iter().copied().find(|m| caps.present_modes.contains(m)).unwrap_or(wgpu::PresentMode::Fifo)
}

impl ApplicationHandler for App {
    fn resumed(&mut self, el: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        match self.init(el) {
            Ok(s) => self.state = Some(s),
            Err(e) => {
                self.error = Some(e);
                el.exit();
            }
        }
    }

    fn window_event(&mut self, el: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(st) = &mut self.state else { return };
        let resp = st.egui_state.on_window_event(&st.window, &event);
        match event {
            WindowEvent::CloseRequested => el.exit(),
            WindowEvent::Resized(size) => {
                if size.width > 0 && size.height > 0 {
                    st.config.width = size.width;
                    st.config.height = size.height;
                    st.surface.configure(&st.gpu.device, &st.config);
                    st.renderer.resize((size.width, size.height));
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                let pressed = event.state == ElementState::Pressed;
                // movimento sempre; na cinemática/órbita WASD/QE passam a câmera para a livre
                match code {
                    KeyCode::KeyW => st.keys.w = pressed,
                    KeyCode::KeyA => st.keys.a = pressed,
                    KeyCode::KeyS => st.keys.s = pressed,
                    KeyCode::KeyD => st.keys.d = pressed,
                    KeyCode::KeyQ => st.keys.q = pressed,
                    KeyCode::KeyE => st.keys.e = pressed,
                    KeyCode::ShiftLeft | KeyCode::ShiftRight => st.keys.shift = pressed,
                    _ => {}
                }
                if !pressed || event.repeat || st.egui_ctx.egui_wants_keyboard_input() {
                    return;
                }
                match code {
                    KeyCode::F1 => st.actions.push(UiAction::ToggleUi),
                    KeyCode::F8 => st.audio.toggle(),
                    KeyCode::F11 => st.actions.push(UiAction::ToggleFullscreen),
                    KeyCode::F12 => st.actions.push(UiAction::Screenshot),
                    KeyCode::KeyP => st.settings.general.paused = !st.settings.general.paused,
                    KeyCode::KeyC => st.actions.push(UiAction::CycleCamera),
                    KeyCode::KeyB => st.actions.push(UiAction::StartBenchmark(st.ui_state.bench_config.clone())),
                    KeyCode::Escape => {
                        if st.bench.is_running() {
                            st.actions.push(UiAction::StopBench);
                        } else if st.fullscreen {
                            st.actions.push(UiAction::ToggleFullscreen);
                        }
                    }
                    KeyCode::Digit1 | KeyCode::Digit2 | KeyCode::Digit3 | KeyCode::Digit4 | KeyCode::Digit5 | KeyCode::Digit6 | KeyCode::Digit7 => {
                        let i = match code {
                            KeyCode::Digit1 => 0,
                            KeyCode::Digit2 => 1,
                            KeyCode::Digit3 => 2,
                            KeyCode::Digit4 => 3,
                            KeyCode::Digit5 => 4,
                            KeyCode::Digit6 => 5,
                            _ => 6,
                        };
                        st.actions.push(UiAction::GoToShot(i));
                    }
                    _ => {}
                }
            }
            WindowEvent::MouseInput { state, button: MouseButton::Right, .. } => {
                st.keys.looking = state == ElementState::Pressed && !(resp.consumed && st.egui_ctx.egui_wants_pointer_input());
            }
            WindowEvent::MouseWheel { delta, .. } => {
                if !st.egui_ctx.egui_wants_pointer_input() {
                    st.keys.wheel += match delta {
                        MouseScrollDelta::LineDelta(_, y) => y,
                        MouseScrollDelta::PixelDelta(p) => p.y as f32 / 40.0,
                    };
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = st.frame(el) {
                    log::error!("frame: {e:#}");
                }
            }
            _ => {}
        }
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        let Some(st) = &mut self.state else { return };
        if let DeviceEvent::MouseMotion { delta } = event
            && st.keys.looking
        {
            st.keys.mouse.0 += delta.0;
            st.keys.mouse.1 += delta.1;
        }
    }

    fn about_to_wait(&mut self, _el: &ActiveEventLoop) {
        if let Some(st) = &self.state {
            st.window.request_redraw();
        }
    }
}

impl Running {
    fn frame(&mut self, el: &ActiveEventLoop) -> Result<()> {
        // limite de FPS (CPU)
        let cap = self.settings.render.fps_cap;
        if cap > 0 {
            let target = Duration::from_secs_f64(1.0 / cap as f64);
            let el_ = self.last_frame.elapsed();
            if el_ < target {
                std::thread::sleep(target - el_);
            }
        }
        let now = Instant::now();
        let real_dt = (now - self.last_frame).as_secs_f32().clamp(1e-5, 0.25);
        self.last_frame = now;
        let t_now = self.start.elapsed().as_secs_f64();
        if self.config.width == 0 || self.config.height == 0 || self.window.is_minimized().unwrap_or(false) {
            return Ok(());
        }

        // sensores, stats e segurança
        self.sensor_snap = self.sensors.latest();
        self.stats.push_frame(t_now, real_dt * 1000.0, self.renderer.timings());
        self.stats.push_sensors(t_now, &self.sensor_snap);
        self.fps_smooth = if self.fps_smooth <= 0.0 { 1.0 / real_dt } else { self.fps_smooth * 0.95 + 0.05 / real_dt };
        self.apply_safety();

        // tempo da animação e câmera
        let anim_dt = if self.settings.general.paused { 0.0 } else { real_dt * self.settings.general.time_scale };
        let ev = self.bench.tick(t_now, real_dt, &mut self.settings, &mut self.camera, self.renderer.timings(), &self.sensor_snap);
        match ev {
            BenchEvent::Finished(r) => log::info!("benchmark: pontuação {} ({:.1} FPS)", r.score, r.frames.avg_fps),
            BenchEvent::Stopped(m) => log::info!("benchmark parado: {m}"),
            _ => {}
        }
        if let Some(t) = self.bench.animation_time() {
            self.anim_time = t;
        } else {
            self.anim_time += anim_dt as f64;
            // botão direito ou WASD/QE assume a câmera: sai da cinemática/órbita para a livre
            let k = &self.keys;
            let wants_move = k.w || k.a || k.s || k.d || k.q || k.e;
            if self.settings.general.camera_mode != CameraMode::Livre
                && (k.looking || (wants_move && !self.egui_ctx.egui_wants_keyboard_input()))
            {
                self.settings.general.camera_mode = CameraMode::Livre;
            }
            if self.camera.mode != self.settings.general.camera_mode {
                self.camera.mode = self.settings.general.camera_mode;
            }
            let input = CameraInput {
                forward: (self.keys.w as i32 - self.keys.s as i32) as f32,
                right: (self.keys.d as i32 - self.keys.a as i32) as f32,
                up: (self.keys.e as i32 - self.keys.q as i32) as f32,
                boost: self.keys.shift,
                look: glam::Vec2::new(self.keys.mouse.0 as f32, self.keys.mouse.1 as f32),
                orbit_zoom: self.keys.wheel,
            };
            if self.camera.mode == CameraMode::Livre && self.keys.wheel != 0.0 {
                self.settings.general.camera_speed = (self.settings.general.camera_speed * 1.15f32.powf(self.keys.wheel)).clamp(1.0, 400.0);
            }
            let moving = self.keys.looking;
            let input = if moving || self.camera.mode != CameraMode::Livre { input } else { CameraInput { look: glam::Vec2::ZERO, ..input } };
            self.camera.fov_deg = self.settings.general.fov_deg;
            self.camera.update(real_dt, anim_dt, &input, self.settings.general.camera_speed, &self.renderer.world);
        }
        self.audio.update(now, self.camera.pos, &self.renderer.world, &self.settings);
        self.keys.mouse = (0.0, 0.0);
        self.keys.wheel = 0.0;

        // present mode
        if self.present_setting != self.settings.render.present_mode {
            self.present_setting = self.settings.render.present_mode;
            let caps = self.surface.get_capabilities(&self.gpu.adapter);
            self.config.present_mode = pick_present(&caps, self.present_setting);
            self.surface.configure(&self.gpu.device, &self.config);
        }

        let frame = match self.surface.get_current_texture() {
            wgpu::CurrentSurfaceTexture::Success(t) | wgpu::CurrentSurfaceTexture::Suboptimal(t) => t,
            wgpu::CurrentSurfaceTexture::Outdated | wgpu::CurrentSurfaceTexture::Lost => {
                self.surface.configure(&self.gpu.device, &self.config);
                return Ok(());
            }
            _ => return Ok(()),
        };
        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

        let mut enc = if self.safety.render_paused {
            // quente demais: só limpa e mostra a UI
            let mut enc = self.gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("paused") });
            drop(crate::pipeline::begin_color_pass(&mut enc, "paused", &view, wgpu::LoadOp::Clear(wgpu::Color { r: 0.25, g: 0.0, b: 0.0, a: 1.0 })));
            enc
        } else {
            self.renderer.encode(&self.gpu, &self.settings, &self.camera, self.anim_time, anim_dt, Some(&view))
        };

        // UI
        let raw = self.egui_state.take_egui_input(&self.window);
        let (total, per) = self.renderer.module_stats();
        let timings = self.renderer.timings().clone();
        let lf = &self.renderer.last_frame;
        let info = FrameInfoUi {
            frame: self.renderer.frame,
            output_size: (self.config.width, self.config.height),
            internal_size: self.renderer.targets.internal_size,
            present_mode: format!("{:?}", self.config.present_mode),
            fps: self.fps_smooth,
            frame_ms: real_dt * 1000.0,
            cpu_encode_ms: lf.cpu_encode_ms,
            validation_errors: gpu::error_count(),
            water_refl: lf.water_refl,
            mirror_refl: lf.mirror_refl,
            cube_updated: lf.cube_updated,
            shadow_cascades: lf.shadow_cascades,
            time: self.anim_time,
            headless: false,
        };
        let ballast = self.ballast_mb();
        let mut cx = UiCx {
            settings: &mut self.settings,
            stats: &self.stats,
            sensors: &self.sensor_snap,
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
            safety: &self.safety,
            state: &mut self.ui_state,
            ballast_allocated_mb: ballast,
        };
        let mut out = self.egui_ctx.run_pass(raw, |ctx| crate::ui::draw(ctx, &mut cx));
        let platform = std::mem::take(&mut out.platform_output);
        self.egui_state.handle_platform_output(&self.window, platform);
        let size = (self.config.width, self.config.height);
        let extra = self.painter.paint(&self.egui_ctx, &self.gpu.device, &self.gpu.queue, &mut enc, &view, size, out);

        // screenshot do swapchain
        let shot = if self.screenshot_requested && self.config.usage.contains(wgpu::TextureUsages::COPY_SRC) {
            self.screenshot_requested = false;
            Some(copy_to_buffer(&self.gpu, &mut enc, &frame.texture))
        } else {
            None
        };

        if self.safety.render_paused {
            self.gpu.queue.submit(extra.into_iter().chain(std::iter::once(enc.finish())));
        } else {
            self.renderer.finish(&self.gpu, enc, extra);
        }
        self.window.pre_present_notify();
        self.gpu.queue.present(frame);
        if let Some((buf, w, h, padded)) = shot {
            self.save_screenshot(&buf, w, h, padded);
        }

        self.process_actions(el);
        Ok(())
    }

    fn ballast_mb(&self) -> u32 {
        // o Stress é o módulo "compute"
        let _ = std::any::type_name::<Stress>();
        self.renderer
            .module_stats()
            .1
            .iter()
            .find(|(n, _)| *n == "compute")
            .map_or(0, |(_, s)| (s.vram_bytes / (1024 * 1024)) as u32)
    }

    fn apply_safety(&mut self) {
        let s = self.settings.safety.clone();
        let temp = self.sensor_snap.hottest_c();
        self.safety.power_warning = self.sensor_snap.power_w.is_some_and(|p| p > s.max_power_warn);
        let Some(t) = temp else { return };
        if !s.auto_throttle {
            self.safety.render_paused = false;
            return;
        }
        if t >= s.max_temp_c + 5.0 {
            self.safety.render_paused = true;
        } else if self.safety.render_paused && t < s.max_temp_c - 5.0 {
            self.safety.render_paused = false;
        }
        if t >= s.max_temp_c && !self.safety.throttled {
            self.safety.throttled = true;
            if self.bench.is_running() {
                self.bench.stop(&mut self.settings);
            }
            self.settings.apply_preset(Preset::Baixo);
            self.settings.stress.burner_enabled = false;
            self.settings.stress.vram_ballast_mb = 0;
            log::warn!("proteção térmica: junção {t:.0} °C, preset Baixo aplicado");
        }
        self.safety.message = if self.safety.render_paused {
            Some(format!("TEMPERATURA CRÍTICA ({t:.0} °C): render pausado"))
        } else if self.safety.throttled {
            Some(format!("Proteção térmica ativada (limite {:.0} °C): carga reduzida", s.max_temp_c))
        } else if self.safety.power_warning {
            Some(format!("Potência acima de {:.0} W", s.max_power_warn))
        } else {
            None
        };
        if self.safety.throttled && t < s.max_temp_c - 10.0 {
            self.safety.throttled = false;
        }
    }

    fn process_actions(&mut self, el: &ActiveEventLoop) {
        let actions = std::mem::take(&mut self.actions);
        for a in actions {
            match a {
                UiAction::Screenshot => self.screenshot_requested = true,
                UiAction::ToggleFullscreen => {
                    self.fullscreen = !self.fullscreen;
                    self.window.set_fullscreen(self.fullscreen.then_some(Fullscreen::Borderless(None)));
                }
                UiAction::ToggleUi => self.ui_state.visible = !self.ui_state.visible,
                UiAction::Quit => el.exit(),
                UiAction::ApplyPreset(p) => self.settings.apply_preset(p),
                UiAction::StartBenchmark(cfg) => {
                    self.bench.resolution = [self.config.width, self.config.height];
                    self.bench.start(BenchMode::Benchmark, cfg, &mut self.settings, &mut self.camera);
                }
                UiAction::StartStress => {
                    let cfg = BenchConfig { preset: None, render_scale: None, duration_s: f32::INFINITY, warmup_s: 0.0 };
                    self.bench.start(BenchMode::Stress, cfg, &mut self.settings, &mut self.camera);
                }
                UiAction::StopBench => self.bench.stop(&mut self.settings),
                UiAction::GoToShot(i) => {
                    if let Some(name) = camera::SHOT_NAMES.get(i)
                        && let Some(s) = camera::shot_by_name(&self.renderer.world, name)
                    {
                        self.camera.apply_shot(&s);
                        self.settings.general.camera_mode = CameraMode::Livre;
                        self.settings.general.fov_deg = s.fov_deg;
                    }
                }
                UiAction::CycleCamera => {
                    self.settings.general.camera_mode = self.settings.general.camera_mode.next();
                }
            }
        }
    }

    fn save_screenshot(&self, buf: &wgpu::Buffer, w: u32, h: u32, padded: u32) {
        let data = self.gpu.read_buffer_blocking(buf);
        if data.is_empty() {
            return;
        }
        let bgra = matches!(self.config.format, wgpu::TextureFormat::Bgra8Unorm | wgpu::TextureFormat::Bgra8UnormSrgb);
        let mut rgba = Vec::with_capacity((w * h * 4) as usize);
        for row in 0..h {
            let s = (row * padded) as usize;
            for px in data[s..s + (w * 4) as usize].chunks_exact(4) {
                if bgra {
                    rgba.extend_from_slice(&[px[2], px[1], px[0], 255]);
                } else {
                    rgba.extend_from_slice(&[px[0], px[1], px[2], 255]);
                }
            }
        }
        let dir = dirs::picture_dir().map(|d| d.join("cachoeira")).unwrap_or_else(|| std::path::PathBuf::from("screenshots"));
        let _ = std::fs::create_dir_all(&dir);
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let path = dir.join(format!("cachoeira-{secs}.png"));
        match crate::headless::write_png(&path, w, h, &rgba) {
            Ok(()) => log::info!("screenshot: {}", path.display()),
            Err(e) => log::error!("screenshot: {e}"),
        }
    }
}

fn copy_to_buffer(gpu: &Gpu, enc: &mut wgpu::CommandEncoder, tex: &wgpu::Texture) -> (wgpu::Buffer, u32, u32, u32) {
    let (w, h) = (tex.width(), tex.height());
    let padded = (w * 4).div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let buf = gpu.buffer("screenshot", (padded * h) as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
        wgpu::TexelCopyBufferInfo {
            buffer: &buf,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    (buf, w, h, padded)
}
