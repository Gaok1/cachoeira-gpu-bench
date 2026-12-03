//! Controlador de benchmark e de Stress ∞ (dono: ui), resultados e persistência.
//! Usado pela janela e pelo headless (`--bench SEGUNDOS`).
//!
//! Benchmark: aquecimento + duração no caminho cinemático; o tempo da animação é o relógio do
//! bench (determinístico). Pontuação = FPS médio × 100. Histórico em
//! `~/.local/share/cachoeira/results.json` (comparação por preset/resolução/escala).
//! Stress ∞: segura as configurações atuais com câmera cinemática até alguém parar ou a
//! proteção térmica disparar.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::camera::Camera;
use crate::profiler::GpuTimings;
use crate::sensors::SensorSnapshot;
use crate::settings::{CameraMode, Preset, Settings};
use crate::stats::{FrameSummary, summarize};

/// Versão do formato do resultado salvo.
pub const RESULT_VERSION: u32 = 2;
/// Bins do histograma de frametime salvo.
const HIST_BINS: usize = 48;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BenchMode {
    Benchmark,
    Stress,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BenchConfig {
    /// None = mantém as configurações atuais.
    pub preset: Option<Preset>,
    pub render_scale: Option<f32>,
    pub duration_s: f32,
    pub warmup_s: f32,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self { preset: Some(Preset::Alto), render_scale: None, duration_s: 60.0, warmup_s: 5.0 }
    }
}

/// Histograma compacto de frametime (ms): `counts[i]` cobre `[min_ms + i·bin_ms, +bin_ms)`.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameHist {
    pub min_ms: f32,
    pub bin_ms: f32,
    pub counts: Vec<u32>,
}

impl FrameHist {
    fn build(frame_ms: &[f32], p_lo: f32, p_hi: f32) -> Self {
        if frame_ms.is_empty() || !(p_hi > p_lo) {
            return Self::default();
        }
        let lo = (p_lo * 0.9).max(0.0);
        let hi = p_hi * 1.05;
        let bin = (hi - lo) / HIST_BINS as f32;
        let mut counts = vec![0u32; HIST_BINS];
        for &m in frame_ms {
            let i = (((m - lo) / bin).floor().max(0.0) as usize).min(HIST_BINS - 1);
            counts[i] += 1;
        }
        Self { min_ms: lo, bin_ms: bin, counts }
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct BenchResult {
    pub version: u32,
    /// Segundos Unix (texto, compatível com a versão 1).
    pub timestamp: String,
    /// Data/hora local legível.
    pub date: String,
    pub gpu: String,
    pub driver: String,
    pub backend: String,
    /// Chave do preset ("alto", ...) ou "personalizado".
    pub preset: String,
    pub resolution: [u32; 2],
    pub internal_resolution: [u32; 2],
    pub render_scale: f32,
    pub duration_s: f32,
    pub warmup_s: f32,
    /// Hash das configurações de carga (compara execuções "personalizado").
    pub settings_hash: String,
    pub score: u64,
    pub frames: FrameSummaryDe,
    pub gpu_ms_avg: Option<f32>,
    pub module_ms: Vec<(String, f32)>,
    pub stage_ms: Vec<(String, f32)>,
    pub temp_junction_avg: Option<f32>,
    pub temp_junction_max: Option<f32>,
    pub temp_edge_avg: Option<f32>,
    pub temp_edge_max: Option<f32>,
    pub temp_mem_avg: Option<f32>,
    pub temp_mem_max: Option<f32>,
    pub power_avg_w: Option<f32>,
    pub power_max_w: Option<f32>,
    pub power_cap_w: Option<f32>,
    pub fps_per_watt: Option<f32>,
    pub sclk_avg_mhz: Option<f32>,
    pub mclk_avg_mhz: Option<f32>,
    pub busy_avg: Option<f32>,
    pub fan_rpm_avg: Option<f32>,
    pub vram_used_max_mb: Option<f32>,
    pub hist: FrameHist,
    /// Frametimes (ms) só em memória (histograma fino da última execução).
    #[serde(skip)]
    pub frame_ms: Vec<f32>,
}

impl BenchResult {
    /// Chave de comparação: mesmo preset, resolução e escala (e mesmas configurações se personalizado).
    pub fn same_config(&self, o: &BenchResult) -> bool {
        self.preset == o.preset
            && self.resolution == o.resolution
            && (self.render_scale - o.render_scale).abs() < 1e-3
            && (self.preset != "personalizado" || self.settings_hash.is_empty() || self.settings_hash == o.settings_hash)
    }

    pub fn preset_label(&self) -> String {
        Preset::parse(&self.preset).map_or_else(|| "Personalizado".to_string(), |p| p.label().to_string())
    }

    pub fn timestamp_secs(&self) -> u64 {
        self.timestamp.parse().unwrap_or(0)
    }
}

/// Cópia serializável de FrameSummary.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct FrameSummaryDe {
    pub frames: usize,
    pub avg_fps: f32,
    pub min_fps: f32,
    pub max_fps: f32,
    pub low1_fps: f32,
    pub low01_fps: f32,
    pub avg_ms: f32,
    pub p50_ms: f32,
    pub p99_ms: f32,
    pub p999_ms: f32,
}

impl From<&FrameSummary> for FrameSummaryDe {
    fn from(s: &FrameSummary) -> Self {
        Self {
            frames: s.frames,
            avg_fps: s.avg_fps,
            min_fps: s.min_fps,
            max_fps: s.max_fps,
            low1_fps: s.low1_fps,
            low01_fps: s.low01_fps,
            avg_ms: s.avg_ms,
            p50_ms: s.p50_ms,
            p99_ms: s.p99_ms,
            p999_ms: s.p999_ms,
        }
    }
}

#[derive(Clone, Debug)]
pub enum BenchEvent {
    None,
    WarmupDone,
    Finished(Box<BenchResult>),
    Stopped(String),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BenchPhase {
    Idle,
    Warmup,
    Running,
}

/// Média/máximo incremental.
#[derive(Default, Clone, Copy)]
struct Agg {
    sum: f64,
    n: u32,
    max: f32,
}

impl Agg {
    fn push(&mut self, v: Option<f32>) {
        if let Some(v) = v.filter(|v| v.is_finite()) {
            self.sum += v as f64;
            self.max = if self.n == 0 { v } else { self.max.max(v) };
            self.n += 1;
        }
    }
    fn avg(&self) -> Option<f32> {
        (self.n > 0).then(|| (self.sum / self.n as f64) as f32)
    }
    fn max(&self) -> Option<f32> {
        (self.n > 0).then_some(self.max)
    }
}

#[derive(Default)]
struct Acc {
    frame_ms: Vec<f32>,
    gpu_total: Agg,
    module_ms: Vec<(String, f64, u32)>,
    stage_ms: Vec<(String, f64, u32)>,
    last_gpu_frame: u64,
    tj: Agg,
    te: Agg,
    tm: Agg,
    power: Agg,
    cap: Agg,
    sclk: Agg,
    mclk: Agg,
    busy: Agg,
    fan: Agg,
    vram: Agg,
    last_sensor_t: f64,
}

fn add_named(dst: &mut Vec<(String, f64, u32)>, src: &[(String, f32)]) {
    for (m, v) in src {
        match dst.iter_mut().find(|(n, _, _)| n == m) {
            Some((_, s, c)) => {
                *s += *v as f64;
                *c += 1;
            }
            None => dst.push((m.clone(), *v as f64, 1)),
        }
    }
}

fn avg_named(v: &[(String, f64, u32)]) -> Vec<(String, f32)> {
    let mut out: Vec<(String, f32)> = v.iter().map(|(n, s, c)| (n.clone(), (*s / (*c).max(1) as f64) as f32)).collect();
    out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    out
}

pub struct BenchController {
    pub mode: BenchMode,
    pub phase: BenchPhase,
    pub config: BenchConfig,
    /// Relógio do bench (s) desde o início do aquecimento; dirige a câmera e a animação.
    pub clock: f64,
    saved: Option<Settings>,
    acc: Acc,
    pub last_result: Option<BenchResult>,
    pub gpu_name: String,
    /// Preenchidos pela UI (o headless pode deixar vazio).
    pub driver: String,
    pub backend: String,
    pub resolution: [u32; 2],
    /// Rótulo do que está rodando ("Alto · 1920×1080 · escala 1,00").
    pub preset_label: String,
    preset_key: String,
    settings_hash: String,
    /// Motivo da última parada sem resultado (proteção térmica, cancelado).
    pub last_stop_reason: Option<String>,
    /// Stress ∞: pico de potência, temperatura máxima e temperaturas do último minuto.
    pub stress_peak_power: f32,
    pub stress_max_temp: f32,
    stress_temps: Vec<(f64, f32)>,
}

impl Default for BenchController {
    fn default() -> Self {
        Self::new()
    }
}

fn settings_hash(s: &Settings) -> String {
    use std::hash::{Hash, Hasher};
    let mut n = s.clone();
    // só o que muda a carga
    n.general = Default::default();
    n.safety = Default::default();
    n.render.present_mode = Default::default();
    n.render.fps_cap = 0;
    let json = serde_json::to_string(&n).unwrap_or_default();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    json.hash(&mut h);
    format!("{:016x}", h.finish())
}

/// Data/hora local legível (uma vez por resultado; `date` respeita o fuso do sistema).
fn local_date(secs: u64) -> String {
    if let Ok(o) = std::process::Command::new("date").arg(format!("-d@{secs}")).arg("+%Y-%m-%d %H:%M").output()
        && o.status.success()
    {
        let s = String::from_utf8_lossy(&o.stdout).trim().to_string();
        if !s.is_empty() {
            return s;
        }
    }
    // UTC (algoritmo civil de Howard Hinnant)
    let days = (secs / 86400) as i64;
    let rem = secs % 86400;
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02} {:02}:{:02} UTC", rem / 3600, (rem / 60) % 60)
}

impl BenchController {
    pub fn new() -> Self {
        Self {
            mode: BenchMode::Benchmark,
            phase: BenchPhase::Idle,
            config: BenchConfig::default(),
            clock: 0.0,
            saved: None,
            acc: Acc::default(),
            last_result: None,
            gpu_name: String::new(),
            driver: String::new(),
            backend: String::new(),
            resolution: [0, 0],
            preset_label: String::new(),
            preset_key: String::new(),
            settings_hash: String::new(),
            last_stop_reason: None,
            stress_peak_power: 0.0,
            stress_max_temp: 0.0,
            stress_temps: Vec::new(),
        }
    }

    pub fn is_running(&self) -> bool {
        self.phase != BenchPhase::Idle
    }

    /// 0..1 do benchmark (aquecimento incluso).
    pub fn progress(&self) -> f32 {
        if self.mode == BenchMode::Stress {
            return 0.0;
        }
        let total = self.config.warmup_s + self.config.duration_s;
        (self.clock as f32 / total.max(0.001)).clamp(0.0, 1.0)
    }

    pub fn frames_measured(&self) -> usize {
        self.acc.frame_ms.len()
    }

    /// Tempo de animação imposto pelo bench (determinístico), se rodando.
    pub fn animation_time(&self) -> Option<f64> {
        self.is_running().then_some(self.clock)
    }

    pub fn start(&mut self, mode: BenchMode, config: BenchConfig, settings: &mut Settings, camera: &mut Camera) {
        if self.is_running() {
            self.stop(settings);
        }
        self.saved = Some(settings.clone());
        if let Some(p) = config.preset {
            settings.apply_preset(p);
        }
        if let Some(s) = config.render_scale {
            settings.render.render_scale = s.clamp(0.25, 2.0);
        }
        settings.general.camera_mode = CameraMode::Cinematica;
        settings.general.paused = false;
        camera.mode = CameraMode::Cinematica;
        let preset = config.preset.or_else(|| settings.matching_preset());
        self.preset_key = preset.map_or_else(|| "personalizado".to_string(), |p| p.key().to_string());
        let scale = settings.render.render_scale;
        self.preset_label = match mode {
            BenchMode::Benchmark => format!(
                "{} · {}×{} · escala {}",
                preset.map_or("Personalizado", |p| p.label()),
                self.resolution[0],
                self.resolution[1],
                format!("{scale:.2}").replace('.', ",")
            ),
            BenchMode::Stress => preset.map_or("Personalizado", |p| p.label()).to_string(),
        };
        self.settings_hash = settings_hash(settings);
        self.mode = mode;
        self.config = config;
        self.phase = BenchPhase::Warmup;
        self.clock = 0.0;
        self.acc = Acc { last_gpu_frame: u64::MAX, last_sensor_t: -1.0, ..Default::default() };
        self.last_stop_reason = None;
        self.stress_peak_power = 0.0;
        self.stress_max_temp = 0.0;
        self.stress_temps.clear();
    }

    /// Para. Benchmark restaura as configurações anteriores; Stress só devolve câmera e pausa
    /// (o usuário pode ter mexido na carga durante o stress).
    pub fn stop(&mut self, settings: &mut Settings) {
        if let Some(s) = self.saved.take() {
            match self.mode {
                BenchMode::Benchmark => *settings = s,
                BenchMode::Stress => {
                    settings.general.camera_mode = s.general.camera_mode;
                    settings.general.paused = s.general.paused;
                }
            }
        }
        if self.phase != BenchPhase::Idle && self.last_stop_reason.is_none() {
            self.last_stop_reason = Some(match self.mode {
                BenchMode::Benchmark => "Benchmark cancelado".into(),
                BenchMode::Stress => format!("Stress parado após {:.0} s", self.clock),
            });
        }
        self.phase = BenchPhase::Idle;
    }

    pub fn tick(
        &mut self,
        _now: f64,
        frame_dt: f32,
        settings: &mut Settings,
        camera: &mut Camera,
        gpu: &GpuTimings,
        sensors: &SensorSnapshot,
    ) -> BenchEvent {
        if !self.is_running() {
            return BenchEvent::None;
        }
        // regra de segurança (o app também aplica; aqui garante a parada no headless)
        if settings.safety.auto_throttle
            && let Some(t) = sensors.hottest_c()
            && t >= settings.safety.max_temp_c
        {
            let msg = format!("Proteção térmica: junção {t:.0} °C ≥ {:.0} °C", settings.safety.max_temp_c);
            self.last_stop_reason = Some(msg.clone());
            self.stop(settings);
            return BenchEvent::Stopped(msg);
        }
        self.clock += frame_dt as f64;
        camera.mode = CameraMode::Cinematica;
        camera.cine_time = self.clock as f32;
        camera.set_cinematic(self.clock as f32);

        if self.mode == BenchMode::Stress {
            if self.phase == BenchPhase::Warmup {
                self.phase = BenchPhase::Running;
            }
            if let Some(p) = sensors.power_w {
                self.stress_peak_power = self.stress_peak_power.max(p);
            }
            if sensors.available
                && sensors.t != self.acc.last_sensor_t
                && let Some(t) = sensors.hottest_c()
            {
                self.acc.last_sensor_t = sensors.t;
                self.stress_max_temp = self.stress_max_temp.max(t);
                self.stress_temps.push((self.clock, t));
                let c = self.clock;
                self.stress_temps.retain(|(tt, _)| c - tt <= 60.0);
            }
            return BenchEvent::None;
        }

        match self.phase {
            BenchPhase::Warmup => {
                if self.clock >= self.config.warmup_s as f64 {
                    self.phase = BenchPhase::Running;
                    return BenchEvent::WarmupDone;
                }
                BenchEvent::None
            }
            BenchPhase::Running => {
                self.acc.frame_ms.push(frame_dt * 1000.0);
                if gpu.valid && gpu.frame != self.acc.last_gpu_frame {
                    self.acc.last_gpu_frame = gpu.frame;
                    self.acc.gpu_total.push(Some(gpu.total_ms));
                    add_named(&mut self.acc.module_ms, &gpu.modules);
                    add_named(&mut self.acc.stage_ms, &gpu.stages);
                }
                if sensors.available && sensors.t != self.acc.last_sensor_t {
                    self.acc.last_sensor_t = sensors.t;
                    let a = &mut self.acc;
                    a.tj.push(sensors.temp_junction_c);
                    a.te.push(sensors.temp_edge_c);
                    a.tm.push(sensors.temp_mem_c);
                    a.power.push(sensors.power_w);
                    a.cap.push(sensors.power_cap_w);
                    a.sclk.push(sensors.sclk_mhz);
                    a.mclk.push(sensors.mclk_mhz);
                    a.busy.push(sensors.busy_percent);
                    a.fan.push(sensors.fan_rpm);
                    a.vram.push(sensors.vram_used_mb());
                }
                if self.clock >= (self.config.warmup_s + self.config.duration_s) as f64 {
                    let r = self.finish(settings);
                    return BenchEvent::Finished(Box::new(r));
                }
                BenchEvent::None
            }
            BenchPhase::Idle => BenchEvent::None,
        }
    }

    /// Estabilidade térmica do stress (máx − mín no último minuto).
    pub fn stress_thermal_delta(&self) -> Option<f32> {
        let (mn, mx) = self.stress_temps.iter().fold((f32::MAX, f32::MIN), |(a, b), (_, t)| (a.min(*t), b.max(*t)));
        (mn <= mx).then_some(mx - mn)
    }

    /// Tendência térmica do último minuto (°C/min, regressão linear).
    pub fn stress_trend_c_per_min(&self) -> Option<f32> {
        let n = self.stress_temps.len();
        if n < 8 {
            return None;
        }
        let (sx, sy) = self.stress_temps.iter().fold((0.0, 0.0), |(a, b), (t, v)| (a + t, b + *v as f64));
        let (mx, my) = (sx / n as f64, sy / n as f64);
        let (num, den) = self
            .stress_temps
            .iter()
            .fold((0.0, 0.0), |(a, b), (t, v)| (a + (t - mx) * (*v as f64 - my), b + (t - mx) * (t - mx)));
        (den > 1e-6).then(|| (num / den * 60.0) as f32)
    }

    fn finish(&mut self, settings: &mut Settings) -> BenchResult {
        let a = &self.acc;
        let summary = summarize(&a.frame_ms);
        let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
        let power = a.power.avg();
        let scale = settings.render.render_scale;
        let r = BenchResult {
            version: RESULT_VERSION,
            timestamp: secs.to_string(),
            date: local_date(secs),
            gpu: self.gpu_name.clone(),
            driver: self.driver.clone(),
            backend: self.backend.clone(),
            preset: self.preset_key.clone(),
            resolution: self.resolution,
            internal_resolution: [
                ((self.resolution[0] as f32 * scale).round() as u32).max(1),
                ((self.resolution[1] as f32 * scale).round() as u32).max(1),
            ],
            render_scale: scale,
            duration_s: self.config.duration_s,
            warmup_s: self.config.warmup_s,
            settings_hash: self.settings_hash.clone(),
            score: (summary.avg_fps * 100.0).round() as u64,
            frames: (&summary).into(),
            gpu_ms_avg: a.gpu_total.avg(),
            module_ms: avg_named(&a.module_ms),
            stage_ms: avg_named(&a.stage_ms),
            temp_junction_avg: a.tj.avg(),
            temp_junction_max: a.tj.max(),
            temp_edge_avg: a.te.avg(),
            temp_edge_max: a.te.max(),
            temp_mem_avg: a.tm.avg(),
            temp_mem_max: a.tm.max(),
            power_avg_w: power,
            power_max_w: a.power.max(),
            power_cap_w: a.cap.max(),
            fps_per_watt: power.map(|p| summary.avg_fps / p.max(1.0)),
            sclk_avg_mhz: a.sclk.avg(),
            mclk_avg_mhz: a.mclk.avg(),
            busy_avg: a.busy.avg(),
            fan_rpm_avg: a.fan.avg(),
            vram_used_max_mb: a.vram.max(),
            hist: FrameHist::build(&a.frame_ms, 1000.0 / summary.max_fps.max(1e-3), summary.p999_ms),
            frame_ms: a.frame_ms.clone(),
        };
        self.last_stop_reason = None;
        self.saved_restore(settings);
        if let Err(e) = save_result(&r) {
            log::warn!("não salvou o resultado: {e}");
        }
        self.last_result = Some(r.clone());
        r
    }

    fn saved_restore(&mut self, settings: &mut Settings) {
        if let Some(s) = self.saved.take() {
            *settings = s;
        }
        self.phase = BenchPhase::Idle;
    }
}

pub fn results_path() -> PathBuf {
    dirs::data_dir().unwrap_or_else(|| PathBuf::from(".")).join("cachoeira").join("results.json")
}

pub fn load_results() -> Vec<BenchResult> {
    std::fs::read_to_string(results_path()).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default()
}

pub fn save_result(r: &BenchResult) -> anyhow::Result<()> {
    let mut all = load_results();
    all.push(r.clone());
    let p = results_path();
    std::fs::create_dir_all(p.parent().unwrap())?;
    // escreve num temporário e renomeia (não corrompe o histórico se cair no meio)
    let tmp = p.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_string_pretty(&all)?)?;
    std::fs::rename(tmp, p)?;
    Ok(())
}

/// Execuções anteriores com a mesma configuração (mais recentes primeiro), excluindo `r`.
pub fn comparable<'a>(all: &'a [BenchResult], r: &BenchResult) -> Vec<&'a BenchResult> {
    let mut v: Vec<&BenchResult> =
        all.iter().filter(|o| o.same_config(r) && !(o.timestamp == r.timestamp && o.score == r.score)).collect();
    v.sort_by_key(|o| std::cmp::Reverse(o.timestamp_secs()));
    v
}
