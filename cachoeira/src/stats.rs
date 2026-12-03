//! Históricos (ring buffers) de frame, sensores e custo de GPU por módulo/estágio.

use std::collections::{HashMap, VecDeque};

use crate::profiler::GpuTimings;
use crate::sensors::SensorSnapshot;

/// Série temporal (t em segundos, valor) com janela máxima.
#[derive(Clone, Debug, Default)]
pub struct Series {
    pub points: VecDeque<[f64; 2]>,
    pub window_s: f64,
}

impl Series {
    pub fn new(window_s: f64) -> Self {
        Self { points: VecDeque::new(), window_s }
    }
    pub fn push(&mut self, t: f64, v: f64) {
        self.points.push_back([t, v]);
        while let Some(f) = self.points.front() {
            if t - f[0] > self.window_s {
                self.points.pop_front();
            } else {
                break;
            }
        }
    }
    pub fn last(&self) -> Option<f64> {
        self.points.back().map(|p| p[1])
    }
    /// Pontos dos últimos `secs` segundos.
    pub fn recent(&self, secs: f64) -> impl Iterator<Item = &[f64; 2]> {
        let t_end = self.points.back().map_or(0.0, |p| p[0]);
        self.points.iter().filter(move |p| t_end - p[0] <= secs)
    }
    pub fn mean(&self, secs: f64) -> Option<f64> {
        let (s, n) = self.recent(secs).fold((0.0, 0usize), |(s, n), p| (s + p[1], n + 1));
        (n > 0).then(|| s / n as f64)
    }
    pub fn min_max(&self, secs: f64) -> Option<(f64, f64)> {
        self.recent(secs).fold(None, |acc, p| match acc {
            None => Some((p[1], p[1])),
            Some((a, b)) => Some((a.min(p[1]), b.max(p[1]))),
        })
    }
    pub fn as_vec(&self) -> Vec<[f64; 2]> {
        self.points.iter().copied().collect()
    }
}

/// Resumo de frametimes (FPS médio, lows, percentis).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct FrameSummary {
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

/// Calcula o resumo de uma lista de frametimes (ms). 1% low = FPS médio do pior 1% dos frames.
pub fn summarize(frame_ms: &[f32]) -> FrameSummary {
    if frame_ms.is_empty() {
        return FrameSummary::default();
    }
    let mut v: Vec<f32> = frame_ms.iter().copied().filter(|x| x.is_finite() && *x > 0.0).collect();
    if v.is_empty() {
        return FrameSummary::default();
    }
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    let total: f32 = v.iter().sum();
    let pct = |p: f32| v[((n as f32 * p) as usize).min(n - 1)];
    let worst_avg = |frac: f32| {
        let k = ((n as f32 * frac).ceil() as usize).clamp(1, n);
        let s: f32 = v[n - k..].iter().sum();
        1000.0 / (s / k as f32)
    };
    FrameSummary {
        frames: n,
        avg_fps: 1000.0 * n as f32 / total,
        min_fps: 1000.0 / v[n - 1],
        max_fps: 1000.0 / v[0],
        low1_fps: worst_avg(0.01),
        low01_fps: worst_avg(0.001),
        avg_ms: total / n as f32,
        p50_ms: pct(0.5),
        p99_ms: pct(0.99),
        p999_ms: pct(0.999),
    }
}

pub struct Stats {
    pub window_s: f64,
    /// Frametime de CPU (intervalo entre frames), ms.
    pub frame_ms: Series,
    pub fps: Series,
    /// Tempo de GPU do frame (profiler), ms.
    pub gpu_ms: Series,
    pub per_module_ms: HashMap<String, Series>,
    pub per_stage_ms: HashMap<String, Series>,
    pub temp_edge: Series,
    pub temp_junction: Series,
    pub temp_mem: Series,
    pub power_w: Series,
    pub sclk_mhz: Series,
    pub mclk_mhz: Series,
    pub fan_rpm: Series,
    pub fan_percent: Series,
    pub busy_percent: Series,
    pub vram_used_mb: Series,
    /// Últimos frametimes crus (para lows).
    pub recent_frames: VecDeque<f32>,
    last_gpu_frame: u64,
    last_sensor_t: f64,
}

impl Stats {
    pub fn new(window_s: f64) -> Self {
        let s = || Series::new(window_s);
        Self {
            window_s,
            frame_ms: s(),
            fps: s(),
            gpu_ms: s(),
            per_module_ms: HashMap::new(),
            per_stage_ms: HashMap::new(),
            temp_edge: s(),
            temp_junction: s(),
            temp_mem: s(),
            power_w: s(),
            sclk_mhz: s(),
            mclk_mhz: s(),
            fan_rpm: s(),
            fan_percent: s(),
            busy_percent: s(),
            vram_used_mb: s(),
            recent_frames: VecDeque::new(),
            last_gpu_frame: u64::MAX,
            last_sensor_t: -1.0,
        }
    }

    /// Registra um frame (t = segundos desde o início).
    pub fn push_frame(&mut self, t: f64, frame_ms: f32, gpu: &GpuTimings) {
        self.frame_ms.push(t, frame_ms as f64);
        if frame_ms > 0.0 {
            self.fps.push(t, 1000.0 / frame_ms as f64);
        }
        self.recent_frames.push_back(frame_ms);
        while self.recent_frames.len() > 20_000 {
            self.recent_frames.pop_front();
        }
        if gpu.valid && gpu.frame != self.last_gpu_frame {
            self.last_gpu_frame = gpu.frame;
            self.gpu_ms.push(t, gpu.total_ms as f64);
            let w = self.window_s;
            for (m, v) in &gpu.modules {
                self.per_module_ms.entry(m.clone()).or_insert_with(|| Series::new(w)).push(t, *v as f64);
            }
            for (m, v) in &gpu.stages {
                self.per_stage_ms.entry(m.clone()).or_insert_with(|| Series::new(w)).push(t, *v as f64);
            }
        }
    }

    pub fn push_sensors(&mut self, t: f64, s: &SensorSnapshot) {
        if !s.available || s.t == self.last_sensor_t {
            return;
        }
        self.last_sensor_t = s.t;
        let p = |series: &mut Series, v: Option<f32>| {
            if let Some(v) = v {
                series.push(t, v as f64);
            }
        };
        p(&mut self.temp_edge, s.temp_edge_c);
        p(&mut self.temp_junction, s.temp_junction_c);
        p(&mut self.temp_mem, s.temp_mem_c);
        p(&mut self.power_w, s.power_w);
        p(&mut self.sclk_mhz, s.sclk_mhz);
        p(&mut self.mclk_mhz, s.mclk_mhz);
        p(&mut self.fan_rpm, s.fan_rpm);
        p(&mut self.fan_percent, s.fan_percent);
        p(&mut self.busy_percent, s.busy_percent);
        p(&mut self.vram_used_mb, s.vram_used_mb());
    }

    /// Resumo dos últimos `n` frames.
    pub fn summary_last(&self, n: usize) -> FrameSummary {
        let v: Vec<f32> = self.recent_frames.iter().rev().take(n).copied().collect();
        summarize(&v)
    }

    /// Média de ms de GPU de um módulo nos últimos `secs`.
    pub fn module_avg(&self, name: &str, secs: f64) -> Option<f64> {
        self.per_module_ms.get(name).and_then(|s| s.mean(secs))
    }
}
