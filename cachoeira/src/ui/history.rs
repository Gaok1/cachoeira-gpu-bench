//! Histórico próprio da UI (independe da janela ou do headless): frametimes em bins de 0,25 s
//! com 1% low móvel, composição do tempo de GPU por área (partição exata dos escopos do
//! profiler) e sensores. Barato: um push por frame, ordenação só no fechamento de cada bin.

use std::collections::VecDeque;
use std::time::Instant;

use egui::Color32;

use crate::profiler::GpuTimings;
use crate::sensors::SensorSnapshot;
use crate::ui::theme;

/// Janela máxima guardada (s).
pub const MAX_WINDOW_S: f64 = 120.0;
/// Largura de cada bin dos gráficos (s).
pub const BIN_S: f64 = 0.25;
/// Janela do 1% low móvel (s).
const LOW_WINDOW_S: f64 = 10.0;
const MAX_FRAMES: usize = 12_000;
/// Constante de tempo das leituras suavizadas (s).
const EMA_TAU_S: f32 = 0.35;

/// Áreas de custo de GPU. A ordem é a ordem fixa dos slots da paleta (e do empilhamento).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Area {
    Agua,
    Sombras,
    Geometria,
    Reflexos,
    Cachoeira,
    Pos,
    Atmosfera,
    Compute,
    Outros,
}

pub const N_AREAS: usize = 9;

impl Area {
    pub const ALL: [Area; N_AREAS] = [
        Area::Agua,
        Area::Sombras,
        Area::Geometria,
        Area::Reflexos,
        Area::Cachoeira,
        Area::Pos,
        Area::Atmosfera,
        Area::Compute,
        Area::Outros,
    ];

    pub fn index(self) -> usize {
        self as usize
    }

    pub fn label(self) -> &'static str {
        match self {
            Area::Agua => "Água",
            Area::Sombras => "Sombras",
            Area::Geometria => "Geometria",
            Area::Reflexos => "Reflexos & espelho",
            Area::Cachoeira => "Cachoeira",
            Area::Pos => "Pós-processamento",
            Area::Atmosfera => "Atmosfera",
            Area::Compute => "Compute puro",
            Area::Outros => "Outros (cópias, sobrecarga)",
        }
    }

    pub fn short(self) -> &'static str {
        match self {
            Area::Agua => "Água",
            Area::Sombras => "Sombras",
            Area::Geometria => "Geometria",
            Area::Reflexos => "Reflexos",
            Area::Cachoeira => "Cachoeira",
            Area::Pos => "Pós",
            Area::Atmosfera => "Atmosfera",
            Area::Compute => "Compute",
            Area::Outros => "Outros",
        }
    }

    pub fn color(self) -> Color32 {
        match self {
            Area::Outros => theme::S_OTHER,
            a => theme::SERIES[a.index()],
        }
    }

    /// O que entra na área (tooltip).
    pub fn help(self) -> &'static str {
        match self {
            Area::Agua => "Módulo water em opaco/transparente/pós (FFT, ripples, superfície). Os reflexos ficam em Reflexos.",
            Area::Sombras => "Estágio de sombras inteiro: todas as cascatas, todos os módulos.",
            Area::Geometria => "Terreno (com materiais/texturas) e vegetação/rochas na view principal e no compute.",
            Area::Reflexos => "Reflexo da água, reflexo do espelho e cubemap dinâmico (estágios inteiros) + módulo mirror.",
            Area::Cachoeira => "Lâmina, partículas (simulação e desenho), névoa e rio.",
            Area::Pos => "SSAO, bloom, DOF, motion blur, exposição, tonemap, FXAA.",
            Area::Atmosfera => "Céu, nuvens volumétricas, névoa volumétrica e god rays.",
            Area::Compute => "Burner FMA e varredura do VRAM ballast.",
            Area::Outros => "Cópias de cor/depth com mips, aberturas de pass e o que não é de nenhum módulo.",
        }
    }
}

/// Partição exata dos escopos do profiler em áreas (cada escopo cai em uma só área).
pub fn partition(t: &GpuTimings) -> [f32; N_AREAS] {
    let mut a = [0.0f32; N_AREAS];
    let refl_stages = ["cube", "refl_water", "refl_mirror"];
    for (label, ms) in &t.stages {
        match label.as_str() {
            "shadow" => a[Area::Sombras.index()] += ms,
            s if refl_stages.contains(&s) => a[Area::Reflexos.index()] += ms,
            _ => {}
        }
    }
    for (label, ms) in &t.scopes {
        let Some((stage, module)) = label.split_once('/') else { continue };
        if stage == "shadow" || refl_stages.contains(&stage) {
            continue;
        }
        let area = match module {
            "water" => Area::Agua,
            "terrain" | "vegetation" => Area::Geometria,
            "mirror" => Area::Reflexos,
            "waterfall" => Area::Cachoeira,
            "post" => Area::Pos,
            "atmosphere" => Area::Atmosfera,
            "compute" => Area::Compute,
            _ => Area::Outros,
        };
        a[area.index()] += ms;
    }
    let sum: f32 = a.iter().sum();
    a[Area::Outros.index()] += (t.total_ms - sum).max(0.0);
    a
}

#[derive(Clone, Copy, Debug)]
pub struct Bin {
    pub t: f64,
    pub fps: f32,
    pub ms_avg: f32,
    pub ms_max: f32,
    pub low1: f32,
    /// NaN = sem timestamp neste bin.
    pub gpu_ms: f32,
    pub areas: [f32; N_AREAS],
    pub has_areas: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct SensPt {
    pub t: f64,
    pub edge: f32,
    pub junction: f32,
    pub mem: f32,
    pub power: f32,
    pub cap: f32,
    pub sclk: f32,
    pub mclk: f32,
    pub fan_rpm: f32,
    pub fan_pct: f32,
    pub busy: f32,
    pub vram_used_mb: f32,
    pub vram_total_mb: f32,
}

fn o(v: Option<f32>) -> f32 {
    v.unwrap_or(f32::NAN)
}

#[derive(Default)]
struct BinAcc {
    start: f64,
    n: u32,
    ms_sum: f64,
    ms_max: f32,
    gpu_sum: f64,
    gpu_n: u32,
    areas: [f64; N_AREAS],
    areas_n: u32,
}

pub struct History {
    origin: Instant,
    last_draw: Option<Instant>,
    frames: VecDeque<(f64, f32)>,
    acc: BinAcc,
    pub bins: VecDeque<Bin>,
    pub sens: VecDeque<SensPt>,
    last_sensor_t: f64,
    last_gpu_frame: u64,
    /// Médias suavizadas para leituras (cabeçalhos, HUD).
    pub areas_ema: [f32; N_AREAS],
    pub gpu_ema: f32,
    pub gpu_valid: bool,
    pub fps_ema: f32,
    pub ms_ema: f32,
    pub low1: f32,
    pub low01: f32,
    last_alpha: f32,
}

impl Default for History {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
            last_draw: None,
            frames: VecDeque::new(),
            acc: BinAcc::default(),
            bins: VecDeque::new(),
            sens: VecDeque::new(),
            last_sensor_t: -1.0,
            last_gpu_frame: u64::MAX,
            areas_ema: [0.0; N_AREAS],
            gpu_ema: 0.0,
            gpu_valid: false,
            fps_ema: 0.0,
            ms_ema: 0.0,
            low1: 0.0,
            low01: 0.0,
            last_alpha: 1.0,
        }
    }
}

impl History {
    /// Agora (s desde a criação da UI): eixo de tempo comum de todos os gráficos.
    pub fn now(&self) -> f64 {
        self.origin.elapsed().as_secs_f64()
    }

    /// Um registro por frame da UI. `frame_ms` > 0 vem do app; senão mede o intervalo entre chamadas.
    pub fn record(&mut self, frame_ms: f32, timings: &GpuTimings, sensors: &SensorSnapshot) {
        let now_i = Instant::now();
        let measured = self.last_draw.map(|l| (now_i - l).as_secs_f32() * 1000.0);
        self.last_draw = Some(now_i);
        let t = self.now();
        let ms = if frame_ms > 0.0 { frame_ms } else { measured.unwrap_or(0.0).min(1000.0) };
        if ms > 0.0 && ms.is_finite() {
            self.frames.push_back((t, ms));
            while self.frames.len() > MAX_FRAMES || self.frames.front().is_some_and(|f| t - f.0 > LOW_WINDOW_S) {
                self.frames.pop_front();
            }
            if self.acc.n == 0 {
                self.acc.start = t;
            }
            self.acc.n += 1;
            self.acc.ms_sum += ms as f64;
            self.acc.ms_max = self.acc.ms_max.max(ms);
            // média exponencial no tempo (τ ≈ 0,35 s), independente do FPS
            let a = if self.ms_ema <= 0.0 { 1.0 } else { 1.0 - (-(ms / 1000.0) / EMA_TAU_S).exp() };
            self.ms_ema += (ms - self.ms_ema) * a;
            // FPS coerente com o frametime exibido (média harmônica)
            self.fps_ema = 1000.0 / self.ms_ema.max(1e-3);
            self.last_alpha = a;
        }

        if timings.valid && timings.frame != self.last_gpu_frame {
            self.last_gpu_frame = timings.frame;
            let parts = partition(timings);
            let a = if self.gpu_valid { self.last_alpha.max(0.02) } else { 1.0 };
            self.gpu_ema += (timings.total_ms - self.gpu_ema) * a;
            for (e, p) in self.areas_ema.iter_mut().zip(parts) {
                *e += (p - *e) * a;
            }
            self.gpu_valid = true;
            self.acc.gpu_sum += timings.total_ms as f64;
            self.acc.gpu_n += 1;
            for (s, p) in self.acc.areas.iter_mut().zip(parts) {
                *s += p as f64;
            }
            self.acc.areas_n += 1;
        }

        if sensors.available && sensors.t != self.last_sensor_t {
            self.last_sensor_t = sensors.t;
            self.sens.push_back(SensPt {
                t,
                edge: o(sensors.temp_edge_c),
                junction: o(sensors.temp_junction_c),
                mem: o(sensors.temp_mem_c),
                power: o(sensors.power_w),
                cap: o(sensors.power_cap_w),
                sclk: o(sensors.sclk_mhz),
                mclk: o(sensors.mclk_mhz),
                fan_rpm: o(sensors.fan_rpm),
                fan_pct: o(sensors.fan_percent),
                busy: o(sensors.busy_percent),
                vram_used_mb: o(sensors.vram_used_mb()),
                vram_total_mb: o(sensors.vram_total_mb()),
            });
            while self.sens.front().is_some_and(|s| t - s.t > MAX_WINDOW_S) {
                self.sens.pop_front();
            }
        }

        if self.acc.n > 0 && t - self.acc.start >= BIN_S {
            self.close_bin(t);
        }
    }

    fn close_bin(&mut self, t: f64) {
        let acc = std::mem::take(&mut self.acc);
        let ms_avg = (acc.ms_sum / acc.n as f64) as f32;
        let (low1, low01) = self.lows();
        self.low1 = low1;
        self.low01 = low01;
        let mut areas = [0.0f32; N_AREAS];
        if acc.areas_n > 0 {
            for (d, s) in areas.iter_mut().zip(acc.areas) {
                *d = (s / acc.areas_n as f64) as f32;
            }
        }
        self.bins.push_back(Bin {
            t,
            fps: 1000.0 / ms_avg.max(1e-3),
            ms_avg,
            ms_max: acc.ms_max,
            low1,
            gpu_ms: if acc.gpu_n > 0 { (acc.gpu_sum / acc.gpu_n as f64) as f32 } else { f32::NAN },
            areas,
            has_areas: acc.areas_n > 0,
        });
        while self.bins.front().is_some_and(|b| t - b.t > MAX_WINDOW_S) {
            self.bins.pop_front();
        }
    }

    /// 1% e 0,1% low (FPS médio do pior 1%/0,1% dos frames) na janela móvel.
    fn lows(&self) -> (f32, f32) {
        let mut v: Vec<f32> = self.frames.iter().map(|f| f.1).collect();
        if v.is_empty() {
            return (0.0, 0.0);
        }
        v.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
        let worst = |frac: f32| {
            let k = ((v.len() as f32 * frac).ceil() as usize).clamp(1, v.len());
            let s: f32 = v[..k].iter().sum();
            1000.0 / (s / k as f32).max(1e-3)
        };
        (worst(0.01), worst(0.001))
    }

    /// Último ponto de sensores.
    pub fn last_sens(&self) -> Option<&SensPt> {
        self.sens.back()
    }

    /// Máx./mín. de um campo dos sensores numa janela.
    pub fn sens_range(&self, window: f64, f: impl Fn(&SensPt) -> f32) -> Option<(f32, f32)> {
        let now = self.now();
        self.sens.iter().filter(|s| now - s.t <= window).map(&f).filter(|v| v.is_finite()).fold(None, |acc, v| match acc {
            None => Some((v, v)),
            Some((a, b)) => Some((a.min(v), b.max(v))),
        })
    }

    pub fn sens_mean(&self, window: f64, f: impl Fn(&SensPt) -> f32) -> Option<f32> {
        let now = self.now();
        let (s, n) = self
            .sens
            .iter()
            .filter(|p| now - p.t <= window)
            .map(&f)
            .filter(|v| v.is_finite())
            .fold((0.0, 0), |(s, n), v| (s + v, n + 1));
        (n > 0).then(|| s / n as f32)
    }
}
