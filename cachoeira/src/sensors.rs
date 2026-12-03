//! Thread de sensores (sysfs do amdgpu): temperaturas, potência, clocks, ventoinha, uso, VRAM.
//! Acha o card cujo `device/device` bate com o device id do adapter; fallback: card com fan1_input.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct SensorSnapshot {
    /// Segundos desde o início do app.
    pub t: f64,
    pub available: bool,
    pub card: String,
    pub temp_edge_c: Option<f32>,
    pub temp_junction_c: Option<f32>,
    pub temp_mem_c: Option<f32>,
    pub power_w: Option<f32>,
    pub power_cap_w: Option<f32>,
    pub sclk_mhz: Option<f32>,
    pub mclk_mhz: Option<f32>,
    pub fan_rpm: Option<f32>,
    pub fan_percent: Option<f32>,
    pub busy_percent: Option<f32>,
    pub vram_used_bytes: Option<u64>,
    pub vram_total_bytes: Option<u64>,
    /// Linha ativa de pp_dpm_pcie (ex.: "16.0GT/s, x16").
    pub pcie: Option<String>,
}

impl SensorSnapshot {
    /// Temperatura usada pela proteção térmica (junção, senão edge).
    pub fn hottest_c(&self) -> Option<f32> {
        self.temp_junction_c.or(self.temp_edge_c)
    }
    pub fn vram_used_mb(&self) -> Option<f32> {
        self.vram_used_bytes.map(|b| b as f32 / (1024.0 * 1024.0))
    }
    pub fn vram_total_mb(&self) -> Option<f32> {
        self.vram_total_bytes.map(|b| b as f32 / (1024.0 * 1024.0))
    }
}

struct Paths {
    device: PathBuf,
    hwmon: Option<PathBuf>,
    card: String,
}

fn read_str(p: &Path) -> Option<String> {
    std::fs::read_to_string(p).ok().map(|s| s.trim().to_string())
}

fn read_f(p: &Path) -> Option<f64> {
    read_str(p)?.parse::<f64>().ok()
}

fn find_paths(device_id: u32) -> Option<Paths> {
    let mut cards: Vec<PathBuf> = std::fs::read_dir("/sys/class/drm")
        .ok()?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            n.starts_with("card") && !n.contains('-')
        })
        .collect();
    cards.sort();
    let hwmon_of = |dev: &Path| -> Option<PathBuf> {
        std::fs::read_dir(dev.join("hwmon")).ok()?.filter_map(|e| e.ok()).map(|e| e.path()).next()
    };
    let by_id = cards.iter().find(|c| {
        read_str(&c.join("device/device"))
            .and_then(|s| u32::from_str_radix(s.trim_start_matches("0x"), 16).ok())
            == Some(device_id)
    });
    let by_fan = || {
        cards.iter().find(|c| hwmon_of(&c.join("device")).is_some_and(|h| h.join("fan1_input").exists()))
    };
    let card = by_id.or_else(by_fan)?;
    let device = card.join("device");
    Some(Paths {
        hwmon: hwmon_of(&device),
        device,
        card: card.file_name()?.to_string_lossy().into_owned(),
    })
}

fn sample(p: &Paths, t: f64) -> SensorSnapshot {
    let mut s = SensorSnapshot { t, available: true, card: p.card.clone(), ..Default::default() };
    if let Some(h) = &p.hwmon {
        let milli = |n: &str| read_f(&h.join(n)).map(|v| (v / 1000.0) as f32);
        let micro = |n: &str| read_f(&h.join(n)).map(|v| (v / 1.0e6) as f32);
        // temp*_label diz qual é qual; padrão amdgpu: 1 edge, 2 junction, 3 mem
        for i in 1..=3 {
            let label = read_str(&h.join(format!("temp{i}_label"))).unwrap_or_default();
            let v = milli(&format!("temp{i}_input"));
            match (label.as_str(), i) {
                ("edge", _) | ("", 1) => s.temp_edge_c = v,
                ("junction", _) | ("", 2) => s.temp_junction_c = v,
                ("mem", _) | ("", 3) => s.temp_mem_c = v,
                _ => {}
            }
        }
        s.power_w = micro("power1_average").or_else(|| micro("power1_input"));
        s.power_cap_w = micro("power1_cap");
        s.sclk_mhz = read_f(&h.join("freq1_input")).map(|v| (v / 1.0e6) as f32);
        s.mclk_mhz = read_f(&h.join("freq2_input")).map(|v| (v / 1.0e6) as f32);
        s.fan_rpm = read_f(&h.join("fan1_input")).map(|v| v as f32);
        let pwm = read_f(&h.join("pwm1"));
        let pwm_max = read_f(&h.join("pwm1_max")).unwrap_or(255.0);
        s.fan_percent = pwm.map(|v| (v / pwm_max * 100.0) as f32);
    }
    s.busy_percent = read_f(&p.device.join("gpu_busy_percent")).map(|v| v as f32);
    s.vram_used_bytes = read_f(&p.device.join("mem_info_vram_used")).map(|v| v as u64);
    s.vram_total_bytes = read_f(&p.device.join("mem_info_vram_total")).map(|v| v as u64);
    s.pcie = read_str(&p.device.join("pp_dpm_pcie"))
        .and_then(|t| t.lines().find(|l| l.contains('*')).map(|l| l.split_once(':').map_or(l, |x| x.1).replace('*', "").trim().to_string()));
    if s.sclk_mhz.is_none() {
        s.sclk_mhz = active_dpm_mhz(&p.device.join("pp_dpm_sclk"));
    }
    if s.mclk_mhz.is_none() {
        s.mclk_mhz = active_dpm_mhz(&p.device.join("pp_dpm_mclk"));
    }
    s
}

fn active_dpm_mhz(p: &Path) -> Option<f32> {
    let t = read_str(p)?;
    let l = t.lines().find(|l| l.contains('*'))?;
    let v = l.split_whitespace().find(|w| w.to_lowercase().ends_with("mhz"))?;
    v.to_lowercase().trim_end_matches("mhz").parse().ok()
}

/// Leitor em thread própria; `latest()` nunca bloqueia o frame.
pub struct Sensors {
    latest: Arc<Mutex<SensorSnapshot>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Sensors {
    pub fn start(device_id: u32, interval: Duration, start: Instant) -> Self {
        let latest = Arc::new(Mutex::new(SensorSnapshot::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let l2 = latest.clone();
        let s2 = stop.clone();
        let handle = std::thread::Builder::new()
            .name("sensors".into())
            .spawn(move || {
                let Some(paths) = find_paths(device_id) else {
                    log::warn!("sensores: nenhum card amdgpu encontrado em /sys/class/drm");
                    return;
                };
                log::info!("sensores: {} (hwmon {:?})", paths.card, paths.hwmon);
                while !s2.load(Ordering::Relaxed) {
                    let snap = sample(&paths, start.elapsed().as_secs_f64());
                    if let Ok(mut g) = l2.lock() {
                        *g = snap;
                    }
                    std::thread::sleep(interval);
                }
            })
            .ok();
        Self { latest, stop, handle }
    }

    pub fn latest(&self) -> SensorSnapshot {
        self.latest.lock().map(|g| g.clone()).unwrap_or_default()
    }

    /// Leitura imediata (bloqueante, só para relatórios).
    pub fn read_now(device_id: u32) -> SensorSnapshot {
        find_paths(device_id).map(|p| sample(&p, 0.0)).unwrap_or_default()
    }
}

impl Drop for Sensors {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
