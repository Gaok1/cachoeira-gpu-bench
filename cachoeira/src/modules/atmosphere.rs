//! Atmosfera (dono: atmosphere).
//!
//! - Céu físico raymarched por pixel (Rayleigh + Mie + ozônio; LUTs de transmitância e de
//!   multi-espalhamento por compute, Hillaire 2020), disco solar com escurecimento de borda,
//!   estrelas e névoa do horizonte casando com a névoa analítica.
//! - Nuvens volumétricas raymarched (Perlin-Worley 3D + erosão Worley, mapa de clima, vento,
//!   marcha de luz até o sol, silver lining, powder) e mapa de sombra das nuvens.
//! - `sky_cube` (ambiente/reflexo de todos os módulos) refeito quando o sol muda ou, com nuvens,
//!   a cada N quadros.
//! - Pós: névoa volumétrica com god rays (shadow map do sol por passo), meia resolução opcional
//!   com upsample bilateral, somada no HDR.
//! - Na CPU, o mesmo modelo de atmosfera dá a cor do sol, os ambientes e a cor da névoa analítica
//!   (Globals), então a hora do dia muda a luz da cena inteira.

use std::cell::Cell;

use glam::{DVec3, Vec2, Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::gpu::{self, Gpu, HDR_FORMAT};
use crate::modules::{FrameCx, GlobalsCx, Module, ModuleStats, PrepareCx};
use crate::pipeline::{self, GeometryPipeline, MipChain, entry};
use crate::settings::{Load, Preset, checkbox, slider_f32, slider_u32, slider_u32_pow2};
use crate::shader;
use crate::shared::SKY_CUBE_FORMAT;
use crate::view::{Globals, QUALITY_SKY_CUBE, View};

// ---------------------------------------------------------------------------------------------
// Configurações

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AtmosphereSettings {
    pub clouds_enabled: bool,
    /// Amostras de densidade por raio de céu (8–256).
    pub cloud_steps: u32,
    /// Amostras até o sol por amostra dentro da nuvem (2–16).
    pub cloud_light_steps: u32,
    pub cloud_coverage: f32,
    pub cloud_density: f32,
    /// Erosão com a textura 3D de detalhe.
    pub cloud_detail: bool,
    /// Lado da textura 3D de forma (32–256).
    pub cloud_noise_res: u32,
    /// Velocidade das nuvens (m/s).
    pub cloud_wind: f32,
    /// Mapa de sombra das nuvens (compute por quadro).
    pub cloud_shadows: bool,
    /// Nuvens da Main em meia resolução (senão resolução cheia, 4× os raios).
    pub clouds_half_res: bool,
    /// Amostras Rayleigh/Mie por pixel de céu (4–64).
    pub atmosphere_steps: u32,
    /// Multiplicador dos aerossóis (Mie).
    pub turbidity: f32,
    pub sky_cube_res: u32,
    /// Com nuvens, refaz o sky_cube a cada N quadros.
    pub sky_cube_interval: u32,
    /// Reflexos planares fazem o raymarch do céu (senão leem o sky_cube).
    pub sky_in_reflections: bool,
    pub volumetric_fog: bool,
    pub fog_steps: u32,
    /// Multiplicador da densidade da névoa (analítica nos Globals e volumétrica).
    pub fog_density: f32,
    /// Névoa heterogênea (ruído 3D por passo).
    pub fog_noise: bool,
    /// Densidade da névoa no poço da cachoeira.
    pub mist: f32,
    pub godrays: bool,
    pub volumetric_half_res: bool,
}

impl Default for AtmosphereSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl AtmosphereSettings {
    pub fn preset(p: Preset) -> Self {
        let l = p.level();
        Self {
            clouds_enabled: l >= Preset::Medio.level(),
            cloud_steps: p.pick([16, 24, 48, 96, 128, 192]),
            cloud_light_steps: p.pick([2, 4, 6, 8, 10, 12]),
            cloud_coverage: 0.5,
            cloud_density: 1.0,
            cloud_detail: l >= Preset::Alto.level(),
            cloud_noise_res: p.pick([32, 64, 128, 128, 256, 256]),
            cloud_wind: 15.0,
            cloud_shadows: l >= Preset::Alto.level(),
            clouds_half_res: l <= Preset::Extremo.level(),
            atmosphere_steps: p.pick([8, 12, 16, 24, 48, 64]),
            turbidity: 1.5,
            sky_cube_res: p.pick([64, 64, 128, 256, 256, 512]),
            sky_cube_interval: p.pick([30, 16, 8, 4, 2, 1]),
            sky_in_reflections: l >= Preset::Alto.level(),
            volumetric_fog: l >= Preset::Alto.level(),
            fog_steps: p.pick([8, 16, 32, 64, 128, 192]),
            fog_density: 1.0,
            fog_noise: l >= Preset::Alto.level(),
            mist: 1.0,
            godrays: l >= Preset::Alto.level(),
            volumetric_half_res: l <= Preset::Ultra.level(),
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        ui.label(egui::RichText::new("Céu").strong());
        slider_u32(
            ui,
            "Passos da atmosfera",
            &mut self.atmosphere_steps,
            4..=64,
            "Amostras de espalhamento Rayleigh/Mie por pixel de céu (e por texel do sky_cube). Custo linear por pixel.",
            Some(Load::Alu),
        );
        slider_f32(
            ui,
            "Turbidez (aerossóis)",
            &mut self.turbidity,
            0.3..=6.0,
            "Mais aerossóis: céu mais branco, halo maior em volta do sol, pôr do sol mais vermelho. Só visual (refaz as LUTs).",
            None,
        );
        slider_u32_pow2(
            ui,
            "Resolução do sky_cube",
            &mut self.sky_cube_res,
            32,
            512,
            "Cubemap do céu usado como luz ambiente e reflexo por todos os módulos. Cada atualização custa resolução² × 6 × (passos da atmosfera + nuvens).",
            Some(Load::Compute),
        );
        slider_u32(
            ui,
            "Atualizar sky_cube a cada (quadros)",
            &mut self.sky_cube_interval,
            1..=60,
            "Com nuvens ligadas o sky_cube é refeito a cada N quadros porque as nuvens andam. 1 = todo quadro.",
            Some(Load::Compute),
        );
        checkbox(
            ui,
            "Céu completo nos reflexos",
            &mut self.sky_in_reflections,
            "Os reflexos da água e do espelho fazem o raymarch do céu (metade dos passos) e das nuvens (todos os passos) em vez de ler o sky_cube.",
            Some(Load::Alu),
        );

        ui.add_space(4.0);
        ui.label(egui::RichText::new("Nuvens").strong());
        checkbox(
            ui,
            "Nuvens volumétricas",
            &mut self.clouds_enabled,
            "Raymarch de nuvens em cada pixel de céu (e no sky_cube).",
            Some(Load::Alu),
        );
        ui.add_enabled_ui(self.clouds_enabled, |ui| {
            slider_u32(
                ui,
                "Passos das nuvens",
                &mut self.cloud_steps,
                8..=256,
                "Amostras de densidade por raio de céu (clima 2D + ruído 3D em cada uma). Custo linear por pixel de céu.",
                Some(Load::Texture),
            );
            slider_u32(
                ui,
                "Passos de luz",
                &mut self.cloud_light_steps,
                2..=16,
                "Amostras em direção ao sol para cada amostra dentro da nuvem (auto-sombra). Multiplica o custo dentro das nuvens.",
                Some(Load::Texture),
            );
            checkbox(
                ui,
                "Erosão de detalhe",
                &mut self.cloud_detail,
                "Segunda textura 3D (Worley) que esculpe as bordas: +1 leitura 3D por amostra dentro da nuvem.",
                Some(Load::Texture),
            );
            slider_u32_pow2(
                ui,
                "Resolução do ruído 3D",
                &mut self.cloud_noise_res,
                32,
                256,
                "Textura 3D de forma (N³ RGBA8; 256³ = 64 MB, gerada por compute). Mais VRAM e pior acerto de cache de textura.",
                Some(Load::Vram),
            );
            checkbox(
                ui,
                "Nuvens em meia resolução",
                &mut self.clouds_half_res,
                "Raymarch das nuvens da câmera principal em 1/4 dos pixels (com acumulação temporal). Desligado = resolução cheia, 4× os raios.",
                Some(Load::Alu),
            );
            checkbox(
                ui,
                "Sombra das nuvens",
                &mut self.cloud_shadows,
                "Mapa de transmitância das nuvens até o sol (compute 512² todo quadro), usado nos feixes da névoa volumétrica.",
                Some(Load::Compute),
            );
            slider_f32(
                ui,
                "Cobertura",
                &mut self.cloud_coverage,
                0.0..=1.0,
                "Quanto do céu tem nuvem. Visual, mas mais nuvem = mais amostras caras (luz + detalhe).",
                None,
            );
            slider_f32(ui, "Densidade das nuvens", &mut self.cloud_density, 0.1..=4.0, "Opacidade das nuvens. Visual.", None);
            slider_f32(ui, "Vento (m/s)", &mut self.cloud_wind, 0.0..=80.0, "Velocidade das nuvens. Visual.", None);
        });

        ui.add_space(4.0);
        ui.label(egui::RichText::new("Névoa").strong());
        slider_f32(
            ui,
            "Densidade da névoa",
            &mut self.fog_density,
            0.0..=4.0,
            "Multiplica a névoa analítica de todos os módulos e a volumétrica. Visual.",
            None,
        );
        checkbox(
            ui,
            "Névoa volumétrica",
            &mut self.volumetric_fog,
            "Raymarch da câmera até a superfície em cada pixel, com luz do sol, sombras e névoa da cachoeira.",
            Some(Load::Alu),
        );
        ui.add_enabled_ui(self.volumetric_fog, |ui| {
            slider_u32(
                ui,
                "Passos da névoa",
                &mut self.fog_steps,
                8..=256,
                "Amostras por pixel no raymarch da névoa. Custo linear por pixel.",
                Some(Load::Alu),
            );
            checkbox(
                ui,
                "God rays (shadow map)",
                &mut self.godrays,
                "Lê o shadow map do sol em cada passo: feixes de luz e sombra atravessando a névoa.",
                Some(Load::Texture),
            );
            checkbox(
                ui,
                "Névoa heterogênea (ruído 3D)",
                &mut self.fog_noise,
                "+1 a 2 leituras de textura 3D por passo: névoa rolando e véu subindo da cachoeira.",
                Some(Load::Texture),
            );
            checkbox(
                ui,
                "Meia resolução",
                &mut self.volumetric_half_res,
                "Raymarch em 1/4 dos pixels + upsample bilateral. Desligado = resolução cheia (4× o trabalho).",
                Some(Load::Alu),
            );
            slider_f32(ui, "Névoa da cachoeira", &mut self.mist, 0.0..=4.0, "Densidade da névoa no poço da queda. Visual.", None);
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Constantes

const R_GROUND: f64 = 6360.0;
const R_TOP: f64 = 6460.0;
/// Iluminância do sol fora da atmosfera (unidades da cena: ~7 ao meio-dia no chão).
const SUN_E: f32 = 8.0;
const SUN_DISK_RADIUS_DEG: f32 = 0.42;
/// Radiância do disco relativa à iluminância (bloom).
const SUN_DISK_GAIN: f32 = 140.0;
const CLOUD_BOTTOM: f32 = 1500.0;
const CLOUD_TOP: f32 = 4300.0;
/// Coeficiente de extinção por unidade de densidade (1/m).
const CLOUD_SIGMA: f32 = 0.03;
const CLOUD_MAX_DIST: f32 = 60000.0;
/// Distância em que o céu recebe a névoa analítica (casa com a borda do terreno).
const SKY_HAZE_DIST: f32 = 2600.0;
/// Alcance do raymarch da névoa volumétrica (m); o resto é cauda analítica.
const FOG_MARCH_MAX: f32 = 1400.0;
const CLOUD_SHADOW_SIZE: f32 = 3200.0;
const CLOUD_SHADOW_RES: u32 = 512;
const CLOUD_SHADOW_STRENGTH: f32 = 0.85;
/// Sombra das nuvens na névoa volumétrica (mais suave: o céu acima não recebe a mesma sombra).
const CLOUD_SHADOW_FOG: f32 = 0.5;
const WEATHER_RES: u32 = 512;
const TRANS_SIZE: (u32, u32) = (256, 64);
const MS_SIZE: u32 = 32;
/// Altura da câmera na atmosfera (km) usada no modelo da CPU.
const VIEW_HEIGHT_KM: f64 = 0.1;
const GROUND_ALBEDO: Vec3 = Vec3::new(0.20, 0.19, 0.14);
/// Ambiente mínimo à noite (céu estrelado + lua implícita).
const NIGHT_SKY: Vec3 = Vec3::new(0.012, 0.020, 0.045);
/// Ganho do céu sobre o modelo físico (céu um pouco mais claro que o chão, visual de demo).
const SKY_GAIN: f32 = 1.5;

// bits de AtmoParams.flags.x (espelho de sky.wgsl)
const ATM_CLOUDS: u32 = 1;
const ATM_CLOUD_DETAIL: u32 = 2;
const ATM_GODRAYS: u32 = 4;
const ATM_FOG_NOISE: u32 = 8;
const ATM_HALF_RES: u32 = 16;
const ATM_SKY_REFL: u32 = 32;
const ATM_VOLUMETRIC: u32 = 64;
const ATM_CLOUD_SHADOW: u32 = 128;
const ATM_WATER_CLAMP: u32 = 256;

/// Blend da composição volumétrica: dst · T_extra + luz.
const BLEND_VOL: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::SrcAlpha,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::Zero,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

/// Espelho exato de `struct AtmoParams` (sky.wgsl). 272 bytes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct AtmoParams {
    rayleigh: Vec4,
    mie: Vec4,
    ozone: Vec4,
    planet: Vec4,
    sun: Vec4,
    counts: [u32; 4],
    flags: [u32; 4],
    clouds: Vec4,
    clouds2: Vec4,
    cloud_shadow: Vec4,
    fog: Vec4,
    fog2: Vec4,
    amb_top: Vec4,
    amb_bottom: Vec4,
    fog_sun: Vec4,
    vol_size: Vec4,
}

// ---------------------------------------------------------------------------------------------
// Modelo de atmosfera na CPU (mesmas constantes da GPU) para os Globals

#[derive(Clone, Copy, Debug)]
struct AtmoModel {
    rayleigh: DVec3,
    rayleigh_h: f64,
    mie_s: f64,
    mie_e: f64,
    mie_h: f64,
    mie_g: f64,
    ozone: DVec3,
    ozone_c: f64,
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn smoothstep64(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

fn luminance(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// Interseção raio × esfera centrada na origem (near, far) ou None.
fn ray_sphere(ro: DVec3, rd: DVec3, radius: f64) -> Option<(f64, f64)> {
    let b = ro.dot(rd);
    let c = ro.length_squared() - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    Some((-b - s, -b + s))
}

impl AtmoModel {
    fn new(turbidity: f32) -> Self {
        let t = turbidity.clamp(0.05, 10.0) as f64;
        Self {
            rayleigh: DVec3::new(5.802e-3, 13.558e-3, 33.1e-3),
            rayleigh_h: 8.0,
            mie_s: 3.996e-3 * t,
            mie_e: 4.40e-3 * t,
            mie_h: 1.2,
            mie_g: 0.8,
            ozone: DVec3::new(0.650e-3, 1.881e-3, 0.085e-3),
            ozone_c: 25.0,
        }
    }

    fn gpu_params(&self) -> (Vec4, Vec4, Vec4) {
        (
            self.rayleigh.as_vec3().extend(self.rayleigh_h as f32),
            Vec4::new(self.mie_s as f32, self.mie_e as f32, self.mie_h as f32, self.mie_g as f32),
            self.ozone.as_vec3().extend(self.ozone_c as f32),
        )
    }

    fn densities(&self, h: f64) -> (f64, f64, f64) {
        let h = h.max(0.0);
        let dr = (-h / self.rayleigh_h).exp();
        let dm = (-h / self.mie_h).exp();
        let doz = (1.0 - (h - self.ozone_c).abs() / 15.0).max(0.0);
        (dr, dm, doz)
    }

    fn extinction(&self, h: f64) -> DVec3 {
        let (dr, dm, doz) = self.densities(h);
        self.rayleigh * dr + DVec3::splat(self.mie_e * dm) + self.ozone * doz
    }
}

const CPU_TW: usize = 64;
const CPU_TH: usize = 32;
const CPU_MS: usize = 16;

fn hg64(c: f64, g: f64) -> f64 {
    let g2 = g * g;
    (1.0 - g2) / (4.0 * std::f64::consts::PI * (1.0 + g2 - 2.0 * g * c).max(1e-4).powf(1.5))
}

/// Espelho na CPU do que a GPU faz: LUT de transmitância (mesma parametrização), coluna de
/// multi-espalhamento para o sol atual e raymarch do céu. Dá cor de névoa = horizonte da GPU.
struct CpuAtmo {
    model: AtmoModel,
    trans: Vec<DVec3>,
}

impl CpuAtmo {
    fn new(model: AtmoModel) -> Self {
        let h = (R_TOP * R_TOP - R_GROUND * R_GROUND).sqrt();
        let mut trans = vec![DVec3::ONE; CPU_TW * CPU_TH];
        for j in 0..CPU_TH {
            for i in 0..CPU_TW {
                let x_mu = i as f64 / (CPU_TW - 1) as f64;
                let x_r = j as f64 / (CPU_TH - 1) as f64;
                let rho = h * x_r;
                let r = (rho * rho + R_GROUND * R_GROUND).sqrt();
                let d_min = R_TOP - r;
                let d_max = rho + h;
                let d = d_min + x_mu * (d_max - d_min);
                let mu = if d > 1e-6 { ((h * h - rho * rho - d * d) / (2.0 * r * d)).clamp(-1.0, 1.0) } else { 1.0 };
                let ro = DVec3::new(0.0, r, 0.0);
                let rd = DVec3::new((1.0 - mu * mu).max(0.0).sqrt(), mu, 0.0);
                let t_top = ray_sphere(ro, rd, R_TOP).map_or(0.0, |t| t.1.max(0.0));
                let n = 40;
                let dt = t_top / n as f64;
                let mut tau = DVec3::ZERO;
                for k in 0..n {
                    let p = ro + rd * ((k as f64 + 0.5) * dt);
                    tau += model.extinction(p.length() - R_GROUND) * dt;
                }
                trans[j * CPU_TW + i] = DVec3::new((-tau.x).exp(), (-tau.y).exp(), (-tau.z).exp());
            }
        }
        Self { model, trans }
    }

    fn trans(&self, r: f64, mu: f64) -> DVec3 {
        let h = (R_TOP * R_TOP - R_GROUND * R_GROUND).sqrt();
        let rho = ((r - R_GROUND) * (r + R_GROUND)).max(0.0).sqrt();
        let disc = r * r * (mu * mu - 1.0) + R_TOP * R_TOP;
        let d = (-r * mu + disc.max(0.0).sqrt()).max(0.0);
        let d_min = R_TOP - r;
        let d_max = rho + h;
        let x_mu = ((d - d_min) / (d_max - d_min).max(1e-6)).clamp(0.0, 1.0);
        let x_r = (rho / h).clamp(0.0, 1.0);
        let fx = x_mu * (CPU_TW - 1) as f64;
        let fy = x_r * (CPU_TH - 1) as f64;
        let x0 = (fx.floor() as usize).min(CPU_TW - 2);
        let y0 = (fy.floor() as usize).min(CPU_TH - 2);
        let tx = fx - x0 as f64;
        let ty = fy - y0 as f64;
        let at = |x: usize, y: usize| self.trans[y * CPU_TW + x];
        let a = at(x0, y0).lerp(at(x0 + 1, y0), tx);
        let b = at(x0, y0 + 1).lerp(at(x0 + 1, y0 + 1), tx);
        a.lerp(b, ty)
    }

    fn sun_trans(&self, r: f64, mu_s: f64) -> DVec3 {
        let sin_h = R_GROUND / r;
        let cos_h = -(1.0 - sin_h * sin_h).max(0.0).sqrt();
        let vis = smoothstep64(-0.006, 0.006, mu_s - cos_h);
        if vis <= 0.0 { DVec3::ZERO } else { self.trans(r, mu_s) * vis }
    }

    /// Ψ_ms(h) para o sol com cosseno zenital `mu_s` (como a LUT da GPU, 64 direções × 20 passos).
    fn ms_column(&self, mu_s: f64) -> Vec<DVec3> {
        let sun = DVec3::new(0.0, mu_s, (1.0 - mu_s * mu_s).max(0.0).sqrt());
        let iso = 1.0 / (4.0 * std::f64::consts::PI);
        let albedo = DVec3::new(0.10, 0.11, 0.08);
        (0..CPU_MS)
            .map(|k| {
                let hgt = 0.01 + k as f64 / (CPU_MS - 1) as f64 * (R_TOP - R_GROUND - 0.02);
                let ro = DVec3::new(0.0, R_GROUND + hgt, 0.0);
                let mut l_sum = DVec3::ZERO;
                let mut f_sum = DVec3::ZERO;
                for jj in 0..8 {
                    for ii in 0..8 {
                        let theta = std::f64::consts::TAU * (ii as f64 + 0.5) / 8.0;
                        let phi = (1.0 - 2.0 * (jj as f64 + 0.5) / 8.0).acos();
                        let rd = DVec3::new(theta.cos() * phi.sin(), phi.cos(), theta.sin() * phi.sin());
                        let Some((_, t_top)) = ray_sphere(ro, rd, R_TOP) else { continue };
                        let mut t_max = t_top;
                        let gnd = ray_sphere(ro, rd, R_GROUND).filter(|g| g.0 > 0.0);
                        if let Some(g) = gnd {
                            t_max = g.0;
                        }
                        let n = 20;
                        let dt = t_max / n as f64;
                        let mut thr = DVec3::ONE;
                        for s in 0..n {
                            let p = ro + rd * ((s as f64 + 0.3) * dt);
                            let r = p.length();
                            let hh = r - R_GROUND;
                            let (dr, dm, _) = self.model.densities(hh);
                            let scat = self.model.rayleigh * dr + DVec3::splat(self.model.mie_s * dm);
                            let ext = self.model.extinction(hh).max(DVec3::splat(1e-9));
                            let tr = DVec3::new((-ext.x * dt).exp(), (-ext.y * dt).exp(), (-ext.z * dt).exp());
                            let ts = self.sun_trans(r, p.dot(sun) / r);
                            let sv = scat * ts * iso;
                            l_sum += thr * (sv - sv * tr) / ext;
                            f_sum += thr * (scat - scat * tr) / ext;
                            thr *= tr;
                        }
                        if gnd.is_some() {
                            let p = ro + rd * t_max;
                            let mu_g = p.normalize().dot(sun);
                            l_sum += thr * self.trans(R_GROUND, mu_g) * mu_g.max(0.0) * albedo / std::f64::consts::PI;
                        }
                    }
                }
                let l = l_sum / 64.0;
                let f = f_sum / 64.0;
                l / (DVec3::ONE - f).max(DVec3::splat(1e-3))
            })
            .collect()
    }

    fn ms_at(col: &[DVec3], r: f64) -> DVec3 {
        let u = ((r - R_GROUND) / (R_TOP - R_GROUND)).clamp(0.0, 1.0) * (CPU_MS - 1) as f64;
        let i = (u.floor() as usize).min(CPU_MS - 2);
        col[i].lerp(col[i + 1], u - i as f64)
    }

    /// Radiância do céu (por unidade de iluminância), igual ao `atm_sky` da GPU.
    fn sky(&self, col: &[DVec3], r0: f64, rd: DVec3, sun: DVec3) -> DVec3 {
        let ro = DVec3::new(0.0, r0, 0.0);
        let Some((_, t_top)) = ray_sphere(ro, rd, R_TOP) else { return DVec3::ZERO };
        let mut t_max = t_top;
        if let Some((g0, _)) = ray_sphere(ro, rd, R_GROUND) {
            if g0 > 0.0 {
                t_max = g0;
            }
        }
        let c = rd.dot(sun);
        let ph_r = 3.0 / (16.0 * std::f64::consts::PI) * (1.0 + c * c);
        let g = self.model.mie_g;
        let g2 = g * g;
        let ph_m = 3.0 / (8.0 * std::f64::consts::PI) * (1.0 - g2) / (2.0 + g2) * (1.0 + c * c)
            / (1.0 + g2 - 2.0 * g * c).max(1e-4).powf(1.5);
        let n = 24;
        let mut l = DVec3::ZERO;
        let mut thr = DVec3::ONE;
        let mut t_prev = 0.0;
        for i in 0..n {
            let x = (i as f64 + 1.0) / n as f64;
            let t_next = t_max * x * x;
            let dt = t_next - t_prev;
            let t = t_prev + dt * 0.3;
            t_prev = t_next;
            let p = ro + rd * t;
            let r = p.length();
            let h = r - R_GROUND;
            let (dr, dm, _) = self.model.densities(h);
            let sr = self.model.rayleigh * dr;
            let sm = self.model.mie_s * dm;
            let ext = self.model.extinction(h).max(DVec3::splat(1e-9));
            let ts = self.sun_trans(r, p.dot(sun) / r);
            let s = (sr * ph_r + DVec3::splat(sm * ph_m)) * ts + (sr + DVec3::splat(sm)) * Self::ms_at(col, r);
            let tr = DVec3::new((-ext.x * dt).exp(), (-ext.y * dt).exp(), (-ext.z * dt).exp());
            l += thr * (s - s * tr) / ext;
            thr *= tr;
        }
        l
    }
}

/// Luz derivada do modelo para uma posição do sol.
#[derive(Clone, Copy, Debug, Default)]
struct SkyLight {
    /// Radiância do sol no chão (rgb).
    sun: Vec3,
    /// Radiância média do céu ponderada por cosseno (irradiância / π).
    sky_avg: Vec3,
    /// Radiância média do hemisfério superior.
    sky_mean: Vec3,
    /// Radiância média no horizonte (todas as direções): cor da névoa analítica.
    horizon: Vec3,
}

fn sky_light(atmo: &CpuAtmo, sun_dir: Vec3, elevation_deg: f32) -> SkyLight {
    let sun = sun_dir.as_dvec3().normalize();
    let r0 = R_GROUND + VIEW_HEIGHT_KM;
    let sun_rad = atmo.sun_trans(r0, sun.y).as_vec3() * SUN_E;
    let col = atmo.ms_column(sun.y);
    let e = SUN_E * SKY_GAIN;
    let mut cos_sum = Vec3::ZERO;
    let mut cos_w = 0.0f32;
    let mut mean_sum = Vec3::ZERO;
    let mut mean_w = 0.0f32;
    let zen = 6;
    let az = 8;
    for k in 0..zen {
        let theta = (k as f64 + 0.5) / zen as f64 * std::f64::consts::FRAC_PI_2;
        for j in 0..az {
            let phi = (j as f64 + 0.5) / az as f64 * std::f64::consts::TAU;
            let d = DVec3::new(theta.sin() * phi.cos(), theta.cos(), theta.sin() * phi.sin());
            let l = atmo.sky(&col, r0, d, sun).as_vec3() * e;
            let wc = (theta.cos() * theta.sin()) as f32;
            let wm = theta.sin() as f32;
            cos_sum += l * wc;
            cos_w += wc;
            mean_sum += l * wm;
            mean_w += wm;
        }
    }
    let mut horizon = Vec3::ZERO;
    let el = 3.0f64.to_radians();
    for j in 0..az {
        let phi = (j as f64 + 0.5) / az as f64 * std::f64::consts::TAU;
        let d = DVec3::new(el.cos() * phi.cos(), el.sin(), el.cos() * phi.sin());
        horizon += atmo.sky(&col, r0, d, sun).as_vec3() * e;
    }
    horizon /= az as f32;
    let night = smoothstep(-2.0, -7.0, elevation_deg);
    let floor = NIGHT_SKY * night.max(0.15 * smoothstep(4.0, -4.0, elevation_deg));
    SkyLight {
        sun: sun_rad,
        sky_avg: cos_sum / cos_w.max(1e-6) + floor,
        sky_mean: mean_sum / mean_w.max(1e-6) + floor,
        horizon: horizon + floor * 1.5,
    }
}

// ---------------------------------------------------------------------------------------------
// Recursos de GPU

struct Layouts {
    g2_main: wgpu::BindGroupLayout,
    g2_params: wgpu::BindGroupLayout,
    g2_lut: wgpu::BindGroupLayout,
    g2_clouds: wgpu::BindGroupLayout,
    g3_trans: wgpu::BindGroupLayout,
    g3_ms: wgpu::BindGroupLayout,
    g3_sky: wgpu::BindGroupLayout,
    g3_base: wgpu::BindGroupLayout,
    g3_detail: wgpu::BindGroupLayout,
    g3_weather: wgpu::BindGroupLayout,
    g3_shadow: wgpu::BindGroupLayout,
    g3_comp: wgpu::BindGroupLayout,
    g3_cloudmap: wgpu::BindGroupLayout,
    g3_skymap: wgpu::BindGroupLayout,
}

struct Pipelines {
    sky: wgpu::RenderPipeline,
    vol_march: wgpu::RenderPipeline,
    vol_composite: wgpu::RenderPipeline,
    trans: wgpu::ComputePipeline,
    ms: wgpu::ComputePipeline,
    sky_cube: wgpu::ComputePipeline,
    base: wgpu::ComputePipeline,
    detail: wgpu::ComputePipeline,
    weather: wgpu::ComputePipeline,
    shadow: wgpu::ComputePipeline,
    cloud_map: wgpu::ComputePipeline,
}

struct Tex {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
}

struct SkyCube {
    res: u32,
    texture: wgpu::Texture,
    bg3: wgpu::BindGroup,
    chain: MipChain,
}

struct NoiseTex {
    res: u32,
    detail_res: u32,
    base: Tex,
    detail: Tex,
    bg3_base: wgpu::BindGroup,
    bg3_detail: wgpu::BindGroup,
}

/// Mapa de nuvens da Main (ping-pong para a acumulação temporal).
struct CloudMap {
    size: (u32, u32),
    targets_gen: u64,
    /// Textura com o resultado mais recente (lida pelo draw_sky).
    cur: usize,
    tex: [Tex; 2],
    /// [i] escreve tex[i] e lê o histórico tex[1 - i].
    bg_compute: [wgpu::BindGroup; 2],
    /// [i] lê tex[i] no draw_sky.
    bg_sky: [wgpu::BindGroup; 2],
}

struct VolTargets {
    size: (u32, u32),
    targets_gen: u64,
    color: Tex,
    dist: Tex,
    bg3: wgpu::BindGroup,
}

struct Res {
    layouts: Layouts,
    pipes: Pipelines,
    params: wgpu::Buffer,
    sampler_repeat: wgpu::Sampler,
    sampler_clamp: wgpu::Sampler,
    transmittance: Tex,
    multiscatter: Tex,
    weather: Tex,
    cloud_shadow: Tex,
    bg3_trans: wgpu::BindGroup,
    bg3_ms: wgpu::BindGroup,
    bg3_weather: wgpu::BindGroup,
    bg3_shadow: wgpu::BindGroup,
    bg2_params: wgpu::BindGroup,
    bg2_lut: wgpu::BindGroup,
    noise: NoiseTex,
    bg2_clouds: wgpu::BindGroup,
    bg2_main: wgpu::BindGroup,
    sky: SkyCube,
    bg3_sky_dummy: wgpu::BindGroup,
}

fn bind_group(gpu: &Gpu, label: &str, layout: &wgpu::BindGroupLayout, entries: &[(u32, wgpu::BindingResource<'_>)]) -> wgpu::BindGroup {
    let e: Vec<wgpu::BindGroupEntry> =
        entries.iter().map(|(b, r)| wgpu::BindGroupEntry { binding: *b, resource: r.clone() }).collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &e })
}

fn tex2d(gpu: &Gpu, label: &str, size: (u32, u32), format: wgpu::TextureFormat, usage: wgpu::TextureUsages) -> Tex {
    let texture = gpu.texture_2d(label, size, format, 1, usage);
    let view = gpu::full_view(&texture, wgpu::TextureViewDimension::D2, label);
    Tex { texture, view }
}

fn tex3d(gpu: &Gpu, label: &str, n: u32) -> Tex {
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: n },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let view = gpu::full_view(&texture, wgpu::TextureViewDimension::D3, label);
    Tex { texture, view }
}

fn storage(b: u32, format: wgpu::TextureFormat, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    entry::storage_texture(b, format, wgpu::StorageTextureAccess::WriteOnly, dim)
}

fn create_layouts(gpu: &Gpu) -> Layouts {
    use wgpu::TextureFormat as F;
    use wgpu::TextureViewDimension as D;
    let filt = wgpu::SamplerBindingType::Filtering;
    let uni = entry::uniform(0);
    let trans = entry::texture(1, D::D2, true);
    let ms = entry::texture(2, D::D2, true);
    let base = entry::texture(3, D::D3, true);
    let detail = entry::texture(4, D::D3, true);
    let weather = entry::texture(5, D::D2, true);
    let shadow = entry::texture(6, D::D2, true);
    let s_rep = entry::sampler(7, filt);
    let s_clamp = entry::sampler(8, filt);
    Layouts {
        g2_main: pipeline::bind_group_layout(gpu, "atmo g2 main", &[uni, trans, ms, base, detail, weather, shadow, s_rep, s_clamp]),
        g2_params: pipeline::bind_group_layout(gpu, "atmo g2 params", &[uni]),
        g2_lut: pipeline::bind_group_layout(gpu, "atmo g2 lut", &[uni, trans, s_clamp]),
        g2_clouds: pipeline::bind_group_layout(gpu, "atmo g2 clouds", &[uni, base, detail, weather, s_rep]),
        g3_trans: pipeline::bind_group_layout(gpu, "atmo g3 trans", &[storage(0, F::Rgba16Float, D::D2)]),
        g3_ms: pipeline::bind_group_layout(gpu, "atmo g3 ms", &[storage(1, F::Rgba16Float, D::D2)]),
        g3_sky: pipeline::bind_group_layout(gpu, "atmo g3 sky", &[storage(2, SKY_CUBE_FORMAT, D::D2Array)]),
        g3_base: pipeline::bind_group_layout(gpu, "atmo g3 base", &[storage(3, F::Rgba8Unorm, D::D3)]),
        g3_detail: pipeline::bind_group_layout(gpu, "atmo g3 detail", &[storage(4, F::Rgba8Unorm, D::D3)]),
        g3_weather: pipeline::bind_group_layout(gpu, "atmo g3 weather", &[storage(5, F::Rgba8Unorm, D::D2)]),
        g3_shadow: pipeline::bind_group_layout(gpu, "atmo g3 shadow", &[storage(6, F::Rgba8Unorm, D::D2)]),
        g3_comp: pipeline::bind_group_layout(gpu, "atmo g3 comp", &[entry::texture(10, D::D2, false), entry::texture(11, D::D2, false)]),
        g3_cloudmap: pipeline::bind_group_layout(gpu, "atmo g3 cloudmap", &[storage(7, F::Rgba16Float, D::D2), entry::texture(8, D::D2, true)]),
        g3_skymap: pipeline::bind_group_layout(gpu, "atmo g3 skymap", &[entry::texture(9, D::D2, true)]),
    }
}

fn create_pipelines(gpu: &Gpu, shared: &crate::shared::SharedResources, l: &Layouts) -> Pipelines {
    let module = shader::create_parts(
        gpu,
        "atmosphere",
        &[
            include_str!("../../shaders/sky.wgsl"),
            include_str!("../../shaders/clouds.wgsl"),
            include_str!("../../shaders/volumetrics.wgsl"),
        ],
    );
    let g0 = &shared.group0_layout;

    let extra = [&l.g2_main, &l.g3_skymap];
    let mut gp = GeometryPipeline::new("atmosphere sky", &module, "vs_sky", "fs_sky").extra(&extra).cull(None);
    gp.depth_write = false;
    let sky = gp.build(gpu, shared);

    let march_layout = pipeline::scene_layout(gpu, shared, "atmo vol march", &[&l.g2_main]);
    let vol_march = shader::checked(gpu, "pipeline 'atmo vol march'", || {
        gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("atmo vol march"),
            layout: Some(&march_layout),
            vertex: wgpu::VertexState {
                module: &module,
                entry_point: Some("vs_vol"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &module,
                entry_point: Some("fs_vol_march"),
                compilation_options: Default::default(),
                targets: &[
                    Some(wgpu::ColorTargetState { format: HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
            }),
            multiview_mask: None,
            cache: None,
        })
    });
    let comp_layout = pipeline::scene_layout(gpu, shared, "atmo vol composite", &[&l.g2_main, &l.g3_comp]);
    let vol_composite = pipeline::fullscreen_pipeline(
        gpu,
        "atmo vol composite",
        &module,
        "vs_vol",
        "fs_vol_composite",
        &comp_layout,
        HDR_FORMAT,
        Some(BLEND_VOL),
    );

    let cp = |label: &str, entry: &str, groups: &[Option<&wgpu::BindGroupLayout>]| {
        let layout = pipeline::layout(gpu, label, groups);
        pipeline::compute_pipeline(gpu, label, &module, entry, &layout)
    };
    Pipelines {
        sky,
        vol_march,
        vol_composite,
        trans: cp("atmo transmittance", "cs_transmittance", &[None, None, Some(&l.g2_params), Some(&l.g3_trans)]),
        ms: cp("atmo multiscatter", "cs_multiscatter", &[None, None, Some(&l.g2_lut), Some(&l.g3_ms)]),
        sky_cube: cp("atmo sky cube", "cs_sky_cube", &[Some(g0), None, Some(&l.g2_main), Some(&l.g3_sky)]),
        base: cp("atmo cloud base", "cs_cloud_base", &[None, None, None, Some(&l.g3_base)]),
        detail: cp("atmo cloud detail", "cs_cloud_detail", &[None, None, None, Some(&l.g3_detail)]),
        weather: cp("atmo cloud weather", "cs_cloud_weather", &[None, None, None, Some(&l.g3_weather)]),
        shadow: cp("atmo cloud shadow", "cs_cloud_shadow", &[Some(g0), None, Some(&l.g2_clouds), Some(&l.g3_shadow)]),
        cloud_map: cp("atmo cloud map", "cs_cloud_map", &[Some(g0), Some(&shared.group1_layout), Some(&l.g2_main), Some(&l.g3_cloudmap)]),
    }
}

fn create_noise(gpu: &Gpu, l: &Layouts, res: u32) -> NoiseTex {
    let detail_res = (res / 4).clamp(16, 64);
    let base = tex3d(gpu, "atmo cloud base", res);
    let detail = tex3d(gpu, "atmo cloud detail", detail_res);
    let bg3_base = bind_group(gpu, "atmo g3 base", &l.g3_base, &[(3, wgpu::BindingResource::TextureView(&base.view))]);
    let bg3_detail = bind_group(gpu, "atmo g3 detail", &l.g3_detail, &[(4, wgpu::BindingResource::TextureView(&detail.view))]);
    NoiseTex { res, detail_res, base, detail, bg3_base, bg3_detail }
}

fn create_sky_cube(gpu: &Gpu, l: &Layouts, mipgen: &pipeline::MipGen, res: u32) -> SkyCube {
    let texture = gpu.texture_layers(
        "atmo sky_cube",
        (res, res),
        6,
        SKY_CUBE_FORMAT,
        gpu::mip_count(res, res),
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let storage_view = gpu::mip_view(&texture, 0, wgpu::TextureViewDimension::D2Array, "atmo sky_cube storage");
    let bg3 = bind_group(gpu, "atmo g3 sky", &l.g3_sky, &[(2, wgpu::BindingResource::TextureView(&storage_view))]);
    let chain = mipgen.chain(gpu, &texture, 0..6);
    SkyCube { res, texture, bg3, chain }
}

/// Bind groups do group 2 que apontam para as texturas de ruído (refeitos quando elas mudam).
fn create_g2(
    gpu: &Gpu,
    l: &Layouts,
    params: &wgpu::Buffer,
    trans: &Tex,
    ms: &Tex,
    noise: &NoiseTex,
    weather: &Tex,
    shadow: &Tex,
    rep: &wgpu::Sampler,
    clamp: &wgpu::Sampler,
) -> (wgpu::BindGroup, wgpu::BindGroup) {
    use wgpu::BindingResource as R;
    let clouds = bind_group(
        gpu,
        "atmo g2 clouds",
        &l.g2_clouds,
        &[
            (0, params.as_entire_binding()),
            (3, R::TextureView(&noise.base.view)),
            (4, R::TextureView(&noise.detail.view)),
            (5, R::TextureView(&weather.view)),
            (7, R::Sampler(rep)),
        ],
    );
    let main = bind_group(
        gpu,
        "atmo g2 main",
        &l.g2_main,
        &[
            (0, params.as_entire_binding()),
            (1, R::TextureView(&trans.view)),
            (2, R::TextureView(&ms.view)),
            (3, R::TextureView(&noise.base.view)),
            (4, R::TextureView(&noise.detail.view)),
            (5, R::TextureView(&weather.view)),
            (6, R::TextureView(&shadow.view)),
            (7, R::Sampler(rep)),
            (8, R::Sampler(clamp)),
        ],
    );
    (clouds, main)
}

// ---------------------------------------------------------------------------------------------
// Módulo

pub struct Atmosphere {
    res: Option<Res>,
    vol: Option<VolTargets>,
    cmap: Option<CloudMap>,
    /// Histórico do mapa de nuvens inválido (settings/tamanho mudaram).
    cmap_reset: bool,
    /// Quadros acumulados no histórico das nuvens.
    cmap_frames: u32,
    last_cam: Option<Vec3>,
    applied: Option<AtmosphereSettings>,
    luts_dirty: bool,
    noise_dirty: bool,
    sky_dirty: bool,
    sky_sun: Option<Vec3>,
    light_key: Option<(Vec3, u32)>,
    light: SkyLight,
    cpu: Option<(u32, CpuAtmo)>,
    dispatches: u32,
    post_draws: u32,
    draws: Cell<u32>,
}

impl Atmosphere {
    pub fn new() -> Self {
        Self {
            res: None,
            vol: None,
            cmap: None,
            cmap_reset: true,
            cmap_frames: 0,
            last_cam: None,
            applied: None,
            luts_dirty: true,
            noise_dirty: true,
            sky_dirty: true,
            sky_sun: None,
            light_key: None,
            light: SkyLight::default(),
            cpu: None,
            dispatches: 0,
            post_draws: 0,
            draws: Cell::new(0),
        }
    }

    fn create(&mut self, cx: &mut PrepareCx, a: &AtmosphereSettings) {
        let gpu = cx.gpu;
        use wgpu::TextureFormat as F;
        use wgpu::TextureUsages as U;
        let layouts = create_layouts(gpu);
        let pipes = create_pipelines(gpu, cx.shared, &layouts);
        let params = gpu.uniform_buffer("atmo params", &AtmoParams::default());
        let sampler_repeat = gpu.sampler("atmo repeat", wgpu::AddressMode::Repeat, wgpu::FilterMode::Linear, 1);
        let sampler_clamp = gpu.sampler("atmo clamp", wgpu::AddressMode::ClampToEdge, wgpu::FilterMode::Linear, 1);
        let lut_usage = U::TEXTURE_BINDING | U::STORAGE_BINDING;
        let transmittance = tex2d(gpu, "atmo transmittance", TRANS_SIZE, F::Rgba16Float, lut_usage);
        let multiscatter = tex2d(gpu, "atmo multiscatter", (MS_SIZE, MS_SIZE), F::Rgba16Float, lut_usage);
        let weather = tex2d(gpu, "atmo weather", (WEATHER_RES, WEATHER_RES), F::Rgba8Unorm, lut_usage);
        let cloud_shadow = tex2d(gpu, "atmo cloud shadow", (CLOUD_SHADOW_RES, CLOUD_SHADOW_RES), F::Rgba8Unorm, lut_usage);
        use wgpu::BindingResource as R;
        let bg3_trans = bind_group(gpu, "atmo g3 trans", &layouts.g3_trans, &[(0, R::TextureView(&transmittance.view))]);
        let bg3_ms = bind_group(gpu, "atmo g3 ms", &layouts.g3_ms, &[(1, R::TextureView(&multiscatter.view))]);
        let bg3_weather = bind_group(gpu, "atmo g3 weather", &layouts.g3_weather, &[(5, R::TextureView(&weather.view))]);
        let bg3_shadow = bind_group(gpu, "atmo g3 shadow", &layouts.g3_shadow, &[(6, R::TextureView(&cloud_shadow.view))]);
        let bg2_params = bind_group(gpu, "atmo g2 params", &layouts.g2_params, &[(0, params.as_entire_binding())]);
        let bg2_lut = bind_group(
            gpu,
            "atmo g2 lut",
            &layouts.g2_lut,
            &[(0, params.as_entire_binding()), (1, R::TextureView(&transmittance.view)), (8, R::Sampler(&sampler_clamp))],
        );
        let noise = create_noise(gpu, &layouts, noise_res(a));
        let (bg2_clouds, bg2_main) = create_g2(
            gpu,
            &layouts,
            &params,
            &transmittance,
            &multiscatter,
            &noise,
            &weather,
            &cloud_shadow,
            &sampler_repeat,
            &sampler_clamp,
        );
        let sky = create_sky_cube(gpu, &layouts, cx.mipgen, sky_res(a));
        let dummy_map = tex2d(gpu, "atmo cloud map dummy", (1, 1), F::Rgba16Float, U::TEXTURE_BINDING);
        let bg3_sky_dummy = bind_group(gpu, "atmo g3 skymap dummy", &layouts.g3_skymap, &[(9, R::TextureView(&dummy_map.view))]);
        cx.shared.set_sky_cube(sky.texture.clone());
        // sombra das nuvens para quem quiser (pedido em requests/atmosphere.md: shadow_factor × t_aux0)
        cx.shared.set_aux(0, Some(cloud_shadow.view.clone()));
        self.res = Some(Res {
            layouts,
            pipes,
            params,
            sampler_repeat,
            sampler_clamp,
            transmittance,
            multiscatter,
            weather,
            cloud_shadow,
            bg3_trans,
            bg3_ms,
            bg3_weather,
            bg3_shadow,
            bg2_params,
            bg2_lut,
            noise,
            bg2_clouds,
            bg2_main,
            sky,
            bg3_sky_dummy,
        });
        self.luts_dirty = true;
        self.noise_dirty = true;
        self.sky_dirty = true;
    }

    fn params(&self, cx: &FrameCx, history_valid: bool) -> AtmoParams {
        let a = &cx.settings.atmosphere;
        let g = cx.globals;
        let (rayleigh, mie, ozone) = AtmoModel::new(a.turbidity).gpu_params();
        let elev_deg = g.sun_dir.w.to_degrees();
        let night = smoothstep(-2.0, -7.0, elev_deg);
        let mut flags = 0;
        if a.clouds_enabled {
            flags |= ATM_CLOUDS;
            if a.cloud_detail {
                flags |= ATM_CLOUD_DETAIL;
            }
            if a.cloud_shadows {
                flags |= ATM_CLOUD_SHADOW;
            }
        }
        if a.godrays {
            flags |= ATM_GODRAYS;
        }
        if a.fog_noise {
            flags |= ATM_FOG_NOISE;
        }
        if a.volumetric_half_res {
            flags |= ATM_HALF_RES;
        }
        if a.sky_in_reflections {
            flags |= ATM_SKY_REFL;
        }
        if a.volumetric_fog {
            flags |= ATM_VOLUMETRIC;
        }
        if cx.settings.water.enabled {
            flags |= ATM_WATER_CLAMP;
        }
        let cam_y = cx.views.main.camera_pos.y.max(0.0);
        let wind = Vec2::new(g.wind.x, g.wind.y).normalize_or(Vec2::X) * a.cloud_wind * cx.time as f32;
        let vol_size = self.vol.as_ref().map_or(Vec4::ONE, |v| {
            Vec4::new(v.size.0 as f32, v.size.1 as f32, 1.0 / v.size.0 as f32, 1.0 / v.size.1 as f32)
        });
        let l = &self.light;
        let amb_top = l.sky_mean;
        // base das nuvens: parte do céu + luz do sol refletida pelo chão
        let amb_bottom = l.sky_mean * 0.5 + GROUND_ALBEDO * l.sun * g.sun_dir.y.max(0.0) * std::f32::consts::FRAC_1_PI;
        AtmoParams {
            rayleigh,
            mie,
            ozone,
            planet: Vec4::new(R_GROUND as f32, R_TOP as f32, VIEW_HEIGHT_KM as f32 + cam_y * 0.001, SUN_E),
            sun: Vec4::new(SUN_DISK_RADIUS_DEG.to_radians().cos(), SUN_DISK_GAIN, SKY_GAIN, night),
            counts: [
                a.atmosphere_steps.clamp(4, 64),
                a.cloud_steps.clamp(8, 256),
                a.cloud_light_steps.clamp(2, 16),
                a.fog_steps.clamp(8, 256),
            ],
            flags: [flags, cx.frame as u32, history_valid as u32, self.cmap_frames],
            clouds: Vec4::new(CLOUD_BOTTOM, CLOUD_TOP, a.cloud_coverage.clamp(0.0, 1.0), CLOUD_SIGMA * a.cloud_density.max(0.0)),
            clouds2: Vec4::new(wind.x, wind.y, 1.0, CLOUD_MAX_DIST),
            cloud_shadow: Vec4::new(0.0, 0.0, CLOUD_SHADOW_SIZE, CLOUD_SHADOW_FOG),
            fog: Vec4::new(g.fog_params.x, g.fog_params.y, g.fog_params.z, FOG_MARCH_MAX),
            fog2: Vec4::new(a.mist.max(0.0), 1.0, 0.0, SKY_HAZE_DIST),
            amb_top: amb_top.extend(1.0),
            amb_bottom: amb_bottom.extend(1.0),
            fog_sun: fog_sun_part(l.sun, g.fog_color.truncate()).extend(0.0),
            vol_size,
        }
    }
}

/// Parte do sol (isotrópica média) contida na cor da névoa analítica, limitada à própria cor.
fn fog_sun_part(sun: Vec3, fog_color: Vec3) -> Vec3 {
    (sun * (0.9 / (4.0 * std::f32::consts::PI))).min(fog_color * 0.85)
}

fn noise_res(a: &AtmosphereSettings) -> u32 {
    a.cloud_noise_res.clamp(32, 256).next_power_of_two()
}

fn sky_res(a: &AtmosphereSettings) -> u32 {
    a.sky_cube_res.clamp(32, 512).next_power_of_two()
}

impl Default for Atmosphere {
    fn default() -> Self {
        Self::new()
    }
}

impl Module for Atmosphere {
    fn name(&self) -> &'static str {
        "atmosphere"
    }

    fn prepare(&mut self, cx: &mut PrepareCx) {
        self.draws.set(0);
        self.dispatches = 0;
        self.post_draws = 0;
        let a = cx.settings.atmosphere.clone();
        if self.res.is_none() {
            self.create(cx, &a);
        }
        let gpu = cx.gpu;
        let r = self.res.as_mut().unwrap();

        // ruído 3D (resolução mudou)
        if r.noise.res != noise_res(&a) {
            r.noise = create_noise(gpu, &r.layouts, noise_res(&a));
            let (c, m) = create_g2(
                gpu,
                &r.layouts,
                &r.params,
                &r.transmittance,
                &r.multiscatter,
                &r.noise,
                &r.weather,
                &r.cloud_shadow,
                &r.sampler_repeat,
                &r.sampler_clamp,
            );
            r.bg2_clouds = c;
            r.bg2_main = m;
            self.noise_dirty = true;
        }
        // sky_cube (resolução mudou)
        if r.sky.res != sky_res(&a) {
            r.sky = create_sky_cube(gpu, &r.layouts, cx.mipgen, sky_res(&a));
            cx.shared.set_sky_cube(r.sky.texture.clone());
            self.sky_dirty = true;
        }
        // alvos volumétricos (só existem com a névoa ligada)
        if a.volumetric_fog {
            let (iw, ih) = cx.targets.internal_size;
            let size = if a.volumetric_half_res { (iw.div_ceil(2).max(1), ih.div_ceil(2).max(1)) } else { (iw, ih) };
            let stale = self.vol.as_ref().is_none_or(|v| v.size != size || v.targets_gen != cx.targets.generation);
            if stale {
                let usage = wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING;
                let color = tex2d(gpu, "atmo vol color", size, HDR_FORMAT, usage);
                let dist = tex2d(gpu, "atmo vol dist", size, wgpu::TextureFormat::R32Float, usage);
                let bg3 = bind_group(
                    gpu,
                    "atmo g3 comp",
                    &r.layouts.g3_comp,
                    &[(10, wgpu::BindingResource::TextureView(&color.view)), (11, wgpu::BindingResource::TextureView(&dist.view))],
                );
                self.vol = Some(VolTargets { size, targets_gen: cx.targets.generation, color, dist, bg3 });
            }
        } else {
            self.vol = None;
        }

        // mapa de nuvens da Main (só com nuvens ligadas)
        if a.clouds_enabled {
            let (iw, ih) = cx.targets.internal_size;
            let size = if a.clouds_half_res { (iw.div_ceil(2).max(1), ih.div_ceil(2).max(1)) } else { (iw, ih) };
            let stale = self.cmap.as_ref().is_none_or(|m| m.size != size || m.targets_gen != cx.targets.generation);
            if stale {
                use wgpu::BindingResource as R;
                let usage = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
                let tex = [
                    tex2d(gpu, "atmo cloud map 0", size, wgpu::TextureFormat::Rgba16Float, usage),
                    tex2d(gpu, "atmo cloud map 1", size, wgpu::TextureFormat::Rgba16Float, usage),
                ];
                let bc = |w: usize| {
                    bind_group(gpu, "atmo g3 cloudmap", &r.layouts.g3_cloudmap, &[(7, R::TextureView(&tex[w].view)), (8, R::TextureView(&tex[1 - w].view))])
                };
                let bs = |i: usize| bind_group(gpu, "atmo g3 skymap", &r.layouts.g3_skymap, &[(9, R::TextureView(&tex[i].view))]);
                let bg_compute = [bc(0), bc(1)];
                let bg_sky = [bs(0), bs(1)];
                self.cmap = Some(CloudMap { size, targets_gen: cx.targets.generation, cur: 0, tex, bg_compute, bg_sky });
                self.cmap_reset = true;
            }
        } else {
            self.cmap = None;
        }

        let prev = self.applied.as_ref();
        if prev.is_none_or(|p| p.turbidity != a.turbidity) {
            self.luts_dirty = true;
        }
        if prev != Some(&a) {
            self.sky_dirty = true;
            self.cmap_reset = true;
            self.applied = Some(a);
        }
    }

    fn update_globals(&mut self, cx: &GlobalsCx, g: &mut Globals) {
        let a = &cx.settings.atmosphere;
        let sun = g.sun_dir.truncate();
        let key = (sun, a.turbidity.to_bits());
        let changed = self.light_key.is_none_or(|(s, t)| t != key.1 || s.distance_squared(sun) > 1e-10);
        if changed {
            let t0 = std::time::Instant::now();
            if self.cpu.as_ref().is_none_or(|(t, _)| *t != key.1) {
                self.cpu = Some((key.1, CpuAtmo::new(AtmoModel::new(a.turbidity))));
            }
            let cpu = &self.cpu.as_ref().unwrap().1;
            self.light = sky_light(cpu, sun, g.sun_dir.w.to_degrees());
            self.light_key = Some(key);
            log::debug!(
                "atmosphere: {:.2} ms, elev {:.1}° sol {:?} céu {:?} névoa {:?}",
                t0.elapsed().as_secs_f32() * 1000.0,
                g.sun_dir.w.to_degrees(),
                self.light.sun,
                self.light.sky_avg,
                self.light.horizon
            );
        }
        let l = self.light;
        g.sun_color = l.sun.extend(luminance(l.sun));
        g.sky_ambient = l.sky_avg.extend(1.0);
        let ground = GROUND_ALBEDO * (l.sun * sun.y.max(0.0) + l.sky_avg * std::f32::consts::PI) / std::f32::consts::PI;
        g.ground_ambient = ground.extend(1.0);
        g.fog_color = l.horizon.extend(g.fog_color.w);
        g.fog_params.x *= a.fog_density.max(0.0);
        // sombra das nuvens (t_aux0): origem xz, 1/tamanho, intensidade (0 = desligada)
        g.user[2] = if a.clouds_enabled && a.cloud_shadows && self.res.is_some() {
            Vec4::new(0.0, 0.0, 1.0 / CLOUD_SHADOW_SIZE, CLOUD_SHADOW_STRENGTH)
        } else {
            Vec4::ZERO
        };
        if self.res.is_some() {
            g.quality_flags |= QUALITY_SKY_CUBE;
        }
    }

    fn compute(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        // histórico das nuvens vale se nada mudou e a câmera não saltou (corte de shot)
        let cam = cx.views.main.camera_pos;
        let jumped = self.last_cam.is_none_or(|c| c.distance(cam) > 30.0);
        let history_valid = self.cmap.is_some() && !self.cmap_reset && !jumped;
        self.last_cam = Some(cam);
        self.cmap_reset = false;
        self.cmap_frames = if history_valid { self.cmap_frames.saturating_add(1) } else { 0 };
        let params = self.params(cx, history_valid);
        let Some(r) = self.res.as_ref() else { return };
        let a = &cx.settings.atmosphere;
        let gpu = cx.gpu;
        gpu.write(&r.params, &params);
        let prof = cx.profiler;
        let mut dispatches = 0;

        if self.luts_dirty {
            let s = prof.begin(enc, "atmosphere:luts");
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("atmo luts"), timestamp_writes: None });
                pass.set_pipeline(&r.pipes.trans);
                pass.set_bind_group(2, &r.bg2_params, &[]);
                pass.set_bind_group(3, &r.bg3_trans, &[]);
                pass.dispatch_workgroups(TRANS_SIZE.0.div_ceil(8), TRANS_SIZE.1.div_ceil(8), 1);
            }
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("atmo ms"), timestamp_writes: None });
                pass.set_pipeline(&r.pipes.ms);
                pass.set_bind_group(2, &r.bg2_lut, &[]);
                pass.set_bind_group(3, &r.bg3_ms, &[]);
                pass.dispatch_workgroups(MS_SIZE.div_ceil(8), MS_SIZE.div_ceil(8), 1);
            }
            prof.end(enc, s);
            dispatches += 2;
            self.luts_dirty = false;
            self.sky_dirty = true;
        }

        if self.noise_dirty {
            let s = prof.begin(enc, "atmosphere:noise");
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("atmo noise"), timestamp_writes: None });
            let n = r.noise.res;
            pass.set_pipeline(&r.pipes.base);
            pass.set_bind_group(3, &r.noise.bg3_base, &[]);
            pass.dispatch_workgroups(n.div_ceil(4), n.div_ceil(4), n.div_ceil(4));
            let d = r.noise.detail_res;
            pass.set_pipeline(&r.pipes.detail);
            pass.set_bind_group(3, &r.noise.bg3_detail, &[]);
            pass.dispatch_workgroups(d.div_ceil(4), d.div_ceil(4), d.div_ceil(4));
            pass.set_pipeline(&r.pipes.weather);
            pass.set_bind_group(3, &r.bg3_weather, &[]);
            pass.dispatch_workgroups(WEATHER_RES.div_ceil(8), WEATHER_RES.div_ceil(8), 1);
            drop(pass);
            prof.end(enc, s);
            dispatches += 3;
            self.noise_dirty = false;
            self.sky_dirty = true;
        }

        if a.clouds_enabled && a.cloud_shadows {
            let s = prof.begin(enc, "atmosphere:cloud_shadow");
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("atmo cloud shadow"), timestamp_writes: None });
            pass.set_pipeline(&r.pipes.shadow);
            pass.set_bind_group(0, &cx.views.main.bind_group0, &[]);
            pass.set_bind_group(2, &r.bg2_clouds, &[]);
            pass.set_bind_group(3, &r.bg3_shadow, &[]);
            pass.dispatch_workgroups(CLOUD_SHADOW_RES.div_ceil(8), CLOUD_SHADOW_RES.div_ceil(8), 1);
            drop(pass);
            prof.end(enc, s);
            dispatches += 1;
        }

        if let (true, Some(m)) = (a.clouds_enabled, self.cmap.as_mut()) {
            let w = 1 - m.cur;
            let s = prof.begin(enc, "atmosphere:clouds");
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("atmo cloud map"), timestamp_writes: None });
            pass.set_pipeline(&r.pipes.cloud_map);
            cx.views.main.bind_compute(&mut pass);
            pass.set_bind_group(2, &r.bg2_main, &[]);
            pass.set_bind_group(3, &m.bg_compute[w], &[]);
            pass.dispatch_workgroups(m.size.0.div_ceil(8), m.size.1.div_ceil(8), 1);
            drop(pass);
            prof.end(enc, s);
            m.cur = w;
            dispatches += 1;
        }

        let sun = cx.sun_dir();
        let sun_moved = self.sky_sun.is_none_or(|s| s.distance_squared(sun) > 1e-8);
        let periodic = a.clouds_enabled && cx.frame % a.sky_cube_interval.max(1) as u64 == 0;
        if self.sky_dirty || sun_moved || periodic {
            let s = prof.begin(enc, "atmosphere:sky_cube");
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("atmo sky cube"), timestamp_writes: None });
                pass.set_pipeline(&r.pipes.sky_cube);
                pass.set_bind_group(0, &cx.views.main.bind_group0, &[]);
                pass.set_bind_group(2, &r.bg2_main, &[]);
                pass.set_bind_group(3, &r.sky.bg3, &[]);
                let n = r.sky.res;
                pass.dispatch_workgroups(n.div_ceil(8), n.div_ceil(8), 6);
            }
            cx.mipgen.run(gpu, enc, &r.sky.chain);
            prof.end(enc, s);
            dispatches += 1;
            self.sky_dirty = false;
            self.sky_sun = Some(sun);
        }
        self.dispatches += dispatches;
    }

    fn draw_sky(&self, _cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(r) = &self.res else { return };
        if view.is_shadow() {
            return;
        }
        pass.set_pipeline(&r.pipes.sky);
        view.bind(pass);
        pass.set_bind_group(2, &r.bg2_main, &[]);
        let map = self.cmap.as_ref().filter(|_| view.is_main()).map_or(&r.bg3_sky_dummy, |m| &m.bg_sky[m.cur]);
        pass.set_bind_group(3, map, &[]);
        pass.draw(0..3, 0..1);
        self.draws.set(self.draws.get() + 1);
    }

    fn post(&mut self, cx: &FrameCx, enc: &mut wgpu::CommandEncoder) {
        if !cx.settings.atmosphere.volumetric_fog {
            return;
        }
        let (Some(r), Some(v)) = (&self.res, &self.vol) else { return };
        let prof = cx.profiler;
        let main = &cx.views.main;
        {
            let s = prof.begin(enc, "atmosphere:fog_march");
            let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("atmo vol march"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &v.color.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &v.dist.view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                    }),
                ],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            pass.set_pipeline(&r.pipes.vol_march);
            main.bind(&mut pass);
            pass.set_bind_group(2, &r.bg2_main, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            prof.end(enc, s);
        }
        {
            let s = prof.begin(enc, "atmosphere:fog_composite");
            let mut pass = pipeline::begin_color_pass(enc, "atmo vol composite", &cx.targets.hdr.view, wgpu::LoadOp::Load);
            pass.set_pipeline(&r.pipes.vol_composite);
            main.bind(&mut pass);
            pass.set_bind_group(2, &r.bg2_main, &[]);
            pass.set_bind_group(3, &v.bg3, &[]);
            pass.draw(0..3, 0..1);
            drop(pass);
            prof.end(enc, s);
        }
        self.post_draws += 2;
    }

    fn stats(&self) -> ModuleStats {
        let draws = self.draws.get() + self.post_draws;
        let mut vram = 0u64;
        if let Some(r) = &self.res {
            let n = r.noise.res;
            let d = r.noise.detail_res;
            vram += (n as u64).pow(3) * 4 + (d as u64).pow(3) * 4;
            vram += gpu::texture_bytes(r.sky.res, r.sky.res, 6, gpu::mip_count(r.sky.res, r.sky.res), 8);
            vram += gpu::texture_bytes(TRANS_SIZE.0, TRANS_SIZE.1, 1, 1, 8) + gpu::texture_bytes(MS_SIZE, MS_SIZE, 1, 1, 8);
            vram += gpu::texture_bytes(WEATHER_RES, WEATHER_RES, 1, 1, 4);
            vram += gpu::texture_bytes(CLOUD_SHADOW_RES, CLOUD_SHADOW_RES, 1, 1, 4);
        }
        if let Some(m) = &self.cmap {
            vram += gpu::texture_bytes(m.size.0, m.size.1, 1, 1, 8) * 2;
        }
        if let Some(v) = &self.vol {
            vram += gpu::texture_bytes(v.size.0, v.size.1, 1, 1, 12);
        }
        ModuleStats { draw_calls: draws, triangles: draws as u64, dispatches: self.dispatches, vram_bytes: vram, ..Default::default() }
    }
}
