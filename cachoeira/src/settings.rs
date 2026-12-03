//! Settings agregado, presets e as configurações de orquestração (general/render/safety).
//! Cada módulo define as próprias XSettings no seu arquivo; aqui só agregamos.

use serde::{Deserialize, Serialize};

use crate::modules::atmosphere::AtmosphereSettings;
use crate::modules::materials::TextureSettings;
use crate::modules::mirror::MirrorSettings;
use crate::modules::post::PostSettings;
use crate::modules::terrain::TerrainSettings;
use crate::modules::vegetation::VegetationSettings;
use crate::modules::water::WaterSettings;
use crate::modules::waterfall::WaterfallSettings;
use crate::stress::StressSettings;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Preset {
    Baixo,
    #[serde(alias = "médio")]
    Medio,
    #[default]
    Alto,
    Ultra,
    Extremo,
    Insano,
}

impl Preset {
    pub const ALL: [Preset; 6] =
        [Preset::Baixo, Preset::Medio, Preset::Alto, Preset::Ultra, Preset::Extremo, Preset::Insano];

    /// Nome para a UI (com acento).
    pub fn label(self) -> &'static str {
        match self {
            Preset::Baixo => "Baixo",
            Preset::Medio => "Médio",
            Preset::Alto => "Alto",
            Preset::Ultra => "Ultra",
            Preset::Extremo => "Extremo",
            Preset::Insano => "Insano",
        }
    }

    /// Nome para CLI/arquivos (sem acento).
    pub fn key(self) -> &'static str {
        match self {
            Preset::Baixo => "baixo",
            Preset::Medio => "medio",
            Preset::Alto => "alto",
            Preset::Ultra => "ultra",
            Preset::Extremo => "extremo",
            Preset::Insano => "insano",
        }
    }

    pub fn parse(s: &str) -> Option<Preset> {
        let s = s.trim().to_lowercase().replace('é', "e");
        Preset::ALL.into_iter().find(|p| p.key() == s)
    }

    /// 0 = Baixo .. 5 = Insano (útil para interpolar parâmetros).
    pub fn level(self) -> usize {
        self as usize
    }

    /// Escolhe um valor da tabela pelo nível do preset.
    pub fn pick<T: Copy>(self, table: [T; 6]) -> T {
        table[self.level()]
    }
}

impl std::fmt::Display for Preset {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.label())
    }
}

// ---------------------------------------------------------------------------------------------
// General

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum CameraMode {
    Livre,
    Orbita,
    #[default]
    Cinematica,
}

impl CameraMode {
    pub fn label(self) -> &'static str {
        match self {
            CameraMode::Livre => "Livre",
            CameraMode::Orbita => "Órbita",
            CameraMode::Cinematica => "Cinemática",
        }
    }
    pub fn next(self) -> Self {
        match self {
            CameraMode::Cinematica => CameraMode::Orbita,
            CameraMode::Orbita => CameraMode::Livre,
            CameraMode::Livre => CameraMode::Cinematica,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GeneralSettings {
    /// Hora do dia (h). 16,5 h ≈ sol a 22° vindo do sudoeste.
    pub time_of_day: f32,
    /// Deslocamento do azimute do sol (graus).
    pub sun_azimuth: f32,
    pub time_scale: f32,
    pub paused: bool,
    pub camera_mode: CameraMode,
    pub wireframe: bool,
    /// Velocidade da câmera livre (m/s).
    pub camera_speed: f32,
    /// Campo de visão vertical (graus).
    pub fov_deg: f32,
    pub show_hud: bool,
}

impl Default for GeneralSettings {
    fn default() -> Self {
        Self {
            time_of_day: 16.5,
            sun_azimuth: -22.5,
            time_scale: 1.0,
            paused: false,
            camera_mode: CameraMode::Cinematica,
            wireframe: false,
            camera_speed: 20.0,
            fov_deg: 55.0,
            show_hud: true,
        }
    }
}

impl GeneralSettings {
    /// Elevação e azimute (graus) do sol a partir da hora do dia.
    pub fn sun_angles(&self) -> (f32, f32) {
        let t = ((self.time_of_day - 6.0) / 12.0).clamp(-0.15, 1.15);
        let elevation = 58.0 * (std::f32::consts::PI * t).sin();
        let azimuth = 90.0 + 180.0 * t + self.sun_azimuth;
        (elevation.max(-8.0), azimuth)
    }

    pub fn ui(&mut self, ui: &mut egui::Ui, wireframe_supported: bool) {
        slider_f32(ui, "Hora do dia", &mut self.time_of_day, 5.0..=19.5, "Move o sol (elevação e azimute juntos).", None);
        slider_f32(ui, "Azimute do sol (°)", &mut self.sun_azimuth, -180.0..=180.0, "Gira a direção do sol.", None);
        slider_f32(ui, "Velocidade do tempo", &mut self.time_scale, 0.0..=4.0, "Escala do tempo da animação (água, vento, partículas).", None);
        checkbox(ui, "Pausar tempo (P)", &mut self.paused, "Congela a animação; a GPU continua renderizando.", None);
        ui.horizontal(|ui| {
            ui.label("Câmera");
            for m in [CameraMode::Cinematica, CameraMode::Orbita, CameraMode::Livre] {
                ui.selectable_value(&mut self.camera_mode, m, m.label());
            }
        });
        slider_f32(ui, "Velocidade da câmera", &mut self.camera_speed, 1.0..=200.0, "Metros por segundo na câmera livre (roda do mouse também muda).", None);
        slider_f32(ui, "Campo de visão (°)", &mut self.fov_deg, 30.0..=100.0, "FOV vertical.", None);
        ui.add_enabled_ui(wireframe_supported, |ui| {
            checkbox(ui, "Wireframe", &mut self.wireframe, "Desenha a geometria em linhas (quem suportar). Requer POLYGON_MODE_LINE.", Some(Load::Geometry));
        });
        checkbox(ui, "HUD", &mut self.show_hud, "Mostra o HUD sobre a cena.", None);
    }
}

// ---------------------------------------------------------------------------------------------
// Render (orquestração)

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum PresentModeSetting {
    Imediato,
    Mailbox,
    #[default]
    VSync,
}

impl PresentModeSetting {
    pub fn label(self) -> &'static str {
        match self {
            PresentModeSetting::Imediato => "Imediato",
            PresentModeSetting::Mailbox => "Mailbox",
            PresentModeSetting::VSync => "VSync",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, Default)]
pub enum ReflectionDetail {
    /// Só terreno + céu.
    Baixo,
    /// Tudo exceto grama/partículas.
    #[default]
    Alto,
    /// Tudo.
    Maximo,
}

impl ReflectionDetail {
    pub fn label(self) -> &'static str {
        match self {
            ReflectionDetail::Baixo => "Baixo",
            ReflectionDetail::Alto => "Alto",
            ReflectionDetail::Maximo => "Máximo",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RenderSettings {
    pub render_scale: f32,
    pub present_mode: PresentModeSetting,
    /// 0 = sem limite.
    pub fps_cap: u32,
    pub scene_repeat: u32,
    pub shadows_enabled: bool,
    pub shadow_res: u32,
    pub shadow_cascades: u32,
    pub shadow_pcf: u32,
    pub shadow_distance: f32,
    pub water_reflection: bool,
    pub water_refl_scale: f32,
    pub mirror_reflection: bool,
    pub mirror_refl_scale: f32,
    pub cubemap_enabled: bool,
    pub cubemap_res: u32,
    pub cubemap_interval: u32,
    pub reflections_detail: ReflectionDetail,
    /// Timestamps de GPU por estágio/módulo.
    pub profiler: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl RenderSettings {
    pub fn preset(p: Preset) -> Self {
        Self {
            render_scale: p.pick([0.75, 1.0, 1.0, 1.0, 1.5, 2.0]),
            present_mode: PresentModeSetting::Imediato,
            fps_cap: 0,
            scene_repeat: p.pick([1, 1, 1, 1, 2, 2]),
            shadows_enabled: true,
            shadow_res: p.pick([1024, 2048, 2048, 4096, 4096, 8192]),
            shadow_cascades: p.pick([2, 3, 4, 4, 4, 4]),
            shadow_pcf: p.pick([0, 1, 1, 2, 3, 4]),
            shadow_distance: p.pick([250.0, 400.0, 600.0, 800.0, 1000.0, 1400.0]),
            water_reflection: true,
            water_refl_scale: p.pick([0.25, 0.5, 0.5, 0.75, 1.0, 1.0]),
            mirror_reflection: true,
            mirror_refl_scale: p.pick([0.25, 0.5, 0.75, 1.0, 1.0, 1.0]),
            cubemap_enabled: true,
            cubemap_res: p.pick([64, 128, 256, 512, 512, 1024]),
            cubemap_interval: p.pick([8, 4, 2, 1, 1, 1]),
            reflections_detail: p.pick([
                ReflectionDetail::Baixo,
                ReflectionDetail::Baixo,
                ReflectionDetail::Alto,
                ReflectionDetail::Alto,
                ReflectionDetail::Maximo,
                ReflectionDetail::Maximo,
            ]),
            profiler: true,
        }
    }

    /// Controles de renderização (escala, present, repetição, sombras).
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        slider_f32(ui, "Escala de render", &mut self.render_scale, 0.25..=2.0, "Resolução interna relativa à janela. 2,0 = supersampling 4× pixels.", Some(Load::FillRate));
        ui.horizontal(|ui| {
            ui.label("Apresentação").on_hover_text("Imediato: sem vsync (mede o máximo). VSync: trava no refresh do monitor.");
            for m in [PresentModeSetting::Imediato, PresentModeSetting::Mailbox, PresentModeSetting::VSync] {
                ui.selectable_value(&mut self.present_mode, m, m.label());
            }
        });
        slider_u32(ui, "Limite de FPS (0 = livre)", &mut self.fps_cap, 0..=480, "Limita o FPS pela CPU.", None);
        slider_u32(ui, "Repetição da cena (força bruta)", &mut self.scene_repeat, 1..=8, "Redesenha toda a geometria opaca N vezes por frame.", Some(Load::Geometry));
        checkbox(ui, "Perfilador de GPU", &mut self.profiler, "Timestamps por estágio e módulo (custo em ms).", None);
    }

    /// Controles de sombras.
    pub fn ui_shadows(&mut self, ui: &mut egui::Ui) {
        checkbox(ui, "Sombras", &mut self.shadows_enabled, "Mapas de sombra em cascata do sol.", Some(Load::Geometry));
        ui.add_enabled_ui(self.shadows_enabled, |ui| {
            slider_u32_pow2(ui, "Resolução da sombra", &mut self.shadow_res, 512, 8192, "Tamanho de cada cascata (8192² × 4 ≈ 1 GB).", Some(Load::Vram));
            slider_u32(ui, "Cascatas", &mut self.shadow_cascades, 1..=4, "Cada cascata redesenha a cena do ponto de vista do sol.", Some(Load::Geometry));
            slider_u32(ui, "Suavização PCF", &mut self.shadow_pcf, 0..=4, "Raio do filtro (amostras = (2r+1)²).", Some(Load::Texture));
            slider_f32(ui, "Distância das sombras (m)", &mut self.shadow_distance, 50.0..=2000.0, "Alcance das cascatas.", None);
        });
    }

    /// Controles de reflexos/cubemap.
    pub fn ui_reflections(&mut self, ui: &mut egui::Ui) {
        checkbox(ui, "Reflexo da água", &mut self.water_reflection, "Re-renderiza a cena espelhada no plano da água.", Some(Load::Geometry));
        ui.add_enabled_ui(self.water_reflection, |ui| {
            slider_f32(ui, "Escala do reflexo da água", &mut self.water_refl_scale, 0.25..=1.0, "Resolução do alvo de reflexo.", Some(Load::FillRate));
        });
        checkbox(ui, "Reflexo do espelho", &mut self.mirror_reflection, "Re-renderiza a cena espelhada no plano do monólito.", Some(Load::Geometry));
        ui.add_enabled_ui(self.mirror_reflection, |ui| {
            slider_f32(ui, "Escala do reflexo do espelho", &mut self.mirror_refl_scale, 0.25..=1.0, "Resolução do alvo de reflexo.", Some(Load::FillRate));
        });
        checkbox(ui, "Cubemap dinâmico", &mut self.cubemap_enabled, "6 renders extras da cena (esferas cromadas).", Some(Load::Geometry));
        ui.add_enabled_ui(self.cubemap_enabled, |ui| {
            slider_u32_pow2(ui, "Resolução do cubemap", &mut self.cubemap_res, 64, 1024, "Lado de cada face.", Some(Load::FillRate));
            slider_u32(ui, "Intervalo do cubemap (frames)", &mut self.cubemap_interval, 1..=8, "Atualiza a cada N frames.", None);
        });
        ui.horizontal(|ui| {
            ui.label("Detalhe dos reflexos").on_hover_text("Baixo: só terreno + céu. Alto: tudo exceto grama/partículas. Máximo: tudo.");
            for d in [ReflectionDetail::Baixo, ReflectionDetail::Alto, ReflectionDetail::Maximo] {
                ui.selectable_value(&mut self.reflections_detail, d, d.label());
            }
        });
    }
}

// ---------------------------------------------------------------------------------------------
// Segurança

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SafetySettings {
    /// Limite de temperatura de junção (°C).
    pub max_temp_c: f32,
    pub auto_throttle: bool,
    /// Aviso de potência (W).
    pub max_power_warn: f32,
}

impl Default for SafetySettings {
    fn default() -> Self {
        Self { max_temp_c: 95.0, auto_throttle: true, max_power_warn: 175.0 }
    }
}

impl SafetySettings {
    pub fn ui(&mut self, ui: &mut egui::Ui) {
        slider_f32(ui, "Temperatura máxima (junção, °C)", &mut self.max_temp_c, 60.0..=105.0, "Ao atingir: preset Baixo e burner desligado. +5 °C: pausa o render.", None);
        checkbox(ui, "Proteção térmica automática", &mut self.auto_throttle, "Reduz a carga sozinho ao bater o limite.", None);
        slider_f32(ui, "Aviso de potência (W)", &mut self.max_power_warn, 50.0..=400.0, "Mostra alerta acima desse consumo.", None);
    }
}

// ---------------------------------------------------------------------------------------------
// Settings agregado

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize, Default)]
#[serde(default)]
pub struct Settings {
    pub general: GeneralSettings,
    pub render: RenderSettings,
    pub terrain: TerrainSettings,
    pub textures: TextureSettings,
    pub vegetation: VegetationSettings,
    pub water: WaterSettings,
    pub mirror: MirrorSettings,
    pub waterfall: WaterfallSettings,
    pub atmosphere: AtmosphereSettings,
    pub post: PostSettings,
    pub stress: StressSettings,
    pub safety: SafetySettings,
}

impl Settings {
    /// Aplica um preset em todas as áreas de carga (mantém general e safety).
    pub fn preset(p: Preset) -> Self {
        Self {
            general: GeneralSettings::default(),
            render: RenderSettings::preset(p),
            terrain: TerrainSettings::preset(p),
            textures: TextureSettings::preset(p),
            vegetation: VegetationSettings::preset(p),
            water: WaterSettings::preset(p),
            mirror: MirrorSettings::preset(p),
            waterfall: WaterfallSettings::preset(p),
            atmosphere: AtmosphereSettings::preset(p),
            post: PostSettings::preset(p),
            stress: StressSettings::preset(p),
            safety: SafetySettings::default(),
        }
    }

    /// Troca o preset mantendo general, safety e present mode/fps cap.
    pub fn apply_preset(&mut self, p: Preset) {
        let mut n = Self::preset(p);
        n.general = self.general.clone();
        n.safety = self.safety.clone();
        n.render.present_mode = self.render.present_mode;
        n.render.fps_cap = self.render.fps_cap;
        n.render.profiler = self.render.profiler;
        *self = n;
    }

    /// Qual preset bate exatamente com as configurações de carga atuais (None = Personalizado).
    pub fn matching_preset(&self) -> Option<Preset> {
        Preset::ALL.into_iter().find(|&p| {
            let mut n = Self::preset(p);
            n.general = self.general.clone();
            n.safety = self.safety.clone();
            n.render.present_mode = self.render.present_mode;
            n.render.fps_cap = self.render.fps_cap;
            n.render.profiler = self.render.profiler;
            &n == self
        })
    }

    pub fn to_json(&self) -> serde_json::Value {
        serde_json::to_value(self).expect("Settings serializa")
    }

    /// `--set caminho.pontuado=valor`: o valor é JSON (número, bool, string, objeto) ou texto puro.
    pub fn set_path(&mut self, path: &str, value: &str) -> anyhow::Result<()> {
        let mut root = self.to_json();
        let mut cur = &mut root;
        let parts: Vec<&str> = path.split('.').collect();
        for (i, part) in parts.iter().enumerate() {
            let obj = cur
                .as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("'{}' não é um objeto", parts[..i].join(".")))?;
            if !obj.contains_key(*part) {
                let keys: Vec<&String> = obj.keys().collect();
                anyhow::bail!("chave desconhecida '{}' em '{}'. Opções: {:?}", part, path, keys);
            }
            cur = obj.get_mut(*part).unwrap();
        }
        let parsed: serde_json::Value = serde_json::from_str(value)
            .unwrap_or_else(|_| serde_json::Value::String(value.to_string()));
        // aceita "true"/"1" para bool e números como texto
        let parsed = match (&*cur, &parsed) {
            (serde_json::Value::Bool(_), serde_json::Value::Number(n)) => {
                serde_json::Value::Bool(n.as_f64().unwrap_or(0.0) != 0.0)
            }
            _ => parsed,
        };
        *cur = parsed;
        let new: Settings = serde_json::from_value(root)
            .map_err(|e| anyhow::anyhow!("valor inválido para '{}': {}", path, e))?;
        *self = new;
        Ok(())
    }
}

// ---------------------------------------------------------------------------------------------
// Helpers de UI compartilhados (todos os módulos usam para manter o padrão)

/// Que parte da GPU um controle estressa (vai no tooltip).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Load {
    Alu,
    Texture,
    Vram,
    Geometry,
    FillRate,
    Compute,
}

impl Load {
    pub fn label(self) -> &'static str {
        match self {
            Load::Alu => "ALU/shader",
            Load::Texture => "texturas (TMU)",
            Load::Vram => "banda de VRAM",
            Load::Geometry => "geometria (vértices/primitivas)",
            Load::FillRate => "fill-rate (ROP/blending)",
            Load::Compute => "compute",
        }
    }
}

fn tooltip(text: &str, load: Option<Load>) -> String {
    match load {
        Some(l) => format!("{text}\nEstressa: {}", l.label()),
        None => text.to_string(),
    }
}

pub fn slider_f32(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut f32,
    range: std::ops::RangeInclusive<f32>,
    help: &str,
    load: Option<Load>,
) -> egui::Response {
    ui.add(egui::Slider::new(v, range).text(label)).on_hover_text(tooltip(help, load))
}

pub fn slider_u32(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    help: &str,
    load: Option<Load>,
) -> egui::Response {
    ui.add(egui::Slider::new(v, range).text(label)).on_hover_text(tooltip(help, load))
}

/// Slider logarítmico para contagens grandes (instâncias, partículas).
pub fn slider_count(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut u32,
    range: std::ops::RangeInclusive<u32>,
    help: &str,
    load: Option<Load>,
) -> egui::Response {
    ui.add(egui::Slider::new(v, range).logarithmic(true).text(label))
        .on_hover_text(tooltip(help, load))
}

/// Slider em potências de 2 (resoluções).
pub fn slider_u32_pow2(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut u32,
    min: u32,
    max: u32,
    help: &str,
    load: Option<Load>,
) -> egui::Response {
    let mut e = ((*v).max(1) as f32).log2().round() as u32;
    let lo = (min as f32).log2() as u32;
    let hi = (max as f32).log2() as u32;
    let r = ui
        .add(
            egui::Slider::new(&mut e, lo..=hi)
                .text(label)
                .custom_formatter(|n, _| format!("{}", 1u32 << (n as u32))),
        )
        .on_hover_text(tooltip(help, load));
    *v = 1 << e.clamp(lo, hi);
    r
}

pub fn checkbox(
    ui: &mut egui::Ui,
    label: &str,
    v: &mut bool,
    help: &str,
    load: Option<Load>,
) -> egui::Response {
    ui.checkbox(v, label).on_hover_text(tooltip(help, load))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn set_path_works() {
        let mut s = Settings::default();
        s.set_path("render.scene_repeat", "3").unwrap();
        assert_eq!(s.render.scene_repeat, 3);
        s.set_path("render.present_mode", "Mailbox").unwrap();
        assert_eq!(s.render.present_mode, PresentModeSetting::Mailbox);
        assert!(s.set_path("render.nope", "1").is_err());
    }

    #[test]
    fn presets_match() {
        for p in Preset::ALL {
            let s = Settings::preset(p);
            assert_eq!(s.matching_preset(), Some(p));
        }
    }
}
