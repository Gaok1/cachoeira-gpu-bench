//! Tema escuro próprio: superfícies azuladas translúcidas, acento ciano, fontes do sistema
//! (Noto Sans variável + JetBrains Mono, via fontconfig) e paleta de séries validada
//! (skill dataviz: 8 slots categóricos em ordem fixa, CVD ΔE ≥ 8 contra a superfície #0d1219).

use std::path::PathBuf;
use std::sync::Arc;

use egui::epaint::text::{FontData, FontDefinitions, FontTweak, VariationCoords};
use egui::{Color32, CornerRadius, FontFamily, FontId, Margin, RichText, Shadow, Stroke, TextStyle, Vec2};

// ---- superfícies e tinta ------------------------------------------------------------------

/// Painéis sobre a cena (translúcido).
pub const PANEL: Color32 = Color32::from_rgba_premultiplied(7, 10, 14, 248);
/// Fundo de cartão/gráfico (≈ #0d1219 quando composto).
pub const SURFACE: Color32 = Color32::from_rgba_premultiplied(12, 17, 24, 246);
pub const SURFACE_SOLID: Color32 = Color32::from_rgb(13, 18, 25);
pub const SURFACE_2: Color32 = Color32::from_rgb(20, 28, 38);
pub const SURFACE_3: Color32 = Color32::from_rgb(28, 38, 51);
pub const HAIRLINE: Color32 = Color32::from_rgb(30, 39, 51);
pub const BORDER: Color32 = Color32::from_rgb(40, 53, 68);
pub const INK: Color32 = Color32::from_rgb(232, 239, 245);
pub const INK_2: Color32 = Color32::from_rgb(163, 177, 192);
pub const MUTED: Color32 = Color32::from_rgb(112, 126, 142);

// ---- acento (UI, nunca série de dados) ------------------------------------------------------
pub const ACCENT: Color32 = Color32::from_rgb(34, 211, 238);
pub const ACCENT_DIM: Color32 = Color32::from_rgb(14, 116, 144);
pub const ACCENT_DEEP: Color32 = Color32::from_rgb(8, 62, 79);

// ---- status (reservado: bom/aviso/sério/crítico; sempre com rótulo) -------------------------
pub const GOOD: Color32 = Color32::from_rgb(0x0c, 0xa3, 0x0c);
pub const WARNING: Color32 = Color32::from_rgb(0xfa, 0xb2, 0x19);
pub const SERIOUS: Color32 = Color32::from_rgb(0xec, 0x83, 0x5a);
pub const CRITICAL: Color32 = Color32::from_rgb(0xd0, 0x3b, 0x3b);

// ---- séries categóricas (passos do modo escuro, ordem fixa) --------------------------------
pub const S_BLUE: Color32 = Color32::from_rgb(0x39, 0x87, 0xe5);
pub const S_ORANGE: Color32 = Color32::from_rgb(0xd9, 0x59, 0x26);
pub const S_AQUA: Color32 = Color32::from_rgb(0x19, 0x9e, 0x70);
pub const S_YELLOW: Color32 = Color32::from_rgb(0xc9, 0x85, 0x00);
pub const S_MAGENTA: Color32 = Color32::from_rgb(0xd5, 0x51, 0x81);
pub const S_GREEN: Color32 = Color32::from_rgb(0x00, 0x83, 0x00);
pub const S_VIOLET: Color32 = Color32::from_rgb(0x90, 0x85, 0xe9);
pub const S_RED: Color32 = Color32::from_rgb(0xe6, 0x67, 0x67);
/// "Outros" (dobra o resto, nunca uma 9ª cor).
pub const S_OTHER: Color32 = Color32::from_rgb(92, 102, 116);

pub const SERIES: [Color32; 8] = [S_BLUE, S_ORANGE, S_AQUA, S_YELLOW, S_MAGENTA, S_GREEN, S_VIOLET, S_RED];

// ---- famílias -------------------------------------------------------------------------------
pub const FAMILY_STRONG: &str = "strong";
pub const FAMILY_DISPLAY: &str = "display";
pub const FAMILY_MONO_BOLD: &str = "mono_bold";

pub fn strong_family() -> FontFamily {
    FontFamily::Name(FAMILY_STRONG.into())
}
pub fn display_family() -> FontFamily {
    FontFamily::Name(FAMILY_DISPLAY.into())
}
pub fn mono_bold_family() -> FontFamily {
    FontFamily::Name(FAMILY_MONO_BOLD.into())
}

/// Texto com peso semibold.
pub fn strong(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, strong_family())).color(INK)
}
/// Números tabulares (leituras ao vivo, colunas).
pub fn mono(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, FontFamily::Monospace))
}
pub fn mono_bold(text: impl Into<String>, size: f32) -> RichText {
    RichText::new(text).font(FontId::new(size, mono_bold_family())).color(INK)
}
pub fn muted(text: impl Into<String>) -> RichText {
    RichText::new(text).color(MUTED).size(11.5)
}
pub fn secondary(text: impl Into<String>) -> RichText {
    RichText::new(text).color(INK_2)
}
/// Rótulo de seção em caixa alta, pequeno e espaçado.
pub fn overline(text: &str) -> RichText {
    RichText::new(text.to_uppercase()).font(FontId::new(10.5, strong_family())).color(MUTED)
}

/// Cartão (gráficos, blocos do painel).
pub fn card() -> egui::Frame {
    egui::Frame::new()
        .fill(SURFACE)
        .stroke(Stroke::new(1.0, HAIRLINE))
        .corner_radius(CornerRadius::same(8))
        .inner_margin(Margin { left: 10, right: 10, top: 8, bottom: 8 })
}

/// Fundo translúcido do HUD/overlays.
pub fn overlay_frame() -> egui::Frame {
    egui::Frame::new()
        .fill(Color32::from_rgba_premultiplied(5, 8, 12, 232))
        .stroke(Stroke::new(1.0, Color32::from_rgba_premultiplied(36, 48, 62, 230)))
        .corner_radius(CornerRadius::same(10))
        .inner_margin(Margin::symmetric(14, 10))
}

/// Status por temperatura em relação ao limite de segurança.
pub fn temp_status(t: f32, limit: f32) -> (Color32, &'static str) {
    if t >= limit {
        (CRITICAL, "crítico")
    } else if t >= limit - 7.0 {
        (SERIOUS, "quente")
    } else if t >= limit - 20.0 {
        (WARNING, "morno")
    } else {
        (GOOD, "ok")
    }
}

// ---- fontes ---------------------------------------------------------------------------------

/// Acha um arquivo de fonte pelo fontconfig (`fc-match`) ou por nomes conhecidos.
fn find_font(pattern: &str, want_in_name: &[&str], fallback_names: &[&str]) -> Option<PathBuf> {
    if let Ok(out) = std::process::Command::new("fc-match").args(["-f", "%{file}", pattern]).output()
        && out.status.success()
    {
        let p = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
        let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("").to_lowercase();
        if p.is_file() && (want_in_name.is_empty() || want_in_name.iter().any(|w| name.contains(&w.to_lowercase()))) {
            return Some(p);
        }
    }
    // fora do fontconfig: diretórios comuns
    let mut dirs: Vec<PathBuf> = vec![PathBuf::from("/usr/share/fonts"), PathBuf::from("/usr/local/share/fonts")];
    if let Some(h) = dirs::home_dir() {
        dirs.push(h.join(".local/share/fonts"));
        dirs.push(h.join(".fonts"));
    }
    for d in dirs {
        if let Some(p) = search_dir(&d, fallback_names, 4) {
            return Some(p);
        }
    }
    None
}

fn search_dir(dir: &std::path::Path, names: &[&str], depth: u32) -> Option<PathBuf> {
    let rd = std::fs::read_dir(dir).ok()?;
    let mut subdirs = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        if p.is_dir() {
            subdirs.push(p);
        } else if let Some(n) = p.file_name().and_then(|n| n.to_str())
            && names.iter().any(|w| n.eq_ignore_ascii_case(w))
        {
            return Some(p);
        }
    }
    if depth == 0 {
        return None;
    }
    subdirs.into_iter().find_map(|d| search_dir(&d, names, depth - 1))
}

fn load(path: &PathBuf) -> Option<Arc<Vec<u8>>> {
    std::fs::read(path).ok().map(Arc::new)
}

fn data(bytes: &Arc<Vec<u8>>, tweak: FontTweak) -> Arc<FontData> {
    let blob: egui::epaint::text::Blob = bytes.clone();
    Arc::new(FontData::from_blob(blob, 0).tweak(tweak))
}

fn weight(w: f32) -> FontTweak {
    FontTweak { coords: VariationCoords::new([(b"wght", w)]), ..Default::default() }
}

/// Instala as fontes (uma vez). Sem nenhuma fonte o egui desenha só caixinhas.
pub fn install_fonts(ctx: &egui::Context) {
    let mut defs = FontDefinitions::default();
    let sans = find_font("Noto Sans", &["notosans"], &["NotoSans.ttf", "NotoSans-Regular.ttf"])
        .or_else(|| find_font("DejaVu Sans", &["dejavusans"], &["DejaVuSans.ttf"]))
        .or_else(|| find_font("sans-serif", &[], &["LiberationSans-Regular.ttf", "FreeSans.ttf"]));
    let sans_bold_static = find_font("Noto Sans:style=SemiBold", &["semibold"], &["NotoSans-SemiBold.ttf"])
        .or_else(|| find_font("DejaVu Sans:style=Bold", &["bold"], &["DejaVuSans-Bold.ttf"]));
    let monof = find_font("JetBrainsMono Nerd Font Mono", &["jetbrains"], &["JetBrainsMono-Regular.ttf", "JetBrainsMonoNerdFontMono-Regular.ttf"])
        .or_else(|| find_font("JetBrains Mono", &["jetbrains"], &["JetBrainsMono-Regular.ttf"]))
        .or_else(|| find_font("Hack", &["hack"], &["Hack-Regular.ttf"]))
        .or_else(|| find_font("DejaVu Sans Mono", &["mono"], &["DejaVuSansMono.ttf"]))
        .or_else(|| find_font("monospace", &[], &["LiberationMono-Regular.ttf"]));
    let mono_semibold = find_font("JetBrainsMono Nerd Font Mono:style=SemiBold", &["semibold"], &["JetBrainsMono-SemiBold.ttf"])
        .or_else(|| find_font("DejaVu Sans Mono:style=Bold", &["bold"], &["DejaVuSansMono-Bold.ttf"]));
    let dejavu = find_font("DejaVu Sans", &["dejavusans"], &["DejaVuSans.ttf"]);
    let symbols = find_font("Noto Sans Symbols 2", &["symbols2"], &["NotoSansSymbols2-Regular.ttf", "NotoSansSymbols2-Regular.otf"]);

    let sans_b = sans.as_ref().and_then(load);
    let is_variable = sans.as_ref().is_some_and(|p| {
        let n = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
        !n.contains('-') || n.contains("Variable") || n.contains("VF")
    });
    let mut prop: Vec<String> = Vec::new();
    let mut strong_l: Vec<String> = Vec::new();
    let mut display_l: Vec<String> = Vec::new();
    let mut mono_l: Vec<String> = Vec::new();
    let mut mono_b_l: Vec<String> = Vec::new();

    if let Some(b) = &sans_b {
        defs.font_data.insert("ui-sans".into(), data(b, weight(430.0)));
        prop.push("ui-sans".into());
        if is_variable {
            defs.font_data.insert("ui-sans-strong".into(), data(b, weight(620.0)));
            defs.font_data.insert("ui-sans-display".into(), data(b, weight(720.0)));
            strong_l.push("ui-sans-strong".into());
            display_l.push("ui-sans-display".into());
        }
    }
    if strong_l.is_empty()
        && let Some(b) = sans_bold_static.as_ref().and_then(load)
    {
        defs.font_data.insert("ui-sans-bold".into(), data(&b, FontTweak::default()));
        strong_l.push("ui-sans-bold".into());
        display_l.push("ui-sans-bold".into());
    }
    if let Some(b) = monof.as_ref().and_then(load) {
        defs.font_data.insert("ui-mono".into(), data(&b, FontTweak { scale: 0.96, ..Default::default() }));
        mono_l.push("ui-mono".into());
    }
    if let Some(b) = mono_semibold.as_ref().and_then(load) {
        defs.font_data.insert("ui-mono-bold".into(), data(&b, FontTweak { scale: 0.96, ..Default::default() }));
        mono_b_l.push("ui-mono-bold".into());
    }
    let mut fallbacks: Vec<String> = Vec::new();
    if let Some(b) = dejavu.as_ref().and_then(load) {
        defs.font_data.insert("ui-dejavu".into(), data(&b, FontTweak { scale: 0.94, ..Default::default() }));
        fallbacks.push("ui-dejavu".into());
    }
    if let Some(b) = symbols.as_ref().and_then(load) {
        defs.font_data.insert("ui-symbols".into(), data(&b, FontTweak::default()));
        fallbacks.push("ui-symbols".into());
    }

    // ordem: própria, depois o que a família tinha (default_fonts, se ligado), depois fallbacks
    let existing_prop = defs.families.get(&FontFamily::Proportional).cloned().unwrap_or_default();
    let existing_mono = defs.families.get(&FontFamily::Monospace).cloned().unwrap_or_default();
    let chain = |head: &[String], base: &[String], rest: &[String]| -> Vec<String> {
        let mut v: Vec<String> = head.to_vec();
        for x in base.iter().chain(rest) {
            if !v.contains(x) {
                v.push(x.clone());
            }
        }
        v
    };
    let prop_chain = chain(&prop, &existing_prop, &fallbacks);
    let mono_chain = chain(&mono_l, &existing_mono, &chain(&prop, &[], &fallbacks));
    if prop_chain.is_empty() && mono_chain.is_empty() {
        log::error!("UI: nenhuma fonte encontrada (fc-match falhou); o texto da interface não vai aparecer");
        return;
    }
    let prop_final = if prop_chain.is_empty() { mono_chain.clone() } else { prop_chain };
    let mono_final = if mono_chain.is_empty() { prop_final.clone() } else { mono_chain };
    let strong_final = chain(&strong_l, &prop_final, &[]);
    let display_final = chain(&display_l, &strong_final, &[]);
    let mono_b_final = chain(&mono_b_l, &mono_final, &[]);
    defs.families.insert(FontFamily::Proportional, prop_final);
    defs.families.insert(FontFamily::Monospace, mono_final);
    defs.families.insert(strong_family(), strong_final);
    defs.families.insert(display_family(), display_final);
    defs.families.insert(mono_bold_family(), mono_b_final);
    log::info!(
        "UI: fontes {} | {} (variável: {is_variable})",
        sans.as_ref().map_or("-".into(), |p| p.display().to_string()),
        monof.as_ref().map_or("-".into(), |p| p.display().to_string())
    );
    ctx.set_fonts(defs);
}

// ---- estilo ---------------------------------------------------------------------------------

pub fn install(ctx: &egui::Context) {
    install_fonts(ctx);
    ctx.set_theme(egui::Theme::Dark);
    ctx.all_styles_mut(apply_style);
}

fn wv(bg: Color32, stroke: Stroke, fg: Color32, r: u8) -> egui::style::WidgetVisuals {
    egui::style::WidgetVisuals {
        bg_fill: bg,
        weak_bg_fill: bg,
        bg_stroke: stroke,
        corner_radius: CornerRadius::same(r),
        fg_stroke: Stroke::new(1.0, fg),
        expansion: 0.0,
    }
}

fn apply_style(style: &mut egui::Style) {
    use TextStyle::*;
    style.text_styles = [
        (Small, FontId::new(11.0, FontFamily::Proportional)),
        (Body, FontId::new(13.5, FontFamily::Proportional)),
        (Button, FontId::new(13.5, FontFamily::Proportional)),
        (Heading, FontId::new(17.0, strong_family())),
        (Monospace, FontId::new(12.5, FontFamily::Monospace)),
    ]
    .into();

    let v = &mut style.visuals;
    v.dark_mode = true;
    v.override_text_color = None;
    v.panel_fill = PANEL;
    v.window_fill = Color32::from_rgba_premultiplied(10, 14, 20, 246);
    v.window_stroke = Stroke::new(1.0, BORDER);
    v.window_corner_radius = CornerRadius::same(10);
    v.window_shadow = Shadow { offset: [0, 8], blur: 28, spread: 0, color: Color32::from_black_alpha(140) };
    v.popup_shadow = Shadow { offset: [0, 4], blur: 14, spread: 0, color: Color32::from_black_alpha(120) };
    v.menu_corner_radius = CornerRadius::same(8);
    v.extreme_bg_color = Color32::from_rgb(6, 9, 13);
    v.faint_bg_color = Color32::from_rgba_premultiplied(18, 25, 34, 160);
    v.hyperlink_color = ACCENT;
    v.warn_fg_color = WARNING;
    v.error_fg_color = CRITICAL;
    v.selection.bg_fill = ACCENT_DIM;
    v.selection.stroke = Stroke::new(1.0, ACCENT);
    v.slider_trailing_fill = true;
    v.collapsing_header_frame = false;
    v.indent_has_left_vline = false;
    v.widgets.noninteractive = wv(SURFACE_SOLID, Stroke::new(1.0, HAIRLINE), INK_2, 6);
    v.widgets.inactive = wv(SURFACE_2, Stroke::new(1.0, Color32::from_rgb(34, 45, 58)), INK, 6);
    v.widgets.hovered = wv(SURFACE_3, Stroke::new(1.0, ACCENT_DIM), Color32::WHITE, 6);
    v.widgets.active = wv(ACCENT_DIM, Stroke::new(1.0, ACCENT), Color32::WHITE, 6);
    v.widgets.open = wv(SURFACE_3, Stroke::new(1.0, ACCENT_DIM), INK, 6);

    let s = &mut style.spacing;
    s.item_spacing = Vec2::new(8.0, 5.0);
    s.button_padding = Vec2::new(10.0, 4.0);
    s.interact_size = Vec2::new(36.0, 22.0);
    s.slider_width = 138.0;
    s.slider_rail_height = 4.0;
    s.window_margin = Margin::same(14);
    s.indent = 14.0;
    s.tooltip_width = 360.0;
    s.scroll = egui::style::ScrollStyle::thin();
    style.animation_time = 0.12;
}

// ---- pequenos widgets -----------------------------------------------------------------------

/// Barra fina (medidor) com trilho; `frac` em 0..1.
pub fn meter(ui: &mut egui::Ui, width: f32, height: f32, frac: f32, color: Color32) -> egui::Response {
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, height), egui::Sense::hover());
    paint_meter(ui.painter(), rect, frac, color);
    resp
}

pub fn paint_meter(p: &egui::Painter, rect: egui::Rect, frac: f32, color: Color32) {
    let r = CornerRadius::same((rect.height() * 0.5).min(3.0) as u8);
    p.rect_filled(rect, r, HAIRLINE);
    let f = frac.clamp(0.0, 1.0);
    if f > 0.0 {
        let mut fill = rect;
        fill.set_width((rect.width() * f).max(rect.height().min(2.0)));
        p.rect_filled(fill, r, color);
    }
}

/// Pílula de status: ponto colorido + rótulo em tinta (nunca só cor).
pub fn status_pill(ui: &mut egui::Ui, color: Color32, label: &str) {
    egui::Frame::new()
        .fill(Color32::from_rgba_premultiplied(20, 28, 38, 220))
        .corner_radius(CornerRadius::same(9))
        .inner_margin(Margin::symmetric(7, 1))
        .show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.spacing_mut().item_spacing.x = 4.0;
                let (r, _) = ui.allocate_exact_size(Vec2::splat(7.0), egui::Sense::hover());
                ui.painter().circle_filled(r.center(), 3.5, color);
                ui.label(RichText::new(label).size(11.0).color(INK_2));
            });
        });
}

/// Chip selecionável (presets, janelas de tempo). Devolve clicado.
pub fn chip(ui: &mut egui::Ui, selected: bool, text: impl Into<String>) -> egui::Response {
    let text = text.into();
    let (fill, stroke, color) = if selected {
        (ACCENT_DEEP, Stroke::new(1.0, ACCENT), Color32::WHITE)
    } else {
        (SURFACE_2, Stroke::new(1.0, Color32::from_rgb(34, 45, 58)), INK_2)
    };
    let b = egui::Button::new(RichText::new(text).size(12.5).color(color))
        .fill(fill)
        .stroke(stroke)
        .corner_radius(CornerRadius::same(11))
        .min_size(Vec2::new(0.0, 22.0));
    ui.add(b)
}

/// Botão de ação principal (acento).
pub fn primary_button(ui: &mut egui::Ui, text: impl Into<String>) -> egui::Response {
    let b = egui::Button::new(RichText::new(text.into()).font(FontId::new(13.5, strong_family())).color(Color32::from_rgb(2, 20, 26)))
        .fill(ACCENT)
        .stroke(Stroke::NONE)
        .corner_radius(CornerRadius::same(6))
        .min_size(Vec2::new(0.0, 24.0));
    ui.add(b)
}

/// Botão discreto da barra superior, com atalho opcional à direita.
pub fn ghost_button_key(ui: &mut egui::Ui, text: impl Into<String>, key: &str) -> egui::Response {
    let b = egui::Button::new(RichText::new(text.into()).size(13.0).color(INK))
        .shortcut_text(RichText::new(key.to_string()).size(11.0).color(MUTED))
        .fill(SURFACE_2)
        .stroke(Stroke::new(1.0, Color32::from_rgb(34, 45, 58)))
        .corner_radius(CornerRadius::same(6))
        .min_size(Vec2::new(0.0, 24.0));
    ui.add(b)
}

/// Botão discreto da barra superior.
pub fn ghost_button(ui: &mut egui::Ui, text: impl Into<String>) -> egui::Response {
    let b = egui::Button::new(RichText::new(text.into()).size(13.0).color(INK))
        .fill(SURFACE_2)
        .stroke(Stroke::new(1.0, Color32::from_rgb(34, 45, 58)))
        .corner_radius(CornerRadius::same(6))
        .min_size(Vec2::new(0.0, 24.0));
    ui.add(b)
}

/// Formata com vírgula decimal (UI em português).
pub fn num(v: f64, decimals: usize) -> String {
    let s = format!("{v:.decimals$}");
    s.replace('.', ",")
}

/// Contagem compacta: 26,1 M · 812 k · 950.
pub fn compact(v: f64) -> String {
    let a = v.abs();
    if a >= 1e9 {
        format!("{} G", num(v / 1e9, 2))
    } else if a >= 1e6 {
        format!("{} M", num(v / 1e6, if a >= 1e8 { 0 } else { 1 }))
    } else if a >= 1e4 {
        format!("{} k", num(v / 1e3, 0))
    } else {
        format!("{v:.0}")
    }
}

pub fn opt(v: Option<f32>, decimals: usize, unit: &str) -> String {
    match v {
        Some(v) if v.is_finite() => format!("{} {unit}", num(v as f64, decimals)).trim_end().to_string(),
        _ => "n/d".into(),
    }
}
