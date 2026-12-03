//! UI (dono: ui): tema próprio, barra superior, painel de configurações com custo de GPU por
//! área, painel de telemetria (egui_plot), HUD e janelas de benchmark/stress/histórico.

pub mod bench_ui;
pub mod charts;
pub mod history;
pub mod hud;
pub mod theme;

use egui::{Color32, CornerRadius, RichText, Sense, Vec2};

use crate::bench::{self, BenchConfig, BenchMode, BenchResult};
use crate::camera::SHOT_NAMES;
use crate::settings::Preset;
use crate::uicx::{UiAction, UiCx};
use history::{Area, History};
use theme::{INK, INK_2, MUTED};

/// Estado persistente da UI.
pub struct UiState {
    pub visible: bool,
    pub bench_window: bool,
    pub bench_config: BenchConfig,
    pub hist: History,
    pub chart_window: f64,
    pub show_result: bool,
    pub show_history: bool,
    pub history_same_only: bool,
    /// Histórico carregado de results.json (recarregado quando sai um resultado novo).
    pub results: Vec<BenchResult>,
    pub toast: Option<(String, f64)>,
    demo_open: bool,
    theme_installed: bool,
    results_loaded: bool,
    last_result_key: Option<(String, u64)>,
    was_running: bool,
}

impl Default for UiState {
    fn default() -> Self {
        Self {
            visible: true,
            bench_window: false,
            bench_config: BenchConfig::default(),
            hist: History::default(),
            chart_window: 60.0,
            show_result: false,
            show_history: false,
            history_same_only: true,
            results: Vec::new(),
            toast: None,
            demo_open: false,
            theme_installed: false,
            results_loaded: false,
            last_result_key: None,
            was_running: false,
        }
    }
}

// ---- seções do painel esquerdo -------------------------------------------------------------

/// O que o cabeçalho de uma seção mostra à direita.
enum Cost {
    /// Uma área da partição de GPU.
    Area(Area),
    /// Tempo total de GPU do frame com a composição (Renderização).
    Frame,
    /// Sem custo próprio (a carga aparece em outra área).
    Note(&'static str),
    /// Temperatura vs limite (Segurança).
    Temp,
    None,
}

fn present_label(s: &str) -> &str {
    match s {
        "Immediate" => "Imediato",
        "Mailbox" => "Mailbox",
        "Fifo" => "VSync",
        "FifoRelaxed" => "VSync relaxado",
        "headless" => "headless",
        other => other,
    }
}

/// Cabeçalho clicável de seção: título, custo em ms e barra proporcional ao frame.
fn section(ui: &mut egui::Ui, cx: &mut UiCx, title: &str, hint: &str, cost: Cost, body: impl FnOnce(&mut egui::Ui, &mut UiCx)) {
    let id = ui.make_persistent_id(("sec", title));
    let mut state = egui::collapsing_header::CollapsingState::load_with_default_open(ui.ctx(), id, false);
    if cx.state.demo_open && matches!(title, "Renderização" | "Iluminação & Sombras" | "Reflexos & Espelho") {
        state.set_open(true);
    }
    let width = ui.available_width();
    let (rect, resp) = ui.allocate_exact_size(Vec2::new(width, 38.0), Sense::click());
    if resp.clicked() {
        state.toggle(ui);
    }
    let openness = state.openness(ui.ctx());
    let hovered = resp.hovered();
    let p = ui.painter_at(rect.expand(1.0));
    let fill = if hovered { theme::SURFACE_3 } else if openness > 0.5 { theme::SURFACE_2 } else { Color32::TRANSPARENT };
    p.rect_filled(rect, CornerRadius::same(6), fill);
    // chevron
    let c = egui::pos2(rect.left() + 12.0, rect.top() + 15.0);
    let a = openness * std::f32::consts::FRAC_PI_2;
    let rot = |v: Vec2| Vec2::new(v.x * a.cos() - v.y * a.sin(), v.x * a.sin() + v.y * a.cos());
    let pts = [c + rot(Vec2::new(-2.5, -4.0)), c + rot(Vec2::new(2.5, 0.0)), c + rot(Vec2::new(-2.5, 4.0))];
    p.add(egui::Shape::line(pts.to_vec(), egui::Stroke::new(1.6, if hovered { theme::ACCENT } else { INK_2 })));
    let font = egui::FontId::new(13.5, theme::strong_family());
    p.text(egui::pos2(rect.left() + 26.0, rect.top() + 15.0), egui::Align2::LEFT_CENTER, title, font, INK);

    let h = &cx.state.hist;
    let bar_rect = egui::Rect::from_min_max(egui::pos2(rect.left() + 26.0, rect.bottom() - 9.0), egui::pos2(rect.right() - 10.0, rect.bottom() - 6.0));
    let right = egui::pos2(rect.right() - 10.0, rect.top() + 15.0);
    let mono = egui::FontId::new(12.5, egui::FontFamily::Monospace);
    let gpu_ok = cx.timestamps_supported && h.gpu_valid;
    let mut hover = hint.to_string();
    match cost {
        Cost::Area(area) => {
            if gpu_ok {
                let ms = h.areas_ema[area.index()];
                let frac = ms / h.gpu_ema.max(0.01);
                p.text(right, egui::Align2::RIGHT_CENTER, format!("{} ms  {:>3.0}%", theme::num(ms as f64, 2), frac * 100.0), mono, INK);
                theme::paint_meter(&p, bar_rect, frac, area.color());
                hover = format!("{hint}\n\nCusto de GPU: {} ms ({:.0}% do frame).\n{}", theme::num(ms as f64, 2), frac * 100.0, area.help());
            } else {
                p.text(right, egui::Align2::RIGHT_CENTER, "n/d", mono, MUTED);
            }
        }
        Cost::Frame => {
            if gpu_ok {
                p.text(right, egui::Align2::RIGHT_CENTER, format!("frame {} ms", theme::num(h.gpu_ema as f64, 2)), mono, INK);
                // composição empilhada (2 px de vão entre faixas)
                let total = h.gpu_ema.max(0.01);
                let mut x = bar_rect.left();
                for ar in Area::ALL {
                    let w = bar_rect.width() * h.areas_ema[ar.index()] / total;
                    if w >= 1.0 {
                        let r = egui::Rect::from_min_max(egui::pos2(x, bar_rect.top()), egui::pos2((x + w - 1.0).max(x + 0.5), bar_rect.bottom()));
                        p.rect_filled(r, 1.0, ar.color());
                    }
                    x += w;
                }
                hover = format!("{hint}\n\nTempo total de GPU do frame: {} ms. A barra é a composição por área.", theme::num(h.gpu_ema as f64, 2));
            } else {
                p.text(right, egui::Align2::RIGHT_CENTER, "n/d", mono, MUTED);
            }
        }
        Cost::Note(n) => {
            p.text(right, egui::Align2::RIGHT_CENTER, n, egui::FontId::new(11.0, egui::FontFamily::Proportional), MUTED);
        }
        Cost::Temp => {
            let limit = cx.settings.safety.max_temp_c;
            if let Some(t) = cx.sensors.hottest_c() {
                let (col, label) = theme::temp_status(t, limit);
                p.text(right, egui::Align2::RIGHT_CENTER, format!("{t:.0} / {limit:.0} °C · {label}"), mono, INK);
                theme::paint_meter(&p, bar_rect, (t / limit.max(1.0)).clamp(0.0, 1.0), col);
            } else {
                p.text(right, egui::Align2::RIGHT_CENTER, format!("limite {limit:.0} °C"), mono, MUTED);
            }
        }
        Cost::None => {}
    }
    resp.on_hover_text(hover);
    state.show_body_unindented(ui, |ui| {
        egui::Frame::new().inner_margin(egui::Margin { left: 14, right: 6, top: 4, bottom: 8 }).show(ui, |ui| {
            ui.set_width(ui.available_width());
            body(ui, cx);
        });
    });
}

fn sub(ui: &mut egui::Ui, text: &str) {
    ui.add_space(4.0);
    ui.label(theme::overline(text));
}

fn settings_panel(ui: &mut egui::Ui, cx: &mut UiCx) {
    // presets: mudar qualquer controle vira "Personalizado"
    let current = cx.settings.matching_preset();
    ui.horizontal(|ui| {
        ui.label(theme::overline("Preset"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let (c, l) = match current {
                Some(p) => (theme::ACCENT, p.label().to_string()),
                None => (theme::S_YELLOW, "Personalizado".to_string()),
            };
            theme::status_pill(ui, c, &l);
        });
    });
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(5.0, 5.0);
        for p in Preset::ALL {
            let tip = match p {
                Preset::Baixo => "Meta > 240 FPS em 1440p.",
                Preset::Medio => "Meta ~144 FPS.",
                Preset::Alto => "Padrão. Meta 80–100 FPS.",
                Preset::Ultra => "Meta 50–60 FPS.",
                Preset::Extremo => "Meta 25–35 FPS. Supersampling 1,5×.",
                Preset::Insano => "< 15 FPS: é pra fritar. Supersampling 2×, cena repetida 4×.",
            };
            if theme::chip(ui, current == Some(p), p.label()).on_hover_text(tip).clicked() {
                cx.actions.push(UiAction::ApplyPreset(p));
            }
        }
    });
    ui.add_space(4.0);
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 4.0);
        ui.label(theme::overline("Câmera"));
        for (i, n) in SHOT_NAMES.iter().enumerate() {
            let label = match *n {
                "overview" => "visão geral",
                "waterfall" => "cachoeira",
                "lake" => "lago",
                "mirror" => "espelho",
                "spheres" => "esferas",
                "grass" => "grama",
                "canyon" => "cânion",
                o => o,
            };
            if ui.small_button(format!("{} {label}", i + 1)).on_hover_text(format!("Atalho: {}", i + 1)).clicked() {
                cx.actions.push(UiAction::GoToShot(i));
            }
        }
        if ui.small_button(format!("C · {}", cx.settings.general.camera_mode.label())).on_hover_text("Cicla Cinemática → Órbita → Livre (C). Botão direito ou WASD assume a câmera (Livre).").clicked() {
            cx.actions.push(UiAction::CycleCamera);
        }
    });
    ui.add_space(6.0);

    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| {
        let wire = cx.caps.wireframe;
        section(ui, cx, "Geral", "Sol, tempo, câmera e HUD.", Cost::None, |ui, cx| cx.settings.general.ui(ui, wire));
        section(ui, cx, "Renderização", "Escala interna, apresentação, limite de FPS e força bruta.", Cost::Frame, |ui, cx| {
            cx.settings.render.ui(ui);
        });
        section(ui, cx, "Geometria", "Terreno e vegetação/rochas.", Cost::Area(Area::Geometria), |ui, cx| {
            sub(ui, "Terreno");
            cx.settings.terrain.ui(ui);
            sub(ui, "Vegetação e rochas");
            cx.settings.vegetation.ui(ui);
        });
        section(ui, cx, "Texturas", "Materiais gerados por compute; o custo de amostragem aparece em Geometria.", Cost::Note("custo em Geometria"), |ui, cx| {
            cx.settings.textures.ui(ui);
        });
        section(ui, cx, "Iluminação & Sombras", "Mapas de sombra em cascata.", Cost::Area(Area::Sombras), |ui, cx| {
            cx.settings.render.ui_shadows(ui);
        });
        section(ui, cx, "Reflexos & Espelho", "Reflexos planares, cubemap dinâmico, monólito e esferas.", Cost::Area(Area::Reflexos), |ui, cx| {
            cx.settings.render.ui_reflections(ui);
            sub(ui, "Espelho e esferas");
            cx.settings.mirror.ui(ui);
        });
        section(ui, cx, "Água", "Lago com FFT, refração, cáusticas, espuma e ripples.", Cost::Area(Area::Agua), |ui, cx| cx.settings.water.ui(ui));
        section(ui, cx, "Cachoeira", "Lâmina, partículas em compute, névoa e rio.", Cost::Area(Area::Cachoeira), |ui, cx| cx.settings.waterfall.ui(ui));
        section(ui, cx, "Atmosfera", "Céu físico, nuvens e névoa volumétricas, god rays.", Cost::Area(Area::Atmosfera), |ui, cx| cx.settings.atmosphere.ui(ui));
        section(ui, cx, "Pós-processamento", "SSAO, bloom, DOF, motion blur, exposição, tonemap.", Cost::Area(Area::Pos), |ui, cx| cx.settings.post.ui(ui));
        section(ui, cx, "Compute puro", "Burner de FMA e VRAM ballast (sem visual).", Cost::Area(Area::Compute), |ui, cx| {
            cx.settings.stress.ui(ui);
            ui.add_space(2.0);
            ui.label(theme::muted(format!("Ballast alocado: {} MB (o pedido pode não caber)", cx.ballast_allocated_mb)));
        });
        section(ui, cx, "Segurança", "Proteção térmica e aviso de potência.", Cost::Temp, |ui, cx| cx.settings.safety.ui(ui));
        ui.add_space(8.0);
        let ms = cx.module_stats;
        ui.label(theme::muted(format!(
            "{} triângulos · {} instâncias · {} partículas · {} draws · {} dispatches",
            theme::compact(ms.triangles as f64),
            theme::compact(ms.instances as f64),
            theme::compact(ms.particles as f64),
            ms.draw_calls,
            ms.dispatches
        )));
    });
}

fn top_bar(ui: &mut egui::Ui, cx: &mut UiCx) {
    ui.horizontal_centered(|ui| {
        // marca
        let (r, _) = ui.allocate_exact_size(Vec2::new(14.0, 18.0), Sense::hover());
        let p = ui.painter();
        for i in 0..3 {
            let x = r.left() + 2.0 + i as f32 * 4.5;
            let top = r.top() + 2.0 + (i % 2) as f32 * 3.0;
            p.line_segment([egui::pos2(x, top), egui::pos2(x, r.bottom() - 2.0)], egui::Stroke::new(2.0, theme::ACCENT));
        }
        ui.label(RichText::new("CACHOEIRA").font(egui::FontId::new(15.0, theme::display_family())).color(INK));
        ui.label(RichText::new("· GPU BENCH").font(egui::FontId::new(13.0, theme::strong_family())).color(theme::ACCENT));
        ui.add_space(10.0);
        let a = cx.adapter;
        ui.label(RichText::new(&a.name).color(INK).size(13.0)).on_hover_text(format!(
            "{} · {} {}\n{} · vendor 0x{:04x} device 0x{:04x}",
            a.backend, a.driver, a.driver_info, a.device_type, a.vendor, a.device
        ));
        ui.label(RichText::new(format!("{} · {}", a.driver, a.backend)).color(MUTED).size(12.0));
        ui.add_space(8.0);
        let (ow, oh) = cx.info.output_size;
        let (iw, ih) = cx.info.internal_size;
        ui.label(theme::mono(format!("{ow}×{oh}"), 12.0).color(INK_2)).on_hover_text("Resolução da janela/saída");
        ui.label(RichText::new("→").color(MUTED));
        ui.label(theme::mono(format!("{iw}×{ih}"), 12.0).color(INK)).on_hover_text(format!(
            "Resolução interna (escala {})",
            theme::num(cx.settings.render.render_scale as f64, 2)
        ));
        ui.label(RichText::new(format!("· {}", present_label(&cx.info.present_mode))).color(INK_2).size(12.0)).on_hover_text("Modo de apresentação");

        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            if theme::ghost_button_key(ui, "Tela cheia", "F11").on_hover_text("Esc também sai da tela cheia").clicked() {
                cx.actions.push(UiAction::ToggleFullscreen);
            }
            if theme::ghost_button_key(ui, "Ocultar UI", "F1").on_hover_text("F1 mostra de novo").clicked() {
                cx.actions.push(UiAction::ToggleUi);
            }
            if theme::ghost_button_key(ui, "Screenshot", "F12").on_hover_text("Salva em ~/Pictures/cachoeira/ (ou ./screenshots/)").clicked() {
                cx.actions.push(UiAction::Screenshot);
            }
            if theme::ghost_button(ui, "Histórico").clicked() {
                cx.state.show_history = !cx.state.show_history;
            }
            let stress_running = cx.bench.is_running() && cx.bench.mode == BenchMode::Stress;
            if stress_running {
                if theme::primary_button(ui, "Parar stress ■").clicked() {
                    cx.actions.push(UiAction::StopBench);
                }
            } else if theme::ghost_button(ui, "Stress ∞")
                .on_hover_text("Segura as configurações atuais com câmera cinemática indefinidamente. Para pela proteção térmica.")
                .clicked()
            {
                cx.actions.push(UiAction::StartStress);
            }
            if theme::primary_button(ui, "Benchmark ▶").on_hover_text("B inicia direto com a última configuração").clicked() {
                cx.state.bench_window = true;
            }
            ui.add_space(8.0);
            let fps = cx.state.hist.fps_ema;
            ui.label(theme::mono_bold(format!("{fps:.0}"), 15.0)).on_hover_text("FPS");
            ui.label(RichText::new("FPS").size(11.0).color(MUTED));
        });
    });
}

/// Acompanha transições do bench: resultado novo abre a janela; parada sem resultado vira aviso.
fn track_bench(cx: &mut UiCx) {
    if cx.bench.driver.is_empty() {
        cx.bench.driver = cx.adapter.driver.clone();
        cx.bench.backend = cx.adapter.backend.clone();
    }
    if !cx.state.results_loaded {
        cx.state.results = bench::load_results();
        cx.state.results_loaded = true;
    }
    let key = cx.bench.last_result.as_ref().map(|r| (r.timestamp.clone(), r.score));
    if key.is_some() && key != cx.state.last_result_key {
        if cx.state.last_result_key.is_some() || cx.state.was_running {
            cx.state.show_result = true;
            cx.state.results = bench::load_results();
        }
        cx.state.last_result_key = key;
    }
    let running = cx.bench.is_running();
    if cx.state.was_running && !running && !cx.state.show_result {
        let msg = if cx.safety.throttled {
            Some("Parado pela proteção térmica".to_string())
        } else {
            cx.bench.last_stop_reason.clone()
        };
        if let Some(m) = msg {
            cx.state.toast = Some((m, cx.state.hist.now() + 5.0));
        }
    }
    if running && cx.state.show_result {
        cx.state.show_result = false;
    }
    cx.state.was_running = running;
}

/// Gancho de teste para screenshots headless (`CACHOEIRA_UI_DEMO=result|history|bench|stress`):
/// abre a janela correspondente no primeiro frame. Não muda nada sem a variável.
fn demo_hook(cx: &mut UiCx) {
    let Ok(what) = std::env::var("CACHOEIRA_UI_DEMO") else { return };
    cx.state.results = bench::load_results();
    cx.state.results_loaded = true;
    match what.as_str() {
        "result" => {
            cx.bench.last_result = cx.state.results.last().cloned();
            cx.state.last_result_key = cx.bench.last_result.as_ref().map(|r| (r.timestamp.clone(), r.score));
            cx.state.show_result = cx.bench.last_result.is_some();
        }
        "history" => cx.state.show_history = true,
        "sections" => cx.state.demo_open = true,
        "config" => cx.state.bench_window = true,
        "bench" | "stress" => {
            let mode = if what == "bench" { BenchMode::Benchmark } else { BenchMode::Stress };
            let mut cam = cx.camera.clone();
            cx.bench.resolution = [cx.info.output_size.0, cx.info.output_size.1];
            let cfg = BenchConfig { preset: None, ..BenchConfig::default() };
            cx.bench.start(mode, cfg, cx.settings, &mut cam);
            cx.bench.clock = 23.4;
            cx.bench.phase = crate::bench::BenchPhase::Running;
        }
        _ => {}
    }
}

/// Desenha a UI inteira. Chamado uma vez por frame dentro de `Context::run_pass`.
pub fn draw(ctx: &egui::Context, cx: &mut UiCx) {
    if !cx.state.theme_installed {
        theme::install(ctx);
        cx.state.theme_installed = true;
        demo_hook(cx);
    }
    cx.state.hist.record(cx.info.frame_ms, cx.timings, cx.sensors);
    track_bench(cx);

    // Esc fecha janelas abertas (o app usa Esc para sair do bench/tela cheia)
    if ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        cx.state.bench_window = false;
        cx.state.show_history = false;
        cx.state.show_result = false;
    }

    if !cx.state.visible {
        return;
    }

    let bench_running = cx.bench.is_running() && cx.bench.mode == BenchMode::Benchmark;
    let stress_running = cx.bench.is_running() && cx.bench.mode == BenchMode::Stress;

    let free = ctx.root_ui(|root| {
        if !bench_running {
            egui::Panel::top("top_bar")
                .exact_size(40.0)
                .frame(egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin::symmetric(12, 6)).stroke(egui::Stroke::new(1.0, theme::HAIRLINE)))
                .show(root, |ui| top_bar(ui, cx));
            egui::Panel::left("settings_panel")
                .default_size(372.0)
                .size_range(300.0..=620.0)
                .frame(egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin { left: 10, right: 8, top: 10, bottom: 6 }))
                .show(root, |ui| settings_panel(ui, cx));
            egui::Panel::right("charts_panel")
                .default_size(410.0)
                .size_range(320.0..=720.0)
                .frame(egui::Frame::new().fill(theme::PANEL).inner_margin(egui::Margin { left: 10, right: 10, top: 10, bottom: 6 }))
                .show(root, |ui| {
                    egui::ScrollArea::vertical().auto_shrink([false, false]).show(ui, |ui| charts::panel(ui, cx));
                });
        }
        root.available_rect_before_wrap()
    });

    if cx.settings.general.show_hud || bench_running {
        let pos = if bench_running { free.min + Vec2::new(16.0, 16.0) } else { free.min + Vec2::new(12.0, 12.0) };
        hud::hud(ctx, cx, pos);
    }
    if bench_running {
        hud::bench_overlay(ctx, cx, free);
    }
    if stress_running {
        hud::stress_overlay(ctx, cx, free);
    }
    hud::safety_banner(ctx, cx, free);
    bench_ui::config_window(ctx, cx);
    bench_ui::result_window(ctx, cx);
    bench_ui::history_window(ctx, cx);
    bench_ui::stop_toast(ctx, cx);
}
