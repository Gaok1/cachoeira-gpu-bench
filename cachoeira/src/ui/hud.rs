//! HUD sobre a cena (canto superior esquerdo da área livre) e overlays do benchmark/stress.

use egui::{Align2, Color32, RichText, Vec2};

use crate::bench::BenchPhase;
use crate::ui::theme::{self, INK, INK_2, MUTED};
use crate::uicx::{UiAction, UiCx};

fn row(ui: &mut egui::Ui, label: &str, value: String) {
    ui.label(RichText::new(label).size(11.5).color(INK_2));
    ui.label(theme::mono(value, 12.5).color(INK));
    ui.end_row();
}

/// HUD discreto: FPS grande, ms, 1% low, GPU, junção, W, triângulos, partículas, draws, VRAM.
pub fn hud(ctx: &egui::Context, cx: &UiCx, anchor: egui::Pos2) {
    let h = &cx.state.hist;
    let s = cx.sensors;
    let fps = h.fps_ema;
    egui::Area::new(egui::Id::unique("hud"))
        .fixed_pos(anchor)
        .order(egui::Order::Middle)
        .interactable(false)
        .show(ctx, |ui| {
            theme::overlay_frame().show(ui, |ui| {
                ui.set_min_width(196.0);
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 4.0;
                    ui.label(theme::mono_bold(format!("{fps:.0}"), 34.0));
                    ui.vertical(|ui| {
                        ui.add_space(8.0);
                        ui.label(RichText::new("FPS").size(11.0).color(INK_2));
                        ui.label(theme::mono(format!("{} ms", theme::num(h.ms_ema as f64, 2)), 11.5).color(INK_2));
                    });
                });
                ui.add_space(2.0);
                egui::Grid::new("hud-grid").num_columns(2).spacing([14.0, 1.0]).show(ui, |ui| {
                    row(ui, "1% low", format!("{:.0} FPS", h.low1));
                    let gpu = if !cx.timestamps_supported {
                        "n/d".to_string()
                    } else if h.gpu_valid {
                        format!("{} ms", theme::num(h.gpu_ema as f64, 2))
                    } else {
                        "…".into()
                    };
                    row(ui, "GPU", gpu);
                    let tj = s.temp_junction_c.or(s.temp_edge_c);
                    ui.label(RichText::new("Junção").size(11.5).color(INK_2));
                    ui.horizontal(|ui| {
                        ui.spacing_mut().item_spacing.x = 5.0;
                        ui.label(theme::mono(theme::opt(tj, 0, "°C"), 12.5).color(INK));
                        if let Some(t) = tj {
                            let (c, _) = theme::temp_status(t, cx.settings.safety.max_temp_c);
                            let (r, _) = ui.allocate_exact_size(Vec2::splat(8.0), egui::Sense::hover());
                            ui.painter().circle_filled(r.center(), 3.5, c);
                        }
                    });
                    ui.end_row();
                    row(ui, "Potência", theme::opt(s.power_w, 0, "W"));
                    let ms = cx.module_stats;
                    row(ui, "Triângulos", theme::compact(ms.triangles as f64));
                    row(ui, "Partículas", theme::compact(ms.particles as f64));
                    row(ui, "Draws", format!("{} · {} disp.", ms.draw_calls, ms.dispatches));
                    let vram = match (s.vram_used_mb(), s.vram_total_mb()) {
                        (Some(u), Some(t)) => format!("{} / {} GB", theme::num(u as f64 / 1024.0, 1), theme::num(t as f64 / 1024.0, 0)),
                        _ => "n/d".into(),
                    };
                    row(ui, "VRAM", vram);
                });
            });
        });
}

fn fmt_dur(s: f64) -> String {
    let s = s.max(0.0) as u64;
    if s >= 3600 {
        format!("{}:{:02}:{:02}", s / 3600, (s / 60) % 60, s % 60)
    } else {
        format!("{:02}:{:02}", s / 60, s % 60)
    }
}

/// Barra de progresso do benchmark (os painéis ficam escondidos).
pub fn bench_overlay(ctx: &egui::Context, cx: &mut UiCx, area: egui::Rect) {
    let b = &*cx.bench;
    let total = b.config.warmup_s as f64 + b.config.duration_s as f64;
    let (phase, remaining) = match b.phase {
        BenchPhase::Warmup => ("Aquecimento", b.config.warmup_s as f64 - b.clock),
        BenchPhase::Running => ("Medindo", total - b.clock),
        BenchPhase::Idle => ("", 0.0),
    };
    let progress = b.progress();
    let label = b.preset_label.clone();
    let mut stop = false;
    egui::Area::new(egui::Id::unique("bench-overlay"))
        .pivot(Align2::CENTER_TOP)
        .fixed_pos(egui::pos2(area.center().x, area.top() + 14.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            theme::overlay_frame().show(ui, |ui| {
                ui.set_width(460.0);
                ui.horizontal(|ui| {
                    ui.label(theme::strong("BENCHMARK", 12.0).color(theme::ACCENT));
                    ui.label(RichText::new(format!("{phase} · {label}")).size(13.0).color(INK));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        ui.label(theme::mono(format!("{} restantes", fmt_dur(remaining.ceil())), 12.5).color(INK_2));
                    });
                });
                ui.add_space(4.0);
                let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), 6.0), egui::Sense::hover());
                let p = ui.painter();
                theme::paint_meter(p, rect, progress, theme::ACCENT);
                // marca o fim do aquecimento
                let wfrac = (b.config.warmup_s as f64 / total.max(1e-3)) as f32;
                let x = rect.left() + rect.width() * wfrac;
                p.line_segment([egui::pos2(x, rect.top() - 2.0), egui::pos2(x, rect.bottom() + 2.0)], egui::Stroke::new(1.0, INK_2));
                ui.add_space(3.0);
                ui.horizontal(|ui| {
                    ui.label(theme::muted(format!(
                        "{:.0}% · caminho cinemático determinístico · {} frames medidos",
                        progress * 100.0,
                        b.frames_measured()
                    )));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Cancelar (Esc)").clicked() {
                            stop = true;
                        }
                    });
                });
            });
        });
    if stop {
        cx.actions.push(UiAction::StopBench);
    }
}

/// Faixa do Stress ∞: tempo decorrido, estabilidade térmica, pico de potência.
pub fn stress_overlay(ctx: &egui::Context, cx: &mut UiCx, area: egui::Rect) {
    let b = &*cx.bench;
    let limit = cx.settings.safety.max_temp_c;
    let mut stop = false;
    // canto superior direito da área livre (o HUD fica no esquerdo)
    egui::Area::new(egui::Id::unique("stress-overlay"))
        .pivot(Align2::RIGHT_TOP)
        .fixed_pos(egui::pos2(area.right() - 12.0, area.top() + 12.0))
        .order(egui::Order::Foreground)
        .show(ctx, |ui| {
            theme::overlay_frame().show(ui, |ui| {
                ui.set_width(400.0);
                ui.horizontal(|ui| {
                    ui.label(theme::strong("STRESS ∞", 12.0).color(theme::ACCENT));
                    ui.label(theme::mono_bold(fmt_dur(b.clock), 18.0));
                    ui.label(RichText::new(format!("· {}", b.preset_label)).size(12.0).color(INK_2));
                    ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                        if ui.small_button("Parar (Esc)").clicked() {
                            stop = true;
                        }
                    });
                });
                ui.add_space(2.0);
                egui::Grid::new("stress-grid").num_columns(2).spacing([14.0, 3.0]).show(ui, |ui| {
                    let delta = b.stress_thermal_delta();
                    let stable = delta.is_some_and(|d| d < 2.0) && b.clock > 60.0;
                    ui.label(RichText::new("Estabilidade térmica").size(11.5).color(INK_2))
                        .on_hover_text("Variação (máx − mín) da junção no último minuto e tendência por regressão linear.");
                    ui.horizontal(|ui| {
                        ui.label(theme::mono(format!("Δ {}", theme::opt(delta, 1, "°C")), 12.5).color(INK));
                        if let Some(tr) = b.stress_trend_c_per_min() {
                            ui.label(theme::mono(format!("{}{} °C/min", if tr >= 0.0 { "+" } else { "" }, theme::num(tr as f64, 1)), 12.0).color(INK_2));
                        }
                        if b.clock > 60.0 {
                            theme::status_pill(ui, if stable { theme::GOOD } else { theme::WARNING }, if stable { "estável" } else { "variando" });
                        } else {
                            theme::status_pill(ui, MUTED, "aquecendo (< 60 s)");
                        }
                    });
                    ui.end_row();
                    ui.label(RichText::new("Pico de potência").size(11.5).color(INK_2));
                    ui.label(theme::mono(if b.stress_peak_power > 0.0 { format!("{:.0} W", b.stress_peak_power) } else { "n/d".into() }, 12.5).color(INK));
                    ui.end_row();
                    ui.label(RichText::new("Junção máxima").size(11.5).color(INK_2));
                    ui.horizontal(|ui| {
                        let tmax = b.stress_max_temp;
                        ui.label(theme::mono(if tmax > 0.0 { format!("{tmax:.0} °C") } else { "n/d".into() }, 12.5).color(INK));
                        if tmax > 0.0 {
                            let (c, l) = theme::temp_status(tmax, limit);
                            theme::status_pill(ui, c, l);
                        }
                    });
                    ui.end_row();
                });
                ui.add_space(2.0);
                ui.label(theme::muted(format!(
                    "Segura as configurações atuais (dá para mexer na carga) com câmera cinemática. Para sozinho a {limit:.0} °C."
                )));
            });
        });
    if stop {
        cx.actions.push(UiAction::StopBench);
    }
}

/// Faixa de segurança (proteção térmica / potência), sempre visível.
pub fn safety_banner(ctx: &egui::Context, cx: &UiCx, area: egui::Rect) {
    let Some(msg) = &cx.safety.message else { return };
    let color = if cx.safety.render_paused || cx.safety.throttled { theme::CRITICAL } else { theme::WARNING };
    egui::Area::new(egui::Id::unique("safety-banner"))
        .pivot(Align2::CENTER_BOTTOM)
        .fixed_pos(egui::pos2(area.center().x, area.bottom() - 16.0))
        .order(egui::Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            egui::Frame::new()
                .fill(Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 225))
                .corner_radius(8)
                .inner_margin(egui::Margin::symmetric(16, 8))
                .show(ui, |ui| {
                    ui.label(theme::strong(format!("⚠  {msg}"), 14.0).color(Color32::WHITE));
                });
        });
}
