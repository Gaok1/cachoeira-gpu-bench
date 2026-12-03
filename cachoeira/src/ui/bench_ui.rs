//! Janelas do benchmark: configuração, resultado completo e histórico com comparação.

use egui::{Color32, RichText, Vec2};
use egui_plot::{Bar, BarChart, Plot, VLine};

use crate::bench::{self, BenchResult};
use crate::settings::Preset;
use crate::ui::theme::{self, INK, INK_2, MUTED};
use crate::uicx::{UiAction, UiCx};

/// Janela de configuração (preset, escala, duração, aquecimento).
pub fn config_window(ctx: &egui::Context, cx: &mut UiCx) {
    if !cx.state.bench_window {
        return;
    }
    let mut open = true;
    let center = ctx.content_rect().center();
    let (w, h) = cx.info.output_size;
    egui::Window::new("Benchmark")
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .pivot(egui::Align2::CENTER_CENTER)
        .default_pos(center)
        .min_width(420.0)
        .show(ctx, |ui| {
            let c = &mut cx.state.bench_config;
            ui.label(theme::overline("Preset"));
            ui.horizontal_wrapped(|ui| {
                if theme::chip(ui, c.preset.is_none(), "Atual").on_hover_text("Usa as configurações atuais do painel (pode ser Personalizado).").clicked() {
                    c.preset = None;
                }
                for p in Preset::ALL {
                    if theme::chip(ui, c.preset == Some(p), p.label()).clicked() {
                        c.preset = Some(p);
                    }
                }
            });
            ui.add_space(6.0);
            ui.label(theme::overline("Resolução interna"));
            ui.horizontal(|ui| {
                let mut keep = c.render_scale.is_none();
                if ui.checkbox(&mut keep, "Escala do preset/atual").on_hover_text("Sem marcar: força a escala abaixo.").changed() {
                    c.render_scale = if keep { None } else { Some(1.0) };
                }
                if let Some(s) = &mut c.render_scale {
                    ui.add(egui::Slider::new(s, 0.25..=2.0).step_by(0.05).text("escala"))
                        .on_hover_text("Resolução interna relativa à janela (2,0 = 4× pixels).\nEstressa: fill-rate (ROP/blending)");
                }
            });
            let scale = c.render_scale.unwrap_or_else(|| match c.preset {
                Some(p) => crate::settings::RenderSettings::preset(p).render_scale,
                None => cx.settings.render.render_scale,
            });
            ui.label(theme::muted(format!(
                "Janela {w}×{h} → interna {}×{} (escala {})",
                (w as f32 * scale).round(),
                (h as f32 * scale).round(),
                theme::num(scale as f64, 2)
            )));
            ui.add_space(6.0);
            ui.label(theme::overline("Duração"));
            ui.horizontal(|ui| {
                for d in [30.0, 60.0, 120.0, 300.0] {
                    if theme::chip(ui, (c.duration_s - d).abs() < 0.5, format!("{d:.0} s")).clicked() {
                        c.duration_s = d;
                    }
                }
                ui.add(egui::DragValue::new(&mut c.duration_s).range(5.0..=3600.0).speed(1.0).suffix(" s"));
            });
            ui.horizontal(|ui| {
                ui.label(RichText::new("Aquecimento").color(INK_2));
                ui.add(egui::Slider::new(&mut c.warmup_s, 0.0..=30.0).step_by(1.0).suffix(" s"))
                    .on_hover_text("Tempo descartado antes de medir: shaders, caches, clocks e temperatura estabilizam.");
            });
            ui.add_space(6.0);
            ui.label(theme::muted(
                "Roda o caminho cinemático determinístico (o tempo da animação segue o relógio do bench). \
                 Os painéis somem durante a medição; Esc cancela. Pontuação = FPS médio × 100.",
            ));
            ui.add_space(8.0);
            ui.horizontal(|ui| {
                if theme::primary_button(ui, "Iniciar benchmark ▶").clicked() {
                    cx.actions.push(UiAction::StartBenchmark(cx.state.bench_config.clone()));
                    cx.state.bench_window = false;
                }
                if theme::ghost_button(ui, "Histórico").clicked() {
                    cx.state.show_history = true;
                }
                ui.label(theme::muted("atalho: B"));
            });
        });
    if !open {
        cx.state.bench_window = false;
    }
}

fn stat(ui: &mut egui::Ui, label: &str, value: String, unit: &str) {
    ui.vertical(|ui| {
        ui.label(theme::overline(label));
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.label(theme::mono_bold(value, 17.0));
            ui.label(RichText::new(unit).size(11.0).color(MUTED));
        });
    });
}

fn delta_text(cur: f64, prev: f64) -> (String, Color32) {
    if prev <= 0.0 {
        return ("—".into(), MUTED);
    }
    let d = (cur / prev - 1.0) * 100.0;
    let arrow = if d > 0.5 {
        "▲"
    } else if d < -0.5 {
        "▼"
    } else {
        "="
    };
    let c = if d > 0.5 {
        theme::GOOD
    } else if d < -0.5 {
        theme::CRITICAL
    } else {
        INK_2
    };
    (format!("{arrow} {}{}%", if d >= 0.0 { "+" } else { "" }, theme::num(d, 1)), c)
}

/// Histograma de frametime (48 bins entre o frame mais rápido e o p99,9).
fn histogram(ui: &mut egui::Ui, r: &BenchResult) {
    let h = &r.hist;
    if h.counts.is_empty() {
        ui.label(theme::muted("Sem histograma salvo para esta execução."));
        return;
    }
    let bin_w = h.bin_ms as f64;
    let bars: Vec<Bar> = h.counts.iter().enumerate().map(|(i, c)| Bar::new(h.min_ms as f64 + (i as f64 + 0.5) * bin_w, *c as f64)).collect();
    let bars: Vec<Bar> = bars.into_iter().map(|b| b.width(bin_w * 0.82).fill(theme::S_BLUE).stroke(egui::Stroke::NONE)).collect();
    let avg = r.frames.avg_ms as f64;
    let p99 = r.frames.p99_ms as f64;
    Plot::new(("bench-hist", r.timestamp.clone()))
        .height(120.0)
        .show_background(false)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .show_grid([false, true])
        .grid_color(theme::HAIRLINE)
        .y_axis_min_width(34.0)
        .x_axis_formatter(|m, _| format!("{} ms", theme::num(m.value, 1)))
        .label_formatter(|pos| {
            let p = match pos {
                egui_plot::HoverPosition::NearDataPoint { position, .. } | egui_plot::HoverPosition::Elsewhere { position } => position,
            };
            Some(format!("{} ms", theme::num(p.x, 2)))
        })
        .include_y(0.0)
        .show(ui, |p| {
            p.bar_chart(
                BarChart::new("Frames", bars).element_formatter(Box::new(|b, _| format!("{} ms\n{:.0} frames", theme::num(b.argument, 2), b.value))),
            );
            if avg > 0.0 {
                p.vline(VLine::new("Média", avg).color(INK).width(1.0));
            }
            if p99 > 0.0 {
                p.vline(VLine::new("p99", p99).color(INK_2).width(1.0).style(egui_plot::LineStyle::dashed_dense()));
            }
        });
    ui.horizontal(|ui| {
        legend_key(ui, INK, "média", false);
        legend_key(ui, INK_2, "p99", true);
        ui.label(theme::muted(format!(
            "p50 {} · p99 {} · p99,9 {} ms",
            theme::num(r.frames.p50_ms as f64, 2),
            theme::num(r.frames.p99_ms as f64, 2),
            theme::num(r.frames.p999_ms as f64, 2)
        )));
    });
}

fn legend_key(ui: &mut egui::Ui, color: Color32, label: &str, dashed: bool) {
    let (r, _) = ui.allocate_exact_size(Vec2::new(16.0, 10.0), egui::Sense::hover());
    let y = r.center().y;
    if dashed {
        ui.painter().line_segment([egui::pos2(r.left(), y), egui::pos2(r.left() + 6.0, y)], (1.5, color));
        ui.painter().line_segment([egui::pos2(r.left() + 9.0, y), egui::pos2(r.right(), y)], (1.5, color));
    } else {
        ui.painter().line_segment([egui::pos2(r.left(), y), egui::pos2(r.right(), y)], (1.5, color));
    }
    ui.label(RichText::new(label).size(11.0).color(INK_2));
}

/// Custo médio por módulo (barras horizontais, uma cor: é uma série só).
fn module_bars(ui: &mut egui::Ui, r: &BenchResult) {
    if r.module_ms.is_empty() {
        ui.label(theme::muted("Sem timestamps de GPU nesta execução."));
        return;
    }
    let max = r.module_ms.iter().map(|m| m.1).fold(0.01f32, f32::max);
    let total = r.gpu_ms_avg.unwrap_or_else(|| r.module_ms.iter().map(|m| m.1).sum());
    egui::Grid::new(("bench-mods", r.timestamp.clone())).num_columns(3).spacing([10.0, 3.0]).show(ui, |ui| {
        for (m, ms) in &r.module_ms {
            ui.label(RichText::new(module_label(m)).size(12.0).color(INK_2));
            theme::meter(ui, 170.0, 8.0, ms / max, theme::S_BLUE);
            ui.label(theme::mono(format!("{} ms · {:.0}%", theme::num(*ms as f64, 2), 100.0 * ms / total.max(0.01)), 12.0).color(INK));
            ui.end_row();
        }
    });
}

pub fn module_label(m: &str) -> &str {
    match m {
        "terrain" => "Terreno",
        "water" => "Água",
        "waterfall" => "Cachoeira",
        "vegetation" => "Vegetação",
        "mirror" => "Espelho/esferas",
        "atmosphere" => "Atmosfera",
        "compute" => "Compute puro",
        "post" => "Pós",
        other => other,
    }
}

/// Janela de resultado completo com comparação.
pub fn result_window(ctx: &egui::Context, cx: &mut UiCx) {
    if !cx.state.show_result {
        return;
    }
    let Some(r) = cx.bench.last_result.clone() else {
        cx.state.show_result = false;
        return;
    };
    let mut open = true;
    let mut run_again = false;
    let prev = bench::comparable(&cx.state.results, &r);
    let center = ctx.content_rect().center();
    egui::Window::new("Resultado do benchmark")
        .open(&mut open)
        .collapsible(false)
        .resizable(false)
        .pivot(egui::Align2::CENTER_CENTER)
        .default_pos(center)
        .min_width(560.0)
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.vertical(|ui| {
                    ui.label(theme::overline("Pontuação"));
                    ui.label(RichText::new(format!("{}", r.score)).font(egui::FontId::new(52.0, theme::display_family())).color(INK));
                });
                ui.add_space(12.0);
                ui.vertical(|ui| {
                    ui.add_space(6.0);
                    ui.label(theme::strong(format!("{} · {}×{} · escala {}", r.preset_label(), r.resolution[0], r.resolution[1], theme::num(r.render_scale as f64, 2)), 14.0));
                    let gpu_line: Vec<&str> = [r.gpu.as_str(), r.driver.as_str(), r.backend.as_str()].into_iter().filter(|x| !x.is_empty()).collect();
                    ui.label(theme::secondary(gpu_line.join(" · ")));
                    ui.label(theme::muted(format!("{} · {:.0} s medidos + {:.0} s de aquecimento · {} frames", r.date, r.duration_s, r.warmup_s, r.frames.frames)));
                    if let Some(p) = prev.first() {
                        let (t, c) = delta_text(r.score as f64, p.score as f64);
                        let best = prev.iter().map(|x| x.score).max().unwrap_or(0);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(t).color(c).size(13.0));
                            ui.label(theme::secondary(format!("vs anterior ({}, {})", p.score, p.date)));
                        });
                        let (tb, cb) = delta_text(r.score as f64, best as f64);
                        ui.horizontal(|ui| {
                            ui.label(RichText::new(tb).color(cb).size(13.0));
                            let n = prev.len();
                            ui.label(theme::secondary(format!("vs melhor ({best}) · {n} {} anterior{}", if n == 1 { "execução" } else { "execuções" }, if n == 1 { "" } else { "es" })));
                        });
                    } else {
                        ui.label(theme::muted("Primeira execução com este preset/resolução/escala."));
                    }
                });
            });
            ui.add_space(6.0);
            theme::card().show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    ui.spacing_mut().item_spacing.x = 22.0;
                    stat(ui, "FPS médio", theme::num(r.frames.avg_fps as f64, 1), "");
                    stat(ui, "Mínimo", theme::num(r.frames.min_fps as f64, 1), "FPS");
                    stat(ui, "1% low", theme::num(r.frames.low1_fps as f64, 1), "FPS");
                    stat(ui, "0,1% low", theme::num(r.frames.low01_fps as f64, 1), "FPS");
                    stat(ui, "p99 frametime", theme::num(r.frames.p99_ms as f64, 2), "ms");
                    stat(ui, "GPU média", r.gpu_ms_avg.map_or("n/d".into(), |v| theme::num(v as f64, 2)), "ms");
                });
            });
            ui.add_space(4.0);
            ui.columns(2, |cols| {
                theme::card().show(&mut cols[0], |ui| {
                    ui.label(theme::strong("Histograma de frametime", 13.0));
                    histogram(ui, &r);
                });
                theme::card().show(&mut cols[1], |ui| {
                    ui.label(theme::strong("Custo médio por módulo", 13.0));
                    module_bars(ui, &r);
                });
            });
            ui.add_space(4.0);
            theme::card().show(ui, |ui| {
                ui.label(theme::strong("Sensores durante a medição", 13.0));
                egui::Grid::new("bench-sens").num_columns(4).spacing([18.0, 3.0]).show(ui, |ui| {
                    let kv = |ui: &mut egui::Ui, k: &str, v: String| {
                        ui.label(RichText::new(k).size(12.0).color(MUTED));
                        ui.label(theme::mono(v, 12.5).color(INK));
                    };
                    kv(ui, "Junção média / máx", format!("{} / {}", theme::opt(r.temp_junction_avg, 1, "°C"), theme::opt(r.temp_junction_max, 0, "°C")));
                    kv(ui, "Potência média / máx", format!("{} / {}", theme::opt(r.power_avg_w, 0, "W"), theme::opt(r.power_max_w, 0, "W")));
                    ui.end_row();
                    kv(ui, "Borda média / máx", format!("{} / {}", theme::opt(r.temp_edge_avg, 1, "°C"), theme::opt(r.temp_edge_max, 0, "°C")));
                    kv(ui, "Eficiência", theme::opt(r.fps_per_watt, 2, "FPS/W"));
                    ui.end_row();
                    kv(ui, "Memória média / máx", format!("{} / {}", theme::opt(r.temp_mem_avg, 1, "°C"), theme::opt(r.temp_mem_max, 0, "°C")));
                    kv(ui, "Clocks médios", format!("{} · {}", theme::opt(r.sclk_avg_mhz, 0, "MHz"), theme::opt(r.mclk_avg_mhz, 0, "MHz")));
                    ui.end_row();
                    kv(ui, "Uso médio", theme::opt(r.busy_avg, 0, "%"));
                    kv(ui, "Ventoinha média", theme::opt(r.fan_rpm_avg, 0, "rpm"));
                    ui.end_row();
                });
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if theme::primary_button(ui, "Rodar de novo ▶").clicked() {
                    run_again = true;
                }
                if theme::ghost_button(ui, "Histórico").clicked() {
                    cx.state.show_history = true;
                }
                ui.label(theme::muted(bench::results_path().display().to_string()));
            });
        });
    if run_again {
        cx.actions.push(UiAction::StartBenchmark(cx.state.bench_config.clone()));
        open = false;
    }
    if !open {
        cx.state.show_result = false;
    }
}

/// Histórico com tabela, filtro "mesma configuração" e gráfico de pontuação.
pub fn history_window(ctx: &egui::Context, cx: &mut UiCx) {
    if !cx.state.show_history {
        return;
    }
    let mut open = true;
    let reference = cx.bench.last_result.clone().or_else(|| cx.state.results.last().cloned());
    let center = ctx.content_rect().center();
    egui::Window::new("Histórico de resultados")
        .open(&mut open)
        .collapsible(false)
        .resizable(true)
        .pivot(egui::Align2::CENTER_CENTER)
        .default_pos(center)
        .default_size(Vec2::new(760.0, 440.0))
        .show(ctx, |ui| {
            ui.horizontal(|ui| {
                let n = cx.state.results.len();
                ui.label(theme::secondary(format!("{n} {}", if n == 1 { "execução" } else { "execuções" })));
                if reference.is_some() {
                    ui.checkbox(&mut cx.state.history_same_only, "Só a mesma configuração do último (preset, resolução, escala)");
                }
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    if ui.small_button("Recarregar").clicked() {
                        cx.state.results = bench::load_results();
                    }
                });
            });
            ui.label(theme::muted(bench::results_path().display().to_string()));
            let mut rows: Vec<&BenchResult> = cx.state.results.iter().collect();
            if cx.state.history_same_only
                && let Some(r) = &reference
            {
                rows.retain(|o| o.same_config(r));
            }
            rows.sort_by_key(|o| std::cmp::Reverse(o.timestamp_secs()));
            if rows.is_empty() {
                ui.add_space(20.0);
                ui.label(theme::muted("Nenhum resultado ainda. Rode um benchmark (B)."));
                return;
            }
            // pontuação ao longo das execuções (uma série, uma cor)
            if cx.state.history_same_only && rows.len() >= 2 {
                let n = rows.len();
                let bars: Vec<Bar> = rows
                    .iter()
                    .rev()
                    .enumerate()
                    .map(|(i, r)| Bar::new(i as f64, r.score as f64).width(0.32).fill(theme::S_BLUE).stroke(egui::Stroke::NONE).name(r.date.clone()))
                    .collect();
                // no mínimo 16 posições: barras finas mesmo com poucas execuções
                let slots = n.max(16) as f64;
                Plot::new("hist-scores")
                    .height(90.0)
                    .show_background(false)
                    .allow_drag(false)
                    .allow_zoom(false)
                    .allow_scroll(false)
                    .show_axes([false, true])
                    .grid_color(theme::HAIRLINE)
                    .include_y(0.0)
                    .include_x(n as f64 - slots - 0.6)
                    .include_x(n as f64 - 0.4)
                    .show(ui, |p| {
                        p.bar_chart(BarChart::new("Pontuação", bars).element_formatter(Box::new(|b, _| format!("{}\n{:.0}", b.name, b.value))));
                    });
            }
            egui::ScrollArea::vertical().max_height(320.0).show(ui, |ui| {
                egui::Grid::new("hist-table").striped(true).num_columns(10).spacing([14.0, 4.0]).show(ui, |ui| {
                    for h in ["Data", "Preset", "Resolução", "Escala", "Pontuação", "Δ ant.", "FPS", "1% low", "W", "FPS/W"] {
                        ui.label(theme::overline(h));
                    }
                    ui.end_row();
                    for (i, r) in rows.iter().enumerate() {
                        let prev = rows[i + 1..].iter().find(|o| o.same_config(r));
                        ui.label(theme::mono(&r.date, 12.0).color(INK_2));
                        ui.label(RichText::new(r.preset_label()).color(INK));
                        ui.label(theme::mono(format!("{}×{}", r.resolution[0], r.resolution[1]), 12.0).color(INK_2));
                        ui.label(theme::mono(theme::num(r.render_scale as f64, 2), 12.0).color(INK_2));
                        ui.label(theme::mono_bold(format!("{}", r.score), 13.0));
                        match prev {
                            Some(p) => {
                                let (t, c) = delta_text(r.score as f64, p.score as f64);
                                ui.label(RichText::new(t).size(12.0).color(c));
                            }
                            None => {
                                ui.label(theme::muted("—"));
                            }
                        }
                        ui.label(theme::mono(theme::num(r.frames.avg_fps as f64, 1), 12.0).color(INK));
                        ui.label(theme::mono(theme::num(r.frames.low1_fps as f64, 1), 12.0).color(INK));
                        ui.label(theme::mono(theme::opt(r.power_avg_w, 0, ""), 12.0).color(INK_2));
                        ui.label(theme::mono(theme::opt(r.fps_per_watt, 2, ""), 12.0).color(INK_2));
                        ui.end_row();
                    }
                });
            });
        });
    if !open {
        cx.state.show_history = false;
    }
}

/// Aviso curto quando o bench/stress parou sem resultado.
pub fn stop_toast(ctx: &egui::Context, cx: &mut UiCx) {
    let Some((msg, until)) = cx.state.toast.clone() else { return };
    let now = cx.state.hist.now();
    if now > until {
        cx.state.toast = None;
        return;
    }
    egui::Area::new(egui::Id::unique("toast"))
        .pivot(egui::Align2::CENTER_BOTTOM)
        .fixed_pos(egui::pos2(ctx.content_rect().center().x, ctx.content_rect().bottom() - 70.0))
        .order(egui::Order::Foreground)
        .interactable(false)
        .show(ctx, |ui| {
            theme::overlay_frame().show(ui, |ui| {
                ui.label(RichText::new(msg).color(INK).size(13.5));
            });
        });
    ctx.request_repaint();
}
