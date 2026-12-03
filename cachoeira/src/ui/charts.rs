//! Painel direito: gráficos ao vivo (egui_plot) com eixo de tempo comum (segundos atrás).
//! Regras da skill dataviz: linhas finas, grade em linha fina sólida, legenda só com ≥ 2 séries,
//! cor segue a entidade (slots fixos), status só com rótulo, um eixo y por gráfico.

use egui::{Color32, RichText, Vec2};
use egui_plot::{FilledArea, HLine, Line, LineStyle, Plot, PlotPoints};

use crate::ui::history::{Area, Bin, History, N_AREAS, SensPt};
use crate::ui::theme::{self, INK, INK_2, MUTED};
use crate::uicx::UiCx;

const LINE_W: f32 = 1.75;

fn bin_series(h: &History, now: f64, window: f64, f: impl Fn(&Bin) -> f32) -> Vec<[f64; 2]> {
    h.bins
        .iter()
        .filter(|b| now - b.t <= window)
        .filter_map(|b| {
            let v = f(b);
            v.is_finite().then(|| [b.t - now, v as f64])
        })
        .collect()
}

fn sens_series(h: &History, now: f64, window: f64, f: impl Fn(&SensPt) -> f32) -> Vec<[f64; 2]> {
    h.sens
        .iter()
        .filter(|s| now - s.t <= window)
        .filter_map(|s| {
            let v = f(s);
            v.is_finite().then(|| [s.t - now, v as f64])
        })
        .collect()
}

fn base_plot<'a>(id: &str, height: f32, unit: &'static str, decimals: usize) -> Plot<'a> {
    Plot::new(id)
        .height(height)
        .show_background(false)
        .allow_drag(false)
        .allow_zoom(false)
        .allow_scroll(false)
        .allow_boxed_zoom(false)
        .allow_double_click_reset(false)
        .show_axes([false, true])
        .show_grid([true, true])
        .grid_color(theme::HAIRLINE)
        .y_axis_min_width(34.0)
        .set_margin_fraction(Vec2::new(0.0, 0.10))
        .link_cursor(egui::Id::unique("ui-charts-cursor"), [true, false])
        .cursor_color(Color32::from_rgba_unmultiplied(160, 180, 200, 70))
        .label_formatter(move |pos| {
            use egui_plot::HoverPosition::*;
            match pos {
                NearDataPoint { plot_name, position, .. } if !plot_name.is_empty() => Some(format!(
                    "{plot_name}\n{} {unit} · {} s",
                    theme::num(position.y, decimals),
                    theme::num(position.x, 1)
                )),
                NearDataPoint { position, .. } | Elsewhere { position } => {
                    Some(format!("{} {unit} · {} s", theme::num(position.y, decimals), theme::num(position.x, 1)))
                }
            }
        })
}

/// Como a série aparece na legenda.
#[derive(Clone, Copy)]
enum Key {
    Line,
    Dashed,
    Band,
}

/// Legenda em linha acima do gráfico (não cobre os dados): chave colorida + texto em tinta.
fn legend_row(ui: &mut egui::Ui, items: &[(Color32, &str, Key)]) {
    ui.horizontal_wrapped(|ui| {
        ui.spacing_mut().item_spacing = Vec2::new(4.0, 2.0);
        for (c, label, key) in items {
            let (r, _) = ui.allocate_exact_size(Vec2::new(14.0, 10.0), egui::Sense::hover());
            let p = ui.painter();
            let y = r.center().y;
            match key {
                Key::Line => {
                    p.line_segment([egui::pos2(r.left(), y), egui::pos2(r.right(), y)], (2.0, *c));
                }
                Key::Dashed => {
                    p.line_segment([egui::pos2(r.left(), y), egui::pos2(r.left() + 5.0, y)], (1.5, *c));
                    p.line_segment([egui::pos2(r.left() + 8.0, y), egui::pos2(r.right(), y)], (1.5, *c));
                }
                Key::Band => {
                    p.rect_filled(r.shrink2(Vec2::new(0.0, 1.5)), 2.0, *c);
                }
            }
            ui.label(RichText::new(*label).size(11.0).color(INK_2));
            ui.add_space(6.0);
        }
    });
}

fn line<'a>(name: &str, pts: Vec<[f64; 2]>, color: Color32) -> Line<'a> {
    Line::new(name.to_string(), PlotPoints::from(pts)).color(color).width(LINE_W)
}

/// Cabeçalho de cartão: título à esquerda, leitura grande à direita.
fn card_header(ui: &mut egui::Ui, title: &str, value: &str, unit: &str, sub: Option<RichText>) {
    ui.horizontal(|ui| {
        ui.label(theme::strong(title, 13.0));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            if !unit.is_empty() {
                ui.label(RichText::new(unit).size(11.5).color(MUTED));
            }
            ui.label(theme::mono_bold(value, 17.0));
        });
    });
    if let Some(s) = sub {
        ui.label(s);
    }
}

fn x_bounds(p: &mut egui_plot::PlotUi, window: f64) {
    p.set_plot_bounds_x(-window..=0.0);
}

/// Tile de estatística (rótulo, valor, unidade).
fn tile(ui: &mut egui::Ui, w: f32, label: &str, value: String, unit: &str, hero: bool) {
    ui.allocate_ui_with_layout(Vec2::new(w, 0.0), egui::Layout::top_down(egui::Align::Min), |ui| {
        ui.set_width(w);
        ui.label(theme::overline(label));
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 3.0;
            ui.label(theme::mono_bold(value, if hero { 26.0 } else { 18.0 }));
            ui.label(RichText::new(unit).size(11.0).color(MUTED));
        });
    });
}

pub fn panel(ui: &mut egui::Ui, cx: &mut UiCx) {
    // filtro único acima de todos os gráficos
    ui.horizontal(|ui| {
        ui.label(theme::overline("Telemetria"));
        ui.label(theme::muted("eixo x: segundos atrás"));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            for w in [120.0, 60.0, 30.0] {
                if theme::chip(ui, (cx.state.chart_window - w).abs() < 0.5, format!("{w:.0} s")).clicked() {
                    cx.state.chart_window = w;
                }
            }
        });
    });
    ui.add_space(2.0);
    let window = cx.state.chart_window;
    let now = cx.state.hist.now();
    let h = &cx.state.hist;

    // tiles
    let fps_now = h.fps_ema;
    let gpu_txt = if !cx.timestamps_supported {
        "n/d".to_string()
    } else if h.gpu_valid {
        theme::num(h.gpu_ema as f64, 2)
    } else {
        "…".into()
    };
    theme::card().show(ui, |ui| {
        let w = (ui.available_width() - 3.0 * 8.0) / 4.0;
        ui.horizontal(|ui| {
            tile(ui, w * 1.25, "FPS", format!("{fps_now:.0}"), "", true);
            tile(ui, w * 0.95, "1% low", format!("{:.0}", h.low1), "FPS", false);
            tile(ui, w * 0.9, "Frame", theme::num(h.ms_ema as f64, 2), "ms", false);
            tile(ui, w * 0.9, "GPU", gpu_txt, "ms", false);
        });
    });
    ui.add_space(4.0);

    // FPS + 1% low
    theme::card().show(ui, |ui| {
        let s = summary_line(h, window);
        card_header(ui, "FPS", &format!("{fps_now:.0}"), "FPS", Some(theme::muted(s)));
        let fps = bin_series(h, now, window, |b| b.fps);
        let low = bin_series(h, now, window, |b| b.low1);
        legend_row(ui, &[(theme::S_BLUE, "FPS (média de 0,25 s)", Key::Line), (theme::S_ORANGE, "1% low (10 s)", Key::Line)]);
        base_plot("plot-fps", 96.0, "FPS", 0).include_y(0.0).show(ui, |p| {
            x_bounds(p, window);
            p.line(line("FPS", fps, theme::S_BLUE).fill(0.0).fill_alpha(0.10));
            p.line(line("1% low (10 s)", low, theme::S_ORANGE));
        });
    });
    ui.add_space(4.0);

    // frametime CPU (média e pico do bin) + GPU
    theme::card().show(ui, |ui| {
        let p99 = h.bins.iter().filter(|b| now - b.t <= window).map(|b| b.ms_max).fold(0.0f32, f32::max);
        card_header(ui, "Frametime", &theme::num(h.ms_ema as f64, 2), "ms", Some(theme::muted(format!("pico na janela {} ms", theme::num(p99 as f64, 1)))));
        let avg = bin_series(h, now, window, |b| b.ms_avg);
        let gpu = bin_series(h, now, window, |b| b.gpu_ms);
        let xs: Vec<f64> = avg.iter().map(|p| p[0]).collect();
        let lo: Vec<f64> = avg.iter().map(|p| p[1]).collect();
        let hi: Vec<f64> =
            h.bins.iter().filter(|b| now - b.t <= window && b.ms_avg.is_finite()).map(|b| b.ms_max as f64).collect();
        legend_row(
            ui,
            &[
                (theme::S_BLUE, "Frame (CPU)", Key::Line),
                (Color32::from_rgba_unmultiplied(0x39, 0x87, 0xe5, 90), "pico do intervalo", Key::Band),
                (theme::S_AQUA, "GPU", Key::Line),
            ],
        );
        base_plot("plot-ms", 96.0, "ms", 2).include_y(0.0).show(ui, |p| {
            x_bounds(p, window);
            if xs.len() == hi.len() && xs.len() > 1 {
                p.add(
                    FilledArea::new("Pico do intervalo", &xs, &lo, &hi)
                        .fill_color(Color32::from_rgba_unmultiplied(0x39, 0x87, 0xe5, 46))
                        .allow_hover(false),
                );
            }
            p.line(line("Frame (CPU)", avg, theme::S_BLUE));
            if !gpu.is_empty() {
                p.line(line("GPU", gpu, theme::S_AQUA));
            }
        });
    });
    ui.add_space(4.0);

    composition(ui, cx, now, window);
    ui.add_space(4.0);
    sensors(ui, cx, now, window);
}

fn summary_line(h: &History, window: f64) -> String {
    let now = h.now();
    let (mn, mx) = h
        .bins
        .iter()
        .filter(|b| now - b.t <= window)
        .fold((f32::MAX, 0.0f32), |(a, b), x| (a.min(x.fps), b.max(x.fps)));
    if mx <= 0.0 {
        return "aguardando frames…".into();
    }
    format!("mín {mn:.0} · máx {mx:.0} · 1% low {:.0} · 0,1% low {:.0}", h.low1, h.low01)
}

/// Composição do tempo de GPU por área (área empilhada) + tabela ordenada que serve de legenda.
fn composition(ui: &mut egui::Ui, cx: &mut UiCx, now: f64, window: f64) {
    let h = &cx.state.hist;
    theme::card().show(ui, |ui| {
        let total = h.gpu_ema;
        let value = if !cx.timestamps_supported { "n/d".to_string() } else { theme::num(total as f64, 2) };
        card_header(ui, "Tempo de GPU por área", &value, "ms", Some(theme::muted("Partição exata dos escopos do profiler (soma = frame)")));
        if !cx.timestamps_supported {
            ui.label(theme::muted("Sem TIMESTAMP_QUERY neste adapter: custo por área indisponível."));
            return;
        }
        let bins: Vec<&Bin> = h.bins.iter().filter(|b| now - b.t <= window && b.has_areas).collect();
        let xs: Vec<f64> = bins.iter().map(|b| b.t - now).collect();
        let mut cum = vec![0.0f64; bins.len()];
        let mut bands: Vec<(Area, Vec<f64>, Vec<f64>)> = Vec::with_capacity(N_AREAS);
        for a in Area::ALL {
            let lo = cum.clone();
            for (c, b) in cum.iter_mut().zip(&bins) {
                *c += b.areas[a.index()] as f64;
            }
            bands.push((a, lo, cum.clone()));
        }
        base_plot("plot-areas", 110.0, "ms", 2).include_y(0.0).show(ui, |p| {
            x_bounds(p, window);
            if xs.len() > 1 {
                for (a, lo, hi) in &bands {
                    let c = a.color();
                    p.add(
                        FilledArea::new(a.short(), &xs, lo, hi)
                            .fill_color(Color32::from_rgba_unmultiplied(c.r(), c.g(), c.b(), 205))
                            .allow_hover(false),
                    );
                }
                // vão de superfície entre as faixas
                for (_, _, hi) in &bands[..bands.len() - 1] {
                    let pts: Vec<[f64; 2]> = xs.iter().zip(hi).map(|(x, y)| [*x, *y]).collect();
                    p.line(Line::new("", PlotPoints::from(pts)).color(theme::SURFACE_SOLID).width(1.2).allow_hover(false));
                }
            }
        });
        // tabela/legenda: cor ao lado, texto em tinta
        let mut rows: Vec<(Area, f32)> = Area::ALL.iter().map(|a| (*a, h.areas_ema[a.index()])).collect();
        rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let max = rows.first().map_or(1.0, |r| r.1).max(0.01);
        ui.add_space(2.0);
        egui::Grid::new("areas-table").num_columns(4).spacing([8.0, 2.0]).show(ui, |ui| {
            for (a, ms) in rows {
                ui.horizontal(|ui| {
                    ui.spacing_mut().item_spacing.x = 6.0;
                    let (r, _) = ui.allocate_exact_size(Vec2::new(10.0, 10.0), egui::Sense::hover());
                    ui.painter().rect_filled(r, 2.0, a.color());
                    ui.label(RichText::new(a.short()).size(12.0).color(INK_2));
                })
                .response
                .on_hover_text(a.help());
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.label(theme::mono(theme::num(ms as f64, 2), 12.0).color(INK));
                });
                ui.label(theme::mono(format!("{:>3.0}%", 100.0 * ms / total.max(0.01)), 11.5).color(MUTED));
                theme::meter(ui, 90.0, 5.0, ms / max, a.color());
                ui.end_row();
            }
        });
    });
}

fn sensors(ui: &mut egui::Ui, cx: &mut UiCx, now: f64, window: f64) {
    let h = &cx.state.hist;
    let s = cx.sensors;
    if !s.available && h.sens.is_empty() {
        theme::card().show(ui, |ui| {
            ui.label(theme::strong("Sensores", 13.0));
            ui.label(theme::muted("Sem sysfs do amdgpu para este adapter: temperatura, potência, clocks e ventoinha indisponíveis."));
        });
        return;
    }
    let limit = cx.settings.safety.max_temp_c;

    // temperaturas
    theme::card().show(ui, |ui| {
        let tj = s.temp_junction_c.or(s.temp_edge_c);
        card_header(ui, "Temperaturas", &tj.map_or("n/d".into(), |v| format!("{v:.0}")), "°C junção", None);
        ui.horizontal(|ui| {
            if let Some(t) = tj {
                let (c, l) = theme::temp_status(t, limit);
                theme::status_pill(ui, c, l);
            }
            let mx = h.sens_range(window, |p| p.junction).map(|r| r.1);
            ui.label(theme::muted(format!(
                "limite {limit:.0} °C · máx na janela {} · borda {} · memória {}",
                theme::opt(mx, 0, "°C"),
                theme::opt(s.temp_edge_c, 0, "°C"),
                theme::opt(s.temp_mem_c, 0, "°C")
            )));
        });
        let edge = sens_series(h, now, window, |p| p.edge);
        let junc = sens_series(h, now, window, |p| p.junction);
        let mem = sens_series(h, now, window, |p| p.mem);
        legend_row(
            ui,
            &[
                (theme::S_BLUE, "Borda", Key::Line),
                (theme::S_ORANGE, "Junção", Key::Line),
                (theme::S_AQUA, "Memória", Key::Line),
                (theme::CRITICAL, "Limite", Key::Dashed),
            ],
        );
        let lo = h.sens_range(window, |p| p.edge.min(p.mem)).map_or(30.0, |r| (r.0 - 5.0).min(40.0));
        base_plot("plot-temp", 92.0, "°C", 0).include_y(limit + 3.0).include_y(lo).show(ui, |p| {
            x_bounds(p, window);
            p.line(line("Borda", edge, theme::S_BLUE));
            p.line(line("Junção", junc, theme::S_ORANGE));
            p.line(line("Memória", mem, theme::S_AQUA));
            p.hline(HLine::new("Limite", limit as f64).color(theme::CRITICAL).width(1.0).style(LineStyle::dashed_dense()));
        });
    });
    ui.add_space(4.0);

    // potência vs cap
    theme::card().show(ui, |ui| {
        let cap = s.power_cap_w;
        let avg = h.sens_mean(window, |p| p.power);
        let peak = h.sens_range(window, |p| p.power).map(|r| r.1);
        let fpw = match (s.power_w, h.fps_ema) {
            (Some(p), f) if p > 1.0 && f > 0.0 => format!(" · {} FPS/W", theme::num((f / p) as f64, 2)),
            _ => String::new(),
        };
        card_header(
            ui,
            "Potência",
            &s.power_w.map_or("n/d".into(), |v| format!("{v:.0}")),
            &cap.map_or("W".into(), |c| format!("W / {c:.0} W")),
            Some(theme::muted(format!("média {} · pico {}{fpw}", theme::opt(avg, 0, "W"), theme::opt(peak, 0, "W")))),
        );
        let pw = sens_series(h, now, window, |p| p.power);
        let warn = cx.settings.safety.max_power_warn;
        let show_warn = cap.is_none_or(|c| (warn - c).abs() > 1.0);
        let mut keys = vec![(theme::S_BLUE, "Potência", Key::Line)];
        if cap.is_some() {
            keys.push((INK_2, "Cap", Key::Dashed));
        }
        if show_warn {
            keys.push((theme::WARNING, "Aviso (Segurança)", Key::Dashed));
        }
        legend_row(ui, &keys);
        let mut plot = base_plot("plot-power", 80.0, "W", 0).include_y(0.0);
        if let Some(c) = cap {
            plot = plot.include_y(c as f64 * 1.05);
        }
        plot.show(ui, |p| {
            x_bounds(p, window);
            p.line(line("Potência", pw, theme::S_BLUE).fill(0.0).fill_alpha(0.10));
            if let Some(c) = cap {
                p.hline(HLine::new("Cap", c as f64).color(INK_2).width(1.0).style(LineStyle::dashed_loose()));
            }
            if show_warn {
                p.hline(HLine::new("Aviso", warn as f64).color(theme::WARNING).width(1.0).style(LineStyle::dotted_dense()));
            }
        });
    });
    ui.add_space(4.0);

    // clocks
    theme::card().show(ui, |ui| {
        card_header(ui, "Clocks", &s.sclk_mhz.map_or("n/d".into(), |v| format!("{v:.0}")), "MHz núcleo", Some(theme::muted(format!("memória {}", theme::opt(s.mclk_mhz, 0, "MHz")))));
        let sclk = sens_series(h, now, window, |p| p.sclk);
        let mclk = sens_series(h, now, window, |p| p.mclk);
        legend_row(ui, &[(theme::S_BLUE, "Núcleo (sclk)", Key::Line), (theme::S_ORANGE, "Memória (mclk)", Key::Line)]);
        base_plot("plot-clk", 80.0, "MHz", 0).include_y(0.0).show(ui, |p| {
            x_bounds(p, window);
            p.line(line("Núcleo (sclk)", sclk, theme::S_BLUE));
            p.line(line("Memória (mclk)", mclk, theme::S_ORANGE));
        });
    });
    ui.add_space(4.0);

    // ventoinha e uso lado a lado (pequenos múltiplos, uma série cada)
    ui.columns(2, |cols| {
        theme::card().show(&mut cols[0], |ui| {
            card_header(ui, "Ventoinha", &s.fan_rpm.map_or("n/d".into(), |v| format!("{v:.0}")), "rpm", Some(theme::muted(format!("PWM {}", theme::opt(s.fan_percent, 0, "%")))));
            let fan = sens_series(h, now, window, |p| p.fan_rpm);
            base_plot("plot-fan", 64.0, "rpm", 0).include_y(0.0).show(ui, |p| {
                x_bounds(p, window);
                p.line(line("", fan, theme::S_BLUE).fill(0.0).fill_alpha(0.10));
            });
        });
        theme::card().show(&mut cols[1], |ui| {
            card_header(ui, "Uso da GPU", &s.busy_percent.map_or("n/d".into(), |v| format!("{v:.0}")), "%", Some(theme::muted(format!("média {}", theme::opt(h.sens_mean(window, |p| p.busy), 0, "%")))));
            let busy = sens_series(h, now, window, |p| p.busy);
            base_plot("plot-busy", 64.0, "%", 0).include_y(0.0).include_y(100.0).show(ui, |p| {
                x_bounds(p, window);
                p.line(line("", busy, theme::S_BLUE).fill(0.0).fill_alpha(0.10));
            });
        });
    });
    ui.add_space(4.0);

    // VRAM
    theme::card().show(ui, |ui| {
        let used = s.vram_used_mb();
        let total = s.vram_total_mb();
        card_header(
            ui,
            "VRAM",
            &used.map_or("n/d".into(), |v| theme::num(v as f64 / 1024.0, 2)),
            &total.map_or("GB".into(), |t| format!("/ {} GB", theme::num(t as f64 / 1024.0, 1))),
            Some(theme::muted(format!(
                "módulos + alvos ≈ {} · ballast alocado {} MB",
                theme::opt(Some(cx.module_stats.vram_bytes as f32 / 1048576.0), 0, "MB"),
                cx.ballast_allocated_mb
            ))),
        );
        if let (Some(u), Some(t)) = (used, total) {
            let c = if u / t > 0.92 { theme::SERIOUS } else { theme::S_BLUE };
            theme::meter(ui, ui.available_width(), 5.0, u / t, c);
        }
        let v = sens_series(h, now, window, |p| p.vram_used_mb / 1024.0);
        let mut plot = base_plot("plot-vram", 64.0, "GB", 2).include_y(0.0);
        if let Some(t) = total {
            plot = plot.include_y(t as f64 / 1024.0);
        }
        plot.show(ui, |p| {
            x_bounds(p, window);
            p.line(line("", v, theme::S_BLUE).fill(0.0).fill_alpha(0.10));
            if let Some(t) = total {
                p.hline(HLine::new("", t as f64 / 1024.0).color(INK_2).width(1.0).style(LineStyle::dashed_loose()));
            }
        });
    });

    ui.add_space(6.0);
    let pcie = s.pcie.clone().unwrap_or_else(|| "n/d".into());
    ui.label(theme::muted(format!("PCIe {pcie} · {} · erros de validação: {}", s.card, cx.info.validation_errors)));
}
