//! Cachoeira · GPU Bench: CLI, escolhe janela ou headless.
// API exposta para os módulos (nem tudo é usado pelos stubs)
#![allow(dead_code)]

mod app;
mod audio;
mod bench;
mod camera;
mod gpu;
mod headless;
mod modules;
mod pipeline;
mod profiler;
mod renderer;
mod sensors;
mod settings;
mod shader;
mod shared;
mod stats;
mod stress;
mod targets;
mod ui;
mod uicx;
mod view;
mod world;

use std::path::PathBuf;

use clap::Parser;

use crate::gpu::BackendChoice;
use crate::settings::{Preset, Settings};

#[derive(Parser, Debug, Clone)]
#[command(name = "cachoeira", about = "Cachoeira · GPU Bench: cena pesada em tempo real para estressar e medir a GPU")]
pub struct Cli {
    /// Renderiza offscreen (sem janela).
    #[arg(long)]
    pub headless: bool,
    /// Largura da saída (headless) ou da janela.
    #[arg(long)]
    pub width: Option<u32>,
    /// Altura da saída (headless) ou da janela.
    #[arg(long)]
    pub height: Option<u32>,
    /// baixo | medio | alto | ultra | extremo | insano
    #[arg(long)]
    pub preset: Option<String>,
    /// Troca um campo dos settings: --set water.fft_size=512 (repetível).
    #[arg(long = "set", value_name = "CHAVE=VALOR")]
    pub set: Vec<String>,
    /// Frames medidos (headless).
    #[arg(long, default_value_t = 120)]
    pub frames: u32,
    /// Frames de aquecimento antes de medir (headless).
    #[arg(long, default_value_t = 30)]
    pub warmup: u32,
    /// Shot nomeado ou "all" (overview, waterfall, lake, mirror, spheres, grass, canyon).
    #[arg(long)]
    pub shot: Option<String>,
    /// Arquivo .png ou diretório (com --shot all grava DIR/<shot>.png).
    #[arg(long)]
    pub screenshot: Option<PathBuf>,
    /// Desenha a UI também no headless.
    #[arg(long)]
    pub ui: bool,
    /// Roda o benchmark por N segundos (caminho cinemático) e inclui no relatório.
    #[arg(long)]
    pub bench: Option<f32>,
    /// Grava o relatório em JSON.
    #[arg(long)]
    pub json: Option<PathBuf>,
    /// Escolhe o adapter por substring do nome.
    #[arg(long)]
    pub adapter: Option<String>,
    /// Imprime os settings atuais (JSON) e sai.
    #[arg(long)]
    pub list_settings: bool,
    /// vulkan (padrão) | gl | auto
    #[arg(long, default_value = "vulkan")]
    pub backend: String,
    /// Tempo inicial da animação (s).
    #[arg(long)]
    pub time: Option<f64>,
}

impl Cli {
    pub fn backend_choice(&self) -> BackendChoice {
        BackendChoice::parse(&self.backend).unwrap_or(BackendChoice::Vulkan)
    }

    pub fn build_settings(&self) -> anyhow::Result<Settings> {
        let preset = match &self.preset {
            Some(p) => Preset::parse(p).ok_or_else(|| anyhow::anyhow!("preset desconhecido '{p}' (baixo, medio, alto, ultra, extremo, insano)"))?,
            None => Preset::Alto,
        };
        let mut s = Settings::preset(preset);
        for kv in &self.set {
            let (k, v) = kv.split_once('=').ok_or_else(|| anyhow::anyhow!("--set espera chave=valor, veio '{kv}'"))?;
            s.set_path(k.trim(), v.trim())?;
        }
        Ok(s)
    }
}

fn main() {
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("info,wgpu_core=warn,wgpu_hal=warn,naga=warn"))
        .format_timestamp_millis()
        .init();
    let cli = Cli::parse();
    let settings = match cli.build_settings() {
        Ok(s) => s,
        Err(e) => {
            eprintln!("erro: {e}");
            std::process::exit(1);
        }
    };
    if cli.list_settings {
        println!("{}", serde_json::to_string_pretty(&settings).unwrap());
        return;
    }
    let code = if cli.headless {
        match headless::run(&cli, settings) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("erro: {e:#}");
                1
            }
        }
    } else {
        match app::run(cli, settings) {
            Ok(()) => {
                if gpu::error_count() > 0 { 2 } else { 0 }
            }
            Err(e) => {
                eprintln!("erro: {e:#}");
                1
            }
        }
    };
    std::process::exit(code);
}
