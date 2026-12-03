//! Mixagem estéreo da cena, com decodificação e saída fora da thread de render.

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering::Relaxed};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use glam::{Vec2, Vec3, Vec3Swizzles};

use crate::settings::Settings;
use crate::world::{self, World};

const RATE: usize = 48_000;
const BLOCK_FRAMES: usize = 480;
const OVERLAP: usize = RATE / 5;
const TRACKS: [&str; 6] = [
    "cachoeira_loop.opus",
    "agua_corrente.opus",
    "vento.opus",
    "vegetacao_grama.opus",
    "vegetacao_folhas.opus",
    "passaros.opus",
];

#[derive(Default)]
struct Controls {
    muted: AtomicBool,
    stopping: AtomicBool,
    gains: [AtomicU32; TRACKS.len()],
}

#[derive(Default)]
pub struct AmbientAudio {
    controls: Arc<Controls>,
    player: Option<Child>,
    worker: Option<JoinHandle<()>>,
    last_update: Option<Instant>,
}

impl AmbientAudio {
    pub fn new() -> Self {
        let mut audio = Self::default();
        if let Err(err) = audio.start() {
            log::warn!("áudio ambiente indisponível: {err:#}");
        }
        audio
    }

    fn start(&mut self) -> Result<()> {
        let mut player = playback_command()
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .spawn()
            .context("start the ambient audio player")?;
        let input = player.stdin.take().expect("stdin configurado como pipe");
        self.player = Some(player);
        let controls = Arc::clone(&self.controls);
        self.worker = Some(
            thread::Builder::new()
                .name("cachoeira-audio".into())
                .spawn(move || {
                    if let Err(err) = play(input, &controls)
                        && !controls.stopping.load(Relaxed)
                    {
                        log::warn!("reprodução do áudio ambiente interrompida: {err}");
                    }
                })?,
        );
        Ok(())
    }

    pub fn update(&mut self, now: Instant, camera: Vec3, world: &World, settings: &Settings) {
        // A thread de áudio interpola as mudanças entre as amostras.
        if self
            .last_update
            .is_some_and(|last| now - last < Duration::from_millis(33))
        {
            return;
        }
        self.last_update = Some(now);
        for (gain, value) in self
            .controls
            .gains
            .iter()
            .zip(scene_gains(camera, world, settings))
        {
            gain.store(value.to_bits(), Relaxed);
        }
    }

    pub fn toggle(&self) {
        self.controls.muted.fetch_xor(true, Relaxed);
    }
}

impl Drop for AmbientAudio {
    fn drop(&mut self) {
        self.controls.stopping.store(true, Relaxed);
        if let Some(mut player) = self.player.take() {
            let _ = player.kill();
            let _ = player.wait();
        }
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn audio_command(program: &str) -> Command {
    #[cfg(target_os = "windows")]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        let mut command = Command::new(program);
        command.creation_flags(CREATE_NO_WINDOW);
        command
    }
    #[cfg(not(target_os = "windows"))]
    Command::new(program)
}

#[cfg(target_os = "windows")]
fn playback_command() -> Command {
    let mut command = audio_command("ffplay");
    command.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nodisp",
        "-autoexit",
        "-f",
        "f32le",
        "-sample_rate",
        "48000",
        "-ch_layout",
        "stereo",
        "-i",
        "pipe:0",
    ]);
    command
}

#[cfg(not(target_os = "windows"))]
fn playback_command() -> Command {
    let mut command = audio_command("pw-play");
    command.args([
        "--raw", "--format", "f32", "--rate", "48000", "--channels", "2",
        "--properties",
        r#"{ application.name = "Cachoeira GPU Bench" node.name = "cachoeira-ambiente" media.name = "Cachoeira" }"#,
        "-",
    ]);
    command
}

fn audio_assets_dir() -> PathBuf {
    // Release archives keep assets next to the executable, independently of the working directory.
    if let Ok(executable) = std::env::current_exe()
        && let Some(parent) = executable.parent()
    {
        let bundled = parent.join("assets");
        if bundled.is_dir() {
            return bundled;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets")
}

fn scene_gains(camera: Vec3, world: &World, settings: &Settings) -> [f32; TRACKS.len()] {
    let ground = world.height_at(camera.x, camera.z);
    let height = (camera.y - ground).max(0.0);
    let lake_radius = ((camera.xz() - world::LAKE_CENTER) / world::LAKE_RADII).length();
    let lake_distance = Vec2::new(
        (lake_radius - 1.0).max(0.0) * world::LAKE_RADII.min_element(),
        camera.y - world::WATER_LEVEL,
    )
    .length();
    let fall_distance = camera.distance(world::FALL_IMPACT);
    let fall_near = fall_distance / 135.0;
    let waterfall = if settings.waterfall.enabled {
        0.12 + 0.20 / (1.0 + fall_near * fall_near)
    } else {
        0.0
    };
    let water = if settings.water.enabled {
        0.045 + 0.09 * (1.0 - lake_distance / 90.0).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let wind_strength = settings.vegetation.wind_strength.clamp(0.0, 2.0);
    let greenery = (1.0 - height / 28.0).clamp(0.0, 1.0);
    let vegetation = if settings.vegetation.grass_enabled && settings.vegetation.grass_count > 0 {
        // Perto do chão seco, o farfalhar se destaca sobre o fundo do cânion.
        let nearby = if ground > world::WATER_LEVEL + 0.2 {
            greenery
        } else {
            0.0
        };
        wind_strength.sqrt() * (0.22 + 0.78 * nearby)
    } else {
        0.0
    };
    [
        waterfall,
        water,
        0.70 + 0.15 * wind_strength,
        1.10 * vegetation,
        0.85 * vegetation,
        0.045 + 0.045 * greenery,
    ]
}

struct Track {
    samples: Vec<[f32; 2]>,
    cursor: usize,
    gain: f32,
}

impl Track {
    fn load(path: &std::path::Path) -> Result<Self> {
        let name = path.display();
        let out = audio_command("ffmpeg")
            .args(["-nostdin", "-v", "error", "-i"])
            .arg(path)
            .args(["-f", "f32le", "-ar", "48000", "-ac", "2", "pipe:1"])
            .output()
            .with_context(|| format!("decodificar {name}"))?;
        ensure!(out.status.success(), "ffmpeg falhou ao decodificar {name}");
        let mut frames = out.stdout.chunks_exact(8);
        let mut samples: Vec<[f32; 2]> = frames
            .by_ref()
            .map(|frame| {
                [
                    f32::from_le_bytes(frame[..4].try_into().unwrap()),
                    f32::from_le_bytes(frame[4..].try_into().unwrap()),
                ]
            })
            .collect();
        ensure!(
            frames.remainder().is_empty() && samples.len() > OVERLAP * 2,
            "áudio inválido em {name}"
        );

        // A cauda entra no início do loop para evitar um estalo na emenda.
        let end = samples.len() - OVERLAP;
        for i in 0..OVERLAP {
            let blend = i as f32 / (OVERLAP - 1) as f32;
            for ch in 0..2 {
                samples[i][ch] = samples[end + i][ch] * (1.0 - blend) + samples[i][ch] * blend;
            }
        }
        samples.truncate(end);
        Ok(Self {
            samples,
            cursor: 0,
            gain: 0.0,
        })
    }

    fn mix(&mut self, output: &mut [[f32; 2]], target: f32) {
        for frame in output {
            // Aproximadamente 60 ms de suavização, inclusive ao mudar de câmera e apertar F8.
            self.gain += (target - self.gain) * (1.0 / (0.060 * RATE as f32));
            let [left, right] = self.samples[self.cursor];
            frame[0] += left * self.gain;
            frame[1] += right * self.gain;
            self.cursor += 1;
            if self.cursor == self.samples.len() {
                self.cursor = 0;
            }
        }
    }
}

fn play(mut output: impl Write, controls: &Controls) -> io::Result<()> {
    let mut tracks = Vec::new();
    let assets = audio_assets_dir();
    for (i, name) in TRACKS.iter().enumerate() {
        if controls.stopping.load(Relaxed) {
            return Ok(());
        }
        match Track::load(&assets.join(name)) {
            Ok(track) => tracks.push((i, track)),
            Err(err) => log::warn!("{err:#}"),
        }
    }
    if tracks.is_empty() {
        return Ok(());
    }

    let mut bytes = [0; BLOCK_FRAMES * 8];
    // A escrita no pipe acompanha o relógio do PipeWire.
    while !controls.stopping.load(Relaxed) {
        let mut block = [[0.0; 2]; BLOCK_FRAMES];
        let muted = controls.muted.load(Relaxed);
        for (i, track) in &mut tracks {
            let gain = if muted {
                0.0
            } else {
                f32::from_bits(controls.gains[*i].load(Relaxed))
            };
            track.mix(&mut block, gain);
        }
        for (frame, stereo) in bytes.chunks_exact_mut(8).zip(block) {
            frame[..4].copy_from_slice(&stereo[0].clamp(-1.0, 1.0).to_le_bytes());
            frame[4..].copy_from_slice(&stereo[1].clamp(-1.0, 1.0).to_le_bytes());
        }
        output.write_all(&bytes)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ambience_stays_audible_far_from_the_scene() {
        let mut world = World::new();
        world.set_heightmap(2, vec![1.0; 4]);
        let settings = Settings::default();
        let near = scene_gains(world::FALL_IMPACT, &world, &settings);
        let far = scene_gains(Vec3::new(600.0, 220.0, 650.0), &world, &settings);

        assert!(far[0] >= near[0] / 3.0 && far[0] < near[0]);
        assert!(far[1] >= 0.04);
        assert!(far[2..].iter().all(|&gain| gain > 0.0));
    }
}
