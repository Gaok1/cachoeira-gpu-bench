# Cachoeira · GPU Bench

A GPU benchmark and stress test for Linux, built in Rust with wgpu and egui. Its real-time scene features a canyon, a waterfall, a lake with waves, a mirrored monolith, and chrome spheres. Explore the scene and tune the load in the interactive window, or run headlessly to compare configurations.

![Wide view of the canyon with a lake and a waterfall in the distance](docs/screenshots/overview.webp)

## Downloads

[GitHub Releases](https://github.com/Gaok1/cachoeira-gpu-bench/releases) provides prebuilt Linux and Windows x64 archives. Each contains the executable and its audio files. See [how to run a release](docs/running-a-release.md) for system requirements.

## Building from source

Tested on NixOS with Rust 1.98, Vulkan, and PipeWire. You need Nix with `nix-shell`, Rust with Cargo, and a Vulkan driver. The launcher loads the system libraries, FFmpeg, and the audio player through `nix-shell`. The window supports Wayland and X11.

```bash
git clone git@github.com:Gaok1/cachoeira-gpu-bench.git
cd cachoeira-gpu-bench
./visual
```

The app starts with a cinematic flythrough on the **High** preset (`alto`). There are six presets, from `baixo` (Low) to `insano` (Insane). Start with `./visual --preset baixo` for a lighter GPU load.

| Key | Action |
| --- | --- |
| `1`–`7` | Jump to the overview, waterfall, lake, mirror, spheres, grass, or canyon |
| `C` | Cycle through cinematic, orbit, and free camera modes |
| Right mouse button + mouse movement, `W A S D Q E` | Look and move in free camera mode. Hold `Shift` to move faster |
| `F1` / `F11` | Toggle the interface / toggle fullscreen |
| `F8` | Mute or unmute ambient audio |
| `P` | Pause or resume the animation |
| `F12` | Save a screenshot to `~/Pictures/cachoeira/` |
| `B` / `Esc` | Start / stop the benchmark |

## Screenshots

| Waterfall | Lake |
| --- | --- |
| ![Water cascading past a cliff and splashing into the pool](docs/screenshots/waterfall.webp) | ![Waves and reflections on the lake](docs/screenshots/lake.webp) |
| **Mirror** | **Spheres** |
| ![Mirrored monolith reflecting the landscape](docs/screenshots/mirror.webp) | ![Chrome spheres on the shore](docs/screenshots/spheres.webp) |
| **Grass** | **Canyon** |
| ![Grass in the foreground with the canyon behind it](docs/screenshots/grass.webp) | ![View of the canyon and the river above the cliff](docs/screenshots/canyon.webp) |

## Benchmarking

The interface displays FPS, CPU and GPU timings, GPU timings by render pass and module, VRAM usage, and any sensors the driver exposes. You can disable parts of the scene, increase the internal resolution, and tune the compute load and VRAM allocation independently.

Generate screenshots and measure performance without opening a window. Run this from the repository root:

```bash
./visual --headless --preset alto --width 1920 --height 1080 \
  --shot all --frames 120 --warmup 30 \
  --screenshot "$PWD/captures" --json "$PWD/captures/report.json"
```

This saves all seven shots and measures performance from the overview camera. Use `--bench 30` for a timed run along the cinematic route. Run `./visual --list-settings` to see the available settings. For example, `--set water.fft_size=512` changes the FFT resolution for the waves.

| GPU and configuration | Average FPS | 1% low | GPU time per frame |
| --- | ---: | ---: | ---: |
| Radeon RX 9060 XT · RADV / Mesa 26.1.8 · High · 1920×1080 | 67.0 | 30.8 | 10.75 ms |

This run measured 120 frames with zero wgpu validation errors and zero out-of-memory errors. The [JSON report](docs/benchmarks/rx-9060-xt-alto-1080p.json) includes timings by module and render pass, the internal resolution, and available sensor readings.

## How the scene is built

- Terrain and materials are generated procedurally. The scene uses instanced rocks and grass blades generated on the GPU.
- The lake uses FFT waves, planar reflections, and refraction. The waterfall combines a falling sheet of water, splash particles, and mist.
- The monolith uses planar reflections, and the spheres use a cubemap. The sky includes volumetric clouds, and post-processing includes exposure and bloom.
- In the interactive window, the waterfall and lake get louder as you approach and stay audible from farther away. Grass and leaves rustle with the wind, alongside ambient wind and birdsong. Headless runs are silent.

The renderer, GPU setup, and profiler live in [`cachoeira/src/`](cachoeira/src/). Scene modules are in [`cachoeira/src/modules/`](cachoeira/src/modules/) and shaders are in [`cachoeira/shaders/`](cachoeira/shaders/). See the [application guide](cachoeira/README.md) for the CLI reference, controls, and ElevenLabs sound credits.

Run the tests from the repository root:

```bash
nix-shell cachoeira/shell.nix --run 'cargo test --manifest-path cachoeira/Cargo.toml --release --locked'
```

## CI and releases

[GitHub Actions](https://github.com/Gaok1/cachoeira-gpu-bench/actions) runs tests, builds the app, and uploads packages for Linux and Windows x64 on pushes to `main` and on pull requests. Push a version tag such as `v0.1.0` to publish both packages and their SHA-256 checksums as a GitHub Release.
