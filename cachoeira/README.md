# Cachoeira · GPU Bench

A demanding real-time scene for benchmarking and stress-testing the GPU. It features a waterfall, a lake with FFT waves, a mirrored monolith, chrome spheres, grass, rocks, and a volumetric sky. The interface lets you toggle and tune each effect, watch live charts, and run a scored benchmark.

Built with Rust, wgpu 30 (Vulkan), and egui 0.38. See the [repository README](../README.md) for setup and screenshots.

## Running the app

From the repository root:

```bash
./visual
./visual --preset ultra
./visual --set render.render_scale=1.5 --set water.fft_size=512
```

The presets are `baixo` (Low), `medio` (Medium), `alto` (High, the default), `ultra` (Ultra), `extremo` (Extreme), and `insano` (Insane).

The app opens in cinematic mode. The roughly two-minute loop approaches from high above the south, skims the grass, circles the spheres, and crosses the lake near the waterline. It climbs the cliff at the waterfall, flies over the river and canyon, then returns over the top of the falls and passes the mirror. The benchmark follows the same route. Drag with the right mouse button or use the movement keys to take control of the camera.

## Controls

| Key | Action |
| --- | --- |
| `C` | Cycle through cinematic, orbit, and free camera modes |
| Right mouse button + mouse movement | Look around and switch to free camera mode |
| `W A S D` / `Q E` / `Shift` | Move / descend or climb / move faster |
| Mouse wheel | Adjust movement speed in free camera mode or zoom in orbit mode |
| `1`–`7` | Jump to the overview, waterfall, lake, mirror, spheres, grass, or canyon |
| `P` | Pause the animation while the GPU continues rendering |
| `B` | Start the benchmark |
| `F1` | Show or hide the interface |
| `F8` | Mute or unmute ambient audio |
| `F11` | Toggle fullscreen |
| `F12` | Save a screenshot to `~/Pictures/cachoeira/` |
| `Esc` | Stop the benchmark or exit fullscreen |

## GPU load by section

Tooltips identify which GPU resources each setting stresses. Section headers show GPU timings for that part of the scene.

| Section | Settings | Main GPU load |
| --- | --- | --- |
| General | Time of day, wind, camera, field of view, wireframe | Visual settings |
| Rendering | Internal resolution (up to 2× in each dimension, or 4× the pixels), opaque scene redraws, present mode, FPS cap | Fill rate, geometry |
| Geometry | Terrain grid (up to 4096², about 33 million triangles), level of detail, draw distance, up to 200,000 rocks, up to 4 million grass blades generated per frame | Geometry, compute |
| Textures | Procedural textures up to 8K, anisotropic filtering, layers per pixel, parallax occlusion mapping, triplanar mapping, detail noise | Texture units, VRAM bandwidth, shader arithmetic |
| Lighting & shadows | Shadow maps up to 8192 pixels per side, cascades, PCF filtering, draw distance | Geometry, texture units |
| Reflections & mirror | Planar lake and mirror reflections that redraw the scene, dynamic six-face cubemap, extra spheres, reflection bounces, environment samples | Geometry, texture units, shader arithmetic |
| Water | FFT waves up to 1024² across three cascades, mesh, refraction, caustics, foam, ripples | Compute, texture units, shader arithmetic |
| Waterfall | Up to 4 million particles simulated on the GPU, particle size, simulation substeps, falling-water layers, mist | Compute, fill rate, shader arithmetic |
| Atmosphere | Sky sampling steps, volumetric clouds and fog, light shafts, 3D noise | Shader arithmetic, texture units |
| Post-processing | SSAO, bloom, depth of field, motion blur, auto exposure, FXAA, CAS sharpening | Texture units, shader arithmetic |
| Compute stress | Fused multiply-add workload with adjustable load, VRAM ballast that allocates and sweeps up to about 12 GB | Shader arithmetic, VRAM bandwidth |
| Thermal protection | GPU junction temperature limit and automatic throttling | — |

The right panel shows FPS, frame times, 1% lows, GPU timings by section, temperature, power, clock speeds, fan speed, utilization, and VRAM usage. The Insane preset (`insano`) uses a 2× internal render scale and puts the GPU under sustained load. Expect low frame rates and a less responsive desktop while it runs.

## CLI reference

```text
cachoeira [--preset PRESET] [--set KEY=VALUE ...] [--width W --height H]
          [--adapter SUBSTRING] [--backend vulkan|gl|auto]
cachoeira --headless [--width 1920 --height 1080] [--preset alto]
          [--set KEY=VALUE ...] [--frames 120] [--warmup 30]
          [--shot NAME|all|a,b,cine@T] [--screenshot FILE.png | DIR]
          [--ui] [--bench SECONDS] [--json REPORT.json] [--time T] [--list-settings]
```

- `--set dotted.key=value` overrides a setting. `--list-settings` prints all settings as JSON.
- `--shot all --screenshot DIR/` writes `DIR/<shot>.png`. Use `--shot cine@40,cine@90` to capture the cinematic route at 40 and 90 seconds.
- `--bench 60` runs the timed cinematic benchmark and includes the result in the report. Use `--json` to save it.
- Headless mode exits with code 2 if it encounters a wgpu validation or shader compilation error.
- Benchmark history is saved to `~/.local/share/cachoeira/results.json`. Set `XDG_DATA_HOME` to a temporary directory to keep test runs out of your regular history.
- To capture a UI state, set `CACHOEIRA_UI_DEMO=result|history|config|bench|stress|sections` and use `--headless --ui`. The selected panel opens on the first frame.

## Ambient audio

The waterfall and lake sound louder up close and stay audible at a distance. Grass and leaves rustle with the wind. Press `F8` to mute or unmute the mix. The launcher provides FFmpeg and PipeWire for playback. Headless runs are silent.

The effects come from ElevenLabs Explore: [waterfall](https://elevenlabs.io/app/sound-effects?audioId=uRdo8fNUrVbJlVFr35GI),
[running water](https://elevenlabs.io/app/sound-effects?audioId=5JCsJo0qe6zEgU3yaFwM),
[wind](https://elevenlabs.io/app/sound-effects?audioId=qKzmUlBJnBnE2MMweL5t),
[grass](https://elevenlabs.io/app/sound-effects?audioId=MmFnPQLbPVbosOxS2Buq),
[leaves](https://elevenlabs.io/app/sound-effects?audioId=B0P4BtC3n3Gqck9gbcPV),
and [birds](https://elevenlabs.io/app/sound-effects?audioId=Es9krJCqSXeEbX3XT1sh).
