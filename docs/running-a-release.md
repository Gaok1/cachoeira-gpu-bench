# Running Cachoeira GPU Bench

Extract the entire archive before running the app. Keep the `assets` directory next to the executable.

| Package | Requirements | Start the app |
| --- | --- | --- |
| Linux x64 | A Linux distribution with glibc 2.39 or newer, a Vulkan driver, and Wayland or X11 libraries (including libxkbcommon). For sound, install FFmpeg and PipeWire's `pw-play`. | Run `./cachoeira` from the extracted directory. |
| Windows x64 | Windows 10 or later, an x64 Vulkan driver, and the Microsoft Visual C++ x64 Redistributable if it is missing. For sound, install an FFmpeg build that includes both `ffmpeg.exe` and `ffplay.exe` and add its `bin` folder to `PATH`. | Double-click `cachoeira.exe`, or run `.\cachoeira.exe` in PowerShell. |

On NixOS, use a compatibility layer such as nix-ld for the generic Linux executable, or build from source with `./visual`.

Start with `--preset baixo` for a lighter GPU load. Press `F8` to mute or unmute the ambient audio. Run with `--help` for other options.

Ambient effects are from ElevenLabs Explore. The [application guide](https://github.com/Gaok1/cachoeira-gpu-bench/blob/main/cachoeira/README.md#ambient-audio) lists the sources.
