{ pkgs ? import <nixpkgs> { } }:
let
  runtimeLibs = with pkgs; [
    vulkan-loader
    wayland
    libxkbcommon
    xorg.libX11
    xorg.libXcursor
    xorg.libXi
    xorg.libXrandr
  ];
in
pkgs.mkShell {
  nativeBuildInputs = [ pkgs.pkg-config pkgs.ffmpeg-headless pkgs.pipewire ];
  buildInputs = runtimeLibs;
  # winit e wgpu carregam essas libs via dlopen
  LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath runtimeLibs;
}
