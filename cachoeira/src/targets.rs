//! Alvos de render: HDR, depth, cópias, reflexos, cubemap dinâmico, shadow map, saída headless.
//! Recriados só quando o tamanho ou o setting correspondente muda (`generation` incrementa).

use crate::gpu::{self, DEPTH_FORMAT, Gpu, HDR_FORMAT, SHADOW_FORMAT, full_view, layer_view};
use crate::pipeline::{MipChain, MipGen};
use crate::settings::RenderSettings;

/// Textura + view padrão.
#[derive(Clone)]
pub struct Tex {
    pub texture: wgpu::Texture,
    pub view: wgpu::TextureView,
}

impl Tex {
    pub fn size(&self) -> (u32, u32) {
        (self.texture.width(), self.texture.height())
    }
}

const SCENE_COPY_MAX_MIPS: u32 = 5;
pub const SHADOW_LAYERS: u32 = 4;

#[derive(Clone, Copy, PartialEq, Debug)]
struct Config {
    output: (u32, u32),
    internal: (u32, u32),
    water: (u32, u32),
    mirror: (u32, u32),
    cube_res: u32,
    shadow_res: u32,
}

pub struct Targets {
    pub output_size: (u32, u32),
    /// Resolução interna = saída × render_scale.
    pub internal_size: (u32, u32),
    pub output_format: wgpu::TextureFormat,
    pub output_is_srgb: bool,

    /// Cor HDR principal (Rgba16Float; RENDER_ATTACHMENT|TEXTURE_BINDING|STORAGE_BINDING|COPY_SRC|COPY_DST).
    pub hdr: Tex,
    /// Segundo HDR do mesmo tamanho para ping-pong de pós (atmosphere/post).
    pub hdr_scratch: Tex,
    /// Depth principal (reverse-Z, Depth32Float; também TEXTURE_BINDING para SSAO/pós).
    pub depth: Tex,
    /// Cópia do HDR após o opaco, com mips (view = todos os mips).
    pub scene_color_copy: Tex,
    pub scene_color_mips: u32,
    pub scene_color_chain: MipChain,
    /// Cópia do depth após o opaco.
    pub scene_depth_copy: Tex,

    pub water_refl: Tex,
    pub water_refl_depth: Tex,
    pub mirror_refl: Tex,
    pub mirror_refl_depth: Tex,

    /// Cubemap dinâmico (view Cube com todos os mips).
    pub env_cube: Tex,
    /// Views 2D das 6 faces no mip 0 (alvos de render).
    pub env_cube_faces: Vec<wgpu::TextureView>,
    pub env_cube_depth: Tex,
    pub env_cube_res: u32,
    pub env_cube_mips: u32,
    pub env_cube_chain: MipChain,

    /// Shadow map: 2D array com 4 layers (view D2Array). Z normal.
    pub shadow: Tex,
    pub shadow_layers: Vec<wgpu::TextureView>,
    pub shadow_res: u32,

    /// Saída LDR offscreen (headless). Na janela, a saída é o swapchain.
    pub headless_output: Option<Tex>,

    /// Incrementa a cada recriação de qualquer alvo (para módulos refazerem bind groups).
    pub generation: u64,
    config: Config,
}

fn tex2d(gpu: &Gpu, label: &str, size: (u32, u32), format: wgpu::TextureFormat, mips: u32, usage: wgpu::TextureUsages) -> Tex {
    let texture = gpu.texture_2d(label, size, format, mips, usage);
    let view = full_view(&texture, wgpu::TextureViewDimension::D2, label);
    Tex { texture, view }
}

fn scaled(size: (u32, u32), s: f32) -> (u32, u32) {
    (((size.0 as f32 * s).round() as u32).max(1), ((size.1 as f32 * s).round() as u32).max(1))
}

impl Targets {
    fn config_for(output: (u32, u32), r: &RenderSettings, max_dim: u32) -> Config {
        let output = (output.0.max(1), output.1.max(1));
        let mut internal = scaled(output, r.render_scale.clamp(0.25, 2.0));
        internal.0 = internal.0.min(max_dim);
        internal.1 = internal.1.min(max_dim);
        Config {
            output,
            internal,
            water: scaled(internal, r.water_refl_scale.clamp(0.25, 1.0)),
            mirror: scaled(internal, r.mirror_refl_scale.clamp(0.25, 1.0)),
            cube_res: r.cubemap_res.clamp(16, 2048).next_power_of_two(),
            shadow_res: r.shadow_res.clamp(256, max_dim.min(16384)),
        }
    }

    pub fn new(
        gpu: &Gpu,
        mipgen: &MipGen,
        output_size: (u32, u32),
        output_format: wgpu::TextureFormat,
        r: &RenderSettings,
        headless: bool,
    ) -> Self {
        let cfg = Self::config_for(output_size, r, gpu.limits.max_texture_dimension_2d);
        let u = wgpu::TextureUsages::empty();
        let rt = wgpu::TextureUsages::RENDER_ATTACHMENT;
        let tb = wgpu::TextureUsages::TEXTURE_BINDING;
        let hdr_usage = rt | tb | wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC | wgpu::TextureUsages::COPY_DST;
        let _ = u;

        let hdr = tex2d(gpu, "hdr", cfg.internal, HDR_FORMAT, 1, hdr_usage);
        let hdr_scratch = tex2d(gpu, "hdr_scratch", cfg.internal, HDR_FORMAT, 1, hdr_usage);
        let depth = tex2d(gpu, "depth", cfg.internal, DEPTH_FORMAT, 1, rt | tb | wgpu::TextureUsages::COPY_SRC);
        let scene_color_mips = gpu::mip_count(cfg.internal.0, cfg.internal.1).min(SCENE_COPY_MAX_MIPS);
        let scene_color_copy = tex2d(gpu, "scene_color_copy", cfg.internal, HDR_FORMAT, scene_color_mips, tb | rt | wgpu::TextureUsages::COPY_DST);
        let scene_color_chain = mipgen.chain(gpu, &scene_color_copy.texture, 0..1);
        let scene_depth_copy = tex2d(gpu, "scene_depth_copy", cfg.internal, DEPTH_FORMAT, 1, tb | wgpu::TextureUsages::COPY_DST);

        let water_refl = tex2d(gpu, "water_refl", cfg.water, HDR_FORMAT, 1, rt | tb | wgpu::TextureUsages::COPY_SRC);
        let water_refl_depth = tex2d(gpu, "water_refl_depth", cfg.water, DEPTH_FORMAT, 1, rt | tb);
        let mirror_refl = tex2d(gpu, "mirror_refl", cfg.mirror, HDR_FORMAT, 1, rt | tb | wgpu::TextureUsages::COPY_SRC);
        let mirror_refl_depth = tex2d(gpu, "mirror_refl_depth", cfg.mirror, DEPTH_FORMAT, 1, rt | tb);

        let env_cube_mips = gpu::mip_count(cfg.cube_res, cfg.cube_res).min(9);
        let env_tex = gpu.texture_layers("env_cube", (cfg.cube_res, cfg.cube_res), 6, HDR_FORMAT, env_cube_mips, rt | tb | wgpu::TextureUsages::COPY_SRC);
        let env_cube = Tex { view: full_view(&env_tex, wgpu::TextureViewDimension::Cube, "env_cube"), texture: env_tex };
        let env_cube_faces = (0..6).map(|f| layer_view(&env_cube.texture, f, 0, "env_cube face")).collect();
        let env_cube_chain = mipgen.chain(gpu, &env_cube.texture, 0..6);
        let env_cube_depth = tex2d(gpu, "env_cube_depth", (cfg.cube_res, cfg.cube_res), DEPTH_FORMAT, 1, rt);

        let shadow_tex = gpu.texture_layers("shadow_map", (cfg.shadow_res, cfg.shadow_res), SHADOW_LAYERS, SHADOW_FORMAT, 1, rt | tb);
        let shadow = Tex { view: full_view(&shadow_tex, wgpu::TextureViewDimension::D2Array, "shadow_map"), texture: shadow_tex };
        let shadow_layers = (0..SHADOW_LAYERS).map(|l| layer_view(&shadow.texture, l, 0, "shadow layer")).collect();

        let headless_output = headless.then(|| {
            tex2d(gpu, "headless_output", cfg.output, output_format, 1, rt | tb | wgpu::TextureUsages::COPY_SRC)
        });

        Self {
            output_size: cfg.output,
            internal_size: cfg.internal,
            output_format,
            output_is_srgb: output_format.is_srgb(),
            hdr,
            hdr_scratch,
            depth,
            scene_color_copy,
            scene_color_mips,
            scene_color_chain,
            scene_depth_copy,
            water_refl,
            water_refl_depth,
            mirror_refl,
            mirror_refl_depth,
            env_cube,
            env_cube_faces,
            env_cube_depth,
            env_cube_res: cfg.cube_res,
            env_cube_mips,
            env_cube_chain,
            shadow,
            shadow_layers,
            shadow_res: cfg.shadow_res,
            headless_output,
            generation: 1,
            config: cfg,
        }
    }

    /// Recria o que mudou. Devolve true se algo foi recriado.
    pub fn update(&mut self, gpu: &Gpu, mipgen: &MipGen, output_size: (u32, u32), r: &RenderSettings) -> bool {
        let cfg = Self::config_for(output_size, r, gpu.limits.max_texture_dimension_2d);
        if cfg == self.config {
            return false;
        }
        // recria tudo de uma vez: simples e só acontece em mudança de setting/resize
        let generation = self.generation + 1;
        let headless = self.headless_output.is_some();
        *self = Self::new(gpu, mipgen, output_size, self.output_format, r, headless);
        self.generation = generation;
        true
    }

    /// Alvo final LDR do headless (panics na janela).
    pub fn headless_view(&self) -> &wgpu::TextureView {
        &self.headless_output.as_ref().expect("sem saída headless").view
    }

    /// Bytes de VRAM aproximados de todos os alvos.
    pub fn vram_bytes(&self) -> u64 {
        let (w, h) = self.internal_size;
        let mut b = 0;
        b += gpu::texture_bytes(w, h, 1, 1, 8) * 2; // hdr + scratch
        b += gpu::texture_bytes(w, h, 1, 1, 4) * 2; // depth + copia
        b += gpu::texture_bytes(w, h, 1, self.scene_color_mips, 8);
        let (ww, wh) = self.water_refl.size();
        b += gpu::texture_bytes(ww, wh, 1, 1, 12);
        let (mw, mh) = self.mirror_refl.size();
        b += gpu::texture_bytes(mw, mh, 1, 1, 12);
        b += gpu::texture_bytes(self.env_cube_res, self.env_cube_res, 6, self.env_cube_mips, 8);
        b += gpu::texture_bytes(self.env_cube_res, self.env_cube_res, 1, 1, 4);
        b += gpu::texture_bytes(self.shadow_res, self.shadow_res, SHADOW_LAYERS, 1, 4);
        b
    }
}
