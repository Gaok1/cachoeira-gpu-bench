//! Materiais do terreno (dono: terrain): 5 texture arrays procedurais geradas por compute
//! (`shaders/materials_gen.wgsl`) na resolução escolhida, com mips por compute de downsample,
//! instaladas em SharedResources (group 1: albedo sRGB, normal xy+AO+rugosidade, altura r8).
//! Layers: 0 rocha estratificada, 1 musgo/grama, 2 areia com seixos, 3 rocha molhada, 4 cascalho.
//!
//! O compute escreve texels empacotados em buffers (u32) e o encoder copia para as texturas:
//! funciona para rgba8 sRGB e r8, que não aceitam storage. Gera por tiles de até 2048² e envia
//! uma submissão por layer (nenhum dispatch passa de poucos ms, mesmo em 8192²).

use std::num::NonZeroU64;

use serde::{Deserialize, Serialize};

use crate::gpu::{self, Gpu};
use crate::pipeline::{self, entry};
use crate::settings::{Load, Preset, slider_u32};
use crate::shader;
use crate::shared::{MATERIAL_LAYERS, SharedResources};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TextureSettings {
    /// Lado das texturas de material geradas (512..8192, potência de 2).
    pub resolution: u32,
    /// Anisotropia do sampler de material (1..16).
    pub anisotropy: u32,
    /// Camadas de material misturadas por pixel (1..4).
    pub layers_sampled: u32,
}

impl Default for TextureSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl TextureSettings {
    pub fn preset(p: Preset) -> Self {
        Self {
            resolution: p.pick([512, 1024, 2048, 2048, 4096, 8192]),
            anisotropy: p.pick([1, 4, 8, 16, 16, 16]),
            layers_sampled: p.pick([1, 2, 2, 3, 3, 4]),
        }
    }

    /// Resolução efetiva (potência de 2 entre 512 e 8192).
    pub fn effective_resolution(&self) -> u32 {
        self.resolution.clamp(512, 8192).next_power_of_two().min(8192)
    }

    /// MB de VRAM das texturas de material (5 layers × (albedo 4 B + normal 4 B + altura 1 B), com mips).
    pub fn vram_mb(&self) -> f32 {
        let r = self.effective_resolution();
        let m = gpu::mip_count(r, r);
        let b = gpu::texture_bytes(r, r, MATERIAL_LAYERS, m, 9);
        b as f32 / (1024.0 * 1024.0)
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        let mut e = (self.effective_resolution() as f32).log2().round() as u32;
        ui.add(
            egui::Slider::new(&mut e, 9..=13)
                .text("Resolução das texturas")
                .custom_formatter(|n, _| format!("{}", 1u32 << (n as u32))),
        )
        .on_hover_text(
            "Lado das 5 texturas de material (rocha, musgo, areia com seixos, rocha molhada, cascalho), \
             geradas por compute com mips. Mais resolução = mais memória e mais banda lida por amostra \
             de perto; regerar em 8192 leva alguns décimos de segundo.\nEstressa: banda de VRAM",
        );
        self.resolution = 1 << e;
        ui.label(format!("≈ {:.0} MB de VRAM", self.vram_mb()));
        slider_u32(
            ui,
            "Anisotropia",
            &mut self.anisotropy,
            1..=16,
            "Filtragem anisotrópica do sampler de material: até 16 amostras por leitura em superfícies \
             vistas de lado (chão ao longe, paredão).",
            Some(Load::Texture),
        );
        slider_u32(
            ui,
            "Camadas por pixel",
            &mut self.layers_sampled,
            1..=4,
            "Quantos materiais são amostrados e misturados por altura em cada pixel do terreno \
             (cada camada = 3 texturas × 3 projeções com triplanar).",
            Some(Load::Texture),
        );
    }
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MgParams {
    origin: [u32; 2],
    size: [u32; 2],
    mip_size: u32,
    layer: u32,
    pitch_rgba: u32,
    pitch_h: u32,
    base_res: f32,
    _pad: [u32; 3],
}

const PARAM_STRIDE: u64 = 256;
const TILE: u32 = 2048;

struct MgPipelines {
    /// Um pipeline de geração por layer (MG_LAYER constante).
    generate: Vec<wgpu::ComputePipeline>,
    downsample: wgpu::ComputePipeline,
    bgl: wgpu::BindGroupLayout,
}

/// Texturas de material geradas e instaladas.
pub struct Materials {
    pipes: Option<MgPipelines>,
    resolution: u32,
    textures: Option<(wgpu::Texture, wgpu::Texture, wgpu::Texture)>,
    aniso: u32,
}

impl Default for Materials {
    fn default() -> Self {
        Self::new()
    }
}

fn align256(x: u32) -> u32 {
    x.div_ceil(256) * 256
}

impl Materials {
    pub fn new() -> Self {
        Self { pipes: None, resolution: 0, textures: None, aniso: 0 }
    }

    pub fn resolution(&self) -> u32 {
        self.resolution
    }

    pub fn vram_bytes(&self) -> u64 {
        if self.textures.is_none() {
            return 0;
        }
        let r = self.resolution;
        gpu::texture_bytes(r, r, MATERIAL_LAYERS, gpu::mip_count(r, r), 9)
    }

    /// Gera (se a resolução mudou) e instala as texturas e o sampler anisotrópico.
    pub fn prepare(&mut self, gpu: &Gpu, shared: &mut SharedResources, s: &TextureSettings) {
        let res = s.effective_resolution();
        if self.resolution != res || self.textures.is_none() {
            let t0 = std::time::Instant::now();
            self.generate(gpu, shared, res);
            log::info!(
                "materiais {res}² × {} layers gerados ({:.0} MB, CPU {:.1} ms)",
                MATERIAL_LAYERS,
                self.vram_bytes() as f32 / 1048576.0,
                t0.elapsed().as_secs_f32() * 1000.0
            );
        }
        let aniso = s.anisotropy.clamp(1, 16);
        if self.aniso != aniso {
            self.aniso = aniso;
            shared.set_material_sampler(gpu.sampler("material", wgpu::AddressMode::Repeat, wgpu::FilterMode::Linear, aniso as u16));
        }
    }

    fn pipelines(&mut self, gpu: &Gpu) -> &MgPipelines {
        if self.pipes.is_none() {
            let src = include_str!("../../shaders/materials_gen.wgsl");
            let modules: Vec<wgpu::ShaderModule> = (0..MATERIAL_LAYERS)
                .map(|l| shader::create_parts(gpu, &format!("materials_gen {l}"), &[&format!("const MG_LAYER: u32 = {l}u;\n"), src]))
                .collect();
            let d2a = wgpu::TextureViewDimension::D2Array;
            let bgl = pipeline::bind_group_layout(
                gpu,
                "materials_gen",
                &[
                    wgpu::BindGroupLayoutEntry {
                        binding: 0,
                        visibility: wgpu::ShaderStages::COMPUTE,
                        ty: wgpu::BindingType::Buffer {
                            ty: wgpu::BufferBindingType::Uniform,
                            has_dynamic_offset: true,
                            min_binding_size: NonZeroU64::new(std::mem::size_of::<MgParams>() as u64),
                        },
                        count: None,
                    },
                    entry::storage(1, false),
                    entry::storage(2, false),
                    entry::storage(3, false),
                    entry::texture(4, d2a, false),
                    entry::texture(5, d2a, false),
                    entry::texture(6, d2a, false),
                ],
            );
            let layout = pipeline::layout(gpu, "materials_gen", &[None, None, Some(&bgl)]);
            let generate = modules.iter().map(|m| pipeline::compute_pipeline(gpu, "materials gen", m, "mg_generate", &layout)).collect();
            let downsample = pipeline::compute_pipeline(gpu, "materials mips", &modules[0], "mg_downsample", &layout);
            self.pipes = Some(MgPipelines { generate, downsample, bgl });
        }
        self.pipes.as_ref().unwrap()
    }

    fn generate(&mut self, gpu: &Gpu, shared: &mut SharedResources, res: u32) {
        // solta as antigas antes de alocar (8192² ≈ 3,4 GB)
        if let Some((a, n, h)) = self.textures.take() {
            a.destroy();
            n.destroy();
            h.destroy();
        }
        let layers = MATERIAL_LAYERS;
        let mips = gpu::mip_count(res, res);
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        let (albedo, oom_a) = gpu.oom_scope(|| {
            gpu.texture_layers("material_albedo", (res, res), layers, wgpu::TextureFormat::Rgba8UnormSrgb, mips, usage)
        });
        let normal = gpu.texture_layers("material_normal", (res, res), layers, wgpu::TextureFormat::Rgba8Unorm, mips, usage);
        let height = gpu.texture_layers("material_height", (res, res), layers, wgpu::TextureFormat::R8Unorm, mips, usage);
        if let Some(e) = oom_a {
            log::error!("sem memória para materiais {res}²: {e}");
        }

        // tiles de cada mip (o mip 0 gera, os outros fazem downsample do anterior)
        struct Job {
            mip: u32,
            layer: u32,
            origin: (u32, u32),
            size: (u32, u32),
        }
        let mut jobs: Vec<Job> = Vec::new();
        for layer in 0..layers {
            for mip in 0..mips {
                let ms = (res >> mip).max(1);
                let t = TILE.min(ms);
                for ty in 0..ms.div_ceil(t) {
                    for tx in 0..ms.div_ceil(t) {
                        let ox = tx * t;
                        let oy = ty * t;
                        jobs.push(Job { mip, layer, origin: (ox, oy), size: (t.min(ms - ox), t.min(ms - oy)) });
                    }
                }
            }
        }
        let params: Vec<u8> = jobs
            .iter()
            .flat_map(|j| {
                let p = MgParams {
                    origin: [j.origin.0, j.origin.1],
                    size: [j.size.0, j.size.1],
                    mip_size: (res >> j.mip).max(1),
                    layer: j.layer,
                    pitch_rgba: align256(j.size.0 * 4) / 4,
                    pitch_h: align256(j.size.0) / 4,
                    base_res: res as f32,
                    _pad: [0; 3],
                };
                let mut v = bytemuck::bytes_of(&p).to_vec();
                v.resize(PARAM_STRIDE as usize, 0);
                v
            })
            .collect();
        let param_buf = gpu.buffer_init("materials params", &params, wgpu::BufferUsages::UNIFORM);
        let t = TILE.min(res);
        let rgba_bytes = (align256(t * 4) * t) as u64;
        let h_bytes = (align256(t) * t) as u64;
        let su = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC;
        let buf_a = gpu.buffer("materials albedo staging", rgba_bytes, su);
        let buf_n = gpu.buffer("materials normal staging", rgba_bytes, su);
        let buf_h = gpu.buffer("materials height staging", h_bytes, su);

        // um bind group por mip de origem (o mip 0 liga as views do próprio mip 0, sem uso)
        let d2a = wgpu::TextureViewDimension::D2Array;
        let pipes = self.pipelines(gpu);
        let mut bgs = Vec::with_capacity(mips as usize);
        for m in 0..mips {
            let src = m.saturating_sub(1);
            let va = gpu::mip_view(&albedo, src, d2a, "mat src albedo");
            let vn = gpu::mip_view(&normal, src, d2a, "mat src normal");
            let vh = gpu::mip_view(&height, src, d2a, "mat src height");
            let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("materials_gen"),
                layout: &pipes.bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                            buffer: &param_buf,
                            offset: 0,
                            size: NonZeroU64::new(std::mem::size_of::<MgParams>() as u64),
                        }),
                    },
                    wgpu::BindGroupEntry { binding: 1, resource: buf_a.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: buf_n.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: buf_h.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&va) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&vn) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&vh) },
                ],
            });
            bgs.push(bg);
        }

        let copy = |enc: &mut wgpu::CommandEncoder, buf: &wgpu::Buffer, tex: &wgpu::Texture, j: &Job, pitch: u32| {
            enc.copy_buffer_to_texture(
                wgpu::TexelCopyBufferInfo {
                    buffer: buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(pitch), rows_per_image: Some(j.size.1) },
                },
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: j.mip,
                    origin: wgpu::Origin3d { x: j.origin.0, y: j.origin.1, z: j.layer },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d { width: j.size.0, height: j.size.1, depth_or_array_layers: 1 },
            );
        };

        // uma submissão por layer
        for layer in 0..layers {
            shader::checked(gpu, "materials_gen dispatch", || {
                gpu.submit_now("materials_gen", |enc| {
                    for (idx, j) in jobs.iter().enumerate().filter(|(_, j)| j.layer == layer) {
                        {
                            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("materials_gen"), timestamp_writes: None });
                            pass.set_pipeline(if j.mip == 0 { &pipes.generate[j.layer as usize] } else { &pipes.downsample });
                            pass.set_bind_group(2, &bgs[j.mip as usize], &[(idx as u64 * PARAM_STRIDE) as u32]);
                            pass.dispatch_workgroups(j.size.0.div_ceil(4).div_ceil(16), j.size.1.div_ceil(8), 1);
                        }
                        copy(enc, &buf_a, &albedo, j, align256(j.size.0 * 4));
                        copy(enc, &buf_n, &normal, j, align256(j.size.0 * 4));
                        copy(enc, &buf_h, &height, j, align256(j.size.0));
                    }
                });
            });
        }

        shared.set_materials(
            gpu::full_view(&albedo, d2a, "material_albedo"),
            gpu::full_view(&normal, d2a, "material_normal"),
            gpu::full_view(&height, d2a, "material_height"),
        );
        self.textures = Some((albedo, normal, height));
        self.resolution = res;
    }
}
