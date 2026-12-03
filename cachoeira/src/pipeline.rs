//! Helpers de pipeline (compatíveis com Main/reflexos/cubo, sombra, tela cheia, compute),
//! estados de depth (reverse-Z e sombra), layouts de bind group e gerador de mips.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::gpu::{DEPTH_FORMAT, Gpu, HDR_FORMAT, SHADOW_FORMAT, layer_view};
use crate::shader;
use crate::shared::SharedResources;

// ---------------------------------------------------------------------------------------------
// Depth

/// Comparação padrão nas views de cor (reverse-Z: mais perto = maior).
pub const DEPTH_COMPARE_MAIN: wgpu::CompareFunction = wgpu::CompareFunction::GreaterEqual;
/// Valor de clear do depth nas views de cor (reverse-Z: far = 0).
pub const DEPTH_CLEAR_MAIN: f32 = 0.0;
/// Comparação/clear do shadow map (Z normal).
pub const DEPTH_COMPARE_SHADOW: wgpu::CompareFunction = wgpu::CompareFunction::LessEqual;
pub const DEPTH_CLEAR_SHADOW: f32 = 1.0;

/// Estado de depth para views de cor (Main/reflexos/cubo), reverse-Z.
pub fn depth_state(write: bool, compare: wgpu::CompareFunction) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: Some(write),
        depth_compare: Some(compare),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

/// Opaco: testa e escreve (GreaterEqual).
pub fn depth_opaque() -> wgpu::DepthStencilState {
    depth_state(true, DEPTH_COMPARE_MAIN)
}

/// Transparente/céu: testa sem escrever.
pub fn depth_test_only() -> wgpu::DepthStencilState {
    depth_state(false, DEPTH_COMPARE_MAIN)
}

/// Shadow map: Z normal, LessEqual, escreve, com bias por inclinação.
pub fn depth_shadow(constant_bias: i32, slope_bias: f32) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: SHADOW_FORMAT,
        depth_write_enabled: Some(true),
        depth_compare: Some(DEPTH_COMPARE_SHADOW),
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState { constant: constant_bias, slope_scale: slope_bias, clamp: 0.0 },
    }
}

// ---------------------------------------------------------------------------------------------
// Blend

/// Alpha pré-multiplicado (partículas, cachoeira).
pub const BLEND_PREMULTIPLIED: wgpu::BlendState = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
/// Alpha "normal".
pub const BLEND_ALPHA: wgpu::BlendState = wgpu::BlendState::ALPHA_BLENDING;
/// Aditivo (src + dst).
pub const BLEND_ADDITIVE: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

// ---------------------------------------------------------------------------------------------
// Layouts

/// Layout [group0, group1, extras...] para pipelines de geometria/compute que usam o common.
pub fn scene_layout(gpu: &Gpu, shared: &SharedResources, label: &str, extra: &[&wgpu::BindGroupLayout]) -> wgpu::PipelineLayout {
    let mut v: Vec<Option<&wgpu::BindGroupLayout>> = vec![Some(&shared.group0_layout), Some(&shared.group1_layout)];
    v.extend(extra.iter().map(|l| Some(*l)));
    gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: &v,
        immediate_size: 0,
    })
}

/// Layout arbitrário (None = slot vazio).
pub fn layout(gpu: &Gpu, label: &str, groups: &[Option<&wgpu::BindGroupLayout>]) -> wgpu::PipelineLayout {
    gpu.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some(label),
        bind_group_layouts: groups,
        immediate_size: 0,
    })
}

/// Atalhos para entradas de bind group layout (visível em VERTEX|FRAGMENT|COMPUTE).
pub mod entry {
    pub const ALL: wgpu::ShaderStages = wgpu::ShaderStages::VERTEX_FRAGMENT.union(wgpu::ShaderStages::COMPUTE);

    pub fn uniform(binding: u32) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: ALL,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }
    pub fn storage(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: if read_only { ALL } else { wgpu::ShaderStages::COMPUTE.union(wgpu::ShaderStages::FRAGMENT) },
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }
    }
    /// Storage só leitura também visível no vertex (instâncias geradas por compute).
    pub fn storage_ro(binding: u32) -> wgpu::BindGroupLayoutEntry {
        storage(binding, true)
    }
    pub fn texture(binding: u32, dim: wgpu::TextureViewDimension, filterable: bool) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: ALL,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: dim,
                multisampled: false,
            },
            count: None,
        }
    }
    pub fn texture_2d(binding: u32) -> wgpu::BindGroupLayoutEntry {
        texture(binding, wgpu::TextureViewDimension::D2, true)
    }
    pub fn texture_2d_unfilterable(binding: u32) -> wgpu::BindGroupLayoutEntry {
        texture(binding, wgpu::TextureViewDimension::D2, false)
    }
    pub fn depth_texture(binding: u32, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: ALL,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Depth,
                view_dimension: dim,
                multisampled: false,
            },
            count: None,
        }
    }
    pub fn storage_texture(
        binding: u32,
        format: wgpu::TextureFormat,
        access: wgpu::StorageTextureAccess,
        dim: wgpu::TextureViewDimension,
    ) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE.union(wgpu::ShaderStages::FRAGMENT),
            ty: wgpu::BindingType::StorageTexture { access, format, view_dimension: dim },
            count: None,
        }
    }
    pub fn sampler(binding: u32, kind: wgpu::SamplerBindingType) -> wgpu::BindGroupLayoutEntry {
        wgpu::BindGroupLayoutEntry { binding, visibility: ALL, ty: wgpu::BindingType::Sampler(kind), count: None }
    }
}

pub fn bind_group_layout(gpu: &Gpu, label: &str, entries: &[wgpu::BindGroupLayoutEntry]) -> wgpu::BindGroupLayout {
    gpu.device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some(label), entries })
}

/// Bind group a partir de uma lista de recursos (binding = índice na lista).
pub fn bind_group(gpu: &Gpu, label: &str, layout: &wgpu::BindGroupLayout, resources: &[wgpu::BindingResource<'_>]) -> wgpu::BindGroup {
    let entries: Vec<wgpu::BindGroupEntry> = resources
        .iter()
        .enumerate()
        .map(|(i, r)| wgpu::BindGroupEntry { binding: i as u32, resource: r.clone() })
        .collect();
    gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some(label), layout, entries: &entries })
}

// ---------------------------------------------------------------------------------------------
// Pipelines

/// Pipeline de geometria: 1 alvo HDR Rgba16Float + Depth32Float reverse-Z. Serve para Main,
/// reflexos e faces do cubo (só muda o bind group 0/1). Layout = [g0, g1, extra_layouts...].
pub struct GeometryPipeline<'a> {
    pub label: &'a str,
    pub module: &'a wgpu::ShaderModule,
    pub vs: &'a str,
    pub fs: &'a str,
    pub buffers: &'a [wgpu::VertexBufferLayout<'a>],
    pub extra_layouts: &'a [&'a wgpu::BindGroupLayout],
    pub topology: wgpu::PrimitiveTopology,
    pub strip_index_format: Option<wgpu::IndexFormat>,
    pub cull: Option<wgpu::Face>,
    pub depth_write: bool,
    pub depth_compare: wgpu::CompareFunction,
    pub blend: Option<wgpu::BlendState>,
    pub write_mask: wgpu::ColorWrites,
    /// Line exige POLYGON_MODE_LINE (gpu.caps.wireframe); o helper cai para Fill se faltar.
    pub polygon_mode: wgpu::PolygonMode,
    /// Desliga o clip de profundidade (ex.: céu). Exige DEPTH_CLIP_CONTROL.
    pub unclipped_depth: bool,
}

impl<'a> GeometryPipeline<'a> {
    /// Padrão: triângulos, cull Back, opaco (depth write, GreaterEqual), sem blend.
    pub fn new(label: &'a str, module: &'a wgpu::ShaderModule, vs: &'a str, fs: &'a str) -> Self {
        Self {
            label,
            module,
            vs,
            fs,
            buffers: &[],
            extra_layouts: &[],
            topology: wgpu::PrimitiveTopology::TriangleList,
            strip_index_format: None,
            cull: Some(wgpu::Face::Back),
            depth_write: true,
            depth_compare: DEPTH_COMPARE_MAIN,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
            polygon_mode: wgpu::PolygonMode::Fill,
            unclipped_depth: false,
        }
    }
    /// Transparente: testa sem escrever depth, com blend.
    pub fn transparent(mut self, blend: wgpu::BlendState) -> Self {
        self.depth_write = false;
        self.blend = Some(blend);
        self
    }
    pub fn buffers(mut self, b: &'a [wgpu::VertexBufferLayout<'a>]) -> Self {
        self.buffers = b;
        self
    }
    pub fn extra(mut self, l: &'a [&'a wgpu::BindGroupLayout]) -> Self {
        self.extra_layouts = l;
        self
    }
    pub fn cull(mut self, c: Option<wgpu::Face>) -> Self {
        self.cull = c;
        self
    }
    pub fn wireframe(mut self, on: bool) -> Self {
        self.polygon_mode = if on { wgpu::PolygonMode::Line } else { wgpu::PolygonMode::Fill };
        self
    }

    pub fn build(&self, gpu: &Gpu, shared: &SharedResources) -> wgpu::RenderPipeline {
        let layout = scene_layout(gpu, shared, self.label, self.extra_layouts);
        let polygon_mode = if self.polygon_mode != wgpu::PolygonMode::Fill && !gpu.caps.wireframe {
            wgpu::PolygonMode::Fill
        } else {
            self.polygon_mode
        };
        shader::checked(gpu, &format!("pipeline '{}'", self.label), || {
            gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(self.label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: self.module,
                    entry_point: Some(self.vs),
                    compilation_options: Default::default(),
                    buffers: &self.buffers.iter().cloned().map(Some).collect::<Vec<_>>(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: self.topology,
                    strip_index_format: self.strip_index_format,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: self.cull,
                    unclipped_depth: self.unclipped_depth && gpu.caps.depth_clip_control,
                    polygon_mode,
                    conservative: false,
                },
                depth_stencil: Some(depth_state(self.depth_write, self.depth_compare)),
                multisample: wgpu::MultisampleState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: self.module,
                    entry_point: Some(self.fs),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: HDR_FORMAT,
                        blend: self.blend,
                        write_mask: self.write_mask,
                    })],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

/// Pipeline de sombra: só depth (Z normal, LessEqual) com bias. `fs` opcional (alpha test).
pub struct ShadowPipeline<'a> {
    pub label: &'a str,
    pub module: &'a wgpu::ShaderModule,
    pub vs: &'a str,
    pub fs: Option<&'a str>,
    pub buffers: &'a [wgpu::VertexBufferLayout<'a>],
    pub extra_layouts: &'a [&'a wgpu::BindGroupLayout],
    pub topology: wgpu::PrimitiveTopology,
    pub cull: Option<wgpu::Face>,
    pub constant_bias: i32,
    pub slope_bias: f32,
}

impl<'a> ShadowPipeline<'a> {
    pub fn new(label: &'a str, module: &'a wgpu::ShaderModule, vs: &'a str) -> Self {
        Self {
            label,
            module,
            vs,
            fs: None,
            buffers: &[],
            extra_layouts: &[],
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull: None,
            constant_bias: 2,
            slope_bias: 2.0,
        }
    }
    pub fn buffers(mut self, b: &'a [wgpu::VertexBufferLayout<'a>]) -> Self {
        self.buffers = b;
        self
    }
    pub fn extra(mut self, l: &'a [&'a wgpu::BindGroupLayout]) -> Self {
        self.extra_layouts = l;
        self
    }
    pub fn fs(mut self, fs: &'a str) -> Self {
        self.fs = Some(fs);
        self
    }

    pub fn build(&self, gpu: &Gpu, shared: &SharedResources) -> wgpu::RenderPipeline {
        let layout = scene_layout(gpu, shared, self.label, self.extra_layouts);
        shader::checked(gpu, &format!("pipeline '{}'", self.label), || {
            gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(self.label),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: self.module,
                    entry_point: Some(self.vs),
                    compilation_options: Default::default(),
                    buffers: &self.buffers.iter().cloned().map(Some).collect::<Vec<_>>(),
                },
                primitive: wgpu::PrimitiveState {
                    topology: self.topology,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: self.cull,
                    // casters atrás do near da ortográfica não somem
                    unclipped_depth: gpu.caps.depth_clip_control,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: Some(depth_shadow(self.constant_bias, self.slope_bias)),
                multisample: wgpu::MultisampleState::default(),
                fragment: self.fs.map(|fs| wgpu::FragmentState {
                    module: self.module,
                    entry_point: Some(fs),
                    compilation_options: Default::default(),
                    targets: &[],
                }),
                multiview_mask: None,
                cache: None,
            })
        })
    }
}

/// Pipeline de tela cheia (triângulo gerado no vertex) para um formato de cor qualquer, sem depth.
pub fn fullscreen_pipeline(
    gpu: &Gpu,
    label: &str,
    module: &wgpu::ShaderModule,
    vs: &str,
    fs: &str,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
    blend: Option<wgpu::BlendState>,
) -> wgpu::RenderPipeline {
    shader::checked(gpu, &format!("pipeline '{label}'"), || {
        gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module,
                entry_point: Some(vs),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some(fs),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        })
    })
}

pub fn compute_pipeline(
    gpu: &Gpu,
    label: &str,
    module: &wgpu::ShaderModule,
    entry: &str,
    layout: &wgpu::PipelineLayout,
) -> wgpu::ComputePipeline {
    shader::checked(gpu, &format!("compute '{label}'"), || {
        gpu.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    })
}

/// Começa um render pass de cor HDR + depth (ops explícitos).
pub fn begin_scene_pass<'e>(
    enc: &'e mut wgpu::CommandEncoder,
    label: &str,
    color: &wgpu::TextureView,
    color_load: wgpu::LoadOp<wgpu::Color>,
    depth: &wgpu::TextureView,
    depth_load: wgpu::LoadOp<f32>,
    depth_store: wgpu::StoreOp,
    timestamp_writes: Option<wgpu::RenderPassTimestampWrites<'_>>,
) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load: color_load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: depth,
            depth_ops: Some(wgpu::Operations { load: depth_load, store: depth_store }),
            stencil_ops: None,
        }),
        timestamp_writes,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

/// Render pass de cor simples sem depth (pós, tela cheia).
pub fn begin_color_pass<'e>(
    enc: &'e mut wgpu::CommandEncoder,
    label: &str,
    color: &wgpu::TextureView,
    load: wgpu::LoadOp<wgpu::Color>,
) -> wgpu::RenderPass<'e> {
    enc.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: Some(label),
        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
            view: color,
            depth_slice: None,
            resolve_target: None,
            ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
        })],
        depth_stencil_attachment: None,
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    })
}

// ---------------------------------------------------------------------------------------------
// Gerador de mips (box 2×2 com textureLoad; funciona para qualquer formato de cor renderizável)

const MIPGEN_WGSL: &str = include_str!("../shaders/mipgen.wgsl");

pub struct MipGen {
    shader: wgpu::ShaderModule,
    bgl: wgpu::BindGroupLayout,
    layout: wgpu::PipelineLayout,
    pipelines: RefCell<HashMap<wgpu::TextureFormat, wgpu::RenderPipeline>>,
}

/// Cadeia de mips pré-montada (views e bind groups) de uma textura; refaça se a textura mudar.
#[derive(Clone)]
pub struct MipChain {
    format: wgpu::TextureFormat,
    steps: Vec<(wgpu::BindGroup, wgpu::TextureView)>,
}

impl MipChain {
    pub fn empty() -> Self {
        Self { format: wgpu::TextureFormat::Rgba8Unorm, steps: Vec::new() }
    }
}

impl MipGen {
    pub fn new(gpu: &Gpu) -> Self {
        let shader = shader::create_raw(gpu, "mipgen", MIPGEN_WGSL.to_string());
        let bgl = bind_group_layout(gpu, "mipgen", &[entry::texture_2d_unfilterable(0)]);
        let layout = layout(gpu, "mipgen", &[Some(&bgl)]);
        Self { shader, bgl, layout, pipelines: RefCell::new(HashMap::new()) }
    }

    fn pipeline(&self, gpu: &Gpu, format: wgpu::TextureFormat) -> wgpu::RenderPipeline {
        self.pipelines
            .borrow_mut()
            .entry(format)
            .or_insert_with(|| fullscreen_pipeline(gpu, "mipgen", &self.shader, "vs_main", "fs_main", &self.layout, format, None))
            .clone()
    }

    /// Monta a cadeia para as layers dadas (todos os mips a partir do 1).
    pub fn chain(&self, gpu: &Gpu, texture: &wgpu::Texture, layers: std::ops::Range<u32>) -> MipChain {
        let mips = texture.mip_level_count();
        let format = texture.format();
        let _ = self.pipeline(gpu, format);
        let mut steps = Vec::new();
        for layer in layers {
            for m in 1..mips {
                let src = layer_view(texture, layer, m - 1, "mip src");
                let dst = layer_view(texture, layer, m, "mip dst");
                let bg = bind_group(gpu, "mipgen", &self.bgl, &[wgpu::BindingResource::TextureView(&src)]);
                steps.push((bg, dst));
            }
        }
        MipChain { format, steps }
    }

    /// Gera os mips (render passes no encoder).
    pub fn run(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, chain: &MipChain) {
        if chain.steps.is_empty() {
            return;
        }
        let pipeline = self.pipeline(gpu, chain.format);
        for (bg, dst) in &chain.steps {
            let mut pass = begin_color_pass(enc, "mipgen", dst, wgpu::LoadOp::Clear(wgpu::Color::BLACK));
            pass.set_pipeline(&pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.draw(0..3, 0..1);
        }
    }

    /// Atalho: monta a cadeia e gera (uso esporádico, ex.: texturas geradas uma vez).
    pub fn generate(&self, gpu: &Gpu, enc: &mut wgpu::CommandEncoder, texture: &wgpu::Texture) {
        let layers = texture.depth_or_array_layers();
        let chain = self.chain(gpu, texture, 0..layers);
        self.run(gpu, enc, &chain);
    }
}
