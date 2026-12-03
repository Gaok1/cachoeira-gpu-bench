//! Instância/adapter/device/queue, features, contagem de erros e helpers de recursos.

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result, anyhow};
use wgpu::util::DeviceExt;

/// Formato HDR de todos os alvos de cor de geometria.
pub const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Depth principal/reflexos/cubo: reverse-Z (near = 1, far = 0, clear 0, compare Greater).
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Shadow map: Z normal (near = 0, far = 1, clear 1, compare LessEqual).
pub const SHADOW_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// Saída LDR no headless.
pub const HEADLESS_OUTPUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

static VALIDATION_ERRORS: AtomicU64 = AtomicU64::new(0);
static OOM_ERRORS: AtomicU64 = AtomicU64::new(0);

/// Número de erros de validação/compilação registrados até agora.
pub fn error_count() -> u64 {
    VALIDATION_ERRORS.load(Ordering::Relaxed)
}
pub fn oom_count() -> u64 {
    OOM_ERRORS.load(Ordering::Relaxed)
}
/// Registra um erro (usado também pela criação de shaders).
pub fn report_error(context: &str, msg: &str) {
    VALIDATION_ERRORS.fetch_add(1, Ordering::Relaxed);
    log::error!("[wgpu] {context}: {msg}");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackendChoice {
    Vulkan,
    Gl,
    Auto,
}

impl BackendChoice {
    pub fn parse(s: &str) -> Option<Self> {
        match s.to_lowercase().as_str() {
            "vulkan" | "vk" => Some(Self::Vulkan),
            "gl" | "gles" | "opengl" => Some(Self::Gl),
            "auto" => Some(Self::Auto),
            _ => None,
        }
    }
    fn backends(self) -> wgpu::Backends {
        match self {
            Self::Vulkan => wgpu::Backends::VULKAN,
            Self::Gl => wgpu::Backends::GL,
            Self::Auto => wgpu::Backends::all(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct GpuOptions {
    pub backend: BackendChoice,
    /// Substring (case-insensitive) do nome do adapter.
    pub adapter: Option<String>,
}

impl Default for GpuOptions {
    fn default() -> Self {
        Self { backend: BackendChoice::Vulkan, adapter: None }
    }
}

/// Capacidades opcionais detectadas.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuCaps {
    pub timestamps: bool,
    pub timestamps_in_encoders: bool,
    pub timestamps_in_passes: bool,
    pub wireframe: bool,
    pub float32_filterable: bool,
    pub adapter_format_features: bool,
    pub indirect_first_instance: bool,
    pub multi_draw_indirect_count: bool,
    pub shader_f16: bool,
    pub depth_clip_control: bool,
}

/// Resumo do adapter para UI/relatórios.
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct AdapterSummary {
    pub name: String,
    pub driver: String,
    pub driver_info: String,
    pub backend: String,
    pub device_type: String,
    pub vendor: u32,
    pub device: u32,
}

pub struct Gpu {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub info: wgpu::AdapterInfo,
    pub summary: AdapterSummary,
    pub features: wgpu::Features,
    pub limits: wgpu::Limits,
    pub caps: GpuCaps,
    /// Nanossegundos por tick de timestamp.
    pub timestamp_period: f32,
}

impl Gpu {
    pub fn create_instance(opts: &GpuOptions, display: Option<Box<dyn wgpu::wgt::WgpuHasDisplayHandle>>) -> wgpu::Instance {
        let mut desc = match display {
            Some(d) => wgpu::InstanceDescriptor::new_with_display_handle_from_env(d),
            None => wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
        };
        desc.backends = opts.backend.backends();
        wgpu::Instance::new(desc)
    }

    /// Escolhe o adapter (prefere dedicada; `--adapter` sobrescreve) e cria o device.
    pub fn new(instance: wgpu::Instance, opts: &GpuOptions, surface: Option<&wgpu::Surface<'_>>) -> Result<Self> {
        let adapters = pollster::block_on(instance.enumerate_adapters(opts.backend.backends()));
        if adapters.is_empty() {
            return Err(anyhow!("nenhum adapter {:?} encontrado (rode dentro do nix-shell?)", opts.backend));
        }
        for a in &adapters {
            let i = a.get_info();
            log::info!("adapter: {} ({:?}, {:?}, device {:#06x})", i.name, i.backend, i.device_type, i.device);
        }
        let mut candidates: Vec<&wgpu::Adapter> = adapters
            .iter()
            .filter(|a| surface.is_none_or(|s| a.is_surface_supported(s)))
            .collect();
        if let Some(filter) = &opts.adapter {
            let f = filter.to_lowercase();
            candidates.retain(|a| a.get_info().name.to_lowercase().contains(&f));
            if candidates.is_empty() {
                return Err(anyhow!("nenhum adapter contém '{filter}'"));
            }
        }
        let rank = |a: &wgpu::Adapter| match a.get_info().device_type {
            wgpu::DeviceType::DiscreteGpu => 0,
            wgpu::DeviceType::IntegratedGpu => 1,
            wgpu::DeviceType::VirtualGpu => 2,
            wgpu::DeviceType::Other => 3,
            wgpu::DeviceType::Cpu => 4,
        };
        candidates.sort_by_key(|a| rank(a));
        let adapter = (*candidates.first().ok_or_else(|| anyhow!("nenhum adapter compatível"))?).clone();
        let info = adapter.get_info();
        log::info!("usando: {} ({:?}) driver {} {}", info.name, info.backend, info.driver, info.driver_info);

        let wanted = wgpu::Features::TIMESTAMP_QUERY
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS
            | wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES
            | wgpu::Features::POLYGON_MODE_LINE
            | wgpu::Features::FLOAT32_FILTERABLE
            | wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES
            | wgpu::Features::INDIRECT_FIRST_INSTANCE
            | wgpu::Features::MULTI_DRAW_INDIRECT_COUNT
            | wgpu::Features::SHADER_F16
            | wgpu::Features::DEPTH_CLIP_CONTROL
            | wgpu::Features::CLEAR_TEXTURE
            | wgpu::Features::RG11B10UFLOAT_RENDERABLE
            | wgpu::Features::TEXTURE_FORMAT_16BIT_NORM;
        let features = adapter.features() & wanted;
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("cachoeira"),
            required_features: features,
            required_limits: limits.clone(),
            experimental_features: wgpu::ExperimentalFeatures::disabled(),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .context("request_device falhou")?;

        device.on_uncaptured_error(Arc::new(|e: wgpu::Error| match e {
            wgpu::Error::OutOfMemory { .. } => {
                OOM_ERRORS.fetch_add(1, Ordering::Relaxed);
                report_error("sem memória", &e.to_string());
            }
            _ => report_error("erro não capturado", &e.to_string()),
        }));

        let caps = GpuCaps {
            timestamps: features.contains(wgpu::Features::TIMESTAMP_QUERY),
            timestamps_in_encoders: features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
            timestamps_in_passes: features.contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_PASSES),
            wireframe: features.contains(wgpu::Features::POLYGON_MODE_LINE),
            float32_filterable: features.contains(wgpu::Features::FLOAT32_FILTERABLE),
            adapter_format_features: features.contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES),
            indirect_first_instance: features.contains(wgpu::Features::INDIRECT_FIRST_INSTANCE),
            multi_draw_indirect_count: features.contains(wgpu::Features::MULTI_DRAW_INDIRECT_COUNT),
            shader_f16: features.contains(wgpu::Features::SHADER_F16),
            depth_clip_control: features.contains(wgpu::Features::DEPTH_CLIP_CONTROL),
        };
        let summary = AdapterSummary {
            name: info.name.clone(),
            driver: info.driver.clone(),
            driver_info: info.driver_info.clone(),
            backend: format!("{:?}", info.backend),
            device_type: format!("{:?}", info.device_type),
            vendor: info.vendor,
            device: info.device,
        };
        let timestamp_period = queue.get_timestamp_period();
        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            info,
            summary,
            features,
            limits,
            caps,
            timestamp_period,
        })
    }

    // -----------------------------------------------------------------------------------------
    // Helpers de recursos

    pub fn buffer_init(&self, label: &str, contents: &[u8], usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents,
            usage,
        })
    }

    pub fn buffer(&self, label: &str, size: u64, usage: wgpu::BufferUsages) -> wgpu::Buffer {
        self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: size.max(16),
            usage,
            mapped_at_creation: false,
        })
    }

    /// Uniform buffer (UNIFORM | COPY_DST) do tamanho de T.
    pub fn uniform_buffer<T: bytemuck::Pod>(&self, label: &str, value: &T) -> wgpu::Buffer {
        self.buffer_init(label, bytemuck::bytes_of(value), wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)
    }

    pub fn write<T: bytemuck::Pod>(&self, buffer: &wgpu::Buffer, value: &T) {
        self.queue.write_buffer(buffer, 0, bytemuck::bytes_of(value));
    }

    pub fn write_slice<T: bytemuck::Pod>(&self, buffer: &wgpu::Buffer, offset: u64, values: &[T]) {
        self.queue.write_buffer(buffer, offset, bytemuck::cast_slice(values));
    }

    /// Textura 2D simples (1 layer).
    pub fn texture_2d(
        &self,
        label: &str,
        size: (u32, u32),
        format: wgpu::TextureFormat,
        mips: u32,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: 1 },
            mip_level_count: mips.max(1),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    /// Textura 2D com várias layers (array ou cubo com 6).
    pub fn texture_layers(
        &self,
        label: &str,
        size: (u32, u32),
        layers: u32,
        format: wgpu::TextureFormat,
        mips: u32,
        usage: wgpu::TextureUsages,
    ) -> wgpu::Texture {
        self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: size.0.max(1), height: size.1.max(1), depth_or_array_layers: layers.max(1) },
            mip_level_count: mips.max(1),
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
    }

    pub fn sampler(&self, label: &str, address: wgpu::AddressMode, filter: wgpu::FilterMode, anisotropy: u16) -> wgpu::Sampler {
        let mip = match filter {
            wgpu::FilterMode::Linear => wgpu::MipmapFilterMode::Linear,
            wgpu::FilterMode::Nearest => wgpu::MipmapFilterMode::Nearest,
        };
        let aniso = if filter == wgpu::FilterMode::Linear { anisotropy.clamp(1, 16) } else { 1 };
        self.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some(label),
            address_mode_u: address,
            address_mode_v: address,
            address_mode_w: address,
            mag_filter: filter,
            min_filter: filter,
            mipmap_filter: mip,
            lod_min_clamp: 0.0,
            lod_max_clamp: 32.0,
            compare: None,
            anisotropy_clamp: aniso,
            border_color: None,
        })
    }

    /// Encoder novo, roda `f` e submete já (para trabalho fora do frame: geração de texturas etc.).
    pub fn submit_now(&self, label: &str, f: impl FnOnce(&mut wgpu::CommandEncoder)) -> wgpu::SubmissionIndex {
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some(label) });
        f(&mut enc);
        self.queue.submit([enc.finish()])
    }

    /// Espera a GPU terminar tudo (bloqueia; só fora do loop de frame).
    pub fn wait_idle(&self) {
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
    }

    /// Lê um buffer MAP_READ de forma bloqueante (startup/screenshot; nunca no frame normal).
    pub fn read_buffer_blocking(&self, buffer: &wgpu::Buffer) -> Vec<u8> {
        let (tx, rx) = std::sync::mpsc::channel();
        buffer.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        let _ = self.device.poll(wgpu::PollType::wait_indefinitely());
        match rx.recv() {
            Ok(Ok(())) => {
                let data = buffer.slice(..).get_mapped_range().map(|v| v.to_vec()).unwrap_or_default();
                buffer.unmap();
                data
            }
            _ => {
                report_error("readback", "map_async falhou");
                Vec::new()
            }
        }
    }

    /// Copia uma textura 2D (mip 0, layer 0) para a CPU, removendo o padding das linhas.
    pub fn read_texture_blocking(&self, texture: &wgpu::Texture, bytes_per_pixel: u32) -> Vec<u8> {
        let (w, h) = (texture.width(), texture.height());
        let unpadded = w * bytes_per_pixel;
        let padded = unpadded.div_ceil(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT) * wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let buf = self.buffer("readback", (padded * h) as u64, wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ);
        self.submit_now("readback", |enc| {
            enc.copy_texture_to_buffer(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyBufferInfo {
                    buffer: &buf,
                    layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded), rows_per_image: Some(h) },
                },
                wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
            );
        });
        let data = self.read_buffer_blocking(&buf);
        if data.is_empty() {
            return data;
        }
        let mut out = Vec::with_capacity((unpadded * h) as usize);
        for row in 0..h {
            let s = (row * padded) as usize;
            out.extend_from_slice(&data[s..s + unpadded as usize]);
        }
        out
    }

    /// Executa `f` dentro de um error scope de validação e devolve o erro, se houver.
    pub fn validation_scope<T>(&self, f: impl FnOnce() -> T) -> (T, Option<String>) {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let r = f();
        let err = pollster::block_on(scope.pop());
        (r, err.map(|e| e.to_string()))
    }

    /// Executa `f` capturando falta de memória (alocações grandes).
    pub fn oom_scope<T>(&self, f: impl FnOnce() -> T) -> (T, Option<String>) {
        let scope = self.device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let r = f();
        let err = pollster::block_on(scope.pop());
        (r, err.map(|e| e.to_string()))
    }

    /// Tamanho máximo seguro de um storage buffer (para alocações em blocos).
    pub fn max_storage_chunk(&self) -> u64 {
        let a = self.limits.max_storage_buffer_binding_size as u64;
        let b = self.limits.max_buffer_size;
        a.min(b).min(1 << 30)
    }
}

/// Número de mips de uma textura 2D até 1×1.
pub fn mip_count(w: u32, h: u32) -> u32 {
    32 - w.max(h).max(1).leading_zeros()
}

/// View 2D de uma layer/mip específico (render target de face de cubo, cascata, mip).
pub fn layer_view(texture: &wgpu::Texture, layer: u32, mip: u32, label: &str) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: layer,
        array_layer_count: Some(1),
        ..Default::default()
    })
}

/// View de um único mip (todas as layers, dimensão dada).
pub fn mip_view(texture: &wgpu::Texture, mip: u32, dim: wgpu::TextureViewDimension, label: &str) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(dim),
        base_mip_level: mip,
        mip_level_count: Some(1),
        ..Default::default()
    })
}

pub fn full_view(texture: &wgpu::Texture, dim: wgpu::TextureViewDimension, label: &str) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some(label),
        dimension: Some(dim),
        ..Default::default()
    })
}

/// Bytes aproximados de uma textura (para estatística de VRAM).
pub fn texture_bytes(w: u32, h: u32, layers: u32, mips: u32, bytes_per_pixel: u32) -> u64 {
    let mut total = 0u64;
    for m in 0..mips {
        let mw = (w >> m).max(1) as u64;
        let mh = (h >> m).max(1) as u64;
        total += mw * mh * layers as u64 * bytes_per_pixel as u64;
    }
    total
}
