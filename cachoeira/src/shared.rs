//! SharedResources: layouts dos groups 0/1, recursos compartilhados (heightmap, materiais,
//! sky_cube, blue noise, samplers, extras), dummies e as variantes do group 1 por tipo de view.
//!
//! wgpu proíbe amostrar uma textura que é attachment do mesmo pass. Por isso existem variantes
//! do group 1 onde o recurso em conflito vira dummy (ver `Variant` e `bind_group_for`).

use crate::gpu::{self, Gpu, full_view};
use crate::pipeline::{bind_group_layout, entry};
use crate::targets::{Targets, Tex};
use crate::view::ViewKind;

// bindings do group 1 (idênticos ao common.wgsl)
pub const B_HEIGHTMAP: u32 = 0;
pub const B_MATERIAL_ALBEDO: u32 = 1;
pub const B_MATERIAL_NORMAL: u32 = 2;
pub const B_MATERIAL_HEIGHT: u32 = 3;
pub const B_MATERIAL_SAMPLER: u32 = 4;
pub const B_SHADOW_MAP: u32 = 5;
pub const B_SHADOW_SAMPLER: u32 = 6;
pub const B_LINEAR_CLAMP: u32 = 7;
pub const B_ENV_CUBE: u32 = 8;
pub const B_SKY_CUBE: u32 = 9;
pub const B_SCENE_COLOR: u32 = 10;
pub const B_SCENE_DEPTH: u32 = 11;
pub const B_WATER_REFL: u32 = 12;
pub const B_MIRROR_REFL: u32 = 13;
pub const B_BLUE_NOISE: u32 = 14;
pub const B_LINEAR_REPEAT: u32 = 15;
pub const B_NEAREST_CLAMP: u32 = 16;
pub const B_CAUSTICS: u32 = 17;
pub const B_WATER_DATA: u32 = 18;
pub const B_AUX0: u32 = 19;
pub const B_AUX1: u32 = 20;
pub const B_AUX_ARRAY: u32 = 21;

pub const MATERIAL_LAYERS: u32 = 5;
pub const BLUE_NOISE_SIZE: u32 = 128;
pub const SKY_CUBE_RES: u32 = 128;
/// Formato do sky_cube (também STORAGE_BINDING para o atmosphere escrever por compute).
pub const SKY_CUBE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Qual recurso vira dummy no group 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Variant {
    /// Tudo real (Main, compute, pós).
    Full,
    /// Shadow map dummy (passes de sombra).
    NoShadow,
    /// env_cube dummy (faces do cubo).
    NoEnvCube,
    /// water_refl dummy (reflexo da água).
    NoWaterRefl,
    /// mirror_refl dummy (reflexo do espelho).
    NoMirrorRefl,
    /// sky_cube dummy (quem renderiza no sky_cube com group 1 ligado).
    NoSkyCube,
}

impl Variant {
    pub const ALL: [Variant; 6] = [
        Variant::Full,
        Variant::NoShadow,
        Variant::NoEnvCube,
        Variant::NoWaterRefl,
        Variant::NoMirrorRefl,
        Variant::NoSkyCube,
    ];
    pub fn for_view(kind: ViewKind) -> Variant {
        match kind {
            ViewKind::Main => Variant::Full,
            ViewKind::Shadow(_) => Variant::NoShadow,
            ViewKind::CubeFace(_) => Variant::NoEnvCube,
            ViewKind::WaterReflection => Variant::NoWaterRefl,
            ViewKind::MirrorReflection => Variant::NoMirrorRefl,
        }
    }
}

struct Dummies {
    tex2d: wgpu::TextureView,
    tex2d_array: wgpu::TextureView,
    depth2d: wgpu::TextureView,
    depth2d_array: wgpu::TextureView,
    cube: wgpu::TextureView,
}

pub struct SharedResources {
    pub group0_layout: wgpu::BindGroupLayout,
    pub group1_layout: wgpu::BindGroupLayout,

    pub heightmap: wgpu::TextureView,
    pub heightmap_texture: Option<wgpu::Texture>,
    pub material_albedo: wgpu::TextureView,
    pub material_normal: wgpu::TextureView,
    pub material_height: wgpu::TextureView,
    pub material_sampler: wgpu::Sampler,
    /// true enquanto os materiais forem os placeholders da fundação.
    pub materials_placeholder: bool,

    pub sky_cube: Tex,
    pub sky_cube_mips: u32,
    pub blue_noise: Tex,
    pub caustics: wgpu::TextureView,
    pub water_data: wgpu::TextureView,
    pub aux0: wgpu::TextureView,
    pub aux1: wgpu::TextureView,
    pub aux_array: wgpu::TextureView,

    pub shadow_sampler: wgpu::Sampler,
    pub linear_clamp: wgpu::Sampler,
    pub linear_repeat: wgpu::Sampler,
    pub nearest_clamp: wgpu::Sampler,

    dummies: Dummies,
    variants: Vec<(Variant, wgpu::BindGroup)>,
    dirty: bool,
    /// Incrementa a cada reconstrução das variantes.
    pub generation: u64,
}

impl SharedResources {
    pub fn new(gpu: &Gpu, targets: &Targets) -> Self {
        let group0_layout = bind_group_layout(gpu, "group0 (view)", &[entry::uniform(0), entry::uniform(1)]);
        let d2 = wgpu::TextureViewDimension::D2;
        let d2a = wgpu::TextureViewDimension::D2Array;
        let cube = wgpu::TextureViewDimension::Cube;
        let filt = wgpu::SamplerBindingType::Filtering;
        let group1_layout = bind_group_layout(
            gpu,
            "group1 (shared)",
            &[
                entry::texture(B_HEIGHTMAP, d2, false),
                entry::texture(B_MATERIAL_ALBEDO, d2a, true),
                entry::texture(B_MATERIAL_NORMAL, d2a, true),
                entry::texture(B_MATERIAL_HEIGHT, d2a, true),
                entry::sampler(B_MATERIAL_SAMPLER, filt),
                entry::depth_texture(B_SHADOW_MAP, d2a),
                entry::sampler(B_SHADOW_SAMPLER, wgpu::SamplerBindingType::Comparison),
                entry::sampler(B_LINEAR_CLAMP, filt),
                entry::texture(B_ENV_CUBE, cube, true),
                entry::texture(B_SKY_CUBE, cube, true),
                entry::texture(B_SCENE_COLOR, d2, true),
                entry::depth_texture(B_SCENE_DEPTH, d2),
                entry::texture(B_WATER_REFL, d2, true),
                entry::texture(B_MIRROR_REFL, d2, true),
                entry::texture(B_BLUE_NOISE, d2, true),
                entry::sampler(B_LINEAR_REPEAT, filt),
                entry::sampler(B_NEAREST_CLAMP, wgpu::SamplerBindingType::NonFiltering),
                entry::texture(B_CAUSTICS, d2, true),
                entry::texture(B_WATER_DATA, d2, true),
                entry::texture(B_AUX0, d2, true),
                entry::texture(B_AUX1, d2, true),
                entry::texture(B_AUX_ARRAY, d2a, true),
            ],
        );

        let dummies = create_dummies(gpu);
        let (albedo, normal, height) = placeholder_materials(gpu);
        let sky_cube_mips = gpu::mip_count(SKY_CUBE_RES, SKY_CUBE_RES);
        let sky_tex = gpu.texture_layers(
            "sky_cube",
            (SKY_CUBE_RES, SKY_CUBE_RES),
            6,
            SKY_CUBE_FORMAT,
            sky_cube_mips,
            wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST,
        );
        let sky_cube = Tex { view: full_view(&sky_tex, cube, "sky_cube"), texture: sky_tex };
        let blue_noise = create_blue_noise(gpu);

        let linear_clamp = gpu.sampler("linear_clamp", wgpu::AddressMode::ClampToEdge, wgpu::FilterMode::Linear, 1);
        let linear_repeat = gpu.sampler("linear_repeat", wgpu::AddressMode::Repeat, wgpu::FilterMode::Linear, 1);
        let nearest_clamp = gpu.sampler("nearest_clamp", wgpu::AddressMode::ClampToEdge, wgpu::FilterMode::Nearest, 1);
        let material_sampler = gpu.sampler("material", wgpu::AddressMode::Repeat, wgpu::FilterMode::Linear, 8);
        let shadow_sampler = gpu.device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_cmp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });

        let mut s = Self {
            group0_layout,
            group1_layout,
            heightmap: dummies.tex2d.clone(),
            heightmap_texture: None,
            material_albedo: albedo,
            material_normal: normal,
            material_height: height,
            material_sampler,
            materials_placeholder: true,
            sky_cube,
            sky_cube_mips,
            blue_noise,
            caustics: dummies.tex2d.clone(),
            water_data: dummies.tex2d.clone(),
            aux0: dummies.tex2d.clone(),
            aux1: dummies.tex2d.clone(),
            aux_array: dummies.tex2d_array.clone(),
            shadow_sampler,
            linear_clamp,
            linear_repeat,
            nearest_clamp,
            dummies,
            variants: Vec::new(),
            dirty: true,
            generation: 0,
        };
        s.rebuild(gpu, targets);
        s
    }

    // ------------------------------------------------------------------- instalação de recursos

    /// Heightmap R32Float (texels 1 m, centro do texel (i,j) em -1024 + i + 0,5).
    pub fn set_heightmap(&mut self, texture: wgpu::Texture) {
        self.heightmap = full_view(&texture, wgpu::TextureViewDimension::D2, "heightmap");
        self.heightmap_texture = Some(texture);
        self.dirty = true;
    }

    /// Materiais (views D2Array). Formatos precisam ser filtráveis.
    pub fn set_materials(&mut self, albedo: wgpu::TextureView, normal: wgpu::TextureView, height: wgpu::TextureView) {
        self.material_albedo = albedo;
        self.material_normal = normal;
        self.material_height = height;
        self.materials_placeholder = false;
        self.dirty = true;
    }

    /// Sampler de material (anisotropia = textures.anisotropy).
    pub fn set_material_sampler(&mut self, sampler: wgpu::Sampler) {
        self.material_sampler = sampler;
        self.dirty = true;
    }

    /// Troca o sky_cube (ex.: resolução diferente). A textura precisa ter 6 layers.
    pub fn set_sky_cube(&mut self, texture: wgpu::Texture) {
        self.sky_cube_mips = texture.mip_level_count();
        self.sky_cube = Tex { view: full_view(&texture, wgpu::TextureViewDimension::Cube, "sky_cube"), texture };
        self.dirty = true;
    }

    /// Cáusticas (instaladas pela água; filtrável). None = dummy preto.
    pub fn set_caustics(&mut self, view: Option<wgpu::TextureView>) {
        self.caustics = view.unwrap_or_else(|| self.dummies.tex2d.clone());
        self.dirty = true;
    }

    /// Dados da água (deslocamento/ripples) para outros módulos. None = dummy.
    pub fn set_water_data(&mut self, view: Option<wgpu::TextureView>) {
        self.water_data = view.unwrap_or_else(|| self.dummies.tex2d.clone());
        self.dirty = true;
    }

    /// Slots genéricos (combinar uso via requests/).
    pub fn set_aux(&mut self, slot: u32, view: Option<wgpu::TextureView>) {
        let v = view.unwrap_or_else(|| self.dummies.tex2d.clone());
        match slot {
            0 => self.aux0 = v,
            _ => self.aux1 = v,
        }
        self.dirty = true;
    }

    pub fn set_aux_array(&mut self, view: Option<wgpu::TextureView>) {
        self.aux_array = view.unwrap_or_else(|| self.dummies.tex2d_array.clone());
        self.dirty = true;
    }

    /// Força reconstruir as variantes no próximo frame.
    pub fn mark_dirty(&mut self) {
        self.dirty = true;
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    // ------------------------------------------------------------------- variantes

    pub fn bind_group(&self, v: Variant) -> &wgpu::BindGroup {
        &self.variants.iter().find(|(k, _)| *k == v).expect("variante existe").1
    }

    /// Variante certa do group 1 para o tipo de view.
    pub fn bind_group_for(&self, kind: ViewKind) -> &wgpu::BindGroup {
        self.bind_group(Variant::for_view(kind))
    }

    /// Recria as variantes (chamado pelo renderer quando algo mudou).
    pub fn rebuild(&mut self, gpu: &Gpu, t: &Targets) {
        let mut variants = Vec::with_capacity(Variant::ALL.len());
        for v in Variant::ALL {
            let shadow = if v == Variant::NoShadow { &self.dummies.depth2d_array } else { &t.shadow.view };
            let env = if v == Variant::NoEnvCube { &self.dummies.cube } else { &t.env_cube.view };
            let sky = if v == Variant::NoSkyCube { &self.dummies.cube } else { &self.sky_cube.view };
            let water = if v == Variant::NoWaterRefl { &self.dummies.tex2d } else { &t.water_refl.view };
            let mirror = if v == Variant::NoMirrorRefl { &self.dummies.tex2d } else { &t.mirror_refl.view };
            use wgpu::BindingResource as R;
            let res: [(u32, R); 22] = [
                (B_HEIGHTMAP, R::TextureView(&self.heightmap)),
                (B_MATERIAL_ALBEDO, R::TextureView(&self.material_albedo)),
                (B_MATERIAL_NORMAL, R::TextureView(&self.material_normal)),
                (B_MATERIAL_HEIGHT, R::TextureView(&self.material_height)),
                (B_MATERIAL_SAMPLER, R::Sampler(&self.material_sampler)),
                (B_SHADOW_MAP, R::TextureView(shadow)),
                (B_SHADOW_SAMPLER, R::Sampler(&self.shadow_sampler)),
                (B_LINEAR_CLAMP, R::Sampler(&self.linear_clamp)),
                (B_ENV_CUBE, R::TextureView(env)),
                (B_SKY_CUBE, R::TextureView(sky)),
                (B_SCENE_COLOR, R::TextureView(&t.scene_color_copy.view)),
                (B_SCENE_DEPTH, R::TextureView(&t.scene_depth_copy.view)),
                (B_WATER_REFL, R::TextureView(water)),
                (B_MIRROR_REFL, R::TextureView(mirror)),
                (B_BLUE_NOISE, R::TextureView(&self.blue_noise.view)),
                (B_LINEAR_REPEAT, R::Sampler(&self.linear_repeat)),
                (B_NEAREST_CLAMP, R::Sampler(&self.nearest_clamp)),
                (B_CAUSTICS, R::TextureView(&self.caustics)),
                (B_WATER_DATA, R::TextureView(&self.water_data)),
                (B_AUX0, R::TextureView(&self.aux0)),
                (B_AUX1, R::TextureView(&self.aux1)),
                (B_AUX_ARRAY, R::TextureView(&self.aux_array)),
            ];
            let entries: Vec<wgpu::BindGroupEntry> =
                res.into_iter().map(|(binding, resource)| wgpu::BindGroupEntry { binding, resource }).collect();
            let bg = crate::shader::checked(gpu, &format!("group1 {v:?}"), || {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some(&format!("group1 {v:?}")),
                    layout: &self.group1_layout,
                    entries: &entries,
                })
            });
            variants.push((v, bg));
        }
        self.variants = variants;
        self.dirty = false;
        self.generation += 1;
    }
}

fn create_dummies(gpu: &Gpu) -> Dummies {
    let tb = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
    let t2 = gpu.texture_2d("dummy 2d", (1, 1), wgpu::TextureFormat::Rgba16Float, 1, tb);
    let t2a = gpu.texture_layers("dummy 2d array", (1, 1), 1, wgpu::TextureFormat::Rgba8Unorm, 1, tb);
    let d2 = gpu.texture_2d("dummy depth", (1, 1), wgpu::TextureFormat::Depth32Float, 1, wgpu::TextureUsages::TEXTURE_BINDING);
    let d2a = gpu.texture_layers("dummy depth array", (1, 1), 1, wgpu::TextureFormat::Depth32Float, 1, wgpu::TextureUsages::TEXTURE_BINDING);
    let cube = gpu.texture_layers("dummy cube", (1, 1), 6, wgpu::TextureFormat::Rgba16Float, 1, tb);
    // conteúdo zerado é o padrão de textura nova no wgpu
    Dummies {
        tex2d: full_view(&t2, wgpu::TextureViewDimension::D2, "dummy 2d"),
        tex2d_array: full_view(&t2a, wgpu::TextureViewDimension::D2Array, "dummy 2d array"),
        depth2d: full_view(&d2, wgpu::TextureViewDimension::D2, "dummy depth"),
        depth2d_array: full_view(&d2a, wgpu::TextureViewDimension::D2Array, "dummy depth array"),
        cube: full_view(&cube, wgpu::TextureViewDimension::Cube, "dummy cube"),
    }
}

/// Materiais placeholder: 5 layers 64² com cor por layer + leve ruído e mips calculados na CPU.
fn placeholder_materials(gpu: &Gpu) -> (wgpu::TextureView, wgpu::TextureView, wgpu::TextureView) {
    use wgpu::util::DeviceExt;
    const N: u32 = 64;
    let mips = gpu::mip_count(N, N);
    // rocha, grama/musgo, areia, rocha molhada, cascalho (sRGB) + rugosidade
    let colors: [([u8; 3], u8); 5] = [
        ([118, 108, 98], 220),
        ([74, 98, 44], 235),
        ([196, 178, 140], 240),
        ([52, 50, 48], 90),
        ([112, 96, 78], 230),
    ];
    let mut albedo = Vec::new();
    let mut normal = Vec::new();
    let mut height = Vec::new();
    for (layer, (c, rough)) in colors.iter().enumerate() {
        for m in 0..mips {
            let s = (N >> m).max(1);
            for y in 0..s {
                for x in 0..s {
                    let h = hash3(x * (1 << m), y * (1 << m), layer as u32);
                    let k = if m < 3 { 0.85 + 0.3 * h } else { 1.0 };
                    albedo.extend_from_slice(&[
                        (c[0] as f32 * k).min(255.0) as u8,
                        (c[1] as f32 * k).min(255.0) as u8,
                        (c[2] as f32 * k).min(255.0) as u8,
                        255,
                    ]);
                    normal.extend_from_slice(&[128, 128, 255, *rough]);
                    height.push(128);
                }
            }
        }
    }
    let make = |label: &str, format: wgpu::TextureFormat, data: &[u8]| {
        let tex = gpu.device.create_texture_with_data(
            &gpu.queue,
            &wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: N, height: N, depth_or_array_layers: MATERIAL_LAYERS },
                mip_level_count: mips,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            },
            wgpu::util::TextureDataOrder::LayerMajor,
            data,
        );
        full_view(&tex, wgpu::TextureViewDimension::D2Array, label)
    };
    (
        make("material_albedo (placeholder)", wgpu::TextureFormat::Rgba8UnormSrgb, &albedo),
        make("material_normal (placeholder)", wgpu::TextureFormat::Rgba8Unorm, &normal),
        make("material_height (placeholder)", wgpu::TextureFormat::R8Unorm, &height),
    )
}

fn hash3(x: u32, y: u32, z: u32) -> f32 {
    let mut h = x.wrapping_mul(0x8da6b343) ^ y.wrapping_mul(0xd8163841) ^ z.wrapping_mul(0xcb1ab31f);
    h ^= h >> 15;
    h = h.wrapping_mul(0x2c1b3c6d);
    h ^= h >> 12;
    (h & 0xffff) as f32 / 65535.0
}

/// Blue noise 128² (void-and-cluster, cacheado em ~/.cache/cachoeira). RGBA = 4 deslocamentos toroidais.
fn create_blue_noise(gpu: &Gpu) -> Tex {
    use wgpu::util::DeviceExt;
    let n = BLUE_NOISE_SIZE;
    let ranks = blue_noise_ranks(n as usize);
    let mut data = Vec::with_capacity((n * n * 4) as usize);
    let half = (n / 2) as usize;
    let at = |x: usize, y: usize| ranks[(y % n as usize) * n as usize + (x % n as usize)];
    for y in 0..n as usize {
        for x in 0..n as usize {
            data.push(at(x, y));
            data.push(at(x + half, y));
            data.push(at(x, y + half));
            data.push(at(x + half, y + half));
        }
    }
    let tex = gpu.device.create_texture_with_data(
        &gpu.queue,
        &wgpu::TextureDescriptor {
            label: Some("blue_noise"),
            size: wgpu::Extent3d { width: n, height: n, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        },
        wgpu::util::TextureDataOrder::LayerMajor,
        &data,
    );
    Tex { view: full_view(&tex, wgpu::TextureViewDimension::D2, "blue_noise"), texture: tex }
}

fn blue_noise_ranks(n: usize) -> Vec<u8> {
    let cache = dirs::cache_dir().map(|d| d.join("cachoeira").join(format!("blue_noise_{n}.bin")));
    if let Some(p) = &cache
        && let Ok(d) = std::fs::read(p)
        && d.len() == n * n
    {
        return d;
    }
    let t = std::time::Instant::now();
    let r = void_and_cluster(n);
    log::info!("blue noise {n}² gerado em {:.0} ms", t.elapsed().as_secs_f32() * 1000.0);
    if let Some(p) = &cache {
        let _ = std::fs::create_dir_all(p.parent().unwrap());
        let _ = std::fs::write(p, &r);
    }
    r
}

/// Void-and-cluster (Ulichney) com energia gaussiana toroidal.
fn void_and_cluster(n: usize) -> Vec<u8> {
    let total = n * n;
    let sigma = 1.9f32;
    let rad = 6i32;
    let mut kernel = Vec::new();
    for dy in -rad..=rad {
        for dx in -rad..=rad {
            kernel.push((dx, dy, (-((dx * dx + dy * dy) as f32) / (2.0 * sigma * sigma)).exp()));
        }
    }
    let mut energy = vec![0f32; total];
    let mut on = vec![false; total];
    let splat = |energy: &mut [f32], idx: usize, sign: f32| {
        let (x, y) = ((idx % n) as i32, (idx / n) as i32);
        for &(dx, dy, w) in &kernel {
            let xx = (x + dx).rem_euclid(n as i32) as usize;
            let yy = (y + dy).rem_euclid(n as i32) as usize;
            energy[yy * n + xx] += sign * w;
        }
    };
    // padrão inicial: ~10% de pontos por hash
    let mut ones = 0;
    for i in 0..total {
        if hash3(i as u32, 7, 13) < 0.1 {
            on[i] = true;
            ones += 1;
            splat(&mut energy, i, 1.0);
        }
    }
    let tightest = |energy: &[f32], on: &[bool]| {
        let mut best = (f32::MIN, 0);
        for i in 0..total {
            if on[i] && energy[i] > best.0 {
                best = (energy[i], i);
            }
        }
        best.1
    };
    let largest_void = |energy: &[f32], on: &[bool]| {
        let mut best = (f32::MAX, 0);
        for i in 0..total {
            if !on[i] && energy[i] < best.0 {
                best = (energy[i], i);
            }
        }
        best.1
    };
    // relaxa o padrão inicial
    for _ in 0..total {
        let c = tightest(&energy, &on);
        on[c] = false;
        splat(&mut energy, c, -1.0);
        let v = largest_void(&energy, &on);
        if v == c {
            on[c] = true;
            splat(&mut energy, c, 1.0);
            break;
        }
        on[v] = true;
        splat(&mut energy, v, 1.0);
    }
    let mut rank = vec![0usize; total];
    // fase 1: remove clusters do padrão inicial
    {
        let mut e = energy.clone();
        let mut o = on.clone();
        let mut r = ones;
        while r > 0 {
            let c = tightest(&e, &o);
            o[c] = false;
            splat(&mut e, c, -1.0);
            r -= 1;
            rank[c] = r;
        }
    }
    // fases 2/3: preenche vazios
    let mut r = ones;
    while r < total {
        let v = largest_void(&energy, &on);
        on[v] = true;
        splat(&mut energy, v, 1.0);
        rank[v] = r;
        r += 1;
    }
    rank.iter().map(|&r| ((r * 256) / total) as u8).collect()
}
