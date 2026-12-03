//! Terreno (dono: terrain).
//!
//! - Heightmap 2048² (1 m/texel) gerado por compute no startup (`heightmap.wgsl`: layout macro,
//!   erosão aparente, estratos, restrições do lip/rio/espelho/esferas), lido de volta para a CPU
//!   (World), mais um mapa de normal/AO/curvatura e um splat de materiais.
//! - Malha: 64×64 patches de 32 m; cada patch escolhe um LOD pela distância (CDLOD: os vértices
//!   ímpares morfam para a grade mais grossa no fim da faixa, sem frestas) e tem saia. Culling por
//!   view na CPU (frustum, plano de clip, distância máxima) e um draw instanciado por nível.
//! - Material: ver `terrain.wgsl`; texturas de `materials.rs`.
//!
//! Recursos instalados: heightmap (group 1), materiais (group 1), sampler anisotrópico e
//! `t_aux1` = splat 2048² (r grama/musgo, g areia, b cascalho/terra, a umidade; rocha = 1 - r - g - b),
//! mesma convenção de texel do heightmap: uv = (xz + 1024) / 2048 com `s_linear_clamp`.
//! (`t_aux0` é do atmosphere: sombra das nuvens.)

use std::cell::Cell;

use glam::{Vec3, Vec4};
use serde::{Deserialize, Serialize};

use crate::gpu::{self, Gpu};
use crate::modules::materials::Materials;
use crate::modules::{FrameCx, Module, ModuleStats, PrepareCx};
use crate::pipeline::{self, ShadowPipeline, entry};
use crate::settings::{Load, Preset, checkbox, slider_f32, slider_u32, slider_u32_pow2};
use crate::shader;
use crate::view::{View, ViewKind};
use crate::world::{HEIGHTMAP_RES, TERRAIN_HALF, TERRAIN_SIZE};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TerrainSettings {
    /// Vértices por lado da grade no LOD 0 (potência de 2; 4096² ≈ 33 M triângulos).
    pub grid_res: u32,
    /// LOD por distância (desligado = grade cheia em toda parte, força bruta).
    pub lod_enabled: bool,
    /// Fim da faixa do LOD 0 (m); cada faixa seguinte dobra.
    pub lod_distance: f32,
    /// Distância máxima desenhada (m).
    pub max_distance: f32,
    pub detail_noise_octaves: u32,
    pub pom_enabled: bool,
    pub pom_steps: u32,
    pub triplanar: bool,
    pub wetness: bool,
}

impl Default for TerrainSettings {
    fn default() -> Self {
        Self::preset(Preset::Alto)
    }
}

impl TerrainSettings {
    pub fn preset(p: Preset) -> Self {
        Self {
            grid_res: p.pick([512, 1024, 2048, 2048, 4096, 4096]),
            lod_enabled: true,
            lod_distance: p.pick([96.0, 120.0, 160.0, 240.0, 360.0, 700.0]),
            max_distance: p.pick([1400.0, 1800.0, 2400.0, 3000.0, 3000.0, 3000.0]),
            detail_noise_octaves: p.pick([0, 1, 2, 4, 5, 8]),
            pom_enabled: p.level() >= Preset::Ultra.level(),
            pom_steps: p.pick([4, 8, 12, 16, 24, 64]),
            triplanar: p.level() >= Preset::Medio.level(),
            wetness: true,
        }
    }

    pub fn ui(&mut self, ui: &mut egui::Ui) {
        slider_u32_pow2(
            ui,
            "Resolução da grade",
            &mut self.grid_res,
            256,
            4096,
            "Vértices por lado do terreno no LOD 0 (2048 m de lado). 4096 = 0,5 m entre vértices, \
             ≈ 33 M triângulos se o LOD estiver desligado. O vertex shader lê o heightmap 4–8 vezes por vértice.",
            Some(Load::Geometry),
        );
        checkbox(
            ui,
            "LOD por distância",
            &mut self.lod_enabled,
            "Patches longe usam grades mais grossas (com morph contínuo, sem frestas). Desligado: \
             todo o terreno na resolução máxima em todas as views (sombras, reflexos, cubo).",
            Some(Load::Geometry),
        );
        ui.add_enabled_ui(self.lod_enabled, |ui| {
            slider_f32(
                ui,
                "Alcance do LOD 0 (m)",
                &mut self.lod_distance,
                64.0..=1500.0,
                "Até onde a grade fica na resolução cheia; cada faixa seguinte dobra. Maior = muito mais vértices.",
                Some(Load::Geometry),
            );
        });
        slider_f32(
            ui,
            "Distância máxima (m)",
            &mut self.max_distance,
            300.0..=3000.0,
            "Patches além disso não são desenhados (o resto some na névoa).",
            Some(Load::Geometry),
        );
        slider_u32(
            ui,
            "Oitavas de ruído de detalhe",
            &mut self.detail_noise_octaves,
            0..=8,
            "Ruído simplex 3D por pixel (uma avaliação por oitava, até 8) que vira relevo fino e variação de cor.",
            Some(Load::Alu),
        );
        checkbox(
            ui,
            "Parallax occlusion (POM)",
            &mut self.pom_enabled,
            "Relevo por raymarch no mapa de altura do material dominante (+ autossombra), até ~60 m da câmera.",
            Some(Load::Texture),
        );
        ui.add_enabled_ui(self.pom_enabled, |ui| {
            slider_u32(
                ui,
                "Passos do POM",
                &mut self.pom_steps,
                4..=64,
                "Amostras de altura por pixel e por projeção (×3 com triplanar).",
                Some(Load::Texture),
            );
        });
        checkbox(
            ui,
            "Triplanar",
            &mut self.triplanar,
            "3 projeções misturadas por pixel (sem textura esticada no paredão). Desligado: só a projeção dominante.",
            Some(Load::Texture),
        );
        checkbox(
            ui,
            "Umidade",
            &mut self.wetness,
            "Rocha molhada perto da queda, filetes de água animados escorrendo no paredão, areia molhada na margem.",
            Some(Load::Alu),
        );
        let q = (self.grid_res.clamp(256, 4096) / PATCHES_PER_SIDE).max(1) as u64;
        let full = q * q * 2 * (PATCHES_PER_SIDE as u64).pow(2);
        ui.label(format!("Grade cheia: {:.1} M triângulos", full as f64 / 1e6));
    }
}

/// Patches por lado (32 m cada).
const PATCHES_PER_SIDE: u32 = 64;
const PATCH_SIZE: f32 = TERRAIN_SIZE / PATCHES_PER_SIDE as f32;
const BLOCK: u32 = 8; // patches por lado de um bloco (pré-culling)
const MAX_LEVELS: usize = 8;
const VIEW_SLOTS: usize = 13;
const SKIRT: f32 = 1.0;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
struct TerrainParams {
    patch_size: f32,
    lod_range: f32,
    skirt: f32,
    pom_scale: f32,
    patch_quads: u32,
    patches: u32,
    max_level: u32,
    pom_steps: u32,
    tile: f32,
    pom_distance: f32,
    wet_strength: f32,
    detail_strength: f32,
}

/// Recursos do heightmap (gerados uma vez).
struct HeightRes {
    tnormal: wgpu::TextureView,
    splat: wgpu::TextureView,
    /// (min, max) de altura por patch e por bloco.
    patch_bounds: Vec<(f32, f32)>,
    block_bounds: Vec<(f32, f32)>,
    vram: u64,
}

#[derive(Clone, Copy, PartialEq)]
struct PipeKey {
    triplanar: bool,
    pom: bool,
    layers: u32,
    octaves: u32,
    wetness: bool,
    wire: bool,
}

struct Pipes {
    key: PipeKey,
    main: wgpu::RenderPipeline,
    cheap: wgpu::RenderPipeline,
    wire: Option<wgpu::RenderPipeline>,
}

struct Static {
    bgl: wgpu::BindGroupLayout,
    shadow: wgpu::RenderPipeline,
    params: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    instances: wgpu::Buffer,
}

/// Índices de todos os níveis de uma grade (q quads por patch no LOD 0).
struct Grid {
    q: u32,
    max_level: u32,
    index_buffer: wgpu::Buffer,
    /// (primeiro índice, quantidade) por nível.
    levels: Vec<(u32, u32)>,
}

#[derive(Clone, Copy, Default)]
struct ViewDraws {
    active: bool,
    /// (primeira instância, quantidade) por nível.
    ranges: [(u32, u32); MAX_LEVELS],
}

pub struct Terrain {
    hm: Option<HeightRes>,
    stat: Option<Static>,
    pipes: Option<Pipes>,
    grid: Option<Grid>,
    materials: Materials,
    params_applied: Option<TerrainParams>,
    draws: [ViewDraws; VIEW_SLOTS],
    scratch: Vec<u32>,
    buckets: Vec<Vec<u32>>,
    tris: Cell<u64>,
    draw_calls: Cell<u32>,
    patches_drawn: Cell<u64>,
}

impl Default for Terrain {
    fn default() -> Self {
        Self::new()
    }
}

fn slot(kind: ViewKind) -> usize {
    match kind {
        ViewKind::Main => 0,
        ViewKind::WaterReflection => 1,
        ViewKind::MirrorReflection => 2,
        ViewKind::CubeFace(f) => 3 + (f as usize).min(5),
        ViewKind::Shadow(c) => 9 + (c as usize).min(3),
    }
}

impl Terrain {
    pub fn new() -> Self {
        Self {
            hm: None,
            stat: None,
            pipes: None,
            grid: None,
            materials: Materials::new(),
            params_applied: None,
            draws: [ViewDraws::default(); VIEW_SLOTS],
            scratch: Vec::new(),
            buckets: (0..MAX_LEVELS).map(|_| Vec::new()).collect(),
            tris: Cell::new(0),
            draw_calls: Cell::new(0),
            patches_drawn: Cell::new(0),
        }
    }

    // ---------------------------------------------------------------------------- heightmap

    /// Gera heightmap + derivados por compute, lê a altura de volta (bloqueante, só no startup) e instala.
    fn generate_heightmap(&mut self, cx: &mut PrepareCx) {
        let gpu = cx.gpu;
        let t0 = std::time::Instant::now();
        let res = HEIGHTMAP_RES;
        let st = wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING;
        let base = gpu.texture_2d("heightmap base", (res, res), wgpu::TextureFormat::Rgba32Float, 1, st);
        let height = gpu.texture_2d("heightmap", (res, res), wgpu::TextureFormat::R32Float, 1, st | wgpu::TextureUsages::COPY_SRC);
        let tnormal = gpu.texture_2d("terrain normal/ao", (res, res), wgpu::TextureFormat::Rgba16Float, 1, st);
        let splat = gpu.texture_2d("terrain splat", (res, res), wgpu::TextureFormat::Rgba8Unorm, 1, st);

        let module = shader::create(gpu, "heightmap", include_str!("../../shaders/heightmap.wgsl"));
        let d2 = wgpu::TextureViewDimension::D2;
        let wo = wgpu::StorageTextureAccess::WriteOnly;
        let bgl_base = pipeline::bind_group_layout(gpu, "hm base", &[entry::storage_texture(1, wgpu::TextureFormat::Rgba32Float, wo, d2)]);
        let bgl_detail = pipeline::bind_group_layout(
            gpu,
            "hm detail",
            &[entry::texture(0, d2, false), entry::storage_texture(2, wgpu::TextureFormat::R32Float, wo, d2)],
        );
        let bgl_derive = pipeline::bind_group_layout(
            gpu,
            "hm derive",
            &[
                entry::texture(0, d2, false),
                entry::storage_texture(3, wgpu::TextureFormat::Rgba16Float, wo, d2),
                entry::storage_texture(4, wgpu::TextureFormat::Rgba8Unorm, wo, d2),
            ],
        );
        let mk = |bgl: &wgpu::BindGroupLayout, entry_point: &str| {
            let layout = pipeline::layout(gpu, entry_point, &[None, None, Some(bgl)]);
            pipeline::compute_pipeline(gpu, entry_point, &module, entry_point, &layout)
        };
        let p_base = mk(&bgl_base, "hm_base");
        let p_detail = mk(&bgl_detail, "hm_detail");
        let p_derive = mk(&bgl_derive, "hm_derive");
        let v = |t: &wgpu::Texture| gpu::full_view(t, d2, "hm view");
        let (v_base, v_height, v_normal, v_splat) = (v(&base), v(&height), v(&tnormal), v(&splat));
        let bg = |layout: &wgpu::BindGroupLayout, entries: &[(u32, &wgpu::TextureView)]| {
            let e: Vec<wgpu::BindGroupEntry> = entries
                .iter()
                .map(|(b, view)| wgpu::BindGroupEntry { binding: *b, resource: wgpu::BindingResource::TextureView(view) })
                .collect();
            gpu.device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("heightmap"), layout, entries: &e })
        };
        let bg_base = bg(&bgl_base, &[(1, &v_base)]);
        let bg_detail = bg(&bgl_detail, &[(0, &v_base), (2, &v_height)]);
        let bg_derive = bg(&bgl_derive, &[(0, &v_height), (3, &v_normal), (4, &v_splat)]);
        let groups = res.div_ceil(8);
        for (label, pipe, group) in [("hm base", &p_base, &bg_base), ("hm detail", &p_detail, &bg_detail), ("hm derive", &p_derive, &bg_derive)] {
            gpu.submit_now(label, |enc| {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some(label), timestamp_writes: None });
                pass.set_pipeline(pipe);
                pass.set_bind_group(2, group, &[]);
                pass.dispatch_workgroups(groups, groups, 1);
            });
        }
        let bytes = gpu.read_texture_blocking(&height, 4);
        let mut patch_bounds = vec![(0.0f32, 0.0f32); (PATCHES_PER_SIDE * PATCHES_PER_SIDE) as usize];
        let nb = PATCHES_PER_SIDE / BLOCK;
        let mut block_bounds = vec![(f32::MAX, f32::MIN); (nb * nb) as usize];
        if bytes.len() == (res * res * 4) as usize {
            let heights: Vec<f32> = bytemuck::cast_slice(&bytes).to_vec();
            let (mn, mx) = heights.iter().fold((f32::MAX, f32::MIN), |(a, b), &h| (a.min(h), b.max(h)));
            log::info!("heightmap {res}²: altura {mn:.1}..{mx:.1} m");
            let tpp = (res / PATCHES_PER_SIDE) as i32; // texels por patch
            for pz in 0..PATCHES_PER_SIDE {
                for px in 0..PATCHES_PER_SIDE {
                    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
                    for j in (pz as i32 * tpp - 1)..=(pz as i32 * tpp + tpp) {
                        let jj = j.clamp(0, res as i32 - 1) as usize;
                        for i in (px as i32 * tpp - 1)..=(px as i32 * tpp + tpp) {
                            let ii = i.clamp(0, res as i32 - 1) as usize;
                            let h = heights[jj * res as usize + ii];
                            lo = lo.min(h);
                            hi = hi.max(h);
                        }
                    }
                    patch_bounds[(pz * PATCHES_PER_SIDE + px) as usize] = (lo, hi);
                    let b = &mut block_bounds[((pz / BLOCK) * nb + px / BLOCK) as usize];
                    b.0 = b.0.min(lo);
                    b.1 = b.1.max(hi);
                }
            }
            cx.world.set_heightmap(res, heights);
            let w = &*cx.world;
            let pts = [
                ("lip", 0.0, -176.5),
                ("poço", 0.0, -172.0),
                ("poço x20", 20.0, -172.0),
                ("poço x-20", -20.0, -172.0),
                ("poço x20 z-169", 20.0, -169.0),
                ("poço x-25 z-166", -25.0, -166.0),
                ("poço z-150", 0.0, -150.0),
                ("poço x25 z-140", 25.0, -140.0),
                ("rio z-300", 0.0, -300.0),
                ("espelho", 95.0, -20.0),
                ("esferas", -70.0, 35.0),
            ];
            let txt: Vec<String> = pts.iter().map(|(n, x, z)| format!("{n} {:.1}", w.height_at(*x, *z))).collect();
            log::info!("terreno (m): {}", txt.join(" · "));
        } else {
            log::error!("readback do heightmap falhou");
            patch_bounds.iter_mut().for_each(|b| *b = (-20.0, 400.0));
            block_bounds.iter_mut().for_each(|b| *b = (-20.0, 400.0));
        }
        drop(base);
        cx.shared.set_heightmap(height);
        cx.shared.set_aux(1, Some(v_splat.clone()));
        let vram = (res as u64).pow(2) * (4 + 8 + 4);
        self.hm = Some(HeightRes { tnormal: v_normal, splat: v_splat, patch_bounds, block_bounds, vram });
        log::info!("terreno gerado em {:.0} ms (CPU, inclui readback)", t0.elapsed().as_secs_f32() * 1000.0);
    }

    // ---------------------------------------------------------------------------- pipelines

    fn build_static(&mut self, gpu: &Gpu, cx: &PrepareCx) {
        let hm = self.hm.as_ref().unwrap();
        let module = terrain_module(gpu, "terrain shadow", &VariantConsts { triplanar: false, pom: false, layers: 1, octaves: 0, wetness: false });
        let bgl = pipeline::bind_group_layout(gpu, "terrain", &[entry::uniform(0), entry::texture_2d(1), entry::texture_2d(2)]);
        let params = gpu.uniform_buffer("terrain params", &TerrainParams::zeroed());
        let bind_group = pipeline::bind_group(
            gpu,
            "terrain",
            &bgl,
            &[
                params.as_entire_binding(),
                wgpu::BindingResource::TextureView(&hm.tnormal),
                wgpu::BindingResource::TextureView(&hm.splat),
            ],
        );
        let vl = [instance_layout()];
        let extra = [&bgl];
        let shadow = ShadowPipeline::new("terrain shadow", &module, "vs_shadow").buffers(&vl).extra(&extra).build(gpu, cx.shared);
        let cap = (VIEW_SLOTS as u64) * (PATCHES_PER_SIDE as u64).pow(2) * 4;
        let instances = gpu.buffer("terrain instances", cap, wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST);
        self.stat = Some(Static { bgl, shadow, params, bind_group, instances });
    }

    fn build_pipes(&mut self, gpu: &Gpu, cx: &PrepareCx, key: PipeKey) {
        let st = self.stat.as_ref().unwrap();
        let full = VariantConsts { triplanar: key.triplanar, pom: key.pom, layers: key.layers, octaves: key.octaves, wetness: key.wetness };
        // views secundárias: eixo dominante, sem POM/detalhe, no máx. 2 camadas
        let cheap = VariantConsts { triplanar: false, pom: false, layers: key.layers.min(2), octaves: 0, wetness: key.wetness };
        let m_full = terrain_module(gpu, "terrain", &full);
        let m_cheap = terrain_module(gpu, "terrain cheap", &cheap);
        let main = color_pipeline(gpu, cx, &m_full, &st.bgl, "terrain", false);
        let cheap = color_pipeline(gpu, cx, &m_cheap, &st.bgl, "terrain cheap", false);
        let wire = (key.wire && gpu.caps.wireframe).then(|| color_pipeline(gpu, cx, &m_full, &st.bgl, "terrain wire", true));
        self.pipes = Some(Pipes { key, main, cheap, wire });
    }

    fn build_grid(&mut self, gpu: &Gpu, grid_res: u32) {
        let q = (grid_res.clamp(256, 4096).next_power_of_two() / PATCHES_PER_SIDE).max(2);
        let max_level = q.trailing_zeros().min(MAX_LEVELS as u32 - 1);
        let mut indices: Vec<u16> = Vec::new();
        let mut levels = Vec::new();
        for level in 0..=max_level {
            let n = (q >> level).max(1);
            let side = n + 3; // vértices por lado, com a saia
            let first = indices.len() as u32;
            for j in 0..side - 1 {
                for i in 0..side - 1 {
                    let a = (j * side + i) as u16;
                    let b = a + 1;
                    let c = a + side as u16;
                    let d = c + 1;
                    indices.extend_from_slice(&[a, c, b, b, c, d]);
                }
            }
            levels.push((first, indices.len() as u32 - first));
        }
        let index_buffer = gpu.buffer_init("terrain indices", bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX);
        self.grid = Some(Grid { q, max_level, index_buffer, levels });
    }

    fn params_for(&self, s: &crate::settings::Settings) -> TerrainParams {
        let g = self.grid.as_ref().unwrap();
        let t = &s.terrain;
        TerrainParams {
            patch_size: PATCH_SIZE,
            lod_range: if t.lod_enabled { t.lod_distance.max(16.0) } else { 0.0 },
            skirt: SKIRT,
            pom_scale: 0.035,
            patch_quads: g.q,
            patches: PATCHES_PER_SIDE,
            max_level: g.max_level,
            pom_steps: t.pom_steps.clamp(4, 64),
            tile: 4.0,
            pom_distance: 60.0,
            wet_strength: 1.0,
            detail_strength: 0.06,
        }
    }

    // ---------------------------------------------------------------------------- culling

    /// Patches visíveis de um view, agrupados por nível de LOD, anexados a `self.scratch`.
    fn cull_view(&mut self, view: &View, main_cam: Vec3, s: &crate::settings::Settings) -> ViewDraws {
        let (Some(hm), Some(g)) = (&self.hm, &self.grid) else { return ViewDraws::default() };
        let t = &s.terrain;
        let is_shadow = view.kind.is_shadow();
        let cam = if is_shadow { main_cam } else { view.camera_pos };
        // sombras: mesmo LOD da view principal (ver lod_factor em terrain.wgsl)
        let scale = if is_shadow { 1.0 } else { view.uniform.lod_scale };
        let range = if t.lod_enabled { t.lod_distance.max(16.0) } else { 0.0 };
        let max_d = t.max_distance;
        let clip = view.clip_plane;
        let has_clip = clip != Vec4::new(0.0, 0.0, 0.0, 1.0);
        let planes = view.frustum.planes;
        // sombra: sem o plano near (casters atrás da caixa da cascata ainda projetam sombra)
        let inside = |mn: Vec3, mx: Vec3| -> bool {
            for (k, p) in planes.iter().enumerate() {
                if is_shadow && k == 4 {
                    continue;
                }
                let n = p.truncate();
                let v = Vec3::new(
                    if n.x >= 0.0 { mx.x } else { mn.x },
                    if n.y >= 0.0 { mx.y } else { mn.y },
                    if n.z >= 0.0 { mx.z } else { mn.z },
                );
                if n.dot(v) + p.w < 0.0 {
                    return false;
                }
            }
            if has_clip {
                let n = clip.truncate();
                let v = Vec3::new(
                    if n.x >= 0.0 { mx.x } else { mn.x },
                    if n.y >= 0.0 { mx.y } else { mn.y },
                    if n.z >= 0.0 { mx.z } else { mn.z },
                );
                if n.dot(v) + clip.w < 0.0 {
                    return false;
                }
            }
            true
        };
        let dist = |mn: Vec3, mx: Vec3| (cam.clamp(mn, mx) - cam).length();
        for b in self.buckets.iter_mut() {
            b.clear();
        }
        let nb = PATCHES_PER_SIDE / BLOCK;
        let skirt = SKIRT + PATCH_SIZE / g.q as f32 * 0.75 * (1 << g.max_level) as f32;
        for bz in 0..nb {
            for bx in 0..nb {
                let (lo, hi) = hm.block_bounds[(bz * nb + bx) as usize];
                let bmn = Vec3::new(-TERRAIN_HALF + (bx * BLOCK) as f32 * PATCH_SIZE, lo - skirt, -TERRAIN_HALF + (bz * BLOCK) as f32 * PATCH_SIZE);
                let bmx = Vec3::new(bmn.x + BLOCK as f32 * PATCH_SIZE, hi, bmn.z + BLOCK as f32 * PATCH_SIZE);
                if dist(bmn, bmx) > max_d || !inside(bmn, bmx) {
                    continue;
                }
                for pz in bz * BLOCK..(bz + 1) * BLOCK {
                    for px in bx * BLOCK..(bx + 1) * BLOCK {
                        let (lo, hi) = hm.patch_bounds[(pz * PATCHES_PER_SIDE + px) as usize];
                        let mn = Vec3::new(-TERRAIN_HALF + px as f32 * PATCH_SIZE, lo - skirt, -TERRAIN_HALF + pz as f32 * PATCH_SIZE);
                        let mx = Vec3::new(mn.x + PATCH_SIZE, hi, mn.z + PATCH_SIZE);
                        let d = dist(mn, mx);
                        if d > max_d || !inside(mn, mx) {
                            continue;
                        }
                        let level = if range > 0.0 {
                            let r = d * scale / range;
                            if r < 1.0 { 0 } else { (r.log2().floor() as u32 + 1).min(g.max_level) }
                        } else {
                            0
                        };
                        self.buckets[level as usize].push(px | (pz << 8) | (level << 16));
                    }
                }
            }
        }
        let mut vd = ViewDraws { active: true, ..Default::default() };
        for (level, b) in self.buckets.iter().enumerate() {
            vd.ranges[level] = (self.scratch.len() as u32, b.len() as u32);
            self.scratch.extend_from_slice(b);
        }
        vd
    }

    fn draw_view(&self, pass: &mut wgpu::RenderPass<'_>, view: &View, pipe: &wgpu::RenderPipeline) {
        let (Some(st), Some(g)) = (&self.stat, &self.grid) else { return };
        let vd = &self.draws[slot(view.kind)];
        if !vd.active {
            return;
        }
        pass.set_pipeline(pipe);
        view.bind(pass);
        pass.set_bind_group(2, &st.bind_group, &[]);
        pass.set_index_buffer(g.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        pass.set_vertex_buffer(0, st.instances.slice(..));
        let mut tris = 0u64;
        let mut calls = 0u32;
        let mut inst = 0u64;
        for (level, &(first, count)) in g.levels.iter().enumerate() {
            let (start, n) = vd.ranges[level];
            if n == 0 {
                continue;
            }
            pass.draw_indexed(first..first + count, 0, start..start + n);
            tris += (count / 3) as u64 * n as u64;
            calls += 1;
            inst += n as u64;
        }
        self.tris.set(self.tris.get() + tris);
        self.draw_calls.set(self.draw_calls.get() + calls);
        self.patches_drawn.set(self.patches_drawn.get() + inst);
    }
}

/// Constantes de compilação de uma variante do shader do terreno.
struct VariantConsts {
    triplanar: bool,
    pom: bool,
    layers: u32,
    octaves: u32,
    wetness: bool,
}

/// common.wgsl + constantes da variante + terrain.wgsl.
fn terrain_module(gpu: &Gpu, label: &str, c: &VariantConsts) -> wgpu::ShaderModule {
    let consts = format!(
        "const TRIPLANAR: bool = {};\nconst POM: bool = {};\nconst LAYERS: u32 = {}u;\nconst DETAIL_OCTAVES: i32 = {};\nconst WETNESS: bool = {};\n",
        c.triplanar,
        c.pom,
        c.layers.clamp(1, 4),
        c.octaves.min(8),
        c.wetness
    );
    shader::create_parts(gpu, label, &[&consts, include_str!("../../shaders/terrain.wgsl")])
}

fn instance_layout() -> wgpu::VertexBufferLayout<'static> {
    const ATTR: [wgpu::VertexAttribute; 1] = [wgpu::VertexAttribute { format: wgpu::VertexFormat::Uint32, offset: 0, shader_location: 0 }];
    wgpu::VertexBufferLayout { array_stride: 4, step_mode: wgpu::VertexStepMode::Instance, attributes: &ATTR }
}

/// Pipeline de cor compatível com Main/reflexos/cubo, com constantes override.
fn color_pipeline(
    gpu: &Gpu,
    cx: &PrepareCx,
    module: &wgpu::ShaderModule,
    bgl: &wgpu::BindGroupLayout,
    label: &str,
    wire: bool,
) -> wgpu::RenderPipeline {
    let layout = pipeline::scene_layout(gpu, cx.shared, label, &[bgl]);
    let opts = wgpu::PipelineCompilationOptions::default();
    let vl = [Some(instance_layout())];
    shader::checked(gpu, &format!("pipeline '{label}'"), || {
        gpu.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(label),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module, entry_point: Some("vs_main"), compilation_options: opts.clone(), buffers: &vl },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Back),
                unclipped_depth: false,
                polygon_mode: if wire { wgpu::PolygonMode::Line } else { wgpu::PolygonMode::Fill },
                conservative: false,
            },
            depth_stencil: Some(pipeline::depth_opaque()),
            multisample: wgpu::MultisampleState::default(),
            fragment: Some(wgpu::FragmentState {
                module,
                entry_point: Some("fs_main"),
                compilation_options: opts,
                targets: &[Some(wgpu::ColorTargetState { format: gpu::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            multiview_mask: None,
            cache: None,
        })
    })
}

impl TerrainParams {
    fn zeroed() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}

impl Module for Terrain {
    fn name(&self) -> &'static str {
        "terrain"
    }

    fn prepare(&mut self, cx: &mut PrepareCx) {
        self.tris.set(0);
        self.draw_calls.set(0);
        self.patches_drawn.set(0);
        if self.hm.is_none() {
            self.generate_heightmap(cx);
        }
        self.materials.prepare(cx.gpu, cx.shared, &cx.settings.textures);
        if self.stat.is_none() {
            self.build_static(cx.gpu, cx);
        }
        let s = &cx.settings.terrain;
        let key = PipeKey {
            triplanar: s.triplanar,
            pom: s.pom_enabled,
            layers: cx.settings.textures.layers_sampled.clamp(1, 4),
            octaves: s.detail_noise_octaves.min(8),
            wetness: s.wetness,
            wire: cx.settings.general.wireframe,
        };
        if self.pipes.as_ref().is_none_or(|p| p.key != key) {
            self.build_pipes(cx.gpu, cx, key);
        }
        let want_q = (s.grid_res.clamp(256, 4096).next_power_of_two() / PATCHES_PER_SIDE).max(2);
        if self.grid.as_ref().is_none_or(|g| g.q != want_q) {
            self.build_grid(cx.gpu, s.grid_res);
        }
        let p = self.params_for(cx.settings);
        if self.params_applied != Some(p) {
            cx.gpu.write(&self.stat.as_ref().unwrap().params, &p);
            self.params_applied = Some(p);
        }
    }

    fn compute(&mut self, cx: &FrameCx, _enc: &mut wgpu::CommandEncoder) {
        // culling na CPU de todos os views do frame; um único upload das instâncias
        self.scratch.clear();
        self.draws = [ViewDraws::default(); VIEW_SLOTS];
        let main_cam = cx.views.main.camera_pos;
        let views = std::iter::once(&cx.views.main)
            .chain(cx.views.water_refl.iter())
            .chain(cx.views.mirror_refl.iter())
            .chain(cx.views.cube.iter())
            .chain(cx.views.shadow.iter());
        for v in views {
            let d = self.cull_view(v, main_cam, cx.settings);
            self.draws[slot(v.kind)] = d;
        }
        if let Some(st) = &self.stat
            && !self.scratch.is_empty()
        {
            cx.gpu.queue.write_buffer(&st.instances, 0, bytemuck::cast_slice(&self.scratch));
        }
    }

    fn draw_shadow(&self, _cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(st) = &self.stat else { return };
        self.draw_view(pass, view, &st.shadow);
    }

    fn draw_opaque(&self, cx: &FrameCx, pass: &mut wgpu::RenderPass<'_>, view: &View) {
        let Some(p) = &self.pipes else { return };
        let pipe = if view.is_main() {
            if cx.settings.general.wireframe { p.wire.as_ref().unwrap_or(&p.main) } else { &p.main }
        } else {
            &p.cheap
        };
        self.draw_view(pass, view, pipe);
    }

    fn stats(&self) -> ModuleStats {
        let inst = self.stat.as_ref().map_or(0, |s| s.instances.size());
        let idx = self.grid.as_ref().map_or(0, |g| g.index_buffer.size());
        ModuleStats {
            triangles: self.tris.get(),
            draw_calls: self.draw_calls.get(),
            instances: self.patches_drawn.get(),
            vram_bytes: self.hm.as_ref().map_or(0, |h| h.vram) + self.materials.vram_bytes() + inst + idx,
            ..Default::default()
        }
    }
}
