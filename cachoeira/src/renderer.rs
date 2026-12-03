//! Orquestração do frame: grafo fixo da §4 (prepare → globals/views → compute → sombras →
//! cubemap → reflexos → opaco × scene_repeat → after_opaque → cópias → transparente → pós).
//! O encoder volta para o chamador (egui por cima) e `finish` resolve o profiler e submete.

use std::collections::HashMap;

use glam::{Mat4, Vec3, Vec4};

use crate::camera::Camera;
use crate::gpu::Gpu;
use crate::modules::{self, FrameCx, GlobalsCx, Module, ModuleStats, PrepareCx, Views};
use crate::pipeline::{DEPTH_CLEAR_MAIN, DEPTH_CLEAR_SHADOW, MipGen, begin_scene_pass};
use crate::profiler::{GpuTimings, Profiler};
use crate::settings::{ReflectionDetail, Settings};
use crate::shared::SharedResources;
use crate::targets::{SHADOW_LAYERS, Targets};
use crate::view::{self, CameraParams, Globals, View, ViewKind, ViewMatrices, ViewUniform};
use crate::world::{self, World};

const CLEAR_HDR: wgpu::Color = wgpu::Color { r: 0.0, g: 0.0, b: 0.0, a: 1.0 };

struct ViewSlot {
    buffer: wgpu::Buffer,
    bind_group0: wgpu::BindGroup,
}

/// Informações do último frame codificado.
#[derive(Clone, Debug, Default)]
pub struct FrameInfo {
    pub frame: u64,
    pub cpu_encode_ms: f32,
    pub water_refl: bool,
    pub mirror_refl: bool,
    pub cube_updated: bool,
    pub shadow_cascades: u32,
    pub scene_repeat: u32,
}

pub struct Renderer {
    pub targets: Targets,
    pub shared: SharedResources,
    pub profiler: Profiler,
    pub mipgen: MipGen,
    pub modules: Vec<Box<dyn Module>>,
    pub world: World,
    pub globals: Globals,
    pub frame: u64,
    pub output_size: (u32, u32),
    pub last_frame: FrameInfo,
    globals_buffer: wgpu::Buffer,
    slots: HashMap<ViewKind, ViewSlot>,
    prev_view_proj: Option<Mat4>,
    first_prepare: bool,
    targets_seen: u64,
    cube_valid: bool,
    labels: HashMap<(&'static str, &'static str), &'static str>,
}

impl Renderer {
    pub fn new(gpu: &Gpu, settings: &Settings, output_size: (u32, u32), output_format: wgpu::TextureFormat, headless: bool) -> Self {
        let mipgen = MipGen::new(gpu);
        let targets = Targets::new(gpu, &mipgen, output_size, output_format, &settings.render, headless);
        let shared = SharedResources::new(gpu, &targets);
        let profiler = Profiler::new(gpu);
        let globals = Globals::default();
        let globals_buffer = gpu.uniform_buffer("globals", &globals);

        let mut kinds = vec![ViewKind::Main, ViewKind::WaterReflection, ViewKind::MirrorReflection];
        kinds.extend((0..6).map(ViewKind::CubeFace));
        kinds.extend((0..SHADOW_LAYERS as u8).map(ViewKind::Shadow));
        let mut slots = HashMap::new();
        for k in kinds {
            let buffer = gpu.uniform_buffer(&format!("view {}", k.label()), &ViewUniform::zeroed_default());
            let bind_group0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(&format!("group0 {}", k.label())),
                layout: &shared.group0_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: buffer.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: globals_buffer.as_entire_binding() },
                ],
            });
            slots.insert(k, ViewSlot { buffer, bind_group0 });
        }

        Self {
            targets,
            shared,
            profiler,
            mipgen,
            modules: modules::create_modules(),
            world: World::new(),
            globals,
            frame: 0,
            output_size,
            last_frame: FrameInfo::default(),
            globals_buffer,
            slots,
            prev_view_proj: None,
            first_prepare: true,
            targets_seen: 0,
            cube_valid: false,
            labels: HashMap::new(),
        }
    }

    pub fn resize(&mut self, output_size: (u32, u32)) {
        self.output_size = (output_size.0.max(1), output_size.1.max(1));
    }

    /// Label estático "estágio/módulo" (internado uma vez).
    fn label(labels: &mut HashMap<(&'static str, &'static str), &'static str>, stage: &'static str, module: &'static str) -> &'static str {
        labels.entry((stage, module)).or_insert_with(|| Box::leak(format!("{stage}/{module}").into_boxed_str()))
    }

    /// Roda o prepare de todos os módulos (também usado no startup antes do primeiro frame).
    pub fn prepare(&mut self, gpu: &Gpu, settings: &Settings, time: f64) {
        let targets_changed = self.targets.update(gpu, &self.mipgen, self.output_size, &settings.render);
        let targets_changed = targets_changed || self.targets.generation != self.targets_seen;
        if targets_changed {
            self.shared.mark_dirty();
            self.cube_valid = false;
        }
        let timings = self.profiler.last().clone();
        for m in self.modules.iter_mut() {
            let mut cx = PrepareCx {
                gpu,
                settings,
                shared: &mut self.shared,
                targets: &self.targets,
                world: &mut self.world,
                mipgen: &self.mipgen,
                profiler: &self.profiler,
                timings: &timings,
                targets_changed,
                frame: self.frame,
                time,
                first: self.first_prepare,
            };
            m.prepare(&mut cx);
        }
        self.first_prepare = false;
        self.targets_seen = self.targets.generation;
        if self.shared.is_dirty() {
            self.shared.rebuild(gpu, &self.targets);
        }
    }

    /// Preenche os Globals a partir dos settings (os módulos ajustam depois).
    fn base_globals(&self, settings: &Settings, time: f64, dt: f32, cam: &CameraParams, cascades: &CascadeSet) -> Globals {
        let (elev, azim) = settings.general.sun_angles();
        let sun = world::sun_direction(azim, elev);
        let el = elev.to_radians();
        // extinção simples pela massa de ar (Kasten-Young)
        let airmass = 1.0 / (el.max(0.0).sin() + 0.15 * (elev.max(0.0) + 3.885).powf(-1.253));
        let beta = Vec3::new(0.05, 0.09, 0.2);
        let trans = Vec3::new((-beta.x * airmass).exp(), (-beta.y * airmass).exp(), (-beta.z * airmass).exp());
        let day = smoothstep(-4.0, 4.0, elev);
        let sun_int = 7.0 * day;
        let sun_color = trans * sun_int;
        let sky_amb = Vec3::new(0.32, 0.45, 0.7) * (0.15 + 0.85 * day);
        let ground_amb = Vec3::new(0.22, 0.19, 0.15) * (0.1 + 0.9 * day);
        let (iw, ih) = self.targets.internal_size;
        let (ow, oh) = self.targets.output_size;
        let r = &settings.render;
        let mut flags = 0;
        if r.shadows_enabled {
            flags |= view::QUALITY_SHADOWS;
        }
        if r.water_reflection {
            flags |= view::QUALITY_WATER_REFL;
        }
        if r.mirror_reflection {
            flags |= view::QUALITY_MIRROR_REFL;
        }
        if r.cubemap_enabled && self.cube_valid {
            flags |= view::QUALITY_ENV_CUBE;
        }
        if settings.general.wireframe {
            flags |= view::QUALITY_WIREFRAME;
        }
        match r.reflections_detail {
            ReflectionDetail::Baixo => {}
            ReflectionDetail::Alto => flags |= view::QUALITY_REFL_DETAIL_HIGH,
            ReflectionDetail::Maximo => flags |= view::QUALITY_REFL_DETAIL_HIGH | view::QUALITY_REFL_DETAIL_MAX,
        }
        let mirror = self.world.mirror();
        let mut svp = [Mat4::IDENTITY; 4];
        let mut texel_world = Vec4::ZERO;
        for (i, c) in cascades.views.iter().enumerate() {
            svp[i] = c.0.view_proj();
            texel_world[i] = c.1;
        }
        let shadow_res = self.targets.shadow_res as f32;
        Globals {
            time: time as f32,
            dt,
            frame: self.frame as u32,
            render_scale: r.render_scale,
            sun_dir: sun.extend(el),
            sun_color: sun_color.extend(sun_int),
            sky_ambient: sky_amb.extend(1.0),
            ground_ambient: ground_amb.extend(1.0),
            fog_color: Vec4::new(0.60, 0.70, 0.82, 0.95),
            fog_params: Vec4::new(0.00045, 0.010, world::WATER_LEVEL, 30.0),
            wind: Vec4::new(0.92, 0.38, 1.0, 0.5),
            shadow_view_proj: svp,
            shadow_splits: Vec4::from_array(cascades.splits),
            shadow_params: Vec4::new(
                cascades.views.len() as f32,
                r.shadow_pcf as f32,
                1.0 / shadow_res,
                if r.shadows_enabled && !cascades.views.is_empty() { 1.0 } else { 0.0 },
            ),
            shadow_bias: Vec4::new(0.0005, 0.0015, 1.5, texel_world.x),
            shadow_texel_world: texel_world,
            main_resolution: Vec4::new(iw as f32, ih as f32, 1.0 / iw as f32, 1.0 / ih as f32),
            output_resolution: Vec4::new(ow as f32, oh as f32, 1.0 / ow as f32, 1.0 / oh as f32),
            main_camera_pos: cam.pos.extend(world::NEAR_PLANE),
            main_camera_dir: cam.forward.extend((cam.fov_y * 0.5).tan()),
            exposure: 1.0,
            water_level: world::WATER_LEVEL,
            quality_flags: flags,
            env_cube_mips: self.targets.env_cube_mips as f32,
            env_cube_center: self.world.cubemap_center().extend(if self.cube_valid { 1.0 } else { 0.0 }),
            mirror_plane: mirror.plane(),
            mirror_center: mirror.face_center.extend(mirror.width),
            misc: Vec4::new(self.shared.sky_cube_mips as f32, self.targets.scene_color_mips as f32, 0.0, 0.0),
            user: [Vec4::ZERO; 8],
        }
    }

    fn make_view(&self, gpu: &Gpu, kind: ViewKind, m: &ViewMatrices, size: (u32, u32), prev: Mat4, lod_scale: f32) -> View {
        let u = m.to_uniform(kind, size, prev, lod_scale);
        let slot = &self.slots[&kind];
        gpu.write(&slot.buffer, &u);
        let vp = m.view_proj();
        View {
            kind,
            bind_group0: slot.bind_group0.clone(),
            bind_group1: self.shared.bind_group_for(kind).clone(),
            uniform: u,
            view: m.view,
            proj: m.proj,
            view_proj: vp,
            camera_pos: m.camera_pos,
            forward: m.forward,
            frustum: view::Frustum::from_view_proj(vp),
            size,
            clip_plane: m.clip_plane,
        }
    }

    /// Codifica o frame inteiro e devolve o encoder (o chamador pode desenhar UI e chama `finish`).
    /// `output` = alvo LDR final (swapchain); None = saída headless dos Targets.
    pub fn encode(&mut self, gpu: &Gpu, settings: &Settings, camera: &Camera, time: f64, dt: f32, output: Option<&wgpu::TextureView>) -> wgpu::CommandEncoder {
        let t0 = std::time::Instant::now();
        self.profiler.poll(&gpu.device);
        self.prepare(gpu, settings, time);
        let output_view = match output {
            Some(v) => v.clone(),
            None => self.targets.headless_view().clone(),
        };
        let output = &output_view;

        let r = &settings.render;
        let (iw, ih) = self.targets.internal_size;
        let aspect = iw as f32 / ih.max(1) as f32;
        let cam = camera.params(aspect);

        // cascatas
        let (elev, azim) = settings.general.sun_angles();
        let sun = world::sun_direction(azim, elev);
        let mut cascades = CascadeSet { splits: [0.0; 4], views: Vec::new() };
        if r.shadows_enabled && elev > -2.0 {
            let n = r.shadow_cascades.clamp(1, SHADOW_LAYERS) as usize;
            let splits = view::cascade_splits(n, 1.0, r.shadow_distance.max(10.0));
            cascades.splits = splits;
            let mut near = world::NEAR_PLANE;
            for s in splits.iter().take(n) {
                cascades.views.push(view::shadow_cascade_view(&cam, sun, near, *s, self.targets.shadow_res));
                near = *s;
            }
        }

        // globals
        let mut globals = self.base_globals(settings, time, dt, &cam, &cascades);
        {
            let gcx = GlobalsCx { settings, world: &self.world, time, frame: self.frame };
            for m in self.modules.iter_mut() {
                m.update_globals(&gcx, &mut globals);
            }
        }
        self.globals = globals;
        gpu.write(&self.globals_buffer, &self.globals);

        // views
        let main_m = view::main_view(&cam);
        let main_vp = main_m.view_proj();
        let prev = self.prev_view_proj.unwrap_or(main_vp);
        let main = self.make_view(gpu, ViewKind::Main, &main_m, self.targets.internal_size, prev, 1.0);
        self.prev_view_proj = Some(main_vp);

        let water_on = r.water_reflection && settings.water.enabled && cam.pos.y > world::WATER_LEVEL;
        let water_refl = water_on.then(|| {
            let m = view::planar_reflection_view(&cam, Vec4::new(0.0, 1.0, 0.0, -world::WATER_LEVEL), 0.3);
            self.make_view(gpu, ViewKind::WaterReflection, &m, self.targets.water_refl.size(), m.view_proj(), 1.5)
        });

        let mirror = self.world.mirror();
        let plane = mirror.plane();
        let in_front = plane.truncate().dot(cam.pos) + plane.w > 0.05;
        let mirror_visible = in_front && main.frustum.contains_any_polygon(&mirror.corners()) && {
            let c = mirror.corners();
            let (mn, mx) = c.iter().fold((Vec3::splat(f32::MAX), Vec3::splat(f32::MIN)), |(a, b), p| (a.min(*p), b.max(*p)));
            main.frustum.contains_aabb(mn, mx)
        };
        let mirror_on = r.mirror_reflection && settings.mirror.monolith_enabled && mirror_visible;
        let mirror_refl = mirror_on.then(|| {
            let m = view::planar_reflection_view(&cam, plane, -0.03);
            self.make_view(gpu, ViewKind::MirrorReflection, &m, self.targets.mirror_refl.size(), m.view_proj(), 1.5)
        });

        let cube_due = r.cubemap_enabled && (!self.cube_valid || self.frame % r.cubemap_interval.max(1) as u64 == 0);
        let cube: Vec<View> = if cube_due {
            let c = self.world.cubemap_center();
            let res = self.targets.env_cube_res;
            (0..6)
                .map(|f| {
                    let m = view::cube_face_view(c, f);
                    self.make_view(gpu, ViewKind::CubeFace(f as u8), &m, (res, res), m.view_proj(), 3.0)
                })
                .collect()
        } else {
            Vec::new()
        };

        let shadow: Vec<View> = cascades
            .views
            .iter()
            .enumerate()
            .map(|(i, (m, _))| {
                let res = self.targets.shadow_res;
                self.make_view(gpu, ViewKind::Shadow(i as u8), m, (res, res), m.view_proj(), 2.0 + i as f32)
            })
            .collect();

        let views = Views { main, water_refl, mirror_refl, cube, shadow };
        let timings: GpuTimings = self.profiler.last().clone();

        let mut enc = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });
        self.profiler.begin_frame(r.profiler, self.frame);
        let frame_scope = self.profiler.begin(&mut enc, "frame");

        let labels = &mut self.labels;
        let modules = &mut self.modules;
        let cx = FrameCx {
            gpu,
            settings,
            globals: &self.globals,
            time,
            dt,
            frame: self.frame,
            shared: &self.shared,
            targets: &self.targets,
            profiler: &self.profiler,
            timings: &timings,
            world: &self.world,
            views: &views,
            camera,
            mipgen: &self.mipgen,
            output,
        };
        let prof = &self.profiler;

        // 3. compute
        let s = prof.begin(&mut enc, "compute");
        for m in modules.iter_mut() {
            let l = Self::label(labels, "compute", m.name());
            let ms = prof.begin(&mut enc, l);
            m.compute(&cx, &mut enc);
            prof.end(&mut enc, ms);
        }
        prof.end(&mut enc, s);

        // 4. sombras
        if !views.shadow.is_empty() {
            let s = prof.begin(&mut enc, "shadow");
            for (i, v) in views.shadow.iter().enumerate() {
                let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("shadow"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.targets.shadow_layers[i],
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(DEPTH_CLEAR_SHADOW), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                for m in modules.iter() {
                    let l = Self::label(labels, "shadow", m.name());
                    let ms = prof.begin_pass(&mut pass, l);
                    m.draw_shadow(&cx, &mut pass, v);
                    prof.end_pass(&mut pass, ms);
                }
            }
            prof.end(&mut enc, s);
        }

        // 5. cubemap dinâmico
        let cube_updated = !views.cube.is_empty();
        if cube_updated {
            let s = prof.begin(&mut enc, "cube");
            for (f, v) in views.cube.iter().enumerate() {
                let mut pass = begin_scene_pass(
                    &mut enc,
                    "cube face",
                    &self.targets.env_cube_faces[f],
                    wgpu::LoadOp::Clear(CLEAR_HDR),
                    &self.targets.env_cube_depth.view,
                    wgpu::LoadOp::Clear(DEPTH_CLEAR_MAIN),
                    wgpu::StoreOp::Discard,
                    None,
                );
                Self::draw_scene(&cx, modules, labels, &mut pass, v, "cube", false);
            }
            self.mipgen.run(gpu, &mut enc, &self.targets.env_cube_chain);
            prof.end(&mut enc, s);
        }

        // 6. reflexo da água
        if let Some(v) = &views.water_refl {
            let s = prof.begin(&mut enc, "refl_water");
            let mut pass = begin_scene_pass(
                &mut enc,
                "water reflection",
                &self.targets.water_refl.view,
                wgpu::LoadOp::Clear(CLEAR_HDR),
                &self.targets.water_refl_depth.view,
                wgpu::LoadOp::Clear(DEPTH_CLEAR_MAIN),
                wgpu::StoreOp::Discard,
                None,
            );
            Self::draw_scene(&cx, modules, labels, &mut pass, v, "refl_water", true);
            drop(pass);
            prof.end(&mut enc, s);
        }

        // 7. reflexo do espelho
        if let Some(v) = &views.mirror_refl {
            let s = prof.begin(&mut enc, "refl_mirror");
            let mut pass = begin_scene_pass(
                &mut enc,
                "mirror reflection",
                &self.targets.mirror_refl.view,
                wgpu::LoadOp::Clear(CLEAR_HDR),
                &self.targets.mirror_refl_depth.view,
                wgpu::LoadOp::Clear(DEPTH_CLEAR_MAIN),
                wgpu::StoreOp::Discard,
                None,
            );
            Self::draw_scene(&cx, modules, labels, &mut pass, v, "refl_mirror", true);
            drop(pass);
            prof.end(&mut enc, s);
        }

        // 8. opaco principal × scene_repeat (cada repetição limpa e redesenha tudo)
        let repeat = r.scene_repeat.clamp(1, 16);
        let s = prof.begin(&mut enc, "opaque");
        for rep in 0..repeat {
            let mut pass = begin_scene_pass(
                &mut enc,
                "main opaque",
                &self.targets.hdr.view,
                wgpu::LoadOp::Clear(CLEAR_HDR),
                &self.targets.depth.view,
                wgpu::LoadOp::Clear(DEPTH_CLEAR_MAIN),
                wgpu::StoreOp::Store,
                None,
            );
            let v = &views.main;
            for m in modules.iter() {
                let l = Self::label(labels, "opaque", m.name());
                let ms = prof.begin_pass(&mut pass, l);
                m.draw_opaque(&cx, &mut pass, v);
                prof.end_pass(&mut pass, ms);
            }
            if rep + 1 == repeat {
                for m in modules.iter() {
                    let l = Self::label(labels, "sky", m.name());
                    let ms = prof.begin_pass(&mut pass, l);
                    m.draw_sky(&cx, &mut pass, v);
                    prof.end_pass(&mut pass, ms);
                }
            }
        }
        prof.end(&mut enc, s);

        // 9. after_opaque (SSAO)
        let s = prof.begin(&mut enc, "after_opaque");
        for m in modules.iter_mut() {
            let l = Self::label(labels, "after_opaque", m.name());
            let ms = prof.begin(&mut enc, l);
            m.after_opaque(&cx, &mut enc);
            prof.end(&mut enc, ms);
        }
        prof.end(&mut enc, s);

        // 10. cópias de cor (com mips) e depth
        let s = prof.begin(&mut enc, "copy");
        fn full(t: &wgpu::Texture) -> wgpu::TexelCopyTextureInfo<'_> {
            wgpu::TexelCopyTextureInfo { texture: t, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All }
        }
        let ext = wgpu::Extent3d { width: iw, height: ih, depth_or_array_layers: 1 };
        enc.copy_texture_to_texture(full(&self.targets.hdr.texture), full(&self.targets.scene_color_copy.texture), ext);
        enc.copy_texture_to_texture(full(&self.targets.depth.texture), full(&self.targets.scene_depth_copy.texture), ext);
        self.mipgen.run(gpu, &mut enc, &self.targets.scene_color_chain);
        prof.end(&mut enc, s);

        // 11. transparente principal
        let s = prof.begin(&mut enc, "transparent");
        {
            let mut pass = begin_scene_pass(
                &mut enc,
                "main transparent",
                &self.targets.hdr.view,
                wgpu::LoadOp::Load,
                &self.targets.depth.view,
                wgpu::LoadOp::Load,
                wgpu::StoreOp::Store,
                None,
            );
            for m in modules.iter() {
                let l = Self::label(labels, "transparent", m.name());
                let ms = prof.begin_pass(&mut pass, l);
                m.draw_transparent(&cx, &mut pass, &views.main);
                prof.end_pass(&mut pass, ms);
            }
        }
        prof.end(&mut enc, s);

        // 12. pós (atmosphere → post, que escreve em output)
        let s = prof.begin(&mut enc, "post");
        for m in modules.iter_mut() {
            let l = Self::label(labels, "post", m.name());
            let ms = prof.begin(&mut enc, l);
            m.post(&cx, &mut enc);
            prof.end(&mut enc, ms);
        }
        prof.end(&mut enc, s);
        prof.end(&mut enc, frame_scope);

        if cube_updated {
            self.cube_valid = true;
        }
        self.last_frame = FrameInfo {
            frame: self.frame,
            cpu_encode_ms: t0.elapsed().as_secs_f32() * 1000.0,
            water_refl: views.water_refl.is_some(),
            mirror_refl: views.mirror_refl.is_some(),
            cube_updated,
            shadow_cascades: views.shadow.len() as u32,
            scene_repeat: repeat,
        };
        enc
    }

    /// Opaco + céu (+ transparente) num pass secundário (cubo/reflexos).
    fn draw_scene(
        cx: &FrameCx,
        modules: &[Box<dyn Module>],
        labels: &mut HashMap<(&'static str, &'static str), &'static str>,
        pass: &mut wgpu::RenderPass<'_>,
        v: &View,
        stage: &'static str,
        transparent: bool,
    ) {
        let prof = cx.profiler;
        // três fases: opaco de todos, céu, transparente (mesmo label soma)
        for phase in 0..3 {
            if phase == 2 && !transparent {
                break;
            }
            for m in modules.iter() {
                let l = Self::label(labels, stage, m.name());
                let ms = prof.begin_pass(pass, l);
                match phase {
                    0 => m.draw_opaque(cx, pass, v),
                    1 => m.draw_sky(cx, pass, v),
                    _ => m.draw_transparent(cx, pass, v),
                }
                prof.end_pass(pass, ms);
            }
        }
    }

    /// Resolve o profiler, submete e agenda o readback. `extra` vem antes (ex.: buffers do egui).
    pub fn finish(&mut self, gpu: &Gpu, mut enc: wgpu::CommandEncoder, extra: Vec<wgpu::CommandBuffer>) -> wgpu::SubmissionIndex {
        self.profiler.resolve(&mut enc);
        let mut cmds = extra;
        cmds.push(enc.finish());
        let idx = gpu.queue.submit(cmds);
        self.profiler.after_submit();
        self.frame += 1;
        idx
    }

    /// Soma das estatísticas dos módulos + alvos da fundação.
    pub fn module_stats(&self) -> (ModuleStats, Vec<(&'static str, ModuleStats)>) {
        let mut total = ModuleStats::default();
        let mut per = Vec::new();
        for m in &self.modules {
            let s = m.stats();
            total += s;
            per.push((m.name(), s));
        }
        total.vram_bytes += self.targets.vram_bytes();
        (total, per)
    }

    pub fn timings(&self) -> &GpuTimings {
        self.profiler.last()
    }
}

struct CascadeSet {
    splits: [f32; 4],
    views: Vec<(ViewMatrices, f32)>,
}

fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl ViewUniform {
    pub fn zeroed_default() -> Self {
        bytemuck::Zeroable::zeroed()
    }
}
