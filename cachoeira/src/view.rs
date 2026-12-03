//! ViewUniform/Globals (espelhos exatos dos structs do common.wgsl), tipos de view e o cálculo
//! das matrizes de cada view (principal, reflexos planares, faces do cubo, cascatas de sombra).

use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Vec3, Vec4};

use crate::world::NEAR_PLANE;

/// Tipo de view. O código numérico vai em `ViewUniform::view_kind`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ViewKind {
    Main,
    WaterReflection,
    MirrorReflection,
    CubeFace(u8),
    Shadow(u8),
}

pub const VIEW_KIND_MAIN: u32 = 0;
pub const VIEW_KIND_WATER_REFL: u32 = 1;
pub const VIEW_KIND_MIRROR_REFL: u32 = 2;
pub const VIEW_KIND_CUBE: u32 = 3;
pub const VIEW_KIND_SHADOW: u32 = 4;

// flags do ViewUniform
pub const VIEW_FLAG_REFLECTION: u32 = 1 << 0; // projeção espelhada (diag(-1,1,1,1))
pub const VIEW_FLAG_CHEAP: u32 = 1 << 1; // view secundária: módulos devem ser mais baratos
pub const VIEW_FLAG_ORTHO: u32 = 1 << 2; // projeção ortográfica (sombra)
pub const VIEW_FLAG_REVERSE_Z: u32 = 1 << 3; // depth reverse-Z (todas exceto sombra)

impl ViewKind {
    pub fn code(self) -> u32 {
        match self {
            ViewKind::Main => VIEW_KIND_MAIN,
            ViewKind::WaterReflection => VIEW_KIND_WATER_REFL,
            ViewKind::MirrorReflection => VIEW_KIND_MIRROR_REFL,
            ViewKind::CubeFace(_) => VIEW_KIND_CUBE,
            ViewKind::Shadow(_) => VIEW_KIND_SHADOW,
        }
    }
    pub fn index(self) -> u32 {
        match self {
            ViewKind::CubeFace(i) | ViewKind::Shadow(i) => i as u32,
            _ => 0,
        }
    }
    pub fn is_main(self) -> bool {
        self == ViewKind::Main
    }
    pub fn is_shadow(self) -> bool {
        matches!(self, ViewKind::Shadow(_))
    }
    pub fn is_cube(self) -> bool {
        matches!(self, ViewKind::CubeFace(_))
    }
    /// Reflexo planar (água ou espelho).
    pub fn is_planar_reflection(self) -> bool {
        matches!(self, ViewKind::WaterReflection | ViewKind::MirrorReflection)
    }
    /// Qualquer view de cor que não é a principal (reflexos e cubo).
    pub fn is_secondary(self) -> bool {
        !self.is_main() && !self.is_shadow()
    }
    pub fn label(self) -> String {
        match self {
            ViewKind::Main => "main".into(),
            ViewKind::WaterReflection => "refl_water".into(),
            ViewKind::MirrorReflection => "refl_mirror".into(),
            ViewKind::CubeFace(i) => format!("cube{i}"),
            ViewKind::Shadow(i) => format!("shadow{i}"),
        }
    }
}

/// Group 0, binding 0. 560 bytes. Layout idêntico ao `struct ViewUniform` do common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct ViewUniform {
    pub view: Mat4,
    pub proj: Mat4,
    pub view_proj: Mat4,
    pub inv_view_proj: Mat4,
    /// view_proj do frame anterior (motion blur). Só faz sentido na Main.
    pub prev_view_proj: Mat4,
    pub inv_view: Mat4,
    pub inv_proj: Mat4,
    /// xyz = posição da câmera deste view, w = near.
    pub camera_pos: Vec4,
    /// xyz = forward, w = tan(fov_y / 2) (0 em ortográfica).
    pub camera_dir: Vec4,
    /// Plano de clip (n, d): descarta dot(vec4(p,1), plane) < 0. (0,0,0,1) = sem clip.
    pub clip_plane: Vec4,
    /// w, h, 1/w, 1/h do alvo deste view.
    pub resolution: Vec4,
    /// xy jitter atual (NDC), zw anterior.
    pub jitter: Vec4,
    pub near: f32,
    pub view_kind: u32,
    pub flags: u32,
    /// Índice da face do cubo / cascata.
    pub index: u32,
    /// Multiplicador de LOD sugerido (1 na Main, maior = mais barato).
    pub lod_scale: f32,
    /// -1 quando a projeção está espelhada em X, senão 1.
    pub mirror_x: f32,
    pub _pad0: f32,
    pub _pad1: f32,
}

/// Group 0, binding 1. Layout idêntico ao `struct Globals` do common.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Globals {
    pub time: f32,
    pub dt: f32,
    pub frame: u32,
    pub render_scale: f32,
    /// xyz direção PARA o sol, w = elevação (rad).
    pub sun_dir: Vec4,
    /// rgb = cor × intensidade, w = intensidade.
    pub sun_color: Vec4,
    pub sky_ambient: Vec4,
    pub ground_ambient: Vec4,
    /// rgb cor da névoa, w = opacidade máxima.
    pub fog_color: Vec4,
    /// x densidade, y queda com a altura, z altura base, w distância de início.
    pub fog_params: Vec4,
    /// xy direção do vento (plano xz), z força, w rajada.
    pub wind: Vec4,
    pub shadow_view_proj: [Mat4; 4],
    /// Distância (ao longo da câmera principal) do fim de cada cascata.
    pub shadow_splits: Vec4,
    /// x cascatas ativas, y raio PCF (texels), z 1/resolução, w 1 se ligado.
    pub shadow_params: Vec4,
    /// x bias constante, y bias por inclinação, z normal offset (texels), w tamanho do texel da cascata 0 (m).
    pub shadow_bias: Vec4,
    /// Tamanho do texel (m) de cada cascata.
    pub shadow_texel_world: Vec4,
    /// Resolução interna principal: w, h, 1/w, 1/h.
    pub main_resolution: Vec4,
    /// Resolução de saída: w, h, 1/w, 1/h.
    pub output_resolution: Vec4,
    /// Câmera principal (para views secundárias): xyz posição, w = near.
    pub main_camera_pos: Vec4,
    pub main_camera_dir: Vec4,
    pub exposure: f32,
    pub water_level: f32,
    /// Bitmask QUALITY_* (ver common.wgsl).
    pub quality_flags: u32,
    /// Número de mips do env_cube.
    pub env_cube_mips: f32,
    /// xyz centro do cubemap dinâmico, w = 1 se válido.
    pub env_cube_center: Vec4,
    /// Plano do espelho (n, d).
    pub mirror_plane: Vec4,
    /// xyz centro da face do espelho, w = largura.
    pub mirror_center: Vec4,
    /// x = mips do sky_cube, y = mips da cópia de cor, z/w livres.
    pub misc: Vec4,
    /// Livre para módulos (pedir via requests/<modulo>.md qual slot usar).
    /// 0: water, 1: waterfall, 2: atmosphere, 3: post, 4: vegetation, 5: terrain, 6: mirror, 7: livre.
    pub user: [Vec4; 8],
}

// bits de quality_flags
pub const QUALITY_SHADOWS: u32 = 1 << 0;
pub const QUALITY_WATER_REFL: u32 = 1 << 1;
pub const QUALITY_MIRROR_REFL: u32 = 1 << 2;
pub const QUALITY_ENV_CUBE: u32 = 1 << 3;
pub const QUALITY_WIREFRAME: u32 = 1 << 4;
pub const QUALITY_SKY_CUBE: u32 = 1 << 5;
pub const QUALITY_CAUSTICS: u32 = 1 << 6;
pub const QUALITY_WATER_DATA: u32 = 1 << 7;
pub const QUALITY_REFL_DETAIL_HIGH: u32 = 1 << 8;
pub const QUALITY_REFL_DETAIL_MAX: u32 = 1 << 9;

impl Default for Globals {
    fn default() -> Self {
        Self::zeroed()
    }
}

/// Frustum por 6 planos (normal para dentro). Funciona para reverse-Z, Z normal e ortográfica.
#[derive(Clone, Copy, Debug, Default)]
pub struct Frustum {
    pub planes: [Vec4; 6],
}

impl Frustum {
    pub fn from_view_proj(m: Mat4) -> Self {
        let r0 = m.row(0);
        let r1 = m.row(1);
        let r2 = m.row(2);
        let r3 = m.row(3);
        let mut planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
        for p in &mut planes {
            let len = p.truncate().length();
            if len > 1e-6 {
                *p /= len;
            } else {
                // plano degenerado (far infinito): aceita tudo
                *p = Vec4::new(0.0, 0.0, 0.0, 1.0);
            }
        }
        Self { planes }
    }

    pub fn contains_sphere(&self, center: Vec3, radius: f32) -> bool {
        self.planes.iter().all(|p| p.truncate().dot(center) + p.w >= -radius)
    }

    pub fn contains_aabb(&self, min: Vec3, max: Vec3) -> bool {
        self.planes.iter().all(|p| {
            let n = p.truncate();
            let v = Vec3::new(
                if n.x >= 0.0 { max.x } else { min.x },
                if n.y >= 0.0 { max.y } else { min.y },
                if n.z >= 0.0 { max.z } else { min.z },
            );
            n.dot(v) + p.w >= 0.0
        })
    }

    /// Algum dos pontos está dentro de todos os planos? (teste conservador por polígono)
    pub fn contains_any_polygon(&self, pts: &[Vec3]) -> bool {
        self.planes
            .iter()
            .all(|p| pts.iter().any(|q| p.truncate().dot(*q) + p.w >= 0.0))
    }
}

/// View de um frame: dados de CPU + bind groups prontos.
#[derive(Clone)]
pub struct View {
    pub kind: ViewKind,
    /// Bind group 0 (ViewUniform + Globals) deste view.
    pub bind_group0: wgpu::BindGroup,
    /// Variante correta do bind group 1 para este view.
    pub bind_group1: wgpu::BindGroup,
    pub uniform: ViewUniform,
    pub view: Mat4,
    pub proj: Mat4,
    pub view_proj: Mat4,
    pub camera_pos: Vec3,
    pub forward: Vec3,
    pub frustum: Frustum,
    /// Tamanho do alvo (px).
    pub size: (u32, u32),
    pub clip_plane: Vec4,
}

impl View {
    /// Liga os groups 0 e 1 no pass.
    pub fn bind(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(0, &self.bind_group0, &[]);
        pass.set_bind_group(1, &self.bind_group1, &[]);
    }
    pub fn bind_compute(&self, pass: &mut wgpu::ComputePass<'_>) {
        pass.set_bind_group(0, &self.bind_group0, &[]);
        pass.set_bind_group(1, &self.bind_group1, &[]);
    }
    pub fn is_main(&self) -> bool {
        self.kind.is_main()
    }
    pub fn is_shadow(&self) -> bool {
        self.kind.is_shadow()
    }
    /// Views baratas (reflexos, cubo, sombras).
    pub fn is_cheap(&self) -> bool {
        !self.kind.is_main()
    }
    /// Distância da câmera do view até um ponto.
    pub fn distance_to(&self, p: Vec3) -> f32 {
        (p - self.camera_pos).length()
    }
}

/// Parâmetros de câmera em CPU (entrada do cálculo de views).
#[derive(Clone, Copy, Debug)]
pub struct CameraParams {
    pub pos: Vec3,
    pub forward: Vec3,
    pub up: Vec3,
    pub fov_y: f32,
    pub aspect: f32,
}

impl CameraParams {
    pub fn view(&self) -> Mat4 {
        Mat4::look_to_rh(self.pos, self.forward, self.up)
    }
    pub fn proj(&self) -> Mat4 {
        Mat4::perspective_infinite_reverse_rh(self.fov_y, self.aspect, NEAR_PLANE)
    }
}

/// Matriz de reflexo no plano (n, d) (dot(n,p)+d = 0).
pub fn reflection_matrix(plane: Vec4) -> Mat4 {
    let n = plane.truncate();
    let d = plane.w;
    Mat4::from_cols(
        Vec4::new(1.0 - 2.0 * n.x * n.x, -2.0 * n.y * n.x, -2.0 * n.z * n.x, 0.0),
        Vec4::new(-2.0 * n.x * n.y, 1.0 - 2.0 * n.y * n.y, -2.0 * n.z * n.y, 0.0),
        Vec4::new(-2.0 * n.x * n.z, -2.0 * n.y * n.z, 1.0 - 2.0 * n.z * n.z, 0.0),
        Vec4::new(-2.0 * n.x * d, -2.0 * n.y * d, -2.0 * n.z * d, 1.0),
    )
}

/// diag(-1,1,1,1): espelha X no clip space e restaura o winding dos reflexos.
pub const MIRROR_X: Mat4 = Mat4::from_cols(
    Vec4::new(-1.0, 0.0, 0.0, 0.0),
    Vec4::new(0.0, 1.0, 0.0, 0.0),
    Vec4::new(0.0, 0.0, 1.0, 0.0),
    Vec4::new(0.0, 0.0, 0.0, 1.0),
);

/// Matrizes de uma view já calculadas (antes de virar ViewUniform).
#[derive(Clone, Copy, Debug)]
pub struct ViewMatrices {
    pub view: Mat4,
    pub proj: Mat4,
    pub camera_pos: Vec3,
    pub forward: Vec3,
    pub tan_half_fov: f32,
    pub clip_plane: Vec4,
    pub mirrored: bool,
    pub ortho: bool,
}

impl ViewMatrices {
    pub fn view_proj(&self) -> Mat4 {
        self.proj * self.view
    }

    pub fn to_uniform(
        &self,
        kind: ViewKind,
        size: (u32, u32),
        prev_view_proj: Mat4,
        lod_scale: f32,
    ) -> ViewUniform {
        let vp = self.view_proj();
        let mut flags = 0;
        if self.mirrored {
            flags |= VIEW_FLAG_REFLECTION;
        }
        if !kind.is_main() {
            flags |= VIEW_FLAG_CHEAP;
        }
        if self.ortho {
            flags |= VIEW_FLAG_ORTHO;
        } else {
            flags |= VIEW_FLAG_REVERSE_Z;
        }
        let (w, h) = (size.0.max(1) as f32, size.1.max(1) as f32);
        ViewUniform {
            view: self.view,
            proj: self.proj,
            view_proj: vp,
            inv_view_proj: vp.inverse(),
            prev_view_proj,
            inv_view: self.view.inverse(),
            inv_proj: self.proj.inverse(),
            camera_pos: self.camera_pos.extend(NEAR_PLANE),
            camera_dir: self.forward.extend(self.tan_half_fov),
            clip_plane: self.clip_plane,
            resolution: Vec4::new(w, h, 1.0 / w, 1.0 / h),
            jitter: Vec4::ZERO,
            near: NEAR_PLANE,
            view_kind: kind.code(),
            flags,
            index: kind.index(),
            lod_scale,
            mirror_x: if self.mirrored { -1.0 } else { 1.0 },
            _pad0: 0.0,
            _pad1: 0.0,
        }
    }
}

pub const NO_CLIP: Vec4 = Vec4::new(0.0, 0.0, 0.0, 1.0);

pub fn main_view(cam: &CameraParams) -> ViewMatrices {
    ViewMatrices {
        view: cam.view(),
        proj: cam.proj(),
        camera_pos: cam.pos,
        forward: cam.forward,
        tan_half_fov: (cam.fov_y * 0.5).tan(),
        clip_plane: NO_CLIP,
        mirrored: false,
        ortho: false,
    }
}

/// Câmera espelhada num plano (n, d). `clip_offset` desloca o plano de clip para trás (m).
pub fn planar_reflection_view(cam: &CameraParams, plane: Vec4, clip_offset: f32) -> ViewMatrices {
    let r = reflection_matrix(plane);
    let view = cam.view() * r;
    let proj = MIRROR_X * cam.proj();
    let pos = r.transform_point3(cam.pos);
    let fwd = r.transform_vector3(cam.forward);
    ViewMatrices {
        view,
        proj,
        camera_pos: pos,
        forward: fwd,
        tan_half_fov: (cam.fov_y * 0.5).tan(),
        clip_plane: Vec4::new(plane.x, plane.y, plane.z, plane.w + clip_offset),
        mirrored: true,
        ortho: false,
    }
}

/// Bases (direita, cima, frente) das faces do cubo na convenção Vulkan/WebGPU (sc, tc).
/// Elas são "canhotas"; por isso a view espelha o mundo em X (ver `cube_face_view`).
const CUBE_BASES: [(Vec3, Vec3, Vec3); 6] = [
    (Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(1.0, 0.0, 0.0)), // +X
    (Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(-1.0, 0.0, 0.0)), // -X
    (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, -1.0), Vec3::new(0.0, 1.0, 0.0)), // +Y
    (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 0.0, 1.0), Vec3::new(0.0, -1.0, 0.0)), // -Y
    (Vec3::new(1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, 1.0)),  // +Z
    (Vec3::new(-1.0, 0.0, 0.0), Vec3::new(0.0, 1.0, 0.0), Vec3::new(0.0, 0.0, -1.0)), // -Z
];

/// View de uma face do cubemap. O mundo é espelhado em X em volta do centro (M = diag(-1,1,1)),
/// o que torna a base da face uma rotação própria (winding preservado, cull Back vale).
/// Consequência: a textura guarda na direção d o que existe na direção real M·d, então TODA
/// amostragem de env_cube/sky_cube usa `cube_dir(r) = (-r.x, r.y, r.z)` (common.wgsl faz isso).
pub fn cube_face_view(center: Vec3, face: usize) -> ViewMatrices {
    let (r, u, f) = CUBE_BASES[face];
    // linhas: x = R, y = U, z = -F
    let basis = Mat4::from_cols(
        Vec4::new(r.x, u.x, -f.x, 0.0),
        Vec4::new(r.y, u.y, -f.y, 0.0),
        Vec4::new(r.z, u.z, -f.z, 0.0),
        Vec4::W,
    );
    let mirror = Mat4::from_scale(Vec3::new(-1.0, 1.0, 1.0));
    let view = basis * mirror * Mat4::from_translation(-center);
    let proj = Mat4::perspective_infinite_reverse_rh(std::f32::consts::FRAC_PI_2, 1.0, NEAR_PLANE);
    // forward real = M·F
    let fwd = Vec3::new(-f.x, f.y, f.z);
    ViewMatrices {
        view,
        proj,
        camera_pos: center,
        forward: fwd,
        tan_half_fov: 1.0,
        clip_plane: NO_CLIP,
        mirrored: false,
        ortho: false,
    }
}

/// Divisões das cascatas (esquema prático, lambda 0,8).
pub fn cascade_splits(count: usize, near: f32, far: f32) -> [f32; 4] {
    let lambda = 0.8;
    let mut out = [far; 4];
    for (i, o) in out.iter_mut().enumerate().take(count) {
        let p = (i + 1) as f32 / count as f32;
        let log = near * (far / near).powf(p);
        let lin = near + (far - near) * p;
        *o = lambda * log + (1.0 - lambda) * lin;
    }
    out
}

/// Cascata de sombra: esfera envolvente da fatia do frustum, ortográfica com Z normal
/// (near → 0, far → 1), centro alinhado à grade de texels para não tremer.
pub fn shadow_cascade_view(
    cam: &CameraParams,
    sun_dir: Vec3,
    split_near: f32,
    split_far: f32,
    resolution: u32,
) -> (ViewMatrices, f32) {
    let tan_y = (cam.fov_y * 0.5).tan();
    let tan_x = tan_y * cam.aspect;
    let right = cam.forward.cross(cam.up).normalize();
    let up = right.cross(cam.forward).normalize();
    let mut corners = [Vec3::ZERO; 8];
    let mut k = 0;
    for &d in &[split_near, split_far] {
        let c = cam.pos + cam.forward * d;
        for &sx in &[-1.0f32, 1.0] {
            for &sy in &[-1.0f32, 1.0] {
                corners[k] = c + right * (sx * tan_x * d) + up * (sy * tan_y * d);
                k += 1;
            }
        }
    }
    // esfera estável: centro na linha de visão
    let mid = (split_near + split_far) * 0.5;
    let mut center = cam.pos + cam.forward * mid;
    let mut radius: f32 = corners.iter().map(|c| (*c - center).length()).fold(0.0, f32::max);
    radius = (radius * 16.0).ceil() / 16.0;

    let light_up = if sun_dir.y.abs() > 0.99 { Vec3::Z } else { Vec3::Y };
    let light_rot = Mat4::look_to_rh(Vec3::ZERO, -sun_dir, light_up);
    let texel = 2.0 * radius / resolution as f32;
    let mut lc = light_rot.transform_point3(center);
    lc.x = (lc.x / texel).floor() * texel;
    lc.y = (lc.y / texel).floor() * texel;
    center = light_rot.inverse().transform_point3(lc);

    // casters atrás da fatia (montanhas, paredão) até 600 m na direção do sol
    let back = 600.0;
    let eye = center + sun_dir * (radius + back);
    let view = Mat4::look_to_rh(eye, -sun_dir, light_up);
    let proj = Mat4::orthographic_rh(-radius, radius, -radius, radius, 0.0, 2.0 * radius + back);
    (
        ViewMatrices {
            view,
            proj,
            camera_pos: eye,
            forward: -sun_dir,
            tan_half_fov: 0.0,
            clip_plane: NO_CLIP,
            mirrored: false,
            ortho: true,
        },
        texel,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_uniform_size() {
        assert_eq!(std::mem::size_of::<ViewUniform>(), 560);
        assert_eq!(std::mem::size_of::<ViewUniform>() % 16, 0);
        assert_eq!(std::mem::size_of::<Globals>() % 16, 0);
    }

    #[test]
    fn cube_face_maps_direction() {
        // face +X (0) deve renderizar a direção real (-1,0,0) no centro da imagem
        let v = cube_face_view(Vec3::ZERO, 0);
        let vp = v.view_proj();
        let p = vp * Vec4::new(-10.0, 0.0, 0.0, 1.0);
        assert!(p.w > 0.0);
        assert!((p.x / p.w).abs() < 1e-4 && (p.y / p.w).abs() < 1e-4);
        // e (-1, 0, 0.5) deve cair com x_ndc = -rz/|rx| na convenção do cubo para a direção M·r = (1,0,0.5)
        let p = vp * Vec4::new(-10.0, 0.0, 5.0, 1.0);
        assert!(((p.x / p.w) - (-0.5)).abs() < 1e-4, "x_ndc = {}", p.x / p.w);
        // +Y em cima
        let p = vp * Vec4::new(-10.0, 5.0, 0.0, 1.0);
        assert!(((p.y / p.w) - 0.5).abs() < 1e-4);
        // rotação própria (det > 0) => winding preservado
        assert!(v.view.determinant() > 0.0);
    }

    #[test]
    fn reflection_restores_winding() {
        let cam = CameraParams {
            pos: Vec3::new(0.0, 10.0, 0.0),
            forward: Vec3::new(0.0, -0.2, -1.0).normalize(),
            up: Vec3::Y,
            fov_y: 1.0,
            aspect: 1.5,
        };
        let r = planar_reflection_view(&cam, Vec4::new(0.0, 1.0, 0.0, 0.0), 0.0);
        let det = r.view_proj().determinant();
        let det_main = main_view(&cam).view_proj().determinant();
        assert_eq!(det.signum(), det_main.signum());
        assert!((r.camera_pos.y + 10.0).abs() < 1e-4);
    }
}
