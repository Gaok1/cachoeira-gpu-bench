//! Constantes do mundo (metros, Y para cima, mão direita) e consulta de altura na CPU.
//! Espelhadas em `shaders/common.wgsl` (mantenha os dois em sincronia).

use glam::{Vec2, Vec3};

pub const TERRAIN_SIZE: f32 = 2048.0;
pub const TERRAIN_HALF: f32 = 1024.0;
/// Resolução do heightmap (texels por lado, 1 m/texel).
pub const HEIGHTMAP_RES: u32 = 2048;

pub const WATER_LEVEL: f32 = 0.0;

// Lago: bacia elíptica
pub const LAKE_CENTER: Vec2 = Vec2::new(0.0, -20.0);
pub const LAKE_RADII: Vec2 = Vec2::new(170.0, 140.0);
pub const LAKE_DEPTH: f32 = 14.0;

// Paredão / platô / rio
pub const CLIFF_Z: f32 = -175.0;
pub const CLIFF_HALF_WIDTH: f32 = 90.0;
pub const PLATEAU_HEIGHT: f32 = 55.0;
pub const RIVER_WIDTH: f32 = 28.0;
pub const RIVER_BED: f32 = 50.0;
pub const RIVER_END_Z: f32 = -450.0;

// Cachoeira
pub const LIP_CENTER: Vec3 = Vec3::new(0.0, 52.0, -176.0);
pub const LIP_HALF_WIDTH: f32 = 13.0;
pub const FALL_SPEED0: f32 = 4.0;
pub const FALL_IMPACT: Vec3 = Vec3::new(0.0, 0.0, -160.0);
pub const GRAVITY: f32 = 9.81;

// Espelho monólito
pub const MIRROR_BASE_XZ: Vec2 = Vec2::new(95.0, -20.0);
pub const MIRROR_WIDTH: f32 = 10.0;
pub const MIRROR_HEIGHT: f32 = 16.0;
pub const MIRROR_THICKNESS: f32 = 0.8;
pub const MIRROR_PLINTH: f32 = 1.2;
pub const MIRROR_FLAT_RADIUS: f32 = 14.0;
/// Normal da face espelhada (antes de normalizar): vira para oeste.
pub const MIRROR_NORMAL_RAW: Vec3 = Vec3::new(-0.995, 0.0, 0.1);

// Esferas cromadas
pub const SPHERES_CENTER_XZ: Vec2 = Vec2::new(-70.0, 35.0);
pub const SPHERE_RADII: [f32; 3] = [4.5, 2.6, 1.6];
pub const SPHERES_FLAT_RADIUS: f32 = 16.0;
pub const CUBEMAP_HEIGHT_OFFSET: f32 = 5.0;

// Câmera
pub const NEAR_PLANE: f32 = 0.1;

// Sol padrão
pub const SUN_DEFAULT_ELEVATION_DEG: f32 = 22.0;
pub const SUN_DEFAULT_AZIMUTH_DEG: f32 = 225.0; // bússola: 0 = norte (-z), 90 = leste (+x); 225 = sudoeste

/// Converte azimute de bússola + elevação em direção PARA o sol.
pub fn sun_direction(azimuth_deg: f32, elevation_deg: f32) -> Vec3 {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.to_radians();
    Vec3::new(az.sin() * el.cos(), el.sin(), -az.cos() * el.cos()).normalize()
}

/// Quadro do espelho no mundo (calculado a partir da altura do terreno).
#[derive(Clone, Copy, Debug)]
pub struct MirrorFrame {
    /// Altura do chão (achatado) sob o monólito.
    pub ground_y: f32,
    /// Centro da laje (volume) do monólito.
    pub slab_center: Vec3,
    /// Centro da face espelhada (no plano do espelho).
    pub face_center: Vec3,
    /// Normal da face espelhada.
    pub normal: Vec3,
    /// Eixo horizontal da face (direita de quem olha o espelho de frente).
    pub right: Vec3,
    pub up: Vec3,
    pub width: f32,
    pub height: f32,
    pub thickness: f32,
    pub plinth: f32,
}

impl MirrorFrame {
    /// Plano (n, d) com dot(n, p) + d = 0 sobre a face.
    pub fn plane(&self) -> glam::Vec4 {
        self.normal.extend(-self.normal.dot(self.face_center))
    }
    /// Os 4 cantos da face espelhada.
    pub fn corners(&self) -> [Vec3; 4] {
        let hw = self.right * (self.width * 0.5);
        let hh = self.up * (self.height * 0.5);
        [
            self.face_center - hw - hh,
            self.face_center + hw - hh,
            self.face_center + hw + hh,
            self.face_center - hw + hh,
        ]
    }
}

/// Mundo na CPU: heightmap lido de volta da GPU e consultas.
pub struct World {
    heights: Vec<f32>,
    res: u32,
    /// Incrementa a cada novo heightmap (para quem cacheia posições).
    pub generation: u64,
}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    pub fn new() -> Self {
        Self { heights: Vec::new(), res: 0, generation: 0 }
    }

    pub fn has_heightmap(&self) -> bool {
        !self.heights.is_empty()
    }

    pub fn heightmap_res(&self) -> u32 {
        self.res
    }

    pub fn heights(&self) -> &[f32] {
        &self.heights
    }

    /// Instala o heightmap (row-major, linha = z, coluna = x). Chamado pelo terrain.
    pub fn set_heightmap(&mut self, res: u32, data: Vec<f32>) {
        assert_eq!(data.len(), (res * res) as usize);
        self.heights = data;
        self.res = res;
        self.generation += 1;
    }

    /// Altura do terreno em (x, z), bilinear. Centro do texel (i, j) em x = -1024 + i + 0.5.
    pub fn height_at(&self, x: f32, z: f32) -> f32 {
        if self.heights.is_empty() {
            return 0.0;
        }
        let res = self.res as f32;
        let texel = TERRAIN_SIZE / res;
        let fx = ((x + TERRAIN_HALF) / texel - 0.5).clamp(0.0, res - 1.0);
        let fz = ((z + TERRAIN_HALF) / texel - 0.5).clamp(0.0, res - 1.0);
        let x0 = fx.floor() as u32;
        let z0 = fz.floor() as u32;
        let x1 = (x0 + 1).min(self.res - 1);
        let z1 = (z0 + 1).min(self.res - 1);
        let tx = fx - x0 as f32;
        let tz = fz - z0 as f32;
        let h = |i: u32, j: u32| self.heights[(j * self.res + i) as usize];
        let a = h(x0, z0) + (h(x1, z0) - h(x0, z0)) * tx;
        let b = h(x0, z1) + (h(x1, z1) - h(x0, z1)) * tx;
        a + (b - a) * tz
    }

    /// Altura do chão ou da água, o que for maior.
    pub fn ground_or_water(&self, x: f32, z: f32) -> f32 {
        self.height_at(x, z).max(WATER_LEVEL)
    }

    /// Normal do terreno por diferenças centrais.
    pub fn normal_at(&self, x: f32, z: f32) -> Vec3 {
        let e = 1.0;
        let hl = self.height_at(x - e, z);
        let hr = self.height_at(x + e, z);
        let hd = self.height_at(x, z - e);
        let hu = self.height_at(x, z + e);
        Vec3::new(hl - hr, 2.0 * e, hd - hu).normalize()
    }

    pub fn mirror(&self) -> MirrorFrame {
        let ground_y = self.height_at(MIRROR_BASE_XZ.x, MIRROR_BASE_XZ.y);
        let normal = MIRROR_NORMAL_RAW.normalize();
        let up = Vec3::Y;
        let right = (-normal).cross(up).normalize();
        let slab_center = Vec3::new(
            MIRROR_BASE_XZ.x,
            ground_y + MIRROR_PLINTH + MIRROR_HEIGHT * 0.5,
            MIRROR_BASE_XZ.y,
        );
        let face_center = slab_center + normal * (MIRROR_THICKNESS * 0.5);
        MirrorFrame {
            ground_y,
            slab_center,
            face_center,
            normal,
            right,
            up,
            width: MIRROR_WIDTH,
            height: MIRROR_HEIGHT,
            thickness: MIRROR_THICKNESS,
            plinth: MIRROR_PLINTH,
        }
    }

    /// Chão sob o grupo de esferas.
    pub fn spheres_ground(&self) -> f32 {
        self.ground_or_water(SPHERES_CENTER_XZ.x, SPHERES_CENTER_XZ.y)
    }

    /// Centros das 3 esferas principais (a menor flutua e oscila).
    pub fn sphere_centers(&self, time: f32) -> [Vec3; 3] {
        let g = self.spheres_ground();
        let c = SPHERES_CENTER_XZ;
        let r = SPHERE_RADII;
        [
            Vec3::new(c.x, g + r[0], c.y),
            Vec3::new(c.x + 7.5, g + r[1], c.y - 4.0),
            Vec3::new(c.x + 3.0, g + r[0] * 2.0 + 2.5 + (time * 0.6).sin() * 0.8, c.y + 6.0),
        ]
    }

    /// Centro do cubemap dinâmico.
    pub fn cubemap_center(&self) -> Vec3 {
        Vec3::new(
            SPHERES_CENTER_XZ.x,
            self.spheres_ground() + CUBEMAP_HEIGHT_OFFSET,
            SPHERES_CENTER_XZ.y,
        )
    }

    /// Trajetória balística da água a partir do lip (x local em [-1,1] ao longo do lip).
    pub fn fall_point(&self, t: f32, lateral: f32) -> Vec3 {
        Vec3::new(
            LIP_CENTER.x + lateral * LIP_HALF_WIDTH,
            LIP_CENTER.y - 0.5 * GRAVITY * t * t,
            LIP_CENTER.z + FALL_SPEED0 * t,
        )
    }
}
