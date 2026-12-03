//! Rochas na CPU: formas procedurais (icosfera recortada por planos + ruído), malhas por LOD e
//! posições determinísticas sobre o heightmap (margens, base do paredão, poço, rio, encostas).
//!
//! A icosfera é construída de forma que os vértices do nível `l` são prefixo do nível `l + 1`:
//! a forma (raio por direção) é avaliada uma vez no nível máximo e todos os LODs reaproveitam.

use std::collections::HashMap;

use glam::{Quat, Vec2, Vec3};

use crate::world::{self, World};

pub const VARIANTS: usize = 8;
pub const LODS: usize = 4;
pub const MAX_SUBDIV: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RockVertex {
    /// xyz posição (unidade da variante), w = oclusão de cavidade.
    pub pos: [f32; 4],
    pub nrm: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct RockInstance {
    /// xyz posição, w escala (m).
    pub pos_scale: [f32; 4],
    pub quat: [f32; 4],
    pub stretch: [f32; 3],
    /// bits 0-7 variante, 8-15 semente, 16-19 zona, 20-27 musgo.
    pub meta: u32,
}

// ---------------------------------------------------------------------------------------------
// Hash / ruído / RNG determinísticos

fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

fn hash3i(x: i32, y: i32, z: i32, seed: u32) -> f32 {
    let h = hash_u32(
        (x as u32).wrapping_mul(0x8da6_b343) ^ (y as u32).wrapping_mul(0xd816_3841) ^ (z as u32).wrapping_mul(0xcb1a_b31f) ^ seed,
    );
    h as f32 / u32::MAX as f32
}

/// Value noise 3D em [-1, 1].
fn vnoise3(p: Vec3, seed: u32) -> f32 {
    let i = p.floor();
    let f = p - i;
    let u = f * f * (Vec3::splat(3.0) - 2.0 * f);
    let (x, y, z) = (i.x as i32, i.y as i32, i.z as i32);
    let c = |dx: i32, dy: i32, dz: i32| hash3i(x + dx, y + dy, z + dz, seed);
    let x00 = c(0, 0, 0) + (c(1, 0, 0) - c(0, 0, 0)) * u.x;
    let x10 = c(0, 1, 0) + (c(1, 1, 0) - c(0, 1, 0)) * u.x;
    let x01 = c(0, 0, 1) + (c(1, 0, 1) - c(0, 0, 1)) * u.x;
    let x11 = c(0, 1, 1) + (c(1, 1, 1) - c(0, 1, 1)) * u.x;
    let y0 = x00 + (x10 - x00) * u.y;
    let y1 = x01 + (x11 - x01) * u.y;
    (y0 + (y1 - y0) * u.z) * 2.0 - 1.0
}

fn fbm3(p: Vec3, octaves: u32, seed: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut norm = 0.0;
    let mut q = p;
    for o in 0..octaves {
        sum += vnoise3(q, seed.wrapping_add(o * 1013)) * amp;
        norm += amp;
        amp *= 0.5;
        q = q * 2.03 + Vec3::new(1.7, 9.2, 3.1);
    }
    sum / norm.max(1e-6)
}

/// Mínimo suave (bordas chanfradas entre as faces de corte).
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        ((z ^ (z >> 31)) >> 32) as u32
    }
    pub fn f(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 / (1u32 << 24) as f32
    }
    pub fn range(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.f()
    }
    fn unit_vec(&mut self) -> Vec3 {
        let z = self.range(-1.0, 1.0);
        let a = self.range(0.0, std::f32::consts::TAU);
        let r = (1.0 - z * z).max(0.0).sqrt();
        Vec3::new(r * a.cos(), z, r * a.sin())
    }
}

// ---------------------------------------------------------------------------------------------
// Icosfera com prefixo estável

struct Ico {
    dirs: Vec<Vec3>,
    /// Faces por nível de subdivisão (0..=MAX_SUBDIV).
    levels: Vec<Vec<[u32; 3]>>,
}

fn verts_at(level: u32) -> usize {
    10 * 4usize.pow(level) + 2
}

fn icosphere(max_level: u32) -> Ico {
    let t = (1.0 + 5f32.sqrt()) * 0.5;
    let raw = [
        (-1.0, t, 0.0),
        (1.0, t, 0.0),
        (-1.0, -t, 0.0),
        (1.0, -t, 0.0),
        (0.0, -1.0, t),
        (0.0, 1.0, t),
        (0.0, -1.0, -t),
        (0.0, 1.0, -t),
        (t, 0.0, -1.0),
        (t, 0.0, 1.0),
        (-t, 0.0, -1.0),
        (-t, 0.0, 1.0),
    ];
    let mut dirs: Vec<Vec3> = raw.iter().map(|&(x, y, z)| Vec3::new(x, y, z).normalize()).collect();
    // CCW vistas de fora
    let f0: Vec<[u32; 3]> = vec![
        [0, 11, 5],
        [0, 5, 1],
        [0, 1, 7],
        [0, 7, 10],
        [0, 10, 11],
        [1, 5, 9],
        [5, 11, 4],
        [11, 10, 2],
        [10, 7, 6],
        [7, 1, 8],
        [3, 9, 4],
        [3, 4, 2],
        [3, 2, 6],
        [3, 6, 8],
        [3, 8, 9],
        [4, 9, 5],
        [2, 4, 11],
        [6, 2, 10],
        [8, 6, 7],
        [9, 8, 1],
    ];
    let mut levels = vec![f0];
    for _ in 0..max_level {
        let prev = levels.last().unwrap();
        let mut cache: HashMap<(u32, u32), u32> = HashMap::new();
        let mut next = Vec::with_capacity(prev.len() * 4);
        let mut mid = |a: u32, b: u32, dirs: &mut Vec<Vec3>| -> u32 {
            let k = if a < b { (a, b) } else { (b, a) };
            *cache.entry(k).or_insert_with(|| {
                dirs.push((dirs[a as usize] + dirs[b as usize]).normalize());
                (dirs.len() - 1) as u32
            })
        };
        for &[a, b, c] in prev {
            let ab = mid(a, b, &mut dirs);
            let bc = mid(b, c, &mut dirs);
            let ca = mid(c, a, &mut dirs);
            next.extend_from_slice(&[[a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]]);
        }
        levels.push(next);
    }
    Ico { dirs, levels }
}

// ---------------------------------------------------------------------------------------------
// Formas

struct Shape {
    planes: Vec<(Vec3, f32)>,
    stretch: Vec3,
    amp: f32,
    freq: f32,
    fine: f32,
    bevel: f32,
    crease: f32,
    seed: u32,
}

impl Shape {
    fn variant(v: usize) -> Self {
        let mut rng = Rng::new(0x5eed_0000 + v as u64 * 7919);
        // (stretch, nº de planos, faixa de distância dos planos, amplitude do ruído)
        let (stretch, nplanes, hmin, hmax, amp, fine, bevel) = match v {
            0 => (Vec3::new(1.0, 0.82, 0.95), 7, 0.66, 0.86, 0.10, 0.022, 0.05),   // matacão
            1 => (Vec3::new(1.30, 0.50, 1.05), 7, 0.58, 0.84, 0.07, 0.020, 0.035), // laje
            2 => (Vec3::new(1.0, 0.88, 0.92), 10, 0.54, 0.74, 0.05, 0.024, 0.03),  // bloco anguloso
            3 => (Vec3::new(0.78, 1.15, 0.82), 8, 0.58, 0.80, 0.08, 0.022, 0.04),  // alongada em pé
            4 => (Vec3::new(1.15, 0.58, 0.88), 2, 0.86, 0.96, 0.05, 0.006, 0.25),  // seixo de rio
            5 => (Vec3::new(1.0, 0.80, 1.0), 13, 0.50, 0.76, 0.06, 0.028, 0.025),  // lascada
            6 => (Vec3::new(1.42, 0.70, 0.76), 8, 0.60, 0.84, 0.08, 0.020, 0.04),  // comprida
            _ => (Vec3::new(1.05, 0.92, 1.0), 9, 0.56, 0.78, 0.09, 0.022, 0.035),  // pedregulho
        };
        let mut planes = Vec::new();
        for i in 0..nplanes {
            let mut n = rng.unit_vec();
            // planos de baixo ficam mais rasos (a rocha "assenta")
            if i == 0 {
                n = Vec3::new(n.x * 0.2, -1.0, n.z * 0.2).normalize();
            }
            planes.push((n, rng.range(hmin, hmax)));
        }
        Self { planes, stretch, amp, freq: rng.range(1.6, 2.6), fine, bevel, crease: if v == 4 { 0.0 } else { 0.05 }, seed: 1000 + v as u32 * 31 }
    }

    /// Raio na direção unitária `d` (antes do stretch).
    fn radius(&self, d: Vec3) -> f32 {
        let s = self.seed;
        let mut r = 1.0 + self.amp * fbm3(d * self.freq + Vec3::splat(s as f32 * 0.37), 4, s);
        for &(n, h) in &self.planes {
            let c = d.dot(n);
            if c > 1e-3 {
                r = smin(r, h / c, self.bevel);
            }
        }
        // fendas (ruído "ridged" invertido) e rugosidade fina (só aparece com subdivisão alta)
        let k = 1.0 - vnoise3(d * 3.2 + Vec3::splat(7.7), s ^ 0x5151).abs();
        r -= self.crease * k.powi(8);
        r += self.fine * fbm3(d * 9.0 + Vec3::splat(3.3), 3, s ^ 0xabc);
        r.max(0.2)
    }
}

/// Formas de todas as variantes avaliadas no nível máximo (independe de `rock_subdiv`).
pub struct RockShapes {
    ico: Ico,
    /// Posições por variante (len = verts_at(MAX_SUBDIV)).
    pos: Vec<Vec<Vec3>>,
    /// Raio envolvente por variante.
    pub radius: [f32; VARIANTS],
    /// Quanto a variante desce abaixo do centro (para enterrar no chão).
    pub bottom: [f32; VARIANTS],
}

impl RockShapes {
    pub fn new() -> Self {
        let ico = icosphere(MAX_SUBDIV);
        let mut pos = Vec::with_capacity(VARIANTS);
        let mut radius = [1.0; VARIANTS];
        let mut bottom = [1.0; VARIANTS];
        for v in 0..VARIANTS {
            let shape = Shape::variant(v);
            let p: Vec<Vec3> = ico.dirs.iter().map(|&d| d * shape.radius(d) * shape.stretch).collect();
            radius[v] = p.iter().map(|q| q.length()).fold(0.0, f32::max);
            bottom[v] = -p.iter().map(|q| q.y).fold(f32::MAX, f32::min);
            pos.push(p);
        }
        Self { ico, pos, radius, bottom }
    }
}

impl Default for RockShapes {
    fn default() -> Self {
        Self::new()
    }
}

pub struct RockMeshes {
    pub vertices: Vec<RockVertex>,
    pub indices: Vec<u32>,
    /// Primeiro registro do LOD L (variante 0); variante v começa em base + v * verts.
    pub lod_base: [u32; LODS],
    pub lod_verts: [u32; LODS],
    pub lod_first_index: [u32; LODS],
    pub lod_index_count: [u32; LODS],
}

/// Malhas dos 4 LODs (subdivisão s, s-1, s-2, s-3, mínimo 0) de todas as variantes.
pub fn build_meshes(shapes: &RockShapes, subdiv: u32) -> RockMeshes {
    let s = subdiv.min(MAX_SUBDIV);
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    let mut lod_base = [0; LODS];
    let mut lod_verts = [0; LODS];
    let mut lod_first_index = [0; LODS];
    let mut lod_index_count = [0; LODS];
    for lod in 0..LODS {
        let level = s.saturating_sub(lod as u32);
        let nv = verts_at(level);
        let faces = &shapes.ico.levels[level as usize];
        lod_base[lod] = vertices.len() as u32;
        lod_verts[lod] = nv as u32;
        lod_first_index[lod] = indices.len() as u32;
        lod_index_count[lod] = faces.len() as u32 * 3;
        for f in faces {
            indices.extend_from_slice(f);
        }
        for v in 0..VARIANTS {
            let p = &shapes.pos[v][..nv];
            let mut nrm = vec![Vec3::ZERO; nv];
            let mut nsum = vec![Vec3::ZERO; nv];
            let mut ncount = vec![0.0f32; nv];
            let mut edge = vec![0.0f32; nv];
            for &[a, b, c] in faces {
                let (a, b, c) = (a as usize, b as usize, c as usize);
                let fnrm = (p[b] - p[a]).cross(p[c] - p[a]);
                nrm[a] += fnrm;
                nrm[b] += fnrm;
                nrm[c] += fnrm;
                for (i, j, k) in [(a, b, c), (b, c, a), (c, a, b)] {
                    nsum[i] += p[j] + p[k];
                    ncount[i] += 2.0;
                    edge[i] += (p[j] - p[i]).length() + (p[k] - p[i]).length();
                }
            }
            for i in 0..nv {
                let n = nrm[i].normalize_or(p[i].normalize());
                let avg = nsum[i] / ncount[i].max(1.0);
                let el = (edge[i] / ncount[i].max(1.0)).max(1e-4);
                // cavidade: vizinhos "acima" do vértice ao longo da normal = côncavo = escuro
                let conc = (avg - p[i]).dot(n) / el;
                let ao = (1.0 - conc * 2.2).clamp(0.35, 1.0);
                vertices.push(RockVertex { pos: [p[i].x, p[i].y, p[i].z, ao], nrm: [n.x, n.y, n.z, 0.0] });
            }
        }
    }
    RockMeshes { vertices, indices, lod_base, lod_verts, lod_first_index, lod_index_count }
}

// ---------------------------------------------------------------------------------------------
// Posicionamento

#[derive(Clone, Copy, PartialEq, Eq)]
enum Zone {
    Pool = 0,
    Cliff = 1,
    Margin = 2,
    River = 3,
    Scatter = 4,
}

struct Avoid {
    circles: Vec<(Vec2, f32)>,
    /// Células de 4 m por onde o voo cinemático passa baixo (sem rochas no caminho da câmera).
    cine_cells: std::collections::HashSet<(i32, i32)>,
}

const CINE_CELL: f32 = 4.0;

impl Avoid {
    fn blocked(&self, p: Vec2, r: f32) -> bool {
        // linha de queda da cachoeira (lâmina d'água)
        if p.x.abs() < 14.0 + r && p.y > -180.0 && p.y < -150.0 {
            return true;
        }
        if !self.cine_cells.is_empty() {
            let lo = ((p - Vec2::splat(r)) / CINE_CELL).floor();
            let hi = ((p + Vec2::splat(r)) / CINE_CELL).floor();
            for cz in lo.y as i32..=hi.y as i32 {
                for cx in lo.x as i32..=hi.x as i32 {
                    if self.cine_cells.contains(&(cx, cz)) {
                        return true;
                    }
                }
            }
        }
        self.circles.iter().any(|(c, cr)| (p - *c).length() < cr + r)
    }
}

/// Gera até `max` rochas ordenadas por importância (as primeiras N formam um bom subconjunto,
/// então `rocks_count` só escolhe quantas desenhar).
pub fn place_rocks(world: &World, shapes: &RockShapes, max: usize) -> Vec<RockInstance> {
    let mut circles = vec![
        (world::MIRROR_BASE_XZ, 12.0),
        (world::SPHERES_CENTER_XZ, 13.0),
        (world::SPHERES_CENTER_XZ + Vec2::new(7.5, -4.0), 6.0),
        (world::SPHERES_CENTER_XZ + Vec2::new(3.0, 6.0), 6.0),
    ];
    for s in crate::camera::shots(world) {
        circles.push((Vec2::new(s.pos.x, s.pos.z), 5.0));
    }
    // corredor de ~5 m de cada lado dos trechos baixos do voo cinemático
    let mut cine_cells = std::collections::HashSet::new();
    for c in crate::camera::cinematic_low_points(world) {
        let lo = ((c - Vec2::splat(5.0)) / CINE_CELL).floor();
        let hi = ((c + Vec2::splat(5.0)) / CINE_CELL).floor();
        for cz in lo.y as i32..=hi.y as i32 {
            for cx in lo.x as i32..=hi.x as i32 {
                cine_cells.insert((cx, cz));
            }
        }
    }
    let avoid = Avoid { circles, cine_cells };
    let mut rng = Rng::new(0xC0FFEE);
    let mut out: Vec<(f32, RockInstance)> = Vec::with_capacity(max);
    let zones = [(Zone::Pool, 0.07), (Zone::Cliff, 0.22), (Zone::Margin, 0.25), (Zone::River, 0.08), (Zone::Scatter, 0.38)];
    for (zone, frac) in zones {
        let target = (max as f32 * frac) as usize;
        let mut made = 0;
        let mut tries = 0;
        while made < target && tries < target * 80 {
            tries += 1;
            if let Some((xz, scale, importance)) = sample_zone(zone, world, &mut rng) {
                let variant = if zone == Zone::Margin && rng.f() < 0.3 { 4 } else { (rng.next_u32() % VARIANTS as u32) as usize };
                let r = scale * shapes.radius[variant];
                if avoid.blocked(xz, r * 0.8) {
                    continue;
                }
                // o chão pode subir de um lado (rocha encostada/enterrada no paredão), mas não
                // pode cair muito sob a pegada (rocha flutuando na borda de um degrau)
                let h = world.height_at(xz.x, xz.y);
                let ring = r * 0.85 + 0.3;
                let mut lo = h;
                for k in 0..6 {
                    let a = k as f32 * std::f32::consts::TAU / 6.0;
                    lo = lo.min(world.height_at(xz.x + a.cos() * ring, xz.y + a.sin() * ring));
                }
                if h - lo > 1.2 * r + 0.5 {
                    continue;
                }
                let base_y = h.min(lo + 0.25 * r);
                let inst = make_instance(world, shapes, &mut rng, zone, xz, base_y, scale, variant);
                let boost = if scale > 1.6 { 2.0 } else { 1.0 };
                let key = rng.f().max(1e-6) / (importance * boost);
                out.push((key, inst));
                made += 1;
            }
        }
    }
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.truncate(max);
    out.into_iter().map(|(_, i)| i).collect()
}

/// Sorteia um ponto da zona; None = rejeitado. Retorna (xz, escala, importância).
fn sample_zone(zone: Zone, world: &World, rng: &mut Rng) -> Option<(Vec2, f32, f32)> {
    match zone {
        Zone::Pool => {
            let a = rng.range(0.0, std::f32::consts::TAU);
            let r = 50.0 * rng.f().sqrt();
            let p = Vec2::new(a.cos() * r * 1.15, -150.0 + a.sin() * r * 0.7);
            let h = world.height_at(p.x, p.y);
            if !(-9.0..=12.0).contains(&h) {
                return None;
            }
            let u = rng.f();
            Some((p, 0.4 + 2.8 * u.powf(2.2), 6.0))
        }
        Zone::Cliff => {
            let p = Vec2::new(rng.range(-160.0, 160.0), rng.range(-215.0, -95.0));
            let h = world.height_at(p.x, p.y);
            if !(-4.0..=12.0).contains(&h) {
                return None;
            }
            let n = world.normal_at(p.x, p.y);
            if n.y < 0.6 {
                return None;
            }
            let north = world.height_at(p.x, p.y - 7.0).max(world.height_at(p.x, p.y - 14.0));
            if north - h < 5.0 {
                return None;
            }
            // mais denso colado ao paredão
            let close = smoothstep(5.0, 35.0, north - h);
            if rng.f() > 0.35 + 0.65 * close {
                return None;
            }
            let u = rng.f();
            // colados ao paredão: matacões maiores (cobrem a emenda terreno/parede)
            Some((p, 0.25 + 3.4 * u.powi(3) + close * 2.0 * u * u, 4.0))
        }
        Zone::Margin => {
            let p = Vec2::new(rng.range(-250.0, 250.0), rng.range(-190.0, 175.0));
            let h = world.height_at(p.x, p.y);
            if !(-1.2..=3.4).contains(&h) {
                return None;
            }
            // mais denso bem na linha d'água
            if rng.f() > 1.0 - ((h - 0.5).abs() / 2.9).min(1.0) * 0.85 {
                return None;
            }
            let u = rng.f();
            let scale = if rng.f() < 0.04 { rng.range(0.7, 1.9) } else { 0.05 + 0.5 * u.powf(3.5) };
            Some((p, scale, 3.0))
        }
        Zone::River => {
            let p = Vec2::new(rng.range(-95.0, 95.0), rng.range(-470.0, -180.0));
            let h = world.height_at(p.x, p.y);
            if !((world::RIVER_BED - 1.5)..=(world::RIVER_BED + 3.8)).contains(&h) {
                return None;
            }
            let lo = world.height_at(p.x - 9.0, p.y).min(world.height_at(p.x + 9.0, p.y));
            if lo > world::RIVER_BED + 0.8 {
                return None;
            }
            let u = rng.f();
            Some((p, 0.15 + 1.2 * u.powf(2.5), 2.0))
        }
        Zone::Scatter => {
            let a = rng.range(0.0, std::f32::consts::TAU);
            let r = 820.0 * rng.f().sqrt();
            let p = Vec2::new(a.cos() * r, -80.0 + a.sin() * r);
            if p.x.abs() > 1015.0 || p.y.abs() > 1015.0 {
                return None;
            }
            let h = world.height_at(p.x, p.y);
            if h < 0.8 {
                return None;
            }
            let slope = 1.0 - world.normal_at(p.x, p.y).y;
            if slope > 0.72 {
                return None;
            }
            if rng.f() > 0.12 + 0.88 * smoothstep(0.10, 0.45, slope) {
                return None;
            }
            let u = rng.f();
            let imp = if r < 350.0 { 2.5 } else { 1.0 };
            Some((p, (0.2 + 1.9 * u.powi(3)) * (1.0 + (h / 160.0).clamp(0.0, 1.2)), imp))
        }
    }
}

fn make_instance(world: &World, shapes: &RockShapes, rng: &mut Rng, zone: Zone, xz: Vec2, h: f32, scale: f32, variant: usize) -> RockInstance {
    let n = world.normal_at(xz.x, xz.y);
    let tilt = Vec3::new(rng.range(-1.0, 1.0), 0.0, rng.range(-1.0, 1.0)) * 0.22;
    let up = (Vec3::Y.lerp(n, 0.65) + tilt).normalize();
    let yaw = rng.range(0.0, std::f32::consts::TAU);
    let q = Quat::from_rotation_arc(Vec3::Y, up) * Quat::from_rotation_y(yaw);
    let flat = if zone == Zone::Margin { 0.7 } else { 1.0 };
    let stretch = Vec3::new(rng.range(0.82, 1.2), rng.range(0.75, 1.1) * flat, rng.range(0.82, 1.2));
    let sink_k = if zone == Zone::Margin { rng.range(0.35, 0.6) } else { rng.range(0.22, 0.45) };
    let sink = sink_k * shapes.bottom[variant] * stretch.y * scale;
    let pos = Vec3::new(xz.x, h - sink, xz.y);
    let moss_base = match zone {
        Zone::Pool => 0.05,
        Zone::Margin => 0.15,
        Zone::Cliff => 0.45,
        Zone::River => 0.4,
        Zone::Scatter => 0.75,
    };
    let moss = (moss_base * rng.range(0.3, 1.3)).clamp(0.0, 1.0);
    let seed = rng.next_u32() & 0xff;
    let meta = variant as u32 | (seed << 8) | ((zone as u32) << 16) | (((moss * 255.0) as u32) << 20);
    RockInstance { pos_scale: [pos.x, pos.y, pos.z, scale], quat: q.to_array(), stretch: stretch.to_array(), meta }
}
