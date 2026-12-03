//! Câmera livre / órbita / cinemática (spline Catmull-Rom) e os shots nomeados.

use glam::{Vec2, Vec3};

use crate::settings::CameraMode;
use crate::view::CameraParams;
use crate::world::World;

pub const SHOT_NAMES: [&str; 7] = ["overview", "waterfall", "lake", "mirror", "spheres", "grass", "canyon"];

#[derive(Clone, Copy, Debug)]
pub struct Shot {
    pub name: &'static str,
    pub pos: Vec3,
    pub target: Vec3,
    pub fov_deg: f32,
}

/// Shots definidos pelo layout do mundo (usa a altura do terreno lida na CPU).
pub fn shots(world: &World) -> Vec<Shot> {
    let g = |x: f32, z: f32| world.ground_or_water(x, z);
    let mirror = world.mirror();
    let sph = world.sphere_centers(0.0);
    vec![
        Shot {
            name: "overview",
            pos: Vec3::new(40.0, (g(40.0, 330.0) + 95.0).max(110.0), 330.0),
            target: Vec3::new(0.0, 22.0, -120.0),
            fov_deg: 55.0,
        },
        Shot {
            name: "waterfall",
            pos: Vec3::new(22.0, 4.0, -112.0),
            target: Vec3::new(0.0, 34.0, -176.0),
            fov_deg: 62.0,
        },
        Shot {
            name: "lake",
            pos: Vec3::new(-25.0, 1.6, 85.0),
            target: Vec3::new(0.0, 20.0, -175.0),
            fov_deg: 55.0,
        },
        Shot {
            name: "mirror",
            pos: Vec3::new(81.5, g(81.5, 16.0) + 3.5, 16.0),
            target: mirror.face_center + Vec3::new(0.0, -2.5, 0.0),
            fov_deg: 50.0,
        },
        Shot {
            name: "spheres",
            pos: Vec3::new(-50.0, g(-50.0, 28.0) + 4.0, 28.0),
            target: (sph[0] + sph[1]) * 0.5 + Vec3::new(0.0, 0.5, 0.0),
            fov_deg: 55.0,
        },
        Shot {
            name: "grass",
            pos: Vec3::new(-115.0, g(-115.0, 140.0) + 1.7, 140.0),
            target: Vec3::new(-20.0, g(-20.0, 60.0) + 10.0, -60.0),
            fov_deg: 60.0,
        },
        Shot {
            name: "canyon",
            pos: Vec3::new(25.0, g(25.0, -340.0) + 45.0, -340.0),
            target: Vec3::new(0.0, 45.0, -170.0),
            fov_deg: 60.0,
        },
    ]
}

pub fn shot_by_name(world: &World, name: &str) -> Option<Shot> {
    shots(world).into_iter().find(|s| s.name == name)
}

/// Entrada de controle por frame (janela).
#[derive(Clone, Copy, Debug, Default)]
pub struct CameraInput {
    pub forward: f32,
    pub right: f32,
    pub up: f32,
    pub boost: bool,
    /// Delta do mouse (px) enquanto o botão direito está pressionado.
    pub look: Vec2,
    pub orbit_zoom: f32,
}

#[derive(Clone, Debug)]
pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub fov_deg: f32,
    pub mode: CameraMode,
    pub orbit_target: Vec3,
    pub orbit_radius: f32,
    pub orbit_angle: f32,
    pub orbit_height: f32,
    /// Tempo próprio da trajetória cinemática (s).
    pub cine_time: f32,
    path: CinePath,
}

impl Default for Camera {
    fn default() -> Self {
        Self {
            pos: Vec3::new(0.0, 60.0, 300.0),
            yaw: 0.0,
            pitch: -0.1,
            fov_deg: 55.0,
            mode: CameraMode::Livre,
            orbit_target: Vec3::new(0.0, 20.0, -60.0),
            orbit_radius: 320.0,
            orbit_angle: 0.0,
            orbit_height: 90.0,
            cine_time: 0.0,
            path: CinePath::default(),
        }
    }
}

impl Camera {
    pub fn forward(&self) -> Vec3 {
        Vec3::new(
            self.yaw.sin() * self.pitch.cos(),
            self.pitch.sin(),
            -self.yaw.cos() * self.pitch.cos(),
        )
    }

    pub fn look_at(&mut self, pos: Vec3, target: Vec3) {
        self.pos = pos;
        let d = (target - pos).normalize_or(Vec3::NEG_Z);
        self.pitch = d.y.clamp(-1.0, 1.0).asin();
        self.yaw = d.x.atan2(-d.z);
    }

    pub fn apply_shot(&mut self, shot: &Shot) {
        self.mode = CameraMode::Livre;
        self.look_at(shot.pos, shot.target);
        self.fov_deg = shot.fov_deg;
    }

    pub fn params(&self, aspect: f32) -> CameraParams {
        CameraParams {
            pos: self.pos,
            forward: self.forward(),
            up: Vec3::Y,
            fov_y: self.fov_deg.to_radians(),
            aspect,
        }
    }

    /// Monta (uma vez) a trajetória da câmera cinemática a partir do mundo.
    pub fn build_path(&mut self, world: &World) {
        self.path = CinePath::build(world);
        let (c, p) = self.path.min_clear;
        log::info!(
            "câmera cinemática: {} pontos, volta de {:.0} s, folga mínima {:.1} m em ({:.0}, {:.0}, {:.0})",
            self.path.pos.len(),
            self.path.total,
            c,
            p.x,
            p.y,
            p.z
        );
    }

    /// Duração de uma volta da trajetória cinemática (s).
    pub fn cinematic_length(&self) -> f32 {
        self.path.total
    }

    /// Ponto da trajetória cinemática no tempo t (determinístico, em laço).
    pub fn cinematic_at(&self, t: f32) -> Option<(Vec3, Vec3)> {
        self.path.at(t)
    }

    /// Atualiza conforme o modo. `anim_dt` anda a cinemática; `real_dt` move a câmera livre.
    pub fn update(&mut self, real_dt: f32, anim_dt: f32, input: &CameraInput, speed: f32, world: &World) {
        match self.mode {
            CameraMode::Livre => {
                let sens = 0.0025;
                self.yaw += input.look.x * sens;
                self.pitch = (self.pitch - input.look.y * sens).clamp(-1.55, 1.55);
                let f = self.forward();
                let r = f.cross(Vec3::Y).normalize_or(Vec3::X);
                let mut v = f * input.forward + r * input.right + Vec3::Y * input.up;
                if v.length_squared() > 0.0 {
                    v = v.normalize();
                }
                let s = if input.boost { speed * 4.0 } else { speed };
                self.pos += v * s * real_dt;
            }
            CameraMode::Orbita => {
                self.orbit_angle += anim_dt * 0.06 + input.look.x * 0.003;
                self.orbit_height = (self.orbit_height - input.look.y * 0.3).clamp(5.0, 400.0);
                self.orbit_radius = (self.orbit_radius * (1.0 - input.orbit_zoom * 0.1)).clamp(20.0, 900.0);
                let p = self.orbit_target
                    + Vec3::new(
                        self.orbit_angle.sin() * self.orbit_radius,
                        self.orbit_height,
                        self.orbit_angle.cos() * self.orbit_radius,
                    );
                let target = self.orbit_target;
                self.look_at(p, target);
            }
            CameraMode::Cinematica => {
                self.cine_time += anim_dt;
                self.set_cinematic(self.cine_time);
            }
        }
        // não entra no chão
        let floor = world.ground_or_water(self.pos.x, self.pos.z) + 0.6;
        if self.pos.y < floor {
            self.pos.y = floor;
        }
    }

    /// Posiciona a câmera num instante da trajetória cinemática.
    pub fn set_cinematic(&mut self, t: f32) {
        if let Some((p, target)) = self.cinematic_at(t) {
            self.look_at(p, target);
        }
    }
}

/// Altura de um ponto-chave: absoluta ou relativa ao chão/água.
#[derive(Clone, Copy)]
enum H {
    Abs(f32),
    Ground(f32),
}

/// Ponto-chave do voo: posição, alvo do olhar e velocidade (m/s) ao passar por ele.
struct Key {
    x: f32,
    z: f32,
    h: H,
    target: Vec3,
    speed: f32,
}

/// Amostras por segmento da tabela de tempo (parametrização por comprimento de arco).
const CINE_SAMPLES: usize = 48;
/// Folga mínima sobre o chão/água (m): o voo sobe suavemente onde o terreno sobe entre as chaves.
const CINE_FLOOR: f32 = 1.8;
/// Raio (m, ao longo do caminho) do filtro que suaviza esse piso.
const CINE_FLOOR_RADIUS: f32 = 14.0;

#[derive(Clone, Debug, Default)]
struct CinePath {
    pos: Vec<Vec3>,
    target: Vec<Vec3>,
    /// Tempo acumulado no início de cada amostra (len = segmentos·CINE_SAMPLES + 1).
    times: Vec<f32>,
    /// Piso suavizado por amostra (y mínimo da câmera).
    floor: Vec<f32>,
    total: f32,
    /// Menor folga sobre o chão/água ao longo do voo e onde ocorre.
    min_clear: (f32, Vec3),
}

/// Máximo suave (≥ max(a, b)), para o piso não criar quina na altura.
fn smax(a: f32, b: f32, k: f32) -> f32 {
    0.5 * (a + b + ((a - b) * (a - b) + k * k).sqrt())
}

impl CinePath {
    /// Voo em laço tipo benchmark: chega alto pelo sul, rasa a grama, contorna as esferas, cruza o
    /// lago rente à água até a base da cachoeira, sobe pelo paredão, sobrevoa o rio/cânion, volta
    /// pelo lip, desce até o espelho e sobe de novo para o sul.
    fn build(world: &World) -> Self {
        let m = world.mirror();
        let sph = world.cubemap_center();
        let falls = |y: f32| Vec3::new(0.0, y, -174.0);
        let k = |x: f32, z: f32, h: H, target: Vec3, speed: f32| Key { x, z, h, target, speed };
        let keys = [
            k(0.0, 400.0, H::Abs(125.0), falls(25.0), 38.0),
            k(-70.0, 235.0, H::Abs(52.0), Vec3::new(-62.0, 6.0, 40.0), 30.0),
            k(-122.0, 150.0, H::Ground(3.0), Vec3::new(-78.0, sph.y - 1.0, 40.0), 13.0),
            k(-106.0, 78.0, H::Ground(3.5), sph + Vec3::new(0.0, -1.5, 0.0), 10.0),
            k(-82.0, 64.0, H::Ground(4.5), sph + Vec3::new(2.0, -2.0, -2.0), 8.0),
            k(-46.0, 60.0, H::Ground(4.0), sph + Vec3::new(0.0, -1.5, 0.0), 9.0),
            k(-22.0, 12.0, H::Abs(2.6), falls(24.0), 13.0),
            k(-6.0, -68.0, H::Abs(2.3), falls(28.0), 14.0),
            k(22.0, -126.0, H::Abs(5.0), falls(36.0), 9.0),
            k(62.0, -126.0, H::Abs(22.0), falls(36.0), 11.0),
            k(58.0, -150.0, H::Abs(62.0), Vec3::new(0.0, 42.0, -176.0), 11.0),
            k(40.0, -215.0, H::Abs(86.0), Vec3::new(0.0, 58.0, -320.0), 16.0),
            k(6.0, -330.0, H::Abs(84.0), Vec3::new(0.0, 66.0, -500.0), 20.0),
            k(-52.0, -335.0, H::Abs(96.0), Vec3::new(0.0, 40.0, -185.0), 22.0),
            k(-26.0, -215.0, H::Abs(76.0), Vec3::new(40.0, 0.0, -60.0), 20.0),
            k(20.0, -110.0, H::Abs(30.0), m.face_center, 16.0),
            k(48.0, -52.0, H::Abs(6.0), m.face_center, 9.0),
            k(80.0, 20.0, H::Ground(4.0), m.face_center + Vec3::new(0.0, -1.5, 0.0), 8.0),
            k(110.0, 110.0, H::Abs(36.0), falls(25.0), 18.0),
            k(70.0, 330.0, H::Abs(100.0), falls(28.0), 30.0),
        ];
        let g = |x: f32, z: f32| world.ground_or_water(x, z);
        let pos: Vec<Vec3> = keys
            .iter()
            .map(|k| {
                let ground = g(k.x, k.z);
                let y = match k.h {
                    H::Abs(y) => y,
                    H::Ground(o) => ground + o,
                };
                Vec3::new(k.x, y.max(ground + CINE_FLOOR), k.z)
            })
            .collect();
        let target: Vec<Vec3> = keys.iter().map(|k| k.target).collect();
        let speeds: Vec<f32> = keys.iter().map(|k| k.speed).collect();
        let n = pos.len();
        let ns = n * CINE_SAMPLES;

        // amostras da curva, distância acumulada e piso bruto
        let mut pts = Vec::with_capacity(ns + 1);
        for i in 0..n {
            for s in 0..CINE_SAMPLES {
                pts.push(eval_loop(&pos, i, s as f32 / CINE_SAMPLES as f32));
            }
        }
        pts.push(pts[0]);
        let mut dist = vec![0.0f32; ns + 1];
        for j in 0..ns {
            dist[j + 1] = dist[j] + (pts[j + 1] - pts[j]).length();
        }
        let len = dist[ns].max(1.0);
        let raw: Vec<f32> = pts[..ns].iter().map(|p| g(p.x, p.z) + CINE_FLOOR).collect();
        let near = |a: usize, b: usize| {
            let d = (dist[a] - dist[b]).abs();
            d.min(len - d) <= CINE_FLOOR_RADIUS
        };
        // máximo na janela e depois média na mesma janela: fica ≥ piso bruto e sem degraus
        let fmax: Vec<f32> = (0..ns).map(|a| (0..ns).filter(|&b| near(a, b)).map(|b| raw[b]).fold(f32::MIN, f32::max)).collect();
        let floor: Vec<f32> = (0..ns)
            .map(|a| {
                let (sum, cnt) = (0..ns).filter(|&b| near(a, b)).fold((0.0, 0.0), |(s, c), b| (s + fmax[b], c + 1.0));
                sum / cnt
            })
            .collect();

        // tabela tempo × amostra: velocidade suave entre as chaves
        let mut times = Vec::with_capacity(ns + 1);
        let mut t = 0.0f32;
        for i in 0..n {
            for s in 0..CINE_SAMPLES {
                times.push(t);
                let j = i * CINE_SAMPLES + s;
                let fm = (s as f32 + 0.5) / CINE_SAMPLES as f32;
                let w = fm * fm * (3.0 - 2.0 * fm);
                let v = speeds[i] + (speeds[(i + 1) % n] - speeds[i]) * w;
                t += (dist[j + 1] - dist[j]) / v.max(0.5);
            }
        }
        times.push(t);
        let mut path = Self { pos, target, times, floor, total: t, min_clear: (f32::MAX, Vec3::ZERO) };
        for j in 0..ns {
            if let Some((p, _)) = path.at(path.times[j]) {
                let c = p.y - g(p.x, p.z);
                if c < path.min_clear.0 {
                    path.min_clear = (c, p);
                }
            }
        }
        path
    }

    fn at(&self, t: f32) -> Option<(Vec3, Vec3)> {
        if self.pos.len() < 4 || self.total <= 0.0 || self.floor.is_empty() {
            return None;
        }
        let tt = t.rem_euclid(self.total);
        let j = self.times.partition_point(|&x| x <= tt).saturating_sub(1).min(self.times.len() - 2);
        let (a, b) = (self.times[j], self.times[j + 1]);
        let frac = if b > a { ((tt - a) / (b - a)).clamp(0.0, 1.0) } else { 0.0 };
        let u = (j as f32 + frac) / CINE_SAMPLES as f32;
        let i = (u.floor() as usize).min(self.pos.len() - 1);
        let f = u - i as f32;
        let mut p = eval_loop(&self.pos, i, f);
        let ns = self.floor.len();
        let floor = self.floor[j % ns] + (self.floor[(j + 1) % ns] - self.floor[j % ns]) * frac;
        p.y = smax(p.y, floor, 1.5);
        Some((p, eval_loop(&self.target, i, f)))
    }

    /// Pontos da trajetória que passam baixo (folga < `max_clear`), a cada `step` metros.
    fn low_points(&self, world: &World, max_clear: f32, step: f32) -> Vec<Vec2> {
        let mut out = Vec::new();
        let mut last: Option<Vec3> = None;
        let steps = self.times.len().saturating_sub(1) * 4;
        for s in 0..steps {
            let Some((p, _)) = self.at(self.total * s as f32 / steps as f32) else { break };
            if last.is_some_and(|l| (p - l).length() < step) {
                continue;
            }
            last = Some(p);
            if p.y - world.ground_or_water(p.x, p.z) < max_clear {
                out.push(Vec2::new(p.x, p.z));
            }
        }
        out
    }
}

/// Catmull-Rom centrípeto (sem laços nem overshoot com chaves desiguais) no laço fechado `pts`.
fn eval_loop(pts: &[Vec3], i: usize, t: f32) -> Vec3 {
    let n = pts.len() as isize;
    let p = |k: isize| pts[((i as isize + k).rem_euclid(n)) as usize];
    catmull_rom_centripetal(p(-1), p(0), p(1), p(2), t)
}

fn catmull_rom_centripetal(p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3, t: f32) -> Vec3 {
    let knot = |a: Vec3, b: Vec3| (a - b).length().sqrt().max(1e-3);
    let t0 = 0.0;
    let t1 = t0 + knot(p0, p1);
    let t2 = t1 + knot(p1, p2);
    let t3 = t2 + knot(p2, p3);
    let tt = t1 + (t2 - t1) * t;
    let a1 = p0 * ((t1 - tt) / (t1 - t0)) + p1 * ((tt - t0) / (t1 - t0));
    let a2 = p1 * ((t2 - tt) / (t2 - t1)) + p2 * ((tt - t1) / (t2 - t1));
    let a3 = p2 * ((t3 - tt) / (t3 - t2)) + p3 * ((tt - t2) / (t3 - t2));
    let b1 = a1 * ((t2 - tt) / (t2 - t0)) + a2 * ((tt - t0) / (t2 - t0));
    let b2 = a2 * ((t3 - tt) / (t3 - t1)) + a3 * ((tt - t1) / (t3 - t1));
    b1 * ((t2 - tt) / (t2 - t1)) + b2 * ((tt - t1) / (t2 - t1))
}

/// Pontos (xz) onde o voo cinemático passa baixo: o vegetation não põe rochas ali.
pub fn cinematic_low_points(world: &World) -> Vec<Vec2> {
    CinePath::build(world).low_points(world, 9.0, 3.0)
}

/// Posição inicial padrão (antes do heightmap existir).
pub fn default_start(world: &World) -> Shot {
    shot_by_name(world, "overview").unwrap_or(Shot {
        name: "overview",
        pos: Vec3::new(0.0, 120.0, 330.0),
        target: Vec3::new(0.0, 20.0, -120.0),
        fov_deg: 55.0,
    })
}
