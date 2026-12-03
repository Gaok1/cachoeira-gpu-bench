//! Timestamps de GPU por escopo (estágio, módulo, detalhe interno) com readback assíncrono em ring.
//!
//! Convenção de labels:
//! - `"opaque"`, `"shadow"`, ...           total do estágio (aberto pelo renderer)
//! - `"opaque/terrain"`                     custo do módulo naquele estágio (aberto pelo renderer)
//! - `"post:bloom"`, `"water:fft"`          detalhe interno aberto pelo próprio módulo (não soma no módulo)
//! Labels repetidos no mesmo frame são somados (ex.: as 4 cascatas de `"shadow/terrain"`).
//!
//! Todos os métodos recebem `&self` (contadores em Cell), então os módulos usam via `cx.profiler`.

use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::sync::Arc;
use std::sync::atomic::{AtomicU8, Ordering};

use crate::gpu::{Gpu, GpuCaps};

const MAX_QUERIES: u32 = 4096;
const RING: usize = 4;

const SLOT_FREE: u8 = 0;
const SLOT_PENDING: u8 = 1;
const SLOT_READY: u8 = 2;
const SLOT_ERROR: u8 = 3;

#[derive(Clone, Debug)]
struct ScopeRec {
    label: Cow<'static, str>,
    begin: u32,
    end: u32,
}

struct Slot {
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: Arc<AtomicU8>,
    scopes: Vec<ScopeRec>,
    queries: u32,
    frame: u64,
}

/// Escopo aberto (passe de volta para `end*`). `None` interno = profiler inativo.
#[must_use]
#[derive(Debug)]
pub struct Scope(Option<u32>);

impl Scope {
    pub const NONE: Scope = Scope(None);
}

/// Resultado de um frame (alguns frames atrás).
#[derive(Clone, Debug, Default, serde::Serialize)]
pub struct GpuTimings {
    pub frame: u64,
    pub valid: bool,
    /// Do primeiro ao último timestamp do frame (ms).
    pub total_ms: f32,
    /// Todos os labels agregados, na ordem em que apareceram.
    pub scopes: Vec<(String, f32)>,
    /// Totais por estágio (labels sem '/' nem ':').
    pub stages: Vec<(String, f32)>,
    /// Soma por módulo dos escopos "estágio/módulo".
    pub modules: Vec<(String, f32)>,
    /// Escopos internos ("modulo:detalhe").
    pub details: Vec<(String, f32)>,
}

impl GpuTimings {
    pub fn get(&self, label: &str) -> Option<f32> {
        self.scopes.iter().find(|(l, _)| l == label).map(|(_, v)| *v)
    }
    pub fn module(&self, name: &str) -> f32 {
        self.modules.iter().find(|(l, _)| l == name).map_or(0.0, |(_, v)| *v)
    }
    pub fn stage(&self, name: &str) -> f32 {
        self.stages.iter().find(|(l, _)| l == name).map_or(0.0, |(_, v)| *v)
    }
}

pub struct Profiler {
    caps: GpuCaps,
    period_ns: f32,
    query_set: Option<wgpu::QuerySet>,
    slots: Vec<Slot>,
    current: Option<usize>,
    active: Cell<bool>,
    next_query: Cell<u32>,
    scopes: RefCell<Vec<ScopeRec>>,
    last: GpuTimings,
    frame: u64,
}

impl Profiler {
    pub fn new(gpu: &Gpu) -> Self {
        let caps = gpu.caps;
        let usable = caps.timestamps && caps.timestamps_in_encoders;
        let (query_set, slots) = if usable {
            let qs = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("profiler"),
                ty: wgpu::QueryType::Timestamp,
                count: MAX_QUERIES,
            });
            let slots = (0..RING)
                .map(|i| Slot {
                    resolve: gpu.buffer(
                        &format!("profiler resolve {i}"),
                        MAX_QUERIES as u64 * 8,
                        wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    ),
                    readback: gpu.buffer(
                        &format!("profiler readback {i}"),
                        MAX_QUERIES as u64 * 8,
                        wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    ),
                    state: Arc::new(AtomicU8::new(SLOT_FREE)),
                    scopes: Vec::new(),
                    queries: 0,
                    frame: 0,
                })
                .collect();
            (Some(qs), slots)
        } else {
            log::warn!("sem TIMESTAMP_QUERY(+INSIDE_ENCODERS): custo de GPU por módulo fica n/d");
            (None, Vec::new())
        };
        Self {
            caps,
            period_ns: gpu.timestamp_period,
            query_set,
            slots,
            current: None,
            active: Cell::new(false),
            next_query: Cell::new(0),
            scopes: RefCell::new(Vec::new()),
            last: GpuTimings::default(),
            frame: 0,
        }
    }

    /// Timestamps disponíveis neste device?
    pub fn supported(&self) -> bool {
        self.query_set.is_some()
    }

    /// Escopos dentro de render/compute passes disponíveis?
    pub fn supports_in_pass(&self) -> bool {
        self.query_set.is_some() && self.caps.timestamps_in_passes
    }

    /// Está gravando neste frame?
    pub fn active(&self) -> bool {
        self.active.get()
    }

    /// Último resultado completo.
    pub fn last(&self) -> &GpuTimings {
        &self.last
    }

    /// Começa um frame: escolhe um slot livre do ring (se nenhum, este frame não é medido).
    pub fn begin_frame(&mut self, enabled: bool, frame: u64) {
        self.frame = frame;
        self.next_query.set(0);
        self.scopes.borrow_mut().clear();
        self.current = None;
        self.active.set(false);
        if !enabled || self.query_set.is_none() {
            return;
        }
        if let Some(i) = self.slots.iter().position(|s| s.state.load(Ordering::Acquire) == SLOT_FREE) {
            self.current = Some(i);
            self.active.set(true);
        }
    }

    fn alloc(&self, label: Cow<'static, str>) -> Option<(u32, u32)> {
        if !self.active.get() {
            return None;
        }
        let q = self.next_query.get();
        if q + 2 > MAX_QUERIES {
            return None;
        }
        self.next_query.set(q + 2);
        let mut scopes = self.scopes.borrow_mut();
        scopes.push(ScopeRec { label, begin: q, end: q + 1 });
        Some(((scopes.len() - 1) as u32, q))
    }

    fn end_query(&self, scope: &Scope) -> Option<u32> {
        let i = scope.0?;
        self.scopes.borrow().get(i as usize).map(|s| s.end)
    }

    /// Abre um escopo no encoder (fora de passes).
    pub fn begin(&self, enc: &mut wgpu::CommandEncoder, label: impl Into<Cow<'static, str>>) -> Scope {
        let Some(qs) = &self.query_set else { return Scope::NONE };
        match self.alloc(label.into()) {
            Some((i, q)) => {
                enc.write_timestamp(qs, q);
                Scope(Some(i))
            }
            None => Scope::NONE,
        }
    }

    pub fn end(&self, enc: &mut wgpu::CommandEncoder, scope: Scope) {
        if let (Some(qs), Some(q)) = (&self.query_set, self.end_query(&scope)) {
            enc.write_timestamp(qs, q);
        }
    }

    /// Abre um escopo dentro de um render pass (precisa de TIMESTAMP_QUERY_INSIDE_PASSES).
    pub fn begin_pass(&self, pass: &mut wgpu::RenderPass<'_>, label: impl Into<Cow<'static, str>>) -> Scope {
        if !self.caps.timestamps_in_passes {
            return Scope::NONE;
        }
        let Some(qs) = &self.query_set else { return Scope::NONE };
        match self.alloc(label.into()) {
            Some((i, q)) => {
                pass.write_timestamp(qs, q);
                Scope(Some(i))
            }
            None => Scope::NONE,
        }
    }

    pub fn end_pass(&self, pass: &mut wgpu::RenderPass<'_>, scope: Scope) {
        if let (Some(qs), Some(q)) = (&self.query_set, self.end_query(&scope)) {
            pass.write_timestamp(qs, q);
        }
    }

    /// Abre um escopo dentro de um compute pass.
    pub fn begin_cpass(&self, pass: &mut wgpu::ComputePass<'_>, label: impl Into<Cow<'static, str>>) -> Scope {
        if !self.caps.timestamps_in_passes {
            return Scope::NONE;
        }
        let Some(qs) = &self.query_set else { return Scope::NONE };
        match self.alloc(label.into()) {
            Some((i, q)) => {
                pass.write_timestamp(qs, q);
                Scope(Some(i))
            }
            None => Scope::NONE,
        }
    }

    pub fn end_cpass(&self, pass: &mut wgpu::ComputePass<'_>, scope: Scope) {
        if let (Some(qs), Some(q)) = (&self.query_set, self.end_query(&scope)) {
            pass.write_timestamp(qs, q);
        }
    }

    /// Timestamp do pass inteiro via descriptor (só precisa de TIMESTAMP_QUERY).
    pub fn render_pass_writes(&self, label: impl Into<Cow<'static, str>>) -> Option<wgpu::RenderPassTimestampWrites<'_>> {
        let qs = self.query_set.as_ref()?;
        let (_, q) = self.alloc(label.into())?;
        Some(wgpu::RenderPassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(q),
            end_of_pass_write_index: Some(q + 1),
        })
    }

    pub fn compute_pass_writes(&self, label: impl Into<Cow<'static, str>>) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let qs = self.query_set.as_ref()?;
        let (_, q) = self.alloc(label.into())?;
        Some(wgpu::ComputePassTimestampWrites {
            query_set: qs,
            beginning_of_pass_write_index: Some(q),
            end_of_pass_write_index: Some(q + 1),
        })
    }

    /// Resolve as queries do frame no fim do encoder (antes do submit).
    pub fn resolve(&mut self, enc: &mut wgpu::CommandEncoder) {
        let (Some(qs), Some(i)) = (&self.query_set, self.current) else { return };
        let n = self.next_query.get();
        let slot = &mut self.slots[i];
        slot.scopes = std::mem::take(&mut *self.scopes.borrow_mut());
        slot.queries = n;
        slot.frame = self.frame;
        if n == 0 {
            return;
        }
        enc.resolve_query_set(qs, 0..n, &slot.resolve, 0);
        enc.copy_buffer_to_buffer(&slot.resolve, 0, &slot.readback, 0, Some(n as u64 * 8));
    }

    /// Depois do submit: pede o map assíncrono do slot do frame.
    pub fn after_submit(&mut self) {
        let Some(i) = self.current.take() else { return };
        self.active.set(false);
        let slot = &self.slots[i];
        if slot.queries == 0 {
            return;
        }
        slot.state.store(SLOT_PENDING, Ordering::Release);
        let state = slot.state.clone();
        slot.readback.slice(0..slot.queries as u64 * 8).map_async(wgpu::MapMode::Read, move |r| {
            state.store(if r.is_ok() { SLOT_READY } else { SLOT_ERROR }, Ordering::Release);
        });
    }

    /// Coleta resultados prontos (não bloqueia). Chame uma vez por frame.
    pub fn poll(&mut self, device: &wgpu::Device) -> bool {
        if self.query_set.is_none() {
            return false;
        }
        let _ = device.poll(wgpu::PollType::Poll);
        let mut got = false;
        let mut newest: Option<GpuTimings> = None;
        for slot in &mut self.slots {
            match slot.state.load(Ordering::Acquire) {
                SLOT_READY => {
                    let raw: Vec<u64> = {
                        match slot.readback.slice(0..slot.queries as u64 * 8).get_mapped_range() {
                            Ok(view) => bytemuck::cast_slice::<u8, u64>(&view).to_vec(),
                            Err(_) => Vec::new(),
                        }
                    };
                    slot.readback.unmap();
                    slot.state.store(SLOT_FREE, Ordering::Release);
                    let t = Self::compute(&slot.scopes, &raw, self.period_ns, slot.frame);
                    if newest.as_ref().is_none_or(|n| n.frame < t.frame) {
                        newest = Some(t);
                    }
                    got = true;
                }
                SLOT_ERROR => {
                    slot.readback.unmap();
                    slot.state.store(SLOT_FREE, Ordering::Release);
                }
                _ => {}
            }
        }
        if let Some(t) = newest
            && t.frame >= self.last.frame
        {
            self.last = t;
        }
        got
    }

    /// Bloqueia até todos os slots pendentes chegarem (headless, fim de medição).
    pub fn flush(&mut self, device: &wgpu::Device) {
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        self.poll(device);
    }

    fn compute(scopes: &[ScopeRec], raw: &[u64], period_ns: f32, frame: u64) -> GpuTimings {
        let to_ms = |ticks: u64| (ticks as f64 * period_ns as f64 / 1.0e6) as f32;
        let mut agg: Vec<(String, f32)> = Vec::new();
        let mut first = u64::MAX;
        let mut last = 0u64;
        for s in scopes {
            let (Some(&b), Some(&e)) = (raw.get(s.begin as usize), raw.get(s.end as usize)) else { continue };
            if b == 0 || e == 0 || e < b {
                continue;
            }
            first = first.min(b);
            last = last.max(e);
            let ms = to_ms(e - b);
            match agg.iter_mut().find(|(l, _)| l == s.label.as_ref()) {
                Some((_, v)) => *v += ms,
                None => agg.push((s.label.to_string(), ms)),
            }
        }
        let mut stages = Vec::new();
        let mut modules: Vec<(String, f32)> = Vec::new();
        let mut details = Vec::new();
        for (l, v) in &agg {
            if l.contains(':') {
                details.push((l.clone(), *v));
            } else if let Some((_, m)) = l.split_once('/') {
                match modules.iter_mut().find(|(n, _)| n == m) {
                    Some((_, t)) => *t += *v,
                    None => modules.push((m.to_string(), *v)),
                }
            } else {
                stages.push((l.clone(), *v));
            }
        }
        GpuTimings {
            frame,
            valid: first < last,
            total_ms: if first < last { to_ms(last - first) } else { 0.0 },
            scopes: agg,
            stages,
            modules,
            details,
        }
    }
}
