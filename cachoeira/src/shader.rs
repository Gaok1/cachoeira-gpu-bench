//! Composição de WGSL: `common.wgsl` + arquivo específico, criados dentro de um error scope.
//!
//! Uso típico num módulo:
//! ```ignore
//! let sm = shader::create(gpu, "water", include_str!("../../shaders/water.wgsl"));
//! ```
//! Erros de compilação são logados com o label e contam como erro de validação (headless sai com 2).

use std::borrow::Cow;

use crate::gpu::{Gpu, report_error};

pub const COMMON: &str = include_str!("../shaders/common.wgsl");

/// Linhas do common.wgsl (para traduzir números de linha de erros).
pub fn common_lines() -> usize {
    COMMON.lines().count()
}

/// Concatena o common com os trechos dados.
pub fn compose(parts: &[&str]) -> String {
    let mut s = String::with_capacity(COMMON.len() + parts.iter().map(|p| p.len()).sum::<usize>() + 64);
    s.push_str(COMMON);
    for p in parts {
        s.push_str("\n// ---------------------------------------------------------------------\n");
        s.push_str(p);
    }
    s
}

/// Cria um shader = common.wgsl + `source`.
pub fn create(gpu: &Gpu, label: &str, source: &str) -> wgpu::ShaderModule {
    create_parts(gpu, label, &[source])
}

/// Cria um shader = common.wgsl + vários trechos (ex.: biblioteca do módulo + entry points).
pub fn create_parts(gpu: &Gpu, label: &str, parts: &[&str]) -> wgpu::ShaderModule {
    create_raw(gpu, label, compose(parts))
}

/// Cria um shader sem o common.
pub fn create_raw(gpu: &Gpu, label: &str, full_source: String) -> wgpu::ShaderModule {
    let (module, err) = gpu.validation_scope(|| {
        gpu.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(label),
            source: wgpu::ShaderSource::Wgsl(Cow::Owned(full_source)),
        })
    });
    if let Some(e) = err {
        report_error(
            &format!("shader '{label}' (linhas > {} são do arquivo específico)", common_lines() + 2),
            &e,
        );
    }
    module
}

/// Cria um pipeline (ou qualquer objeto) capturando erro de validação com contexto.
pub fn checked<T>(gpu: &Gpu, what: &str, f: impl FnOnce() -> T) -> T {
    let (r, err) = gpu.validation_scope(f);
    if let Some(e) = err {
        report_error(what, &e);
    }
    r
}
