// Módulo "compute" (fundação): burner de FMA puro e varredura de VRAM (ballast).

struct StressParams {
    iterations: u32,   // iterações do laço de FMA por invocação
    seed: u32,
    elements: u32,     // vec4 por chunk do ballast
    pass_index: u32,
};

@group(2) @binding(0) var<uniform> stress: StressParams;
@group(2) @binding(1) var<storage, read_write> sink: array<vec4<f32>>;

const BURNER_WG: u32 = 256u;

@compute @workgroup_size(256)
fn burner(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * BURNER_WG;
    let f = f32(i % 65521u) * 1e-6 + f32(stress.seed) * 1e-9;
    // 8 cadeias independentes para encher as ALUs sem esperar latência
    var a0 = vec4<f32>(f, 0.1, 0.2, 0.3);
    var a1 = a0 + 0.01;
    var a2 = a0 + 0.02;
    var a3 = a0 + 0.03;
    var a4 = a0 + 0.04;
    var a5 = a0 + 0.05;
    var a6 = a0 + 0.06;
    var a7 = a0 + 0.07;
    let m = vec4<f32>(0.99991, 1.00003, 0.99997, 1.00001);
    let c = vec4<f32>(1e-6);
    for (var k = 0u; k < stress.iterations; k = k + 1u) {
        a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
        a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
        a0 = fma(a0, m, c); a1 = fma(a1, m, c); a2 = fma(a2, m, c); a3 = fma(a3, m, c);
        a4 = fma(a4, m, c); a5 = fma(a5, m, c); a6 = fma(a6, m, c); a7 = fma(a7, m, c);
    }
    let r = a0 + a1 + a2 + a3 + a4 + a5 + a6 + a7;
    // escreve só se impossível na prática (evita que o compilador elimine o laço)
    if (r.x == 12345.678) {
        sink[i % arrayLength(&sink)] = r;
    }
}

@compute @workgroup_size(256)
fn ballast(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let i = gid.x + gid.y * nwg.x * 256u;
    if (i >= stress.elements) {
        return;
    }
    // leitura + escrita de cada vec4: banda real de VRAM
    let v = sink[i];
    sink[i] = v * 0.999999 + vec4<f32>(f32(stress.pass_index) * 1e-7);
}
