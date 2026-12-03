// FFT de Tessendorf em compute (dono: water). O Rust prefixa as constantes:
//   const FFT_N: u32; const FFT_LOG2: u32; const FFT_THREADS: u32;
// Por frame: fft_rows (h(k,t) + IFFT nas linhas, grava transposto) → fft_cols (IFFT nas colunas,
// in-place) → assemble (sinal (-1)^(x+y), choppy, jacobiano → espuma acumulada) → mips (water_mips).
// Cada vec4 carrega dois sinais complexos; dois campos = 8 sinais reais:
//   campo 0 = (Dx + i·Dy, Dz + i·∂Dx/∂x)     campo 1 = (∂h/∂x + i·∂h/∂z, ∂Dz/∂z + i·∂Dx/∂z)
// Convenção: x' = x + λ·D (Gerstner), D̃ = i·k̂·h̃.

struct FftParams {
    n: u32,
    log2n: u32,
    cascades: u32,
    frame: u32,
    time: f32,          // tempo em loop (s); ω quantizado em múltiplos de 2π/loop
    dt: f32,
    choppy: f32,
    amplitude: f32,
    tile_size: vec4<f32>,   // tamanho (m) de cada cascata
    k_lo: vec4<f32>,    // banda de número de onda de cada cascata
    k_hi: vec4<f32>,
    wind: vec4<f32>,    // xy direção, z velocidade (m/s), w expoente 2s do espalhamento
    spec: vec4<f32>,    // JONSWAP: alpha, omega_p, gamma, normalização direcional
    misc: vec4<f32>,    // x profundidade (m), y omega0, z amortecimento de ondas curtas (m), w semente
    foam: vec4<f32>,    // x limiar do jacobiano, y ganho, z decaimento (1/s)
    sun: vec4<f32>,     // xyz direção para o sol, w profundidade de foco das cáusticas (m)
    caus: vec4<f32>,    // x cascata das cáusticas, y intensidade máxima
};

@group(2) @binding(0) var<uniform> fp: FftParams;
@group(2) @binding(1) var<storage, read_write> h0buf: array<vec4<f32>>;
@group(2) @binding(2) var<storage, read_write> fftbuf: array<vec4<f32>>;
@group(2) @binding(3) var<storage, read_write> foambuf: array<f32>;
@group(2) @binding(4) var disp_out: texture_storage_2d_array<rgba16float, write>;
@group(2) @binding(5) var deriv_out: texture_storage_2d_array<rgba16float, write>;
// cáusticas (bind group próprio; números de binding não se repetem no módulo)
@group(2) @binding(6) var caus_deriv: texture_2d_array<f32>;
@group(2) @binding(7) var caus_samp: sampler;
@group(2) @binding(8) var caus_out: texture_storage_2d_array<rgba16float, write>;

var<workgroup> sdata: array<vec4<f32>, FFT_N>;

fn cmul(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}

/// i·z
fn cmul_i(z: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(-z.y, z.x);
}

fn bitrev(i: u32) -> u32 {
    return reverseBits(i) >> (32u - FFT_LOG2);
}

fn kvec(x: u32, y: u32, c: u32) -> vec2<f32> {
    let n = vec2<f32>(f32(x), f32(y)) - f32(FFT_N / 2u);
    return n * (TAU / fp.tile_size[c]);
}

// ---------------------------------------------------------------- espectro

/// Dispersão em profundidade finita: ω² = g·k·tanh(k·d).
fn dispersion(k: f32) -> f32 {
    return sqrt(GRAVITY * k * tanh(min(k * fp.misc.x, 20.0)));
}

fn dispersion_deriv(k: f32) -> f32 {
    let kd = min(k * fp.misc.x, 20.0);
    let th = tanh(kd);
    let w = max(dispersion(k), 1e-4);
    return GRAVITY * (th + kd * (1.0 - th * th)) / (2.0 * w);
}

/// JONSWAP (fetch limitado: lago).
fn jonswap(w: f32) -> f32 {
    let wp = fp.spec.y;
    let sigma = select(0.09, 0.07, w <= wp);
    let r = exp(-((w - wp) * (w - wp)) / (2.0 * sigma * sigma * wp * wp));
    let g2 = GRAVITY * GRAVITY;
    return fp.spec.x * g2 / pow(w, 5.0) * exp(-1.25 * pow(wp / w, 4.0)) * pow(fp.spec.z, r);
}

/// Densidade espectral P(k) em k (2D), com espalhamento direcional cos^2s(Δθ/2).
fn spectrum_k(k: vec2<f32>, kl: f32) -> f32 {
    let w = dispersion(kl);
    if (w < fp.spec.y * 0.25) {
        return 0.0;
    }
    let s = jonswap(w);
    let dwdk = dispersion_deriv(kl);
    let cos_t = dot(k / kl, normalize(fp.wind.xy));
    let half_cos = sqrt(max(0.5 + 0.5 * cos_t, 1e-6));
    let d = fp.spec.w * pow(half_cos, fp.wind.w);
    let l = fp.misc.z;
    let damp = exp(-kl * kl * l * l);
    return s * dwdk / kl * d * damp;
}

fn gauss2(x: u32, y: u32, c: u32) -> vec2<f32> {
    // semente pela frequência com sinal: o mesmo k tem o mesmo número aleatório em qualquer N
    let sx = bitcast<u32>(i32(x) - i32(FFT_N / 2u));
    let sy = bitcast<u32>(i32(y) - i32(FFT_N / 2u));
    let h = pcg3d(vec3<u32>(sx, sy, c * 7919u + bitcast<u32>(fp.misc.w)));
    let u1 = max(f32(h.x) * U32_TO_UNIT, 1e-7);
    let u2 = f32(h.y) * U32_TO_UNIT;
    let r = sqrt(-2.0 * log(u1));
    return r * vec2<f32>(cos(TAU * u2), sin(TAU * u2));
}

fn h0_at(x: u32, y: u32, c: u32) -> vec2<f32> {
    // linha/coluna de Nyquist não tem par conjugado: zera
    if (x == 0u || y == 0u) {
        return vec2<f32>(0.0);
    }
    let k = kvec(x, y, c);
    let kl = length(k);
    if (kl < 1e-6 || kl < fp.k_lo[c] || kl >= fp.k_hi[c]) {
        return vec2<f32>(0.0);
    }
    let dk = TAU / fp.tile_size[c];
    let p = spectrum_k(k, kl);
    return gauss2(x, y, c) * sqrt(max(p, 0.0) * 0.5) * dk;
}

/// h0(k) e conj(h0(-k)) (roda quando o espectro muda).
@compute @workgroup_size(8, 8, 1)
fn init_spectrum(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= FFT_N || id.y >= FFT_N || id.z >= fp.cascades) {
        return;
    }
    let h = h0_at(id.x, id.y, id.z);
    var hm = vec2<f32>(0.0);
    if (id.x > 0u && id.y > 0u) {
        hm = h0_at(FFT_N - id.x, FFT_N - id.y, id.z);
    }
    let i = (id.z * FFT_N + id.y) * FFT_N + id.x;
    h0buf[i] = vec4<f32>(h, hm.x, -hm.y);
    foambuf[i] = 0.0;
}

/// h(k,t) e os 8 espectros derivados empacotados no campo pedido.
fn wave_spectrum_at(x: u32, y: u32, field: u32, c: u32) -> vec4<f32> {
    let h0v = h0buf[(c * FFT_N + y) * FFT_N + x];
    let k = kvec(x, y, c);
    let kl = length(k);
    let w0 = fp.misc.y;
    let w = floor(dispersion(kl) / w0) * w0;
    // fase em ciclos (precisão com tempo grande)
    let ph = fract(w / TAU * fp.time) * TAU;
    let e = vec2<f32>(cos(ph), sin(ph));
    let h = cmul(h0v.xy, e) + cmul(h0v.zw, vec2<f32>(e.x, -e.y));
    let ik = select(0.0, 1.0 / kl, kl > 1e-6);
    let ih = cmul_i(h);
    if (field == 0u) {
        let dx = ih * (k.x * ik);
        let dz = ih * (k.y * ik);
        let dxdx = h * (-k.x * k.x * ik);
        return vec4<f32>(dx + cmul_i(h), dz + cmul_i(dxdx));
    }
    let sx = ih * k.x;
    let sz = ih * k.y;
    let dzdz = h * (-k.y * k.y * ik);
    let dxdz = h * (-k.x * k.y * ik);
    return vec4<f32>(sx + cmul_i(sz), dzdz + cmul_i(dxdz));
}

fn buf_index(field: u32, c: u32, a: u32, b: u32) -> u32 {
    return ((field * fp.cascades + c) * FFT_N + a) * FFT_N + b;
}

/// Radix-2 DIT in-place em memória compartilhada (entrada já em ordem de bits invertidos).
fn fft_stages(lid: u32) {
    for (var s = 1u; s <= FFT_LOG2; s = s + 1u) {
        let half = 1u << (s - 1u);
        let inv_m = 1.0 / f32(half * 2u);
        for (var j = lid; j < FFT_N / 2u; j = j + FFT_THREADS) {
            let pos = j & (half - 1u);
            let i0 = ((j >> (s - 1u)) << s) + pos;
            let i1 = i0 + half;
            let ang = TAU * f32(pos) * inv_m; // inversa: e^{+i}
            let w = vec2<f32>(cos(ang), sin(ang));
            let a = sdata[i0];
            let b = sdata[i1];
            let t = vec4<f32>(cmul(w, b.xy), cmul(w, b.zw));
            sdata[i0] = a + t;
            sdata[i1] = a - t;
        }
        workgroupBarrier();
    }
}

/// Espectro no tempo t + IFFT ao longo de x. Saída transposta: fftbuf[campo][c][x][linha].
@compute @workgroup_size(FFT_THREADS, 1, 1)
fn fft_rows(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let row = wg.x;
    let field = wg.y;
    let c = wg.z;
    for (var i = lid; i < FFT_N; i = i + FFT_THREADS) {
        sdata[bitrev(i)] = wave_spectrum_at(i, row, field, c);
    }
    workgroupBarrier();
    fft_stages(lid);
    for (var i = lid; i < FFT_N; i = i + FFT_THREADS) {
        fftbuf[buf_index(field, c, i, row)] = sdata[i];
    }
}

/// IFFT ao longo de y (contíguo depois da transposição), in-place.
@compute @workgroup_size(FFT_THREADS, 1, 1)
fn fft_cols(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    let col = wg.x;
    let field = wg.y;
    let c = wg.z;
    for (var i = lid; i < FFT_N; i = i + FFT_THREADS) {
        sdata[bitrev(i)] = fftbuf[buf_index(field, c, col, i)];
    }
    workgroupBarrier();
    fft_stages(lid);
    for (var i = lid; i < FFT_N; i = i + FFT_THREADS) {
        fftbuf[buf_index(field, c, col, i)] = sdata[i];
    }
}

/// Monta as texturas: disp = (λDx, Dy, λDz, espuma), deriv = (∂h/∂x, ∂h/∂z, λ∂Dx/∂x, λ∂Dz/∂z).
@compute @workgroup_size(8, 8, 1)
fn assemble(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= FFT_N || id.y >= FFT_N || id.z >= fp.cascades) {
        return;
    }
    let x = id.x;
    let y = id.y;
    let c = id.z;
    let sgn = select(-1.0, 1.0, ((x + y) & 1u) == 0u) * fp.amplitude;
    let a = fftbuf[buf_index(0u, c, x, y)] * sgn;
    let b = fftbuf[buf_index(1u, c, x, y)] * sgn;
    let lam = fp.choppy;
    let jxx = 1.0 + lam * a.w;
    let jzz = 1.0 + lam * b.z;
    let jxz = lam * b.w;
    let jac = jxx * jzz - jxz * jxz;
    let fi = (c * FFT_N + y) * FFT_N + x;
    let fresh = saturate((fp.foam.x - jac) * fp.foam.y);
    let foam = max(foambuf[fi] * exp(-fp.dt * fp.foam.z), fresh);
    foambuf[fi] = foam;
    let p = vec2<i32>(i32(x), i32(y));
    textureStore(disp_out, p, i32(c), vec4<f32>(lam * a.x, a.y, lam * a.z, foam));
    textureStore(deriv_out, p, i32(c), vec4<f32>(b.x, b.y, lam * a.w, lam * b.z));
}

// ---------------------------------------------------------------- cáusticas

fn caus_normal(uv: vec2<f32>, c: i32, lod: f32) -> vec3<f32> {
    let d = textureSampleLevel(caus_deriv, caus_samp, uv, c, lod);
    let j = max(vec2<f32>(1.0) + d.zw, vec2<f32>(0.25));
    return normalize(vec3<f32>(-d.x / j.x, 1.0, -d.y / j.y));
}

/// Deslocamento horizontal (por metro de profundidade) do raio do sol refratado.
fn caus_offset(n: vec3<f32>, eta: f32) -> vec2<f32> {
    let r = refract(-fp.sun.xyz, n, eta);
    return r.xz / max(-r.y, 0.15);
}

/// Intensidade no plano a `sun.w` m de profundidade = 1/|det J| do mapa de raios refratados.
/// RGB com IOR ligeiramente diferente (dispersão). Coordenadas = ponto de chegada.
@compute @workgroup_size(8, 8, 1)
fn caustics(@builtin(global_invocation_id) id: vec3<u32>) {
    if (id.x >= FFT_N || id.y >= FFT_N) {
        return;
    }
    let c = i32(fp.caus.x);
    let lp = fp.tile_size[u32(c)];
    let depth = fp.sun.w;
    let tx = 1.0 / f32(FFT_N);
    // ondas capilares (< ~10 cm) não focam luz visível: o tamanho angular do sol borra; usa um mip
    let texel_m = lp * tx;
    let lod = max(log2(0.1 / texel_m), 0.0);
    let du = max(tx, 0.1 / lp);
    let q = (vec2<f32>(id.xy) + 0.5) * tx;
    // origem aproximada do raio que chega em q (um passo de ponto fixo)
    let p = q - caus_offset(caus_normal(q, c, lod), 1.0 / 1.333) * depth / lp;
    let nx1 = caus_normal(p + vec2<f32>(du, 0.0), c, lod);
    let nx0 = caus_normal(p - vec2<f32>(du, 0.0), c, lod);
    let nz1 = caus_normal(p + vec2<f32>(0.0, du), c, lod);
    let nz0 = caus_normal(p - vec2<f32>(0.0, du), c, lod);
    let iors = vec3<f32>(1.329, 1.333, 1.341);
    let h = 2.0 * du * lp;
    var inten = vec3<f32>(0.0);
    for (var ch = 0; ch < 3; ch = ch + 1) {
        let eta = 1.0 / iors[ch];
        let ox = (caus_offset(nx1, eta) - caus_offset(nx0, eta)) * depth / h;
        let oz = (caus_offset(nz1, eta) - caus_offset(nz0, eta)) * depth / h;
        let jac = (1.0 + ox.x) * (1.0 + oz.y) - oz.x * ox.y;
        inten[ch] = min(1.0 / max(abs(jac), 0.04), fp.caus.y);
    }
    textureStore(caus_out, vec2<i32>(id.xy), 0, vec4<f32>(inten, 1.0));
}
