// Auto-exposição e auto-foco em compute (dono: post). Nada volta para a CPU: o estado fica num
// storage buffer que é copiado para um uniform lido pelos passes de tela cheia.
// cs_histogram: histograma de log2(luminância) com atomics em memória compartilhada (todos os pixels).
// cs_exposure: média com corte de percentis + adaptação temporal (e limpa o histograma).
// cs_focus: mede o depth no centro da tela e suaviza a distância de foco.

@group(2) @binding(1) var t_src: texture_2d<f32>;
@group(2) @binding(2) var<storage, read_write> hist: array<atomic<u32>, 256>;
@group(2) @binding(3) var<storage, read_write> state: PostState;
@group(2) @binding(4) var t_depth: texture_depth_2d;

const HIST_LOW: f32 = 0.35;   // ignora os 35% mais escuros
const HIST_HIGH: f32 = 0.96;  // e os 4% mais claros (sol, especular)

var<workgroup> wg_bins: array<atomic<u32>, 256>;
var<workgroup> wg_counts: array<u32, 256>;
var<workgroup> wg_depth: array<f32, 64>;

@compute @workgroup_size(16, 16)
fn cs_histogram(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    atomicStore(&wg_bins[li], 0u);
    workgroupBarrier();
    let dims = textureDimensions(t_src);
    if (all(gid.xy < dims)) {
        let c = textureLoad(t_src, vec2<i32>(gid.xy), 0).rgb;
        let lum = luminance(c);
        var bin = 0u;
        if (lum > 1e-6 && lum < 60000.0) {
            let t = saturate((log2(lum) - pp.expo2.x) / pp.expo2.y);
            bin = u32(t * 254.0 + 1.0);
        }
        // medição ponderada no centro (peso 1..4)
        let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
        let r = length((uv - 0.5) * vec2<f32>(1.4, 1.0));
        let w = 1u + u32(3.0 * (1.0 - smoothstep(0.1, 0.55, r)) + 0.5);
        atomicAdd(&wg_bins[min(bin, 255u)], w);
    }
    workgroupBarrier();
    let v = atomicLoad(&wg_bins[li]);
    if (v > 0u) {
        atomicAdd(&hist[li], v);
    }
}

@compute @workgroup_size(256)
fn cs_exposure(@builtin(local_invocation_index) li: u32) {
    wg_counts[li] = atomicLoad(&hist[li]);
    atomicStore(&hist[li], 0u); // limpa para o próximo frame
    workgroupBarrier();
    if (li != 0u) {
        return;
    }
    var total = 0.0;
    for (var i = 0u; i < 256u; i = i + 1u) {
        total = total + f32(wg_counts[i]);
    }
    let lo = total * HIST_LOW;
    let hi = total * HIST_HIGH;
    var acc = 0.0;
    var sum_log = 0.0;
    var sum_w = 0.0;
    for (var i = 0u; i < 256u; i = i + 1u) {
        let cnt = f32(wg_counts[i]);
        let a = max(acc, lo);
        let b = min(acc + cnt, hi);
        let w = max(b - a, 0.0);
        let t = (f32(i) - 0.5) / 254.0;
        sum_log = sum_log + (pp.expo2.x + t * pp.expo2.y) * w;
        sum_w = sum_w + w;
        acc = acc + cnt;
    }
    var avg = state.avg_log_lum;
    if (sum_w > 0.0) {
        avg = sum_log / sum_w;
    }
    let target_e = clamp(pp.expo2.z / exp2(avg), 1.0 / 256.0, 64.0);
    var e = target_e;
    if (pp.expo2.w < 0.5 && state.exposure_valid > 0.5) {
        // adapta em EV; o olho se adapta mais rápido ao claro do que ao escuro
        let le = log2(max(state.exposure, 1e-6));
        let lt = log2(target_e);
        let speed = select(pp.expo.z, pp.expo.z * 1.6, lt < le);
        e = exp2(le + (lt - le) * (1.0 - exp(-pp.expo.w * speed)));
    }
    state.exposure = e;
    state.avg_log_lum = avg;
    state.target_exposure = target_e;
    state.exposure_valid = 1.0;
}

@compute @workgroup_size(8, 8)
fn cs_focus(@builtin(local_invocation_id) lid: vec3<u32>, @builtin(local_invocation_index) li: u32) {
    let dims = vec2<f32>(textureDimensions(t_depth));
    // grade 8×8 cobrindo ±4% da altura em volta do centro
    let off = (vec2<f32>(lid.xy) - 3.5) / 3.5 * 0.04 * dims.y;
    let p = clamp(vec2<i32>(dims * 0.5 + off), vec2<i32>(0), vec2<i32>(dims) - vec2<i32>(1));
    let d = textureLoad(t_depth, p, 0);
    let z = clamp(post_linear_depth(d), 0.5, 3000.0);
    wg_depth[li] = log2(z);
    workgroupBarrier();
    if (li != 0u) {
        return;
    }
    // média geométrica, mas puxando para o mais próximo (o olho foca no que está na frente)
    var s = 0.0;
    var mn = 1e9;
    for (var i = 0u; i < 64u; i = i + 1u) {
        s = s + wg_depth[i];
        mn = min(mn, wg_depth[i]);
    }
    let lt = mix(s / 64.0, mn, 0.35);
    var f = exp2(lt);
    if (pp.expo2.w < 0.5 && state.focus_valid > 0.5) {
        let lf = log2(max(state.focus, 0.1));
        f = exp2(lf + (lt - lf) * (1.0 - exp(-pp.expo.w * 4.0)));
    }
    state.focus = f;
    state.target_focus = exp2(lt);
    state.focus_valid = 1.0;
}
