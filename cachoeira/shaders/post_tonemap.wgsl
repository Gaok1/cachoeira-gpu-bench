// Tonemap (dono: post): aberração cromática, bloom, exposição (auto/manual), vinheta, ACES/AgX.
// Escreve LDR perceptual (sRGB codificado) em Rgba8Unorm com a luma no alpha (para o FXAA).
// t_src = HDR, t_aux = mip 0 do bloom, t_aux2 = AO (visualização).

fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

/// AgX (Troy Sobotka; aproximação polinomial de Benjamin Wrensch). Devolve linear.
fn agx_tonemap(c: vec3<f32>, punchy: bool) -> vec3<f32> {
    let m_in = mat3x3<f32>(
        vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
        vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
        vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104));
    let m_out = mat3x3<f32>(
        vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
        vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
        vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116));
    let min_ev = -12.47393;
    let max_ev = 4.026069;
    var v = m_in * max(c, vec3<f32>(1e-10));
    v = clamp(log2(v), vec3<f32>(min_ev), vec3<f32>(max_ev));
    v = (v - min_ev) / (max_ev - min_ev);
    v = agx_contrast(v);
    if (punchy) {
        // look "punchy": mais contraste e saturação
        let luma = dot(v, vec3<f32>(0.2126, 0.7152, 0.0722));
        let p = pow(max(v, vec3<f32>(0.0)), vec3<f32>(1.35));
        v = luma + 1.4 * (p - luma);
    }
    v = m_out * v;
    return pow(max(v, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn tonemap(c: vec3<f32>) -> vec3<f32> {
    switch pp.flags.x {
        case 1u: {
            return agx_tonemap(c, false);
        }
        case 2u: {
            return agx_tonemap(c, true);
        }
        default: {
            // ganho para o cinza médio cair perto do AgX (ACES fitted escurece os médios)
            return aces_fitted(c * 1.55);
        }
    }
}

/// Upsample do mip 0 do bloom com tent 3×3.
fn bloom_sample(uv: vec2<f32>) -> vec3<f32> {
    let ts = 1.0 / vec2<f32>(textureDimensions(t_aux));
    var acc = textureSampleLevel(t_aux, s_linear_clamp, uv, 0.0).rgb * 4.0;
    acc = acc + (textureSampleLevel(t_aux, s_linear_clamp, uv + vec2<f32>(ts.x, 0.0), 0.0).rgb
        + textureSampleLevel(t_aux, s_linear_clamp, uv - vec2<f32>(ts.x, 0.0), 0.0).rgb
        + textureSampleLevel(t_aux, s_linear_clamp, uv + vec2<f32>(0.0, ts.y), 0.0).rgb
        + textureSampleLevel(t_aux, s_linear_clamp, uv - vec2<f32>(0.0, ts.y), 0.0).rgb) * 2.0;
    acc = acc + textureSampleLevel(t_aux, s_linear_clamp, uv + ts, 0.0).rgb
        + textureSampleLevel(t_aux, s_linear_clamp, uv - ts, 0.0).rgb
        + textureSampleLevel(t_aux, s_linear_clamp, uv + vec2<f32>(ts.x, -ts.y), 0.0).rgb
        + textureSampleLevel(t_aux, s_linear_clamp, uv + vec2<f32>(-ts.x, ts.y), 0.0).rgb;
    return acc * (1.0 / 16.0);
}

fn ldr_out(c: vec3<f32>) -> vec4<f32> {
    let s = saturate(c);
    return vec4<f32>(s, dot(s, vec3<f32>(0.299, 0.587, 0.114)));
}

@fragment
fn fs_tonemap(in: FullscreenOut) -> @location(0) vec4<f32> {
    let uv = in.uv;
    let fp = vec2<i32>(in.pos.xy);
    let dlt = uv - 0.5;

    // aberração cromática lateral (cresce com r³): 2 leituras extras
    var hdr: vec3<f32>;
    if (pp.look.x > 0.0) {
        let off = dlt * dot(dlt, dlt) * pp.look.x * 0.06;
        hdr = vec3<f32>(
            textureSampleLevel(t_src, s_linear_clamp, uv - off, 0.0).r,
            textureLoad(t_src, fp, 0).g,
            textureSampleLevel(t_src, s_linear_clamp, uv + off, 0.0).b);
    } else {
        hdr = textureLoad(t_src, fp, 0).rgb;
    }
    hdr = post_sanitize(hdr);

    var bloom = vec3<f32>(0.0);
    if (pp.bloom.w > 0.5) {
        bloom = bloom_sample(uv) / max(pp.bloom.y, 1.0);
        hdr = mix(hdr, bloom, pp.bloom.x);
    }

    let e = post_exposure();
    var c = hdr * e;

    // vinheta (lei do cos⁴ aproximada)
    if (pp.look.y > 0.0) {
        let aspect = pp.internal.x * pp.internal.w;
        let r = length(dlt * vec2<f32>(aspect, 1.0)) / length(vec2<f32>(aspect, 1.0) * 0.5);
        let cv = cos(min(r * 0.95, 1.5));
        c = c * mix(1.0, cv * cv * cv * cv, pp.look.y);
    }

    var o = linear_to_srgb(tonemap(c));

    switch pp.flags.y {
        case 1u: {
            // AO puro (branco = sem oclusão)
            var a = 1.0;
            if (pp.flags2.w != 0u) {
                a = textureSampleLevel(t_aux2, s_linear_clamp, uv, 0.0).r;
            }
            o = vec3<f32>(a);
        }
        case 2u: {
            // CoC: vermelho = antes do foco, azul = depois, preto = nítido; a cena fica por baixo
            let coc = coc_from_depth(depth_at(fp)) / max(pp.dof.z, 1e-3);
            let base = vec3<f32>(dot(o, vec3<f32>(0.299, 0.587, 0.114)) * 0.35);
            o = base + vec3<f32>(saturate(-coc), saturate(1.0 - abs(coc) * 8.0) * 0.25, saturate(coc));
        }
        case 3u: {
            o = linear_to_srgb(tonemap(bloom * e));
        }
        default: {}
    }
    return ldr_out(o);
}
