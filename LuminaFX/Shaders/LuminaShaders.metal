#include <metal_stdlib>
using namespace metal;

// ============================================================================
// MARK: - Shared Uniform Structures (16-byte aligned, Swift ABI-matched)
// ============================================================================

struct ColorDecodeUniforms {
    uint inputTransfer;      // 0 = Rec.709/sRGB, 1 = HLG (BT.2100), 2 = PQ (ST.2084)
    uint inputIsRec2020;     // 0 = Rec.709 primaries, 1 = Rec.2020 primaries
    uint enableITM;          // 1 = Inverse Tone Mapping (SDR -> HDR headroom expansion)
    float peakHeadroom;      // peakNits / 203.0f (e.g. 1000 / 203 = 4.926f)
    float exposureGain;      // exp2(exposureEV)
    float contrast;          // 1.0 = neutral
    float saturation;        // 1.0 = neutral
    float pad0;
};

struct DepthProcessUniforms {
    float temporalWeight;    // 0.0 ... 0.90 EMA anti-flicker weight
    float normalStrength;    // Surface relief multiplier
    float hasPreviousDepth;  // 1.0 if prevDepthTex is valid, 0.0 on first frame / scene cut
    float depthMin;          // Temporally smoothed 2nd-percentile raw disparity
    float depthInvRange;     // 1.0 / max(depthMax - depthMin, 1e-4)
    float pad0;
    float2 pad1;
};

struct RelightSSRUniforms {
    float4 lightPosAndIntensity;   // xyz = virtual light pos, w = intensity
    float4 lightColorAndAmbient;   // rgb = linear light color, w = ambientFill
    float4 materialParams;         // x = specular, y = roughness, z = shadowStrength, w = fogStrength
    float4 ssrAndDebugParams;      // x = enableRelight, y = enableSSR, z = ssrIntensity, w = debugMode
};

struct VolumetricUniforms {
    float2 lightScreenPos;
    float intensity;
    float decay;
};

struct BloomUniforms {
    float threshold;
    float intensity;
    float2 texelStep;
};

struct FSREasuUniforms {
    float2 srcSize;
    float2 dstSize;
    float2 invSrcSize;
    float2 invDstSize;
};

struct FSRRcasUniforms {
    float sharpnessLobeScale;  // exp2(-sharpnessStops)
    uint enableDenoise;
    uint2 pad;
};

struct RIFEWarpUniforms {
    float2 flowSize;           // Resolution of RIFE flow field (e.g. 512 x 256)
    float timestep;            // t in (0, 1)
    uint useNeuralFlow;        // 1 = warp using RIFE flow & mask, 0 = motion-compensated fallback
};

struct OutputEncodeUniforms {
    uint outputTransfer;       // 0 = Linear EDR Rec.2020, 1 = HLG, 2 = PQ, 3 = SDR Rec.709 ACES
    float splitWipeX;          // Normalized X [0, 1] for Before/After live comparison
    uint enableSplitCompare;   // 1 = show original on left of splitWipeX
    float peakHeadroom;
};

// ============================================================================
// MARK: - Color Space & HDR Transfer Helpers (ITU-R BT.2020 / BT.2100)
// ============================================================================

constant float3 kLuma2020 = float3(0.2627f, 0.6780f, 0.0593f);

inline float3 rec709ToRec2020(float3 c) {
    return float3(
        0.627404f * c.r + 0.329283f * c.g + 0.043313f * c.b,
        0.069097f * c.r + 0.919540f * c.g + 0.011362f * c.b,
        0.016391f * c.r + 0.088013f * c.g + 0.895595f * c.b
    );
}

inline float3 rec2020ToRec709(float3 c) {
    return float3(
         1.660491f * c.r - 0.587641f * c.g - 0.072850f * c.b,
        -0.124550f * c.r + 1.132900f * c.g - 0.008349f * c.b,
        -0.018151f * c.r - 0.100579f * c.g + 1.118730f * c.b
    );
}

inline float3 decodeSRGB(float3 v) {
    v = max(v, 0.0f);
    float3 lo = v / 12.92f;
    float3 hi = pow(max((v + 0.055f) / 1.055f, 0.0f), float3(2.4f));
    return select(hi, lo, v <= float3(0.04045f));
}

inline float3 encodeSRGB(float3 L) {
    L = clamp(L, 0.0f, 1.0f);
    float3 lo = L * 12.92f;
    float3 hi = 1.055f * pow(max(L, 0.0f), float3(1.0f / 2.4f)) - 0.055f;
    return select(hi, lo, L <= float3(0.0031308f));
}

// ITU-R BT.2100 HLG Inverse OETF + OOTF -> Display-referred Linear (1.0 = 203 nits SDR white)
inline float3 decodeHLG(float3 E) {
    E = clamp(E, 0.0f, 1.0f);
    constexpr float a = 0.17883277f;
    constexpr float b = 0.28466892f; // 1 - 4a
    constexpr float c = 0.55991073f; // 0.5 - a * ln(4a)
    float3 lo = (E * E) / 3.0f;
    float3 hi = (exp((E - c) / a) + b) / 12.0f;
    float3 scene = select(hi, lo, E <= float3(0.5f));
    // Apply BT.2100 OOTF (gamma 1.2 for 1000 nits, normalized so 203 nits = 1.0)
    float Ys = max(dot(scene, kLuma2020), 1e-6f);
    float3 displayNits = scene * pow(Ys, 0.2f) * (1000.0f / 203.0f);
    return displayNits;
}

// Linear Rec.2020 (1.0 = 203 nits) -> ITU-R BT.2100 HLG 10-bit signal [0, 1]
inline float3 encodeHLG(float3 linearHDR, float peakHeadroom) {
    float maxH = max(peakHeadroom, 1.5f);
    float3 normDisplay = clamp(linearHDR / maxH, 0.0f, 1.0f);
    // Inverse OOTF (gamma = 1.2)
    float Yd = max(dot(normDisplay, kLuma2020), 1e-6f);
    float3 scene = normDisplay * pow(Yd, (1.0f - 1.2f) / 1.2f);
    scene = clamp(scene, 0.0f, 1.0f);

    constexpr float a = 0.17883277f;
    constexpr float b = 0.28466892f;
    constexpr float c = 0.55991073f;
    float3 lo = sqrt(max(3.0f * scene, 0.0f));
    float3 hi = a * log(max(12.0f * scene - b, 1e-6f)) + c;
    return clamp(select(hi, lo, scene <= float3(1.0f / 12.0f)), 0.0f, 1.0f);
}

// SMPTE ST.2084 PQ EOTF -> Linear Rec.2020 (1.0 = 203 nits)
inline float3 decodePQ(float3 N) {
    N = clamp(N, 0.0f, 1.0f);
    constexpr float m1 = 2610.0f / 16384.0f;
    constexpr float m2 = 2523.0f / 32.0f;
    constexpr float c1 = 3424.0f / 4096.0f;
    constexpr float c2 = 2413.0f / 128.0f;
    constexpr float c3 = 2392.0f / 128.0f;

    float3 Np = pow(max(N, 0.0f), float3(1.0f / m2));
    float3 num = max(Np - c1, 0.0f);
    float3 den = max(c2 - c3 * Np, 1e-6f);
    float3 L = pow(num / den, float3(1.0f / m1)); // 1.0 = 10000 nits
    return L * (10000.0f / 203.0f);
}

// Linear Rec.2020 (1.0 = 203 nits) -> SMPTE ST.2084 PQ [0, 1]
inline float3 encodePQ(float3 linearHDR) {
    constexpr float m1 = 2610.0f / 16384.0f;
    constexpr float m2 = 2523.0f / 32.0f;
    constexpr float c1 = 3424.0f / 4096.0f;
    constexpr float c2 = 2413.0f / 128.0f;
    constexpr float c3 = 2392.0f / 128.0f;

    float3 L = clamp(linearHDR * (203.0f / 10000.0f), 0.0f, 1.0f);
    float3 Lm1 = pow(max(L, 0.0f), float3(m1));
    float3 res = pow((c1 + c2 * Lm1) / (1.0f + c3 * Lm1), float3(m2));
    return clamp(res, 0.0f, 1.0f);
}

// ACES Filmic Tone Mapping for SDR output fallback
inline float3 acesFilmic(float3 x) {
    x = max(x, 0.0f);
    constexpr float a = 2.51f;
    constexpr float b = 0.03f;
    constexpr float c = 2.43f;
    constexpr float d = 0.59f;
    constexpr float e = 0.14f;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0f, 1.0f);
}

inline float3 sanitizeHDR(float3 c) {
    bool bad = any(isnan(c)) || any(isinf(c));
    return bad ? float3(0.0f) : clamp(c, 0.0f, 64.0f);
}

// ============================================================================
// MARK: - Pass 1: Input Decode + SDR-to-HDR Inverse Tone Mapping (BT.2446 Smooth)
// ============================================================================

kernel void colorToLinearHDR(
    texture2d<float, access::sample> inTex [[texture(0)]],
    texture2d<float, access::write> outLinearTex [[texture(1)]],
    constant ColorDecodeUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.x >= outLinearTex.get_width() || gid.y >= outLinearTex.get_height()) return;

    constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(outLinearTex.get_width(), outLinearTex.get_height());
    float4 src = inTex.sample(linSampler, uv);

    float3 linearRGB;
    if (u.inputTransfer == 1) {
        linearRGB = decodeHLG(src.rgb);
    } else if (u.inputTransfer == 2) {
        linearRGB = decodePQ(src.rgb);
    } else {
        linearRGB = decodeSRGB(src.rgb);
    }

    if (u.inputIsRec2020 == 0) {
        linearRGB = max(rec709ToRec2020(linearRGB), 0.0f);
    }

    // Smooth SDR-to-HDR Inverse Tone Mapping (preserves midtones/skin <= 0.55, expands speculars)
    if (u.inputTransfer == 0 && u.enableITM != 0 && u.peakHeadroom > 1.05f) {
        float Y = dot(linearRGB, kLuma2020);
        float highlightMask = smoothstep(0.50f, 0.995f, min(Y, 1.0f));
        float expansion = 1.0f + (u.peakHeadroom - 1.0f) * pow(highlightMask, 1.85f);
        linearRGB *= expansion;
    }

    // Mastering Exposure, Pivot Contrast (pivot around 18% middle grey), Saturation in Rec.2020
    linearRGB *= u.exposureGain;
    if (abs(u.contrast - 1.0f) > 1e-3f) {
        constexpr float pivot = 0.18f;
        linearRGB = pivot * pow(max(linearRGB / pivot, 1e-6f), float3(u.contrast));
    }
    if (abs(u.saturation - 1.0f) > 1e-3f) {
        float luma = dot(linearRGB, kLuma2020);
        linearRGB = max(mix(float3(luma), linearRGB, u.saturation), 0.0f);
    }

    outLinearTex.write(float4(sanitizeHDR(linearRGB), 1.0f), gid);
}

// ============================================================================
// MARK: - Pass 2: Temporal Bilateral Depth Smoothing & 3D Normal Reconstruction
// ============================================================================

inline float sampleNormDepthTex(
    texture2d<float, access::sample> rawDepthTex,
    sampler s,
    float2 pUV,
    float depthMin,
    float depthInvRange
) {
    float raw = rawDepthTex.sample(s, pUV).r;
    bool bad = isnan(raw) || isinf(raw);
    float clean = bad ? depthMin : raw;
    return clamp((clean - depthMin) * depthInvRange, 0.0f, 1.0f);
}

kernel void depthTemporalAndNormals(
    texture2d<float, access::sample> rawDepthTex [[texture(0)]],
    texture2d<float, access::sample> prevDepthTex [[texture(1)]],
    texture2d<float, access::sample> colorLinearTex [[texture(2)]],
    texture2d<float, access::write> outSmoothedDepthTex [[texture(3)]],
    texture2d<float, access::write> outNormalTex [[texture(4)]],
    constant DepthProcessUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outSmoothedDepthTex.get_width();
    uint h = outSmoothedDepthTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 invSize = 1.0f / float2(w, h);
    float2 uv = (float2(gid) + 0.5f) * invSize;

    // 1. Edge-guided bilateral refinement of neural depth + temporal EMA anti-flicker
    float3 centerColor = colorLinearTex.sample(s, uv).rgb;
    float centerLuma = dot(centerColor, kLuma2020);

    float accumD = 0.0f;
    float accumW = 0.0f;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            float2 suv = uv + float2(dx, dy) * invSize * 1.5f;
            float d = sampleNormDepthTex(rawDepthTex, s, suv, u.depthMin, u.depthInvRange);
            float3 c = colorLinearTex.sample(s, suv).rgb;
            float lDiff = abs(dot(c, kLuma2020) - centerLuma);
            float spatialW = (dx == 0 && dy == 0) ? 1.0f : 0.6f;
            float rangeW = exp(-lDiff * 12.0f);
            float weight = spatialW * rangeW;
            accumD += d * weight;
            accumW += weight;
        }
    }
    float filteredDepth = accumD / max(accumW, 1e-5f);

    if (u.hasPreviousDepth > 0.5f && u.temporalWeight > 0.01f) {
        float prevD = prevDepthTex.sample(s, uv).r;
        float motionGate = exp(-abs(filteredDepth - prevD) * 9.0f);
        float alpha = clamp(u.temporalWeight * motionGate, 0.0f, 0.90f);
        filteredDepth = mix(filteredDepth, prevD, alpha);
    }
    filteredDepth = clamp(filteredDepth, 0.0f, 1.0f);
    outSmoothedDepthTex.write(float4(filteredDepth, 0.0f, 0.0f, 1.0f), gid);

    // 2. Scharr 3x3 gradient -> 3D Camera-Space Surface Normal (z points toward viewer)
    float tl = sampleNormDepthTex(rawDepthTex, s, uv + float2(-1.0f, -1.0f) * invSize, u.depthMin, u.depthInvRange);
    float tc = sampleNormDepthTex(rawDepthTex, s, uv + float2( 0.0f, -1.0f) * invSize, u.depthMin, u.depthInvRange);
    float tr = sampleNormDepthTex(rawDepthTex, s, uv + float2( 1.0f, -1.0f) * invSize, u.depthMin, u.depthInvRange);
    float ml = sampleNormDepthTex(rawDepthTex, s, uv + float2(-1.0f,  0.0f) * invSize, u.depthMin, u.depthInvRange);
    float mr = sampleNormDepthTex(rawDepthTex, s, uv + float2( 1.0f,  0.0f) * invSize, u.depthMin, u.depthInvRange);
    float bl = sampleNormDepthTex(rawDepthTex, s, uv + float2(-1.0f,  1.0f) * invSize, u.depthMin, u.depthInvRange);
    float bc = sampleNormDepthTex(rawDepthTex, s, uv + float2( 0.0f,  1.0f) * invSize, u.depthMin, u.depthInvRange);
    float br = sampleNormDepthTex(rawDepthTex, s, uv + float2( 1.0f,  1.0f) * invSize, u.depthMin, u.depthInvRange);

    float dX = (3.0f * tr + 10.0f * mr + 3.0f * br) - (3.0f * tl + 10.0f * ml + 3.0f * bl);
    float dY = (3.0f * bl + 10.0f * bc + 3.0f * br) - (3.0f * tl + 10.0f * tc + 3.0f * tr);

    // Depth Anything outputs higher value = closer to camera (disparity)
    float scale = u.normalStrength * 6.0f;
    float3 N = normalize(float3(-dX * scale, dY * scale, 1.0f));
    outNormalTex.write(float4(N * 0.5f + 0.5f, 1.0f), gid);
}

// ============================================================================
// MARK: - Pass 3: Virtual 3D Relighting + GGX Specular + Ray-Marched SSR
// ============================================================================

inline float distributionGGX(float3 N, float3 H, float roughness) {
    float a = roughness * roughness;
    float a2 = max(a * a, 1e-4f);
    float NdotH = max(dot(N, H), 0.0f);
    float NdotH2 = NdotH * NdotH;
    float denom = (NdotH2 * (a2 - 1.0f) + 1.0f);
    denom = 3.14159265f * denom * denom;
    return a2 / max(denom, 1e-5f);
}

kernel void deferredRelightAndSSR(
    texture2d<float, access::sample> linearColorTex [[texture(0)]],
    texture2d<float, access::sample> depthTex [[texture(1)]],
    texture2d<float, access::sample> normalTex [[texture(2)]],
    texture2d<float, access::write> outLitTex [[texture(3)]],
    constant RelightSSRUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outLitTex.get_width();
    uint h = outLitTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);

    float3 baseColor = linearColorTex.sample(s, uv).rgb;
    float disparity = depthTex.sample(s, uv).r; // 1.0 = near, 0.0 = far
    float3 N = normalize(normalTex.sample(s, uv).xyz * 2.0f - 1.0f);

    int debugMode = int(u.ssrAndDebugParams.w + 0.5f);
    if (debugMode == 1) {
        // Visualize AI Depth Map (Turbo-inspired magma ramp)
        float3 nearCol = float3(1.1f, 0.55f, 0.12f);
        float3 midCol  = float3(0.55f, 0.12f, 0.65f);
        float3 farCol  = float3(0.03f, 0.05f, 0.18f);
        float3 vis = (disparity < 0.5f)
            ? mix(farCol, midCol, disparity * 2.0f)
            : mix(midCol, nearCol, (disparity - 0.5f) * 2.0f);
        outLitTex.write(float4(vis, 1.0f), gid);
        return;
    } else if (debugMode == 2) {
        // Visualize 3D Surface Normals
        outLitTex.write(float4(N * 0.5f + 0.5f, 1.0f), gid);
        return;
    }

    float3 result = baseColor;
    float3 fragPos = float3(uv.x, 1.0f - uv.y, disparity * 0.6f);
    float3 V = normalize(float3(0.5f - uv.x, (1.0f - uv.y) - 0.5f, 1.15f));

    // 1. Virtual 3D Relighting + Screen-Space Contact Shadows + GGX Specular
    if (u.ssrAndDebugParams.x > 0.5f) {
        float3 lightPos = float3(
            u.lightPosAndIntensity.x,
            1.0f - u.lightPosAndIntensity.y,
            u.lightPosAndIntensity.z + 0.3f
        );
        float3 lightVec = lightPos - fragPos;
        float dist = max(length(lightVec), 0.25f);
        float3 L = lightVec / dist;
        float3 H = normalize(L + V);

        // Soft wrap diffuse lighting
        float wrap = 0.25f;
        float NdotL = clamp((dot(N, L) + wrap) / (1.0f + wrap), 0.0f, 1.0f);

        // Screen-space ray-marched soft contact shadow (10 taps toward light)
        float shadow = 1.0f;
        float shadowStrength = u.materialParams.z;
        if (shadowStrength > 0.01f) {
            float2 lightUV = float2(u.lightPosAndIntensity.x, u.lightPosAndIntensity.y);
            float2 marchDir = (lightUV - uv) * 0.18f / 10.0f;
            float occ = 0.0f;
            for (int i = 1; i <= 10; ++i) {
                float t = float(i) / 10.0f;
                float2 sampleUV = clamp(uv + marchDir * float(i), float2(0.001f), float2(0.999f));
                float sampleDisp = depthTex.sample(s, sampleUV).r;
                float rayDisp = disparity + t * 0.12f * u.lightPosAndIntensity.z;
                if (sampleDisp > rayDisp + 0.025f && sampleDisp - disparity < 0.35f) {
                    occ += (1.0f - t * 0.5f);
                }
            }
            shadow = 1.0f - clamp((occ / 10.0f) * shadowStrength * 1.8f, 0.0f, 0.82f);
        }

        float attenuation = 1.0f / (0.55f + 0.45f * dist * dist);
        float3 lightColor = u.lightColorAndAmbient.rgb * u.lightPosAndIntensity.w * attenuation;
        float ambient = u.lightColorAndAmbient.w;

        // GGX Microfacet Specular Highlight (creates rich HDR speculars > 1.0 nits!)
        float roughness = clamp(u.materialParams.y, 0.08f, 0.95f);
        float D = distributionGGX(N, H, roughness);
        float fresnel = 0.04f + 0.96f * pow(1.0f - max(dot(H, V), 0.0f), 5.0f);
        float spec = min(D * fresnel * 0.25f, 6.0f) * u.materialParams.x * shadow * NdotL;

        float3 diffuseTerm = baseColor * (ambient + lightColor * NdotL * shadow);
        float3 specularTerm = lightColor * spec * (0.5f + 0.5f * baseColor);
        result = diffuseTerm + specularTerm;
    }

    // 2. Screen-Space Ray-Marched Reflections (SSR — Point 4 Breakthrough)
    if (u.ssrAndDebugParams.y > 0.5f && u.ssrAndDebugParams.z > 0.01f) {
        float3 R = reflect(-V, N);
        float2 rayDirUV = float2(R.x, -R.y);
        float rayLen = length(rayDirUV);
        if (rayLen > 1e-3f) {
            rayDirUV = (rayDirUV / rayLen) * 0.22f;
            float3 hitColor = float3(0.0f);
            float hitWeight = 0.0f;

            // 14-step hierarchical screen-space depth intersection march
            for (int step = 1; step <= 14; ++step) {
                float fracT = float(step) / 14.0f;
                float2 testUV = uv + rayDirUV * (fracT * fracT * 0.7f + fracT * 0.3f);
                if (testUV.x < 0.01f || testUV.x > 0.99f || testUV.y < 0.01f || testUV.y > 0.99f) {
                    break;
                }
                float sceneDisp = depthTex.sample(s, testUV).r;
                float expectedDisp = disparity + R.z * fracT * 0.25f;
                float depthDelta = sceneDisp - expectedDisp;
                if (depthDelta > -0.02f && depthDelta < 0.14f) {
                    float edgeFade = smoothstep(0.0f, 0.08f, min(min(testUV.x, 1.0f - testUV.x), min(testUV.y, 1.0f - testUV.y)));
                    hitColor = linearColorTex.sample(s, testUV).rgb;
                    hitWeight = edgeFade * (1.0f - fracT * 0.55f);
                    break;
                }
            }

            float fresnelSSR = 0.12f + 0.88f * pow(1.0f - max(dot(N, V), 0.0f), 4.0f);
            float glossFactor = (1.0f - clamp(u.materialParams.y, 0.08f, 0.95f) * 0.7f);
            float ssrMask = clamp(hitWeight * fresnelSSR * glossFactor * u.ssrAndDebugParams.z, 0.0f, 0.75f);
            result = mix(result, result * 0.55f + hitColor * 0.85f, ssrMask);
        }
    }

    // 3. Depth-Aware Atmospheric Aerial Perspective Fog
    float fogStrength = u.materialParams.w;
    if (fogStrength > 0.005f) {
        float farness = pow(1.0f - disparity, 1.7f);
        float fogAmount = clamp(farness * fogStrength, 0.0f, 0.65f);
        float3 fogTint = u.lightColorAndAmbient.rgb * 0.42f + float3(0.10f, 0.13f, 0.18f);
        result = mix(result, fogTint * max(u.lightPosAndIntensity.w * 0.7f, 0.5f), fogAmount);
    }

    outLitTex.write(float4(sanitizeHDR(result), 1.0f), gid);
}

// ============================================================================
// MARK: - Pass 4: Volumetric God Rays (Depth-Occluded Tyndall Light Shafts)
// ============================================================================

kernel void volumetricLightRays(
    texture2d<float, access::sample> inLitTex [[texture(0)]],
    texture2d<float, access::sample> depthTex [[texture(1)]],
    texture2d<float, access::write> outTex [[texture(2)]],
    constant VolumetricUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outTex.get_width();
    uint h = outTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    float3 base = inLitTex.sample(s, uv).rgb;

    constexpr int NUM_SAMPLES = 20;
    float2 deltaUV = (uv - u.lightScreenPos) * (0.85f / float(NUM_SAMPLES));
    float2 marchUV = uv;
    float illuminationDecay = 1.0f;
    float3 godRay = float3(0.0f);

    for (int i = 0; i < NUM_SAMPLES; ++i) {
        marchUV -= deltaUV;
        float2 clampedUV = clamp(marchUV, float2(0.0f), float2(1.0f));
        float d = depthTex.sample(s, clampedUV).r;
        // Background / sky (low disparity) emits shafts; foreground silhouettes occlude them
        float skyEmitter = smoothstep(0.68f, 0.18f, d);
        float3 sampleCol = inLitTex.sample(s, clampedUV).rgb;
        float bright = max(dot(sampleCol, kLuma2020) - 0.35f, 0.0f);
        godRay += sampleCol * (skyEmitter * (0.35f + bright)) * illuminationDecay;
        illuminationDecay *= u.decay;
    }

    float radialFalloff = exp(-length(uv - u.lightScreenPos) * 1.35f);
    float3 finalColor = base + (godRay / float(NUM_SAMPLES)) * u.intensity * (0.45f + 0.85f * radialFalloff);
    outTex.write(float4(sanitizeHDR(finalColor), 1.0f), gid);
}

// ============================================================================
// MARK: - Pass 5: Linear FP16 HDR Bloom (Extract + Separable Blur + Composite)
// ============================================================================

kernel void hdrBloomExtract(
    texture2d<float, access::sample> inTex [[texture(0)]],
    texture2d<float, access::write> outBloomTex [[texture(1)]],
    constant BloomUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outBloomTex.get_width();
    uint h = outBloomTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    float3 c = inTex.sample(s, uv).rgb;

    // Soft-knee HDR threshold curve
    float brightness = max(max(c.r, max(c.g, c.b)), dot(c, kLuma2020));
    float knee = u.threshold * 0.5f + 1e-4f;
    float soft = clamp(brightness - u.threshold + knee, 0.0f, 2.0f * knee);
    soft = (soft * soft) / (4.0f * knee + 1e-4f);
    float contrib = max(soft, brightness - u.threshold) / max(brightness, 1e-4f);
    outBloomTex.write(float4(sanitizeHDR(c * contrib), 1.0f), gid);
}

kernel void hdrBloomBlurAndComposite(
    texture2d<float, access::sample> bloomSrcTex [[texture(0)]],
    texture2d<float, access::sample> baseHDRTex [[texture(1)]],
    texture2d<float, access::write> outTex [[texture(2)]],
    constant BloomUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outTex.get_width();
    uint h = outTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);

    // 9-tap Gaussian directional blur; if u.intensity < 0, acts as horizontal intermediate pass
    const float weights[5] = { 0.227027f, 0.1945946f, 0.1216216f, 0.054054f, 0.016216f };
    float3 blurred = bloomSrcTex.sample(s, uv).rgb * weights[0];
    for (int i = 1; i < 5; ++i) {
        float2 offset = u.texelStep * (float(i) * 1.75f);
        blurred += bloomSrcTex.sample(s, uv + offset).rgb * weights[i];
        blurred += bloomSrcTex.sample(s, uv - offset).rgb * weights[i];
    }

    if (u.intensity < 0.0f) {
        outTex.write(float4(sanitizeHDR(blurred), 1.0f), gid);
    } else {
        float3 base = baseHDRTex.sample(s, uv).rgb;
        outTex.write(float4(sanitizeHDR(base + blurred * u.intensity), 1.0f), gid);
    }
}

// ============================================================================
// MARK: - Pass 6: RIFE v4 HDR Bidirectional Flow Warp & Occlusion Mask Fusion
// ============================================================================

kernel void downsampleHDRForRIFE(
    texture2d<float, access::sample> srcLinearHDRTex [[texture(0)]],
    texture2d<float, access::write> dstSRGB8Tex [[texture(1)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstSRGB8Tex.get_width();
    uint h = dstSRGB8Tex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    float3 lin2020 = sanitizeHDR(srcLinearHDRTex.sample(linSampler, uv).rgb);
    // Compress HDR highlights smoothly into [0, 1] sRGB for RIFE feature extraction
    float3 lin709 = max(rec2020ToRec709(lin2020), 0.0f);
    float3 compressed = lin709 / (1.0f + lin709 * 0.35f);
    float3 srgb = encodeSRGB(clamp(compressed, 0.0f, 1.0f));
    dstSRGB8Tex.write(float4(srgb, 1.0f), gid);
}

kernel void rifeHDRWarpBlend(
    texture2d<float, access::sample> frame0Tex [[texture(0)]],
    texture2d<float, access::sample> frame1Tex [[texture(1)]],
    texture2d<float, access::sample> flowTex [[texture(2)]],   // RGBA16Float: (dx0, dy0, dx1, dy1) normalized UV delta
    texture2d<float, access::sample> maskTex [[texture(3)]],   // R16Float: sigmoid mask in [0, 1]
    texture2d<float, access::write> outFrameTex [[texture(4)]],
    constant RIFEWarpUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outFrameTex.get_width();
    uint h = outFrameTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler linSampler(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);

    if (u.useNeuralFlow != 0) {
        float4 flowUV = flowTex.sample(linSampler, uv);
        float mask = clamp(maskTex.sample(linSampler, uv).r, 0.0f, 1.0f);

        float2 uv0 = clamp(uv + flowUV.xy, float2(0.0f), float2(1.0f));
        float2 uv1 = clamp(uv + flowUV.zw, float2(0.0f), float2(1.0f));

        float3 warped0 = frame0Tex.sample(linSampler, uv0).rgb;
        float3 warped1 = frame1Tex.sample(linSampler, uv1).rgb;
        float3 merged = mix(warped1, warped0, mask);
        outFrameTex.write(float4(sanitizeHDR(merged), 1.0f), gid);
    } else {
        // Local diamond block-matching motion-compensated fallback
        float2 invSize = 1.0f / float2(w, h);
        float3 c0Center = frame0Tex.sample(linSampler, uv).rgb;
        float2 bestFlow = float2(0.0f);
        float bestSAD = 1e9f;

        for (int dy = -2; dy <= 2; ++dy) {
            for (int dx = -2; dx <= 2; ++dx) {
                float2 off = float2(dx, dy) * invSize * 2.5f;
                float3 c1 = frame1Tex.sample(linSampler, uv + off).rgb;
                float sad = dot(abs(c0Center - c1), float3(1.0f)) + length(off) * 0.15f;
                if (sad < bestSAD) {
                    bestSAD = sad;
                    bestFlow = off;
                }
            }
        }
        float3 w0 = frame0Tex.sample(linSampler, clamp(uv + bestFlow * u.timestep, float2(0.0f), float2(1.0f))).rgb;
        float3 w1 = frame1Tex.sample(linSampler, clamp(uv - bestFlow * (1.0f - u.timestep), float2(0.0f), float2(1.0f))).rgb;
        float3 blended = mix(w0, w1, u.timestep);
        outFrameTex.write(float4(sanitizeHDR(blended), 1.0f), gid);
    }
}

// ============================================================================
// MARK: - Pass 7: AMD FidelityFX Super Resolution 1.0 — EASU + RCAS (HDR-Adapted)
// ============================================================================

inline float fsrPerceptualLuma(float3 c) {
    // Reinhard-compressed perceptual luma prevents 1000-nit HDR highlights from skewing edge direction
    float L = 0.5f * c.g + 0.25f * (c.r + c.b);
    return L / (1.0f + L);
}

inline void fsrEasuSet(
    thread float2& dir,
    thread float& len,
    float2 pp,
    bool biS, bool biT, bool biU, bool biV,
    float lA, float lB, float lC, float lD, float lE
) {
    float w = 0.0f;
    if (biS) w = (1.0f - pp.x) * (1.0f - pp.y);
    if (biT) w = pp.x * (1.0f - pp.y);
    if (biU) w = (1.0f - pp.x) * pp.y;
    if (biV) w = pp.x * pp.y;

    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = 1.0f / max(abs(dc), abs(cb));
    lenX = clamp(abs(lD - lB) * lenX, 0.0f, 1.0f);
    lenX *= lenX;
    dir.x += dc * w;

    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = 1.0f / max(abs(ec), abs(ca));
    lenY = clamp(abs(lE - lA) * lenY, 0.0f, 1.0f);
    lenY *= lenY;
    dir.y += ec * w;

    len += (lenX + lenY) * 0.5f * w;
}

inline void fsrEasuTap(
    thread float3& aC,
    thread float& aW,
    float2 off,
    float2 dir,
    float2 len2,
    float lob,
    float clp,
    float3 c
) {
    float2 v;
    v.x = (off.x * dir.x) + (off.y * dir.y);
    v.y = (off.x * (-dir.y)) + (off.y * dir.x);
    v *= len2;
    float d2 = min(dot(v, v), clp);
    // AMD FSR 1.0 fast 2-lobe windowed Lanczos2 polynomial
    float wB = 0.4f * d2 - 1.0f;
    float wA = lob * d2 - 1.0f;
    wB *= wB;
    wA *= wA;
    wB = 1.5625f * wB - 0.5625f;
    float w = wB * wA;
    aC += c * w;
    aW += w;
}

inline float3 fsrLoadClamped(
    texture2d<float, access::read> srcTex,
    int2 base,
    int dx,
    int dy,
    int2 maxCoord
) {
    int2 coord = clamp(base + int2(dx, dy), int2(0), maxCoord);
    return srcTex.read(uint2(coord)).rgb;
}

kernel void fsrEasuHDR(
    texture2d<float, access::read> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant FSREasuUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint dstW = dstTex.get_width();
    uint dstH = dstTex.get_height();
    if (gid.x >= dstW || gid.y >= dstH) return;

    int2 maxCoord = int2(int(srcTex.get_width()) - 1, int(srcTex.get_height()) - 1);

    float2 pp = (float2(gid) + 0.5f) * (u.srcSize * u.invDstSize) - 0.5f;
    float2 fp = floor(pp);
    pp -= fp;
    int2 base = int2(fp);

    // 12-tap FSR 1.0 EASU cross kernel:
    //       b c
    //     e f g h
    //     i j k l
    //       n o
    float3 b = fsrLoadClamped(srcTex, base,  0, -1, maxCoord);
    float3 c = fsrLoadClamped(srcTex, base,  1, -1, maxCoord);
    float3 e = fsrLoadClamped(srcTex, base, -1,  0, maxCoord);
    float3 f = fsrLoadClamped(srcTex, base,  0,  0, maxCoord);
    float3 g = fsrLoadClamped(srcTex, base,  1,  0, maxCoord);
    float3 h = fsrLoadClamped(srcTex, base,  2,  0, maxCoord);
    float3 i = fsrLoadClamped(srcTex, base, -1,  1, maxCoord);
    float3 j = fsrLoadClamped(srcTex, base,  0,  1, maxCoord);
    float3 k = fsrLoadClamped(srcTex, base,  1,  1, maxCoord);
    float3 l = fsrLoadClamped(srcTex, base,  2,  1, maxCoord);
    float3 n = fsrLoadClamped(srcTex, base,  0,  2, maxCoord);
    float3 o = fsrLoadClamped(srcTex, base,  1,  2, maxCoord);

    float bL = fsrPerceptualLuma(b);
    float cL = fsrPerceptualLuma(c);
    float eL = fsrPerceptualLuma(e);
    float fL = fsrPerceptualLuma(f);
    float gL = fsrPerceptualLuma(g);
    float hL = fsrPerceptualLuma(h);
    float iL = fsrPerceptualLuma(i);
    float jL = fsrPerceptualLuma(j);
    float kL = fsrPerceptualLuma(k);
    float lL = fsrPerceptualLuma(l);
    float nL = fsrPerceptualLuma(n);
    float oL = fsrPerceptualLuma(o);

    float2 dir = float2(0.0f);
    float len = 0.0f;
    fsrEasuSet(dir, len, pp, true,  false, false, false, bL, eL, fL, gL, jL);
    fsrEasuSet(dir, len, pp, false, true,  false, false, cL, fL, gL, hL, kL);
    fsrEasuSet(dir, len, pp, false, false, true,  false, fL, iL, jL, kL, nL);
    fsrEasuSet(dir, len, pp, false, false, false, true,  gL, jL, kL, lL, oL);

    float dirR = dot(dir, dir);
    if (dirR < (1.0f / 32768.0f)) {
        dir = float2(1.0f, 0.0f);
    } else {
        dir *= rsqrt(dirR);
    }

    len = len * 0.5f;
    len *= len;
    float stretch = dot(dir, dir) / max(abs(dir.x), abs(dir.y));
    float2 len2 = float2(1.0f + (stretch - 1.0f) * len, 1.0f - 0.5f * len);
    float lob = 0.5f - 0.29f * len;
    float clp = 1.0f / lob;

    // Anti-ringing bounding box of nearest 4 taps (critical for HDR highlights!)
    float3 min4 = min(min(f, g), min(j, k));
    float3 max4 = max(max(f, g), max(j, k));

    float3 aC = float3(0.0f);
    float aW = 0.0f;
    fsrEasuTap(aC, aW, float2( 0.0f, -1.0f) - pp, dir, len2, lob, clp, b);
    fsrEasuTap(aC, aW, float2( 1.0f, -1.0f) - pp, dir, len2, lob, clp, c);
    fsrEasuTap(aC, aW, float2(-1.0f,  0.0f) - pp, dir, len2, lob, clp, e);
    fsrEasuTap(aC, aW, float2( 0.0f,  0.0f) - pp, dir, len2, lob, clp, f);
    fsrEasuTap(aC, aW, float2( 1.0f,  0.0f) - pp, dir, len2, lob, clp, g);
    fsrEasuTap(aC, aW, float2( 2.0f,  0.0f) - pp, dir, len2, lob, clp, h);
    fsrEasuTap(aC, aW, float2(-1.0f,  1.0f) - pp, dir, len2, lob, clp, i);
    fsrEasuTap(aC, aW, float2( 0.0f,  1.0f) - pp, dir, len2, lob, clp, j);
    fsrEasuTap(aC, aW, float2( 1.0f,  1.0f) - pp, dir, len2, lob, clp, k);
    fsrEasuTap(aC, aW, float2( 2.0f,  1.0f) - pp, dir, len2, lob, clp, l);
    fsrEasuTap(aC, aW, float2( 0.0f,  2.0f) - pp, dir, len2, lob, clp, n);
    fsrEasuTap(aC, aW, float2( 1.0f,  2.0f) - pp, dir, len2, lob, clp, o);

    float3 upscaled = clamp(aC / max(aW, 1e-5f), min4, max4);
    dstTex.write(float4(sanitizeHDR(upscaled), 1.0f), gid);
}

// AMD FSR 1.0 Pass 2 — RCAS (Robust Contrast-Adaptive Sharpening, HDR linear domain)
kernel void fsrRcasHDR(
    texture2d<float, access::read> srcTex [[texture(0)]],
    texture2d<float, access::write> dstTex [[texture(1)]],
    constant FSRRcasUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = dstTex.get_width();
    uint h = dstTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    int maxX = int(w) - 1;
    int maxY = int(h) - 1;
    int2 p = int2(gid);

    float3 b = srcTex.read(uint2(p.x, max(p.y - 1, 0))).rgb;
    float3 d = srcTex.read(uint2(max(p.x - 1, 0), p.y)).rgb;
    float3 e = srcTex.read(gid).rgb;
    float3 f = srcTex.read(uint2(min(p.x + 1, maxX), p.y)).rgb;
    float3 hCol = srcTex.read(uint2(p.x, min(p.y + 1, maxY))).rgb;

    // Normalize local dynamic range around local HDR ceiling so >1.0 nits sharpen cleanly without clipping
    float3 mn4 = min(min(b, d), min(f, hCol));
    float3 mx4 = max(max(b, d), max(f, hCol));
    float localPeak = max(max(max(mx4.r, mx4.g), max(mx4.b, max(e.r, max(e.g, e.b)))), 1.0f);

    float bL = fsrPerceptualLuma(b);
    float dL = fsrPerceptualLuma(d);
    float eL = fsrPerceptualLuma(e);
    float fL = fsrPerceptualLuma(f);
    float hL = fsrPerceptualLuma(hCol);

    // High-frequency noise estimation (FSR 1.0 RCAS denoise factor)
    float nz = 0.25f * (bL + dL + fL + hL) - eL;
    float rangeL = max(max(max(bL, dL), max(eL, max(fL, hL))) - min(min(bL, dL), min(eL, min(fL, hL))), 1e-4f);
    nz = clamp(abs(nz) / rangeL, 0.0f, 1.0f);
    nz = (u.enableDenoise != 0) ? (-0.5f * nz + 1.0f) : 1.0f;

    // Exact FSR 1.0 analytical non-clipping lobe limits
    float3 hitMin = min(mn4, e) / max(4.0f * mx4, float3(1e-4f));
    float3 hitMax = (localPeak - max(mx4, e)) / max(4.0f * mn4 - 4.0f * localPeak, float3(-1e6f));
    // note: hitMax denominator is negative, so hitMax <= 0
    float3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-0.1875f, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0f)) * u.sharpnessLobeScale * nz;

    float rcpL = 1.0f / max(4.0f * lobe + 1.0f, 0.25f);
    float3 sharpened = (lobe * (b + d + hCol + f) + e) * rcpL;
    dstTex.write(float4(sanitizeHDR(sharpened), 1.0f), gid);
}

// ============================================================================
// MARK: - Pass 8: Final Output Transfer Encoding (EDR Preview / HLG / PQ / SDR)
// ============================================================================

kernel void linearHDRToOutput(
    texture2d<float, access::sample> processedLinearTex [[texture(0)]],
    texture2d<float, access::sample> originalLinearTex [[texture(1)]],
    texture2d<float, access::write> outTex [[texture(2)]],
    constant OutputEncodeUniforms& u [[buffer(0)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint w = outTex.get_width();
    uint h = outTex.get_height();
    if (gid.x >= w || gid.y >= h) return;

    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(w, h);

    float3 linear2020 = processedLinearTex.sample(s, uv).rgb;
    if (u.enableSplitCompare != 0) {
        if (uv.x < u.splitWipeX) {
            linear2020 = originalLinearTex.sample(s, uv).rgb;
        }
        // Draw crisp thin white/cyan divider line at splitWipeX
        float distToLine = abs(uv.x - u.splitWipeX) * float(w);
        if (distToLine < 1.5f) {
            linear2020 = float3(1.2f, 1.4f, 1.5f);
        }
    }

    float3 encoded;
    if (u.outputTransfer == 0) {
        // Extended Dynamic Range (EDR) Linear Rec.2020 directly to CAMetalLayer (RGBA16Float)
        encoded = linear2020;
    } else if (u.outputTransfer == 1) {
        // 10-bit ITU-R BT.2100 HLG
        encoded = encodeHLG(linear2020, u.peakHeadroom);
    } else if (u.outputTransfer == 2) {
        // 10-bit SMPTE ST.2084 PQ HDR10
        encoded = encodePQ(linear2020);
    } else {
        // SDR Rec.709 with ACES Filmic HDR-to-SDR Tone Mapping
        float3 linear709 = max(rec2020ToRec709(linear2020), 0.0f);
        encoded = encodeSRGB(acesFilmic(linear709));
    }

    outTex.write(float4(encoded, 1.0f), gid);
}
