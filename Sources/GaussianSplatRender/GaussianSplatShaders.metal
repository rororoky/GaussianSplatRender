#include <metal_stdlib>
using namespace metal;

// MARK: - GPU data layout
// Keep in sync with SplatGPU in SplatGPUData.swift.
struct SplatGPU {
    packed_float3 position;
    packed_half4 colorOpacity;  // base sRGB rgb, linear opacity
    packed_half3 covA;          // c00, c01, c02 (scene-local)
    packed_half4 covBShape;     // c11, c12, c22, merged-LOD shape
};

// Keep in sync with GPUChunkInfo in SplatGPUData.swift.
struct ChunkInfo {
    device const SplatGPU *splats;
    device const half *sh;
    uint splatCount;
    uint shTriplets;            // coefficient triplets per splat: 0, 3, 8, 15
    uint shDegree;              // cumulative SH degree 0...3
    uint padding;
};

// Keep in sync with ChunkedSplatIndex in SplatGPUData.swift.
struct ChunkedSplatIndex {
    ushort chunkIndex;
    ushort padding;
    uint splatIndex;
};

// Keep in sync with GaussianSplatHighlightUniform in GaussianSplatRenderer.swift.
struct SplatHighlightUniform {
    float4 centerRadius;        // xyz world-space center, w radius
    float4 shape;               // x width, y intensity, z bandFrequency, w bandPhase
    float4 colorAlpha;          // rgb linear additive color, w alpha boost
    float4 band;                // x band strength (0...1)
};

// Keep in sync with GaussianSplatUniforms in GaussianSplatRenderer.swift.
struct Uniforms {
    float4x4 viewProjection;
    float4x4 viewMatrix;
    float4x4 model;
    float4x4 viewModel;              // viewMatrix * model
    float4x4 viewProjectionModel;    // projection * viewMatrix * model
    float4x4 linearA;                // upper-left 3x3 = viewLinear * modelLinear
    float4 cameraWorld;
    float4 renderSizeFocal;     // width, height, focalX, focalY
    float4 params0;             // focalAdjustment, maxStdDev, minAlpha, minPixelRadius
    float4 params1;             // preBlur, 0, 0, 0
    uint splatCount;
    uint indexedSplatCount;
    uint chunkCount;
    uint indexOffset;
    float4 highlightMeta;       // x = active highlight count (0...2)
    SplatHighlightUniform highlight0;
    SplatHighlightUniform highlight1;
    float4 revealCenterRadius;  // xyz world-space reveal centre, w radius
    float4 revealParams;        // x softness, y enabled (0/1)
};

struct UniformsArray {
    Uniforms values[2];
};

// MARK: - Constants

constant const float kSHC1 = 0.4886025119029199;
constant const float kSHC2_0 = 1.0925484305920792;
constant const float kSHC2_1 = -1.0925484305920792;
constant const float kSHC2_2 = 0.31539156525252005;
constant const float kSHC2_3 = -1.0925484305920792;
constant const float kSHC2_4 = 0.5462742152960396;
constant const float kSHC3_0 = -0.5900435899266435;
constant const float kSHC3_1 = 2.890611442640554;
constant const float kSHC3_2 = -0.4570457994644658;
constant const float kSHC3_3 = 0.3731763325901154;
constant const float kSHC3_4 = -0.4570457994644658;
constant const float kSHC3_5 = 1.445305721320277;
constant const float kSHC3_6 = -0.5900435899266435;

// MARK: - Helpers

static float3 srgbToLinear(float3 rgb) {
    float3 high = pow(rgb * 0.9478672986 + 0.055, float3(2.4));
    float3 low = rgb * 0.0773993808;
    return select(high, low, rgb <= float3(0.04045));
}

static float3 evalSH(
    device const half *sh,
    uint base,
    uint degree,
    float3 dir
) {
    float3 result = float3(0.0);
    if (degree == 0u) { return result; }
    device const packed_half3 *coeffs = (device const packed_half3 *)(sh + base);

    // Degree 1: 3 coefficients.
    result -= kSHC1 * dir.y * float3(coeffs[0]);
    result += kSHC1 * dir.z * float3(coeffs[1]);
    result -= kSHC1 * dir.x * float3(coeffs[2]);

    if (degree >= 2u) {
        float xx = dir.x * dir.x;
        float yy = dir.y * dir.y;
        float zz = dir.z * dir.z;
        float xy = dir.x * dir.y;
        float yz = dir.y * dir.z;
        float xz = dir.x * dir.z;
        float xxMinusYy = xx - yy;
        float xxPlusYy = xx + yy;

        result += kSHC2_0 * xy * float3(coeffs[3]);
        result += kSHC2_1 * yz * float3(coeffs[4]);
        result += kSHC2_2 * (2.0 * zz - xxPlusYy) * float3(coeffs[5]);
        result += kSHC2_3 * xz * float3(coeffs[6]);
        result += kSHC2_4 * xxMinusYy * float3(coeffs[7]);

        if (degree >= 3u) {
            float zz4MinusXxYy = 4.0 * zz - xxPlusYy;
            result += kSHC3_0 * dir.y * (3.0 * xx - yy) * float3(coeffs[8]);
            result += kSHC3_1 * xy * dir.z * float3(coeffs[9]);
            result += kSHC3_2 * dir.y * zz4MinusXxYy * float3(coeffs[10]);
            result += kSHC3_3 * dir.z * (2.0 * zz - 3.0 * xxPlusYy) * float3(coeffs[11]);
            result += kSHC3_4 * dir.x * zz4MinusXxYy * float3(coeffs[12]);
            result += kSHC3_5 * dir.z * xxMinusYy * float3(coeffs[13]);
            result += kSHC3_6 * dir.x * (xx - 3.0 * yy) * float3(coeffs[14]);
        }
    }
    return result;
}

struct Varyings {
    float4 position [[position]];
    half2 uv;
    half4 color;            // linear rgb, alpha
    half supportSquared;
    half kernelPower;
    half edgeFade;
};

static Varyings culledSplat() {
    Varyings out;
    out.position = float4(0.0, 0.0, 2.0, 1.0);
    out.uv = half2(0.0);
    out.color = half4(0.0);
    out.supportSquared = 0.0;
    out.kernelPower = 0.0;
    out.edgeFade = 0.0;
    return out;
}

// MARK: - Splat vertex

vertex Varyings splatVertex(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    ushort amplificationID [[amplification_id]],
    device const ChunkInfo *chunkTable [[buffer(0)]],
    constant UniformsArray &uniformsArray [[buffer(1)]],
    constant ChunkedSplatIndex *indices [[buffer(2)]]
) {
    Uniforms u = uniformsArray.values[min(int(amplificationID), 1)];

    // The shared index pattern draws 1024 quads per instance.
    uint splatID = u.indexOffset + instanceID * u.indexedSplatCount + (vertexID >> 2);
    if (splatID >= u.splatCount) { return culledSplat(); }

    ChunkedSplatIndex index = indices[splatID];
    if (index.chunkIndex >= u.chunkCount) { return culledSplat(); }
    ChunkInfo chunk = chunkTable[index.chunkIndex];
    if (index.splatIndex >= chunk.splatCount) { return culledSplat(); }

    SplatGPU splat = chunk.splats[index.splatIndex];
    half alpha = splat.colorOpacity.w;
    float minAlpha = u.params0.z;
    if (!(alpha > 0.0h) || float(alpha) < minAlpha) { return culledSplat(); }

    float3 localPosition = float3(splat.position);
    float4 view4 = u.viewModel * float4(localPosition, 1.0);
    float3 viewCenter = view4.xyz;
    if (viewCenter.z >= -0.0001) { return culledSplat(); }

    float4 clip = u.viewProjectionModel * float4(localPosition, 1.0);
    if (clip.w <= 0.0 || abs(clip.z) >= clip.w) { return culledSplat(); }
    // Early reject for splat centres well outside the view. The margin leaves
    // room for the Gaussian's projected extent; this removes a large share of
    // the radial LOD cut from quad expansion and fragment work.
    float clipMargin = 1.3 * clip.w;
    if (abs(clip.x) > clipMargin || abs(clip.y) > clipMargin) {
        return culledSplat();
    }

    // Optional world-space visibility sphere and spherical highlights supplied
    // by app effects. Evaluate world position once per vertex only when a
    // reveal, a highlight, or view-dependent SH needs it.
    uint highlightCount = uint(u.highlightMeta.x);
    bool revealActive = u.revealParams.y > 0.5;
    bool needsWorld = revealActive || highlightCount > 0u
        || (chunk.shTriplets > 0u && chunk.sh != nullptr);
    float4 world = float4(0.0);
    if (needsWorld) {
        world = u.model * float4(localPosition, 1.0);
    }
    if (revealActive) {
        float radius = u.revealCenterRadius.w;
        float softness = u.revealParams.x;
        float d = distance(world.xyz, u.revealCenterRadius.xyz);
        float fade = softness > 0.0
            ? clamp((radius - d) / softness, 0.0, 1.0)
            : (d < radius ? 1.0 : 0.0);
        if (!(fade > 0.0)) { return culledSplat(); }
        alpha = half(float(alpha) * fade);
        if (!(alpha > 0.0h) || float(alpha) < minAlpha) { return culledSplat(); }
    }

    float highlightAlpha = 0.0;
    float3 highlightColor = float3(0.0);
    if (highlightCount > 0u) {
        for (uint i = 0u; i < highlightCount && i < 2u; ++i) {
            SplatHighlightUniform h = (i == 0u) ? u.highlight0 : u.highlight1;
            float radius = h.centerRadius.w;
            float width = max(h.shape.x, 1e-3);
            float intensity = h.shape.y;
            if (!(radius > 0.0) || !(intensity > 0.0)) { continue; }
            float d = distance(world.xyz, h.centerRadius.xyz);
            float rd = (d - radius) / width;
            float shell = exp(-rd * rd) * intensity;
            if (!(shell > 0.0)) { continue; }
            float bandStrength = clamp(h.band.x, 0.0, 1.0);
            float bands = 1.0 - bandStrength
                + bandStrength * sin(d * h.shape.z + h.shape.w);
            highlightColor += h.colorAlpha.rgb * (shell * bands);
            highlightAlpha += h.colorAlpha.w * shell;
        }
        // Raise alpha before support/edge-fade math so merged-LOD wide
        // kernels stay consistent with the brighter highlight.
        alpha = half(min(float(alpha) + min(highlightAlpha, 1.0), 1.0));
    }

    float2 renderSize = u.renderSizeFocal.xy;
    float2 focal = u.renderSizeFocal.zw;
    float focalAdjustment = u.params0.x;
    float maxStdDev = u.params0.y;
    float minPixelRadius = u.params0.w;

    // Clamp the projected centre to keep the Jacobian bounded for splats near
    // the screen plane (matches the reference rasterizer's 1.3 * tan(fov/2)).
    float invZ = 1.0 / viewCenter.z;
    float2 tanHalfFov = renderSize / max(focal, float2(1e-6));
    float2 limit = 1.3 * tanHalfFov;
    float2 clampedXY = clamp(viewCenter.xy * invZ, -limit, limit) * viewCenter.z;

    // Jacobian rows of the perspective projection.
    float invZ2 = invZ * invZ;
    float3 j0 = float3(focal.x * invZ, 0.0, -focal.x * clampedXY.x * invZ2);
    float3 j1 = float3(0.0, focal.y * invZ, -focal.y * clampedXY.y * invZ2);

    // Scene-local covariance, then view-space transform. A = view * model is
    // precomputed once per eye into uniforms, so only the per-splat J*A
    // projection remains here.
    float3x3 covariance = float3x3(
        float3(splat.covA.x, splat.covA.y, splat.covA.z),
        float3(splat.covA.y, splat.covBShape.x, splat.covBShape.y),
        float3(splat.covA.z, splat.covBShape.y, splat.covBShape.z)
    );
    float4x4 linearA = u.linearA;
    float4 r0w = transpose(linearA) * float4(j0, 0.0);
    float4 r1w = transpose(linearA) * float4(j1, 0.0);

    // Project the covariance: cov2D = (J A) C (J A)^T.
    float3 r0 = r0w.xyz;
    float3 r1 = r1w.xyz;
    float3 cr0 = covariance * r0;
    float3 cr1 = covariance * r1;
    float a = dot(r0, cr0);
    float b = dot(r0, cr1);
    float d = dot(r1, cr1);

    // Pre-blur to match the anti-aliasing of the reference renderer.
    float preBlur = u.params1.x;
    a += preBlur;
    d += preBlur;

    float det = a * d - b * b;
    if (det <= 0.0) { return culledSplat(); }

    // Merged-LOD wide coverage kernel.
    float shape = clamp(float(splat.covBShape.w), 0.0, 1.0);
    float kernelShape = 1.0 + 4.0 * shape;
    float kernelPower = shape > 0.0
        ? exp((kernelShape * kernelShape - 1.0) / 2.718281828459045)
        : 0.0;
    float maximumSupportRadius = maxStdDev + 0.7 * max(kernelShape - 1.0, 0.0);

    float supportRadius = maximumSupportRadius;
    if (minAlpha > 0.0) {
        if (kernelPower > 0.0) {
            supportRadius = min(
                maximumSupportRadius,
                sqrt(max(0.0, 2.0 * log(float(alpha) * kernelPower / minAlpha)))
            );
        } else {
            supportRadius = min(
                maximumSupportRadius,
                sqrt(max(0.0, 2.0 * log(float(alpha) / minAlpha)))
            );
        }
    }

    // Eigenvalues of the 2D covariance.
    float eigenAvg = 0.5 * (a + d);
    float halfDiff = 0.5 * (a - d);
    float eigenDelta = length(float2(halfDiff, b));
    float eigen1 = eigenAvg + eigenDelta;
    float eigen2 = det / max(eigen1, 1e-12);

    float maxProjectedRadius = min(renderSize.x, renderSize.y) * focalAdjustment;
    float scale1 = min(maxProjectedRadius, maximumSupportRadius * sqrt(max(eigen1, 0.0)));
    float scale2 = min(maxProjectedRadius, maximumSupportRadius * sqrt(max(eigen2, 0.0)));
    float supportScale = maximumSupportRadius > 0.0
        ? supportRadius / maximumSupportRadius
        : 0.0;
    float minProjectedRadius = minPixelRadius * focalAdjustment;
    if (scale1 * supportScale < minProjectedRadius &&
        scale2 * supportScale < minProjectedRadius) {
        return culledSplat();
    }

    // Eigenvector basis, avoiding cancellation near either axis.
    float2 v1 = (halfDiff >= 0.0)
        ? float2(eigenDelta + halfDiff, b)
        : float2(b, eigenDelta - halfDiff);
    float v1Length = length(v1);
    v1 = v1Length > 0.0 ? v1 / v1Length : float2(1.0, 0.0);
    float2 v2 = float2(v1.y, -v1.x);
    scale1 *= supportScale;
    scale2 *= supportScale;

    // Corner order matches the shared index pattern:
    // 0=(-1,-1), 1=(-1,+1), 2=(+1,-1), 3=(+1,+1).
    const float2 corners[4] = {
        float2(-1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0, -1.0),
        float2( 1.0,  1.0)
    };
    float2 corner = corners[vertexID & 3u];
    float supportSquared = supportRadius * supportRadius;
    // Edge fade for a wide kernel is constant across the quad, so evaluate it
    // here instead of in the fragment shader (two pow() calls per pixel).
    float edgeFade = 0.0;
    if (kernelPower > 0.0) {
        float edgeKernel = 1.0 - pow(1.0 - exp(-0.5 * supportSquared), kernelPower);
        edgeFade = max(0.0, float(alpha) * edgeKernel - minAlpha)
            / max(1.0 - edgeKernel, 0.001);
    }

    Varyings out;
    out.uv = half2(corner * supportRadius);
    out.supportSquared = half(supportSquared);
    out.kernelPower = half(kernelPower);
    out.edgeFade = half(edgeFade);
    out.color.a = alpha;

    float3 rgb = float3(splat.colorOpacity.rgb);
    if (chunk.shTriplets > 0u) {
        if (chunk.sh != nullptr) {
            float3 dir = normalize(world.xyz - u.cameraWorld.xyz);
            rgb += evalSH(
                chunk.sh,
                index.splatIndex * chunk.shTriplets * 3u,
                chunk.shDegree,
                dir
            );
        }
        rgb = max(rgb, float3(0.0));
        rgb = srgbToLinear(rgb);
    }
    // Both paths are linear here: SH0 was converted at chunk decode time and
    // SH captures just converted above, so add effect highlights in linear.
    rgb += highlightColor;
    // SH0 base colours are converted to linear once at chunk decode time;
    // SH captures still convert after adding their view-dependent terms.
    out.color.rgb = half3(rgb);

    float2 pixelOffset = corner.x * v1 * scale1 + corner.y * v2 * scale2;
    float2 ndcOffset = (2.0 / (renderSize * focalAdjustment)) * pixelOffset;
    float3 ndcCenter = clip.xyz / clip.w;
    float3 ndc = float3(ndcCenter.xy + ndcOffset, ndcCenter.z);
    out.position = float4(ndc.xy * clip.w, clip.z, clip.w);
    return out;
}

// MARK: - Splat fragment

fragment float4 splatFragment(
    Varyings in [[stage_in]],
    constant float &minAlpha [[buffer(0)]]
) {
    half z2 = dot(in.uv, in.uv);
    if (z2 > in.supportSquared) { discard_fragment(); }

    half kernelAlpha = exp(-0.5h * z2);
    half alpha = in.color.a;
    if (in.kernelPower > 0.0h) {
        // Wider merged coverage: 1 - (1 - G)^power, with the vertex-side
        // edge fade applied about the peak.
        kernelAlpha = 1.0h - pow(1.0h - kernelAlpha, in.kernelPower);
        alpha = (in.color.a + in.edgeFade) * kernelAlpha - in.edgeFade;
    } else {
        alpha = in.color.a * kernelAlpha;
    }
    if (float(alpha) < minAlpha) { discard_fragment(); }

    return float4(float3(in.color.rgb) * float(alpha), float(alpha));
}

// MARK: - Constant depth proxy

struct ConstantDepthVaryings {
    float4 position [[position]];
};

vertex ConstantDepthVaryings constantDepthVertex(
    uint vertexID [[vertex_id]],
    constant float2 &depths [[buffer(0)]],
    ushort amplificationID [[amplification_id]]
) {
    const float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    ConstantDepthVaryings out;
    out.position = float4(
        positions[vertexID],
        depths[min(int(amplificationID), 1)],
        1.0
    );
    return out;
}

fragment float4 constantDepthFragment() {
    return float4(0.0);
}

// MARK: - Head-following HUD

struct GaussianSplatHUDVertexOut {
    float4 position [[position]];
    float2 uv;
};

vertex GaussianSplatHUDVertexOut gaussianSplatHUDVertex(
    uint vertexID [[vertex_id]],
    constant float4 &rect [[buffer(0)]],
    constant float &depth [[buffer(1)]],
    ushort amplificationID [[amplification_id]]
) {
    const float2 corners[4] = {
        float2(-1.0, -1.0),
        float2( 1.0, -1.0),
        float2(-1.0,  1.0),
        float2( 1.0,  1.0)
    };
    float2 corner = corners[vertexID];
    GaussianSplatHUDVertexOut out;
    // Reverse-Z: values close to 1 are near. The compositor reprojects the
    // HUD using this depth, so a near-plane HUD stays locked to the head.
    out.position = float4(
        rect.x + corner.x * rect.z,
        rect.y + corner.y * rect.w,
        depth,
        1.0
    );
    out.uv = float2(corner.x * 0.5 + 0.5, 0.5 - corner.y * 0.5);
    return out;
}

fragment float4 gaussianSplatHUDFragment(
    GaussianSplatHUDVertexOut in [[stage_in]],
    texture2d<float> hudTexture [[texture(0)]]
) {
    constexpr sampler hudSampler(
        coord::normalized,
        filter::linear,
        address::clamp_to_edge
    );
    float4 color = hudTexture.sample(hudSampler, in.uv);
    if (color.a < 0.01) { discard_fragment(); }
    return color;
}

// MARK: - Mesh environment layers

// Keep in sync with GaussianMeshGPUVertex / GaussianMeshUniforms /
// GaussianMeshMaterialUniforms in GaussianSplatMeshResources.swift.
struct MeshGPUVertex {
    float3 position;
    float2 uv;
    float4 color;
};

struct MeshUniforms {
    float4x4 viewProjectionModel;
    float4 timeParams;   // x: frame time (seconds)
    float4 sway;         // x amplitude, y frequency, z speed, w phase
};

struct MeshUniformsArray {
    MeshUniforms values[2];
};

struct MeshMaterialUniforms {
    float4 color;        // linear RGBA multiplier
    float4 uvScroll;     // xy: scroll offset, z: premultiplied flag
    float4 emissivePulse; // x: amplitude, y: phase angle, z: emissive flag
};

struct MeshVaryings {
    float4 position [[position]];
    float2 uv;
    float4 color;
};

vertex MeshVaryings meshLayerVertex(
    uint vertexID [[vertex_id]],
    ushort amplificationID [[amplification_id]],
    device const MeshGPUVertex *vertices [[buffer(0)]],
    constant MeshUniformsArray &uniformsArray [[buffer(1)]],
    constant MeshMaterialUniforms &material [[buffer(2)]]
) {
    MeshUniforms u = uniformsArray.values[min(int(amplificationID), 1)];
    MeshGPUVertex v = vertices[vertexID];
    float3 localPosition = v.position;
    if (u.sway.x > 0.0) {
        float weight = clamp(v.uv.y, 0.0, 1.0);
        float phase = u.timeParams.x * u.sway.z
            + (v.position.x + v.position.z) * u.sway.y
            + u.sway.w;
        float offset = sin(phase) * u.sway.x * weight;
        localPosition.x += offset;
        localPosition.z += offset;
    }
    MeshVaryings out;
    out.position = u.viewProjectionModel * float4(localPosition, 1.0);
    out.uv = v.uv + material.uvScroll.xy;
    out.color = v.color;
    return out;
}

inline float3 meshLayerApplyEmissivePulse(float3 rgb, float4 emissivePulse) {
    if (emissivePulse.z > 0.5 && emissivePulse.x > 0.0) {
        // Emissive/HDR breathing: RGB only, before premultiplication, bounded
        // to >= 0 with amplitude clamped to 0...1. Alpha/blending unchanged.
        float pulse = max(
            1.0 + emissivePulse.x * sin(emissivePulse.y),
            0.0
        );
        rgb *= pulse;
    }
    return rgb;
}

inline float4 meshLayerBlendOutput(float3 rgb, float alpha, float premultiplyFlag) {
    if (premultiplyFlag > 0.5) {
        return float4(rgb * alpha, alpha);
    }
    return float4(rgb, 1.0);
}

fragment float4 meshLayerFragment(
    MeshVaryings in [[stage_in]],
    constant MeshMaterialUniforms &material [[buffer(0)]],
    texture2d<float> baseColorTexture [[texture(0)]],
    sampler baseColorSampler [[sampler(0)]]
) {
    float4 texel = baseColorTexture.sample(baseColorSampler, in.uv);
    float3 rgb = meshLayerApplyEmissivePulse(
        material.color.rgb * in.color.rgb * texel.rgb,
        material.emissivePulse
    );
    float alpha = clamp(material.color.a * in.color.a * texel.a, 0.0, 1.0);
    return meshLayerBlendOutput(rgb, alpha, material.uvScroll.z);
}

// MARK: - GMSL v2/v3 stylized Mesh environment layers
//
// Keep in sync with GaussianMeshStylizedGPUVertex /
// GaussianMeshStylizedUniforms / GaussianMeshStylizedUniformsArray /
// GaussianMeshStyleMaterialUniforms in GaussianSplatMeshResources.swift.

struct MeshStylizedGPUVertex {
    float3 position;
    float3 normal;
    float2 uv;
    float4 color;
    float4 style;
};

struct MeshStylizedUniforms {
    float4x4 viewProjectionModel;
    float4x4 worldModel;
    float4 cameraWorld;
    float4 lightDirection; // xyz: world-space unit vector toward key light
    float4 timeParams;     // x: gated Mesh time in seconds
};

struct MeshStylizedUniformsArray {
    MeshStylizedUniforms values[2];
};

struct MeshStyleMaterialUniforms {
    float4 color;         // linear RGBA multiplier
    float4 uvScroll;      // xy: scroll offset, z: premultiplied flag
    float4 emissivePulse; // x: amplitude, y: phase angle, z: emissive flag
    float4 flags;         // x cel, y rim, z alpha-test, w wind
    float4 celParams;     // x threshold low, y threshold high, z alpha cutoff
    float4 celShadow;
    float4 celMid;
    float4 celLit;
    float4 rimColor;
    float4 rimParams;     // x strength, y power
    float4 windParams;    // x amplitude, y frequency rad/m, z speed rad/s, w phase
};

struct MeshStylizedVaryings {
    float4 position [[position]];
    float3 normal;
    float3 worldPosition;
    float3 lightDirection;
    float3 cameraWorld;
    float2 uv;
    float4 color;
    float4 style;
    float time [[flat]];
};

vertex MeshStylizedVaryings meshLayerStylizedVertex(
    uint vertexID [[vertex_id]],
    ushort amplificationID [[amplification_id]],
    device const MeshStylizedGPUVertex *vertices [[buffer(0)]],
    constant MeshStylizedUniformsArray &uniformsArray [[buffer(1)]],
    constant MeshStyleMaterialUniforms &material [[buffer(2)]]
) {
    MeshStylizedUniforms u = uniformsArray.values[min(int(amplificationID), 1)];
    MeshStylizedGPUVertex v = vertices[vertexID];
    float3 localPosition = v.position;
    if (material.flags.w > 0.5 && material.windParams.x > 0.0) {
        float weight = clamp(v.style.x, 0.0, 1.0);
        if (weight > 0.0) {
            // Phase comes from the authored world-space rest position so
            // layers sharing a runtime frame stay spatially coherent after
            // scene alignment transforms.
            float4 restWorld = u.worldModel * float4(v.position, 1.0);
            float spatial = (restWorld.x + restWorld.z) * material.windParams.y
                + material.windParams.w;
            float rest = sin(spatial);
            float wave = sin(u.timeParams.x * material.windParams.z + spatial) - rest;
            float offset = wave * material.windParams.x * weight;
            localPosition.x += offset;
            localPosition.z += offset;
        }
    }
    float4 world = u.worldModel * float4(localPosition, 1.0);
    float3 worldNormal = normalize((u.worldModel * float4(v.normal, 0.0)).xyz);
    MeshStylizedVaryings out;
    out.position = u.viewProjectionModel * float4(localPosition, 1.0);
    out.normal = worldNormal;
    out.worldPosition = world.xyz;
    out.lightDirection = normalize(u.lightDirection.xyz);
    out.cameraWorld = u.cameraWorld.xyz;
    out.uv = v.uv + material.uvScroll.xy;
    out.color = v.color;
    out.style = v.style;
    out.time = u.timeParams.x;
    return out;
}

fragment float4 meshLayerStylizedFragment(
    MeshStylizedVaryings in [[stage_in]],
    constant MeshStyleMaterialUniforms &material [[buffer(0)]],
    texture2d<float> baseColorTexture [[texture(0)]],
    sampler baseColorSampler [[sampler(0)]]
) {
    float4 texel = baseColorTexture.sample(baseColorSampler, in.uv);
    float3 rgb = meshLayerApplyEmissivePulse(
        material.color.rgb * in.color.rgb * texel.rgb,
        material.emissivePulse
    );
    float alpha = clamp(material.color.a * in.color.a * texel.a, 0.0, 1.0);
    if (material.flags.z > 0.5 && alpha < material.celParams.z) {
        discard_fragment();
    }
    if (material.flags.x > 0.5) {
        float3 n = normalize(in.normal);
        float halfLambert = clamp(dot(n, normalize(in.lightDirection)) * 0.5 + 0.5, 0.0, 1.0);
        float biased = clamp(halfLambert + (in.style.w - 0.5), 0.0, 1.0);
        float3 celTint = material.celShadow.rgb;
        celTint = mix(celTint, material.celMid.rgb, step(material.celParams.x, biased));
        celTint = mix(celTint, material.celLit.rgb, step(material.celParams.y, biased));
        rgb *= mix(float3(1.0), celTint, clamp(in.style.z, 0.0, 1.0));
    }
    if (material.flags.y > 0.5) {
        float3 n = normalize(in.normal);
        float3 viewVector = normalize(in.cameraWorld - in.worldPosition);
        float ndv = clamp(dot(n, viewVector), 0.0, 1.0);
        float power = max(material.rimParams.y, 1e-3);
        float rim = pow(1.0 - ndv, power) * material.rimParams.x;
        rim *= clamp(in.style.y, 0.0, 1.0);
        rgb += material.rimColor.rgb * rim;
    }
    return meshLayerBlendOutput(rgb, alpha, material.uvScroll.z);
}

// MARK: - GMSL v3 water Mesh material
//
// Keep in sync with GaussianMeshWaterMaterialUniforms in
// GaussianSplatMeshResources.swift. Water is opaque: a view-angle ramp from
// nearColor to farColor, two opposing scrolling cel ripple bands driven by the
// gated Mesh time passed through MeshStylizedVaryings.time, and baked
// shore/shallow brightening from vertex color alpha (no scene-depth binding,
// no planar reflection, no vertex wave motion).

struct MeshWaterMaterialUniforms {
    float4 color;         // linear RGBA multiplier
    float4 uvScroll;      // xy: scroll offset, z: premultiplied flag
    float4 emissivePulse; // x: amplitude, y: phase angle, z: emissive flag
    float4 rippleScale;   // xy: layer A scale, zw: layer B scale
    float4 flow;          // xy: layer A flow UV/s, zw: layer B flow UV/s
    float4 rippleParams;  // x bandFrequency, y bandSharpness, z contrast, w shallowStrength
    float4 viewRamp;      // x nearGrazing, y farGrazing
    float4 nearColor;
    float4 farColor;
    float4 bandColor;
    float4 shallowColor;
};

inline float meshWaterCelBand(float phase, float sharpness) {
    float wave = sin(phase) * 0.5 + 0.5;
    float edge = max(sharpness, 1e-4);
    return smoothstep(0.5 - edge, 0.5 + edge, wave);
}

fragment float4 meshLayerWaterFragment(
    MeshStylizedVaryings in [[stage_in]],
    constant MeshWaterMaterialUniforms &material [[buffer(0)]],
    texture2d<float> baseColorTexture [[texture(0)]],
    sampler baseColorSampler [[sampler(0)]]
) {
    float4 texel = baseColorTexture.sample(baseColorSampler, in.uv);
    float3 base = material.color.rgb * in.color.rgb * texel.rgb;

    float3 n = normalize(in.normal);
    float3 viewVector = normalize(in.cameraWorld - in.worldPosition);
    float ndv = clamp(dot(n, viewVector), 0.0, 1.0);
    float grazing = 1.0 - ndv;
    float span = max(material.viewRamp.y - material.viewRamp.x, 1e-4);
    float ramp = clamp((grazing - material.viewRamp.x) / span, 0.0, 1.0);
    float3 rampColor = mix(material.nearColor.rgb, material.farColor.rgb, ramp);

    float time = in.time;
    float2 uvA = in.uv * material.rippleScale.xy + material.flow.xy * time;
    float2 uvB = in.uv * material.rippleScale.zw + material.flow.zw * time;
    float frequency = max(material.rippleParams.x, 1e-3);
    float sharpness = max(material.rippleParams.y, 1e-4);
    float phaseA = (uvA.x + uvA.y) * 6.2831853 * frequency;
    float phaseB = (uvB.x - uvB.y) * 6.2831853 * frequency;
    float rippleA = meshWaterCelBand(phaseA, sharpness);
    float rippleB = meshWaterCelBand(phaseB, sharpness);
    float ripple = max(rippleA, rippleB);

    float3 rgb = base * rampColor;
    rgb = mix(
        rgb,
        rgb + material.bandColor.rgb,
        ripple * clamp(material.rippleParams.z, 0.0, 1.0)
    );
    float shoreMask = clamp(in.color.a, 0.0, 1.0);
    rgb += material.shallowColor.rgb * (shoreMask * max(material.rippleParams.w, 0.0));
    rgb = meshLayerApplyEmissivePulse(rgb, material.emissivePulse);
    return meshLayerBlendOutput(rgb, 1.0, material.uvScroll.z);
}

// MARK: - GMSL v3 shell-lawn Mesh material
//
// Keep in sync with GaussianMeshLawnMaterialUniforms in
// GaussianSplatMeshResources.swift. The mesh is drawn with shellCount
// instances; each shell extrudes along the vertex normal and samples the same
// tileable RGBA grass texture. Wind is gated by Mesh time and returns to the
// authored rest pose at t = 0.

struct MeshLawnMaterialUniforms {
    float4 color;         // linear RGBA multiplier
    float4 uvScroll;      // xy: scroll offset, z: premultiplied flag
    float4 emissivePulse; // x: amplitude, y: phase angle, z: emissive flag
    float4 shellParams;   // x shellCount, y shellHeight, z alphaCutoff, w topDensity
    float4 rootColor;
    float4 tipColor;
    float4 tileScale;     // xy tileScale, z windHeightWeight
    float4 windParams;    // x amplitude, y frequency rad/m, z speed rad/s, w phase
};

struct MeshLawnVaryings {
    float4 position [[position]];
    float3 normal;
    float3 worldPosition;
    float2 uv;
    float4 color;
    float4 style;
    float2 shellParams;   // x gradient 0...1 (root to tip), y height fraction (0...1]
};

vertex MeshLawnVaryings meshLayerLawnVertex(
    uint vertexID [[vertex_id]],
    uint instanceID [[instance_id]],
    ushort amplificationID [[amplification_id]],
    device const MeshStylizedGPUVertex *vertices [[buffer(0)]],
    constant MeshStylizedUniformsArray &uniformsArray [[buffer(1)]],
    constant MeshLawnMaterialUniforms &material [[buffer(2)]]
) {
    MeshStylizedUniforms u = uniformsArray.values[min(int(amplificationID), 1)];
    MeshStylizedGPUVertex v = vertices[vertexID];
    float shellCount = max(material.shellParams.x, 1.0);
    float shellIndex = float(instanceID);
    float heightFraction = clamp((shellIndex + 1.0) / shellCount, 0.0, 1.0);
    float gradient = shellCount > 1.0
        ? clamp(shellIndex / (shellCount - 1.0), 0.0, 1.0)
        : 1.0;

    float3 localPosition = v.position
        + normalize(v.normal) * (material.shellParams.y * heightFraction);
    if (material.windParams.x > 0.0) {
        float weight = pow(
            clamp(heightFraction, 0.0, 1.0),
            max(material.tileScale.z, 0.0)
        );
        if (weight > 0.0) {
            float4 restWorld = u.worldModel * float4(v.position, 1.0);
            float spatial = (restWorld.x + restWorld.z) * material.windParams.y
                + material.windParams.w;
            float wave = sin(u.timeParams.x * material.windParams.z + spatial)
                - sin(spatial);
            float offset = wave * material.windParams.x * weight;
            localPosition.x += offset;
            localPosition.z += offset;
        }
    }

    float4 world = u.worldModel * float4(localPosition, 1.0);
    float3 worldNormal = normalize((u.worldModel * float4(v.normal, 0.0)).xyz);
    MeshLawnVaryings out;
    out.position = u.viewProjectionModel * float4(localPosition, 1.0);
    out.normal = worldNormal;
    out.worldPosition = world.xyz;
    out.uv = v.uv * material.tileScale.xy + material.uvScroll.xy;
    out.color = v.color;
    out.style = v.style;
    out.shellParams = float2(gradient, heightFraction);
    return out;
}

fragment float4 meshLayerLawnFragment(
    MeshLawnVaryings in [[stage_in]],
    constant MeshLawnMaterialUniforms &material [[buffer(0)]],
    texture2d<float> baseColorTexture [[texture(0)]],
    sampler baseColorSampler [[sampler(0)]]
) {
    float4 texel = baseColorTexture.sample(baseColorSampler, in.uv);
    float gradient = clamp(in.shellParams.x, 0.0, 1.0);
    float3 grass = mix(material.rootColor.rgb, material.tipColor.rgb, gradient);
    float3 rgb = material.color.rgb * in.color.rgb * grass * texel.rgb;
    rgb = meshLayerApplyEmissivePulse(rgb, material.emissivePulse);

    float alpha = clamp(material.color.a * in.color.a * texel.a, 0.0, 1.0);
    alpha *= mix(1.0, clamp(material.shellParams.w, 0.0, 1.0), gradient);
    if (alpha < material.shellParams.z) {
        discard_fragment();
    }
    return float4(rgb, 1.0);
}

// MARK: - Stereo post processing
//
// Offscreen scene colour/depth are per-eye texture-array slices. Every
// fullscreen pass selects the eye slice from amplification_id (never an
// explicit render-target or viewport index) and emits a vertex-amplified draw
// in the layered pass.

struct PostFullscreenOut {
    float4 position [[position]];
    float2 uv;
    uint eye [[flat]];
};

vertex PostFullscreenOut postFullscreenVertex(
    uint vertexID [[vertex_id]],
    ushort amplificationID [[amplification_id]]
) {
    const float2 positions[3] = {
        float2(-1.0, -1.0),
        float2( 3.0, -1.0),
        float2(-1.0,  3.0)
    };
    const float2 uvs[3] = {
        float2(0.0, 1.0),
        float2(2.0, 1.0),
        float2(0.0, -1.0)
    };
    PostFullscreenOut out;
    out.position = float4(positions[vertexID], 0.0, 1.0);
    out.uv = uvs[vertexID];
    out.eye = uint(min(amplificationID, ushort(1)));
    return out;
}

// Keep in sync with GaussianSplatPostBloomUniforms in
// GaussianSplatPostResources.swift.
struct PostBloomUniforms {
    float4 params; // x threshold, y extract (1/0), z sourceTexelW, w sourceTexelH
};

fragment float4 postBloomFragment(
    PostFullscreenOut in [[stage_in]],
    texture2d_array<float> source [[texture(0)]],
    constant PostBloomUniforms &u [[buffer(0)]]
) {
    constexpr sampler linearSampler(
        coord::normalized,
        filter::linear,
        address::clamp_to_edge
    );
    float threshold = max(u.params.x, 0.0);
    bool extract = u.params.y > 0.5;
    float2 texel = max(u.params.zw, float2(1e-5));
    float3 sum = float3(0.0);
    float weightSum = 0.0;
    // 9-tap tent downsample/blur, simultaneous per eye through the array slice.
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            float2 offset = float2(float(x), float(y)) * texel;
            float weight = (x == 0 ? 2.0 : 1.0) * (y == 0 ? 2.0 : 1.0);
            float3 c = source.sample(linearSampler, in.uv + offset, in.eye).rgb;
            if (extract) {
                float brightness = max(c.r, max(c.g, c.b));
                float contribution = max(brightness - threshold, 0.0)
                    / max(brightness, 1e-4);
                c *= contribution;
            }
            sum += c * weight;
            weightSum += weight;
        }
    }
    return float4(sum / max(weightSum, 1e-4), 1.0);
}

// Keep in sync with GaussianSplatPostEyeUniforms /
// GaussianSplatPostCompositeEyeUniforms / GaussianSplatPostColorUniforms in
// GaussianSplatPostResources.swift.
struct PostEyeUniforms {
    float4x4 inverseViewProjection;
    float4 cameraWorld;
};

struct PostCompositeEyeUniforms {
    PostEyeUniforms eyes[2];
};

struct PostColorUniforms {
    float4 color;    // x exposure, y contrast, z saturation, w bloomIntensity
    float4 fog;      // x fogDensity, yzw unused
    float4 fogColor; // rgb linear fog colour
};

fragment float4 postCompositeFragment(
    PostFullscreenOut in [[stage_in]],
    constant PostCompositeEyeUniforms &eyeUniforms [[buffer(0)]],
    constant PostColorUniforms &colorUniforms [[buffer(1)]],
    texture2d_array<float> sceneColor [[texture(0)]],
    depth2d_array<float> sceneDepth [[texture(1)]],
    texture2d_array<float> bloom0 [[texture(2)]],
    texture2d_array<float> bloom1 [[texture(3)]],
    texture2d_array<float> bloom2 [[texture(4)]]
) {
    constexpr sampler linearSampler(
        coord::normalized,
        filter::linear,
        address::clamp_to_edge
    );
    constexpr sampler depthSampler(
        coord::normalized,
        filter::nearest,
        address::clamp_to_edge
    );
    uint eye = min(in.eye, 1u);
    // Both the offscreen scene and the drawable share the compositor's
    // physical pixel layout; this pass renders at physical viewport size with
    // no rate map and copies physical pixels one-to-one.
    float2 sourceUV = in.uv;
    float3 rgb = sceneColor.sample(linearSampler, sourceUV, eye).rgb;
    float depth = sceneDepth.sample(depthSampler, sourceUV, eye);

    float2 ndc = float2(in.uv.x * 2.0 - 1.0, 1.0 - in.uv.y * 2.0);
    PostEyeUniforms eyeData = eyeUniforms.eyes[eye];
    float4 world4 = eyeData.inverseViewProjection * float4(ndc, depth, 1.0);
    float invW = abs(world4.w) > 1e-6 ? 1.0 / world4.w : 0.0;
    float3 world = world4.xyz * invW;
    float viewDistance = distance(world, eyeData.cameraWorld.xyz);
    float fogFactor = clamp(
        1.0 - exp(-max(colorUniforms.fog.x, 0.0) * viewDistance),
        0.0,
        1.0
    );

    float3 bloom = bloom0.sample(linearSampler, sourceUV, eye).rgb * 0.50
        + bloom1.sample(linearSampler, sourceUV, eye).rgb * 0.32
        + bloom2.sample(linearSampler, sourceUV, eye).rgb * 0.18;
    float exposure = max(colorUniforms.color.x, 0.0);
    rgb = max(rgb * exposure + bloom * colorUniforms.color.w, 0.0);
    rgb = mix(rgb, colorUniforms.fogColor.rgb * exposure, fogFactor);

    // Filmic tonemap (ACES-style fit) into display-linear range.
    float3 x = rgb;
    rgb = (x * (2.51 * x + 0.03)) / max(x * (2.43 * x + 0.59) + 0.14, 1e-5);
    rgb = clamp(rgb, 0.0, 1.0);
    rgb = (rgb - 0.5) * colorUniforms.color.y + 0.5;
    float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    rgb = mix(float3(luma), rgb, colorUniforms.color.z);
    return float4(clamp(rgb, 0.0, 1.0), 1.0);
}
