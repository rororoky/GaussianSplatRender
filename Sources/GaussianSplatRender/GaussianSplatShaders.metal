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

// MARK: - GMSL v3 procedural noise helpers

// Deterministic Blender-like 3D value-noise FBM approximation. Output is
// normalized to 0...1 with ~0.5 mean; detail is the rounded octave count
// above the base octave and roughness is the per-octave amplitude falloff.
static float meshHash31(float3 p) {
    p = fract(p * float3(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yzx + 33.33);
    return fract((p.x + p.y) * p.z);
}

static float meshValueNoise(float3 p) {
    float3 cell = floor(p);
    float3 f = fract(p);
    float3 u = f * f * (3.0 - 2.0 * f);
    float n000 = meshHash31(cell + float3(0.0, 0.0, 0.0));
    float n100 = meshHash31(cell + float3(1.0, 0.0, 0.0));
    float n010 = meshHash31(cell + float3(0.0, 1.0, 0.0));
    float n110 = meshHash31(cell + float3(1.0, 1.0, 0.0));
    float n001 = meshHash31(cell + float3(0.0, 0.0, 1.0));
    float n101 = meshHash31(cell + float3(1.0, 0.0, 1.0));
    float n011 = meshHash31(cell + float3(0.0, 1.0, 1.0));
    float n111 = meshHash31(cell + float3(1.0, 1.0, 1.0));
    float nx00 = mix(n000, n100, u.x);
    float nx10 = mix(n010, n110, u.x);
    float nx01 = mix(n001, n101, u.x);
    float nx11 = mix(n011, n111, u.x);
    float nxy0 = mix(nx00, nx10, u.y);
    float nxy1 = mix(nx01, nx11, u.y);
    return mix(nxy0, nxy1, u.z);
}

static float meshNoiseFBM(float3 p, float detail, float roughness) {
    int octaves = 1 + int(round(clamp(detail, 0.0, 6.0)));
    float persistence = clamp(roughness, 0.0, 1.0);
    float sum = 0.0;
    float amplitude = 1.0;
    float normalization = 0.0;
    float frequency = 1.0;
    for (int octave = 0; octave < 8; ++octave) {
        if (octave >= octaves) { break; }
        sum += amplitude * meshValueNoise(p * frequency);
        normalization += amplitude;
        amplitude *= persistence;
        frequency *= 2.0;
    }
    return clamp(sum / max(normalization, 1e-5), 0.0, 1.0);
}

static float meshEase01(float t) {
    t = clamp(t, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

static float meshEaseRampScalar(float x, float low, float high) {
    if (!(high > low)) {
        return x >= high ? 1.0 : 0.0;
    }
    return meshEase01((x - low) / (high - low));
}

// Five-stop Blender EASE ColorRamp; `stops.xyzw` are the first four stop
// positions and the fifth stop is stops.x + 1.0 (0.0 -> 1.0 reference ramp).
static float3 meshEaseRamp5(
    float x,
    float4 stops,
    float3 c0,
    float3 c1,
    float3 c2,
    float3 c3,
    float3 c4
) {
    x = clamp(x, 0.0, 1.0);
    if (x < stops.y) {
        return mix(c0, c1, meshEase01((x - stops.x) / max(stops.y - stops.x, 1e-5)));
    }
    if (x < stops.z) {
        return mix(c1, c2, meshEase01((x - stops.y) / max(stops.z - stops.y, 1e-5)));
    }
    if (x < stops.w) {
        return mix(c2, c3, meshEase01((x - stops.z) / max(stops.w - stops.z, 1e-5)));
    }
    return mix(c3, c4, meshEase01((x - stops.w) / max(stops.x + 1.0 - stops.w, 1e-5)));
}

// MARK: - GMSL v3 v21 water Mesh material
//
// Keep in sync with GaussianMeshWaterMaterialUniforms in
// GaussianSplatMeshResources.swift. Pure procedural, view-independent v21
// five-layer lake: L1 shoreT depth gradient, L1b static lakebed mottle,
// L2 additive crest lines, L4 cyan/blue-white glints, L5 shore/crest foam,
// and an opaque/discard cut at shoreT > alphaCutoff. Ripples radiate as
// concentric polar rings around `origin`, expressed in the same render-space
// XZ as `worldPosition` (after `worldModel`/layer alignment). In the
// Hero-aligned progressive scene the viewport/wearer sits at local surface
// XZ (0, 0); do not store its unaligned runtime camera XZ there. The phase
// `K * (r - speed * t)` makes radii grow outward from `origin` over time
// with cylindrical wave noise; a near-to-far ripple fade calms the lake
// before the island/far shore so distant moire is suppressed. Gated Mesh
// time keeps t = 0 as the authored static frame. No texture, scene depth,
// Fresnel or planar reflection is used.

struct MeshWaterMaterialUniforms {
    float4 color;         // linear RGBA multiplier
    float4 uvScroll;      // xy: scroll offset, z: premultiplied flag
    float4 emissivePulse; // x: amplitude, y: phase angle, z: emissive flag
    float4 params0;       // x K, y curv, z speed, w originX
    float4 params1;       // x originZ, y shoreFoam low, z shoreFoam high, w shoreFoamNoiseOffset
    float4 params2;       // x crestFoam low, y crestFoam high, z foamMix, w goldNoise low
    float4 params3;       // x goldNoise high, y goldWave low, z goldWave high, w lakebedRange low
    float4 params4;       // x lakebedRange high, y lakebedStrength, z crestAdd, w alphaCutoff
    float4 params5;       // x waveNoiseScale, y lakebedNoiseScale, z goldNoiseScale, w reserved
    float4 l1Color0;
    float4 l1Color1;
    float4 l1Color2;
    float4 l1Color3;
    float4 l1Color4;
    float4 lakebedColor0;
    float4 lakebedColor1;
    float4 crestColor0;
    float4 crestColor1;
    float4 crestColor2;
    float4 crestColor3;
    float4 crestColor4;
    float4 goldColor;
    float4 foamColor;
};

fragment float4 meshLayerWaterFragment(
    MeshStylizedVaryings in [[stage_in]],
    constant MeshWaterMaterialUniforms &material [[buffer(0)]]
) {
    // Render/world XZ minus the radial origin, both in the same space as
    // in.worldPosition after layer alignment; the Hero-aligned viewport sits
    // at local XZ (0, 0). Phase K * (r - speed * t) makes radii grow outward
    // from the origin (shore/near viewport toward the island/far shore).
    float2 origin = float2(material.params0.w, material.params1.x);
    float2 p = in.worldPosition.xz - origin;
    float r = length(p);
    float theta = atan2(p.y, p.x);
    float ud = r - material.params0.z * in.time;
    float phase = material.params0.x * ud + material.params0.y * sin(3.0 * theta + 0.7);
    // Near-to-far attenuation: full ripples within 14 m, calm by 48 m.
    float rippleFade = 1.0 - smoothstep(14.0, 48.0, r);

    // Wave noise sampled on the co-moving cylinder (r=1.6, 3.5 rad, 0.9 angular).
    float3 cylinder = float3(
        1.6 * cos(3.5 * ud),
        1.6 * sin(3.5 * ud),
        0.9 * sin(2.0 * theta + 0.5)
    );
    float waveNoise = meshNoiseFBM(
        cylinder * material.params5.x, 2.0, 0.6
    );
    float n1 = mix(
        -1.1,
        1.1,
        clamp((waveNoise - 0.3) / 0.4, 0.0, 1.0)
    );
    n1 *= mix(0.35, 1.0, rippleFade);
    float rawWave01 = 0.5 * sin(phase + n1) + 0.5;
    // Calm baseline 0.40 sits below crest (0.55) and glint (0.45) gates.
    float wave01 = mix(0.40, rawWave01, rippleFade);
    float shoreT = clamp(in.color.a, 0.0, 1.0);
    if (shoreT > material.params4.w) {
        discard_fragment();
    }

    // L1 five-stop shoreT depth gradient (stops 0, 0.3, 0.62, 0.85, 1.0).
    float3 l1 = meshEaseRamp5(
        shoreT,
        float4(0.0, 0.3, 0.62, 0.85),
        material.l1Color0.rgb,
        material.l1Color1.rgb,
        material.l1Color2.rgb,
        material.l1Color3.rgb,
        material.l1Color4.rgb
    );

    // L1b static lakebed mottle visible only in shallow water.
    float3 localXZ = float3(p.x, p.y, 0.0);
    float lakebedNoise = meshNoiseFBM(
        localXZ * material.params5.y, 2.0, 0.5
    );
    float3 lakebed = mix(
        material.lakebedColor0.rgb,
        material.lakebedColor1.rgb,
        meshEase01(lakebedNoise)
    );
    float lakebedLow = material.params3.w;
    float lakebedHigh = material.params4.x;
    float lakebedMask = clamp(
        (shoreT - lakebedLow) / max(lakebedHigh - lakebedLow, 1e-5),
        0.0,
        1.0
    ) * material.params4.y;
    float3 base = mix(l1, lakebed, lakebedMask);

    // L2 additive crest lines (stops 0, 0.55, 0.78, 0.92, 1.0).
    float3 crest = meshEaseRamp5(
        wave01,
        float4(0.0, 0.55, 0.78, 0.92),
        material.crestColor0.rgb,
        material.crestColor1.rgb,
        material.crestColor2.rgb,
        material.crestColor3.rgb,
        material.crestColor4.rgb
    );
    float3 rgb = base + material.params4.z * crest;

    // L4 static cyan/blue-white glints, gated by wave01, faded far, mixed twice around foam.
    float goldNoiseValue = meshNoiseFBM(
        localXZ * material.params5.z, 1.0, 0.5
    );
    float goldNoiseMask = clamp(
        (goldNoiseValue - material.params2.w)
            / max(material.params3.x - material.params2.w, 1e-5),
        0.0,
        1.0
    );
    float goldWaveMask = clamp(
        (wave01 - material.params3.y)
            / max(material.params3.z - material.params3.y, 1e-5),
        0.0,
        1.0
    );
    float goldMask = goldNoiseMask * goldWaveMask;
    goldMask *= rippleFade;
    rgb = mix(rgb, material.goldColor.rgb, goldMask);

    // L5 shore/crest foam union (MAXIMUM), semi-transparent mix.
    float shoreFoam = meshEaseRampScalar(
        shoreT + material.params1.w * n1,
        material.params1.y,
        material.params1.z
    );
    float crestFoam = meshEaseRampScalar(
        wave01,
        material.params2.x,
        material.params2.y
    );
    float foamMask = max(shoreFoam, crestFoam);
    rgb = mix(rgb, material.foamColor.rgb, material.params2.z * foamMask);
    rgb = mix(rgb, material.goldColor.rgb, goldMask);

    rgb *= material.color.rgb;
    rgb = meshLayerApplyEmissivePulse(rgb, material.emissivePulse);
    return float4(rgb, 1.0);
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

// MARK: - GMSL v3 grass_ground Mesh material
//
// Keep in sync with GaussianMeshGrassGroundMaterialUniforms in
// GaussianSplatMeshResources.swift. Textured opaque hand-painted carpet with
// the v21 wind band: phase = dot(world.xz, W) * 1.3 - t * 1.2566371 (5 s
// loop), band = easeRamp(wave01; 0.55..0.95) * gust(noiseFBM(world.xz;
// scale 0.85, detail 1, roughness 0.5) mapped 0.3..0.7 -> 0.55..1.0), and
// output = texture * mix(1, bandColor.rgb, band) * materialColor. Uses the
// stylized vertex shader for world position and gated Mesh time (t=0 rest).

struct MeshGrassGroundMaterialUniforms {
    float4 color;         // linear RGBA multiplier
    float4 uvScroll;      // xy: scroll offset, z: premultiplied flag
    float4 emissivePulse; // x: amplitude, y: phase angle, z: emissive flag
    float4 bandColor;     // rgb wind-band multiplier end color, w unused
};

fragment float4 meshLayerGrassGroundFragment(
    MeshStylizedVaryings in [[stage_in]],
    constant MeshGrassGroundMaterialUniforms &material [[buffer(0)]],
    texture2d<float> baseColorTexture [[texture(0)]],
    sampler baseColorSampler [[sampler(0)]]
) {
    const float2 wind = float2(0.9271839, 0.3746066);
    float2 p = in.worldPosition.xz;
    float u = dot(p, wind);
    float wave01 = 0.5 * sin(u * 1.3 - in.time * 1.2566371) + 0.5;
    float bandMask = meshEaseRampScalar(wave01, 0.55, 0.95);
    float gustNoise = meshNoiseFBM(float3(p.x, p.y, 0.0) * 0.85, 1.0, 0.5);
    float gust = mix(
        0.55,
        1.0,
        clamp((gustNoise - 0.3) / 0.4, 0.0, 1.0)
    );
    float band = bandMask * gust;
    float3 mult = mix(float3(1.0), material.bandColor.rgb, band);

    float4 texel = baseColorTexture.sample(baseColorSampler, in.uv);
    float3 rgb = material.color.rgb * texel.rgb * mult;
    rgb = meshLayerApplyEmissivePulse(rgb, material.emissivePulse);
    return meshLayerBlendOutput(
        rgb,
        clamp(material.color.a * texel.a, 0.0, 1.0),
        material.uvScroll.z
    );
}

// MARK: - GMSL v3 grass_blades Mesh material
//
// Keep in sync with GaussianMeshGrassBladesMaterialUniforms in
// GaussianSplatMeshResources.swift. Opaque untextured blade geometry: vertex
// color carries the baked root->tip gradient, style.x carries blade height in
// metres (normalized u8; 0..1 m) and style.y the wind weight (0 byte = default
// 1.0). Vertex wind uses the v21 GN_BladeWind formula on rest world XZ:
// phase = 2.6*dot(world.xz, W) - 0.8*pi*t, wave = sin(phase) + 0.3*sin(2.3*
// phase + 1.7), bend = (wave + 1) / 2 (unclamped), offset along +W =
// (bend(t) - bend(0)) * 7.0 * height * 0.055 * windWeight so t = 0 returns
// the authored rest pose. Fragment multiplies vertex color by a subtle
// world-space noise (scale 9, detail 1, roughness 0.5 mapped 0.35..0.65 ->
// 0.92..1.04) and materialColor.

struct MeshGrassBladesMaterialUniforms {
    float4 color;         // linear RGBA multiplier
    float4 uvScroll;      // xy: scroll offset, z: premultiplied flag
    float4 emissivePulse; // x: amplitude, y: phase angle, z: emissive flag
};

struct MeshGrassBladesVaryings {
    float4 position [[position]];
    float3 worldPosition;
    float4 color;
};

vertex MeshGrassBladesVaryings meshLayerGrassBladesVertex(
    uint vertexID [[vertex_id]],
    ushort amplificationID [[amplification_id]],
    device const MeshStylizedGPUVertex *vertices [[buffer(0)]],
    constant MeshStylizedUniformsArray &uniformsArray [[buffer(1)]],
    constant MeshGrassBladesMaterialUniforms &material [[buffer(2)]]
) {
    MeshStylizedUniforms u = uniformsArray.values[min(int(amplificationID), 1)];
    MeshStylizedGPUVertex v = vertices[vertexID];
    float3 localPosition = v.position;
    float4 restWorld = u.worldModel * float4(v.position, 1.0);

    float heightMetres = clamp(v.style.x, 0.0, 1.0);
    float windWeight = v.style.y > 0.0 ? clamp(v.style.y, 0.0, 1.0) : 1.0;
    float restPhase = 2.4106779 * restWorld.x + 0.9739771 * restWorld.z;
    float phase = restPhase - 2.5132742 * u.timeParams.x;
    float wave = sin(phase) + 0.30 * sin(2.3 * phase + 1.7);
    float restWave = sin(restPhase) + 0.30 * sin(2.3 * restPhase + 1.7);
    float bend = (wave + 1.0) * 0.5;
    float restBend = (restWave + 1.0) * 0.5;
    float offset = (bend - restBend) * (7.0 * heightMetres) * 0.055 * windWeight;
    localPosition.x += offset * 0.9271839;
    localPosition.z += offset * 0.3746066;

    MeshGrassBladesVaryings out;
    out.position = u.viewProjectionModel * float4(localPosition, 1.0);
    out.worldPosition = (u.worldModel * float4(localPosition, 1.0)).xyz;
    out.color = v.color;
    return out;
}

fragment float4 meshLayerGrassBladesFragment(
    MeshGrassBladesVaryings in [[stage_in]],
    constant MeshGrassBladesMaterialUniforms &material [[buffer(0)]]
) {
    float shadeNoise = meshNoiseFBM(in.worldPosition * 9.0, 1.0, 0.5);
    float shade = mix(
        0.92,
        1.04,
        clamp((shadeNoise - 0.35) / 0.30, 0.0, 1.0)
    );
    float3 rgb = material.color.rgb * in.color.rgb * shade;
    rgb = meshLayerApplyEmissivePulse(rgb, material.emissivePulse);
    return meshLayerBlendOutput(rgb, 1.0, material.uvScroll.z);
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
