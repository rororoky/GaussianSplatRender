import Foundation
import simd

/// Keep in sync with `SplatHighlightUniform` in GaussianSplatShaders.metal.
struct GaussianSplatHighlightUniform {
    /// xyz: world-space center, w: shell radius.
    var centerRadius = SIMD4<Float>(repeating: 0)
    /// x: width, y: intensity, z: band frequency, w: band phase.
    var shape = SIMD4<Float>(repeating: 0)
    /// xyz: linear additive color, w: alpha boost.
    var colorAlpha = SIMD4<Float>(repeating: 0)
    /// x: band strength.
    var band = SIMD4<Float>(repeating: 0)
}

/// Keep in sync with `Uniforms` in GaussianSplatShaders.metal.
struct GaussianSplatUniforms {
    var viewProjection: simd_float4x4
    var viewMatrix: simd_float4x4
    var model: simd_float4x4
    /// viewMatrix * model, precomputed once per eye.
    var viewModel: simd_float4x4
    /// projection * viewMatrix * model, precomputed once per eye.
    var viewProjectionModel: simd_float4x4
    /// Upper-left 3x3 is viewLinear * modelLinear (scene-local -> view
    /// linear transform), padded to float4x4 for stable alignment.
    var linearA: simd_float4x4
    var cameraWorld: SIMD4<Float>
    var renderSizeFocal: SIMD4<Float>
    var params0: SIMD4<Float>
    var params1: SIMD4<Float>
    var splatCount: UInt32
    var indexedSplatCount: UInt32
    var chunkCount: UInt32
    var indexOffset: UInt32
    /// x: active highlight count (0...2).
    var highlightMeta: SIMD4<Float>
    var highlight0: GaussianSplatHighlightUniform
    var highlight1: GaussianSplatHighlightUniform
    /// xyz: world-space reveal centre, w: visibility radius.
    var revealCenterRadius: SIMD4<Float>
    /// x: softness, y: enabled (0 or 1).
    var revealParams: SIMD4<Float>
}

struct ResolvedSplatHighlights {
    var meta = SIMD4<Float>(repeating: 0)
    var first = GaussianSplatHighlightUniform()
    var second = GaussianSplatHighlightUniform()
}

struct ResolvedSplatReveal {
    var centerRadius = SIMD4<Float>(repeating: 0)
    var params = SIMD4<Float>(repeating: 0)
}

enum GaussianSplatUniformResolver {
    static let maxHighlights = 2

    /// Converts app-supplied highlights into fixed uniform values. Values are
    /// sanitized and capped so a misbehaving effect cannot feed NaNs or
    /// unbounded values into the splat shader.
    static func resolveHighlights(
        effects: [any GaussianSplatEffect],
        frame: GaussianSplatFrameContext
    ) -> ResolvedSplatHighlights {
        var resolved = ResolvedSplatHighlights()
        guard !effects.isEmpty else { return resolved }
        var count = 0
        for effect in effects {
            guard let provider = effect as? any GaussianSplatHighlightingEffect else {
                continue
            }
            for highlight in provider.splatHighlights(frame: frame) {
                guard let uniform = sanitizeHighlight(highlight) else { continue }
                if count == 0 {
                    resolved.first = uniform
                } else if count == 1 {
                    resolved.second = uniform
                } else {
                    resolved.meta.x = Float(count)
                    return resolved
                }
                count += 1
                if count >= maxHighlights { break }
            }
            if count >= maxHighlights { break }
        }
        resolved.meta.x = Float(count)
        return resolved
    }

    static func sanitizeHighlight(
        _ highlight: GaussianSplatHighlight
    ) -> GaussianSplatHighlightUniform? {
        let center = highlight.center
        guard center.x.isFinite, center.y.isFinite, center.z.isFinite,
              highlight.radius.isFinite, highlight.radius > 0,
              highlight.width.isFinite, highlight.width > 0,
              highlight.intensity.isFinite, highlight.intensity > 0 else {
            return nil
        }
        let color = highlight.color
        guard color.x.isFinite, color.y.isFinite, color.z.isFinite,
              highlight.alphaBoost.isFinite,
              highlight.bandFrequency.isFinite,
              highlight.bandPhase.isFinite,
              highlight.bandStrength.isFinite else {
            return nil
        }
        let red = min(max(color.x, 0), 16)
        let green = min(max(color.y, 0), 16)
        let blue = min(max(color.z, 0), 16)
        let alphaBoost = min(max(highlight.alphaBoost, 0), 1)
        if red <= 0 && green <= 0 && blue <= 0 && alphaBoost <= 0 {
            return nil
        }
        var uniform = GaussianSplatHighlightUniform()
        uniform.centerRadius = SIMD4<Float>(
            center.x, center.y, center.z, highlight.radius
        )
        uniform.shape = SIMD4<Float>(
            max(highlight.width, 1e-4),
            min(highlight.intensity, 1024),
            highlight.bandFrequency,
            highlight.bandPhase
        )
        uniform.colorAlpha = SIMD4<Float>(red, green, blue, alphaBoost)
        uniform.band = SIMD4<Float>(
            min(max(highlight.bandStrength, 0), 1),
            0,
            0,
            0
        )
        return uniform
    }

    /// Resolves the first valid app-supplied visibility sphere.
    static func resolveReveal(
        effects: [any GaussianSplatEffect],
        frame: GaussianSplatFrameContext
    ) -> ResolvedSplatReveal {
        let resolved = ResolvedSplatReveal()
        guard !effects.isEmpty else { return resolved }
        for effect in effects {
            guard let provider = effect as? any GaussianSplatRevealEffect,
                  let reveal = provider.splatReveal(frame: frame) else {
                continue
            }
            guard let uniform = sanitizeReveal(reveal) else { continue }
            return uniform
        }
        return resolved
    }

    static func sanitizeReveal(
        _ reveal: GaussianSplatRevealSphere
    ) -> ResolvedSplatReveal? {
        let center = reveal.center
        guard center.x.isFinite, center.y.isFinite, center.z.isFinite,
              reveal.radius.isFinite, reveal.radius >= 0,
              reveal.softness.isFinite else {
            return nil
        }
        var uniform = ResolvedSplatReveal()
        uniform.centerRadius = SIMD4<Float>(
            center.x,
            center.y,
            center.z,
            min(reveal.radius, 1e6)
        )
        uniform.params = SIMD4<Float>(
            min(max(reveal.softness, 0), 1e6),
            1,
            0,
            0
        )
        return uniform
    }
}
