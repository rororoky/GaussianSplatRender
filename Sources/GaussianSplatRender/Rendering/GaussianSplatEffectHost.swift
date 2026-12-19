import CompositorServices
import Foundation
import GaussianSplatCore
import Metal

struct DepthSplitEntry {
    let effect: any GaussianSplatEffect
    let distance: Float
    let order: Int
}

/// Owns the effect lifecycle for one render session and resolves the generic
/// splat highlight/reveal hooks shared by all effects.
final class GaussianSplatEffectHost {
    private let effects: [any GaussianSplatEffect]
    private let logger: SplatLogger
    private(set) var activeEffects: [any GaussianSplatEffect] = []

    init(effects: [any GaussianSplatEffect], logger: SplatLogger) {
        self.effects = effects
        self.logger = logger
    }

    func prepare(environment: GaussianSplatEffectEnvironment) {
        for effect in effects {
            do {
                try effect.prepare(environment: environment)
                activeEffects.append(effect)
            } catch {
                logger.error(
                    "effect setup failed name=\(String(describing: type(of: effect))) error=\(error.localizedDescription)"
                )
                effect.teardown()
            }
        }
    }

    func teardown() {
        let active = activeEffects
        activeEffects.removeAll()
        for effect in active {
            effect.teardown()
        }
    }

    func encodeUpdate(
        commandBuffer: MTLCommandBuffer,
        frame: GaussianSplatFrameContext
    ) {
        for effect in activeEffects {
            effect.encodeUpdate(commandBuffer: commandBuffer, frame: frame)
        }
    }

    func resolveHighlights(frame: GaussianSplatFrameContext) -> ResolvedSplatHighlights {
        GaussianSplatUniformResolver.resolveHighlights(
            effects: activeEffects,
            frame: frame
        )
    }

    func resolveReveal(frame: GaussianSplatFrameContext) -> ResolvedSplatReveal {
        GaussianSplatUniformResolver.resolveReveal(
            effects: activeEffects,
            frame: frame
        )
    }

    /// Computes scene-depth split planes for this frame. Effects with a split
    /// point are interleaved far-to-near; effects without one are returned in
    /// registration order for the pre-splat fallback pass.
    func depthSplits(
        model: simd_float4x4,
        camera: SplatCamera
    ) -> (
        entries: [DepthSplitEntry],
        unsplit: [any GaussianSplatEffect],
        distances: [Float]
    ) {
        var entries: [DepthSplitEntry] = []
        var unsplit: [any GaussianSplatEffect] = []
        guard !activeEffects.isEmpty else {
            return (entries, unsplit, [])
        }
        for (index, effect) in activeEffects.enumerated()
        where effect.placement == .sceneDepth {
            guard let local = effect.depthSplitLocalPoint else {
                unsplit.append(effect)
                continue
            }
            let world = model * SIMD4<Float>(local.x, local.y, local.z, 1)
            let distance = simd_distance(
                camera.position,
                SIMD3<Float>(world.x, world.y, world.z)
            )
            entries.append(DepthSplitEntry(
                effect: effect,
                distance: distance,
                order: index
            ))
        }
        entries.sort {
            if abs($0.distance - $1.distance) > 1e-4 {
                return $0.distance > $1.distance
            }
            return $0.order < $1.order
        }
        return (entries, unsplit, entries.map(\.distance))
    }
}
