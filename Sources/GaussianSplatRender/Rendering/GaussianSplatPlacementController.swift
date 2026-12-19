import Foundation
import GaussianSplatCore
import QuartzCore
import simd

/// Pure-ish per-frame placement and virtual locomotion integration.
/// Owns the base placement transform and recenter pivot; converts navigation
/// input into the scene-local -> world model matrix.
final class GaussianSplatPlacementController {
    private let navigation: GaussianSplatNavigationController
    private let logger: SplatLogger
    private var baseSceneModel: simd_float4x4?
    private var navigationPivot: SIMD3<Float>?
    private var lastNavigationTime: CFTimeInterval = 0

    init(
        navigation: GaussianSplatNavigationController,
        logger: SplatLogger
    ) {
        self.navigation = navigation
        self.logger = logger
    }

    func update(
        head: simd_float4x4,
        geometry: SplatSceneGeometry,
        placement: GaussianSplatPlacement,
        centerCamera: simd_float4x4,
        now: CFTimeInterval,
        sourceReady: Bool
    ) -> simd_float4x4 {
        if baseSceneModel == nil {
            if case .fixedInterior(let eyeHeight) = placement {
                let model = SplatPlacementSolver.fixedInteriorModel(eyeHeight: eyeHeight)
                baseSceneModel = model
                navigationPivot = SIMD3(
                    head.columns.3.x,
                    head.columns.3.y,
                    head.columns.3.z
                )
                navigation.setScale(1)
                logger.info("scene placement fixedInterior eyeHeight=\(eyeHeight)")
            } else if sourceReady {
                let center = geometry.placementCenter
                let extent = geometry.placementExtent
                let floorY = geometry.placementFloorY
                let walkIn = SplatPlacementSolver.isWalkIn(placementExtent: extent)
                let model = SplatPlacementSolver.automaticModel(
                    head: head,
                    center: center,
                    extent: extent,
                    floorY: floorY,
                    walkIn: walkIn
                )
                baseSceneModel = model
                navigationPivot = SIMD3(
                    head.columns.3.x,
                    head.columns.3.y,
                    head.columns.3.z
                )
                // Default walk-in capture size is 15 m (30 m base * 0.5).
                navigation.setScale(walkIn ? 0.5 : 1.0)
                logger.info(
                    "scene placement walkIn=\(walkIn) extent=\(extent) scale=\(simd_length(model.columns.0.xyz)) center=\(center) floorY=\(floorY)"
                )
            }
        }

        let dt: CFTimeInterval
        if lastNavigationTime == 0 {
            dt = 0
        } else {
            dt = now - lastNavigationTime
        }
        lastNavigationTime = now

        // Steer forward follows where the wearer is currently looking,
        // flattened to the horizontal plane.
        let gazeHorizontal = SIMD3<Float>(
            -centerCamera.columns.2.x,
            0,
            -centerCamera.columns.2.z
        )
        let horizontalForward = simd_length(gazeHorizontal) > 1e-4
            ? simd_normalize(gazeHorizontal)
            : SIMD3<Float>(0, 0, -1)
        var navigationOffset = navigation.advance(
            dt: Float(dt),
            forwardDirection: horizontalForward
        )

        if navigation.consumeRecenter(), sourceReady {
            if case .fixedInterior(let eyeHeight) = placement {
                baseSceneModel = SplatPlacementSolver.fixedInteriorModel(
                    eyeHeight: eyeHeight
                )
                navigationPivot = SIMD3(
                    head.columns.3.x,
                    head.columns.3.y,
                    head.columns.3.z
                )
                navigation.reset()
                navigationOffset = .zero
                logger.info("recentered fixed interior scene")
            } else {
                let center = geometry.placementCenter
                let extent = geometry.placementExtent
                let floorY = geometry.placementFloorY
                let recentered = SplatPlacementSolver.automaticModel(
                    head: head,
                    center: center,
                    extent: extent,
                    floorY: floorY,
                    walkIn: SplatPlacementSolver.isWalkIn(placementExtent: extent)
                )
                baseSceneModel = recentered
                navigationPivot = SIMD3(
                    head.columns.3.x,
                    head.columns.3.y,
                    head.columns.3.z
                )
                navigation.reset()
                navigationOffset = .zero
                logger.info("recentered scene in front of the current head")
            }
        }

        if case .fixedInterior(let eyeHeight) = placement {
            return SplatPlacementSolver.fixedInteriorModel(eyeHeight: eyeHeight)
        }
        guard let baseSceneModel else {
            return matrix_identity_float4x4
        }
        let scale = navigation.currentScale()
        let sceneYaw = navigation.currentSceneYaw()
        let pivot = navigationPivot ?? SIMD3(
            head.columns.3.x,
            head.columns.3.y,
            head.columns.3.z
        )
        // Forward/back translates the scene opposite the virtual heading.
        // Left/right yaws it about the fixed placement pivot. Apply the
        // translation first, so the yaw pivot is the wearer's standing
        // position, not a point that slides with accumulated movement.
        return simd_float4x4(translation: pivot)
            * simd_float4x4(rotationY: sceneYaw)
            * simd_float4x4(translation: -pivot - navigationOffset)
            * simd_float4x4(scale: scale)
            * baseSceneModel
    }
}
