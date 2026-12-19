import Foundation
import simd

/// Axis-aligned scene-local bounds in metres.
package struct SplatBounds: Sendable, Equatable {
    package var min: SIMD3<Float>
    package var max: SIMD3<Float>

    package init(min: SIMD3<Float>, max: SIMD3<Float>) {
        self.min = min
        self.max = max
    }

    package var center: SIMD3<Float> { (min + max) * 0.5 }
    package var extent: Float {
        let size = max - min
        return Swift.max(size.x, Swift.max(size.y, size.z))
    }
    package var floorY: Float { min.y }

    package static let unit = SplatBounds(
        min: SIMD3<Float>(repeating: -0.5),
        max: SIMD3<Float>(repeating: 0.5)
    )
}

/// Geometry exposed by every frame source: full decoded bounds for visibility
/// masks/effects and the trimmed placement bounds used to frame the wearer.
package struct SplatSceneGeometry: Sendable, Equatable {
    package let fullBounds: SplatBounds
    package let placementBounds: SplatBounds

    package init(fullBounds: SplatBounds, placementBounds: SplatBounds) {
        self.fullBounds = fullBounds
        self.placementBounds = placementBounds
    }

    package var placementCenter: SIMD3<Float> { placementBounds.center }
    package var placementExtent: Float { placementBounds.extent }
    package var placementFloorY: Float { placementBounds.floorY }
    package var boundsMin: SIMD3<Float> { fullBounds.min }
    package var boundsMax: SIMD3<Float> { fullBounds.max }
}
