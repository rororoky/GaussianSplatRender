import Foundation
import simd

/// Pure placement math shared by the renderer, diagnostics and tests.
package enum SplatPlacementSolver {
    /// Captures whose trimmed placement extent exceeds this value are treated
    /// as walk-in environments instead of hand-sized objects.
    package static let walkInExtentThreshold: Float = 4

    package static func isWalkIn(placementExtent: Float) -> Bool {
        placementExtent > walkInExtentThreshold
    }

    /// Builds the scene-local to world matrix for automatic placement.
    ///
    /// Small assets are shown as objects 2 m ahead. Large captures are scaled
    /// to ~30 m and anchored with the floor at y = 0 so the wearer stands
    /// inside the scene instead of looking at a tiny exterior blob.
    package static func automaticModel(
        head: simd_float4x4,
        center: SIMD3<Float>,
        extent: Float,
        floorY: Float,
        walkIn: Bool
    ) -> simd_float4x4 {
        if walkIn {
            let scale = 30.0 / max(extent, 0.001)
            // Start outside the capture looking at its centre. Mapping the
            // centre onto the head puts the densest part of the scene at the
            // wearer's face, where a few leaf splats fill the whole view.
            let rawForward = SIMD3<Float>(-head.columns.2.x, 0, -head.columns.2.z)
            let forward = simd_length(rawForward) > 1e-4
                ? simd_normalize(rawForward)
                : SIMD3<Float>(0, 0, -1)
            let distance: Float = 40 // base units: 20 m at the default 0.5 size
            let anchor = forward * distance
            return simd_float4x4(translation: anchor)
                * simd_float4x4(scale: scale)
                * simd_float4x4(translation: SIMD3(-center.x, -floorY, -center.z))
        }
        let scale = 2.0 / max(extent, 0.001)
        return head
            * simd_float4x4(translation: SIMD3(0, 0, -2))
            * simd_float4x4(scale: scale)
            * simd_float4x4(translation: -center)
    }

    /// Model for `.fixedInterior`: authored scene-local metres mapped to
    /// world = local + (0, -eyeHeight, 0).
    package static func fixedInteriorModel(eyeHeight: Float) -> simd_float4x4 {
        simd_float4x4(translation: SIMD3<Float>(0, -eyeHeight, 0))
    }
}

// MARK: - Shared matrix helpers

package extension SIMD4 where Scalar == Float {
    var xyz: SIMD3<Float> { SIMD3(x, y, z) }
}

package extension simd_float4x4 {
    var linear3x3: simd_float3x3 {
        simd_float3x3(columns: (
            SIMD3(columns.0.x, columns.0.y, columns.0.z),
            SIMD3(columns.1.x, columns.1.y, columns.1.z),
            SIMD3(columns.2.x, columns.2.y, columns.2.z)
        ))
    }

    static func fromLinear3x3(_ matrix: simd_float3x3) -> simd_float4x4 {
        simd_float4x4(columns: (
            SIMD4(matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z, 0),
            SIMD4(matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z, 0),
            SIMD4(matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z, 0),
            SIMD4(0, 0, 0, 1)
        ))
    }

    init(scale: Float) {
        self.init(
            SIMD4(scale, 0, 0, 0),
            SIMD4(0, scale, 0, 0),
            SIMD4(0, 0, scale, 0),
            SIMD4(0, 0, 0, 1)
        )
    }

    init(translation: SIMD3<Float>) {
        self.init(
            SIMD4(1, 0, 0, 0),
            SIMD4(0, 1, 0, 0),
            SIMD4(0, 0, 1, 0),
            SIMD4(translation.x, translation.y, translation.z, 1)
        )
    }

    init(rotationY angle: Float) {
        let c = cos(angle)
        let s = sin(angle)
        self.init(
            SIMD4(c, 0, -s, 0),
            SIMD4(0, 1, 0, 0),
            SIMD4(s, 0, c, 0),
            SIMD4(0, 0, 0, 1)
        )
    }
}
