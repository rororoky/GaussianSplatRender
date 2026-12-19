/*
 Pure Mesh-layer animation math shared by the renderer and registration
 validation.

 Mesh animation time is gated by `GaussianSplatRenderConfiguration.meshAnimation`:
 enabled passes the session frame time through unchanged (preserving existing
 UV-scroll and vertex-sway behavior), disabled freezes every Mesh layer at
 time 0 so the Gate 1 static composition is held. Splat/effect animation uses
 its own frame context time and is unaffected.
*/

import Foundation

enum GaussianMeshAnimationResolver {
    /// Effective Mesh-layer time for one frame. Non-finite frame times fall
    /// back to 0, and disabled animation always yields 0.
    static func meshTime(
        frameTime: Float,
        configuration: GaussianSplatRenderConfiguration
    ) -> Float {
        guard configuration.meshAnimation.isEnabled, frameTime.isFinite else {
            return 0
        }
        return frameTime
    }

    /// Phase angle `2π * frequencyHz * t + phase` for an optional emissive
    /// pulse. Validates the descriptor so out-of-range public values cannot
    /// reach the shader, which computes the RGB scale
    /// `max(1 + amplitude * sin(angle), 0)` for `.emissive` materials.
    static func pulseAngle(
        pulse: GaussianMeshEmissivePulse?,
        time: Float
    ) -> Float {
        guard let pulse = pulse?.validated() else { return 0 }
        return 2 * Float.pi * pulse.frequencyHz * time + pulse.phase
    }
}
