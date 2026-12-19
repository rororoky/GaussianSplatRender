/*
 Gaussian Splat viewer — adaptive splat quality governor.

 Measurements on the offscreen workload benchmark show that rendering time is
 dominated by fragment overdraw: the rasterized quad area of each splat times
 the cost of transparent blending. Vertex projection and fragment arithmetic
 are a small fraction of the frame. The three parameters that scale overdraw
 without touching the splat set are:
   - maxStdDev: Gaussian support radius (quad edge length is 2 * sigma * stdDev)
   - minPixelRadius: sub-pixel splats below this radius are dropped
   - preBlur: low-pass dilation added in pixel^2, which inflates small splats

 The governor watches the measured GPU frame time and the system thermal state
 and smoothly trims these parameters when the frame is over budget. It only
 ever reduces quality relative to the user's maxStdDev setting and recovers
 slowly when there is headroom.
*/

import Foundation

nonisolated package struct SplatEffectiveQuality: Sendable, Equatable {
    /// 1.0 = full user setting; lower values trim support radius / blur.
    package let scale: Float
    package let maxStdDev: Float
    package let minPixelRadius: Float
    package let preBlur: Float
}

nonisolated package struct SplatQualityGovernor: Sendable {
    package var qualityEnabled: Bool
    package var budgetEnabled: Bool
    package private(set) var scale: Float = 1.0
    package private(set) var budgetScale: Float = 1.0
    private var smoothedFrameMS: Double = 0
    private var lastAdjustment: CFTimeInterval = 0
    private var nextInterval: CFTimeInterval = 1.0

    /// Device measurements show the compositor paces frames with a timing wait
    /// (~10.7 ms at 90 Hz, ~21.7 ms at 45 Hz). If rendering fits, that wait
    /// absorbs the slack and the frame interval is just the cadence. The load
    /// signal is therefore the overrun `frameMS - waitMS`, not total frame
    /// time; a frame that misses the slot shows up as overrun and triggers the
    /// quality stage, then the budget stage once quality reaches its floor.
    static let frameTargetMS: Double = 14.0
    static let seriousFrameTargetMS: Double = 12.5
    static let overrunTargetMS: Double = 2.0
    static let overrunRecoverMS: Double = 1.2
    static let minimumScale: Float = 0.70
    static let maximumScale: Float = 1.0
    static let minimumBudgetScale: Float = 0.01
    static let minimumBudget: Int = 50_000
    /// Minimum support radius floor matches the gaussian-splat-lite guidance
    /// that sqrt(4) (2 sigma) to sqrt(9) (3 sigma) is visually acceptable.
    static let minimumStdDev: Float = 1.5

    package init(qualityEnabled: Bool = true, budgetEnabled: Bool = true) {
        self.qualityEnabled = qualityEnabled
        self.budgetEnabled = budgetEnabled
    }

    package mutating func setEnabled(quality: Bool, budget: Bool) {
        qualityEnabled = quality
        budgetEnabled = budget
    }

    package static func thermalCap(_ state: ProcessInfo.ThermalState) -> Float {
        switch state {
        case .nominal, .fair:
            return 1.0
        case .serious:
            return 0.85
        case .critical:
            return 0.72
        @unknown default:
            return 0.85
        }
    }

    /// Call at most once per second from the render thread. Returns true when
    /// either quality or budget scale changed.
    @discardableResult
    package mutating func update(
        now: CFTimeInterval,
        frameMS: Double,
        waitMS: Double,
        thermal: ProcessInfo.ThermalState
    ) -> Bool {
        guard qualityEnabled || budgetEnabled else {
            scale = 1.0
            budgetScale = 1.0
            return false
        }
        guard now - lastAdjustment >= nextInterval else { return false }
        lastAdjustment = now
        nextInterval = 1.0
        guard frameMS > 0, frameMS.isFinite else { return false }
        let usesOverrun = waitMS >= 1.0
        let loadMS = usesOverrun ? max(frameMS - waitMS, 0) : frameMS
        if smoothedFrameMS == 0 {
            smoothedFrameMS = loadMS
        } else {
            smoothedFrameMS += (loadMS - smoothedFrameMS) * 0.5
        }

        let previousScale = scale
        let previousBudgetScale = budgetScale
        let serious = thermal == .serious || thermal == .critical
        let cap = Self.thermalCap(thermal)
        let frameTarget = serious ? Self.seriousFrameTargetMS : Self.frameTargetMS
        let loadTarget = usesOverrun
            ? (serious ? 1.0 : Self.overrunTargetMS)
            : frameTarget
        let loadRecover = usesOverrun
            ? Self.overrunRecoverMS
            : frameTarget - 2.0

        if qualityEnabled, serious, scale > cap {
            // Even with frame headroom, shed load while the device is warm.
            scale = max(cap, scale - 0.12)
        }

        if smoothedFrameMS > loadTarget {
            if qualityEnabled, scale > Self.minimumScale + 0.001 {
                scale = max(Self.minimumScale, scale - 0.10)
            } else if budgetEnabled, budgetScale > Self.minimumBudgetScale {
                // Overrun scales with splat count, so estimate the budget
                // ratio that removes the excess in one step instead of
                // creeping down for 20 seconds.
                let measuredWork = max(smoothedFrameMS, 0.5)
                let targetWork = max(loadTarget, 0.4)
                let factor = max(0.25, min(0.90, targetWork / measuredWork))
                if factor < 0.97 {
                    budgetScale = max(
                        Self.minimumBudgetScale,
                        budgetScale * Float(factor)
                    )
                }
            }
        } else if !serious, smoothedFrameMS < loadRecover {
            if budgetEnabled, budgetScale < 1.0 {
                budgetScale = min(1.0, budgetScale * 1.12)
            } else if qualityEnabled, scale < cap {
                scale = min(cap, scale + 0.04)
            }
        }
        if scale > Self.maximumScale { scale = Self.maximumScale }
        if scale < Self.minimumScale { scale = Self.minimumScale }
        if budgetScale > 1.0 { budgetScale = 1.0 }
        if budgetScale < Self.minimumBudgetScale {
            budgetScale = Self.minimumBudgetScale
        }
        let qualityChanged = scale != previousScale
        let budgetChanged = budgetScale != previousBudgetScale
        if qualityChanged || budgetChanged {
            // Do not mix pre-change frame times into the next adjustment.
            smoothedFrameMS = 0
        }
        if budgetChanged {
            // Let the new cut publish and a full fresh stats window accrue.
            nextInterval = 2.5
        } else if qualityChanged {
            nextInterval = 1.5
        }
        return qualityChanged || budgetChanged
    }

    package mutating func adjustBudgetScale(from oldUserBudget: Int, to newUserBudget: Int) {
        guard oldUserBudget > 0, newUserBudget > 0 else { return }
        let ratio = Float(oldUserBudget) / Float(newUserBudget)
        budgetScale = min(1.0, max(
            Self.minimumBudgetScale,
            budgetScale * ratio
        ))
        smoothedFrameMS = 0
    }

    package func effectiveBudget(userBudget: Int) -> Int {
        let requested = max(1, userBudget)
        guard budgetEnabled else { return requested }
        let scaled = Int((Double(requested) * Double(budgetScale)).rounded())
        let floor = min(requested, Self.minimumBudget)
        return max(1, max(floor, min(requested, scaled)))
    }

    package func effective(
        userMaxStdDev: Float,
        thermal: ProcessInfo.ThermalState
    ) -> SplatEffectiveQuality {
        let effectiveScale: Float
        if qualityEnabled {
            effectiveScale = min(scale, Self.thermalCap(thermal))
        } else {
            effectiveScale = 1.0
        }
        let scale = max(Self.minimumScale, min(Self.maximumScale, effectiveScale))
        let clampedUser = max(1.5, min(2.8284271, userMaxStdDev))
        let maxStdDev = max(
            min(Self.minimumStdDev, clampedUser),
            clampedUser * scale
        )
        // Map 1.0 -> 1 px and 0.7 -> 1.75 px. At foveated/low-resolution
        // renders sub-pixel splats otherwise rasterize into mostly empty quads.
        let minPixelRadius = 1.0 + (1.0 - scale) * 2.5
        // 0.30 at full quality down to 0.15 at the floor. preBlur adds 0.3
        // pixel^2 of covariance, which inflates tiny splats substantially.
        let preBlur = 0.15 + 0.15 * ((scale - Self.minimumScale) / (Self.maximumScale - Self.minimumScale))
        return SplatEffectiveQuality(
            scale: scale,
            maxStdDev: maxStdDev,
            minPixelRadius: minPixelRadius,
            preBlur: preBlur
        )
    }
}
