/*
 Gaussian Splat viewer — shared render-quality settings.

 The UI runs on the main actor while the Compositor renderer runs on its own
 thread, so budget changes are passed through this small lock-protected box.
*/

import Foundation

nonisolated public final class SplatViewSettings: @unchecked Sendable {
    private let lock = NSLock()
    private var budget: Int = 700_000
    private var reprojection = true
    private var maxStdDev: Float = 2.8284271
    private var renderQuality: Float = 0.7
    private var constantDepth = true
    private var fixedEyeHeight: Float?

    public func currentBudget() -> Int {
        lock.lock()
        defer { lock.unlock() }
        return budget
    }

    public func setBudget(_ value: Int) {
        lock.lock()
        budget = max(100_000, min(2_000_000, value))
        lock.unlock()
    }

    public func reprojectionEnabled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return reprojection
    }

    public func setReprojection(_ value: Bool) {
        lock.lock()
        reprojection = value
        lock.unlock()
    }

    public func currentMaxStdDev() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return maxStdDev
    }

    public func setMaxStdDev(_ value: Float) {
        lock.lock()
        maxStdDev = max(1.5, min(2.8284271, value))
        lock.unlock()
    }

    public func currentRenderQuality() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return renderQuality
    }

    public func setRenderQuality(_ value: Float) {
        lock.lock()
        renderQuality = max(0.5, min(1.0, value))
        lock.unlock()
    }

    public func constantDepthEnabled() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return constantDepth
    }

    public func setConstantDepth(_ value: Bool) {
        lock.lock()
        constantDepth = value
        lock.unlock()
    }

    public func currentFixedEyeHeight() -> Float? {
        lock.lock()
        defer { lock.unlock() }
        return fixedEyeHeight
    }

    public func setFixedEyeHeight(_ value: Float?) {
        lock.lock()
        fixedEyeHeight = value.map { max(0.0, min($0, 5.0)) }
        lock.unlock()
    }
}
