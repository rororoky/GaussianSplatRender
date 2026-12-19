import Foundation

/// Thread-safe render/streaming counters shared by Core sources and the public
/// `GaussianSplatStats` wrapper in GaussianSplatRender.
package struct SplatStatsSnapshot: Sendable {
    package var fps: Double = 0
    /// Average frame interval over the last stats window.
    package var frameMS: Double = 0
    package var renderMS: Double = 0
    /// GPU execution time for the most recently completed command buffer.
    package var gpuMS: Double = 0
    /// Time spent in the frame source update on the render thread.
    package var updateMS: Double = 0
    /// Time blocked waiting for the compositor's optimal input time.
    package var waitMS: Double = 0
    package var buildTotalMS: Double = 0
    package var cutMS: Double = 0
    package var sortMS: Double = 0
    package var bufferMS: Double = 0
    package var splats: Int = 0
    package var coarse: Int = 0
    package var leaves: Int = 0
    package var budget: Int = 0
    package var residentChunks: Int = 0
    package var totalChunks: Int = 0
    package var directPLY: Bool = false
    package var reprojection: Bool = true
    /// Adaptive quality state applied to the splat shader this frame.
    package var qualityScale: Float = 1
    package var effectiveMaxStdDev: Float = 0
    package var minPixelRadius: Float = 1
    package var preBlur: Float = 0.3
    /// Adaptive detail-budget state: requested user budget, current scale, and
    /// the resulting effective budget handed to the streamer.
    package var requestedBudget: Int = 0
    package var effectiveBudget: Int = 0
    package var budgetScale: Float = 1

    package init() {}
}

package final class SplatStatsStore: @unchecked Sendable {
    private let lock = NSLock()
    private var value = SplatStatsSnapshot()

    package init() {}

    package func current() -> SplatStatsSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    package func recordFrame(
        fps: Double,
        renderMS: Double,
        frameMS: Double = 0,
        updateMS: Double = 0,
        waitMS: Double = 0
    ) {
        lock.lock()
        value.fps = fps
        value.frameMS = frameMS
        value.renderMS = renderMS
        value.updateMS = updateMS
        value.waitMS = waitMS
        lock.unlock()
    }

    package func recordQuality(
        scale: Float,
        effectiveMaxStdDev: Float,
        minPixelRadius: Float,
        preBlur: Float,
        budgetScale: Float = 1,
        requestedBudget: Int = 0,
        effectiveBudget: Int = 0
    ) {
        lock.lock()
        value.qualityScale = scale
        value.effectiveMaxStdDev = effectiveMaxStdDev
        value.minPixelRadius = minPixelRadius
        value.preBlur = preBlur
        value.budgetScale = budgetScale
        value.requestedBudget = requestedBudget
        value.effectiveBudget = effectiveBudget
        lock.unlock()
    }

    package func recordGPU(ms: Double) {
        lock.lock()
        value.gpuMS = ms
        lock.unlock()
    }

    package func recordBuild(
        totalMS: Double,
        cutMS: Double,
        sortMS: Double,
        bufferMS: Double,
        splats: Int,
        coarse: Int,
        leaves: Int,
        budget: Int
    ) {
        lock.lock()
        value.buildTotalMS = totalMS
        value.cutMS = cutMS
        value.sortMS = sortMS
        value.bufferMS = bufferMS
        value.splats = splats
        value.coarse = coarse
        value.leaves = leaves
        value.budget = budget
        lock.unlock()
    }

    package func recordChunks(resident: Int, total: Int) {
        lock.lock()
        value.residentChunks = resident
        value.totalChunks = total
        lock.unlock()
    }

    package func recordDirectPLY(_ direct: Bool) {
        lock.lock()
        value.directPLY = direct
        lock.unlock()
    }

    package func recordReprojection(_ enabled: Bool) {
        lock.lock()
        value.reprojection = enabled
        lock.unlock()
    }

    package func reset() {
        lock.lock()
        value = SplatStatsSnapshot()
        lock.unlock()
    }
}
