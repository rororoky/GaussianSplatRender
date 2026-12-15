/*
 Gaussian Splat viewer — shared live statistics.

 The renderer and frame sources update this from their own threads; the stats
 window polls snapshots at 4 Hz. All values are timings in milliseconds.
*/

import Foundation

nonisolated public struct SplatStatsSnapshot: Sendable {
    public var fps: Double = 0
    /// Average frame interval over the last stats window.
    public var frameMS: Double = 0
    public var renderMS: Double = 0
    /// GPU execution time for the most recently completed command buffer.
    public var gpuMS: Double = 0
    /// Time spent in the frame source update on the render thread.
    public var updateMS: Double = 0
    /// Time blocked waiting for the compositor's optimal input time.
    public var waitMS: Double = 0
    public var buildTotalMS: Double = 0
    public var cutMS: Double = 0
    public var sortMS: Double = 0
    public var bufferMS: Double = 0
    public var splats: Int = 0
    public var coarse: Int = 0
    public var leaves: Int = 0
    public var budget: Int = 0
    public var residentChunks: Int = 0
    public var totalChunks: Int = 0
    public var directPLY: Bool = false
    public var reprojection: Bool = true
    /// Adaptive quality state applied to the splat shader this frame.
    public var qualityScale: Float = 1
    public var effectiveMaxStdDev: Float = 0
    public var minPixelRadius: Float = 1
    public var preBlur: Float = 0.3
    /// Adaptive detail-budget state: requested user budget, current scale, and
    /// the resulting effective budget handed to the streamer.
    public var requestedBudget: Int = 0
    public var effectiveBudget: Int = 0
    public var budgetScale: Float = 1
}

nonisolated public final class SplatStats: @unchecked Sendable {
    public static let shared = SplatStats()

    private let lock = NSLock()
    private var value = SplatStatsSnapshot()

    public func current() -> SplatStatsSnapshot {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func recordFrame(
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

    func recordQuality(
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

    func recordGPU(ms: Double) {
        lock.lock()
        value.gpuMS = ms
        lock.unlock()
    }

    func recordBuild(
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

    func recordChunks(resident: Int, total: Int) {
        lock.lock()
        value.residentChunks = resident
        value.totalChunks = total
        lock.unlock()
    }

    func recordDirectPLY(_ direct: Bool) {
        lock.lock()
        value.directPLY = direct
        lock.unlock()
    }

    func recordReprojection(_ enabled: Bool) {
        lock.lock()
        value.reprojection = enabled
        lock.unlock()
    }

    func reset() {
        lock.lock()
        value = SplatStatsSnapshot()
        lock.unlock()
    }
}
