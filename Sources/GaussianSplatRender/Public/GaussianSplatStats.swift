import Foundation
import GaussianSplatCore

/// Immutable snapshot of renderer and streaming diagnostics.
public struct GaussianSplatStatsSnapshot: Sendable, Equatable {
    public let fps: Double
    public let frameMS: Double
    public let renderMS: Double
    public let gpuMS: Double
    public let updateMS: Double
    public let waitMS: Double
    public let buildTotalMS: Double
    public let cutMS: Double
    public let sortMS: Double
    public let bufferMS: Double
    public let splats: Int
    public let coarse: Int
    public let leaves: Int
    public let budget: Int
    public let residentChunks: Int
    public let totalChunks: Int
    public let directPLY: Bool
    public let reprojection: Bool
    public let qualityScale: Float
    public let effectiveMaxStdDev: Float
    public let minPixelRadius: Float
    public let preBlur: Float
    public let requestedBudget: Int
    public let effectiveBudget: Int
    public let budgetScale: Float

    public static let empty: GaussianSplatStatsSnapshot = GaussianSplatStatsSnapshot(SplatStatsSnapshot())

    package init(_ raw: SplatStatsSnapshot) {
        self.fps = raw.fps
        self.frameMS = raw.frameMS
        self.renderMS = raw.renderMS
        self.gpuMS = raw.gpuMS
        self.updateMS = raw.updateMS
        self.waitMS = raw.waitMS
        self.buildTotalMS = raw.buildTotalMS
        self.cutMS = raw.cutMS
        self.sortMS = raw.sortMS
        self.bufferMS = raw.bufferMS
        self.splats = raw.splats
        self.coarse = raw.coarse
        self.leaves = raw.leaves
        self.budget = raw.budget
        self.residentChunks = raw.residentChunks
        self.totalChunks = raw.totalChunks
        self.directPLY = raw.directPLY
        self.reprojection = raw.reprojection
        self.qualityScale = raw.qualityScale
        self.effectiveMaxStdDev = raw.effectiveMaxStdDev
        self.minPixelRadius = raw.minPixelRadius
        self.preBlur = raw.preBlur
        self.requestedBudget = raw.requestedBudget
        self.effectiveBudget = raw.effectiveBudget
        self.budgetScale = raw.budgetScale
    }
}

/// Per-session diagnostics store. Create one per `GaussianSplatSession`; the
/// renderer and frame sources feed this store while the app polls snapshots.
public final class GaussianSplatStats: @unchecked Sendable {
    package let store: SplatStatsStore

    public init() {
        self.store = SplatStatsStore()
    }

    public func current() -> GaussianSplatStatsSnapshot {
        GaussianSplatStatsSnapshot(store.current())
    }

    public func reset() {
        store.reset()
    }
}
