import Foundation
import simd

/// Shared placement-bounds heuristics for every scene format.
///
/// Captures often contain a few flying splats far outside the scene. Full
/// bounds drive effect masks and visibility; placement bounds use robust
/// quantiles and the densest cluster of small detail leaves so the main
/// subject is framed rather than a distant background shell.
package enum SplatPlacementBoundsAnalyzer {
    package static let focusCellSize: Float = 5
    package static let focusRadius: Float = 8
    package static let minimumFocusPeak = 64
    package static let minimumFocusSamples = 16
    package static let minimumExtent: Float = 0.01

    /// Exact min/max over the caller-supplied splat centres.
    /// Returning `nil` from `center` skips that entry.
    package static func fullBounds(
        count: Int,
        center: (Int) -> SIMD3<Float>?,
        fallback: SplatBounds = .unit
    ) -> SplatBounds {
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for index in 0..<count {
            guard let c = center(index),
                  c.x.isFinite, c.y.isFinite, c.z.isFinite else { continue }
            lo = simd_min(lo, c)
            hi = simd_max(hi, c)
        }
        guard lo.x.isFinite else { return fallback }
        return SplatBounds(min: lo, max: hi)
    }

    /// 0.5th/99.5th percentile bounds over a bounded sample (at most ~200k
    /// entries) used as the fallback placement bounds for LOD scenes.
    package static func robustBounds(
        count: Int,
        center: (Int) -> SIMD3<Float>?,
        fallback: SplatBounds
    ) -> SplatBounds {
        guard count > 0 else { return fallback }
        let stride = max(1, count / 200_000)
        var xs = [Float]()
        var ys = [Float]()
        var zs = [Float]()
        xs.reserveCapacity(min(count, 200_000) + 1)
        ys.reserveCapacity(min(count, 200_000) + 1)
        zs.reserveCapacity(min(count, 200_000) + 1)
        var index = 0
        while index < count {
            defer { index += stride }
            guard let c = center(index),
                  c.x.isFinite, c.y.isFinite, c.z.isFinite else { continue }
            xs.append(c.x)
            ys.append(c.y)
            zs.append(c.z)
        }
        guard !xs.isEmpty else { return fallback }
        xs.sort()
        ys.sort()
        zs.sort()
        let low = Int(Float(xs.count - 1) * 0.005)
        let high = xs.count - 1 - low
        return SplatBounds(
            min: SIMD3(xs[low], ys[low], zs[low]),
            max: SIMD3(xs[high], ys[high], zs[high])
        )
    }

    /// Finds the densest 5 m cell of detail leaves and frames the 8 m cluster
    /// around it using 0.5th/99.5th percentile coordinates. `detailCenter`
    /// returns the center only for detail-eligible leaves (and `nil` for
    /// everything else).
    package static func focusBounds(
        count: Int,
        detailCenter: (Int) -> SIMD3<Float>?,
        fallback: SplatBounds
    ) -> SplatBounds {
        guard count > 0 else { return fallback }
        var grid: [SIMD3<Int32>: Int] = [:]
        grid.reserveCapacity(8192)
        for index in 0..<count {
            guard let c = detailCenter(index),
                  c.x.isFinite, c.y.isFinite, c.z.isFinite else { continue }
            let key = SIMD3<Int32>(
                Int32(floor(c.x / focusCellSize)),
                Int32(floor(c.y / focusCellSize)),
                Int32(floor(c.z / focusCellSize))
            )
            grid[key, default: 0] += 1
        }
        guard let peak = grid.max(by: { $0.value < $1.value }),
              peak.value >= minimumFocusPeak else {
            return fallback
        }
        let peakCenter = (SIMD3<Float>(
            Float(peak.key.x),
            Float(peak.key.y),
            Float(peak.key.z)
        ) + SIMD3(repeating: 0.5)) * focusCellSize

        var xs = [Float]()
        var ys = [Float]()
        var zs = [Float]()
        xs.reserveCapacity(400_000)
        ys.reserveCapacity(400_000)
        zs.reserveCapacity(400_000)
        for index in 0..<count {
            guard let c = detailCenter(index),
                  c.x.isFinite, c.y.isFinite, c.z.isFinite,
                  simd_distance(c, peakCenter) < focusRadius else { continue }
            xs.append(c.x)
            ys.append(c.y)
            zs.append(c.z)
        }
        guard xs.count >= minimumFocusSamples else { return fallback }
        xs.sort(); ys.sort(); zs.sort()
        func pick(_ values: [Float], _ fraction: Double) -> Float {
            values[min(values.count - 1, Int(Double(values.count - 1) * fraction))]
        }
        let lo = SIMD3<Float>(pick(xs, 0.005), pick(ys, 0.005), pick(zs, 0.005))
        let hi = SIMD3<Float>(pick(xs, 0.995), pick(ys, 0.995), pick(zs, 0.995))
        let size = hi - lo
        guard size.x.isFinite, size.y.isFinite, size.z.isFinite,
              max(size.x, max(size.y, size.z)) >= minimumExtent else {
            return fallback
        }
        return SplatBounds(min: lo, max: hi)
    }

    package static func geometry(
        fullBounds: SplatBounds,
        placementBounds: SplatBounds
    ) -> SplatSceneGeometry {
        SplatSceneGeometry(fullBounds: fullBounds, placementBounds: placementBounds)
    }
}
