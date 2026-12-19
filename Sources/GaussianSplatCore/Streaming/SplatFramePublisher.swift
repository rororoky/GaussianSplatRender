import Foundation
import Metal
import QuartzCore

package struct SplatPublishedFrame {
    package let frame: SplatFrame
    package let sortMS: Double
}

/// Shared frame-publication tail used by both the RAD streamer and the direct
/// PLY source: acquires a reusable sorted-index slot, radix-sorts the selected
/// entries far-to-near, computes scene-depth split counts and builds the
/// immutable `SplatFrame`.
package final class SplatFramePublisher: @unchecked Sendable {
    private let indexRing: SplatIndexBufferRing
    private let sorter = SplatIndexSorter()

    package init(device: MTLDevice, maximumIndexSlots: Int = 6) {
        self.indexRing = SplatIndexBufferRing(
            device: device,
            maximumSlots: maximumIndexSlots
        )
    }

    /// `depths` must contain the sort metric for each entry: radial distance
    /// squared for `.radial`, or forward view-depth metres for `.viewDepth`.
    package func publish(
        entries: UnsafePointer<ChunkedSplatIndex>,
        depths: UnsafePointer<Float>,
        count: Int,
        sorting: SplatSortingMode,
        splitDistances: [Float],
        chunkTable: MTLBuffer,
        chunkTableCount: Int,
        chunks: [SplatChunkGPU],
        coarseCount: Int,
        leafCount: Int,
        shDegree: Int
    ) -> SplatPublishedFrame? {
        guard count > 0 else { return nil }
        guard let acquired = indexRing.acquire(minimumCount: count) else {
            return nil
        }

        let sortStart = CACurrentMediaTime()
        sorter.sort(
            entries: entries,
            depths: depths,
            count: count,
            into: acquired.pointer
        )
        let sortMS = (CACurrentMediaTime() - sortStart) * 1000

        var splitCounts: [Int] = []
        if !splitDistances.isEmpty {
            splitCounts.reserveCapacity(splitDistances.count)
            for distance in splitDistances {
                let threshold = sorting == .viewDepth
                    ? distance
                    : distance * distance
                var far = 0
                for index in 0..<count where depths[index] > threshold {
                    far += 1
                }
                splitCounts.append(far)
            }
        }

        let frame = SplatFrame(
            chunkTable: chunkTable,
            chunkTableCount: chunkTableCount,
            indexBuffer: acquired.buffer,
            lease: acquired.lease,
            chunks: chunks,
            count: count,
            indexedSplatCount: min(count, 1024),
            splitCounts: splitCounts,
            coarseCount: coarseCount,
            leafCount: leafCount,
            shDegree: shDegree,
            builtAt: CACurrentMediaTime()
        )
        return SplatPublishedFrame(frame: frame, sortMS: sortMS)
    }
}
