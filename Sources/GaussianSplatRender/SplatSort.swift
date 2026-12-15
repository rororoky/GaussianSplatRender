/*
 Gaussian Splat viewer — reusable radix index sort.

 Distances are non-negative floats, so their IEEE bit patterns are ordered; a
 4-pass LSD radix sort on the inverted bits produces far-to-near order in
 linear time. Scratch arrays are reused across sorts, so a moving camera does
 not allocate ~20 bytes per splat on every update.

 The sorter only orders (chunk, local) index entries. Splat payloads stay in
 their chunk buffers; this is the frame-build cost that replaces copying and
 sorting a monolithic float32 splat array.

 Large sorts run across several CPU cores using per-worker histograms and
 disjoint scatter ranges. A 2M-entry sort was ~24 ms single-threaded on the
 reference machine; parallelising it cuts build latency and the time the
 streamer burns CPU (and therefore heat) at high detail budgets.
*/

import Dispatch
import Foundation

/// Sendable wrappers for raw pointers used inside `concurrentPerform`
/// closures, where each worker touches a disjoint range.
nonisolated struct UnsafeSendablePointer<Pointee>: @unchecked Sendable {
    let raw: UnsafePointer<Pointee>

    @inline(__always)
    subscript(index: Int) -> Pointee { raw[index] }
}

nonisolated final class UnsafeSendableMutablePointer<Pointee>: @unchecked Sendable {
    let raw: UnsafeMutablePointer<Pointee>

    init(raw: UnsafeMutablePointer<Pointee>) {
        self.raw = raw
    }

    @inline(__always)
    subscript(index: Int) -> Pointee {
        get { raw[index] }
        set { raw[index] = newValue }
    }
}

nonisolated final class SplatIndexSorter {
    private var keys = [UInt32]()
    private var source = [UInt32]()
    private var destination = [UInt32]()
    private var destinationKeys = [UInt32]()
    private var histogram = [UInt32](repeating: 0, count: 256)
    private var workerHistograms = [UInt32]()
    private var workerOffsets = [UInt32]()
    private let maxWorkers = min(6, max(1, ProcessInfo.processInfo.activeProcessorCount))

    func sort(
        entries: UnsafePointer<ChunkedSplatIndex>,
        depths: UnsafePointer<Float>,
        count: Int,
        into output: UnsafeMutablePointer<ChunkedSplatIndex>
    ) {
        guard count > 1 else {
            if count == 1 { output[0] = entries[0] }
            return
        }

        if keys.count < count {
            keys = [UInt32](repeating: 0, count: count)
            source = [UInt32](repeating: 0, count: count)
            destination = [UInt32](repeating: 0, count: count)
            destinationKeys = [UInt32](repeating: 0, count: count)
        }

        let workers = count >= 200_000 ? maxWorkers : 1
        if workers <= 1 {
            sortSerial(
                entries: entries,
                depths: depths,
                count: count,
                into: output
            )
        } else {
            sortParallel(
                entries: entries,
                depths: depths,
                count: count,
                into: output,
                workers: workers
            )
        }
    }

    private func sortSerial(
        entries: UnsafePointer<ChunkedSplatIndex>,
        depths: UnsafePointer<Float>,
        count: Int,
        into output: UnsafeMutablePointer<ChunkedSplatIndex>
    ) {
        keys.withUnsafeMutableBufferPointer { keysBuffer in
            source.withUnsafeMutableBufferPointer { sourceBuffer in
                destination.withUnsafeMutableBufferPointer { destinationBuffer in
                    destinationKeys.withUnsafeMutableBufferPointer { destinationKeysBuffer in
                        histogram.withUnsafeMutableBufferPointer { histogramBuffer in
                            let keysBase = keysBuffer.baseAddress!
                            let sourceBase = sourceBuffer.baseAddress!
                            let destinationBase = destinationBuffer.baseAddress!
                            let destinationKeysBase = destinationKeysBuffer.baseAddress!
                            let histogramBase = histogramBuffer.baseAddress!

                            for i in 0..<count {
                                // Invert: ascending radix order becomes descending distance.
                                keysBase[i] = ~depths[i].bitPattern
                                sourceBase[i] = UInt32(i)
                            }

                            var readKeys = keysBase
                            var readIndices = sourceBase
                            var writeKeys = destinationKeysBase
                            var writeIndices = destinationBase

                            for shift in stride(from: 0, through: 24, by: 8) {
                                for bucket in 0..<256 { histogramBase[bucket] = 0 }
                                for i in 0..<count {
                                    histogramBase[Int((readKeys[i] >> UInt32(shift)) & 0xff)] += 1
                                }
                                var total: UInt32 = 0
                                for bucket in 0..<256 {
                                    let value = histogramBase[bucket]
                                    histogramBase[bucket] = total
                                    total += value
                                }
                                for i in 0..<count {
                                    let bucket = Int((readKeys[i] >> UInt32(shift)) & 0xff)
                                    let position = Int(histogramBase[bucket])
                                    histogramBase[bucket] = UInt32(position + 1)
                                    writeKeys[position] = readKeys[i]
                                    writeIndices[position] = readIndices[i]
                                }
                                swap(&readKeys, &writeKeys)
                                swap(&readIndices, &writeIndices)
                            }

                            for i in 0..<count {
                                output[i] = entries[Int(readIndices[i])]
                            }
                        }
                    }
                }
            }
        }
    }

    private func sortParallel(
        entries: UnsafePointer<ChunkedSplatIndex>,
        depths: UnsafePointer<Float>,
        count: Int,
        into output: UnsafeMutablePointer<ChunkedSplatIndex>,
        workers: Int
    ) {
        let histogramCount = workers * 256
        if workerHistograms.count < histogramCount {
            workerHistograms = [UInt32](repeating: 0, count: histogramCount)
            workerOffsets = [UInt32](repeating: 0, count: histogramCount)
        }
        let slice = (count + workers - 1) / workers

        keys.withUnsafeMutableBufferPointer { keysBuffer in
            source.withUnsafeMutableBufferPointer { sourceBuffer in
                destination.withUnsafeMutableBufferPointer { destinationBuffer in
                    destinationKeys.withUnsafeMutableBufferPointer { destinationKeysBuffer in
                        workerHistograms.withUnsafeMutableBufferPointer { histBuffer in
                            workerOffsets.withUnsafeMutableBufferPointer { offBuffer in
                                let keysBase = keysBuffer.baseAddress!
                                let sourceBase = sourceBuffer.baseAddress!
                                let destinationBase = destinationBuffer.baseAddress!
                                let destinationKeysBase = destinationKeysBuffer.baseAddress!
                                let histBase = histBuffer.baseAddress!
                                let offBase = offBuffer.baseAddress!

                                let initKeys = UnsafeSendableMutablePointer(raw: keysBase)
                                let initSource = UnsafeSendableMutablePointer(raw: sourceBase)
                                let initDepths = UnsafeSendablePointer(raw: depths)
                                DispatchQueue.concurrentPerform(iterations: workers) { worker in
                                    let start = worker * slice
                                    let end = min(count, start + slice)
                                    guard start < end else { return }
                                    for i in start..<end {
                                        initKeys[i] = ~initDepths[i].bitPattern
                                        initSource[i] = UInt32(i)
                                    }
                                }

                                var readKeys = keysBase
                                var readIndices = sourceBase
                                var writeKeys = destinationKeysBase
                                var writeIndices = destinationBase

                                for shift in stride(from: 0, through: 24, by: 8) {
                                    let shiftAmount = UInt32(shift)
                                    // Per-worker histogram.
                                    let histReadKeys = UnsafeSendablePointer(raw: readKeys)
                                    let hist = UnsafeSendableMutablePointer(raw: histBase)
                                    DispatchQueue.concurrentPerform(iterations: workers) { worker in
                                        let rowBase = worker * 256
                                        for bucket in 0..<256 { hist[rowBase + bucket] = 0 }
                                        let start = worker * slice
                                        let end = min(count, start + slice)
                                        guard start < end else { return }
                                        for i in start..<end {
                                            let bucket = Int(
                                                (histReadKeys[i] >> shiftAmount) & 0xff
                                            )
                                            hist[rowBase + bucket] += 1
                                        }
                                    }

                                    // Prefix sum across workers and buckets.
                                    var running: UInt32 = 0
                                    for bucket in 0..<256 {
                                        var sum: UInt32 = 0
                                        for worker in 0..<workers {
                                            let countForBucket = histBase[worker * 256 + bucket]
                                            offBase[worker * 256 + bucket] = running + sum
                                            sum += countForBucket
                                        }
                                        running += sum
                                    }

                                    // Disjoint slice writes; each worker owns its
                                    // row of cursors and writes into non-overlapping
                                    // output ranges.
                                    let scatterReadKeys = UnsafeSendablePointer(raw: readKeys)
                                    let scatterReadIndices = UnsafeSendablePointer(raw: readIndices)
                                    let scatterWriteKeys = UnsafeSendableMutablePointer(raw: writeKeys)
                                    let scatterWriteIndices = UnsafeSendableMutablePointer(raw: writeIndices)
                                    let scatterOffsets = UnsafeSendableMutablePointer(raw: offBase)
                                    DispatchQueue.concurrentPerform(iterations: workers) { worker in
                                        let start = worker * slice
                                        let end = min(count, start + slice)
                                        guard start < end else { return }
                                        let rowBase = worker * 256
                                        for i in start..<end {
                                            let key = scatterReadKeys[i]
                                            let bucket = Int((key >> shiftAmount) & 0xff)
                                            let position = Int(scatterOffsets[rowBase + bucket])
                                            scatterOffsets[rowBase + bucket] = UInt32(position + 1)
                                            scatterWriteKeys[position] = key
                                            scatterWriteIndices[position] = scatterReadIndices[i]
                                        }
                                    }
                                    swap(&readKeys, &writeKeys)
                                    swap(&readIndices, &writeIndices)
                                }

                                let finalIndices = UnsafeSendablePointer(raw: readIndices)
                                let gatherEntries = UnsafeSendablePointer(raw: entries)
                                let gatherOutput = UnsafeSendableMutablePointer(raw: output)
                                DispatchQueue.concurrentPerform(iterations: workers) { worker in
                                    let start = worker * slice
                                    let end = min(count, start + slice)
                                    guard start < end else { return }
                                    for i in start..<end {
                                        gatherOutput[i] = gatherEntries[Int(finalIndices[i])]
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
