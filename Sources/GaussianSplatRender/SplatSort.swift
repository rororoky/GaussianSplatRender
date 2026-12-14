/*
 Gaussian Splat viewer — reusable radix index sort.

 Distances are non-negative floats, so their IEEE bit patterns are ordered; a
 4-pass LSD radix sort on the inverted bits produces far-to-near order in
 linear time. Scratch arrays are reused across sorts, so a moving camera does
 not allocate ~20 bytes per splat on every update.

 The sorter only orders (chunk, local) index entries. Splat payloads stay in
 their chunk buffers; this is the frame-build cost that replaces copying and
 sorting a monolithic float32 splat array.
*/

import Foundation

nonisolated final class SplatIndexSorter {
    private var keys = [UInt32]()
    private var source = [UInt32]()
    private var destination = [UInt32]()
    private var destinationKeys = [UInt32]()
    private var histogram = [Int](repeating: 0, count: 256)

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
                                var total = 0
                                for bucket in 0..<256 {
                                    let value = histogramBase[bucket]
                                    histogramBase[bucket] = total
                                    total += value
                                }
                                for i in 0..<count {
                                    let bucket = Int((readKeys[i] >> UInt32(shift)) & 0xff)
                                    let position = histogramBase[bucket]
                                    histogramBase[bucket] = position + 1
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
}
