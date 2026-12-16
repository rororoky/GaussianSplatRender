/*
 Gaussian Splat viewer — frame source abstraction.

 Both LoD streaming (RAD) and direct PLY rendering hand the renderer a
 SplatFrame. A frame is now an index list plus a chunk table: the splat
 payload lives in persistent per-chunk buffers and is never rebuilt when the
 camera moves.
*/

import Foundation
import Metal
import simd

protocol SplatFrameSource: AnyObject {
    var isReady: Bool { get }
    var placementCenter: SIMD3<Float> { get }
    var placementExtent: Float { get }
    var placementFloorY: Float { get }
    /// Scene-local axis-aligned bounds of all splat centres, including far
    /// background shells outside the placement bounds.
    var boundsMin: SIMD3<Float> { get }
    var boundsMax: SIMD3<Float> { get }
    var chunkCount: Int { get }
    var statusDetail: String { get }

    func start()
    func update(camera: SplatCamera)
    func setSceneModel(_ model: simd_float4x4)
    func setBudget(_ value: Int)
    /// Split distances (metres from the camera) for the active `.sceneDepth`
    /// effects, ordered far to near. Sources that can split their sorted stream
    /// report one cumulative far-entry count per distance in
    /// `SplatFrame.splitCounts`; sources that cannot may ignore this call.
    func setDepthSplits(distances: [Float])
    func currentFrame() -> SplatFrame?
    func residentChunkCount() -> Int
}

extension SplatFrameSource {
    func setDepthSplits(distances: [Float]) {}

    var boundsMin: SIMD3<Float> {
        placementCenter - SIMD3<Float>(repeating: placementExtent * 0.5)
    }

    var boundsMax: SIMD3<Float> {
        placementCenter + SIMD3<Float>(repeating: placementExtent * 0.5)
    }
}

nonisolated struct SplatFrame: @unchecked Sendable {
    /// Small table of device pointers for the chunks referenced by this frame.
    let chunkTable: MTLBuffer
    let chunkTableCount: Int
    /// Sorted `ChunkedSplatIndex` list (back-to-front).
    let indexBuffer: MTLBuffer
    /// Keeps the index-buffer slot from being reused before the GPU finishes.
    let lease: SplatIndexBufferRing.Lease?
    /// Keeps every referenced chunk buffer alive while the frame is in flight.
    let chunks: [SplatChunkGPU]
    /// Number of visible splats (entries in the index buffer).
    let count: Int
    /// Number of quads covered by the shared index pattern (min(count, 1024)).
    let indexedSplatCount: Int
    /// Cumulative far entry counts for each requested scene-depth split, in the
    /// same far-to-near order as the distances passed to `setDepthSplits`.
    /// Empty when no split is active.
    let splitCounts: [Int]
    let coarseCount: Int
    let leafCount: Int
    let shDegree: Int
    let builtAt: CFTimeInterval
}
