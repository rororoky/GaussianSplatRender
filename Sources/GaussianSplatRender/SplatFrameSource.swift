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
    var chunkCount: Int { get }
    var statusDetail: String { get }

    func start()
    func update(camera: SplatCamera)
    func setSceneModel(_ model: simd_float4x4)
    func setBudget(_ value: Int)
    func currentFrame() -> SplatFrame?
    func residentChunkCount() -> Int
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
    let coarseCount: Int
    let leafCount: Int
    let shDegree: Int
    let builtAt: CFTimeInterval
}
