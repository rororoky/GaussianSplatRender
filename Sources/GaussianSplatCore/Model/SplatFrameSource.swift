/*
 Gaussian Splat viewer — frame source abstraction.

 Both LoD streaming (RAD) and direct PLY rendering hand the renderer a
 SplatFrame. A frame is an index list plus a chunk table: the splat payload
 lives in persistent per-chunk buffers and is never rebuilt when the camera
 moves.
*/

import Foundation
import Metal
import simd

/// Ordering metric used to sort splats far-to-near.
package enum SplatSortingMode: Sendable, Equatable {
    /// Sort by distance from the camera position (rotation invariant).
    case radial
    /// Sort by signed depth along the camera forward axis.
    case viewDepth
}

/// Per-frame camera snapshot shared by the renderer and frame sources.
package struct SplatCamera: Sendable {
    /// World-space camera position.
    package var position: SIMD3<Float>
    /// World-space forward direction (unit).
    package var forward: SIMD3<Float>
    /// World -> view for the centre of the two eyes.
    package var viewMatrix: simd_float4x4
    /// View -> clip for the centre of the two eyes.
    package var projectionMatrix: simd_float4x4
    /// Approximate pixels per unit at one metre.
    package var pixelScale: Float
    package var viewportSize: SIMD2<Float>

    package init(
        position: SIMD3<Float>,
        forward: SIMD3<Float>,
        viewMatrix: simd_float4x4,
        projectionMatrix: simd_float4x4,
        pixelScale: Float,
        viewportSize: SIMD2<Float>
    ) {
        self.position = position
        self.forward = forward
        self.viewMatrix = viewMatrix
        self.projectionMatrix = projectionMatrix
        self.pixelScale = pixelScale
        self.viewportSize = viewportSize
    }
}

/// Complete per-frame request. Sources coalesce/rate-limit updates but never
/// rely on hidden setter ordering.
package struct SplatFrameRequest: Sendable {
    package var camera: SplatCamera
    package var model: simd_float4x4
    package var budget: Int
    /// Split distances in metres, ordered far-to-near.
    package var depthSplitDistances: [Float]
    package var sorting: SplatSortingMode
    package var frustumCullingEnabled: Bool

    package init(
        camera: SplatCamera,
        model: simd_float4x4,
        budget: Int,
        depthSplitDistances: [Float] = [],
        sorting: SplatSortingMode = .radial,
        frustumCullingEnabled: Bool = false
    ) {
        self.camera = camera
        self.model = model
        self.budget = budget
        self.depthSplitDistances = depthSplitDistances
            .filter { $0.isFinite && $0 > 0 }
            .sorted(by: >)
        self.sorting = sorting
        self.frustumCullingEnabled = frustumCullingEnabled
    }
}

package protocol SplatFrameSource: AnyObject {
    var isReady: Bool { get }
    var geometry: SplatSceneGeometry { get }
    var chunkCount: Int { get }
    var statusDetail: String { get }

    func start()
    /// Submit the latest camera/model/budget. Sources are responsible for
    /// coalescing and rate limiting builds; this call is cheap.
    func update(_ request: SplatFrameRequest)
    func currentFrame() -> SplatFrame?
    func residentChunkCount() -> Int
    func shutdown()
}

package struct SplatFrame: @unchecked Sendable {
    /// Small table of device pointers for the chunks referenced by this frame.
    package let chunkTable: MTLBuffer
    package let chunkTableCount: Int
    /// Sorted `ChunkedSplatIndex` list (back-to-front).
    package let indexBuffer: MTLBuffer
    /// Keeps the index-buffer slot from being reused before the GPU finishes.
    package let lease: SplatIndexBufferRing.Lease?
    /// Keeps every referenced chunk buffer alive while the frame is in flight.
    package let chunks: [SplatChunkGPU]
    /// Number of visible splats (entries in the index buffer).
    package let count: Int
    /// Number of quads covered by the shared index pattern (min(count, 1024)).
    package let indexedSplatCount: Int
    /// Cumulative far entry counts for each requested scene-depth split, in the
    /// same far-to-near order as the distances passed in `SplatFrameRequest`.
    package let splitCounts: [Int]
    package let coarseCount: Int
    package let leafCount: Int
    package let shDegree: Int
    package let builtAt: CFTimeInterval
}
