/*
 Gaussian Splat viewer — GPU-ready splat data model.

 The renderer no longer rebuilds a monolithic float32 splat array every cut.
 Instead, splat data is decoded once per chunk into a persistent Metal buffer
 and the per-frame work is reduced to a sorted 8-byte index list plus a small
 chunk table. This is the MetalSplatter chunk model, adapted to the streaming
 LOD cut used by this package.

 Per-splat record (36 bytes):
   position            float3   12
   colour + opacity    half4     8   base sRGB rgb, linear opacity
   covariance A        half3     6   c00, c01, c02 (scene-local)
   covariance B+shape   half4     8   c11, c12, c22, merged-LOD shape

 Storing the 3D covariance instead of scale + quaternion halves the vertex
 fetch, removes the per-vertex quaternion-to-matrix conversion, and lets the
 shader project the Gaussian directly with the view Jacobian.
*/

import Foundation
import Metal
import simd

// MARK: - Packed GPU structs

nonisolated struct PackedHalf3: Sendable {
    var x: Float16
    var y: Float16
    var z: Float16
}

nonisolated struct PackedHalf4: Sendable {
    var x: Float16
    var y: Float16
    var z: Float16
    var w: Float16
}

/// Layout checks shared with the Metal shader and unit tests.
package enum SplatGPUFormat {
    package static func validateLayout() {
        precondition(
            MemoryLayout<SplatGPU>.stride == 36,
            "SplatGPU stride must match the 36-byte Metal layout"
        )
        precondition(
            MemoryLayout<ChunkedSplatIndex>.stride == 8,
            "ChunkedSplatIndex must stay 8 bytes"
        )
        precondition(
            MemoryLayout<GPUChunkInfo>.stride == 32,
            "GPUChunkInfo must stay 32 bytes"
        )
    }
}

/// 36-byte splat record. Keep in sync with `SplatGPU` in the Metal shader.
nonisolated struct SplatGPU: Sendable {
    var position: MTLPackedFloat3
    var colorOpacity: PackedHalf4
    var covA: PackedHalf3
    var covBShape: PackedHalf4

    init(
        position: MTLPackedFloat3,
        colorOpacity: PackedHalf4,
        covA: PackedHalf3,
        covBShape: PackedHalf4
    ) {
        self.position = position
        self.colorOpacity = colorOpacity
        self.covA = covA
        self.covBShape = covBShape
    }

    /// Builds a record from the canonical 3DGS parameters.
    /// When `linearBaseColor` is true (SH degree 0), the sRGB base colour is
    /// converted to linear once here instead of running a pow() per vertex in
    /// the shader. SH captures keep storing sRGB because their SH terms are
    /// added before the linear conversion.
    @inline(__always)
    static func make(
        center: SIMD3<Float>,
        scale: SIMD3<Float>,
        quaternion: SIMD4<Float>,
        opacity: Float,
        color: SIMD3<Float>,
        shape: Float,
        linearBaseColor: Bool = false
    ) -> SplatGPU {
        var q = quaternion
        let qLength = simd_length(q)
        if qLength > 1e-6 {
            q /= qLength
        } else {
            q = SIMD4(0, 0, 0, 1)
        }

        let x = q.x, y = q.y, z = q.z, w = q.w
        // Row-major rotation matrix.
        let m00 = 1 - 2 * (y * y + z * z)
        let m01 = 2 * (x * y - z * w)
        let m02 = 2 * (x * z + y * w)
        let m10 = 2 * (x * y + z * w)
        let m11 = 1 - 2 * (x * x + z * z)
        let m12 = 2 * (y * z - x * w)
        let m20 = 2 * (x * z - y * w)
        let m21 = 2 * (y * z + x * w)
        let m22 = 1 - 2 * (x * x + y * y)

        let s0 = max(scale.x, 1e-8)
        let s1 = max(scale.y, 1e-8)
        let s2 = max(scale.z, 1e-8)
        let v0 = s0 * s0, v1 = s1 * s1, v2 = s2 * s2

        // covariance = R * diag(scale^2) * R^T
        let c00 = m00 * m00 * v0 + m01 * m01 * v1 + m02 * m02 * v2
        let c01 = m00 * m10 * v0 + m01 * m11 * v1 + m02 * m12 * v2
        let c02 = m00 * m20 * v0 + m01 * m21 * v1 + m02 * m22 * v2
        let c11 = m10 * m10 * v0 + m11 * m11 * v1 + m12 * m12 * v2
        let c12 = m10 * m20 * v0 + m11 * m21 * v1 + m12 * m22 * v2
        let c22 = m20 * m20 * v0 + m21 * m21 * v1 + m22 * m22 * v2

        // Half precision cannot represent large covariances; clamp to keep
        // the shader's determinant finite for huge background splats.
        @inline(__always)
        func covarianceHalf(_ value: Float) -> Float16 {
            value.isFinite ? Float16(min(max(value, -60_000), 60_000)) : 0
        }

        let storedColor = linearBaseColor ? linearColorForStorage(color) : color

        return SplatGPU(
            position: MTLPackedFloat3Make(center.x, center.y, center.z),
            colorOpacity: PackedHalf4(
                x: Float16(storedColor.x),
                y: Float16(storedColor.y),
                z: Float16(storedColor.z),
                w: Float16(max(0, min(opacity, 1)))
            ),
            covA: PackedHalf3(
                x: covarianceHalf(c00),
                y: covarianceHalf(c01),
                z: covarianceHalf(c02)
            ),
            covBShape: PackedHalf4(
                x: covarianceHalf(c11),
                y: covarianceHalf(c12),
                z: covarianceHalf(c22),
                w: Float16(max(0, min(shape, 1)))
            )
        )
    }

    /// Approximate world-axis standard deviation, used for placement focus.
    @inline(__always)
    var maxAxisStdDev: Float {
        max(Float(covA.x), max(Float(covBShape.x), Float(covBShape.z))).squareRoot()
    }
}

/// Sorted index: which chunk, and which splat within that chunk.
/// Keep in sync with `ChunkedSplatIndex` in the Metal shader.
nonisolated package struct ChunkedSplatIndex: Sendable {
    package var chunkIndex: UInt16
    package var _padding: UInt16
    package var splatIndex: UInt32

    package init(chunkIndex: UInt16, splatIndex: UInt32) {
        self.chunkIndex = chunkIndex
        self._padding = 0
        self.splatIndex = splatIndex
    }
}

/// One entry in the GPU chunk table. Keep in sync with `ChunkInfo` in the
/// Metal shader. 32 bytes: two 64-bit device addresses and four 32-bit fields.
nonisolated struct GPUChunkInfo: Sendable {
    var splatsAddress: UInt64
    var shAddress: UInt64
    var splatCount: UInt32
    var shTriplets: UInt32
    var shDegree: UInt32
    var padding: UInt32
}

// MARK: - Resident chunk

/// Decoded, GPU-resident chunk. The buffers are shared storage: decoding
/// writes them once, and every later frame reuses them.
nonisolated package final class SplatChunkGPU: @unchecked Sendable {
    package let splatBuffer: MTLBuffer
    package let shBuffer: MTLBuffer?
    package let count: Int
    /// Number of SH coefficient triplets per splat: 0, 3, 8 or 15.
    package let shTriplets: Int
    /// Cumulative SH degree: 0...3.
    package let shDegree: Int

    package init(
        splatBuffer: MTLBuffer,
        shBuffer: MTLBuffer?,
        count: Int,
        shTriplets: Int,
        shDegree: Int
    ) {
        self.splatBuffer = splatBuffer
        self.shBuffer = shBuffer
        self.count = count
        self.shTriplets = shTriplets
        self.shDegree = shDegree
    }

    func chunkInfo() -> GPUChunkInfo {
        GPUChunkInfo(
            splatsAddress: splatBuffer.gpuAddress,
            shAddress: shBuffer?.gpuAddress ?? 0,
            splatCount: UInt32(count),
            shTriplets: UInt32(shTriplets),
            shDegree: UInt32(shDegree),
            padding: 0
        )
    }
}

@inline(__always)
nonisolated func splatSHTriplets(forDegree degree: Int) -> Int {
    switch degree {
    case 1: return 3
    case 2: return 8
    case 3: return 15
    default: return 0
    }
}

// MARK: - Reusable index buffers

/// Sorted-index buffer pool with GPU-lifetime tracking.
///
/// A slot is marked in flight when handed to a frame and released only when
/// the last reference to that frame is gone (the renderer retains the frame
/// until its command buffer completes). This prevents the CPU from
/// overwriting an index buffer that an in-flight pass is still reading — a
/// race that produces exactly the sort-order flicker the old allocate-a-new-
/// buffer-every-build code could not have.
nonisolated package final class SplatIndexBufferRing {
    package final class Lease: @unchecked Sendable {
        private let ring: SplatIndexBufferRing
        private let slot: Int

        init(ring: SplatIndexBufferRing, slot: Int) {
            self.ring = ring
            self.slot = slot
        }

        deinit {
            ring.release(slot)
        }
    }

    private struct Slot {
        var buffer: MTLBuffer
        var inFlight: Bool
    }

    private let device: MTLDevice
    private let maximumSlots: Int
    private let lock = NSLock()
    private var slots: [Slot] = []

    init(device: MTLDevice, maximumSlots: Int = 6) {
        self.device = device
        self.maximumSlots = max(1, maximumSlots)
    }

    func acquire(
        minimumCount: Int
    ) -> (
        buffer: MTLBuffer,
        pointer: UnsafeMutablePointer<ChunkedSplatIndex>,
        lease: Lease
    )? {
        let stride = MemoryLayout<ChunkedSplatIndex>.stride
        let neededLength = max(1, minimumCount) * stride

        lock.lock()
        defer { lock.unlock() }

        // Prefer a free slot that is already large enough.
        for index in slots.indices
        where !slots[index].inFlight && slots[index].buffer.length >= neededLength {
            slots[index].inFlight = true
            return makeResult(index: index, buffer: slots[index].buffer, stride: stride)
        }

        // Reuse a free slot by growing its buffer.
        for index in slots.indices where !slots[index].inFlight {
            guard let replacement = device.makeBuffer(
                length: neededLength,
                options: .storageModeShared
            ) else { return nil }
            slots[index].buffer = replacement
            slots[index].inFlight = true
            return makeResult(index: index, buffer: replacement, stride: stride)
        }

        // Every slot is still in flight on the GPU. Allocate another slot if
        // there is headroom; otherwise skip this build and keep the previous
        // frame visible until a slot frees up.
        guard slots.count < maximumSlots,
              let created = device.makeBuffer(
                length: neededLength,
                options: .storageModeShared
              ) else {
            return nil
        }
        slots.append(Slot(buffer: created, inFlight: true))
        return makeResult(index: slots.count - 1, buffer: created, stride: stride)
    }

    private func makeResult(
        index: Int,
        buffer: MTLBuffer,
        stride: Int
    ) -> (
        buffer: MTLBuffer,
        pointer: UnsafeMutablePointer<ChunkedSplatIndex>,
        lease: Lease
    ) {
        let pointer = buffer.contents().bindMemory(
            to: ChunkedSplatIndex.self,
            capacity: buffer.length / stride
        )
        return (buffer, pointer, Lease(ring: self, slot: index))
    }

    private func release(_ slot: Int) {
        lock.lock()
        if slots.indices.contains(slot) {
            slots[slot].inFlight = false
        }
        lock.unlock()
    }
}

// MARK: - SIMD helpers

/// Matches `srgbToLinear` in GaussianSplatShaders.metal.
@inline(__always)
nonisolated func srgbToLinear(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
    @inline(__always)
    func channel(_ value: Float) -> Float {
        if value <= 0.04045 {
            return value * 0.0773993808
        }
        return powf(value * 0.9478672986 + 0.055, 2.4)
    }
    return SIMD3(channel(rgb.x), channel(rgb.y), channel(rgb.z))
}

@inline(__always)
nonisolated func linearColorForStorage(_ color: SIMD3<Float>) -> SIMD3<Float> {
    srgbToLinear(SIMD3(max(color.x, 0), max(color.y, 0), max(color.z, 0)))
}

@inline(__always)
nonisolated func simd_distance_squared(_ a: SIMD3<Float>, _ b: SIMD3<Float>) -> Float {
    let d = a - b
    return simd_dot(d, d)
}
