/*
 Gaussian Splat viewer — archive and chunk decoder.

 This is a read-only, Metal-oriented sibling of Streaming/RADScene. It is
 deliberately separate so the existing RealityKit streaming lab is untouched.

 Differences from the existing loader:
   - SH clustering (`sh_label` + `sh*_code`) is expanded here.
   - The gamma/wide-opacity RAD conventions are decoded into render-ready
     values for the Metal renderer.
   - Tree metadata (center, radius, child range) is always indexed, while full
     splat data is decoded lazily per chunk.
*/

import Foundation
import Metal
import simd

nonisolated package struct SplatNode: Sendable {
    package var center: SIMD3<Float>
    /// Projected-size heuristic from gaussian-splat-lite's rad_lod.rs.
    package var radius: Float
    package var childStart: UInt32
    package var childCount: UInt16
    package var chunkIndex: UInt16
}

nonisolated struct SplatCodebooks: Sendable {
    let codeCount: Int
    let sh1: [Float]   // codeCount * 9
    let sh2: [Float]   // codeCount * 15
    let sh3: [Float]   // codeCount * 21
}

/// Decoded chunk for the Metal viewer. Unlike the RealityKit path, merged-LOD
/// records keep their wide-kernel shape separately from their base alpha.
nonisolated struct SplatDecodedChunk: Sendable {
    let centers: [SIMD3<Float>]
    let scales: [SIMD3<Float>]
    let quaternions: [SIMD4<Float>]
    let opacities: [Float]
    let shapeAmounts: [Float]
    let colors: [SIMD3<Float>]
    let sh1: [Float]
    let sh2: [Float]
    let sh3: [Float]
}

nonisolated struct SplatChunk: Sendable {
    let data: Data
    let meta: RADChunkMeta
    let payloadStart: Int
    let payloadEnd: Int

    var base: Int { meta.base }
    var count: Int { meta.count }

    func property(_ name: RADPropertyName) -> RADProperty? {
        meta.properties.first { $0.property == name }
    }
}

nonisolated package final class SplatArchive: @unchecked Sendable {
    let meta: RADMeta
    let chunks: [SplatChunk]
    let nodes: [SplatNode]
    /// Leaf node indices and their (chunk, local) entries, precomputed once.
    /// When the visible budget covers every leaf, the cut is this list.
    let leafNodes: [Int32]
    let leafEntries: [ChunkedSplatIndex]
    let codebooks: SplatCodebooks?
    let maxSh: Int
    let hasLOD: Bool
    let boundsMin: SIMD3<Float>
    let boundsMax: SIMD3<Float>
    /// Full and trimmed geometry computed by the shared placement analyzer.
    package let geometry: SplatSceneGeometry

    private init(
        meta: RADMeta,
        chunks: [SplatChunk],
        nodes: [SplatNode],
        leafNodes: [Int32],
        leafEntries: [ChunkedSplatIndex],
        codebooks: SplatCodebooks?,
        maxSh: Int,
        hasLOD: Bool,
        boundsMin: SIMD3<Float>,
        boundsMax: SIMD3<Float>,
        geometry: SplatSceneGeometry
    ) {
        self.meta = meta
        self.chunks = chunks
        self.nodes = nodes
        self.leafNodes = leafNodes
        self.leafEntries = leafEntries
        self.codebooks = codebooks
        self.maxSh = maxSh
        self.hasLOD = hasLOD
        self.boundsMin = boundsMin
        self.boundsMax = boundsMax
        self.geometry = geometry
    }

    /// Placement bounds (outlier-trimmed when possible).
    var placementMin: SIMD3<Float> { geometry.placementBounds.min }
    var placementMax: SIMD3<Float> { geometry.placementBounds.max }
    var center: SIMD3<Float> { geometry.placementCenter }
    var extent: Float { geometry.placementExtent }

    // MARK: - Loading

    /// Header-only read used by the launcher to detect external chunks.
    nonisolated package static func readHeader(radURL: URL) throws -> RADMeta {
        let handle = try FileHandle(forReadingFrom: radURL)
        defer { try? handle.close() }
        guard let prefix = try handle.read(upToCount: 8), prefix.count == 8,
              readU32LE(prefix, 0) == radMagic else {
            throw RADBinaryError.invalidData("Not a RAD file (magic mismatch)")
        }
        let length = Int(readU32LE(prefix, 4))
        guard length > 0 else { throw RADBinaryError.truncated }
        try handle.seek(toOffset: 8)
        guard let json = try handle.read(upToCount: length), json.count == length else {
            throw RADBinaryError.truncated
        }
        let meta = try JSONDecoder().decode(RADMeta.self, from: json)
        guard meta.version == 1, meta.type == "gsplat" else {
            throw RADBinaryError.invalidData("Unsupported RAD header")
        }
        return meta
    }

    /// `root` is the folder that owns the .rad and its .radc siblings.
    nonisolated package static func load(radURL: URL, root: URL) throws -> SplatArchive {
        let data = try Data(contentsOf: radURL, options: .mappedIfSafe)
        guard data.count >= 8,
              readU32LE(data, 0) == radMagic else {
            throw RADBinaryError.invalidData("Not a RAD file (magic mismatch)")
        }
        let metaLength = Int(readU32LE(data, 4))
        guard metaLength > 0, 8 + metaLength <= data.count else {
            throw RADBinaryError.truncated
        }
        let metaData = data.subdata(in: 8..<(8 + metaLength))
        let meta = try JSONDecoder().decode(RADMeta.self, from: metaData)
        guard meta.version == 1 else {
            throw RADBinaryError.invalidData("Unsupported RAD version \(meta.version)")
        }
        guard meta.type == "gsplat" else {
            throw RADBinaryError.invalidData("Unsupported RAD type \(meta.type)")
        }
        guard meta.count > 0, !meta.chunks.isEmpty else {
            throw RADBinaryError.invalidData("RAD contains no splats")
        }
        guard meta.count <= 20_000_000 else {
            throw RADBinaryError.invalidData("RAD exceeds the 20M-node viewer limit")
        }

        let chunksStart = 8 + roundUp8(metaLength)
        let resolvedRoot = root.standardizedFileURL.resolvingSymlinksInPath()
        let rootPath = resolvedRoot.path
        var chunks: [SplatChunk] = []
        chunks.reserveCapacity(meta.chunks.count)

        for range in meta.chunks {
            let chunkData: Data
            let chunkStart: Int
            if let filename = range.filename, !filename.isEmpty {
                let candidate = resolvedRoot
                    .appendingPathComponent(filename)
                    .standardizedFileURL
                    .resolvingSymlinksInPath()
                guard candidate.path.hasPrefix(rootPath + "/") else {
                    throw RADBinaryError.invalidData("RAD chunk escapes its folder: \(filename)")
                }
                chunkData = try Data(contentsOf: candidate, options: .mappedIfSafe)
                chunkStart = 0
            } else {
                chunkData = data
                chunkStart = chunksStart + range.offset
            }

            guard chunkStart >= 0, chunkStart + 8 <= chunkData.count else {
                throw RADBinaryError.truncated
            }
            guard readU32LE(chunkData, chunkStart) == radChunkMagic else {
                throw RADBinaryError.invalidData("RAD chunk magic mismatch")
            }
            let chunkMetaLength = Int(readU32LE(chunkData, chunkStart + 4))
            guard chunkMetaLength > 0,
                  chunkStart + 8 + chunkMetaLength <= chunkData.count else {
                throw RADBinaryError.truncated
            }
            let chunkMetaData = chunkData.subdata(
                in: (chunkStart + 8)..<(chunkStart + 8 + chunkMetaLength)
            )
            let chunkMeta = try JSONDecoder().decode(RADChunkMeta.self, from: chunkMetaData)
            let payloadStart = chunkStart + 8 + roundUp8(chunkMetaLength) + 8
            guard chunkMeta.payloadBytes >= 0,
                  payloadStart >= 0,
                  payloadStart <= chunkData.count,
                  chunkMeta.payloadBytes <= chunkData.count - payloadStart else {
                throw RADBinaryError.truncated
            }
            let payloadEnd = payloadStart + chunkMeta.payloadBytes
            chunks.append(SplatChunk(
                data: chunkData,
                meta: chunkMeta,
                payloadStart: payloadStart,
                payloadEnd: payloadEnd
            ))
        }

        // Codebooks live in chunk 0 and are small relative to the splats.
        var codebooks: SplatCodebooks?
        if let codeCount = meta.shCodeCount, codeCount > 0 {
            guard codeCount <= 1_000_000 else {
                throw RADBinaryError.invalidData("RAD SH codebook too large: \(codeCount)")
            }
            guard let first = chunks.first else {
                throw RADBinaryError.invalidData("RAD codebook missing chunk 0")
            }
            func code(_ name: RADPropertyName, dims: Int) throws -> [Float] {
                guard let property = first.property(name) else {
                    throw RADBinaryError.invalidData("RAD codebook missing \(name.rawValue)")
                }
                return try decodeFloatProperty(
                    try propertyData(first, property: property),
                    encoding: property.encoding,
                    dims: dims,
                    count: codeCount,
                    minimum: property.minimum,
                    maximum: property.maximum
                )
            }
            codebooks = SplatCodebooks(
                codeCount: codeCount,
                sh1: try code(.sh1Code, dims: 9),
                sh2: try code(.sh2Code, dims: 15),
                sh3: try code(.sh3Code, dims: 21)
            )
        }

        // Tree metadata for every node. Full splat arrays are decoded on demand.
        var nodes = [SplatNode](
            repeating: SplatNode(
                center: .zero,
                radius: 0,
                childStart: 0,
                childCount: 0,
                chunkIndex: 0
            ),
            count: meta.count
        )
        var boundsMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var boundsMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        for (chunkIndex, chunk) in chunks.enumerated() {
            guard chunk.base >= 0,
                  chunk.count > 0,
                  chunk.base + chunk.count <= meta.count else {
                throw RADBinaryError.invalidData("RAD chunk \(chunkIndex) base/count out of range")
            }
            let centers = try Self.floats(chunk, .center, dims: 3)
            let scales = try Self.floats(chunk, .scales, dims: 3)
            let alpha = try Self.floats(chunk, .alpha, dims: 1)

            var childCounts = [Int](repeating: 0, count: chunk.count)
            var childStarts = [Int](repeating: 0, count: chunk.count)
            if let property = chunk.property(.childCount) {
                childCounts = try decodeIntegerProperty(
                    try propertyData(chunk, property: property),
                    encoding: property.encoding,
                    count: chunk.count
                )
            }
            if let property = chunk.property(.childStart) {
                childStarts = try decodeIntegerProperty(
                    try propertyData(chunk, property: property),
                    encoding: property.encoding,
                    count: chunk.count
                )
            }

            for local in 0..<chunk.count {
                let index = chunk.base + local
                let c = SIMD3(
                    centers[local * 3],
                    centers[local * 3 + 1],
                    centers[local * 3 + 2]
                )
                // gaussian-splat-lite's RAD runtime scores LOD nodes with
                // 2 * mean(|scale axis|) * opacityRadius(opacity); it moved
                // from max-scale because stretched splats otherwise dominate
                // refinement. Stored alpha above 1 is the compressed merged
                // opacity; its opacityRadius is exactly the wide-kernel shape
                // (1 + 4 * (alpha - 1)).
                let meanScale = (
                    abs(scales[local * 3])
                        + abs(scales[local * 3 + 1])
                        + abs(scales[local * 3 + 2])
                ) / 3
                let rawAlpha = alpha[local]
                let opacityRadius: Float = rawAlpha > 1
                    ? 1 + 4 * min(rawAlpha - 1, 1)
                    : 1
                nodes[index] = SplatNode(
                    center: c,
                    radius: max(2 * meanScale * opacityRadius, 1e-6),
                    childStart: UInt32(clamping: childStarts[local]),
                    childCount: UInt16(clamping: childCounts[local]),
                    chunkIndex: UInt16(clamping: chunkIndex)
                )
                if c.x.isFinite, c.y.isFinite, c.z.isFinite {
                    boundsMin = simd_min(boundsMin, c)
                    boundsMax = simd_max(boundsMax, c)
                }
            }
        }

        guard boundsMin.x.isFinite else {
            throw RADBinaryError.invalidData("RAD has no finite centers")
        }

        // Precompute the leaf frontier. A large visible budget (the common
        // 2M preset) covers every leaf, so the per-frame cut becomes a static
        // list and the streamer can skip tree traversal entirely.
        var leafNodes: [Int32] = []
        var leafEntries: [ChunkedSplatIndex] = []
        leafNodes.reserveCapacity(nodes.count / 2)
        leafEntries.reserveCapacity(nodes.count / 2)
        for index in 0..<nodes.count {
            let node = nodes[index]
            let childStart = Int(node.childStart)
            let childCount = Int(node.childCount)
            let hasChildren = childCount > 0
                && childStart >= 0
                && childStart + childCount <= nodes.count
            guard !hasChildren else { continue }
            let chunkIndex = Int(node.chunkIndex)
            guard chunkIndex < chunks.count else { continue }
            let base = chunks[chunkIndex].base
            guard index >= base else { continue }
            leafNodes.append(Int32(index))
            leafEntries.append(ChunkedSplatIndex(
                chunkIndex: UInt16(chunkIndex),
                splatIndex: UInt32(index - base)
            ))
        }

        let headerSh = min(
            3,
            max(
                meta.maxSh ?? 0,
                chunks.compactMap { $0.meta.maxSh }.max() ?? 0
            )
        )

        // Captures often contain a few flying splats far outside the scene.
        // Use the shared robust/focus heuristics for placement and sizing.
        let fullBounds = SplatBounds(min: boundsMin, max: boundsMax)
        let robustBounds = SplatPlacementBoundsAnalyzer.robustBounds(
            count: nodes.count,
            center: { index in
                let c = nodes[index].center
                guard c.x.isFinite, c.y.isFinite, c.z.isFinite else { return nil }
                return c
            },
            fallback: fullBounds
        )
        let detailScale: Float = 2
        let placementBounds = SplatPlacementBoundsAnalyzer.focusBounds(
            count: nodes.count,
            detailCenter: { index in
                let node = nodes[index]
                guard node.childCount == 0,
                      node.radius * 0.5 < detailScale else { return nil }
                let c = node.center
                guard c.x.isFinite, c.y.isFinite, c.z.isFinite else { return nil }
                return c
            },
            fallback: robustBounds
        )
        let geometry = SplatPlacementBoundsAnalyzer.geometry(
            fullBounds: fullBounds,
            placementBounds: placementBounds
        )
        return SplatArchive(
            meta: meta,
            chunks: chunks,
            nodes: nodes,
            leafNodes: leafNodes,
            leafEntries: leafEntries,
            codebooks: codebooks,
            maxSh: headerSh,
            hasLOD: meta.lodTree ?? false,
            boundsMin: boundsMin,
            boundsMax: boundsMax,
            geometry: geometry
        )
    }

    // MARK: - Chunk decode

    /// Decode a chunk directly into persistent GPU buffers. The returned
    /// object owns the only copy of the splat payload; callers keep it in an
    /// LRU cache and reference it from the sorted index list.
    nonisolated func decodeChunkGPU(
        at index: Int,
        device: MTLDevice
    ) throws -> SplatChunkGPU {
        let decoded = try decodeChunk(at: index)
        let count = decoded.centers.count
        guard count > 0 else {
            throw RADBinaryError.invalidData("RAD chunk is empty")
        }
        let splatStride = MemoryLayout<SplatGPU>.stride
        guard let splatBuffer = device.makeBuffer(
            length: count * splatStride,
            options: .storageModeShared
        ) else {
            throw RADBinaryError.invalidData("Could not allocate a RAD chunk buffer")
        }
        let splatPointer = splatBuffer.contents().bindMemory(
            to: SplatGPU.self,
            capacity: count
        )
        let triplets = splatSHTriplets(forDegree: maxSh)
        let linearBaseColor = triplets == 0
        for i in 0..<count {
            splatPointer[i] = SplatGPU.make(
                center: decoded.centers[i],
                scale: decoded.scales[i],
                quaternion: decoded.quaternions[i],
                opacity: decoded.opacities[i],
                color: decoded.colors[i],
                shape: decoded.shapeAmounts[i],
                linearBaseColor: linearBaseColor
            )
        }

        var shBuffer: MTLBuffer?
        if triplets > 0 {
            let halfStride = triplets * 3
            let length = count * halfStride * MemoryLayout<Float16>.stride
            if let buffer = device.makeBuffer(length: length, options: .storageModeShared) {
                let destination = buffer.contents().bindMemory(
                    to: Float16.self,
                    capacity: count * halfStride
                )
                for i in 0..<count {
                    let base = i * halfStride
                    copySHBand(decoded.sh1, dims: 9, local: i, into: destination, base: base)
                    copySHBand(decoded.sh2, dims: 15, local: i, into: destination, base: base + 9)
                    copySHBand(decoded.sh3, dims: 21, local: i, into: destination, base: base + 24)
                }
                shBuffer = buffer
            }
        }

        return SplatChunkGPU(
            splatBuffer: splatBuffer,
            shBuffer: shBuffer,
            count: count,
            shTriplets: triplets,
            shDegree: maxSh
        )
    }

    private nonisolated func copySHBand(
        _ source: [Float],
        dims: Int,
        local: Int,
        into destination: UnsafeMutablePointer<Float16>,
        base: Int
    ) {
        guard !source.isEmpty else { return }
        let start = local * dims
        guard start + dims <= source.count else { return }
        for d in 0..<dims {
            destination[base + d] = Float16(source[start + d])
        }
    }

    nonisolated func decodeChunk(at index: Int) throws -> SplatDecodedChunk {
        guard chunks.indices.contains(index) else {
            throw RADBinaryError.invalidData("RAD chunk index out of range")
        }
        let chunk = chunks[index]
        let count = chunk.count

        let centers = try Self.floats(chunk, .center, dims: 3)
        let scales = try Self.floats(chunk, .scales, dims: 3)
        let colors = try Self.floats(chunk, .rgb, dims: 3)
        let rawAlpha = try Self.floats(chunk, .alpha, dims: 1)
        let orientationEncoding = chunk.property(.orientation)?.encoding
        let quatFlat = try Self.floats(
            chunk,
            .orientation,
            dims: orientationEncoding == .oct88r8 ? 4 : 3
        )

        var sh1: [Float] = []
        var sh2: [Float] = []
        var sh3: [Float] = []
        if maxSh >= 1 {
            sh1 = try shBand(chunk, direct: .sh1, code: .sh1Code, dims: 9)
        }
        if maxSh >= 2 {
            sh2 = try shBand(chunk, direct: .sh2, code: .sh2Code, dims: 15)
        }
        if maxSh >= 3 {
            sh3 = try shBand(chunk, direct: .sh3, code: .sh3Code, dims: 21)
        }

        var outCenters = [SIMD3<Float>]()
        var outScales = [SIMD3<Float>]()
        var outQuats = [SIMD4<Float>]()
        var outOpacity = [Float]()
        var outShape = [Float]()
        var outColors = [SIMD3<Float>]()
        outCenters.reserveCapacity(count)
        outScales.reserveCapacity(count)
        outQuats.reserveCapacity(count)
        outOpacity.reserveCapacity(count)
        outShape.reserveCapacity(count)
        outColors.reserveCapacity(count)

        for i in 0..<count {
            outCenters.append(SIMD3(
                centers[i * 3], centers[i * 3 + 1], centers[i * 3 + 2]
            ))
            outColors.append(SIMD3(
                colors[i * 3], colors[i * 3 + 1], colors[i * 3 + 2]
            ))

            let raw = max(0, rawAlpha[i])
            // RAD stores merged-LOD opacity above 1 as a wide-kernel shape.
            // The shader expands coverage with kernelPower; it must not turn
            // the Gaussian itself into a larger, opaque sphere.
            var alpha = raw
            var shape: Float = 0
            if raw > 1 {
                shape = min(raw - 1, 1)
                alpha = 1
            }
            outOpacity.append(min(alpha, 1))
            outShape.append(shape)
            outScales.append(SIMD3(
                scales[i * 3],
                scales[i * 3 + 1],
                scales[i * 3 + 2]
            ))

            if orientationEncoding == .oct88r8 {
                outQuats.append(SIMD4(
                    quatFlat[i * 4],
                    quatFlat[i * 4 + 1],
                    quatFlat[i * 4 + 2],
                    quatFlat[i * 4 + 3]
                ))
            } else {
                let x = quatFlat[i * 3]
                let y = quatFlat[i * 3 + 1]
                let z = quatFlat[i * 3 + 2]
                let w = sqrt(max(0, 1 - x * x - y * y - z * z))
                outQuats.append(SIMD4(x, y, z, w))
            }
        }

        return SplatDecodedChunk(
            centers: outCenters,
            scales: outScales,
            quaternions: outQuats,
            opacities: outOpacity,
            shapeAmounts: outShape,
            colors: outColors,
            sh1: sh1,
            sh2: sh2,
            sh3: sh3
        )
    }

    // MARK: - Helpers

    private nonisolated static func floats(
        _ chunk: SplatChunk,
        _ name: RADPropertyName,
        dims: Int
    ) throws -> [Float] {
        guard let property = chunk.property(name) else {
            throw RADBinaryError.invalidData("RAD chunk missing \(name.rawValue)")
        }
        return try decodeFloatProperty(
            try Self.propertyData(chunk, property: property),
            encoding: property.encoding,
            dims: dims,
            count: chunk.count,
            minimum: property.minimum,
            maximum: property.maximum
        )
    }

    private nonisolated func shBand(
        _ chunk: SplatChunk,
        direct: RADPropertyName,
        code: RADPropertyName,
        dims: Int
    ) throws -> [Float] {
        if let labelProperty = chunk.property(.shLabel) {
            guard let codebooks else {
                throw RADBinaryError.invalidData("RAD has SH labels but no codebook")
            }
            let labels = try decodeIntegerProperty(
                try Self.propertyData(chunk, property: labelProperty),
                encoding: labelProperty.encoding,
                count: chunk.count
            )
            let source: [Float]
            switch code {
            case .sh1Code: source = codebooks.sh1
            case .sh2Code: source = codebooks.sh2
            case .sh3Code: source = codebooks.sh3
            default: source = []
            }
            var result = [Float](repeating: 0, count: chunk.count * dims)
            guard !source.isEmpty else { return result }
            for i in 0..<chunk.count {
                let label = labels[i]
                guard label >= 0, label < codebooks.codeCount else {
                    throw RADBinaryError.invalidData("RAD SH label out of range")
                }
                let base = label * dims
                for d in 0..<dims {
                    result[i * dims + d] = source[base + d]
                }
            }
            return result
        }

        guard let property = chunk.property(direct) else {
            return [Float](repeating: 0, count: chunk.count * dims)
        }
        return try decodeFloatProperty(
            try Self.propertyData(chunk, property: property),
            encoding: property.encoding,
            dims: dims,
            count: chunk.count,
            minimum: property.minimum,
            maximum: property.maximum
        )
    }

    nonisolated static func propertyData(
        _ chunk: SplatChunk,
        property: RADProperty
    ) throws -> Data {
        let start = chunk.payloadStart + property.offset
        let end = start + property.bytes
        guard start >= 0, end <= chunk.data.count, start <= end else {
            throw RADBinaryError.truncated
        }
        // Data slices share the chunk's storage; subdata(in:) would copy the
        // whole property before decoding it.
        let raw = chunk.data[start..<end]
        if property.compression == .gz {
            return try inflateRaw(raw)
        }
        return raw
    }
}
