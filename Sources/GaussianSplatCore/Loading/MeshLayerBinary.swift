/*
 GMSL v1/v2/v3 — Gaussian Mesh Layer runtime binary decoder.

 A lightweight, deterministic, little-endian container for one environment
 mesh layer (see docs/mesh-layer-format.md for the authoritative byte layout).
 The decoder validates every count, offset, reference and float before exposing
 data to the renderer so malformed assets fail with a descriptive error instead
 of producing degenerate GPU input.
*/

import Foundation
import simd

nonisolated package enum MeshLayerBinaryError: Error, LocalizedError, Equatable, Sendable {
    case invalidMagic(String)
    case unsupportedVersion(UInt16)
    case truncated(offset: Int, needed: Int, available: Int)
    case invalidData(String)
    case invalidIndex(String)
    case invalidReference(String)

    package var errorDescription: String? {
        switch self {
        case .invalidMagic(let found):
            "Invalid mesh layer magic '\(found)' (expected 'GMSL')"
        case .unsupportedVersion(let version):
            "Unsupported mesh layer format version \(version) (supported: 1, 2, 3)"
        case .truncated(let offset, let needed, let available):
            "Truncated mesh layer data at offset \(offset): needed \(needed) bytes, \(available) available"
        case .invalidData(let detail):
            "Invalid mesh layer data: \(detail)"
        case .invalidIndex(let detail):
            "Invalid mesh layer index: \(detail)"
        case .invalidReference(let detail):
            "Invalid mesh layer reference: \(detail)"
        }
    }
}

nonisolated package struct MeshLayerBinaryData: Sendable, Equatable {
    package struct Vertex: Sendable, Equatable {
        package var position: SIMD3<Float>
        package var normal: SIMD3<Float>?
        package var uv: SIMD2<Float>
        package var color: SIMD4<Float>?
        package var style: SIMD4<Float>?
    }

    package struct Submesh: Sendable, Equatable {
        package var indexOffset: Int
        package var indexCount: Int
        package var materialIndex: Int
    }

    package struct MaterialStyle: Sendable, Equatable {
        package static let flagCel: UInt16 = 1 << 0
        package static let flagRim: UInt16 = 1 << 1
        package static let flagAlphaTest: UInt16 = 1 << 2
        package static let flagWind: UInt16 = 1 << 3

        package var flags: UInt16
        package var celThresholds: SIMD2<Float>
        package var celShadowColor: SIMD3<Float>
        package var celMidColor: SIMD3<Float>
        package var celLitColor: SIMD3<Float>
        package var rimColor: SIMD3<Float>
        package var rimStrength: Float
        package var rimPower: Float
        package var alphaCutoff: Float
        package var windAmplitude: Float
        package var windFrequency: Float
        package var windSpeed: Float
        package var windPhase: Float
    }

    package struct WaterParameters: Sendable, Equatable {
        package var k: Float
        package var curv: Float
        package var speed: Float
        package var origin: SIMD2<Float>
        package var shoreFoam: SIMD2<Float>
        package var shoreFoamNoiseOffset: Float
        package var crestFoam: SIMD2<Float>
        package var foamMix: Float
        package var goldNoise: SIMD2<Float>
        package var goldWave: SIMD2<Float>
        package var lakebedRange: SIMD2<Float>
        package var lakebedStrength: Float
        package var crestAdd: Float
        package var alphaCutoff: Float
        package var waveNoiseScale: Float
        package var lakebedNoiseScale: Float
        package var goldNoiseScale: Float
        package var l1Color0: SIMD3<Float>
        package var l1Color1: SIMD3<Float>
        package var l1Color2: SIMD3<Float>
        package var l1Color3: SIMD3<Float>
        package var l1Color4: SIMD3<Float>
        package var lakebedColor0: SIMD3<Float>
        package var lakebedColor1: SIMD3<Float>
        package var crestColor0: SIMD3<Float>
        package var crestColor1: SIMD3<Float>
        package var crestColor2: SIMD3<Float>
        package var crestColor3: SIMD3<Float>
        package var crestColor4: SIMD3<Float>
        package var goldColor: SIMD3<Float>
        package var foamColor: SIMD3<Float>
    }

    package struct GrassGroundParameters: Sendable, Equatable {
        /// Linear RGBA wind-band end color; alpha must be 1.0 (unused).
        package var bandColor: SIMD4<Float>
    }

    package struct LawnParameters: Sendable, Equatable {
        package var shellCount: Int
        package var shellHeight: Float
        package var alphaCutoff: Float
        package var rootColor: SIMD3<Float>
        package var tipColor: SIMD3<Float>
        package var tileScale: SIMD2<Float>
        package var windAmplitude: Float
        package var windFrequency: Float
        package var windSpeed: Float
        package var windPhase: Float
        package var windHeightWeight: Float
        package var topDensity: Float
    }

    package struct Material: Sendable, Equatable {
        package var flags: UInt16
        package var color: SIMD4<Float>
        package var textureIndex: Int32
        package var scrollVelocity: SIMD2<Float>?
        package var style: MaterialStyle?
        /// GMSL v3 explicit material kind: 0 unlit, 1 stylized, 2 water,
        /// 3 lawn, 4 grass_ground, 5 grass_blades. Nil for v1/v2 materials.
        package var kind: UInt8?
        package var water: WaterParameters?
        package var lawn: LawnParameters?
        package var grassGround: GrassGroundParameters?
    }

    package struct Texture: Sendable, Equatable {
        package var path: String
        package var wrapU: UInt8
        package var wrapV: UInt8
    }

    package struct Sway: Sendable, Equatable {
        package var amplitude: Float
        package var frequency: Float
        package var speed: Float
        package var phase: Float
    }

    package var version: UInt16
    package var vertices: [Vertex]
    package var indices: [UInt32]
    package var submeshes: [Submesh]
    package var materials: [Material]
    package var textures: [Texture]
    package var sway: Sway?
    package var boundsMin: SIMD3<Float>
    package var boundsMax: SIMD3<Float>
}

nonisolated package enum MeshLayerBinary {
    package static let magic = "GMSL"
    package static let version: UInt16 = 1
    package static let versionV2: UInt16 = 2
    package static let versionV3: UInt16 = 3
    package static let headerByteCount = 28
    package static let v2StyleRecordByteCount = 112
    package static let v3WaterBlockByteCount = 320
    package static let v3LawnBlockByteCount = 76
    package static let v3GrassGroundBlockByteCount = 16
    package static let v3GrassBladesBlockByteCount = 0

    package static let v3KindUnlit: UInt8 = 0
    package static let v3KindStylized: UInt8 = 1
    package static let v3KindWater: UInt8 = 2
    package static let v3KindLawn: UInt8 = 3
    package static let v3KindGrassGround: UInt8 = 4
    package static let v3KindGrassBlades: UInt8 = 5

    package static func v3ParameterBlockByteCount(forKind kind: UInt8) -> Int? {
        switch kind {
        case v3KindUnlit: return 0
        case v3KindStylized: return v2StyleRecordByteCount
        case v3KindWater: return v3WaterBlockByteCount
        case v3KindLawn: return v3LawnBlockByteCount
        case v3KindGrassGround: return v3GrassGroundBlockByteCount
        case v3KindGrassBlades: return v3GrassBladesBlockByteCount
        default: return nil
        }
    }

    package static func decode(_ data: Data) throws -> MeshLayerBinaryData {
        var reader = MeshLayerByteReader(bytes: [UInt8](data))

        try reader.require(headerByteCount)
        let magicBytes = try reader.readBytes(4)
        let foundMagic = String(bytes: magicBytes, encoding: .utf8)
            ?? magicBytes.map { String(format: "%02X", $0) }.joined()
        guard magicBytes.elementsEqual(magic.utf8) else {
            throw MeshLayerBinaryError.invalidMagic(foundMagic)
        }

        let version = try reader.readU16()
        guard version == Self.version
            || version == Self.versionV2
            || version == Self.versionV3 else {
            throw MeshLayerBinaryError.unsupportedVersion(version)
        }
        let isV2 = version == Self.versionV2
        let isV3 = version == Self.versionV3
        let isStyled = isV2 || isV3

        let flags = try reader.readU16()
        let allowedHeaderFlags: UInt16 = isStyled ? 0x3 : 0x7
        guard flags & ~allowedHeaderFlags == 0 else {
            throw MeshLayerBinaryError.invalidData(
                "reserved header flag bits set: 0x\(String(flags, radix: 16))"
            )
        }
        let hasVertexColors = flags & 0x1 != 0
        let hasUVScroll = flags & 0x2 != 0
        let hasVertexSway = !isStyled && flags & 0x4 != 0
        if isStyled && !hasVertexColors {
            throw MeshLayerBinaryError.invalidData(
                "GMSL v\(version) requires vertex colors"
            )
        }

        let vertexCount = Int(try reader.readU32())
        let indexCount = Int(try reader.readU32())
        let materialCount = Int(try reader.readU32())
        let textureCount = Int(try reader.readU32())
        let submeshCount = Int(try reader.readU32())

        guard vertexCount >= 1 else {
            throw MeshLayerBinaryError.invalidData("vertexCount must be at least 1")
        }
        guard indexCount >= 3, indexCount % 3 == 0 else {
            throw MeshLayerBinaryError.invalidData(
                "indexCount must be a positive multiple of 3 (got \(indexCount))"
            )
        }
        guard materialCount >= 1 else {
            throw MeshLayerBinaryError.invalidData("materialCount must be at least 1")
        }
        guard submeshCount >= 1 else {
            throw MeshLayerBinaryError.invalidData("submeshCount must be at least 1")
        }

        // Reject counts that cannot fit in the remaining payload before
        // allocating arrays for them.
        let vertexStride = isStyled ? 40 : (hasVertexColors ? 24 : 20)
        let baseMaterialStride = hasUVScroll ? 32 : 24
        let materialStride = isV2
            ? baseMaterialStride + Self.v2StyleRecordByteCount
            : baseMaterialStride
        let minimumPayloadBytes =
            UInt64(vertexCount) * UInt64(vertexStride)
            + UInt64(indexCount) * 4
            + UInt64(submeshCount) * 12
            + UInt64(materialCount) * UInt64(materialStride)
            + UInt64(textureCount) * 4
            + (hasVertexSway ? 16 : 0)
        guard minimumPayloadBytes <= UInt64(reader.remaining) else {
            let needed = minimumPayloadBytes > UInt64(Int.max)
                ? Int.max
                : Int(minimumPayloadBytes)
            throw MeshLayerBinaryError.truncated(
                offset: reader.offset,
                needed: needed,
                available: reader.remaining
            )
        }

        var vertices = [MeshLayerBinaryData.Vertex]()
        vertices.reserveCapacity(vertexCount)
        var boundsMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var boundsMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)

        for vertexIndex in 0..<vertexCount {
            let position = SIMD3<Float>(
                try reader.readF32(),
                try reader.readF32(),
                try reader.readF32()
            )
            guard position.x.isFinite, position.y.isFinite, position.z.isFinite else {
                throw MeshLayerBinaryError.invalidData(
                    "vertex \(vertexIndex) has a non-finite position"
                )
            }
            var normal: SIMD3<Float>?
            if isStyled {
                let decodedNormal = SIMD3<Float>(
                    try reader.readF32(),
                    try reader.readF32(),
                    try reader.readF32()
                )
                guard decodedNormal.x.isFinite,
                      decodedNormal.y.isFinite,
                      decodedNormal.z.isFinite else {
                    throw MeshLayerBinaryError.invalidData(
                        "vertex \(vertexIndex) has a non-finite normal"
                    )
                }
                guard simd_length_squared(decodedNormal) > 1e-8 else {
                    throw MeshLayerBinaryError.invalidData(
                        "vertex \(vertexIndex) has a zero-length normal"
                    )
                }
                normal = decodedNormal
            }
            let uv = SIMD2<Float>(
                try reader.readF32(),
                try reader.readF32()
            )
            guard uv.x.isFinite, uv.y.isFinite else {
                throw MeshLayerBinaryError.invalidData(
                    "vertex \(vertexIndex) has non-finite UV coordinates"
                )
            }

            var color: SIMD4<Float>?
            if hasVertexColors {
                let rgba = try reader.readBytes(4)
                color = SIMD4<Float>(
                    Float(rgba[rgba.startIndex]) / 255,
                    Float(rgba[rgba.startIndex + 1]) / 255,
                    Float(rgba[rgba.startIndex + 2]) / 255,
                    Float(rgba[rgba.startIndex + 3]) / 255
                )
            }
            var style: SIMD4<Float>?
            if isStyled {
                let weights = try reader.readBytes(4)
                style = SIMD4<Float>(
                    Float(weights[weights.startIndex]) / 255,
                    Float(weights[weights.startIndex + 1]) / 255,
                    Float(weights[weights.startIndex + 2]) / 255,
                    Float(weights[weights.startIndex + 3]) / 255
                )
            }
            vertices.append(.init(
                position: position,
                normal: normal,
                uv: uv,
                color: color,
                style: style
            ))
            boundsMin = simd_min(boundsMin, position)
            boundsMax = simd_max(boundsMax, position)
        }

        var indices = [UInt32]()
        indices.reserveCapacity(indexCount)
        for indexSlot in 0..<indexCount {
            let index = try reader.readU32()
            guard Int(index) < vertexCount else {
                throw MeshLayerBinaryError.invalidIndex(
                    "index[\(indexSlot)] = \(index) is out of range 0..<\(vertexCount)"
                )
            }
            indices.append(index)
        }

        var submeshes = [MeshLayerBinaryData.Submesh]()
        submeshes.reserveCapacity(submeshCount)
        var expectedOffset = 0
        for submeshIndex in 0..<submeshCount {
            let offset = Int(try reader.readU32())
            let count = Int(try reader.readU32())
            let materialIndex = Int(try reader.readU32())

            guard count > 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "submesh \(submeshIndex) has an empty index range"
                )
            }
            guard offset % 3 == 0, count % 3 == 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "submesh \(submeshIndex) range (\(offset), \(count)) is not triangle-aligned"
                )
            }
            guard offset == expectedOffset else {
                throw MeshLayerBinaryError.invalidData(
                    "submesh \(submeshIndex) starts at index \(offset), expected \(expectedOffset)"
                )
            }
            guard offset + count <= indexCount else {
                throw MeshLayerBinaryError.invalidData(
                    "submesh \(submeshIndex) range exceeds indexCount \(indexCount)"
                )
            }
            guard materialIndex < materialCount else {
                throw MeshLayerBinaryError.invalidReference(
                    "submesh \(submeshIndex) references missing material \(materialIndex)"
                )
            }
            submeshes.append(.init(
                indexOffset: offset,
                indexCount: count,
                materialIndex: materialIndex
            ))
            expectedOffset = offset + count
        }
        guard expectedOffset == indexCount else {
            throw MeshLayerBinaryError.invalidData(
                "submeshes cover \(expectedOffset) of \(indexCount) indices"
            )
        }

        var materials = [MeshLayerBinaryData.Material]()
        materials.reserveCapacity(materialCount)
        for materialIndex in 0..<materialCount {
            let materialFlags = try reader.readU16()
            var materialKind: UInt8?
            if isV3 {
                let decodedKind = try reader.readU8()
                let reservedByte = try reader.readU8()
                guard reservedByte == 0 else {
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) has non-zero reserved bits"
                    )
                }
                guard Self.v3ParameterBlockByteCount(forKind: decodedKind) != nil else {
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) has unknown kind \(decodedKind)"
                    )
                }
                materialKind = decodedKind
            } else {
                let reserved = try reader.readU16()
                guard reserved == 0 else {
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) has non-zero reserved bits"
                    )
                }
            }
            guard materialFlags & ~0x000F == 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has unknown flag bits 0x\(String(materialFlags, radix: 16))"
                )
            }
            let isAdditive = materialFlags & 0x4 != 0
            let isAlpha = materialFlags & 0x8 != 0
            guard !(isAdditive && isAlpha) else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) combines additive and alpha blending"
                )
            }
            if let materialKind,
               materialKind == Self.v3KindWater
                   || materialKind == Self.v3KindLawn
                   || materialKind == Self.v3KindGrassGround
                   || materialKind == Self.v3KindGrassBlades,
               isAdditive || isAlpha {
                let kindName: String
                switch materialKind {
                case Self.v3KindWater: kindName = "water"
                case Self.v3KindLawn: kindName = "lawn"
                case Self.v3KindGrassGround: kindName = "grass_ground"
                default: kindName = "grass_blades"
                }
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) kind \(kindName) must be opaque (alpha/additive blend flags are not allowed)"
                )
            }

            let color = SIMD4<Float>(
                try reader.readF32(),
                try reader.readF32(),
                try reader.readF32(),
                try reader.readF32()
            )
            guard color.x.isFinite, color.y.isFinite, color.z.isFinite, color.w.isFinite else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has a non-finite color"
                )
            }
            guard color.x >= 0, color.y >= 0, color.z >= 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has a negative color component"
                )
            }
            guard color.w >= 0, color.w <= 1 else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) alpha \(color.w) is outside 0...1"
                )
            }

            let textureIndex = Int32(bitPattern: try reader.readU32())
            if textureIndex != -1 {
                guard textureIndex >= 0, Int(textureIndex) < textureCount else {
                    throw MeshLayerBinaryError.invalidReference(
                        "material \(materialIndex) references missing texture \(textureIndex)"
                    )
                }
            } else if materialKind == Self.v3KindLawn {
                throw MeshLayerBinaryError.invalidReference(
                    "material \(materialIndex) kind lawn requires a texture"
                )
            } else if materialKind == Self.v3KindGrassGround {
                throw MeshLayerBinaryError.invalidReference(
                    "material \(materialIndex) kind grass_ground requires a texture"
                )
            }
            if materialKind == Self.v3KindGrassBlades, textureIndex != -1 {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) kind grass_blades must be untextured (textureIndex must be -1)"
                )
            }

            var scrollVelocity: SIMD2<Float>?
            if hasUVScroll {
                let scroll = SIMD2<Float>(
                    try reader.readF32(),
                    try reader.readF32()
                )
                guard scroll.x.isFinite, scroll.y.isFinite else {
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) has a non-finite UV scroll velocity"
                    )
                }
                scrollVelocity = scroll
            }
            var style: MeshLayerBinaryData.MaterialStyle?
            var water: MeshLayerBinaryData.WaterParameters?
            var lawn: MeshLayerBinaryData.LawnParameters?
            var grassGround: MeshLayerBinaryData.GrassGroundParameters?
            if isV2 {
                style = try readStylizedMaterialStyle(
                    reader: &reader,
                    materialIndex: materialIndex,
                    materialFlags: materialFlags
                )
            } else if isV3, let materialKind {
                switch materialKind {
                case Self.v3KindUnlit:
                    break
                case Self.v3KindStylized:
                    style = try readStylizedMaterialStyle(
                        reader: &reader,
                        materialIndex: materialIndex,
                        materialFlags: materialFlags
                    )
                case Self.v3KindWater:
                    water = try readWaterParameters(
                        reader: &reader,
                        materialIndex: materialIndex
                    )
                case Self.v3KindLawn:
                    lawn = try readLawnParameters(
                        reader: &reader,
                        materialIndex: materialIndex
                    )
                case Self.v3KindGrassGround:
                    grassGround = try readGrassGroundParameters(
                        reader: &reader,
                        materialIndex: materialIndex
                    )
                case Self.v3KindGrassBlades:
                    break
                default:
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) has unknown kind \(materialKind)"
                    )
                }
            }
            materials.append(.init(
                flags: materialFlags,
                color: color,
                textureIndex: textureIndex,
                scrollVelocity: scrollVelocity,
                style: style,
                kind: materialKind,
                water: water,
                lawn: lawn,
                grassGround: grassGround
            ))
        }

        var textures = [MeshLayerBinaryData.Texture]()
        textures.reserveCapacity(textureCount)
        for textureIndex in 0..<textureCount {
            let pathLength = Int(try reader.readU16())
            guard pathLength > 0 else {
                throw MeshLayerBinaryError.invalidReference(
                    "texture \(textureIndex) has an empty path"
                )
            }
            let pathBytes = try reader.readBytes(pathLength)
            guard let path = String(bytes: pathBytes, encoding: .utf8) else {
                throw MeshLayerBinaryError.invalidData(
                    "texture \(textureIndex) path is not valid UTF-8"
                )
            }
            try validateTexturePath(path, textureIndex: textureIndex)

            let wrapFlags = try reader.readU16()
            guard wrapFlags & ~0x000F == 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "texture \(textureIndex) has reserved wrap flag bits"
                )
            }
            let wrapU = UInt8(wrapFlags & 0x3)
            let wrapV = UInt8((wrapFlags >> 2) & 0x3)
            guard wrapU != 3 else {
                throw MeshLayerBinaryError.invalidData(
                    "texture \(textureIndex) has invalid U wrap mode 3"
                )
            }
            guard wrapV != 3 else {
                throw MeshLayerBinaryError.invalidData(
                    "texture \(textureIndex) has invalid V wrap mode 3"
                )
            }
            textures.append(.init(path: path, wrapU: wrapU, wrapV: wrapV))
        }

        var sway: MeshLayerBinaryData.Sway?
        if hasVertexSway {
            let amplitude = try reader.readF32()
            let frequency = try reader.readF32()
            let speed = try reader.readF32()
            let phase = try reader.readF32()
            guard amplitude.isFinite, frequency.isFinite,
                  speed.isFinite, phase.isFinite else {
                throw MeshLayerBinaryError.invalidData(
                    "vertex sway parameters must be finite"
                )
            }
            guard amplitude >= 0, frequency >= 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "vertex sway amplitude and frequency must be non-negative"
                )
            }
            sway = .init(
                amplitude: amplitude,
                frequency: frequency,
                speed: speed,
                phase: phase
            )
        }

        guard reader.remaining == 0 else {
            throw MeshLayerBinaryError.invalidData(
                "trailing \(reader.remaining) bytes after mesh layer payload"
            )
        }

        return MeshLayerBinaryData(
            version: version,
            vertices: vertices,
            indices: indices,
            submeshes: submeshes,
            materials: materials,
            textures: textures,
            sway: sway,
            boundsMin: boundsMin,
            boundsMax: boundsMax
        )
    }

    private static func readFiniteF32(
        _ reader: inout MeshLayerByteReader,
        label: String
    ) throws -> Float {
        let value = try reader.readF32()
        guard value.isFinite else {
            throw MeshLayerBinaryError.invalidData("\(label) must be finite")
        }
        return value
    }

    private static func readFiniteNonNegativeRGB(
        _ reader: inout MeshLayerByteReader,
        label: String
    ) throws -> SIMD3<Float> {
        let r = try readFiniteF32(&reader, label: "\(label) R")
        let g = try readFiniteF32(&reader, label: "\(label) G")
        let b = try readFiniteF32(&reader, label: "\(label) B")
        let a = try readFiniteF32(&reader, label: "\(label) A")
        _ = a
        guard r >= 0, g >= 0, b >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) must be non-negative"
            )
        }
        return SIMD3<Float>(r, g, b)
    }

    private static func readFiniteRangePair(
        _ reader: inout MeshLayerByteReader,
        label: String
    ) throws -> SIMD2<Float> {
        let low = try readFiniteF32(&reader, label: "\(label) low")
        let high = try readFiniteF32(&reader, label: "\(label) high")
        guard low >= 0, low < high, high <= 1 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) must satisfy 0 <= low < high <= 1"
            )
        }
        return SIMD2(low, high)
    }

    private static func readWaterParameters(
        reader: inout MeshLayerByteReader,
        materialIndex: Int
    ) throws -> MeshLayerBinaryData.WaterParameters {
        let label = "material \(materialIndex) water"
        let k = try readFiniteF32(&reader, label: "\(label) k")
        guard k > 0 else {
            throw MeshLayerBinaryError.invalidData("\(label) k must be positive")
        }
        let curv = try readFiniteF32(&reader, label: "\(label) curv")
        guard curv >= 0 else {
            throw MeshLayerBinaryError.invalidData("\(label) curv must be non-negative")
        }
        let speed = try readFiniteF32(&reader, label: "\(label) speed")
        guard speed >= 0 else {
            throw MeshLayerBinaryError.invalidData("\(label) speed must be non-negative")
        }
        let originX = try readFiniteF32(&reader, label: "\(label) origin x")
        let originY = try readFiniteF32(&reader, label: "\(label) origin y")
        let shoreFoam = try readFiniteRangePair(&reader, label: "\(label) shoreFoam")
        let shoreFoamNoiseOffset = try readFiniteF32(
            &reader, label: "\(label) shoreFoamNoiseOffset"
        )
        let crestFoam = try readFiniteRangePair(&reader, label: "\(label) crestFoam")
        let foamMix = try readFiniteF32(&reader, label: "\(label) foamMix")
        guard foamMix >= 0, foamMix <= 1 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) foamMix must be in 0...1"
            )
        }
        let goldNoise = try readFiniteRangePair(&reader, label: "\(label) goldNoise")
        let goldWave = try readFiniteRangePair(&reader, label: "\(label) goldWave")
        let lakebedRange = try readFiniteRangePair(
            &reader, label: "\(label) lakebedRange"
        )
        let lakebedStrength = try readFiniteF32(
            &reader, label: "\(label) lakebedStrength"
        )
        guard lakebedStrength >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) lakebedStrength must be non-negative"
            )
        }
        let crestAdd = try readFiniteF32(&reader, label: "\(label) crestAdd")
        guard crestAdd >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) crestAdd must be non-negative"
            )
        }
        let alphaCutoff = try readFiniteF32(&reader, label: "\(label) alphaCutoff")
        guard alphaCutoff >= 0, alphaCutoff <= 1 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) alphaCutoff must be in 0...1"
            )
        }
        let waveNoiseScale = try readFiniteF32(
            &reader, label: "\(label) waveNoiseScale"
        )
        let lakebedNoiseScale = try readFiniteF32(
            &reader, label: "\(label) lakebedNoiseScale"
        )
        let goldNoiseScale = try readFiniteF32(
            &reader, label: "\(label) goldNoiseScale"
        )
        guard waveNoiseScale > 0, lakebedNoiseScale > 0, goldNoiseScale > 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) noise scales must be positive"
            )
        }
        let reservedBits = try reader.readU32()
        guard reservedBits == 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) reserved parameter must be zero"
            )
        }
        let l1Color0 = try readFiniteNonNegativeRGB(&reader, label: "\(label) l1Color0")
        let l1Color1 = try readFiniteNonNegativeRGB(&reader, label: "\(label) l1Color1")
        let l1Color2 = try readFiniteNonNegativeRGB(&reader, label: "\(label) l1Color2")
        let l1Color3 = try readFiniteNonNegativeRGB(&reader, label: "\(label) l1Color3")
        let l1Color4 = try readFiniteNonNegativeRGB(&reader, label: "\(label) l1Color4")
        let lakebedColor0 = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) lakebedColor0"
        )
        let lakebedColor1 = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) lakebedColor1"
        )
        let crestColor0 = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) crestColor0"
        )
        let crestColor1 = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) crestColor1"
        )
        let crestColor2 = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) crestColor2"
        )
        let crestColor3 = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) crestColor3"
        )
        let crestColor4 = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) crestColor4"
        )
        let goldColor = try readFiniteNonNegativeRGB(&reader, label: "\(label) goldColor")
        let foamColor = try readFiniteNonNegativeRGB(&reader, label: "\(label) foamColor")
        return MeshLayerBinaryData.WaterParameters(
            k: k,
            curv: curv,
            speed: speed,
            origin: SIMD2(originX, originY),
            shoreFoam: shoreFoam,
            shoreFoamNoiseOffset: shoreFoamNoiseOffset,
            crestFoam: crestFoam,
            foamMix: foamMix,
            goldNoise: goldNoise,
            goldWave: goldWave,
            lakebedRange: lakebedRange,
            lakebedStrength: lakebedStrength,
            crestAdd: crestAdd,
            alphaCutoff: alphaCutoff,
            waveNoiseScale: waveNoiseScale,
            lakebedNoiseScale: lakebedNoiseScale,
            goldNoiseScale: goldNoiseScale,
            l1Color0: l1Color0,
            l1Color1: l1Color1,
            l1Color2: l1Color2,
            l1Color3: l1Color3,
            l1Color4: l1Color4,
            lakebedColor0: lakebedColor0,
            lakebedColor1: lakebedColor1,
            crestColor0: crestColor0,
            crestColor1: crestColor1,
            crestColor2: crestColor2,
            crestColor3: crestColor3,
            crestColor4: crestColor4,
            goldColor: goldColor,
            foamColor: foamColor
        )
    }

    private static func readGrassGroundParameters(
        reader: inout MeshLayerByteReader,
        materialIndex: Int
    ) throws -> MeshLayerBinaryData.GrassGroundParameters {
        let label = "material \(materialIndex) grass_ground"
        let r = try readFiniteF32(&reader, label: "\(label) bandColor R")
        let g = try readFiniteF32(&reader, label: "\(label) bandColor G")
        let b = try readFiniteF32(&reader, label: "\(label) bandColor B")
        let a = try readFiniteF32(&reader, label: "\(label) bandColor A")
        guard r >= 0, g >= 0, b >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) bandColor must be non-negative"
            )
        }
        guard a == 1 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) bandColor alpha is unused and must be 1.0"
            )
        }
        return MeshLayerBinaryData.GrassGroundParameters(
            bandColor: SIMD4(r, g, b, a)
        )
    }

    private static func readLawnParameters(
        reader: inout MeshLayerByteReader,
        materialIndex: Int
    ) throws -> MeshLayerBinaryData.LawnParameters {
        let label = "material \(materialIndex) lawn"
        let shellCount = Int(try reader.readU32())
        guard shellCount >= 1, shellCount <= 8 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) shellCount \(shellCount) is outside 1...8"
            )
        }
        let shellHeight = try readFiniteF32(&reader, label: "\(label) shellHeight")
        guard shellHeight > 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) shellHeight must be positive"
            )
        }
        let alphaCutoff = try readFiniteF32(&reader, label: "\(label) alphaCutoff")
        guard alphaCutoff >= 0, alphaCutoff <= 1 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) alphaCutoff must be in 0...1"
            )
        }
        let rootColor = try readFiniteNonNegativeRGB(&reader, label: "\(label) rootColor")
        let tipColor = try readFiniteNonNegativeRGB(&reader, label: "\(label) tipColor")
        let tileScaleX = try readFiniteF32(&reader, label: "\(label) tileScale.x")
        let tileScaleY = try readFiniteF32(&reader, label: "\(label) tileScale.y")
        guard tileScaleX > 0, tileScaleY > 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) tileScale must be positive"
            )
        }
        let windAmplitude = try readFiniteF32(&reader, label: "\(label) windAmplitude")
        let windFrequency = try readFiniteF32(&reader, label: "\(label) windFrequency")
        guard windAmplitude >= 0, windFrequency >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) wind amplitude/frequency must be non-negative"
            )
        }
        let windSpeed = try readFiniteF32(&reader, label: "\(label) windSpeed")
        let windPhase = try readFiniteF32(&reader, label: "\(label) windPhase")
        let windHeightWeight = try readFiniteF32(&reader, label: "\(label) windHeightWeight")
        guard windHeightWeight >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) windHeightWeight must be non-negative"
            )
        }
        let topDensity = try readFiniteF32(&reader, label: "\(label) topDensity")
        guard topDensity >= 0, topDensity <= 1 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) topDensity must be in 0...1"
            )
        }
        return MeshLayerBinaryData.LawnParameters(
            shellCount: shellCount,
            shellHeight: shellHeight,
            alphaCutoff: alphaCutoff,
            rootColor: rootColor,
            tipColor: tipColor,
            tileScale: SIMD2(tileScaleX, tileScaleY),
            windAmplitude: windAmplitude,
            windFrequency: windFrequency,
            windSpeed: windSpeed,
            windPhase: windPhase,
            windHeightWeight: windHeightWeight,
            topDensity: topDensity
        )
    }

    private static func readFiniteVec4(
        _ reader: inout MeshLayerByteReader,
        label: String
    ) throws -> SIMD4<Float> {
        let value = SIMD4<Float>(
            try reader.readF32(),
            try reader.readF32(),
            try reader.readF32(),
            try reader.readF32()
        )
        guard value.x.isFinite, value.y.isFinite, value.z.isFinite, value.w.isFinite else {
            throw MeshLayerBinaryError.invalidData("\(label) must be finite")
        }
        return value
    }

    private static func readStylizedMaterialStyle(
        reader: inout MeshLayerByteReader,
        materialIndex: Int,
        materialFlags: UInt16
    ) throws -> MeshLayerBinaryData.MaterialStyle {
        let styleFlags = try reader.readU16()
        let reserved = try reader.readU16()
        guard reserved == 0 else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) style has non-zero reserved bits"
            )
        }
        guard styleFlags & ~0x000F == 0 else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) has unknown style flag bits 0x\(String(styleFlags, radix: 16))"
            )
        }
        let usesAlphaTest = styleFlags & MeshLayerBinaryData.MaterialStyle.flagAlphaTest != 0
        let isAlpha = materialFlags & 0x8 != 0
        let isAdditive = materialFlags & 0x4 != 0
        if usesAlphaTest && (isAlpha || isAdditive) {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) combines alpha-test with alpha/additive blending"
            )
        }

        let thresholdLow = try reader.readF32()
        let thresholdHigh = try reader.readF32()
        guard thresholdLow.isFinite, thresholdHigh.isFinite,
              thresholdLow >= 0, thresholdLow < thresholdHigh, thresholdHigh <= 1 else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) has invalid cel thresholds"
            )
        }

        let shadow = try readFiniteVec4(&reader, label: "material \(materialIndex) cel shadow color")
        let mid = try readFiniteVec4(&reader, label: "material \(materialIndex) cel mid color")
        let lit = try readFiniteVec4(&reader, label: "material \(materialIndex) cel lit color")
        let rim = try readFiniteVec4(&reader, label: "material \(materialIndex) rim color")
        guard shadow.x >= 0, shadow.y >= 0, shadow.z >= 0,
              mid.x >= 0, mid.y >= 0, mid.z >= 0,
              lit.x >= 0, lit.y >= 0, lit.z >= 0,
              rim.x >= 0, rim.y >= 0, rim.z >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) style colors must be non-negative"
            )
        }

        let rimParams = try readFiniteVec4(&reader, label: "material \(materialIndex) rim params")
        guard rimParams.x >= 0, rimParams.y >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) rim strength/power must be non-negative"
            )
        }
        let alphaCutoff = try reader.readF32()
        guard alphaCutoff.isFinite, alphaCutoff >= 0, alphaCutoff <= 1 else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) alpha cutoff must be in 0...1"
            )
        }
        let windParams = try readFiniteVec4(&reader, label: "material \(materialIndex) wind params")
        guard windParams.x >= 0, windParams.y >= 0 else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) wind amplitude/frequency must be non-negative"
            )
        }

        return MeshLayerBinaryData.MaterialStyle(
            flags: styleFlags,
            celThresholds: SIMD2<Float>(thresholdLow, thresholdHigh),
            celShadowColor: SIMD3<Float>(shadow.x, shadow.y, shadow.z),
            celMidColor: SIMD3<Float>(mid.x, mid.y, mid.z),
            celLitColor: SIMD3<Float>(lit.x, lit.y, lit.z),
            rimColor: SIMD3<Float>(rim.x, rim.y, rim.z),
            rimStrength: rimParams.x,
            rimPower: rimParams.y,
            alphaCutoff: alphaCutoff,
            windAmplitude: windParams.x,
            windFrequency: windParams.y,
            windSpeed: windParams.z,
            windPhase: windParams.w
        )
    }

    private static func validateTexturePath(_ path: String, textureIndex: Int) throws {
        let fail: (String) -> MeshLayerBinaryError = { reason in
            return MeshLayerBinaryError.invalidReference(
                "texture \(textureIndex) path '\(path)' \(reason)"
            )
        }
        guard !path.isEmpty else {
            throw fail("is empty")
        }
        guard !path.utf8.contains(0) else {
            throw fail("contains a NUL byte")
        }
        guard !path.contains("\\") else {
            throw fail("must use '/' separators")
        }
        guard !path.hasPrefix("/") else {
            throw fail("must be relative")
        }
        let components = path.split(separator: "/", omittingEmptySubsequences: false)
        for component in components {
            if component.isEmpty {
                throw fail("contains an empty path component")
            }
            if component == "." || component == ".." {
                throw fail("contains a traversal component")
            }
        }
    }
}

/// Bounds-checked little-endian reader over the whole asset bytes.
private struct MeshLayerByteReader {
    let bytes: [UInt8]
    var offset: Int = 0

    var remaining: Int { bytes.count - offset }

    mutating func require(_ count: Int) throws {
        guard count >= 0 else {
            throw MeshLayerBinaryError.invalidData("negative byte count")
        }
        guard remaining >= count else {
            throw MeshLayerBinaryError.truncated(
                offset: offset,
                needed: count,
                available: remaining
            )
        }
    }

    mutating func readBytes(_ count: Int) throws -> ArraySlice<UInt8> {
        try require(count)
        let slice = bytes[offset..<(offset + count)]
        offset += count
        return slice
    }

    mutating func readU16() throws -> UInt16 {
        let slice = try readBytes(2)
        return UInt16(slice[slice.startIndex])
            | (UInt16(slice[slice.startIndex + 1]) << 8)
    }

    mutating func readU8() throws -> UInt8 {
        let slice = try readBytes(1)
        return slice[slice.startIndex]
    }

    mutating func readU32() throws -> UInt32 {
        let slice = try readBytes(4)
        let base = slice.startIndex
        return UInt32(slice[base])
            | (UInt32(slice[base + 1]) << 8)
            | (UInt32(slice[base + 2]) << 16)
            | (UInt32(slice[base + 3]) << 24)
    }

    mutating func readF32() throws -> Float {
        Float(bitPattern: try readU32())
    }
}
