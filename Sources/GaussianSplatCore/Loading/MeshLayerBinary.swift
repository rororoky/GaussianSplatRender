/*
 GMSL v1 — Gaussian Mesh Layer runtime binary decoder.

 Single-version, generic container for one mesh layer:
   * header declares counts, vertex layout and stride;
   * vertices are either the canonical 40-byte record (layout 0) or an opaque
     app-defined raw layout (layout 1) uploaded verbatim by the renderer;
   * materials are generic program records: programID + opaque payload +
     ordered texture bindings + blend/cull/depth state, with no built-in kind
     switch in the container. The package's frozen built-in programs decode
     their own payload bytes (112/320/880/76/16/0-byte legacy blocks); app
     programs own their payload schema entirely.

 Every count, offset, reference and float is validated here so malformed
 assets fail with a descriptive error before GPU setup.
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
            "Unsupported mesh layer format version \(version) (supported: 1)"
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

    /// One GMSL v3 `water_surface` geometry (Gerstner) wave record: k, unit
    /// XZ direction components, angular frequency, amplitude and initial
    /// phase. Inactive slots are all zero.
    package struct WaterSurfaceWave: Sendable, Equatable {
        package var k: Float
        package var dirX: Float
        package var dirZ: Float
        package var omega: Float
        package var amplitude: Float
        package var phase0: Float

        package init(
            k: Float,
            dirX: Float,
            dirZ: Float,
            omega: Float,
            amplitude: Float,
            phase0: Float
        ) {
            self.k = k
            self.dirX = dirX
            self.dirZ = dirZ
            self.omega = omega
            self.amplitude = amplitude
            self.phase0 = phase0
        }
    }

    /// One GMSL v3 `water_surface` ripple wave record: adds the phase-noise
    /// weight and crest-line weight on top of the geometry wave fields.
    package struct WaterSurfaceRippleWave: Sendable, Equatable {
        package var k: Float
        package var dirX: Float
        package var dirZ: Float
        package var omega: Float
        package var amplitude: Float
        package var phase0: Float
        package var phaseNoiseWeight: Float
        package var lineWeight: Float

        package init(
            k: Float,
            dirX: Float,
            dirZ: Float,
            omega: Float,
            amplitude: Float,
            phase0: Float,
            phaseNoiseWeight: Float,
            lineWeight: Float
        ) {
            self.k = k
            self.dirX = dirX
            self.dirZ = dirZ
            self.omega = omega
            self.amplitude = amplitude
            self.phase0 = phase0
            self.phaseNoiseWeight = phaseNoiseWeight
            self.lineWeight = lineWeight
        }
    }

    /// Decoded GMSL v3 kind = 6 `water_surface` block (880 bytes): 5 geometry
    /// Gerstner waves, 6 ripple waves, 64 named scalars and 19 linear RGB
    /// colors, validated against the shared layout in
    /// docs/mesh-layer-format.md.
    package struct WaterSurfaceParameters: Sendable, Equatable {
        package var geometryWaves: [WaterSurfaceWave]
        package var rippleWaves: [WaterSurfaceRippleWave]
        package var alphaCutoff: Float
        package var shoreFadeStart: Float
        package var shoreFadeEnd: Float
        package var warpStrength: Float
        package var phaseNoiseGain: Float
        package var noiseWarpScale: Float
        package var noiseBroadScale: Float
        package var noiseCaustic1Scale: Float
        package var noiseCaustic2Scale: Float
        package var noiseBedScale: Float
        package var noiseGlintScale: Float
        package var noiseCrestScale: Float
        package var noiseShoreScale: Float
        package var warpDriftRadius: Float
        package var caustic1DriftRadius: Float
        package var caustic2DriftRadius: Float
        package var shoreDriftRadius: Float
        package var crestDriftRadius: Float
        package var caustic1Width: Float
        package var caustic2Width: Float
        package var caustic2Weight: Float
        package var causticStrength: Float
        package var causticMax: Float
        package var causticPatchLow: Float
        package var causticPatchHigh: Float
        package var softLineLow: Float
        package var softLineHigh: Float
        package var softLineFactor: Float
        package var sharpLineLow: Float
        package var sharpLineHigh: Float
        package var sharpLineFactor: Float
        package var lineBreakBase: Float
        package var lineBreakGain: Float
        package var lineBreakLow: Float
        package var lineBreakHigh: Float
        package var crestGlowLow: Float
        package var crestGlowHigh: Float
        package var crestGlowFactor: Float
        package var shadeHnWeight: Float
        package var shadeWaveHWeight: Float
        package var shadeNoiseWeight: Float
        package var shadeAddFactor: Float
        package var lakebedLow: Float
        package var lakebedHigh: Float
        package var lakebedStrength: Float
        package var bedWobble: Float
        package var shoreFoamLow: Float
        package var shoreFoamHigh: Float
        package var shoreFoamNoiseOffset: Float
        package var crestFoamLow: Float
        package var crestFoamHigh: Float
        package var crestFoamBreakLow: Float
        package var crestFoamBreakHigh: Float
        package var foamMix: Float
        package var glintNoiseLow: Float
        package var glintNoiseHigh: Float
        package var glintWaveLow: Float
        package var glintWaveHigh: Float
        package var fresnelF0: Float
        package var fresnelMapLow: Float
        package var fresnelMapHigh: Float
        package var fresnelWeight: Float
        package var lodStart: Float
        package var lodEnd: Float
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
        package var glintColor: SIMD3<Float>
        package var foamColor: SIMD3<Float>
        package var crestGlowColor: SIMD3<Float>
        package var softLineColor: SIMD3<Float>
        package var sharpLineColor: SIMD3<Float>
        package var causticLineColor: SIMD3<Float>
        package var fresnelSkyColor: SIMD3<Float>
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
        /// Legacy-compatible aggregate flags derived from the generic record:
        /// bit0 unlit, bit1 emissive, bit2 additive, bit3 alpha.
        package var flags: UInt16
        package var blendMode: UInt8
        package var cullMode: UInt8
        package var depthMode: UInt8
        package var color: SIMD4<Float>
        package var scrollVelocity: SIMD2<Float>
        /// Ordered fragment texture bindings (slot 0 is the base texture).
        package var textureIndices: [Int]
        package var programID: String
        package var payload: Data
        /// Built-in frozen-compat kind code (0 unlit, 1 stylized, 2 water,
        /// 3 lawn, 4 grass_ground, 5 grass_blades, 6 water_surface); nil for
        /// app-defined programs.
        package var kind: UInt8?
        package var style: MaterialStyle?
        package var water: WaterParameters?
        package var lawn: LawnParameters?
        package var grassGround: GrassGroundParameters?
        package var waterSurface: WaterSurfaceParameters?
    }

    package struct Texture: Sendable, Equatable {
        package var path: String
        package var wrapU: UInt8
        package var wrapV: UInt8
    }

    package var version: UInt16
    package var vertexLayout: UInt16
    package var vertexStride: Int
    package var vertices: [Vertex]
    package var rawVertexData: Data?
    package var indices: [UInt32]
    package var submeshes: [Submesh]
    package var materials: [Material]
    package var textures: [Texture]
    package var boundsMin: SIMD3<Float>
    package var boundsMax: SIMD3<Float>
}

nonisolated package enum MeshLayerBinary {
    package static let magic = "GMSL"
    package static let version: UInt16 = 1
    package static let headerByteCount = 36
    package static let standardVertexStride = 40
    package static let vertexLayoutStandard40: UInt16 = 0
    package static let vertexLayoutCustomRaw: UInt16 = 1
    package static let maximumVertexStride = 4096
    package static let maximumProgramIdentifierBytes = 256
    package static let maximumProgramPayloadBytes = 65_536
    package static let maximumTextureBindings = 16

    package static let materialFlagEmissive: UInt16 = 1 << 0
    package static let blendOpaque: UInt8 = 0
    package static let blendAlpha: UInt8 = 1
    package static let blendAdditive: UInt8 = 2
    package static let cullNone: UInt8 = 0
    package static let cullBack: UInt8 = 1
    package static let cullFront: UInt8 = 2
    package static let depthStageOrder: UInt8 = 0
    package static let depthTestNoWrite: UInt8 = 1
    package static let depthTestWrite: UInt8 = 2

    package static let programUnlit = "gaussian.unlit"
    package static let programStylized = "gaussian.stylized"
    package static let programWater = "gaussian.water"
    package static let programLawn = "gaussian.lawn"
    package static let programGrassGround = "gaussian.grass_ground"
    package static let programGrassBlades = "gaussian.grass_blades"
    package static let programWaterSurface = "gaussian.water_surface"

    package static let unlitPayloadByteCount = 0
    package static let stylizedPayloadByteCount = 112
    package static let waterPayloadByteCount = 320
    package static let lawnPayloadByteCount = 76
    package static let grassGroundPayloadByteCount = 16
    package static let grassBladesPayloadByteCount = 0
    package static let waterSurfacePayloadByteCount = 880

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
        guard version == Self.version else {
            throw MeshLayerBinaryError.unsupportedVersion(version)
        }
        let headerFlags = try reader.readU16()
        guard headerFlags == 0 else {
            throw MeshLayerBinaryError.invalidData(
                "reserved header flags must be zero (got 0x\(String(headerFlags, radix: 16)))"
            )
        }
        let vertexCount = Int(try reader.readU32())
        let indexCount = Int(try reader.readU32())
        let materialCount = Int(try reader.readU32())
        let textureCount = Int(try reader.readU32())
        let submeshCount = Int(try reader.readU32())
        let vertexLayout = try reader.readU16()
        let reservedHeader = try reader.readU16()
        guard reservedHeader == 0 else {
            throw MeshLayerBinaryError.invalidData("reserved header field must be zero")
        }
        let vertexStride = Int(try reader.readU32())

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
        switch vertexLayout {
        case Self.vertexLayoutStandard40:
            guard vertexStride == Self.standardVertexStride else {
                throw MeshLayerBinaryError.invalidData(
                    "standard40 vertex layout requires stride 40 (got \(vertexStride))"
                )
            }
        case Self.vertexLayoutCustomRaw:
            guard vertexStride >= 1, vertexStride <= Self.maximumVertexStride else {
                throw MeshLayerBinaryError.invalidData(
                    "custom raw vertex stride must be in 1...\(Self.maximumVertexStride)"
                )
            }
        default:
            throw MeshLayerBinaryError.invalidData(
                "unknown vertex layout \(vertexLayout)"
            )
        }

        let minimumPayloadBytes =
            UInt64(vertexCount) * UInt64(vertexStride)
            + UInt64(indexCount) * 4
            + UInt64(submeshCount) * 12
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
        var rawVertexData: Data?
        var boundsMin = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var boundsMax = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        if vertexLayout == Self.vertexLayoutStandard40 {
            vertices.reserveCapacity(vertexCount)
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
                let normal = SIMD3<Float>(
                    try reader.readF32(),
                    try reader.readF32(),
                    try reader.readF32()
                )
                guard normal.x.isFinite, normal.y.isFinite, normal.z.isFinite else {
                    throw MeshLayerBinaryError.invalidData(
                        "vertex \(vertexIndex) has a non-finite normal"
                    )
                }
                guard simd_length_squared(normal) > 1e-8 else {
                    throw MeshLayerBinaryError.invalidData(
                        "vertex \(vertexIndex) has a zero-length normal"
                    )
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
                let rgba = try reader.readBytes(4)
                let color = SIMD4<Float>(
                    Float(rgba[rgba.startIndex]) / 255,
                    Float(rgba[rgba.startIndex + 1]) / 255,
                    Float(rgba[rgba.startIndex + 2]) / 255,
                    Float(rgba[rgba.startIndex + 3]) / 255
                )
                let weights = try reader.readBytes(4)
                let style = SIMD4<Float>(
                    Float(weights[weights.startIndex]) / 255,
                    Float(weights[weights.startIndex + 1]) / 255,
                    Float(weights[weights.startIndex + 2]) / 255,
                    Float(weights[weights.startIndex + 3]) / 255
                )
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
        } else {
            let byteCount = vertexCount * vertexStride
            rawVertexData = Data(try reader.readBytes(byteCount))
            boundsMin = .zero
            boundsMax = .zero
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
            let recordFlags = try reader.readU16()
            guard recordFlags & ~Self.materialFlagEmissive == 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has unknown record flags 0x\(String(recordFlags, radix: 16))"
                )
            }
            let blendMode = try reader.readU8()
            let cullMode = try reader.readU8()
            let depthMode = try reader.readU8()
            let reservedMaterial = try reader.readU8()
            guard reservedMaterial == 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has non-zero reserved field"
                )
            }
            guard blendMode <= Self.blendAdditive else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has unknown blend mode \(blendMode)"
                )
            }
            guard cullMode <= Self.cullFront else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has unknown cull mode \(cullMode)"
                )
            }
            guard depthMode <= Self.depthTestWrite else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has unknown depth mode \(depthMode)"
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
            let scroll = SIMD2<Float>(
                try reader.readF32(),
                try reader.readF32()
            )
            guard scroll.x.isFinite, scroll.y.isFinite else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has a non-finite UV scroll velocity"
                )
            }
            let programID = try readProgramIdentifier(
                reader: &reader,
                materialIndex: materialIndex
            )
            let payloadLength = Int(try reader.readU32())
            guard payloadLength <= Self.maximumProgramPayloadBytes else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) payload exceeds \(Self.maximumProgramPayloadBytes) bytes"
                )
            }
            let payloadBytes: [UInt8] = payloadLength > 0
                ? Array(try reader.readBytes(payloadLength))
                : []
            let payload = Data(payloadBytes)

            let bindingCount = Int(try reader.readU16())
            guard bindingCount <= Self.maximumTextureBindings else {
                throw MeshLayerBinaryError.invalidData(
                    "material \(materialIndex) has \(bindingCount) texture bindings (max \(Self.maximumTextureBindings))"
                )
            }
            var textureIndices: [Int] = []
            textureIndices.reserveCapacity(bindingCount)
            for slot in 0..<bindingCount {
                let textureIndex = Int(Int32(bitPattern: try reader.readU32()))
                guard textureIndex >= 0, textureIndex < textureCount else {
                    throw MeshLayerBinaryError.invalidReference(
                        "material \(materialIndex) texture binding \(slot) references missing texture \(textureIndex)"
                    )
                }
                textureIndices.append(textureIndex)
            }

            let legacyFlagsValue = legacyFlags(recordFlags: recordFlags, blendMode: blendMode)
            var style: MeshLayerBinaryData.MaterialStyle?
            var water: MeshLayerBinaryData.WaterParameters?
            var lawn: MeshLayerBinaryData.LawnParameters?
            var grassGround: MeshLayerBinaryData.GrassGroundParameters?
            var waterSurface: MeshLayerBinaryData.WaterSurfaceParameters?
            var kindCode: UInt8?
            if let builtin = builtinProgramKind(programID) {
                kindCode = builtin.kind
                guard payload.count == builtin.payloadByteCount else {
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) program \(programID) payload must be \(builtin.payloadByteCount) bytes (got \(payload.count))"
                    )
                }
                if blendMode != Self.blendOpaque,
                   programID == Self.programWater
                       || programID == Self.programWaterSurface
                       || programID == Self.programLawn
                       || programID == Self.programGrassGround
                       || programID == Self.programGrassBlades {
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) built-in program \(programID) must be opaque"
                    )
                }
                if programID == Self.programGrassBlades, !textureIndices.isEmpty {
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) program gaussian.grass_blades must be untextured"
                    )
                }
                if (programID == Self.programLawn
                    || programID == Self.programGrassGround
                    || programID == Self.programWaterSurface),
                   textureIndices.isEmpty {
                    throw MeshLayerBinaryError.invalidReference(
                        "material \(materialIndex) program \(programID) requires a base texture binding"
                    )
                }
                var payloadReader = MeshLayerByteReader(bytes: payloadBytes)
                switch programID {
                case Self.programUnlit, Self.programGrassBlades:
                    break
                case Self.programStylized:
                    style = try readStylizedMaterialStyle(
                        reader: &payloadReader,
                        materialIndex: materialIndex,
                        materialFlags: legacyFlagsValue
                    )
                case Self.programWater:
                    water = try readWaterParameters(
                        reader: &payloadReader,
                        materialIndex: materialIndex
                    )
                case Self.programWaterSurface:
                    waterSurface = try readWaterSurfaceParameters(
                        reader: &payloadReader,
                        materialIndex: materialIndex
                    )
                case Self.programLawn:
                    lawn = try readLawnParameters(
                        reader: &payloadReader,
                        materialIndex: materialIndex
                    )
                case Self.programGrassGround:
                    grassGround = try readGrassGroundParameters(
                        reader: &payloadReader,
                        materialIndex: materialIndex
                    )
                default:
                    break
                }
                guard payloadReader.remaining == 0 else {
                    throw MeshLayerBinaryError.invalidData(
                        "material \(materialIndex) program \(programID) payload has \(payloadReader.remaining) trailing bytes"
                    )
                }
            }

            materials.append(.init(
                flags: legacyFlagsValue,
                blendMode: blendMode,
                cullMode: cullMode,
                depthMode: depthMode,
                color: color,
                scrollVelocity: scroll,
                textureIndices: textureIndices,
                programID: programID,
                payload: payload,
                kind: kindCode,
                style: style,
                water: water,
                lawn: lawn,
                grassGround: grassGround,
                waterSurface: waterSurface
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

        guard reader.remaining == 0 else {
            throw MeshLayerBinaryError.invalidData(
                "trailing \(reader.remaining) bytes after mesh layer payload"
            )
        }
        return MeshLayerBinaryData(
            version: version,
            vertexLayout: vertexLayout,
            vertexStride: vertexStride,
            vertices: vertices,
            rawVertexData: rawVertexData,
            indices: indices,
            submeshes: submeshes,
            materials: materials,
            textures: textures,
            boundsMin: boundsMin,
            boundsMax: boundsMax
        )
    }

    private static func legacyFlags(recordFlags: UInt16, blendMode: UInt8) -> UInt16 {
        var flags: UInt16 = 1 << 0
        if recordFlags & Self.materialFlagEmissive != 0 {
            flags |= 1 << 1
        }
        if blendMode == Self.blendAdditive {
            flags |= 1 << 2
        } else if blendMode == Self.blendAlpha {
            flags |= 1 << 3
        }
        return flags
    }

    private static func builtinProgramKind(_ programID: String) -> (kind: UInt8, payloadByteCount: Int)? {
        switch programID {
        case Self.programUnlit: return (0, Self.unlitPayloadByteCount)
        case Self.programStylized: return (1, Self.stylizedPayloadByteCount)
        case Self.programWater: return (2, Self.waterPayloadByteCount)
        case Self.programLawn: return (3, Self.lawnPayloadByteCount)
        case Self.programGrassGround: return (4, Self.grassGroundPayloadByteCount)
        case Self.programGrassBlades: return (5, Self.grassBladesPayloadByteCount)
        case Self.programWaterSurface: return (6, Self.waterSurfacePayloadByteCount)
        default: return nil
        }
    }

    private static func readProgramIdentifier(
        reader: inout MeshLayerByteReader,
        materialIndex: Int
    ) throws -> String {
        let identifierLength = Int(try reader.readU16())
        guard identifierLength > 0 else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) has an empty program identifier"
            )
        }
        guard identifierLength <= Self.maximumProgramIdentifierBytes else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) program identifier exceeds \(Self.maximumProgramIdentifierBytes) bytes"
            )
        }
        let identifierBytes = Array(try reader.readBytes(identifierLength))
        guard let programID = String(bytes: identifierBytes, encoding: .utf8),
              isValidProgramIdentifier(identifierBytes) else {
            throw MeshLayerBinaryError.invalidData(
                "material \(materialIndex) program identifier must match [A-Za-z0-9._:-]+"
            )
        }
        return programID
    }

    private static func isValidProgramIdentifier(_ bytes: [UInt8]) -> Bool {
        guard !bytes.isEmpty,
              bytes.count <= Self.maximumProgramIdentifierBytes else {
            return false
        }
        for byte in bytes {
            let isAlphaNumeric = (48...57).contains(byte)
                || (65...90).contains(byte)
                || (97...122).contains(byte)
            let isPunctuation = byte == 46 // .
                || byte == 95 // _
                || byte == 58 // :
                || byte == 45 // -
            guard isAlphaNumeric || isPunctuation else {
                return false
            }
        }
        return true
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

    private static func readWaterSurfaceParameters(
        reader: inout MeshLayerByteReader,
        materialIndex: Int
    ) throws -> MeshLayerBinaryData.WaterSurfaceParameters {
        let label = "material \(materialIndex) water_surface"

        func finite(_ name: String) throws -> Float {
            try readFiniteF32(&reader, label: "\(label) \(name)")
        }
        func unit(_ name: String) throws -> Float {
            let value = try finite(name)
            guard value >= 0, value <= 1 else {
                throw MeshLayerBinaryError.invalidData(
                    "\(label) \(name) must be in 0...1"
                )
            }
            return value
        }
        func positive(_ name: String) throws -> Float {
            let value = try finite(name)
            guard value > 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "\(label) \(name) must be positive"
                )
            }
            return value
        }
        func nonNegative(_ name: String) throws -> Float {
            let value = try finite(name)
            guard value >= 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "\(label) \(name) must be non-negative"
                )
            }
            return value
        }
        func orderedPair(_ low: String, _ high: String) throws -> (Float, Float) {
            let lowValue = try finite(low)
            let highValue = try finite(high)
            guard lowValue < highValue else {
                throw MeshLayerBinaryError.invalidData(
                    "\(label) \(low) must be < \(high)"
                )
            }
            return (lowValue, highValue)
        }

        // 0..119: 5 geometry Gerstner waves (k, dirX, dirZ, omega, amplitude,
        // phase0). Inactive slots are zero; an active slot (amplitude > 0)
        // needs a positive k and a non-zero finite direction.
        var geometryWaves: [MeshLayerBinaryData.WaterSurfaceWave] = []
        geometryWaves.reserveCapacity(5)
        for slot in 0..<5 {
            let k = try nonNegative("geometry wave \(slot) k")
            let dirX = try finite("geometry wave \(slot) dirX")
            let dirZ = try finite("geometry wave \(slot) dirZ")
            let omega = try finite("geometry wave \(slot) omega")
            let amplitude = try nonNegative("geometry wave \(slot) amplitude")
            let phase0 = try finite("geometry wave \(slot) phase0")
            if amplitude > 0 {
                guard k > 0 else {
                    throw MeshLayerBinaryError.invalidData(
                        "\(label) geometry wave \(slot) with amplitude > 0 requires k > 0"
                    )
                }
                guard dirX != 0 || dirZ != 0 else {
                    throw MeshLayerBinaryError.invalidData(
                        "\(label) geometry wave \(slot) with amplitude > 0 requires a non-zero direction"
                    )
                }
            }
            geometryWaves.append(.init(
                k: k,
                dirX: dirX,
                dirZ: dirZ,
                omega: omega,
                amplitude: amplitude,
                phase0: phase0
            ))
        }

        // 120..311: 6 ripple waves (+ phaseNoiseWeight, lineWeight in 0...1).
        var rippleWaves: [MeshLayerBinaryData.WaterSurfaceRippleWave] = []
        rippleWaves.reserveCapacity(6)
        for slot in 0..<6 {
            let k = try nonNegative("ripple wave \(slot) k")
            let dirX = try finite("ripple wave \(slot) dirX")
            let dirZ = try finite("ripple wave \(slot) dirZ")
            let omega = try finite("ripple wave \(slot) omega")
            let amplitude = try nonNegative("ripple wave \(slot) amplitude")
            let phase0 = try finite("ripple wave \(slot) phase0")
            let phaseNoiseWeight = try unit("ripple wave \(slot) phaseNoiseWeight")
            let lineWeight = try unit("ripple wave \(slot) lineWeight")
            if amplitude > 0 {
                guard k > 0 else {
                    throw MeshLayerBinaryError.invalidData(
                        "\(label) ripple wave \(slot) with amplitude > 0 requires k > 0"
                    )
                }
                guard dirX != 0 || dirZ != 0 else {
                    throw MeshLayerBinaryError.invalidData(
                        "\(label) ripple wave \(slot) with amplitude > 0 requires a non-zero direction"
                    )
                }
            }
            rippleWaves.append(.init(
                k: k,
                dirX: dirX,
                dirZ: dirZ,
                omega: omega,
                amplitude: amplitude,
                phase0: phase0,
                phaseNoiseWeight: phaseNoiseWeight,
                lineWeight: lineWeight
            ))
        }

        // 312..575: 64 named scalars in the documented order, then two
        // reserved zero-bit float slots.
        let alphaCutoff = try finite("alphaCutoff")
        guard alphaCutoff > 0, alphaCutoff <= 1 else {
            throw MeshLayerBinaryError.invalidData(
                "\(label) alphaCutoff must be in (0, 1]"
            )
        }
        let (shoreFadeStart, shoreFadeEnd) = try orderedPair("shoreFadeStart", "shoreFadeEnd")
        let warpStrength = try nonNegative("warpStrength")
        let phaseNoiseGain = try nonNegative("phaseNoiseGain")
        let noiseWarpScale = try positive("noiseWarpScale")
        let noiseBroadScale = try positive("noiseBroadScale")
        let noiseCaustic1Scale = try positive("noiseCaustic1Scale")
        let noiseCaustic2Scale = try positive("noiseCaustic2Scale")
        let noiseBedScale = try positive("noiseBedScale")
        let noiseGlintScale = try positive("noiseGlintScale")
        let noiseCrestScale = try positive("noiseCrestScale")
        let noiseShoreScale = try positive("noiseShoreScale")
        let warpDriftRadius = try nonNegative("warpDriftRadius")
        let caustic1DriftRadius = try nonNegative("caustic1DriftRadius")
        let caustic2DriftRadius = try nonNegative("caustic2DriftRadius")
        let shoreDriftRadius = try nonNegative("shoreDriftRadius")
        let crestDriftRadius = try nonNegative("crestDriftRadius")
        let caustic1Width = try positive("caustic1Width")
        let caustic2Width = try positive("caustic2Width")
        let caustic2Weight = try nonNegative("caustic2Weight")
        let causticStrength = try unit("causticStrength")
        let causticMax = try positive("causticMax")
        let (causticPatchLow, causticPatchHigh) = try orderedPair("causticPatchLow", "causticPatchHigh")
        let (softLineLow, softLineHigh) = try orderedPair("softLineLow", "softLineHigh")
        let softLineFactor = try unit("softLineFactor")
        let (sharpLineLow, sharpLineHigh) = try orderedPair("sharpLineLow", "sharpLineHigh")
        let sharpLineFactor = try unit("sharpLineFactor")
        let lineBreakBase = try unit("lineBreakBase")
        let lineBreakGain = try unit("lineBreakGain")
        let (lineBreakLow, lineBreakHigh) = try orderedPair("lineBreakLow", "lineBreakHigh")
        let (crestGlowLow, crestGlowHigh) = try orderedPair("crestGlowLow", "crestGlowHigh")
        let crestGlowFactor = try unit("crestGlowFactor")
        let shadeHnWeight = try unit("shadeHnWeight")
        let shadeWaveHWeight = try unit("shadeWaveHWeight")
        let shadeNoiseWeight = try unit("shadeNoiseWeight")
        let shadeAddFactor = try unit("shadeAddFactor")
        let (lakebedLow, lakebedHigh) = try orderedPair("lakebedLow", "lakebedHigh")
        let lakebedStrength = try unit("lakebedStrength")
        let bedWobble = try nonNegative("bedWobble")
        let (shoreFoamLow, shoreFoamHigh) = try orderedPair("shoreFoamLow", "shoreFoamHigh")
        let shoreFoamNoiseOffset = try finite("shoreFoamNoiseOffset")
        let (crestFoamLow, crestFoamHigh) = try orderedPair("crestFoamLow", "crestFoamHigh")
        let (crestFoamBreakLow, crestFoamBreakHigh) =
            try orderedPair("crestFoamBreakLow", "crestFoamBreakHigh")
        let foamMix = try unit("foamMix")
        let (glintNoiseLow, glintNoiseHigh) = try orderedPair("glintNoiseLow", "glintNoiseHigh")
        let (glintWaveLow, glintWaveHigh) = try orderedPair("glintWaveLow", "glintWaveHigh")
        let fresnelF0 = try unit("fresnelF0")
        let (fresnelMapLow, fresnelMapHigh) = try orderedPair("fresnelMapLow", "fresnelMapHigh")
        let fresnelWeight = try unit("fresnelWeight")
        let (lodStart, lodEnd) = try orderedPair("lodStart", "lodEnd")

        for slot in 0..<2 {
            let reservedBits = try reader.readU32()
            guard reservedBits == 0 else {
                throw MeshLayerBinaryError.invalidData(
                    "\(label) reserved scalar \(slot) must be zero"
                )
            }
        }

        // 576..879: 19 RGBA entries (linear RGB finite >= 0; alpha finite and
        // unused — the deterministic encoder writes 1.0).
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
        let glintColor = try readFiniteNonNegativeRGB(&reader, label: "\(label) glintColor")
        let foamColor = try readFiniteNonNegativeRGB(&reader, label: "\(label) foamColor")
        let crestGlowColor = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) crestGlowColor"
        )
        let softLineColor = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) softLineColor"
        )
        let sharpLineColor = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) sharpLineColor"
        )
        let causticLineColor = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) causticLineColor"
        )
        let fresnelSkyColor = try readFiniteNonNegativeRGB(
            &reader, label: "\(label) fresnelSkyColor"
        )

        return MeshLayerBinaryData.WaterSurfaceParameters(
            geometryWaves: geometryWaves,
            rippleWaves: rippleWaves,
            alphaCutoff: alphaCutoff,
            shoreFadeStart: shoreFadeStart,
            shoreFadeEnd: shoreFadeEnd,
            warpStrength: warpStrength,
            phaseNoiseGain: phaseNoiseGain,
            noiseWarpScale: noiseWarpScale,
            noiseBroadScale: noiseBroadScale,
            noiseCaustic1Scale: noiseCaustic1Scale,
            noiseCaustic2Scale: noiseCaustic2Scale,
            noiseBedScale: noiseBedScale,
            noiseGlintScale: noiseGlintScale,
            noiseCrestScale: noiseCrestScale,
            noiseShoreScale: noiseShoreScale,
            warpDriftRadius: warpDriftRadius,
            caustic1DriftRadius: caustic1DriftRadius,
            caustic2DriftRadius: caustic2DriftRadius,
            shoreDriftRadius: shoreDriftRadius,
            crestDriftRadius: crestDriftRadius,
            caustic1Width: caustic1Width,
            caustic2Width: caustic2Width,
            caustic2Weight: caustic2Weight,
            causticStrength: causticStrength,
            causticMax: causticMax,
            causticPatchLow: causticPatchLow,
            causticPatchHigh: causticPatchHigh,
            softLineLow: softLineLow,
            softLineHigh: softLineHigh,
            softLineFactor: softLineFactor,
            sharpLineLow: sharpLineLow,
            sharpLineHigh: sharpLineHigh,
            sharpLineFactor: sharpLineFactor,
            lineBreakBase: lineBreakBase,
            lineBreakGain: lineBreakGain,
            lineBreakLow: lineBreakLow,
            lineBreakHigh: lineBreakHigh,
            crestGlowLow: crestGlowLow,
            crestGlowHigh: crestGlowHigh,
            crestGlowFactor: crestGlowFactor,
            shadeHnWeight: shadeHnWeight,
            shadeWaveHWeight: shadeWaveHWeight,
            shadeNoiseWeight: shadeNoiseWeight,
            shadeAddFactor: shadeAddFactor,
            lakebedLow: lakebedLow,
            lakebedHigh: lakebedHigh,
            lakebedStrength: lakebedStrength,
            bedWobble: bedWobble,
            shoreFoamLow: shoreFoamLow,
            shoreFoamHigh: shoreFoamHigh,
            shoreFoamNoiseOffset: shoreFoamNoiseOffset,
            crestFoamLow: crestFoamLow,
            crestFoamHigh: crestFoamHigh,
            crestFoamBreakLow: crestFoamBreakLow,
            crestFoamBreakHigh: crestFoamBreakHigh,
            foamMix: foamMix,
            glintNoiseLow: glintNoiseLow,
            glintNoiseHigh: glintNoiseHigh,
            glintWaveLow: glintWaveLow,
            glintWaveHigh: glintWaveHigh,
            fresnelF0: fresnelF0,
            fresnelMapLow: fresnelMapLow,
            fresnelMapHigh: fresnelMapHigh,
            fresnelWeight: fresnelWeight,
            lodStart: lodStart,
            lodEnd: lodEnd,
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
            glintColor: glintColor,
            foamColor: foamColor,
            crestGlowColor: crestGlowColor,
            softLineColor: softLineColor,
            sharpLineColor: sharpLineColor,
            causticLineColor: causticLineColor,
            fresnelSkyColor: fresnelSkyColor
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
