import Foundation
@testable import GaussianSplatRender

// Independent GMSL v1 fixture writer shared by the package tests. It encodes
// the documented single-version generic container directly, without calling
// into the package encoder or decoder.

func gmslAppendU16(_ data: inout [UInt8], _ value: UInt16) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
}

func gmslAppendU32(_ data: inout [UInt8], _ value: UInt32) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
    data.append(UInt8((value >> 16) & 0xFF))
    data.append(UInt8((value >> 24) & 0xFF))
}

func gmslAppendF32(_ data: inout [UInt8], _ value: Float) {
    gmslAppendU32(&data, value.bitPattern)
}

func gmslAppendF32x4(_ data: inout [UInt8], _ value: (Float, Float, Float, Float)) {
    gmslAppendF32(&data, value.0)
    gmslAppendF32(&data, value.1)
    gmslAppendF32(&data, value.2)
    gmslAppendF32(&data, value.3)
}

struct GMSLFixture {
    struct Vertex {
        var position: (Float, Float, Float) = (0, 0, 0)
        var normal: (Float, Float, Float) = (0, 1, 0)
        var uv: (Float, Float) = (0, 0)
        var color: (UInt8, UInt8, UInt8, UInt8) = (255, 255, 255, 255)
        var style: (UInt8, UInt8, UInt8, UInt8) = (0, 128, 255, 64)
    }

    struct Submesh {
        var indexOffset: UInt32
        var indexCount: UInt32
        var materialIndex: UInt32
    }

    struct Material {
        var flags: UInt16 = 0
        var blend: UInt8 = 0
        var cull: UInt8 = 0
        var depth: UInt8 = 0
        var reserved: UInt8 = 0
        var color: (Float, Float, Float, Float) = (1, 1, 1, 1)
        var scroll: (Float, Float) = (0, 0)
        var programID: String = "gaussian.unlit"
        var programIDBytesOverride: [UInt8]?
        var programIDLengthOverride: UInt16?
        var payload: [UInt8] = []
        var payloadLengthOverride: UInt32?
        var textureIndices: [Int32] = []
        var textureBindingCountOverride: UInt16?
    }

    struct Texture {
        var path: String
        var wrapFlags: UInt16 = 0
    }

    var magic: [UInt8] = Array("GMSL".utf8)
    var version: UInt16 = 1
    var headerFlags: UInt16 = 0
    var reservedHeader: UInt16 = 0
    var vertexCountOverride: UInt32?
    var indexCountOverride: UInt32?
    var materialCountOverride: UInt32?
    var textureCountOverride: UInt32?
    var submeshCountOverride: UInt32?
    var vertexLayout: UInt16 = 0
    var vertexStride: UInt32 = 40
    var vertices: [Vertex] = []
    var rawVertexData: [UInt8] = []
    var indices: [UInt32] = []
    var submeshes: [Submesh] = []
    var materials: [Material] = []
    var textures: [Texture] = []
    var rawTexturePathOverride: (length: UInt16, bytes: [UInt8], wraps: [UInt16])?
    var trailing: [UInt8] = []

    private var computedVertexCount: UInt32 {
        if vertexLayout == 0 {
            return UInt32(vertices.count)
        }
        return UInt32(rawVertexData.count / max(Int(vertexStride), 1))
    }

    func encoded() -> Data {
        var data = magic
        gmslAppendU16(&data, version)
        gmslAppendU16(&data, headerFlags)
        gmslAppendU32(&data, vertexCountOverride ?? computedVertexCount)
        gmslAppendU32(&data, indexCountOverride ?? UInt32(indices.count))
        gmslAppendU32(&data, materialCountOverride ?? UInt32(materials.count))
        gmslAppendU32(&data, textureCountOverride ?? UInt32(textures.count))
        gmslAppendU32(&data, submeshCountOverride ?? UInt32(submeshes.count))
        gmslAppendU16(&data, vertexLayout)
        gmslAppendU16(&data, reservedHeader)
        gmslAppendU32(&data, vertexStride)

        if vertexLayout == 0 {
            for vertex in vertices {
                gmslAppendF32(&data, vertex.position.0)
                gmslAppendF32(&data, vertex.position.1)
                gmslAppendF32(&data, vertex.position.2)
                gmslAppendF32(&data, vertex.normal.0)
                gmslAppendF32(&data, vertex.normal.1)
                gmslAppendF32(&data, vertex.normal.2)
                gmslAppendF32(&data, vertex.uv.0)
                gmslAppendF32(&data, vertex.uv.1)
                data.append(contentsOf: [
                    vertex.color.0, vertex.color.1, vertex.color.2, vertex.color.3,
                    vertex.style.0, vertex.style.1, vertex.style.2, vertex.style.3,
                ])
            }
        } else {
            data.append(contentsOf: rawVertexData)
        }
        for index in indices {
            gmslAppendU32(&data, index)
        }
        for submesh in submeshes {
            gmslAppendU32(&data, submesh.indexOffset)
            gmslAppendU32(&data, submesh.indexCount)
            gmslAppendU32(&data, submesh.materialIndex)
        }
        for material in materials {
            gmslAppendU16(&data, material.flags)
            data.append(material.blend)
            data.append(material.cull)
            data.append(material.depth)
            data.append(material.reserved)
            gmslAppendF32x4(&data, material.color)
            gmslAppendF32(&data, material.scroll.0)
            gmslAppendF32(&data, material.scroll.1)
            let identifier = material.programIDBytesOverride ?? Array(material.programID.utf8)
            gmslAppendU16(&data, material.programIDLengthOverride ?? UInt16(identifier.count))
            data.append(contentsOf: identifier)
            gmslAppendU32(
                &data,
                material.payloadLengthOverride ?? UInt32(material.payload.count)
            )
            data.append(contentsOf: material.payload)
            gmslAppendU16(
                &data,
                material.textureBindingCountOverride ?? UInt16(material.textureIndices.count)
            )
            for textureIndex in material.textureIndices {
                gmslAppendU32(&data, UInt32(bitPattern: textureIndex))
            }
        }
        if let rawTexturePathOverride {
            gmslAppendU16(&data, rawTexturePathOverride.length)
            data.append(contentsOf: rawTexturePathOverride.bytes)
            for wrap in rawTexturePathOverride.wraps {
                gmslAppendU16(&data, wrap)
            }
        } else {
            for texture in textures {
                let bytes = Array(texture.path.utf8)
                gmslAppendU16(&data, UInt16(bytes.count))
                data.append(contentsOf: bytes)
                gmslAppendU16(&data, texture.wrapFlags)
            }
        }
        data.append(contentsOf: trailing)
        return Data(data)
    }
}

func gmslStylePayload(_ style: GMSLStyle = GMSLStyle()) -> [UInt8] {
    var data: [UInt8] = []
    gmslAppendU16(&data, style.flags)
    gmslAppendU16(&data, style.reserved)
    gmslAppendF32(&data, style.thresholdLow)
    gmslAppendF32(&data, style.thresholdHigh)
    for component in [
        style.shadow.0, style.shadow.1, style.shadow.2, style.shadow.3,
        style.mid.0, style.mid.1, style.mid.2, style.mid.3,
        style.lit.0, style.lit.1, style.lit.2, style.lit.3,
        style.rimColor.0, style.rimColor.1, style.rimColor.2, style.rimColor.3,
        style.rimParams.0, style.rimParams.1, style.rimParams.2, style.rimParams.3,
    ] {
        gmslAppendF32(&data, component)
    }
    gmslAppendF32(&data, style.alphaCutoff)
    for component in [style.wind.0, style.wind.1, style.wind.2, style.wind.3] {
        gmslAppendF32(&data, component)
    }
    return data
}

func gmslWaterPayload(_ water: GMSLWater = GMSLWater()) -> [UInt8] {
    var data: [UInt8] = []
    for value in [
        water.k, water.curv, water.speed, water.origin.0,
        water.origin.1, water.shoreFoam.0, water.shoreFoam.1,
        water.shoreFoamNoiseOffset, water.crestFoam.0,
        water.crestFoam.1, water.foamMix, water.goldNoise.0,
        water.goldNoise.1, water.goldWave.0, water.goldWave.1,
        water.lakebedRange.0, water.lakebedRange.1,
        water.lakebedStrength, water.crestAdd, water.alphaCutoff,
        water.waveNoiseScale, water.lakebedNoiseScale,
        water.goldNoiseScale,
    ] {
        gmslAppendF32(&data, value)
    }
    gmslAppendU32(&data, 0) // params5.w reserved
    for color in [
        water.l1Color0, water.l1Color1, water.l1Color2,
        water.l1Color3, water.l1Color4,
        water.lakebedColor0, water.lakebedColor1,
        water.crestColor0, water.crestColor1, water.crestColor2,
        water.crestColor3, water.crestColor4,
        water.goldColor, water.foamColor,
    ] {
        gmslAppendF32x4(&data, color)
    }
    return data
}

func gmslLawnPayload(_ lawn: GMSLLawn = GMSLLawn()) -> [UInt8] {
    var data: [UInt8] = []
    gmslAppendU32(&data, lawn.shellCount)
    gmslAppendF32(&data, lawn.shellHeight)
    gmslAppendF32(&data, lawn.alphaCutoff)
    gmslAppendF32x4(&data, lawn.rootColor)
    gmslAppendF32x4(&data, lawn.tipColor)
    gmslAppendF32(&data, lawn.tileScale.0)
    gmslAppendF32(&data, lawn.tileScale.1)
    gmslAppendF32(&data, lawn.wind.0)
    gmslAppendF32(&data, lawn.wind.1)
    gmslAppendF32(&data, lawn.wind.2)
    gmslAppendF32(&data, lawn.wind.3)
    gmslAppendF32(&data, lawn.windHeightWeight)
    gmslAppendF32(&data, lawn.topDensity)
    return data
}

func gmslGrassGroundPayload(_ grass: GMSLGrassGround = GMSLGrassGround()) -> [UInt8] {
    var data: [UInt8] = []
    gmslAppendF32x4(&data, grass.bandColor)
    return data
}

func gmslWaterSurfacePayload(_ water: GMSLWaterSurface = GMSLWaterSurface()) -> [UInt8] {
    var data: [UInt8] = []
    for wave in water.geoWaves {
        for value in [wave.k, wave.dirX, wave.dirZ, wave.omega,
                      wave.amplitude, wave.phase0] {
            gmslAppendF32(&data, value)
        }
    }
    for wave in water.rippleWaves {
        for value in [wave.k, wave.dirX, wave.dirZ, wave.omega,
                      wave.amplitude, wave.phase0,
                      wave.phaseNoiseWeight, wave.lineWeight] {
            gmslAppendF32(&data, value)
        }
    }
    for value in [
        water.alphaCutoff, water.shoreFadeStart, water.shoreFadeEnd,
        water.warpStrength, water.phaseNoiseGain,
        water.noiseWarpScale, water.noiseBroadScale,
        water.noiseCaustic1Scale, water.noiseCaustic2Scale,
        water.noiseBedScale, water.noiseGlintScale,
        water.noiseCrestScale, water.noiseShoreScale,
        water.warpDriftRadius, water.caustic1DriftRadius,
        water.caustic2DriftRadius, water.shoreDriftRadius,
        water.crestDriftRadius,
        water.caustic1Width, water.caustic2Width,
        water.caustic2Weight, water.causticStrength, water.causticMax,
        water.causticPatchLow, water.causticPatchHigh,
        water.softLineLow, water.softLineHigh, water.softLineFactor,
        water.sharpLineLow, water.sharpLineHigh, water.sharpLineFactor,
        water.lineBreakBase, water.lineBreakGain,
        water.lineBreakLow, water.lineBreakHigh,
        water.crestGlowLow, water.crestGlowHigh, water.crestGlowFactor,
        water.shadeHnWeight, water.shadeWaveHWeight,
        water.shadeNoiseWeight, water.shadeAddFactor,
        water.lakebedLow, water.lakebedHigh, water.lakebedStrength,
        water.bedWobble,
        water.shoreFoamLow, water.shoreFoamHigh,
        water.shoreFoamNoiseOffset,
        water.crestFoamLow, water.crestFoamHigh,
        water.crestFoamBreakLow, water.crestFoamBreakHigh,
        water.foamMix,
        water.glintNoiseLow, water.glintNoiseHigh,
        water.glintWaveLow, water.glintWaveHigh,
        water.fresnelF0, water.fresnelMapLow, water.fresnelMapHigh,
        water.fresnelWeight,
        water.lodStart, water.lodEnd,
    ] {
        gmslAppendF32(&data, value)
    }
    gmslAppendU32(&data, 0)
    gmslAppendU32(&data, 0)
    for color in [
        water.l1Color0, water.l1Color1, water.l1Color2,
        water.l1Color3, water.l1Color4,
        water.lakebedColor0, water.lakebedColor1,
        water.crestColor0, water.crestColor1, water.crestColor2,
        water.crestColor3, water.crestColor4,
        water.glintColor, water.foamColor, water.crestGlowColor,
        water.softLineColor, water.sharpLineColor,
        water.causticLineColor, water.fresnelSkyColor,
    ] {
        gmslAppendF32x4(&data, color)
    }
    return data
}

struct GMSLStyle {
    var flags: UInt16 = 0x0F
    var reserved: UInt16 = 0
    var thresholdLow: Float = 0.35
    var thresholdHigh: Float = 0.65
    var shadow: (Float, Float, Float, Float) = (0.55, 0.62, 0.85, 1)
    var mid: (Float, Float, Float, Float) = (0.80, 0.84, 1.0, 1)
    var lit: (Float, Float, Float, Float) = (1.05, 1.0, 0.95, 1)
    var rimColor: (Float, Float, Float, Float) = (0.4, 0.8, 1.0, 1)
    var rimParams: (Float, Float, Float, Float) = (0.35, 3.0, 0, 0)
    var alphaCutoff: Float = 0.5
    var wind: (Float, Float, Float, Float) = (0.04, 1.5, 1.8, 0.2)
}

struct GMSLWater {
    var k: Float = 10.5
    var curv: Float = 0.70
    var speed: Float = 0.3590392
    var origin: (Float, Float) = (0.75, -0.15)
    var shoreFoam: (Float, Float) = (0.965, 0.99)
    var shoreFoamNoiseOffset: Float = 0.03
    var crestFoam: (Float, Float) = (0.988, 1.0)
    var foamMix: Float = 0.5
    var goldNoise: (Float, Float) = (0.66, 0.82)
    var goldWave: (Float, Float) = (0.45, 0.75)
    var lakebedRange: (Float, Float) = (0.52, 0.98)
    var lakebedStrength: Float = 0.42
    var crestAdd: Float = 0.5
    var alphaCutoff: Float = 0.9925
    var waveNoiseScale: Float = 1.5
    var lakebedNoiseScale: Float = 2.6
    var goldNoiseScale: Float = 12.0
    var l1Color0: (Float, Float, Float, Float) = (0.02, 0.075, 0.17, 1)
    var l1Color1: (Float, Float, Float, Float) = (0.04, 0.20, 0.32, 1)
    var l1Color2: (Float, Float, Float, Float) = (0.08, 0.36, 0.46, 1)
    var l1Color3: (Float, Float, Float, Float) = (0.22, 0.66, 0.66, 1)
    var l1Color4: (Float, Float, Float, Float) = (0.36, 0.84, 0.84, 1)
    var lakebedColor0: (Float, Float, Float, Float) = (0.10, 0.34, 0.28, 1)
    var lakebedColor1: (Float, Float, Float, Float) = (0.28, 0.62, 0.50, 1)
    var crestColor0: (Float, Float, Float, Float) = (0, 0, 0, 1)
    var crestColor1: (Float, Float, Float, Float) = (0.01, 0.03, 0.03, 1)
    var crestColor2: (Float, Float, Float, Float) = (0.05, 0.13, 0.11, 1)
    var crestColor3: (Float, Float, Float, Float) = (0.11, 0.24, 0.21, 1)
    var crestColor4: (Float, Float, Float, Float) = (0.16, 0.32, 0.28, 1)
    var goldColor: (Float, Float, Float, Float) = (1.0, 0.82, 0.34, 1)
    var foamColor: (Float, Float, Float, Float) = (0.84, 0.96, 1.0, 1)
}

struct GMSLGrassGround {
    var bandColor: (Float, Float, Float, Float) = (0.62, 0.74, 0.82, 1)
}

// GMSL v3 kind = 6 water_surface: the documented 880-byte block written
// field by field as an independent source of truth for the decoder.
struct GMSLWaterSurface {
    struct GeoWave {
        var k: Float = 0
        var dirX: Float = 0
        var dirZ: Float = 0
        var omega: Float = 0
        var amplitude: Float = 0
        var phase0: Float = 0
    }

    struct Ripple {
        var k: Float = 0
        var dirX: Float = 0
        var dirZ: Float = 0
        var omega: Float = 0
        var amplitude: Float = 0
        var phase0: Float = 0
        var phaseNoiseWeight: Float = 0
        var lineWeight: Float = 0
    }

    var geoWaves: [GeoWave] = [
        .init(k: 0.85, dirX: 0.9271839, dirZ: 0.3746066, omega: 2.5132742,
              amplitude: 0.18, phase0: 0.4),
        .init(k: 1.30, dirX: -0.3746066, dirZ: 0.9271839, omega: 3.7699112,
              amplitude: 0.09, phase0: 2.1),
        .init(k: 2.10, dirX: 0.9271839, dirZ: 0.3746066, omega: 5.0265482,
              amplitude: 0.05, phase0: 4.4),
        .init(), .init(),
    ]
    var rippleWaves: [Ripple] = [
        .init(k: 3.1, dirX: 1.0, dirZ: 0.15, omega: 6.2831853,
              amplitude: 1.0, phase0: 0.7, phaseNoiseWeight: 0.8, lineWeight: 0.9),
        .init(k: 5.2, dirX: -0.45, dirZ: 0.89, omega: 8.7964594,
              amplitude: 0.7, phase0: 2.9, phaseNoiseWeight: 0.5, lineWeight: 0.6),
        .init(k: 7.7, dirX: 0.62, dirZ: -0.78, omega: 11.3097336,
              amplitude: 0.5, phase0: 5.1, phaseNoiseWeight: 0.3, lineWeight: 0.4),
        .init(k: 11.3, dirX: 0.10, dirZ: 0.99, omega: 13.8230077,
              amplitude: 0.35, phase0: 1.3, phaseNoiseWeight: 0.6, lineWeight: 0.3),
        .init(), .init(),
    ]

    // 64 named scalars in the exact block order.
    var alphaCutoff: Float = 0.9925
    var shoreFadeStart: Float = 0.90
    var shoreFadeEnd: Float = 0.992
    var warpStrength: Float = 0.38
    var phaseNoiseGain: Float = 1.25
    var noiseWarpScale: Float = 0.045
    var noiseBroadScale: Float = 0.028
    var noiseCaustic1Scale: Float = 0.085
    var noiseCaustic2Scale: Float = 0.155
    var noiseBedScale: Float = 0.12
    var noiseGlintScale: Float = 0.26
    var noiseCrestScale: Float = 0.19
    var noiseShoreScale: Float = 0.09
    var warpDriftRadius: Float = 0.16
    var caustic1DriftRadius: Float = 0.11
    var caustic2DriftRadius: Float = 0.23
    var shoreDriftRadius: Float = 0.19
    var crestDriftRadius: Float = 0.27
    var caustic1Width: Float = 0.055
    var caustic2Width: Float = 0.075
    var caustic2Weight: Float = 0.65
    var causticStrength: Float = 0.55
    var causticMax: Float = 0.42
    var causticPatchLow: Float = 0.32
    var causticPatchHigh: Float = 0.72
    var softLineLow: Float = 0.34
    var softLineHigh: Float = 0.62
    var softLineFactor: Float = 0.36
    var sharpLineLow: Float = 0.55
    var sharpLineHigh: Float = 0.81
    var sharpLineFactor: Float = 0.52
    var lineBreakBase: Float = 0.45
    var lineBreakGain: Float = 0.55
    var lineBreakLow: Float = 0.35
    var lineBreakHigh: Float = 0.78
    var crestGlowLow: Float = 0.36
    var crestGlowHigh: Float = 0.76
    var crestGlowFactor: Float = 0.30
    var shadeHnWeight: Float = 0.34
    var shadeWaveHWeight: Float = 0.38
    var shadeNoiseWeight: Float = 0.28
    var shadeAddFactor: Float = 0.50
    var lakebedLow: Float = 0.52
    var lakebedHigh: Float = 0.98
    var lakebedStrength: Float = 0.42
    var bedWobble: Float = 0.08
    var shoreFoamLow: Float = 0.90
    var shoreFoamHigh: Float = 0.985
    var shoreFoamNoiseOffset: Float = 0.035
    var crestFoamLow: Float = 0.72
    var crestFoamHigh: Float = 0.94
    var crestFoamBreakLow: Float = 0.33
    var crestFoamBreakHigh: Float = 0.73
    var foamMix: Float = 0.50
    var glintNoiseLow: Float = 0.60
    var glintNoiseHigh: Float = 0.82
    var glintWaveLow: Float = 0.42
    var glintWaveHigh: Float = 0.78
    var fresnelF0: Float = 0.02
    var fresnelMapLow: Float = 0.25
    var fresnelMapHigh: Float = 0.90
    var fresnelWeight: Float = 0.13
    var lodStart: Float = 14.0
    var lodEnd: Float = 48.0

    // 19 RGBA entries (linear RGB; alpha unused, written 1.0).
    var l1Color0: (Float, Float, Float, Float) = (0.020, 0.075, 0.170, 1)
    var l1Color1: (Float, Float, Float, Float) = (0.042, 0.210, 0.330, 1)
    var l1Color2: (Float, Float, Float, Float) = (0.090, 0.395, 0.480, 1)
    var l1Color3: (Float, Float, Float, Float) = (0.240, 0.700, 0.690, 1)
    var l1Color4: (Float, Float, Float, Float) = (0.390, 0.860, 0.830, 1)
    var lakebedColor0: (Float, Float, Float, Float) = (0.09, 0.31, 0.26, 1)
    var lakebedColor1: (Float, Float, Float, Float) = (0.30, 0.65, 0.52, 1)
    var crestColor0: (Float, Float, Float, Float) = (0, 0, 0, 1)
    var crestColor1: (Float, Float, Float, Float) = (0.008, 0.026, 0.028, 1)
    var crestColor2: (Float, Float, Float, Float) = (0.045, 0.125, 0.115, 1)
    var crestColor3: (Float, Float, Float, Float) = (0.105, 0.245, 0.215, 1)
    var crestColor4: (Float, Float, Float, Float) = (0.165, 0.335, 0.290, 1)
    var glintColor: (Float, Float, Float, Float) = (0.62, 0.90, 1.0, 1)
    var foamColor: (Float, Float, Float, Float) = (0.88, 0.97, 0.96, 1)
    var crestGlowColor: (Float, Float, Float, Float) = (0.30, 0.62, 0.66, 1)
    var softLineColor: (Float, Float, Float, Float) = (0.36, 0.74, 0.78, 1)
    var sharpLineColor: (Float, Float, Float, Float) = (0.55, 0.95, 0.98, 1)
    var causticLineColor: (Float, Float, Float, Float) = (0.42, 0.86, 0.90, 1)
    var fresnelSkyColor: (Float, Float, Float, Float) = (0.10, 0.16, 0.24, 1)
}

struct GMSLLawn {
    var shellCount: UInt32 = 4
    var shellHeight: Float = 0.22
    var alphaCutoff: Float = 0.45
    var rootColor: (Float, Float, Float, Float) = (0.05, 0.16, 0.14, 1)
    var tipColor: (Float, Float, Float, Float) = (0.25, 0.55, 0.38, 1)
    var tileScale: (Float, Float) = (6.0, 6.0)
    var wind: (Float, Float, Float, Float) = (0.05, 1.4, 1.7, 0.3)
    var windHeightWeight: Float = 1.5
    var topDensity: Float = 0.55
}

func gmslMinimalFixture(
    materials: [GMSLFixture.Material] = [GMSLFixture.Material()],
    textures: [GMSLFixture.Texture] = [],
    flags: UInt16 = 0
) -> GMSLFixture {
    var fixture = GMSLFixture()
    fixture.vertices = [
        .init(position: (0, 0, 0), uv: (0, 0)),
        .init(position: (1, 0, 0), uv: (1, 0)),
        .init(position: (0, 1, 0), uv: (0, 1)),
    ]
    fixture.indices = [0, 1, 2]
    fixture.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 0)]
    fixture.materials = materials.map { material in
        var copy = material
        copy.flags |= flags
        return copy
    }
    fixture.textures = textures
    return fixture
}

func gmslCustomFixture(
    stride: Int = 12,
    programID: String = "app.optical_art",
    payload: [UInt8] = [0xDE, 0xAD, 0xBE, 0xEF],
    rawVertexData: [UInt8]? = nil
) -> GMSLFixture {
    var fixture = GMSLFixture()
    fixture.vertexLayout = 1
    fixture.vertexStride = UInt32(stride)
    fixture.rawVertexData = rawVertexData ?? Array(repeating: 0, count: stride * 3)
    fixture.indices = [0, 1, 2]
    fixture.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 0)]
    fixture.materials = [
        .init(
            flags: 0x1,
            programID: programID,
            payload: payload
        ),
    ]
    return fixture
}
