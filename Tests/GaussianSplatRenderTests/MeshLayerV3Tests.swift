import XCTest
import Metal
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

// MARK: - Independent GMSL v3 fixture writer
//
// Encodes the documented v3 byte layout directly so decode tests have an
// independent source of truth.

private func v3AppendU16(_ data: inout Data, _ value: UInt16) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
}

private func v3AppendU32(_ data: inout Data, _ value: UInt32) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
    data.append(UInt8((value >> 16) & 0xFF))
    data.append(UInt8((value >> 24) & 0xFF))
}

private func v3AppendF32(_ data: inout Data, _ value: Float) {
    v3AppendU32(&data, value.bitPattern)
}

private struct MeshV3Fixture {
    struct Vertex {
        var position: (Float, Float, Float)
        var normal: (Float, Float, Float)
        var uv: (Float, Float)
        var color: (UInt8, UInt8, UInt8, UInt8)
        var style: (UInt8, UInt8, UInt8, UInt8)
    }

    struct Submesh {
        var indexOffset: UInt32
        var indexCount: UInt32
        var materialIndex: UInt32
    }

    struct Style {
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

    struct Water {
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

    struct GrassGround {
        var bandColor: (Float, Float, Float, Float) = (0.62, 0.74, 0.82, 1)
    }

    struct Lawn {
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

    struct Material {
        var flags: UInt16 = 0x1
        var kind: UInt8 = 0
        var reserved: UInt8 = 0
        var color: (Float, Float, Float, Float) = (1, 1, 1, 1)
        var textureIndex: Int32 = -1
        var scroll: (Float, Float)? = nil
        var style: Style? = nil
        var water: Water? = nil
        var lawn: Lawn? = nil
        var grassGround: GrassGround? = nil
    }

    struct Texture {
        var path: String
        var wrapFlags: UInt16 = 1
    }

    var version: UInt16 = 3
    var flagsOverride: UInt16?
    var vertices: [Vertex] = []
    var indices: [UInt32] = []
    var submeshes: [Submesh] = []
    var materials: [Material] = []
    var textures: [Texture] = []
    var trailing: [UInt8] = []

    func encoded() -> Data {
        var data = Data()
        data.append(contentsOf: Array("GMSL".utf8))
        v3AppendU16(&data, version)
        var flags: UInt16 = 1 << 0
        if materials.contains(where: { $0.scroll != nil }) { flags |= 1 << 1 }
        v3AppendU16(&data, flagsOverride ?? flags)
        v3AppendU32(&data, UInt32(vertices.count))
        v3AppendU32(&data, UInt32(indices.count))
        v3AppendU32(&data, UInt32(materials.count))
        v3AppendU32(&data, UInt32(textures.count))
        v3AppendU32(&data, UInt32(submeshes.count))

        for vertex in vertices {
            v3AppendF32(&data, vertex.position.0)
            v3AppendF32(&data, vertex.position.1)
            v3AppendF32(&data, vertex.position.2)
            v3AppendF32(&data, vertex.normal.0)
            v3AppendF32(&data, vertex.normal.1)
            v3AppendF32(&data, vertex.normal.2)
            v3AppendF32(&data, vertex.uv.0)
            v3AppendF32(&data, vertex.uv.1)
            data.append(contentsOf: [
                vertex.color.0, vertex.color.1, vertex.color.2, vertex.color.3,
                vertex.style.0, vertex.style.1, vertex.style.2, vertex.style.3,
            ])
        }
        for index in indices { v3AppendU32(&data, index) }
        for submesh in submeshes {
            v3AppendU32(&data, submesh.indexOffset)
            v3AppendU32(&data, submesh.indexCount)
            v3AppendU32(&data, submesh.materialIndex)
        }
        let writeScroll = (flagsOverride ?? flags) & 2 != 0
        for material in materials {
            v3AppendU16(&data, material.flags)
            data.append(material.kind)
            data.append(material.reserved)
            v3AppendF32(&data, material.color.0)
            v3AppendF32(&data, material.color.1)
            v3AppendF32(&data, material.color.2)
            v3AppendF32(&data, material.color.3)
            v3AppendU32(&data, UInt32(bitPattern: material.textureIndex))
            if writeScroll {
                let scroll = material.scroll ?? (0, 0)
                v3AppendF32(&data, scroll.0)
                v3AppendF32(&data, scroll.1)
            }
            switch material.kind {
            case 0:
                break
            case 1:
                let style = material.style ?? Style()
                v3AppendU16(&data, style.flags)
                v3AppendU16(&data, style.reserved)
                v3AppendF32(&data, style.thresholdLow)
                v3AppendF32(&data, style.thresholdHigh)
                for component in [
                    style.shadow.0, style.shadow.1, style.shadow.2, style.shadow.3,
                    style.mid.0, style.mid.1, style.mid.2, style.mid.3,
                    style.lit.0, style.lit.1, style.lit.2, style.lit.3,
                    style.rimColor.0, style.rimColor.1, style.rimColor.2, style.rimColor.3,
                    style.rimParams.0, style.rimParams.1, style.rimParams.2, style.rimParams.3,
                ] {
                    v3AppendF32(&data, component)
                }
                v3AppendF32(&data, style.alphaCutoff)
                for component in [style.wind.0, style.wind.1, style.wind.2, style.wind.3] {
                    v3AppendF32(&data, component)
                }
            case 2:
                let water = material.water ?? Water()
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
                    v3AppendF32(&data, value)
                }
                v3AppendU32(&data, 0) // params5.w reserved
                for color in [
                    water.l1Color0, water.l1Color1, water.l1Color2,
                    water.l1Color3, water.l1Color4,
                    water.lakebedColor0, water.lakebedColor1,
                    water.crestColor0, water.crestColor1, water.crestColor2,
                    water.crestColor3, water.crestColor4,
                    water.goldColor, water.foamColor,
                ] {
                    v3AppendF32(&data, color.0)
                    v3AppendF32(&data, color.1)
                    v3AppendF32(&data, color.2)
                    v3AppendF32(&data, color.3)
                }
            case 3:
                let lawn = material.lawn ?? Lawn()
                v3AppendU32(&data, lawn.shellCount)
                v3AppendF32(&data, lawn.shellHeight)
                v3AppendF32(&data, lawn.alphaCutoff)
                for color in [lawn.rootColor, lawn.tipColor] {
                    v3AppendF32(&data, color.0)
                    v3AppendF32(&data, color.1)
                    v3AppendF32(&data, color.2)
                    v3AppendF32(&data, color.3)
                }
                v3AppendF32(&data, lawn.tileScale.0)
                v3AppendF32(&data, lawn.tileScale.1)
                v3AppendF32(&data, lawn.wind.0)
                v3AppendF32(&data, lawn.wind.1)
                v3AppendF32(&data, lawn.wind.2)
                v3AppendF32(&data, lawn.wind.3)
                v3AppendF32(&data, lawn.windHeightWeight)
                v3AppendF32(&data, lawn.topDensity)
            case 4:
                let grass = material.grassGround ?? GrassGround()
                v3AppendF32(&data, grass.bandColor.0)
                v3AppendF32(&data, grass.bandColor.1)
                v3AppendF32(&data, grass.bandColor.2)
                v3AppendF32(&data, grass.bandColor.3)
            case 5:
                break
            default:
                break
            }
        }
        for texture in textures {
            let bytes = Array(texture.path.utf8)
            v3AppendU16(&data, UInt16(bytes.count))
            data.append(contentsOf: bytes)
            v3AppendU16(&data, texture.wrapFlags)
        }
        data.append(contentsOf: trailing)
        return data
    }
}

private func fullV3Fixture() -> MeshV3Fixture {
    var fixture = MeshV3Fixture()
    fixture.vertices = [
        .init(position: (-1, 0, 2), normal: (0, 1, 0), uv: (0, 0),
              color: (255, 128, 64, 200), style: (0, 128, 255, 64)),
        .init(position: (3, 2, -4), normal: (0, 0, 1), uv: (1, 0),
              color: (255, 255, 255, 255), style: (255, 0, 128, 192)),
        .init(position: (0.5, -1.5, 0.25), normal: (1, 0, 0), uv: (0.25, 0.75),
              color: (40, 80, 120, 255), style: (128, 128, 128, 128)),
    ]
    fixture.indices = Array(repeating: [UInt32(0), 1, 2], count: 6).flatMap { $0 }
    fixture.submeshes = (0..<6).map { index in
        .init(indexOffset: UInt32(index * 3), indexCount: 3, materialIndex: UInt32(index))
    }
    fixture.textures = [
        .init(path: "env/grass.png", wrapFlags: 0x1),
        .init(path: "env/water.png", wrapFlags: 0x5),
    ]
    fixture.materials = [
        // unlit, no scroll
        .init(flags: 0x1, kind: 0, color: (0.5, 0.6, 0.7, 1), textureIndex: 0),
        // stylized with scroll
        .init(flags: 0x1, kind: 1, color: (1, 1, 1, 1), textureIndex: 1,
              scroll: (0.01, -0.02), style: MeshV3Fixture.Style()),
        // water, no scroll
        .init(flags: 0x1, kind: 2, color: (1, 1, 1, 1), textureIndex: -1,
              water: MeshV3Fixture.Water()),
        // legacy lawn with scroll
        .init(flags: 0x1, kind: 3, color: (1, 1, 1, 1), textureIndex: 0,
              scroll: (0.03, 0.04), lawn: MeshV3Fixture.Lawn()),
        // grass_ground, no scroll
        .init(flags: 0x1, kind: 4, color: (1, 1, 1, 1), textureIndex: 0,
              grassGround: MeshV3Fixture.GrassGround()),
        // grass_blades, untextured no scroll
        .init(flags: 0x1, kind: 5, color: (0.9, 0.95, 1.0, 1), textureIndex: -1),
    ]
    return fixture
}

private func assertV3Throws(
    _ fixture: MeshV3Fixture,
    file: StaticString = #filePath,
    line: UInt = #line,
    _ check: (GaussianSplatMeshLayerError) -> Void
) {
    do {
        _ = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        XCTFail("Expected GaussianSplatMeshLayerError", file: file, line: line)
    } catch let error as GaussianSplatMeshLayerError {
        check(error)
    } catch {
        XCTFail("Unexpected error type: \(error)", file: file, line: line)
    }
}

final class MeshLayerV3FormatTests: XCTestCase {
    func testDecodesV3AllSixKinds() throws {
        let layer = try GaussianSplatMeshLayer.load(data: fullV3Fixture().encoded())
        XCTAssertEqual(layer.version, 3)
        XCTAssertEqual(layer.versionDescription, "GMSL v3")
        XCTAssertTrue(layer.hasVertexColors)
        XCTAssertTrue(layer.hasVertexNormals)
        XCTAssertTrue(layer.hasStylizedMaterials)
        XCTAssertNil(layer.vertexSway)
        XCTAssertEqual(layer.vertices.count, 3)
        XCTAssertEqual(layer.vertices[0].normal, SIMD3(0, 1, 0))
        XCTAssertEqual(layer.vertices[0].style, SIMD4(0, 128.0 / 255, 1, 64.0 / 255))
        XCTAssertEqual(layer.bounds.min, SIMD3(-1, -1.5, -4))
        XCTAssertEqual(layer.bounds.max, SIMD3(3, 2, 2))

        XCTAssertEqual(layer.materials.count, 6)
        let unlit = layer.materials[0]
        XCTAssertEqual(unlit.kind, .unlit)
        XCTAssertNil(unlit.style)
        XCTAssertNil(unlit.water)
        XCTAssertNil(unlit.lawn)
        XCTAssertEqual(unlit.color, SIMD4(0.5, 0.6, 0.7, 1))
        XCTAssertEqual(unlit.textureIndex, 0)

        let stylized = layer.materials[1]
        XCTAssertEqual(stylized.kind, .stylized)
        XCTAssertEqual(stylized.uvScrollVelocity, SIMD2(0.01, -0.02))
        let style = try XCTUnwrap(stylized.style)
        XCTAssertTrue(style.isCelEnabled)
        XCTAssertTrue(style.isRimEnabled)
        XCTAssertTrue(style.usesAlphaTest)
        XCTAssertTrue(style.usesWind)
        XCTAssertEqual(style.celThresholds, SIMD2(0.35, 0.65))
        XCTAssertEqual(style.rimStrength, 0.35, accuracy: 1e-6)
        XCTAssertEqual(style.windPhase, 0.2, accuracy: 1e-6)

        let water = layer.materials[2]
        XCTAssertEqual(water.kind, .water)
        XCTAssertNil(water.style)
        XCTAssertNil(water.textureIndex)
        let wp = try XCTUnwrap(water.water)
        XCTAssertEqual(wp.k, 10.5, accuracy: 1e-5)
        XCTAssertEqual(wp.curv, 0.70, accuracy: 1e-5)
        XCTAssertEqual(wp.speed, 0.3590392, accuracy: 1e-6)
        XCTAssertEqual(wp.origin, SIMD2<Float>(0.75, -0.15))
        XCTAssertEqual(wp.shoreFoam, SIMD2<Float>(0.965, 0.99))
        XCTAssertEqual(wp.shoreFoamNoiseOffset, 0.03, accuracy: 1e-6)
        XCTAssertEqual(wp.crestFoam, SIMD2<Float>(0.988, 1.0))
        XCTAssertEqual(wp.foamMix, 0.5, accuracy: 1e-6)
        XCTAssertEqual(wp.goldNoise, SIMD2<Float>(0.66, 0.82))
        XCTAssertEqual(wp.goldWave, SIMD2<Float>(0.45, 0.75))
        XCTAssertEqual(wp.lakebedRange, SIMD2<Float>(0.52, 0.98))
        XCTAssertEqual(wp.lakebedStrength, 0.42, accuracy: 1e-6)
        XCTAssertEqual(wp.crestAdd, 0.5, accuracy: 1e-6)
        XCTAssertEqual(wp.alphaCutoff, 0.9925, accuracy: 1e-6)
        XCTAssertEqual(wp.waveNoiseScale, 1.5, accuracy: 1e-5)
        XCTAssertEqual(wp.lakebedNoiseScale, 2.6, accuracy: 1e-5)
        XCTAssertEqual(wp.goldNoiseScale, 12.0, accuracy: 1e-5)
        XCTAssertEqual(wp.l1Colors.count, 5)
        XCTAssertEqual(wp.l1Colors[0], SIMD3<Float>(0.02, 0.075, 0.17))
        XCTAssertEqual(wp.l1Colors[4], SIMD3<Float>(0.36, 0.84, 0.84))
        XCTAssertEqual(wp.lakebedColors, [
            SIMD3<Float>(0.10, 0.34, 0.28), SIMD3<Float>(0.28, 0.62, 0.50),
        ])
        XCTAssertEqual(wp.crestColors.count, 5)
        XCTAssertEqual(wp.crestColors[0], SIMD3<Float>(0, 0, 0))
        XCTAssertEqual(wp.crestColors[4], SIMD3<Float>(0.16, 0.32, 0.28))
        XCTAssertEqual(wp.goldColor, SIMD3<Float>(1.0, 0.82, 0.34))
        XCTAssertEqual(wp.foamColor, SIMD3<Float>(0.84, 0.96, 1.0))

        let lawn = layer.materials[3]
        XCTAssertEqual(lawn.kind, .lawn)
        XCTAssertEqual(lawn.uvScrollVelocity, SIMD2(0.03, 0.04))
        let lp = try XCTUnwrap(lawn.lawn)
        XCTAssertEqual(lp.shellCount, 4)
        XCTAssertEqual(lp.shellHeight, 0.22, accuracy: 1e-6)
        XCTAssertEqual(lp.alphaCutoff, 0.45, accuracy: 1e-6)
        XCTAssertEqual(lp.rootColor, SIMD3(0.05, 0.16, 0.14))
        XCTAssertEqual(lp.tipColor, SIMD3(0.25, 0.55, 0.38))
        XCTAssertEqual(lp.tileScale, SIMD2(6, 6))
        XCTAssertEqual(lp.windAmplitude, 0.05, accuracy: 1e-6)
        XCTAssertEqual(lp.windFrequency, 1.4, accuracy: 1e-6)
        XCTAssertEqual(lp.windSpeed, 1.7, accuracy: 1e-6)
        XCTAssertEqual(lp.windPhase, 0.3, accuracy: 1e-6)
        XCTAssertEqual(lp.windHeightWeight, 1.5, accuracy: 1e-6)
        XCTAssertEqual(lp.topDensity, 0.55, accuracy: 1e-6)

        let grassGround = layer.materials[4]
        XCTAssertEqual(grassGround.kind, .grassGround)
        XCTAssertEqual(grassGround.textureIndex, 0)
        let gp = try XCTUnwrap(grassGround.grassGround)
        XCTAssertEqual(gp.bandColor, SIMD4<Float>(0.62, 0.74, 0.82, 1))

        let blades = layer.materials[5]
        XCTAssertEqual(blades.kind, .grassBlades)
        XCTAssertNil(blades.textureIndex)
        XCTAssertNil(blades.grassGround)
        XCTAssertNil(blades.water)
        XCTAssertNil(blades.style)
        XCTAssertNil(blades.lawn)
        XCTAssertEqual(blades.color, SIMD4<Float>(0.9, 0.95, 1.0, 1))
    }

    func testV3ExactEncodedSizeMatchesDocumentedLayout() {
        // header 28 + 3*40 vertices + 18*4 indices + 6*12 submeshes
        // + materials (header hasUVScroll set => 8-byte scroll on every record):
        //   unlit 32, stylized 32+112, water 32+320, lawn 32+76,
        //   grass_ground 32+16, grass_blades 32+0
        // + textures: (2+13+2) + (2+13+2)
        let expected = 28 + 120 + 72 + 72
            + 32 + 144 + 352 + 108 + 48 + 32
            + 17 + 17
        XCTAssertEqual(fullV3Fixture().encoded().count, expected)
    }

    func testV3TruncatedAtEveryPrefixIsRejected() {
        let full = fullV3Fixture().encoded()
        for length in 0..<full.count {
            do {
                _ = try GaussianSplatMeshLayer.load(data: Data(full.prefix(length)))
                XCTFail("v3 prefix \(length) should be rejected")
            } catch let error as GaussianSplatMeshLayerError {
                guard case .truncated = error else {
                    XCTFail("v3 prefix \(length) gave \(error), expected truncated")
                    continue
                }
            } catch {
                XCTFail("v3 prefix \(length) unexpected error: \(error)")
            }
        }
        XCTAssertNoThrow(try GaussianSplatMeshLayer.load(data: full))
    }

    func testV3RejectsTrailingBytes() {
        var fixture = fullV3Fixture()
        fixture.trailing = [0]
        assertV3Throws(fixture) { error in
            guard case .invalidData(let message) = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
            XCTAssertTrue(message.lowercased().contains("trailing"))
        }
    }

    func testV3RejectsInvalidHeaderFlagsAndVersion() {
        var missingColors = fullV3Fixture()
        missingColors.flagsOverride = 2
        assertV3Throws(missingColors) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var sway = fullV3Fixture()
        sway.flagsOverride = 0x5
        assertV3Throws(sway) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        for bit in 2..<16 {
            var reserved = fullV3Fixture()
            reserved.flagsOverride = 0x1 | (1 << UInt16(bit))
            assertV3Throws(reserved) { error in
                guard case .invalidData = error else {
                    return XCTFail("Expected invalidData for bit \(bit), got \(error)")
                }
            }
        }

        var badVersion = fullV3Fixture()
        badVersion.version = 4
        assertV3Throws(badVersion) { error in
            guard case .unsupportedVersion(4) = error else {
                return XCTFail("Expected unsupportedVersion(4), got \(error)")
            }
        }
    }

    func testV3RejectsInvalidKindAndReservedMaterialByte() {
        for kind: UInt8 in [6, 7, 255] {
            var fixture = fullV3Fixture()
            fixture.materials = [.init(flags: 0x1, kind: kind, textureIndex: -1)]
            fixture.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 0)]
            fixture.indices = [0, 1, 2]
            fixture.textures = []
            assertV3Throws(fixture) { error in
                guard case .invalidData(let message) = error else {
                    return XCTFail("Expected invalidData for kind \(kind), got \(error)")
                }
                XCTAssertTrue(message.lowercased().contains("kind"))
            }
        }

        var reserved = fullV3Fixture()
        reserved.materials[0].reserved = 1
        assertV3Throws(reserved) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }
    }

    func testV3RejectsInvalidWaterParameters() {
        let mutations: [(String, (inout MeshV3Fixture.Water) -> Void)] = [
            ("nan k", { $0.k = .nan }),
            ("zero k", { $0.k = 0 }),
            ("negative curv", { $0.curv = -1 }),
            ("negative speed", { $0.speed = -0.1 }),
            ("nan origin", { $0.origin.0 = .nan }),
            ("shore foam inverted", { $0.shoreFoam = (0.99, 0.90) }),
            ("shore foam negative", { $0.shoreFoam = (-0.1, 0.5) }),
            ("shore foam high", { $0.shoreFoam = (0.5, 1.1) }),
            ("nan shore offset", { $0.shoreFoamNoiseOffset = .nan }),
            ("crest foam equal", { $0.crestFoam = (0.5, 0.5) }),
            ("foam mix high", { $0.foamMix = 1.2 }),
            ("gold noise inverted", { $0.goldNoise = (0.8, 0.6) }),
            ("gold wave out of range", { $0.goldWave = (0.0, 1.5) }),
            ("lakebed range inverted", { $0.lakebedRange = (0.9, 0.2) }),
            ("negative lakebed strength", { $0.lakebedStrength = -1 }),
            ("negative crest add", { $0.crestAdd = -0.01 }),
            ("alpha cutoff high", { $0.alphaCutoff = 1.1 }),
            ("zero wave noise scale", { $0.waveNoiseScale = 0 }),
            ("negative lakebed noise scale", { $0.lakebedNoiseScale = -1 }),
            ("nan gold noise scale", { $0.goldNoiseScale = .nan }),
            ("negative l1 color", { $0.l1Color2.0 = -0.01 }),
            ("nan lakebed color", { $0.lakebedColor1.1 = .nan }),
            ("negative crest color", { $0.crestColor3.2 = -1 }),
            ("nan gold color", { $0.goldColor.1 = .nan }),
            ("inf foam color", { $0.foamColor.0 = .infinity }),
        ]
        for (name, mutate) in mutations {
            var fixture = fullV3Fixture()
            var water = MeshV3Fixture.Water()
            mutate(&water)
            fixture.materials[2].water = water
            assertV3Throws(fixture) { error in
                guard case .invalidData = error else {
                    return XCTFail("\(name): expected invalidData, got \(error)")
                }
            }
        }

        for flag: UInt16 in [0x4, 0x8, 0xC] {
            var fixture = fullV3Fixture()
            fixture.materials[2].flags = 0x1 | flag
            assertV3Throws(fixture) { error in
                guard case .invalidData = error else {
                    return XCTFail("Expected invalidData for water blend flag \(flag), got \(error)")
                }
            }
        }
    }

    func testV3RejectsInvalidGrassGroundAndBladesParameters() {
        let mutations: [(String, (inout MeshV3Fixture.GrassGround) -> Void)] = [
            ("band alpha half", { $0.bandColor.3 = 0.5 }),
            ("band alpha nan", { $0.bandColor.3 = .nan }),
            ("negative band", { $0.bandColor.0 = -0.1 }),
            ("nan band", { $0.bandColor.1 = .nan }),
        ]
        for (name, mutate) in mutations {
            var fixture = fullV3Fixture()
            var grass = MeshV3Fixture.GrassGround()
            mutate(&grass)
            fixture.materials[4].grassGround = grass
            assertV3Throws(fixture) { error in
                guard case .invalidData = error else {
                    return XCTFail("\(name): expected invalidData, got \(error)")
                }
            }
        }

        for flag: UInt16 in [0x4, 0x8, 0xC] {
            var fixture = fullV3Fixture()
            fixture.materials[4].flags = 0x1 | flag
            assertV3Throws(fixture) { error in
                guard case .invalidData = error else {
                    return XCTFail("Expected invalidData for grass_ground blend flag \(flag), got \(error)")
                }
            }
            var bladesFixture = fullV3Fixture()
            bladesFixture.materials[5].flags = 0x1 | flag
            assertV3Throws(bladesFixture) { error in
                guard case .invalidData = error else {
                    return XCTFail("Expected invalidData for grass_blades blend flag \(flag), got \(error)")
                }
            }
        }

        // grass_ground requires a texture.
        var untexturedGround = fullV3Fixture()
        untexturedGround.materials[4].textureIndex = -1
        assertV3Throws(untexturedGround) { error in
            guard case .invalidReference = error else {
                return XCTFail("Expected invalidReference for untextured grass_ground, got \(error)")
            }
        }

        // grass_blades must be untextured.
        var texturedBlades = fullV3Fixture()
        texturedBlades.materials[5].textureIndex = 0
        assertV3Throws(texturedBlades) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData for textured grass_blades, got \(error)")
            }
        }

        // Non-zero reserved float slot inside the water block is rejected.
        var encoded = [UInt8](fullV3Fixture().encoded())
        let materialOffset = 28 + 3 * 40 + 18 * 4 + 6 * 12
        // Header hasUVScroll set: every base record is 32 bytes.
        let waterRecord = materialOffset + 32 + (32 + 112)
        let reservedOffset = waterRecord + 32 + 80 + 12
        encoded[reservedOffset] = 1
        do {
            _ = try GaussianSplatMeshLayer.load(data: Data(encoded))
            XCTFail("Expected non-zero water reserved parameter to be rejected")
        } catch let error as GaussianSplatMeshLayerError {
            guard case .invalidData(let message) = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
            XCTAssertTrue(message.lowercased().contains("reserved"))
        } catch {
            XCTFail("Unexpected error: \(error)")
        }
    }

    func testV3RejectsInvalidLawnParameters() {
        let mutations: [(String, (inout MeshV3Fixture.Lawn) -> Void)] = [
            ("zero shells", { $0.shellCount = 0 }),
            ("too many shells", { $0.shellCount = 9 }),
            ("zero height", { $0.shellHeight = 0 }),
            ("nan height", { $0.shellHeight = .nan }),
            ("cutoff low", { $0.alphaCutoff = -0.1 }),
            ("cutoff high", { $0.alphaCutoff = 1.1 }),
            ("negative root", { $0.rootColor.1 = -1 }),
            ("nan tip", { $0.tipColor.0 = .nan }),
            ("zero tile u", { $0.tileScale.0 = 0 }),
            ("negative tile v", { $0.tileScale.1 = -1 }),
            ("negative wind amp", { $0.wind.0 = -0.1 }),
            ("negative wind freq", { $0.wind.1 = -1 }),
            ("inf wind speed", { $0.wind.2 = .infinity }),
            ("nan wind phase", { $0.wind.3 = .nan }),
            ("negative height weight", { $0.windHeightWeight = -1 }),
            ("top density high", { $0.topDensity = 1.1 }),
        ]
        for (name, mutate) in mutations {
            var fixture = fullV3Fixture()
            var lawn = MeshV3Fixture.Lawn()
            mutate(&lawn)
            fixture.materials[3].lawn = lawn
            assertV3Throws(fixture) { error in
                guard case .invalidData = error else {
                    return XCTFail("\(name): expected invalidData, got \(error)")
                }
            }
        }

        for flag: UInt16 in [0x4, 0x8, 0xC] {
            var fixture = fullV3Fixture()
            fixture.materials[3].flags = 0x1 | flag
            assertV3Throws(fixture) { error in
                guard case .invalidData = error else {
                    return XCTFail("Expected invalidData for lawn blend flag \(flag), got \(error)")
                }
            }
        }

        var untextured = fullV3Fixture()
        untextured.materials[3].textureIndex = -1
        assertV3Throws(untextured) { error in
            guard case .invalidReference = error else {
                return XCTFail("Expected invalidReference for untextured lawn, got \(error)")
            }
        }
    }

    func testV3RejectsInvalidStylizedAndMaterialFields() {
        var badStyleFlags = fullV3Fixture()
        badStyleFlags.materials[1].style?.flags = 1 << 4
        assertV3Throws(badStyleFlags) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badStyleReserved = fullV3Fixture()
        badStyleReserved.materials[1].style?.reserved = 1
        assertV3Throws(badStyleReserved) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badThresholds = fullV3Fixture()
        badThresholds.materials[1].style?.thresholdLow = 0.8
        assertV3Throws(badThresholds) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badCutoff = fullV3Fixture()
        badCutoff.materials[1].style?.alphaCutoff = 1.5
        assertV3Throws(badCutoff) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var alphaTestBlend = fullV3Fixture()
        alphaTestBlend.materials[1].flags = 0x9
        assertV3Throws(alphaTestBlend) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badTexture = fullV3Fixture()
        badTexture.materials[0].textureIndex = 5
        assertV3Throws(badTexture) { error in
            guard case .invalidReference = error else {
                return XCTFail("Expected invalidReference, got \(error)")
            }
        }

        var badNormal = fullV3Fixture()
        badNormal.vertices[0].normal = (0, 0, 0)
        assertV3Throws(badNormal) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badFlags = fullV3Fixture()
        badFlags.materials[0].flags = 0x0010
        assertV3Throws(badFlags) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badBlend = fullV3Fixture()
        badBlend.materials[0].flags = 0x4 | 0x8
        assertV3Throws(badBlend) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var nanColor = fullV3Fixture()
        nanColor.materials[0].color.0 = .nan
        assertV3Throws(nanColor) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var alphaOutOfRange = fullV3Fixture()
        alphaOutOfRange.materials[0].color.3 = 1.5
        assertV3Throws(alphaOutOfRange) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }
    }

    func testV3UnlitDecodesWithoutOptionalBlocks() throws {
        var fixture = fullV3Fixture()
        fixture.materials = [
            .init(flags: 0x3, kind: 0, color: (2.5, 1.5, 0.5, 1), textureIndex: -1),
        ]
        fixture.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 0)]
        fixture.indices = [0, 1, 2]
        fixture.textures = []
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        let material = try XCTUnwrap(layer.materials.first)
        XCTAssertEqual(material.kind, .unlit)
        XCTAssertEqual(material.flags, [.unlit, .emissive])
        XCTAssertNil(material.style)
        XCTAssertNil(material.water)
        XCTAssertNil(material.lawn)
        XCTAssertNil(material.uvScrollVelocity)
        XCTAssertNil(material.textureIndex)
    }
}

// MARK: - GMSL v3 GPU layout, animation gating and shader source constraints

final class MeshLayerV3RenderContractTests: XCTestCase {
    private func shaderSource() throws -> String {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        return try String(
            contentsOf: repoRoot.appendingPathComponent(
                "Sources/GaussianSplatRender/GaussianSplatShaders.metal"
            ),
            encoding: .utf8
        )
    }

    private func sourceBlock(
        _ source: String,
        from start: String,
        to end: String
    ) throws -> String {
        let startRange = try XCTUnwrap(source.range(of: start))
        let endRange = try XCTUnwrap(
            source.range(of: end, range: startRange.lowerBound..<source.endIndex)
        )
        return String(source[startRange.lowerBound..<endRange.lowerBound])
    }

    func testV3WaterGrassAndLawnUniformLayoutStrides() throws {
        XCTAssertEqual(GaussianMeshGPUFormat.waterMaterialUniformsStride, 368)
        XCTAssertEqual(GaussianMeshGPUFormat.lawnMaterialUniformsStride, 128)
        XCTAssertEqual(GaussianMeshGPUFormat.grassGroundMaterialUniformsStride, 64)
        XCTAssertEqual(GaussianMeshGPUFormat.grassBladesMaterialUniformsStride, 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.stride, 368)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.stride, 128)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.stride, 64)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.stride, 48)

        // Every field offset in the water uniform (matches Metal struct order).
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.color), 0)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.uvScroll), 16)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.emissivePulse), 32)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.params0), 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.params1), 64)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.params2), 80)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.params3), 96)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.params4), 112)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.params5), 128)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.l1Color0), 144)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.l1Color4), 208)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.lakebedColor0), 224)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.lakebedColor1), 240)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.crestColor0), 256)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.crestColor4), 320)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.goldColor), 336)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.foamColor), 352)

        // Every field offset in the lawn uniform (matches Metal struct order).
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.color), 0)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.uvScroll), 16)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.emissivePulse), 32)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.shellParams), 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.rootColor), 64)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.tipColor), 80)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.tileScale), 96)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.windParams), 112)

        XCTAssertEqual(MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.offset(of: \.color), 0)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.offset(of: \.uvScroll), 16)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.offset(of: \.emissivePulse), 32)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.offset(of: \.bandColor), 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.offset(of: \.color), 0)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.offset(of: \.uvScroll), 16)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.offset(of: \.emissivePulse), 32)
        try GaussianMeshGPUFormat.validateLayout()
    }

    func testV3ShaderFamilyDispatchCoversAllKindsAndMixedLayers() throws {
        let layer = try GaussianSplatMeshLayer.load(data: fullV3Fixture().encoded())
        let families = try layer.materials.enumerated().map { index, material in
            try GaussianMeshShaderFamily.resolve(
                layerVersion: layer.version,
                material: material,
                materialIndex: index
            )
        }
        XCTAssertEqual(
            families,
            [.unlit, .stylized, .water, .lawn, .grassGround, .grassBlades]
        )

        let unlit = GaussianSplatMeshMaterial(flags: [.unlit])
        let stylized = GaussianSplatMeshMaterial(
            style: GaussianSplatMeshMaterialStyle(isCelEnabled: true)
        )
        XCTAssertEqual(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 1, material: unlit, materialIndex: 0
            ),
            .unlit
        )
        XCTAssertEqual(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 2, material: stylized, materialIndex: 0
            ),
            .stylized
        )
        XCTAssertThrowsError(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 3,
                material: GaussianSplatMeshMaterial(flags: [.unlit]),
                materialIndex: 0
            )
        )
        XCTAssertThrowsError(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 3,
                material: GaussianSplatMeshMaterial(
                    kind: .unlit,
                    water: GaussianSplatMeshWaterParameters()
                ),
                materialIndex: 0
            )
        )
        // grass_ground requires params + a texture; grass_blades must be untextured.
        XCTAssertThrowsError(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 3,
                material: GaussianSplatMeshMaterial(
                    textureIndex: 0,
                    kind: .grassGround
                ),
                materialIndex: 0
            )
        )
        XCTAssertThrowsError(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 3,
                material: GaussianSplatMeshMaterial(
                    kind: .grassGround,
                    grassGround: GaussianSplatMeshGrassGroundParameters()
                ),
                materialIndex: 0
            )
        )
        XCTAssertThrowsError(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 3,
                material: GaussianSplatMeshMaterial(
                    textureIndex: 0,
                    kind: .grassBlades
                ),
                materialIndex: 0
            )
        )
        XCTAssertEqual(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 3,
                material: GaussianSplatMeshMaterial(
                    textureIndex: 0,
                    kind: .grassGround,
                    grassGround: GaussianSplatMeshGrassGroundParameters()
                ),
                materialIndex: 0
            ),
            .grassGround
        )
        XCTAssertEqual(
            try GaussianMeshShaderFamily.resolve(
                layerVersion: 3,
                material: GaussianSplatMeshMaterial(kind: .grassBlades),
                materialIndex: 0
            ),
            .grassBlades
        )
    }

    func testV3MixedLayerResourcesDispatchPerSubmeshFamily() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in this test environment")
        }
        var fixture = MeshV3Fixture()
        fixture.vertices = [
            .init(position: (0, 0, 0), normal: (0, 1, 0), uv: (0, 0),
                  color: (255, 255, 255, 255), style: (0, 128, 255, 64)),
            .init(position: (1, 0, 0), normal: (0, 1, 0), uv: (1, 0),
                  color: (255, 255, 255, 255), style: (0, 128, 255, 64)),
            .init(position: (0, 1, 0), normal: (0, 1, 0), uv: (0, 1),
                  color: (255, 255, 255, 255), style: (0, 128, 255, 64)),
        ]
        fixture.indices = [0, 1, 2, 0, 1, 2]
        fixture.submeshes = [
            .init(indexOffset: 0, indexCount: 3, materialIndex: 0),
            .init(indexOffset: 3, indexCount: 3, materialIndex: 1),
        ]
        fixture.materials = [
            .init(flags: 0x1, kind: 0, color: (1, 1, 1, 1), textureIndex: -1),
            .init(flags: 0x1, kind: 1, color: (1, 1, 1, 1), textureIndex: -1,
                  style: MeshV3Fixture.Style()),
        ]
        fixture.textures = []
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        let registration = GaussianSplatMeshLayerRegistration(
            name: "mixed_v3",
            stage: .background,
            layer: layer
        )
        let composition = try GaussianSplatSceneComposition(layers: [registration])
        let environment = GaussianSplatResourceEnvironment(
            device: device,
            colorFormat: .rgba8Unorm,
            depthFormat: .depth32Float,
            stencilFormat: .invalid,
            sampleCount: 1,
            maxVertexAmplificationCount: 1
        )
        var failures: [String] = []
        let resources = GaussianSplatMeshResources.make(
            composition: composition,
            environment: environment,
            logger: .disabled,
            onFailure: { failures.append($0) }
        )
        XCTAssertEqual(failures, [])
        let gpuLayer = try XCTUnwrap(resources?.layers.first)
        XCTAssertEqual(gpuLayer.submeshes.map(\.family), [.unlit, .stylized])
        XCTAssertEqual(gpuLayer.vertexBuffers.count, 2)
        XCTAssertEqual(gpuLayer.submeshes.map(\.instanceCount), [1, 1])
        XCTAssertTrue(gpuLayer.submeshes[0].vertexBuffer !== gpuLayer.submeshes[1].vertexBuffer)
        XCTAssertTrue(gpuLayer.submeshes[0].pipeline !== gpuLayer.submeshes[1].pipeline)
    }

    func testMeshShaderLibraryCompilesAndExposesEveryEntryPoint() throws {
        let shader = try shaderSource()
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in this test environment")
        }
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: shader, options: nil)
        } catch {
            XCTFail("shader source failed to compile: \(error)")
            return
        }
        for name in [
            "meshLayerVertex",
            "meshLayerFragment",
            "meshLayerStylizedVertex",
            "meshLayerStylizedFragment",
            "meshLayerWaterFragment",
            "meshLayerLawnVertex",
            "meshLayerLawnFragment",
            "meshLayerGrassGroundFragment",
            "meshLayerGrassBladesVertex",
            "meshLayerGrassBladesFragment",
        ] {
            XCTAssertNotNil(library.makeFunction(name: name), "missing Metal entry point \(name)")
        }
    }

    func testV3MaterialKindEnumValuesMatchBinaryFormat() {
        XCTAssertEqual(GaussianSplatMeshMaterialKind.unlit.rawValue, 0)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.stylized.rawValue, 1)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.water.rawValue, 2)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.lawn.rawValue, 3)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.grassGround.rawValue, 4)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.grassBlades.rawValue, 5)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.allCases.count, 6)
    }

    func testV3ShaderDefinesWaterGrassAndLawnBranches() throws {
        let shader = try shaderSource()
        XCTAssertTrue(shader.contains("struct MeshWaterMaterialUniforms"))
        XCTAssertTrue(shader.contains("struct MeshLawnMaterialUniforms"))
        XCTAssertTrue(shader.contains("struct MeshGrassGroundMaterialUniforms"))
        XCTAssertTrue(shader.contains("struct MeshGrassBladesMaterialUniforms"))
        XCTAssertTrue(shader.contains("fragment float4 meshLayerWaterFragment"))
        XCTAssertTrue(shader.contains("fragment float4 meshLayerGrassGroundFragment"))
        XCTAssertTrue(shader.contains("vertex MeshGrassBladesVaryings meshLayerGrassBladesVertex"))
        XCTAssertTrue(shader.contains("fragment float4 meshLayerGrassBladesFragment"))
        XCTAssertTrue(shader.contains("vertex MeshLawnVaryings meshLayerLawnVertex"))
        XCTAssertTrue(shader.contains("fragment float4 meshLayerLawnFragment"))

        let waterBlock = try sourceBlock(
            shader,
            from: "fragment float4 meshLayerWaterFragment",
            to: "// MARK: - GMSL v3 shell-lawn"
        )
        // v21 five-layer procedural water: params0..5, 14 palette colors,
        // radial concentric ripples around origin, distance attenuation,
        // shoreT discard, no view/depth/reflection terms.
        for needle in [
            "material.params0", "material.params1", "material.params2",
            "material.params3", "material.params4", "material.params5",
            "material.l1Color0", "material.l1Color4",
            "material.lakebedColor0", "material.lakebedColor1",
            "material.crestColor0", "material.crestColor4",
            "material.goldColor", "material.foamColor",
            "in.color.a", "in.time", "discard_fragment()", "meshNoiseFBM",
            "float r = length(p)", "float theta = atan2(p.y, p.x)",
            "float ud = r - material.params0.z * in.time",
            "material.params0.x * ud + material.params0.y * sin(3.0 * theta + 0.7)",
            "1.6 * cos(3.5 * ud)", "1.6 * sin(3.5 * ud)",
            "0.9 * sin(2.0 * theta + 0.5)",
            "float rippleFade = 1.0 - smoothstep(14.0, 48.0, r)",
            "n1 *= mix(0.35, 1.0, rippleFade)",
            "float wave01 = mix(0.40, rawWave01, rippleFade)",
            "goldMask *= rippleFade",
        ] {
            XCTAssertTrue(waterBlock.contains(needle), "water shader missing \(needle)")
        }
        XCTAssertFalse(waterBlock.contains("const float2 wind"))
        XCTAssertFalse(waterBlock.contains("0.9271839"))
        XCTAssertFalse(waterBlock.contains("curv * v * v"))
        XCTAssertFalse(waterBlock.contains("nearGrazing"))
        XCTAssertFalse(waterBlock.contains("rippleScale"))
        XCTAssertFalse(waterBlock.contains("sceneDepth"))
        XCTAssertFalse(waterBlock.contains("depth2d"))
        XCTAssertFalse(waterBlock.contains("Fresnel"))
        XCTAssertFalse(waterBlock.contains("reflection"))
        XCTAssertFalse(waterBlock.contains("render_target_array_index"))
        XCTAssertFalse(waterBlock.contains("viewport_array_index"))

        let grassGroundBlock = try sourceBlock(
            shader,
            from: "fragment float4 meshLayerGrassGroundFragment",
            to: "// MARK: - GMSL v3 grass_blades"
        )
        for needle in [
            "material.bandColor.rgb", "in.time", "in.worldPosition.xz",
            "0.9271839", "0.3746066", "1.3", "1.2566371",
            "0.55", "0.95", "0.85", "meshNoiseFBM",
            "baseColorTexture.sample", "material.color.rgb",
        ] {
            XCTAssertTrue(grassGroundBlock.contains(needle), "grass_ground missing \(needle)")
        }
        XCTAssertFalse(grassGroundBlock.contains("discard_fragment()"))

        let grassBladesVertex = try sourceBlock(
            shader,
            from: "vertex MeshGrassBladesVaryings meshLayerGrassBladesVertex",
            to: "fragment float4 meshLayerGrassBladesFragment"
        )
        for needle in [
            "[[vertex_id]]", "[[amplification_id]]", "v.style.x", "v.style.y",
            "2.4106779", "0.9739771", "2.5132742", "sin(2.3 * phase + 1.7)",
            "7.0", "0.055", "0.9271839", "0.3746066",
            "u.timeParams.x", "restPhase", "restWave", "v.color",
        ] {
            XCTAssertTrue(grassBladesVertex.contains(needle), "grass_blades vertex missing \(needle)")
        }
        let grassBladesFragment = try sourceBlock(
            shader,
            from: "fragment float4 meshLayerGrassBladesFragment",
            to: "// MARK: - Stereo post processing"
        )
        for needle in [
            "meshNoiseFBM(in.worldPosition * 9.0", "0.92", "1.04",
            "material.color.rgb", "in.color.rgb", "meshLayerBlendOutput",
        ] {
            XCTAssertTrue(grassBladesFragment.contains(needle), "grass_blades fragment missing \(needle)")
        }
        XCTAssertFalse(grassBladesFragment.contains("baseColorTexture.sample"))

        let lawnVertex = try sourceBlock(
            shader,
            from: "vertex MeshLawnVaryings meshLayerLawnVertex",
            to: "fragment float4 meshLayerLawnFragment"
        )
        XCTAssertTrue(lawnVertex.contains("[[instance_id]]"))
        XCTAssertTrue(lawnVertex.contains("[[amplification_id]]"))
        XCTAssertTrue(lawnVertex.contains("material.shellParams.y"))
        XCTAssertTrue(lawnVertex.contains("v.normal"))
        XCTAssertTrue(lawnVertex.contains("u.timeParams.x"))
        XCTAssertTrue(lawnVertex.contains("- sin(spatial)"))
        XCTAssertTrue(lawnVertex.contains("material.windParams"))
        XCTAssertTrue(lawnVertex.contains("material.tileScale.xy"))

        let lawnFragment = try sourceBlock(
            shader,
            from: "fragment float4 meshLayerLawnFragment",
            to: "// MARK: - GMSL v3 grass_ground"
        )
        XCTAssertTrue(lawnFragment.contains("material.rootColor"))
        XCTAssertTrue(lawnFragment.contains("material.tipColor"))
        XCTAssertTrue(lawnFragment.contains("material.shellParams.z"))
        XCTAssertTrue(lawnFragment.contains("material.shellParams.w"))
        XCTAssertTrue(lawnFragment.contains("discard_fragment()"))
    }

    func testMeshShadersUseAmplificationIDOnlyAndNeverForbiddenOutputs() throws {
        let shader = try shaderSource()
        XCTAssertFalse(shader.contains("render_target_array_index"))
        XCTAssertFalse(shader.contains("viewport_array_index"))
        for entry in [
            "vertex MeshVaryings meshLayerVertex",
            "vertex MeshStylizedVaryings meshLayerStylizedVertex",
            "vertex MeshLawnVaryings meshLayerLawnVertex",
            "vertex MeshGrassBladesVaryings meshLayerGrassBladesVertex",
        ] {
            let range = try XCTUnwrap(shader.range(of: entry))
            let bodyEnd = try XCTUnwrap(
                shader.range(of: "\n}", range: range.lowerBound..<shader.endIndex)
            )
            let block = String(shader[range.lowerBound..<bodyEnd.lowerBound])
            XCTAssertTrue(
                block.contains("[[amplification_id]]"),
                "\(entry) must select per-eye uniforms with amplification_id"
            )
            XCTAssertFalse(block.contains("render_target_array_index"))
            XCTAssertFalse(block.contains("viewport_array_index"))
        }
    }

    func testV3WaterAndLawnAnimationUseGatedMeshTime() throws {
        let shader = try shaderSource()
        let stylizedVertex = try sourceBlock(
            shader,
            from: "vertex MeshStylizedVaryings meshLayerStylizedVertex",
            to: "fragment float4 meshLayerStylizedFragment"
        )
        XCTAssertTrue(stylizedVertex.contains("out.time = u.timeParams.x"))
        XCTAssertTrue(stylizedVertex.contains("u.timeParams.x * material.windParams.z"))

        let lawnVertex = try sourceBlock(
            shader,
            from: "vertex MeshLawnVaryings meshLayerLawnVertex",
            to: "fragment float4 meshLayerLawnFragment"
        )
        XCTAssertTrue(lawnVertex.contains("u.timeParams.x * material.windParams.z"))
        let bladesVertex = try sourceBlock(
            shader,
            from: "vertex MeshGrassBladesVaryings meshLayerGrassBladesVertex",
            to: "fragment float4 meshLayerGrassBladesFragment"
        )
        XCTAssertTrue(bladesVertex.contains("u.timeParams.x"))
        let groundFragment = try sourceBlock(
            shader,
            from: "fragment float4 meshLayerGrassGroundFragment",
            to: "// MARK: - GMSL v3 grass_blades"
        )
        XCTAssertTrue(groundFragment.contains("in.time"))
        XCTAssertFalse(shader.contains("request.time"))
        XCTAssertFalse(shader.contains("timeSeconds"))

        // Disabled Mesh animation freezes time to 0, so the rest-pose terms
        // (sin(spatial) subtraction and t=0 flow offset) evaluate to the
        // authored static pose.
        let disabled = GaussianSplatRenderConfiguration(
            meshAnimation: GaussianSplatMeshAnimationConfiguration(isEnabled: false)
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.meshTime(frameTime: 7.5, configuration: disabled),
            0.0
        )
        let enabled = GaussianSplatRenderConfiguration(
            meshAnimation: GaussianSplatMeshAnimationConfiguration(isEnabled: true)
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.meshTime(frameTime: 7.5, configuration: enabled),
            7.5
        )
    }

    func testPackageDocsDescribeV3KindsWaterAndLawn() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let readme = try String(
            contentsOf: repoRoot.appendingPathComponent("README.md"),
            encoding: .utf8
        )
        for needle in [
            "GMSL v3", "v1/v2/v3", "water", "lawn", "grass_ground",
            "grass_blades", "shell", "320-byte", "16-byte", "76-byte",
            "0.8 API line",
        ] {
            XCTAssertTrue(readme.contains(needle), "README missing \(needle)")
        }
        let formatDoc = try String(
            contentsOf: repoRoot.appendingPathComponent("docs/mesh-layer-format.md"),
            encoding: .utf8
        )
        for needle in [
            "GMSL v3", "kind", "unlit", "stylized", "water", "lawn",
            "grass_ground", "grass_blades", "320-byte", "16-byte",
            "76-byte", "shellCount", "amplification_id",
            "params5", "meshLayerGrassGroundFragment",
        ] {
            XCTAssertTrue(formatDoc.contains(needle), "mesh-layer-format missing \(needle)")
        }
        let version = try String(
            contentsOf: repoRoot.appendingPathComponent(
                "Sources/GaussianSplatRender/Public/GaussianSplatRenderAPI.swift"
            ),
            encoding: .utf8
        )
        XCTAssertTrue(version.contains("0.8.0"))
    }
}
