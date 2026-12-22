import XCTest
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

// MARK: - Independent GMSL v1 fixture writer
//
// Encodes the documented binary layout directly, without calling into the
// decoder or any package encoder, so decode tests have an independent source
// of truth.

private struct MeshFixture {
    struct Vertex {
        var position: (Float, Float, Float)
        var uv: (Float, Float)
        var color: (UInt8, UInt8, UInt8, UInt8)?
    }

    struct Submesh {
        var indexOffset: UInt32
        var indexCount: UInt32
        var materialIndex: UInt32
    }

    struct Material {
        var flags: UInt16
        var reserved: UInt16 = 0
        var color: (Float, Float, Float, Float)
        var textureIndex: Int32
        var scroll: (Float, Float)?
    }

    struct Texture {
        var path: String
        var wrapFlags: UInt16
    }

    struct Sway {
        var amplitude: Float
        var frequency: Float
        var speed: Float
        var phase: Float
    }

    var magic: [UInt8] = Array("GMSL".utf8)
    var version: UInt16 = 1
    var flagsOverride: UInt16?
    var vertices: [Vertex] = []
    var indices: [UInt32] = []
    var submeshes: [Submesh] = []
    var materials: [Material] = []
    var textures: [Texture] = []
    var sway: Sway?
    var trailing: [UInt8] = []
    /// Optional override for the raw bytes written as a texture's path plus
    /// its declared length, used to exercise malformed UTF-8 / lengths.
    var rawTexturePath: (length: UInt16, bytes: [UInt8])?

    var hasVertexColors: Bool {
        vertices.contains { $0.color != nil }
    }

    var hasUVScroll: Bool {
        materials.contains { $0.scroll != nil }
    }

    func encoded() -> Data {
        var data = Data()
        data.append(contentsOf: magic)
        appendU16(&data, version)
        var flags: UInt16 = 0
        if hasVertexColors { flags |= 1 << 0 }
        if hasUVScroll { flags |= 1 << 1 }
        if sway != nil { flags |= 1 << 2 }
        appendU16(&data, flagsOverride ?? flags)
        appendU32(&data, UInt32(vertices.count))
        appendU32(&data, UInt32(indices.count))
        appendU32(&data, UInt32(materials.count))
        appendU32(&data, UInt32(textures.count))
        appendU32(&data, UInt32(submeshes.count))

        let writeColors = flagsOverride.map { $0 & 1 != 0 } ?? hasVertexColors
        for vertex in vertices {
            appendF32(&data, vertex.position.0)
            appendF32(&data, vertex.position.1)
            appendF32(&data, vertex.position.2)
            appendF32(&data, vertex.uv.0)
            appendF32(&data, vertex.uv.1)
            if writeColors {
                let color = vertex.color ?? (0, 0, 0, 0)
                data.append(contentsOf: [color.0, color.1, color.2, color.3])
            }
        }
        for index in indices {
            appendU32(&data, index)
        }
        for submesh in submeshes {
            appendU32(&data, submesh.indexOffset)
            appendU32(&data, submesh.indexCount)
            appendU32(&data, submesh.materialIndex)
        }
        let writeScroll = flagsOverride.map { $0 & 2 != 0 } ?? hasUVScroll
        for material in materials {
            appendU16(&data, material.flags)
            appendU16(&data, material.reserved)
            appendF32(&data, material.color.0)
            appendF32(&data, material.color.1)
            appendF32(&data, material.color.2)
            appendF32(&data, material.color.3)
            appendU32(&data, UInt32(bitPattern: material.textureIndex))
            if writeScroll {
                let scroll = material.scroll ?? (0, 0)
                appendF32(&data, scroll.0)
                appendF32(&data, scroll.1)
            }
        }
        if let rawTexturePath {
            appendU16(&data, rawTexturePath.length)
            data.append(contentsOf: rawTexturePath.bytes)
            for texture in textures {
                appendU16(&data, texture.wrapFlags)
            }
        } else {
            for texture in textures {
                let bytes = Array(texture.path.utf8)
                appendU16(&data, UInt16(bytes.count))
                data.append(contentsOf: bytes)
                appendU16(&data, texture.wrapFlags)
            }
        }
        if let sway {
            appendF32(&data, sway.amplitude)
            appendF32(&data, sway.frequency)
            appendF32(&data, sway.speed)
            appendF32(&data, sway.phase)
        }
        data.append(contentsOf: trailing)
        return data
    }
}

private func appendU16(_ data: inout Data, _ value: UInt16) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
}

private func appendU32(_ data: inout Data, _ value: UInt32) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
    data.append(UInt8((value >> 16) & 0xFF))
    data.append(UInt8((value >> 24) & 0xFF))
}

private func appendF32(_ data: inout Data, _ value: Float) {
    appendU32(&data, value.bitPattern)
}

private func fullFixture() -> MeshFixture {
    var fixture = MeshFixture()
    fixture.vertices = [
        .init(position: (-1, 0, 2), uv: (0, 0), color: (255, 0, 0, 255)),
        .init(position: (3, 2, -4), uv: (1, 0), color: (0, 255, 0, 128)),
        .init(position: (0.5, -1.5, 0.25), uv: (0.25, 0.75), color: (0x40, 0x80, 0xC0, 0xFF)),
        .init(position: (10, 5, 7), uv: (-1.5, 2.5), color: (1, 2, 3, 4)),
    ]
    fixture.indices = [0, 1, 2, 2, 1, 3, 0, 3, 2]
    fixture.submeshes = [
        .init(indexOffset: 0, indexCount: 3, materialIndex: 0),
        .init(indexOffset: 3, indexCount: 3, materialIndex: 1),
        .init(indexOffset: 6, indexCount: 3, materialIndex: 2),
    ]
    fixture.textures = [
        .init(path: "env/sky/nebula.png", wrapFlags: 0x1), // U repeat, V clamp
        .init(path: "env/clouds.jpg", wrapFlags: 0x6), // U mirrored, V repeat
    ]
    fixture.materials = [
        .init(flags: 0x3, color: (2.5, 1.25, 0.5, 1.0), textureIndex: 0, scroll: (0.25, -0.5)),
        .init(flags: 0x4, color: (0.2, 0.3, 0.4, 0.75), textureIndex: 1, scroll: (0, 0)),
        .init(flags: 0x8, color: (0.9, 0.8, 0.7, 0.5), textureIndex: -1, scroll: (1, 2)),
    ]
    fixture.sway = .init(amplitude: 0.08, frequency: 0.75, speed: 1.5, phase: 0.25)
    return fixture
}

private func minimalFixture() -> MeshFixture {
    var fixture = MeshFixture()
    fixture.vertices = [
        .init(position: (0, 0, 0), uv: (0, 0), color: nil),
        .init(position: (1, 0, 0), uv: (1, 0), color: nil),
        .init(position: (0, 1, 0), uv: (0, 1), color: nil),
    ]
    fixture.indices = [0, 1, 2]
    fixture.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 0)]
    fixture.materials = [
        .init(flags: 0, color: (1, 1, 1, 1), textureIndex: -1, scroll: nil),
    ]
    return fixture
}

private func assertThrowsMeshError<T>(
    _ expression: @autoclosure () throws -> T,
    file: StaticString = #filePath,
    line: UInt = #line,
    _ check: (GaussianSplatMeshLayerError) -> Void
) {
    do {
        _ = try expression()
        XCTFail("Expected GaussianSplatMeshLayerError", file: file, line: line)
    } catch let error as GaussianSplatMeshLayerError {
        check(error)
    } catch {
        XCTFail("Unexpected error type: \(error)", file: file, line: line)
    }
}

private func assertThrowsMeshLayerError(
    _ fixture: MeshFixture,
    file: StaticString = #filePath,
    line: UInt = #line,
    _ check: (GaussianSplatMeshLayerError) -> Void
) {
    assertThrowsMeshError(
        try GaussianSplatMeshLayer.load(data: fixture.encoded()),
        file: file,
        line: line,
        check
    )
}

// MARK: - Decode tests


final class MeshLayerFormatTests: XCTestCase {
    func testFormatConstants() {
        XCTAssertEqual(GaussianSplatMeshLayer.magic, "GMSL")
        XCTAssertEqual(GaussianSplatMeshLayer.formatVersion, 4)
        XCTAssertEqual(GaussianSplatMeshLayer.supportedVersions, [1, 2, 3, 4])
        XCTAssertEqual(GaussianSplatMeshLayer.fileExtension, "gmsl")
        XCTAssertEqual(GaussianSplatMeshMaterialFlags.unlit.rawValue, 1 << 0)
        XCTAssertEqual(GaussianSplatMeshMaterialFlags.emissive.rawValue, 1 << 1)
        XCTAssertEqual(GaussianSplatMeshMaterialFlags.additive.rawValue, 1 << 2)
        XCTAssertEqual(GaussianSplatMeshMaterialFlags.alpha.rawValue, 1 << 3)
        XCTAssertEqual(
            GaussianSplatMeshMaterialFlags([.unlit, .emissive]).rawValue,
            0x3
        )
        XCTAssertEqual(GaussianSplatMeshTextureWrap.clampToEdge.rawValue, 0)
        XCTAssertEqual(GaussianSplatMeshTextureWrap.repeat.rawValue, 1)
        XCTAssertEqual(GaussianSplatMeshTextureWrap.mirroredRepeat.rawValue, 2)
    }

    func testDecodesFullAssetWithEveryFieldAndFlag() throws {
        let data = fullFixture().encoded()
        let layer = try GaussianSplatMeshLayer.load(data: data)

        XCTAssertEqual(layer.version, 1)
        XCTAssertEqual(layer.hasVertexColors, true)
        XCTAssertEqual(layer.vertices.count, 4)
        XCTAssertEqual(layer.indices, [0, 1, 2, 2, 1, 3, 0, 3, 2])

        XCTAssertEqual(layer.vertices[0].position, SIMD3(-1, 0, 2))
        XCTAssertEqual(layer.vertices[0].uv, SIMD2(0, 0))
        XCTAssertEqual(layer.vertices[0].color, SIMD4(1, 0, 0, 1))
        XCTAssertEqual(layer.vertices[1].position, SIMD3(3, 2, -4))
        XCTAssertEqual(layer.vertices[1].uv, SIMD2(1, 0))
        let c1 = try XCTUnwrap(layer.vertices[1].color)
        XCTAssertEqual(c1.x, 0, accuracy: 1e-7)
        XCTAssertEqual(c1.y, 1, accuracy: 1e-7)
        XCTAssertEqual(c1.z, 0, accuracy: 1e-7)
        XCTAssertEqual(c1.w, Float(128) / 255, accuracy: 1e-7)
        let c2 = try XCTUnwrap(layer.vertices[2].color)
        XCTAssertEqual(c2.x, Float(0x40) / 255, accuracy: 1e-7)
        XCTAssertEqual(c2.y, Float(0x80) / 255, accuracy: 1e-7)
        XCTAssertEqual(c2.z, Float(0xC0) / 255, accuracy: 1e-7)
        XCTAssertEqual(layer.vertices[3].position, SIMD3(10, 5, 7))
        XCTAssertEqual(layer.vertices[3].uv, SIMD2(-1.5, 2.5))

        XCTAssertEqual(layer.submeshes.count, 3)
        XCTAssertEqual(layer.submeshes[0].indexOffset, 0)
        XCTAssertEqual(layer.submeshes[0].indexCount, 3)
        XCTAssertEqual(layer.submeshes[0].materialIndex, 0)
        XCTAssertEqual(layer.submeshes[0].indexRange, 0..<3)
        XCTAssertEqual(layer.submeshes[1].indexRange, 3..<6)
        XCTAssertEqual(layer.submeshes[1].materialIndex, 1)
        XCTAssertEqual(layer.submeshes[2].indexRange, 6..<9)
        XCTAssertEqual(layer.submeshes[2].materialIndex, 2)

        XCTAssertEqual(layer.textures.count, 2)
        XCTAssertEqual(layer.textures[0].path, "env/sky/nebula.png")
        XCTAssertEqual(layer.textures[0].wrapU, .repeat)
        XCTAssertEqual(layer.textures[0].wrapV, .clampToEdge)
        XCTAssertEqual(layer.textures[1].path, "env/clouds.jpg")
        XCTAssertEqual(layer.textures[1].wrapU, .mirroredRepeat)
        XCTAssertEqual(layer.textures[1].wrapV, .repeat)

        XCTAssertEqual(layer.materials.count, 3)
        let m0 = layer.materials[0]
        XCTAssertEqual(m0.flags, [.unlit, .emissive])
        XCTAssertTrue(m0.flags.contains(.unlit))
        XCTAssertTrue(m0.flags.contains(.emissive))
        XCTAssertFalse(m0.flags.contains(.additive))
        XCTAssertFalse(m0.flags.contains(.alpha))
        XCTAssertEqual(m0.color, SIMD4(2.5, 1.25, 0.5, 1.0))
        XCTAssertEqual(m0.textureIndex, 0)
        XCTAssertEqual(m0.uvScrollVelocity, SIMD2(0.25, -0.5))

        let m1 = layer.materials[1]
        XCTAssertEqual(m1.flags, [.additive])
        XCTAssertTrue(m1.flags.contains(.additive))
        XCTAssertFalse(m1.flags.contains(.alpha))
        XCTAssertEqual(m1.color, SIMD4(0.2, 0.3, 0.4, 0.75))
        XCTAssertEqual(m1.textureIndex, 1)
        XCTAssertEqual(m1.uvScrollVelocity, SIMD2(0, 0))

        let m2 = layer.materials[2]
        XCTAssertEqual(m2.flags, [.alpha])
        XCTAssertTrue(m2.flags.contains(.alpha))
        XCTAssertFalse(m2.flags.contains(.additive))
        XCTAssertEqual(m2.color, SIMD4(0.9, 0.8, 0.7, 0.5))
        XCTAssertNil(m2.textureIndex)
        XCTAssertEqual(m2.uvScrollVelocity, SIMD2(1, 2))

        let sway = try XCTUnwrap(layer.vertexSway)
        XCTAssertEqual(sway.amplitude, 0.08)
        XCTAssertEqual(sway.frequency, 0.75)
        XCTAssertEqual(sway.speed, 1.5)
        XCTAssertEqual(sway.phase, 0.25)

        XCTAssertEqual(layer.bounds.min, SIMD3(-1, -1.5, -4))
        XCTAssertEqual(layer.bounds.max, SIMD3(10, 5, 7))
        XCTAssertEqual(layer.bounds.center, SIMD3(4.5, 1.75, 1.5))
        XCTAssertEqual(layer.bounds.size, SIMD3(11, 6.5, 11))
        XCTAssertEqual(layer.bounds.maxExtent, 11)
    }

    func testDecodesMinimalAssetWithoutOptionalSections() throws {
        let layer = try GaussianSplatMeshLayer.load(data: minimalFixture().encoded())
        XCTAssertEqual(layer.version, 1)
        XCTAssertFalse(layer.hasVertexColors)
        XCTAssertEqual(layer.vertices.count, 3)
        XCTAssertEqual(layer.vertices[0].position, SIMD3(0, 0, 0))
        XCTAssertEqual(layer.vertices[0].uv, SIMD2(0, 0))
        XCTAssertNil(layer.vertices[0].color)
        XCTAssertEqual(layer.indices, [0, 1, 2])
        XCTAssertEqual(layer.submeshes.count, 1)
        XCTAssertEqual(layer.materials.count, 1)
        XCTAssertTrue(layer.materials[0].flags.isEmpty)
        XCTAssertEqual(layer.materials[0].color, SIMD4(1, 1, 1, 1))
        XCTAssertNil(layer.materials[0].textureIndex)
        XCTAssertNil(layer.materials[0].uvScrollVelocity)
        XCTAssertTrue(layer.textures.isEmpty)
        XCTAssertNil(layer.vertexSway)
        XCTAssertEqual(layer.bounds.min, SIMD3(0, 0, 0))
        XCTAssertEqual(layer.bounds.max, SIMD3(1, 1, 0))
        XCTAssertEqual(layer.bounds.size, SIMD3(1, 1, 0))
        XCTAssertEqual(layer.bounds.maxExtent, 1)
    }

    func testBoundsSpanNegativeAndPositiveVertices() throws {
        var fixture = minimalFixture()
        fixture.vertices[0].position = (-2, -3, -4)
        fixture.vertices[1].position = (5, 1, 2)
        fixture.vertices[2].position = (0, 7, -1)
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        XCTAssertEqual(layer.bounds.min, SIMD3(-2, -3, -4))
        XCTAssertEqual(layer.bounds.max, SIMD3(5, 7, 2))
        XCTAssertEqual(layer.bounds.center, SIMD3(1.5, 2, -1))
        XCTAssertEqual(layer.bounds.size, SIMD3(7, 10, 6))
        XCTAssertEqual(layer.bounds.maxExtent, 10)
    }
}

// MARK: - Rejection tests

final class MeshLayerValidationTests: XCTestCase {
    func testTruncatedInputAtEveryPrefixIsRejected() {
        let full = fullFixture().encoded()
        for length in 0..<full.count {
            let truncated = full.prefix(length)
            do {
                _ = try GaussianSplatMeshLayer.load(data: Data(truncated))
                XCTFail("Prefix of \(length) bytes should be rejected")
            } catch let error as GaussianSplatMeshLayerError {
                guard case .truncated = error else {
                    XCTFail("Prefix \(length) gave \(error), expected truncated")
                    continue
                }
            } catch {
                XCTFail("Unexpected error type at prefix \(length): \(error)")
            }
        }
        XCTAssertNoThrow(try GaussianSplatMeshLayer.load(data: full))
    }

    func testTruncatedTexturePathAndSwayAreRejected() {
        var fixture = fullFixture()
        fixture.rawTexturePath = (length: 100, bytes: Array("env/sky/nebula.png".utf8))
        assertThrowsMeshError(try GaussianSplatMeshLayer.load(data: fixture.encoded())) { error in
            guard case .truncated = error else {
                return XCTFail("Expected truncated, got \(error)")
            }
        }

        let full = fullFixture().encoded()
        let withoutSwayTail = full.dropLast(4)
        assertThrowsMeshError(try GaussianSplatMeshLayer.load(data: Data(withoutSwayTail))) { error in
            guard case .truncated = error else {
                return XCTFail("Expected truncated, got \(error)")
            }
        }
    }

    func testTrailingBytesRejected() {
        var fixture = fullFixture()
        fixture.trailing = [0]
        assertThrowsMeshError(try GaussianSplatMeshLayer.load(data: fixture.encoded())) { error in
            guard case .invalidData(let message) = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
            XCTAssertTrue(message.lowercased().contains("trailing"))
        }
    }

    func testBadMagicRejected() {
        for magic in ["GSLM", "GML1", "\0\0\0\0"] {
            var fixture = minimalFixture()
            fixture.magic = Array(magic.utf8)
            assertThrowsMeshError(try GaussianSplatMeshLayer.load(data: fixture.encoded())) { error in
                guard case .invalidMagic = error else {
                    return XCTFail("Expected invalidMagic for \(magic), got \(error)")
                }
                XCTAssertFalse(error.localizedDescription.isEmpty)
            }
        }
    }

    func testUnsupportedVersionRejected() {
        for version: UInt16 in [0, 5, 99] {
            var fixture = minimalFixture()
            fixture.version = version
            assertThrowsMeshError(try GaussianSplatMeshLayer.load(data: fixture.encoded())) { error in
                guard case .unsupportedVersion(let reported) = error else {
                    return XCTFail("Expected unsupportedVersion, got \(error)")
                }
                XCTAssertEqual(reported, version)
                XCTAssertTrue(error.localizedDescription.contains("\(version)"))
            }
        }
    }

    func testReservedHeaderFlagBitsRejected() {
        for bit in 3..<16 {
            var fixture = minimalFixture()
            fixture.flagsOverride = 1 << UInt16(bit)
            assertThrowsMeshError(try GaussianSplatMeshLayer.load(data: fixture.encoded())) { error in
                guard case .invalidData = error else {
                    return XCTFail("Expected invalidData for bit \(bit), got \(error)")
                }
            }
        }
    }

    func testHeaderCountValidation() {
        var noVertices = minimalFixture()
        noVertices.vertices = []
        noVertices.indices = []
        noVertices.submeshes = []
        assertThrowsMeshError(try GaussianSplatMeshLayer.load(data: noVertices.encoded())) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var noIndices = minimalFixture()
        noIndices.indices = []
        noIndices.submeshes = []
        assertThrowsMeshLayerError(noIndices) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var noMaterials = minimalFixture()
        noMaterials.materials = []
        assertThrowsMeshLayerError(noMaterials) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var noSubmeshes = minimalFixture()
        noSubmeshes.submeshes = []
        assertThrowsMeshLayerError(noSubmeshes) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }
    }

    func testNonFiniteVertexDataRejected() {
        var nanPosition = minimalFixture()
        nanPosition.vertices[1].position = (.nan, 0, 0)
        assertThrowsMeshLayerError(nanPosition) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var infUV = minimalFixture()
        infUV.vertices[2].uv = (.infinity, 0)
        assertThrowsMeshLayerError(infUV) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }
    }

    func testInvalidIndexRejected() {
        var fixture = minimalFixture()
        fixture.indices = [0, 3, 2]
        assertThrowsMeshLayerError(fixture) { error in
            guard case .invalidIndex(let message) = error else {
                return XCTFail("Expected invalidIndex, got \(error)")
            }
            XCTAssertTrue(message.contains("3"))
        }
    }

    func testInvalidSubmeshPartitionRejected() {
        // Offset not aligned to triangle.
        var badOffset = minimalFixture()
        badOffset.indices = [0, 1, 2, 0, 1, 2]
        badOffset.submeshes = [.init(indexOffset: 1, indexCount: 3, materialIndex: 0)]
        assertThrowsMeshLayerError(badOffset) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Count not a multiple of 3.
        var badCount = minimalFixture()
        badCount.indices = [0, 1, 2, 0, 1, 2]
        badCount.submeshes = [.init(indexOffset: 0, indexCount: 4, materialIndex: 0)]
        assertThrowsMeshLayerError(badCount) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Gap between submeshes.
        var gap = minimalFixture()
        gap.indices = [0, 1, 2, 0, 1, 2]
        gap.submeshes = [
            .init(indexOffset: 0, indexCount: 3, materialIndex: 0),
            .init(indexOffset: 4, indexCount: 2, materialIndex: 0),
        ]
        assertThrowsMeshLayerError(gap) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Submeshes do not cover every index.
        var short = minimalFixture()
        short.indices = [0, 1, 2, 0, 1, 2]
        short.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 0)]
        assertThrowsMeshLayerError(short) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Empty submesh.
        var empty = minimalFixture()
        empty.submeshes = [.init(indexOffset: 0, indexCount: 0, materialIndex: 0)]
        assertThrowsMeshLayerError(empty) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Material index out of range.
        var badMaterial = minimalFixture()
        badMaterial.indices = [0, 1, 2, 0, 1, 2]
        badMaterial.submeshes = [
            .init(indexOffset: 0, indexCount: 3, materialIndex: 0),
            .init(indexOffset: 3, indexCount: 3, materialIndex: 1),
        ]
        assertThrowsMeshLayerError(badMaterial) { error in
            guard case .invalidReference = error else {
                return XCTFail("Expected invalidReference, got \(error)")
            }
        }
    }

    func testInvalidMaterialDataRejected() {
        // Texture index out of range.
        var badTexture = minimalFixture()
        badTexture.materials[0].textureIndex = 0
        assertThrowsMeshLayerError(badTexture) { error in
            guard case .invalidReference = error else {
                return XCTFail("Expected invalidReference, got \(error)")
            }
        }

        // Unknown material flag bit.
        for bit in 4..<16 {
            var unknownFlag = minimalFixture()
            unknownFlag.materials[0].flags = 1 << UInt16(bit)
            assertThrowsMeshLayerError(unknownFlag) { error in
                guard case .invalidData = error else {
                    return XCTFail("Expected invalidData for bit \(bit), got \(error)")
                }
            }
        }

        // Reserved material field must be zero.
        var reserved = minimalFixture()
        reserved.materials[0].reserved = 1
        assertThrowsMeshLayerError(reserved) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Additive and alpha blend modes conflict.
        var conflicting = minimalFixture()
        conflicting.materials[0].flags = 0x4 | 0x8
        assertThrowsMeshLayerError(conflicting) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Non-finite / negative material color.
        var nanColor = minimalFixture()
        nanColor.materials[0].color = (.nan, 1, 1, 1)
        assertThrowsMeshLayerError(nanColor) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var negativeColor = minimalFixture()
        negativeColor.materials[0].color = (-0.1, 1, 1, 1)
        assertThrowsMeshLayerError(negativeColor) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var alphaOutOfRange = minimalFixture()
        alphaOutOfRange.materials[0].color = (1, 1, 1, 1.2)
        assertThrowsMeshLayerError(alphaOutOfRange) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var nanScroll = minimalFixture()
        nanScroll.materials[0].scroll = (.nan, 0)
        assertThrowsMeshLayerError(nanScroll) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Non-negative HDR emissive colors above 1.0 are valid.
        var hdr = minimalFixture()
        hdr.materials[0].flags = 0x3
        hdr.materials[0].color = (12.5, 6, 2, 1)
        XCTAssertNoThrow(try GaussianSplatMeshLayer.load(data: hdr.encoded()))
    }

    func testInvalidTextureReferencesRejected() {
        let invalidPaths = [
            "",
            "/absolute.png",
            "../escape.png",
            "env/../escape.png",
            "env//double.png",
            "env/./dot.png",
            "env\\windows.png",
            "env/texture\0.png",
        ]
        for path in invalidPaths {
            var fixture = minimalFixture()
            fixture.materials[0].textureIndex = 0
            fixture.textures = [.init(path: path, wrapFlags: 0)]
            assertThrowsMeshLayerError(fixture) { error in
                guard case .invalidReference = error else {
                    return XCTFail("Expected invalidReference for '\(path)', got \(error)")
                }
            }
        }

        // Invalid UTF-8 path bytes.
        var badUTF8 = minimalFixture()
        badUTF8.materials[0].textureIndex = 0
        badUTF8.textures = [.init(path: "env/x.png", wrapFlags: 0)]
        badUTF8.rawTexturePath = (length: 2, bytes: [0xFF, 0xFE])
        assertThrowsMeshLayerError(badUTF8) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Wrap mode 3 is reserved.
        var badWrapU = minimalFixture()
        badWrapU.materials[0].textureIndex = 0
        badWrapU.textures = [.init(path: "env/x.png", wrapFlags: 0x3)]
        assertThrowsMeshLayerError(badWrapU) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badWrapV = minimalFixture()
        badWrapV.materials[0].textureIndex = 0
        badWrapV.textures = [.init(path: "env/x.png", wrapFlags: 0x3 << 2)]
        assertThrowsMeshLayerError(badWrapV) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        // Reserved wrap flag bits.
        var reservedWrap = minimalFixture()
        reservedWrap.materials[0].textureIndex = 0
        reservedWrap.textures = [.init(path: "env/x.png", wrapFlags: 1 << 4)]
        assertThrowsMeshLayerError(reservedWrap) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }
    }

    func testInvalidSwayParametersRejected() {
        var negativeAmplitude = minimalFixture()
        negativeAmplitude.sway = .init(amplitude: -0.1, frequency: 1, speed: 1, phase: 0)
        assertThrowsMeshLayerError(negativeAmplitude) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var negativeFrequency = minimalFixture()
        negativeFrequency.sway = .init(amplitude: 0.1, frequency: -1, speed: 1, phase: 0)
        assertThrowsMeshLayerError(negativeFrequency) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var nanPhase = minimalFixture()
        nanPhase.sway = .init(amplitude: 0.1, frequency: 1, speed: 1, phase: .nan)
        assertThrowsMeshLayerError(nanPhase) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }
    }
}

// MARK: - URL loading seam

final class MeshLayerLoadingTests: XCTestCase {
    private func makeTempDirectory() throws -> URL {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("mesh-layer-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    func testLoadFromURLValidatesTextureFilesWhenBaseProvided() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        var fixture = minimalFixture()
        fixture.materials[0].textureIndex = 0
        fixture.textures = [.init(path: "env/tex/albedo.png", wrapFlags: 0x1)]
        let assetURL = root.appendingPathComponent("layer.gmsl")
        try fixture.encoded().write(to: assetURL)

        // Structural load without a texture base succeeds even before the
        // referenced texture exists.
        XCTAssertNoThrow(try GaussianSplatMeshLayer.load(from: assetURL))

        // With a texture base, a missing referenced file is a clear error.
        assertThrowsMeshError(
            try GaussianSplatMeshLayer.load(from: assetURL, textureBaseURL: root)
        ) { error in
            guard case .missingTexture(let path) = error else {
                return XCTFail("Expected missingTexture, got \(error)")
            }
            XCTAssertEqual(path, "env/tex/albedo.png")
        }

        // Creating the texture file makes validation pass.
        let textureURL = root.appendingPathComponent("env/tex/albedo.png")
        try FileManager.default.createDirectory(
            at: textureURL.deletingLastPathComponent(),
            withIntermediateDirectories: true
        )
        try Data([0]).write(to: textureURL)
        let loaded = try GaussianSplatMeshLayer.load(from: assetURL, textureBaseURL: root)
        XCTAssertEqual(loaded.textures.map(\.path), ["env/tex/albedo.png"])
    }

    func testTextureURLResolvesNestedRelativePathAndRejectsOutOfRange() throws {
        var fixture = minimalFixture()
        fixture.materials[0].textureIndex = 0
        fixture.textures = [.init(path: "env/tex/albedo.png", wrapFlags: 0)]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        let root = URL(fileURLWithPath: "/tmp/mesh-layer-root", isDirectory: true)

        XCTAssertEqual(
            layer.textureURL(for: 0, relativeTo: root)?.path,
            root.appendingPathComponent("env/tex/albedo.png").path
        )
        XCTAssertNil(layer.textureURL(for: 1, relativeTo: root))
        XCTAssertNil(layer.textureURL(for: -1, relativeTo: root))
    }

    func testValidateTexturesExistReportsMissingAndRejectsDirectories() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }

        var fixture = minimalFixture()
        fixture.materials[0].textureIndex = 0
        fixture.textures = [.init(path: "textures/a.png", wrapFlags: 0)]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())

        assertThrowsMeshError(try layer.validateTexturesExist(relativeTo: root)) { error in
            guard case .missingTexture = error else {
                return XCTFail("Expected missingTexture, got \(error)")
            }
        }

        // A directory at the texture path is not a valid texture file.
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("textures/a.png"),
            withIntermediateDirectories: true
        )
        assertThrowsMeshError(try layer.validateTexturesExist(relativeTo: root)) { error in
            guard case .missingTexture = error else {
                return XCTFail("Expected missingTexture, got \(error)")
            }
        }
    }

    func testLoadFromMissingURLReportsFileReadFailure() {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("does-not-exist-\(UUID().uuidString).gmsl")
        assertThrowsMeshError(try GaussianSplatMeshLayer.load(from: url)) { error in
            guard case .fileReadFailed = error else {
                return XCTFail("Expected fileReadFailed, got \(error)")
            }
            XCTAssertTrue(error.localizedDescription.contains(url.lastPathComponent))
        }
    }

    func testLoadFromURLRejectsMalformedFile() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("bad.gmsl")
        try Data("not a mesh".utf8).write(to: url)
        assertThrowsMeshError(try GaussianSplatMeshLayer.load(from: url)) { error in
            guard case .truncated = error else {
                return XCTFail("Expected truncated, got \(error)")
            }
        }
    }

    func testTextureResolutionRejectsSymlinkEscape() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let outside = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: outside) }
        try Data([0]).write(to: outside.appendingPathComponent("secret.png"))
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("textures"),
            withDestinationURL: outside
        )

        var fixture = minimalFixture()
        fixture.materials[0].textureIndex = 0
        fixture.textures = [.init(path: "textures/secret.png", wrapFlags: 0)]
        let assetURL = root.appendingPathComponent("layer.gmsl")
        try fixture.encoded().write(to: assetURL)
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())

        assertThrowsMeshError(try layer.validateTexturesExist(relativeTo: root)) { error in
            guard case .textureEscapesBaseURL(let path) = error else {
                return XCTFail("Expected textureEscapesBaseURL, got \(error)")
            }
            XCTAssertEqual(path, "textures/secret.png")
        }
        XCTAssertNil(layer.textureURL(for: 0, relativeTo: root))
        assertThrowsMeshError(
            try GaussianSplatMeshLayer.load(from: assetURL, textureBaseURL: root)
        ) { error in
            guard case .textureEscapesBaseURL = error else {
                return XCTFail("Expected textureEscapesBaseURL, got \(error)")
            }
        }
    }

    func testLoadRejectsOversizedFileBeforeReading() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let url = root.appendingPathComponent("huge.gmsl")
        FileManager.default.createFile(atPath: url.path, contents: nil)
        let handle = try FileHandle(forWritingTo: url)
        defer { try? handle.close() }
        try handle.truncate(
            atOffset: UInt64(GaussianSplatMeshLayer.maximumFileSizeBytes + 1)
        )

        assertThrowsMeshError(try GaussianSplatMeshLayer.load(from: url)) { error in
            guard case .fileTooLarge(let bytes) = error else {
                return XCTFail("Expected fileTooLarge, got \(error)")
            }
            XCTAssertGreaterThan(bytes, GaussianSplatMeshLayer.maximumFileSizeBytes)
        }
    }

    func testTextureResolutionAllowsSymlinkInsideBase() throws {
        let root = try makeTempDirectory()
        defer { try? FileManager.default.removeItem(at: root) }
        let real = root.appendingPathComponent("real", isDirectory: true)
        try FileManager.default.createDirectory(at: real, withIntermediateDirectories: true)
        try Data([0]).write(to: real.appendingPathComponent("albedo.png"))
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("env"),
            withDestinationURL: real
        )

        var fixture = minimalFixture()
        fixture.materials[0].textureIndex = 0
        fixture.textures = [.init(path: "env/albedo.png", wrapFlags: 0)]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        XCTAssertNoThrow(try layer.validateTexturesExist(relativeTo: root))
        XCTAssertEqual(
            layer.textureURL(for: 0, relativeTo: root)?.lastPathComponent,
            "albedo.png"
        )
    }

}

// MARK: - Independent GMSL v2 fixture writer and decode/validation tests

private struct MeshV2Fixture {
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

    struct Material {
        var flags: UInt16 = 0x1
        var reserved: UInt16 = 0
        var color: (Float, Float, Float, Float) = (1, 1, 1, 1)
        var textureIndex: Int32 = 0
        var scroll: (Float, Float)? = (0.01, -0.02)
        var style: Style = Style()
    }

    struct Texture {
        var path: String
        var wrapFlags: UInt16 = 1
    }

    var version: UInt16 = 2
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
        appendU16(&data, version)
        var flags: UInt16 = 1 << 0
        if materials.contains(where: { $0.scroll != nil }) { flags |= 1 << 1 }
        appendU16(&data, flagsOverride ?? flags)
        appendU32(&data, UInt32(vertices.count))
        appendU32(&data, UInt32(indices.count))
        appendU32(&data, UInt32(materials.count))
        appendU32(&data, UInt32(textures.count))
        appendU32(&data, UInt32(submeshes.count))

        for vertex in vertices {
            appendF32(&data, vertex.position.0)
            appendF32(&data, vertex.position.1)
            appendF32(&data, vertex.position.2)
            appendF32(&data, vertex.normal.0)
            appendF32(&data, vertex.normal.1)
            appendF32(&data, vertex.normal.2)
            appendF32(&data, vertex.uv.0)
            appendF32(&data, vertex.uv.1)
            data.append(contentsOf: [
                vertex.color.0, vertex.color.1, vertex.color.2, vertex.color.3,
                vertex.style.0, vertex.style.1, vertex.style.2, vertex.style.3,
            ])
        }
        for index in indices { appendU32(&data, index) }
        for submesh in submeshes {
            appendU32(&data, submesh.indexOffset)
            appendU32(&data, submesh.indexCount)
            appendU32(&data, submesh.materialIndex)
        }
        let writeScroll = (flagsOverride ?? flags) & 2 != 0
        for material in materials {
            appendU16(&data, material.flags)
            appendU16(&data, material.reserved)
            appendF32(&data, material.color.0)
            appendF32(&data, material.color.1)
            appendF32(&data, material.color.2)
            appendF32(&data, material.color.3)
            appendU32(&data, UInt32(bitPattern: material.textureIndex))
            if writeScroll {
                let scroll = material.scroll ?? (0, 0)
                appendF32(&data, scroll.0)
                appendF32(&data, scroll.1)
            }
            let style = material.style
            appendU16(&data, style.flags)
            appendU16(&data, style.reserved)
            appendF32(&data, style.thresholdLow)
            appendF32(&data, style.thresholdHigh)
            for component in [
                style.shadow.0, style.shadow.1, style.shadow.2, style.shadow.3,
                style.mid.0, style.mid.1, style.mid.2, style.mid.3,
                style.lit.0, style.lit.1, style.lit.2, style.lit.3,
                style.rimColor.0, style.rimColor.1, style.rimColor.2, style.rimColor.3,
                style.rimParams.0, style.rimParams.1, style.rimParams.2, style.rimParams.3,
            ] {
                appendF32(&data, component)
            }
            appendF32(&data, style.alphaCutoff)
            for component in [style.wind.0, style.wind.1, style.wind.2, style.wind.3] {
                appendF32(&data, component)
            }
        }
        for texture in textures {
            let bytes = Array(texture.path.utf8)
            appendU16(&data, UInt16(bytes.count))
            data.append(contentsOf: bytes)
            appendU16(&data, texture.wrapFlags)
        }
        data.append(contentsOf: trailing)
        return data
    }
}

private func fullV2Fixture() -> MeshV2Fixture {
    var fixture = MeshV2Fixture()
    fixture.vertices = [
        .init(position: (-1, 0, 2), normal: (0, 1, 0), uv: (0, 0),
              color: (255, 128, 64, 200), style: (0, 128, 255, 64)),
        .init(position: (3, 2, -4), normal: (0, 0, 1), uv: (1, 0),
              color: (255, 255, 255, 255), style: (255, 0, 128, 192)),
        .init(position: (0.5, -1.5, 0.25), normal: (1, 0, 0), uv: (0.25, 0.75),
              color: (40, 80, 120, 255), style: (128, 128, 128, 128)),
    ]
    fixture.indices = [0, 1, 2]
    fixture.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 0)]
    fixture.materials = [.init()]
    fixture.textures = [.init(path: "env/leaves.png", wrapFlags: 1)]
    return fixture
}

private func assertV2Throws(
    _ fixture: MeshV2Fixture,
    file: StaticString = #filePath,
    line: UInt = #line,
    _ check: (GaussianSplatMeshLayerError) -> Void
) {
    assertThrowsMeshError(
        try GaussianSplatMeshLayer.load(data: fixture.encoded()),
        file: file,
        line: line,
        check
    )
}

final class MeshLayerV2FormatTests: XCTestCase {
    func testDecodesV2FullStylizedAsset() throws {
        let layer = try GaussianSplatMeshLayer.load(data: fullV2Fixture().encoded())
        XCTAssertEqual(layer.version, 2)
        XCTAssertEqual(layer.versionDescription, "GMSL v2")
        XCTAssertTrue(layer.hasVertexColors)
        XCTAssertTrue(layer.hasVertexNormals)
        XCTAssertTrue(layer.hasStylizedMaterials)
        XCTAssertNil(layer.vertexSway)
        XCTAssertEqual(layer.vertices.count, 3)
        XCTAssertEqual(layer.vertices[0].normal, SIMD3(0, 1, 0))
        XCTAssertEqual(layer.vertices[1].normal, SIMD3(0, 0, 1))
        XCTAssertEqual(layer.vertices[0].style, SIMD4(0, 128.0 / 255, 1, 64.0 / 255))
        XCTAssertEqual(layer.vertices[0].color?.x ?? -1, 1, accuracy: 1e-6)

        let material = try XCTUnwrap(layer.materials.first)
        let style = try XCTUnwrap(material.style)
        XCTAssertTrue(style.isCelEnabled)
        XCTAssertTrue(style.isRimEnabled)
        XCTAssertTrue(style.usesAlphaTest)
        XCTAssertTrue(style.usesWind)
        XCTAssertEqual(style.celThresholds, SIMD2(0.35, 0.65))
        XCTAssertEqual(style.celShadowColor, SIMD3(0.55, 0.62, 0.85))
        XCTAssertEqual(style.celMidColor, SIMD3(0.80, 0.84, 1.0))
        XCTAssertEqual(style.celLitColor, SIMD3(1.05, 1.0, 0.95))
        XCTAssertEqual(style.rimColor, SIMD3(0.4, 0.8, 1.0))
        XCTAssertEqual(style.rimStrength, 0.35, accuracy: 1e-6)
        XCTAssertEqual(style.rimPower, 3.0, accuracy: 1e-6)
        XCTAssertEqual(style.alphaCutoff, 0.5, accuracy: 1e-6)
        XCTAssertEqual(style.windAmplitude, 0.04, accuracy: 1e-6)
        XCTAssertEqual(style.windFrequency, 1.5, accuracy: 1e-6)
        XCTAssertEqual(style.windSpeed, 1.8, accuracy: 1e-6)
        XCTAssertEqual(style.windPhase, 0.2, accuracy: 1e-6)
        XCTAssertEqual(material.uvScrollVelocity, SIMD2(0.01, -0.02))
        XCTAssertEqual(layer.textures.first?.path, "env/leaves.png")
    }

    func testV2TruncatedAtEveryPrefixIsRejected() {
        let full = fullV2Fixture().encoded()
        for length in 0..<full.count {
            do {
                _ = try GaussianSplatMeshLayer.load(data: Data(full.prefix(length)))
                XCTFail("v2 prefix \(length) should be rejected")
            } catch let error as GaussianSplatMeshLayerError {
                guard case .truncated = error else {
                    XCTFail("v2 prefix \(length) gave \(error), expected truncated")
                    continue
                }
            } catch {
                XCTFail("v2 prefix \(length) unexpected error: \(error)")
            }
        }
        XCTAssertNoThrow(try GaussianSplatMeshLayer.load(data: full))
    }

    func testV2RejectsInvalidHeaderFlagsAndNormals() {
        var missingColorsFlag = fullV2Fixture()
        missingColorsFlag.flagsOverride = 2
        assertV2Throws(missingColorsFlag) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var swayFlag = fullV2Fixture()
        swayFlag.flagsOverride = 0x5
        assertV2Throws(swayFlag) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var zeroNormal = fullV2Fixture()
        zeroNormal.vertices[0].normal = (0, 0, 0)
        assertV2Throws(zeroNormal) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var nanNormal = fullV2Fixture()
        nanNormal.vertices[1].normal = (.nan, 0, 1)
        assertV2Throws(nanNormal) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }
    }

    func testV2RejectsInvalidStyleFields() {
        var badFlags = fullV2Fixture()
        badFlags.materials[0].style.flags = 1 << 4
        assertV2Throws(badFlags) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badReserved = fullV2Fixture()
        badReserved.materials[0].style.reserved = 1
        assertV2Throws(badReserved) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badThresholds = fullV2Fixture()
        badThresholds.materials[0].style.thresholdLow = 0.7
        badThresholds.materials[0].style.thresholdHigh = 0.6
        assertV2Throws(badThresholds) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badCutoff = fullV2Fixture()
        badCutoff.materials[0].style.alphaCutoff = 1.5
        assertV2Throws(badCutoff) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badRim = fullV2Fixture()
        badRim.materials[0].style.rimParams.0 = -1
        assertV2Throws(badRim) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var badWind = fullV2Fixture()
        badWind.materials[0].style.wind.0 = -0.1
        assertV2Throws(badWind) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }

        var alphaTestBlend = fullV2Fixture()
        alphaTestBlend.materials[0].flags = 0x9 // unlit + alpha blend
        assertV2Throws(alphaTestBlend) { error in
            guard case .invalidData = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
        }
    }

    func testV2RejectsTrailingBytes() {
        var fixture = fullV2Fixture()
        fixture.trailing = [0]
        assertV2Throws(fixture) { error in
            guard case .invalidData(let message) = error else {
                return XCTFail("Expected invalidData, got \(error)")
            }
            XCTAssertTrue(message.lowercased().contains("trailing"))
        }
    }

    func testV2StyleFlagsDecodeIndependently() throws {
        for bit in 0..<4 {
            var fixture = fullV2Fixture()
            fixture.materials[0].style.flags = 1 << UInt16(bit)
            let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
            let style = try XCTUnwrap(layer.materials.first?.style)
            XCTAssertEqual(style.isCelEnabled, bit == 0)
            XCTAssertEqual(style.isRimEnabled, bit == 1)
            XCTAssertEqual(style.usesAlphaTest, bit == 2)
            XCTAssertEqual(style.usesWind, bit == 3)
        }
    }

    func testMeshStyleConfigurationValidatesLightDirection() {
        let normalized = GaussianSplatMeshStyleConfiguration(
            lightDirection: SIMD3(0, 3, 0)
        ).validated()
        XCTAssertEqual(normalized.lightDirection, SIMD3(0, 1, 0))

        for bad in [
            SIMD3<Float>(0, 0, 0),
            SIMD3<Float>(.nan, 1, 0),
            SIMD3<Float>(.infinity, 1, 0),
        ] {
            let config = GaussianSplatMeshStyleConfiguration(lightDirection: bad).validated()
            XCTAssertEqual(config.lightDirection, GaussianSplatMeshStyleConfiguration.defaultLightDirection)
        }

        var configuration = GaussianSplatRenderConfiguration()
        configuration.meshStyle.lightDirection = SIMD3(0, 2, 0)
        XCTAssertEqual(
            configuration.validated().meshStyle.lightDirection,
            SIMD3(0, 1, 0)
        )
    }

    func testStylizedMeshUniformLayoutStrides() throws {
        XCTAssertEqual(GaussianMeshGPUFormat.stylizedVertexStride, 80)
        XCTAssertEqual(GaussianMeshGPUFormat.stylizedUniformsStride, 176)
        XCTAssertEqual(GaussianMeshGPUFormat.stylizedUniformsArrayStride, 352)
        XCTAssertEqual(GaussianMeshGPUFormat.styleMaterialUniformsStride, 176)
        try GaussianMeshGPUFormat.validateLayout()
    }

    func testDefaultMeshStyleLightDirectionIsUnitLengthAndStable() {
        let direction = GaussianSplatMeshStyleConfiguration.defaultLightDirection
        XCTAssertEqual(simd_length(direction), 1.0, accuracy: 1e-5)
        let validated = GaussianSplatMeshStyleConfiguration(
            lightDirection: direction
        ).validated().lightDirection
        XCTAssertEqual(simd_length(validated), 1.0, accuracy: 1e-5)
        XCTAssertEqual(validated.x, direction.x, accuracy: 1e-5)
        XCTAssertEqual(validated.y, direction.y, accuracy: 1e-5)
        XCTAssertEqual(validated.z, direction.z, accuracy: 1e-5)
    }

    func testStylizedShaderUsesWorldPositionForWindPhase() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let shader = try String(
            contentsOf: repoRoot.appendingPathComponent("Sources/GaussianSplatRender/GaussianSplatShaders.metal"),
            encoding: .utf8
        )
        let vertexStart = try XCTUnwrap(shader.range(of: "vertex MeshStylizedVaryings meshLayerStylizedVertex"))
        let fragmentStart = try XCTUnwrap(shader.range(of: "fragment float4 meshLayerStylizedFragment"))
        let vertexBlock = String(shader[vertexStart.lowerBound..<fragmentStart.lowerBound])
        let worldPositionPattern = try NSRegularExpression(
            pattern: #"u\.worldModel\s*\*\s*float4\(\s*v\.position\s*,\s*1\.0\s*\)"#
        )
        let vertexRange = NSRange(vertexBlock.startIndex..<vertexBlock.endIndex, in: vertexBlock)
        XCTAssertNotNil(worldPositionPattern.firstMatch(in: vertexBlock, range: vertexRange),
                        "wind phase must evaluate the world-space vertex position")
        XCTAssertFalse(vertexBlock.contains("(v.position.x + v.position.z) * material.windParams.y"),
                       "wind phase must not use pre-transform local XZ")
        let formatDoc = try String(
            contentsOf: repoRoot.appendingPathComponent("docs/mesh-layer-format.md"),
            encoding: .utf8
        )
        XCTAssertTrue(formatDoc.contains("world-position phase") || formatDoc.contains("world position"))
        XCTAssertFalse(formatDoc.contains("All GMSL\n  environment surfaces are expected to be unlit/emissive in this iteration"))
    }

    func testPackageDocsDescribeStylizedShaderAndV2Layouts() throws {
        let repoRoot = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
        let readme = try String(contentsOf: repoRoot.appendingPathComponent("README.md"), encoding: .utf8)
        for needle in ["v1/v2/v3/v4 binary", "stylized", "80-byte", "176-byte", "0.9 API line"] {
            XCTAssertTrue(readme.contains(needle), "README missing \(needle)")
        }
        let layerDoc = try String(
            contentsOf: repoRoot.appendingPathComponent("docs/mesh-layer-format.md"),
            encoding: .utf8
        )
        for needle in ["GMSL v1/v2", "v2 stylized", "alpha-test", "world-position phase"] {
            XCTAssertTrue(layerDoc.contains(needle), "mesh-layer-format missing \(needle)")
        }
        let api = try String(
            contentsOf: repoRoot.appendingPathComponent("Sources/GaussianSplatRender/Public/GaussianSplatMeshLayer.swift"),
            encoding: .utf8
        )
        XCTAssertFalse(api.contains("the current renderer always uses unlit shading"))
        XCTAssertTrue(api.contains("GMSL v2") || api.contains("v2 stylized"))
    }
}
