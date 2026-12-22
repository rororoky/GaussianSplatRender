import XCTest
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

private func v4AppendU16(_ data: inout Data, _ value: UInt16) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
}

private func v4AppendU32(_ data: inout Data, _ value: UInt32) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
    data.append(UInt8((value >> 16) & 0xFF))
    data.append(UInt8((value >> 24) & 0xFF))
}

private func v4AppendF32(_ data: inout Data, _ value: Float) {
    v4AppendU32(&data, value.bitPattern)
}

struct MeshV4Fixture {
    struct Vertex {
        var position: (Float, Float, Float) = (0, 0, 0)
        var normal: (Float, Float, Float) = (0, 1, 0)
        var uv: (Float, Float) = (0, 0)
        var color: (UInt8, UInt8, UInt8, UInt8) = (255, 255, 255, 255)
        var style: (UInt8, UInt8, UInt8, UInt8) = (0, 128, 255, 64)
    }

    struct Material {
        var flags: UInt16 = 0x1
        var kind: UInt8 = 0xFF
        var reserved: UInt8 = 0
        var color: (Float, Float, Float, Float) = (1, 1, 1, 1)
        var textureIndex: Int32 = -1
        var scroll: (Float, Float)?
        var programID: String? = "app.optical_art"
        var payload: [UInt8] = [0xDE, 0xAD, 0xBE, 0xEF]
        var payloadLengthOverride: UInt32?
    }

    struct Texture {
        var path: String
        var wrapFlags: UInt16 = 1
    }

    var version: UInt16 = 4
    var flagsOverride: UInt16?
    var vertices: [Vertex] = [
        .init(position: (0, 0, 0), uv: (0, 0)),
        .init(position: (1, 0, 0), uv: (1, 0)),
        .init(position: (0, 1, 0), uv: (0, 1)),
    ]
    var indices: [UInt32] = [0, 1, 2]
    var submeshes: [(offset: UInt32, count: UInt32, material: UInt32)] = [(0, 3, 0)]
    var materials: [Material] = [Material()]
    var textures: [Texture] = []
    var trailing: [UInt8] = []

    func encoded() -> Data {
        var data = Data()
        data.append(contentsOf: Array("GMSL".utf8))
        v4AppendU16(&data, version)
        var flags: UInt16 = 1 << 0
        if materials.contains(where: { $0.scroll != nil }) {
            flags |= 1 << 1
        }
        v4AppendU16(&data, flagsOverride ?? flags)
        v4AppendU32(&data, UInt32(vertices.count))
        v4AppendU32(&data, UInt32(indices.count))
        v4AppendU32(&data, UInt32(materials.count))
        v4AppendU32(&data, UInt32(textures.count))
        v4AppendU32(&data, UInt32(submeshes.count))
        for vertex in vertices {
            for value in [
                vertex.position.0, vertex.position.1, vertex.position.2,
                vertex.normal.0, vertex.normal.1, vertex.normal.2,
                vertex.uv.0, vertex.uv.1,
            ] {
                v4AppendF32(&data, value)
            }
            data.append(contentsOf: [
                vertex.color.0, vertex.color.1, vertex.color.2, vertex.color.3,
                vertex.style.0, vertex.style.1, vertex.style.2, vertex.style.3,
            ])
        }
        for index in indices { v4AppendU32(&data, index) }
        for submesh in submeshes {
            v4AppendU32(&data, submesh.offset)
            v4AppendU32(&data, submesh.count)
            v4AppendU32(&data, submesh.material)
        }
        let writeScroll = (flagsOverride ?? flags) & 2 != 0
        for material in materials {
            v4AppendU16(&data, material.flags)
            data.append(material.kind)
            data.append(material.reserved)
            for value in [
                material.color.0, material.color.1,
                material.color.2, material.color.3,
            ] {
                v4AppendF32(&data, value)
            }
            v4AppendU32(&data, UInt32(bitPattern: material.textureIndex))
            if writeScroll {
                let scroll = material.scroll ?? (0, 0)
                v4AppendF32(&data, scroll.0)
                v4AppendF32(&data, scroll.1)
            }
            if material.kind == 0xFF {
                let identifier = Array((material.programID ?? "").utf8)
                v4AppendU16(&data, UInt16(identifier.count))
                data.append(contentsOf: identifier)
                v4AppendU32(
                    &data,
                    material.payloadLengthOverride ?? UInt32(material.payload.count)
                )
                data.append(contentsOf: material.payload)
            }
        }
        for texture in textures {
            let bytes = Array(texture.path.utf8)
            v4AppendU16(&data, UInt16(bytes.count))
            data.append(contentsOf: bytes)
            v4AppendU16(&data, texture.wrapFlags)
        }
        data.append(contentsOf: trailing)
        return data
    }
}

final class MeshLayerV4FormatTests: XCTestCase {
    func testDecodesV4CustomMaterialPayload() throws {
        var fixture = MeshV4Fixture()
        fixture.materials = [
            .init(
                flags: 0x1 | 0x2 | 0x4,
                kind: 0xFF,
                color: (1.5, 0.5, 0.25, 0.75),
                textureIndex: -1,
                programID: "app.optical_art",
                payload: [0x00, 0x01, 0xFE, 0xFF, 0x7F, 0x80]
            ),
        ]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        XCTAssertEqual(layer.version, 4)
        XCTAssertEqual(layer.versionDescription, "GMSL v4")
        XCTAssertEqual(GaussianSplatMeshLayer.formatVersion, 4)
        XCTAssertEqual(GaussianSplatMeshLayer.supportedVersions, [1, 2, 3, 4])
        let material = try XCTUnwrap(layer.materials.first)
        XCTAssertEqual(material.kind, .custom)
        XCTAssertEqual(material.kind?.rawValue, 0xFF)
        XCTAssertEqual(material.programID, "app.optical_art")
        XCTAssertEqual(material.payload, Data([0x00, 0x01, 0xFE, 0xFF, 0x7F, 0x80]))
        XCTAssertEqual(material.flags, [.unlit, .emissive, .additive])
        XCTAssertNil(material.textureIndex)
        XCTAssertNil(material.style)
        XCTAssertEqual(material.color, SIMD4<Float>(1.5, 0.5, 0.25, 0.75))
    }

    func testDecodesV4BuiltInKindWithScrollAndTexture() throws {
        var fixture = MeshV4Fixture()
        fixture.textures = [.init(path: "env/art.png", wrapFlags: 0x5)]
        fixture.materials = [
            .init(
                flags: 0x1,
                kind: 0,
                color: (0.5, 0.6, 0.7, 1),
                textureIndex: 0,
                scroll: (0.25, -0.5),
                programID: nil,
                payload: []
            ),
        ]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        let material = try XCTUnwrap(layer.materials.first)
        XCTAssertEqual(material.kind, .unlit)
        XCTAssertNil(material.programID)
        XCTAssertNil(material.payload)
        XCTAssertEqual(material.textureIndex, 0)
        XCTAssertEqual(material.uvScrollVelocity, SIMD2<Float>(0.25, -0.5))
    }

    func testV3RejectsCustomKind() {
        var fixture = MeshV4Fixture()
        fixture.version = 3
        XCTAssertThrowsError(try GaussianSplatMeshLayer.load(data: fixture.encoded())) { error in
            guard case GaussianSplatMeshLayerError.invalidData(let detail) = error else {
                return XCTFail("unexpected error \(error)")
            }
            XCTAssertTrue(detail.contains("custom kind requires GMSL v4"))
        }
    }

    func testV4RejectsInvalidCustomIdentifiersAndPayloads() {
        func assertInvalid(
            _ mutate: (inout MeshV4Fixture) -> Void,
            file: StaticString = #filePath,
            line: UInt = #line
        ) {
            var fixture = MeshV4Fixture()
            mutate(&fixture)
            XCTAssertThrowsError(
                try GaussianSplatMeshLayer.load(data: fixture.encoded()),
                file: file,
                line: line
            )
        }
        assertInvalid { $0.materials[0].programID = "" }
        assertInvalid { $0.materials[0].programID = "bad id" }
        assertInvalid { $0.materials[0].programID = String(repeating: "a", count: 257) }
        assertInvalid { $0.materials[0].payloadLengthOverride = 65_537 }
        assertInvalid { $0.materials[0].payloadLengthOverride = 8 }
        assertInvalid { $0.materials[0].kind = 7 }
        assertInvalid { $0.materials[0].kind = 0xFF; $0.materials[0].reserved = 1 }
        assertInvalid { $0.trailing = [0] }
    }
}
