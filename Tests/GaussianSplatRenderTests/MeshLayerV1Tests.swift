import XCTest
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

private func assertMeshError<T>(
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

private func assertFixtureRejected(
    _ fixture: GMSLFixture,
    file: StaticString = #filePath,
    line: UInt = #line,
    _ check: (GaussianSplatMeshLayerError) -> Void = { _ in }
) {
    assertMeshError(
        try GaussianSplatMeshLayer.load(data: fixture.encoded()),
        file: file, line: line, check
    )
}

final class MeshLayerV1FormatTests: XCTestCase {
    func testFormatConstants() {
        XCTAssertEqual(GaussianSplatMeshLayer.magic, "GMSL")
        XCTAssertEqual(GaussianSplatMeshLayer.formatVersion, 1)
        XCTAssertEqual(GaussianSplatMeshLayer.supportedVersions, [1])
        XCTAssertEqual(GaussianSplatMeshLayer.fileExtension, "gmsl")
        XCTAssertEqual(GaussianSplatMeshMaterialFlags.unlit.rawValue, 1 << 0)
        XCTAssertEqual(GaussianSplatMeshMaterialFlags.emissive.rawValue, 1 << 1)
        XCTAssertEqual(GaussianSplatMeshMaterialFlags.additive.rawValue, 1 << 2)
        XCTAssertEqual(GaussianSplatMeshMaterialFlags.alpha.rawValue, 1 << 3)
        XCTAssertEqual(GaussianSplatMeshTextureWrap.clampToEdge.rawValue, 0)
        XCTAssertEqual(GaussianSplatMeshTextureWrap.repeat.rawValue, 1)
        XCTAssertEqual(GaussianSplatMeshTextureWrap.mirroredRepeat.rawValue, 2)
        XCTAssertEqual(GaussianSplatMeshBlendMode.opaque.rawValue, 0)
        XCTAssertEqual(GaussianSplatMeshBlendMode.alpha.rawValue, 1)
        XCTAssertEqual(GaussianSplatMeshBlendMode.additive.rawValue, 2)
        XCTAssertEqual(GaussianSplatMeshCullMode.none.rawValue, 0)
        XCTAssertEqual(GaussianSplatMeshCullMode.back.rawValue, 1)
        XCTAssertEqual(GaussianSplatMeshCullMode.front.rawValue, 2)
        XCTAssertEqual(GaussianSplatMeshDepthMode.stageOrder.rawValue, 0)
        XCTAssertEqual(GaussianSplatMeshDepthMode.testNoWrite.rawValue, 1)
        XCTAssertEqual(GaussianSplatMeshDepthMode.testWrite.rawValue, 2)
        XCTAssertEqual(GaussianSplatMeshBuiltInProgramID.unlit, "gaussian.unlit")
        XCTAssertEqual(GaussianSplatMeshBuiltInProgramID.stylized, "gaussian.stylized")
        XCTAssertEqual(GaussianSplatMeshBuiltInProgramID.water, "gaussian.water")
        XCTAssertEqual(GaussianSplatMeshBuiltInProgramID.lawn, "gaussian.lawn")
        XCTAssertEqual(GaussianSplatMeshBuiltInProgramID.grassGround, "gaussian.grass_ground")
        XCTAssertEqual(GaussianSplatMeshBuiltInProgramID.grassBlades, "gaussian.grass_blades")
        XCTAssertEqual(GaussianSplatMeshBuiltInProgramID.waterSurface, "gaussian.water_surface")
    }

    func testDecodesStandardLayerWithEveryBuiltInProgram() throws {
        var fixture = GMSLFixture()
        fixture.vertices = [
            .init(position: (-1, 0, 2), normal: (0, 1, 0), uv: (0, 0),
                  color: (255, 128, 64, 200), style: (0, 128, 255, 64)),
            .init(position: (3, 2, -4), normal: (0, 0, 1), uv: (1, 0),
                  color: (255, 255, 255, 255), style: (255, 0, 128, 192)),
            .init(position: (0.5, -1.5, 0.25), normal: (1, 0, 0), uv: (0.25, 0.75),
                  color: (40, 80, 120, 255), style: (128, 128, 128, 128)),
        ]
        fixture.indices = Array(repeating: [UInt32(0), 1, 2], count: 7).flatMap { $0 }
        fixture.submeshes = (0..<7).map { index in
            .init(indexOffset: UInt32(index * 3), indexCount: 3, materialIndex: UInt32(index))
        }
        fixture.textures = [
            .init(path: "env/atlas.png", wrapFlags: 0x1),
            .init(path: "env/noise.png", wrapFlags: 0x5),
        ]
        fixture.materials = [
            .init(flags: 0, blend: 1, cull: 1, depth: 2,
                  color: (2.5, 1.25, 0.5, 0.75), scroll: (0.25, -0.5),
                  programID: "gaussian.unlit", textureIndices: [0, 1]),
            .init(flags: 0x1, color: (1, 1, 1, 1), scroll: (0.01, -0.02),
                  programID: "gaussian.stylized", payload: gmslStylePayload(),
                  textureIndices: [1]),
            .init(flags: 0x1, color: (1, 1, 1, 1),
                  programID: "gaussian.water", payload: gmslWaterPayload()),
            .init(flags: 0x1, color: (1, 1, 1, 1),
                  programID: "gaussian.water_surface",
                  payload: gmslWaterSurfacePayload(), textureIndices: [1]),
            .init(flags: 0x1, color: (1, 1, 1, 1), scroll: (0.03, 0.04),
                  programID: "gaussian.lawn", payload: gmslLawnPayload(),
                  textureIndices: [0]),
            .init(flags: 0x1, color: (1, 1, 1, 1),
                  programID: "gaussian.grass_ground",
                  payload: gmslGrassGroundPayload(), textureIndices: [0]),
            .init(flags: 0x1, color: (0.9, 0.95, 1.0, 1),
                  programID: "gaussian.grass_blades"),
        ]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())

        XCTAssertEqual(layer.version, 1)
        XCTAssertEqual(layer.vertexLayout, .standard)
        XCTAssertEqual(layer.vertexStride, 40)
        XCTAssertNil(layer.rawVertexData)
        XCTAssertEqual(layer.vertices.count, 3)
        XCTAssertEqual(layer.vertices[0].position, SIMD3(-1, 0, 2))
        XCTAssertEqual(layer.vertices[0].normal, SIMD3(0, 1, 0))
        XCTAssertEqual(layer.vertices[0].uv, SIMD2(0, 0))
        XCTAssertEqual(layer.vertices[0].color?[0] ?? -1, 1.0, accuracy: 1e-5)
        XCTAssertEqual(layer.vertices[0].color?[1] ?? -1, 128.0 / 255.0, accuracy: 1e-5)
        XCTAssertEqual(layer.vertices[0].style?[3] ?? -1, 64.0 / 255.0, accuracy: 1e-5)
        XCTAssertEqual(layer.bounds.min, SIMD3(-1, -1.5, -4))
        XCTAssertEqual(layer.bounds.max, SIMD3(3, 2, 2))
        XCTAssertEqual(layer.textures.map(\.path), ["env/atlas.png", "env/noise.png"])
        XCTAssertEqual(layer.textures[1].wrapU, .repeat)
        XCTAssertEqual(layer.textures[1].wrapV, .repeat)

        let unlit = layer.materials[0]
        XCTAssertEqual(unlit.programID, "gaussian.unlit")
        XCTAssertEqual(unlit.kind, .unlit)
        XCTAssertEqual(unlit.blendMode, .alpha)
        XCTAssertEqual(unlit.cullMode, .back)
        XCTAssertEqual(unlit.depthMode, .testWrite)
        XCTAssertEqual(unlit.color, SIMD4(2.5, 1.25, 0.5, 0.75))
        XCTAssertEqual(unlit.uvScrollVelocity, SIMD2(0.25, -0.5))
        XCTAssertEqual(unlit.textureIndices, [0, 1])
        XCTAssertEqual(unlit.textureIndex, 0)
        XCTAssertEqual(unlit.payload, Data())
        XCTAssertEqual(unlit.flags, [.unlit, .alpha])

        let stylized = layer.materials[1]
        XCTAssertEqual(stylized.kind, .stylized)
        XCTAssertEqual(stylized.payload.count, 112)
        XCTAssertNotNil(stylized.style)
        XCTAssertEqual(stylized.style?.celThresholds, SIMD2(0.35, 0.65))
        XCTAssertEqual(stylized.style?.usesWind, true)
        XCTAssertEqual(stylized.textureIndices, [1])

        XCTAssertEqual(layer.materials[2].kind, .water)
        XCTAssertNotNil(layer.materials[2].water)
        XCTAssertEqual(layer.materials[2].textureIndices, [])

        XCTAssertEqual(layer.materials[3].kind, .waterSurface)
        XCTAssertNotNil(layer.materials[3].waterSurface)
        XCTAssertEqual(layer.materials[3].payload.count, 880)

        XCTAssertEqual(layer.materials[4].kind, .lawn)
        XCTAssertNotNil(layer.materials[4].lawn)
        XCTAssertEqual(layer.materials[4].payload.count, 76)

        XCTAssertEqual(layer.materials[5].kind, .grassGround)
        XCTAssertNotNil(layer.materials[5].grassGround)
        XCTAssertEqual(layer.materials[5].payload.count, 16)

        XCTAssertEqual(layer.materials[6].kind, .grassBlades)
        XCTAssertEqual(layer.materials[6].payload.count, 0)
        XCTAssertTrue(layer.hasVertexColors)
        XCTAssertTrue(layer.hasVertexNormals)
        XCTAssertTrue(layer.hasStylizedMaterials)
        XCTAssertEqual(layer.versionDescription, "GMSL v1")
    }

    func testDecodesCustomRawVertexLayout() throws {
        let raw = (0..<(16 * 3)).map { UInt8($0 & 0xFF) }
        var fixture = gmslCustomFixture(stride: 16, rawVertexData: raw)
        fixture.materials[0].blend = 2
        fixture.materials[0].cull = 2
        fixture.materials[0].depth = 1
        fixture.materials[0].color = (0.5, 0.25, 0.75, 1)
        fixture.materials[0].scroll = (0.1, 0.2)
        fixture.materials[0].textureIndices = [0, 1]
        fixture.textures = [
            .init(path: "env/a.png", wrapFlags: 0),
            .init(path: "env/b.png", wrapFlags: 1),
        ]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        XCTAssertEqual(layer.vertexLayout, .custom(stride: 16))
        XCTAssertEqual(layer.vertexStride, 16)
        XCTAssertEqual(layer.rawVertexData, Data(raw))
        XCTAssertTrue(layer.vertices.isEmpty)
        XCTAssertEqual(layer.bounds.min, .zero)
        XCTAssertEqual(layer.bounds.max, .zero)
        let material = layer.materials[0]
        XCTAssertNil(material.kind)
        XCTAssertNil(material.style)
        XCTAssertEqual(material.programID, "app.optical_art")
        XCTAssertEqual(material.payload, Data([0xDE, 0xAD, 0xBE, 0xEF]))
        XCTAssertEqual(material.blendMode, .additive)
        XCTAssertEqual(material.cullMode, .front)
        XCTAssertEqual(material.depthMode, .testNoWrite)
        XCTAssertEqual(material.color, SIMD4(0.5, 0.25, 0.75, 1))
        XCTAssertEqual(material.uvScrollVelocity, SIMD2(0.1, 0.2))
        XCTAssertEqual(material.textureIndices, [0, 1])
    }

    func testRejectsHistoricalVersionsAndUnknownCustomProgramIsDecoded() throws {
        for version: UInt16 in [0, 2, 3, 4, 5] {
            var fixture = gmslMinimalFixture()
            fixture.version = version
            assertFixtureRejected(fixture) { error in
                XCTAssertEqual(error, .unsupportedVersion(version))
            }
        }
        var fixture = gmslMinimalFixture(materials: [
            .init(flags: 0x1, programID: "visionsplatar.foliage",
                  payload: [1, 2, 3, 4, 5]),
        ])
        fixture.materials[0].blend = 1
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        let material = layer.materials[0]
        XCTAssertNil(material.kind)
        XCTAssertEqual(material.programID, "visionsplatar.foliage")
        XCTAssertEqual(material.payload.count, 5)
        XCTAssertEqual(material.flags, [.unlit, .emissive, .alpha])
    }

    func testHeaderAndContainerValidation() {
        var badMagic = gmslMinimalFixture()
        badMagic.magic = Array("NOPE".utf8)
        assertFixtureRejected(badMagic) { error in
            guard case .invalidMagic = error else { return XCTFail("\(error)") }
        }

        var headerFlags = gmslMinimalFixture()
        headerFlags.headerFlags = 1
        assertFixtureRejected(headerFlags) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var reservedHeader = gmslMinimalFixture()
        reservedHeader.reservedHeader = 1
        assertFixtureRejected(reservedHeader) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var layout = gmslMinimalFixture()
        layout.vertexLayout = 2
        assertFixtureRejected(layout) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var standardStride = gmslMinimalFixture()
        standardStride.vertexStride = 44
        assertFixtureRejected(standardStride) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var zeroStride = gmslCustomFixture()
        zeroStride.vertexStride = 0
        assertFixtureRejected(zeroStride) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var largeStride = gmslCustomFixture()
        largeStride.vertexStride = 4097
        assertFixtureRejected(largeStride) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var zeroVertices = gmslMinimalFixture()
        zeroVertices.vertices = []
        assertFixtureRejected(zeroVertices) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var badIndexCount = gmslMinimalFixture()
        badIndexCount.indices = [0, 1]
        badIndexCount.submeshes = [.init(indexOffset: 0, indexCount: 2, materialIndex: 0)]
        assertFixtureRejected(badIndexCount) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var zeroMaterials = gmslMinimalFixture()
        zeroMaterials.materials = []
        assertFixtureRejected(zeroMaterials) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var zeroSubmeshes = gmslMinimalFixture()
        zeroSubmeshes.submeshes = []
        assertFixtureRejected(zeroSubmeshes) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }
    }

    func testTruncatedAtEveryPrefixAndTrailingBytesRejected() throws {
        let data = gmslMinimalFixture().encoded()
        for length in 0..<data.count {
            let prefix = data.prefix(length)
            XCTAssertThrowsError(
                try GaussianSplatMeshLayer.load(data: Data(prefix)),
                "prefix \(length) unexpectedly decoded"
            )
        }
        var trailing = gmslMinimalFixture()
        trailing.trailing = [0]
        assertFixtureRejected(trailing) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }
    }

    func testVertexAndIndexValidation() {
        var nonFinitePosition = gmslMinimalFixture()
        nonFinitePosition.vertices[0].position = (.nan, 0, 0)
        assertFixtureRejected(nonFinitePosition)

        var nonFiniteNormal = gmslMinimalFixture()
        nonFiniteNormal.vertices[0].normal = (.infinity, 0, 0)
        assertFixtureRejected(nonFiniteNormal)

        var zeroNormal = gmslMinimalFixture()
        zeroNormal.vertices[0].normal = (0, 0, 0)
        assertFixtureRejected(zeroNormal)

        var nonFiniteUV = gmslMinimalFixture()
        nonFiniteUV.vertices[0].uv = (.nan, 0)
        assertFixtureRejected(nonFiniteUV)

        var badIndex = gmslMinimalFixture()
        badIndex.indices = [0, 1, 3]
        assertFixtureRejected(badIndex) { error in
            guard case .invalidIndex = error else { return XCTFail("\(error)") }
        }
    }

    func testSubmeshValidation() {
        var gap = gmslMinimalFixture()
        gap.indices = [0, 1, 2, 0, 1, 2]
        gap.submeshes = [.init(indexOffset: 3, indexCount: 3, materialIndex: 0)]
        assertFixtureRejected(gap) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var empty = gmslMinimalFixture()
        empty.submeshes = [.init(indexOffset: 0, indexCount: 0, materialIndex: 0)]
        assertFixtureRejected(empty) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var unaligned = gmslMinimalFixture()
        unaligned.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 0)]
        unaligned.indices = [0, 1, 2, 0]
        unaligned.submeshes.append(.init(indexOffset: 3, indexCount: 1, materialIndex: 0))
        assertFixtureRejected(unaligned) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var overflow = gmslMinimalFixture()
        overflow.submeshes = [.init(indexOffset: 0, indexCount: 6, materialIndex: 0)]
        assertFixtureRejected(overflow) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var incomplete = gmslMinimalFixture()
        incomplete.indices = [0, 1, 2, 0, 1, 2]
        assertFixtureRejected(incomplete) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var missingMaterial = gmslMinimalFixture()
        missingMaterial.submeshes = [.init(indexOffset: 0, indexCount: 3, materialIndex: 1)]
        assertFixtureRejected(missingMaterial) { error in
            guard case .invalidReference = error else { return XCTFail("\(error)") }
        }
    }

    func testGenericMaterialRecordValidation() {
        var flags = gmslMinimalFixture()
        flags.materials[0].flags = 0x2
        assertFixtureRejected(flags)

        var blend = gmslMinimalFixture()
        blend.materials[0].blend = 3
        assertFixtureRejected(blend)

        var cull = gmslMinimalFixture()
        cull.materials[0].cull = 3
        assertFixtureRejected(cull)

        var depth = gmslMinimalFixture()
        depth.materials[0].depth = 3
        assertFixtureRejected(depth)

        var reserved = gmslMinimalFixture()
        reserved.materials[0].reserved = 1
        assertFixtureRejected(reserved)

        var nanColor = gmslMinimalFixture()
        nanColor.materials[0].color = (.nan, 1, 1, 1)
        assertFixtureRejected(nanColor)

        var negativeColor = gmslMinimalFixture()
        negativeColor.materials[0].color = (-0.1, 1, 1, 1)
        assertFixtureRejected(negativeColor)

        var badAlpha = gmslMinimalFixture()
        badAlpha.materials[0].color = (1, 1, 1, 1.5)
        assertFixtureRejected(badAlpha)

        var nanScroll = gmslMinimalFixture()
        nanScroll.materials[0].scroll = (.nan, 0)
        assertFixtureRejected(nanScroll)

        var emptyProgram = gmslMinimalFixture()
        emptyProgram.materials[0].programID = ""
        assertFixtureRejected(emptyProgram)

        var badProgram = gmslMinimalFixture()
        badProgram.materials[0].programID = "app bad"
        assertFixtureRejected(badProgram)

        var longProgram = gmslMinimalFixture()
        longProgram.materials[0].programID = String(repeating: "a", count: 257)
        assertFixtureRejected(longProgram)

        var longPayload = gmslMinimalFixture()
        longPayload.materials[0].programID = "app.x"
        longPayload.materials[0].payload = Array(repeating: 0, count: 65_537)
        assertFixtureRejected(longPayload)

        var badBindingCount = gmslMinimalFixture()
        badBindingCount.materials[0].textureBindingCountOverride = 17
        assertFixtureRejected(badBindingCount)

        var negativeBinding = gmslMinimalFixture()
        negativeBinding.materials[0].textureIndices = [-1]
        assertFixtureRejected(negativeBinding) { error in
            guard case .invalidReference = error else { return XCTFail("\(error)") }
        }

        var outOfRangeBinding = gmslMinimalFixture()
        outOfRangeBinding.materials[0].textureIndices = [0]
        assertFixtureRejected(outOfRangeBinding) { error in
            guard case .invalidReference = error else { return XCTFail("\(error)") }
        }
    }

    func testBuiltInPayloadSizeTextureAndBlendConstraints() {
        let builtinCases: [(String, [UInt8], Bool)] = [
            ("gaussian.unlit", [1], false),
            ("gaussian.stylized", Array(repeating: 0, count: 111), false),
            ("gaussian.water", Array(repeating: 0, count: 319), false),
            ("gaussian.water_surface", Array(repeating: 0, count: 879), true),
            ("gaussian.lawn", Array(repeating: 0, count: 75), true),
            ("gaussian.grass_ground", Array(repeating: 0, count: 15), true),
            ("gaussian.grass_blades", [1], false),
        ]
        for (programID, payload, needsTexture) in builtinCases {
            var fixture = gmslMinimalFixture(
                materials: [.init(programID: programID, payload: payload)],
                textures: needsTexture ? [.init(path: "env/tex.png")] : []
            )
            if needsTexture {
                fixture.materials[0].textureIndices = [0]
            }
            assertFixtureRejected(fixture)
        }

        // Built-ins that must be opaque.
        for (programID, payload) in [
            ("gaussian.water", gmslWaterPayload()),
            ("gaussian.water_surface", gmslWaterSurfacePayload()),
            ("gaussian.lawn", gmslLawnPayload()),
            ("gaussian.grass_ground", gmslGrassGroundPayload()),
            ("gaussian.grass_blades", [UInt8]()),
        ] {
            var fixture = gmslMinimalFixture(
                materials: [.init(blend: 1, programID: programID, payload: payload)],
                textures: [.init(path: "env/tex.png")]
            )
            switch programID {
            case "gaussian.water", "gaussian.grass_blades":
                fixture.materials[0].textureIndices = []
            default:
                fixture.materials[0].textureIndices = [0]
            }
            assertFixtureRejected(fixture)
        }

        var texturedBlades = gmslMinimalFixture(
            materials: [.init(programID: "gaussian.grass_blades")],
            textures: [.init(path: "env/tex.png")]
        )
        texturedBlades.materials[0].textureIndices = [0]
        assertFixtureRejected(texturedBlades)

        for programID in ["gaussian.lawn", "gaussian.grass_ground", "gaussian.water_surface"] {
            let payload: [UInt8]
            switch programID {
            case "gaussian.lawn": payload = gmslLawnPayload()
            case "gaussian.grass_ground": payload = gmslGrassGroundPayload()
            default: payload = gmslWaterSurfacePayload()
            }
            let fixture = gmslMinimalFixture(
                materials: [.init(programID: programID, payload: payload)],
                textures: []
            )
            assertFixtureRejected(fixture) { error in
                guard case .invalidReference = error else { return XCTFail("\(error)") }
            }
        }

        var badStyle = gmslMinimalFixture(
            materials: [.init(programID: "gaussian.stylized", payload: gmslStylePayload())]
        )
        // Alpha-test style flag combined with alpha blending is rejected.
        var style = GMSLStyle()
        style.flags = 0x0F
        badStyle.materials[0].payload = gmslStylePayload(style)
        badStyle.materials[0].blend = 1
        assertFixtureRejected(badStyle)

        var badThresholds = gmslMinimalFixture(
            materials: [.init(programID: "gaussian.stylized", payload: gmslStylePayload())]
        )
        var invalidStyle = GMSLStyle()
        invalidStyle.thresholdLow = 0.9
        invalidStyle.thresholdHigh = 0.2
        badThresholds.materials[0].payload = gmslStylePayload(invalidStyle)
        assertFixtureRejected(badThresholds)
    }

    func testTexturePathValidation() {
        func fixture(path: String, wraps: UInt16 = 0) -> GMSLFixture {
            var f = gmslMinimalFixture(
                materials: [.init(programID: "gaussian.unlit")],
                textures: [.init(path: path, wrapFlags: wraps)]
            )
            f.materials[0].textureIndices = [0]
            return f
        }
        for bad in ["", "a\\\\b.png", "/abs.png", "../x.png", "a/./b.png", "a//b.png", "a/"] {
            assertFixtureRejected(fixture(path: bad)) { error in
                guard case .invalidReference = error else { return XCTFail("\(bad): \(error)") }
            }
        }
        var badUTF8 = fixture(path: "ok.png")
        badUTF8.rawTexturePathOverride = (length: 2, bytes: [0xFF, 0xFE], wraps: [0])
        assertFixtureRejected(badUTF8) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }

        var invalidWrap = fixture(path: "ok.png")
        invalidWrap.rawTexturePathOverride = (length: 6, bytes: Array("ok.png".utf8), wraps: [0x3])
        assertFixtureRejected(invalidWrap) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }
        var reservedWrap = fixture(path: "ok.png")
        reservedWrap.rawTexturePathOverride = (length: 6, bytes: Array("ok.png".utf8), wraps: [0x10])
        assertFixtureRejected(reservedWrap) { error in
            guard case .invalidData = error else { return XCTFail("\(error)") }
        }
        var emptyPath = fixture(path: "ok.png")
        emptyPath.rawTexturePathOverride = (length: 0, bytes: [], wraps: [0])
        assertFixtureRejected(emptyPath) { error in
            guard case .invalidReference = error else { return XCTFail("\(error)") }
        }
    }
}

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

        var fixture = gmslMinimalFixture(
            materials: [.init(programID: "gaussian.unlit", textureIndices: [0])],
            textures: [.init(path: "env/tex/albedo.png", wrapFlags: 0x1)]
        )
        fixture.materials[0].textureIndices = [0]
        let assetURL = root.appendingPathComponent("layer.gmsl")
        try fixture.encoded().write(to: assetURL)

        XCTAssertNoThrow(try GaussianSplatMeshLayer.load(from: assetURL))

        assertMeshError(
            try GaussianSplatMeshLayer.load(from: assetURL, textureBaseURL: root)
        ) { error in
            guard case .missingTexture(let path) = error else {
                return XCTFail("Expected missingTexture, got \(error)")
            }
            XCTAssertEqual(path, "env/tex/albedo.png")
        }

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
        var fixture = gmslMinimalFixture(
            materials: [.init(programID: "gaussian.unlit", textureIndices: [0])],
            textures: [.init(path: "env/tex/albedo.png")]
        )
        fixture.materials[0].textureIndices = [0]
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
        let fixture = gmslMinimalFixture(
            materials: [.init(programID: "gaussian.unlit", textureIndices: [0])],
            textures: [.init(path: "textures/a.png")]
        )
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        assertMeshError(try layer.validateTexturesExist(relativeTo: root)) { error in
            guard case .missingTexture = error else {
                return XCTFail("Expected missingTexture, got \(error)")
            }
        }
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("textures/a.png"),
            withIntermediateDirectories: true
        )
        assertMeshError(try layer.validateTexturesExist(relativeTo: root)) { error in
            guard case .missingTexture = error else {
                return XCTFail("Expected missingTexture, got \(error)")
            }
        }
    }

    func testLoadFromMissingURLReportsFileReadFailure() {
        let url = FileManager.default.temporaryDirectory
            .appendingPathComponent("does-not-exist-\(UUID().uuidString).gmsl")
        assertMeshError(try GaussianSplatMeshLayer.load(from: url)) { error in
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
        assertMeshError(try GaussianSplatMeshLayer.load(from: url)) { error in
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
        let fixture = gmslMinimalFixture(
            materials: [.init(programID: "gaussian.unlit", textureIndices: [0])],
            textures: [.init(path: "textures/secret.png")]
        )
        let assetURL = root.appendingPathComponent("layer.gmsl")
        try fixture.encoded().write(to: assetURL)
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        assertMeshError(try layer.validateTexturesExist(relativeTo: root)) { error in
            guard case .textureEscapesBaseURL(let path) = error else {
                return XCTFail("Expected textureEscapesBaseURL, got \(error)")
            }
            XCTAssertEqual(path, "textures/secret.png")
        }
        XCTAssertNil(layer.textureURL(for: 0, relativeTo: root))
        assertMeshError(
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
        assertMeshError(try GaussianSplatMeshLayer.load(from: url)) { error in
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
        let fixture = gmslMinimalFixture(
            materials: [.init(programID: "gaussian.unlit", textureIndices: [0])],
            textures: [.init(path: "env/albedo.png")]
        )
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        XCTAssertNoThrow(try layer.validateTexturesExist(relativeTo: root))
        XCTAssertEqual(
            layer.textureURL(for: 0, relativeTo: root)?.lastPathComponent,
            "albedo.png"
        )
    }
}
