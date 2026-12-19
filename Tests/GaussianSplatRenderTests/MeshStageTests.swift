import XCTest
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

// MARK: - Minimal independent GMSL fixtures

private func stageAppendU16(_ data: inout Data, _ value: UInt16) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
}

private func stageAppendU32(_ data: inout Data, _ value: UInt32) {
    data.append(UInt8(value & 0xFF))
    data.append(UInt8((value >> 8) & 0xFF))
    data.append(UInt8((value >> 16) & 0xFF))
    data.append(UInt8((value >> 24) & 0xFF))
}

private func stageAppendF32(_ data: inout Data, _ value: Float) {
    stageAppendU32(&data, value.bitPattern)
}

private func makeStageMeshLayer(
    texturePath: String? = nil,
    materialFlags: UInt16 = 0,
    materialColor: (Float, Float, Float, Float) = (1, 1, 1, 1)
) -> GaussianSplatMeshLayer {
    var data = Data()
    data.append(contentsOf: Array("GMSL".utf8))
    stageAppendU16(&data, 1)
    stageAppendU16(&data, 0)
    stageAppendU32(&data, 3)
    stageAppendU32(&data, 3)
    stageAppendU32(&data, 1)
    stageAppendU32(&data, texturePath == nil ? 0 : 1)
    stageAppendU32(&data, 1)

    let vertices: [(Float, Float, Float, Float, Float)] = [
        (0, 0, 0, 0, 0),
        (1, 0, 0, 1, 0),
        (0, 1, 0, 0, 1),
    ]
    for vertex in vertices {
        stageAppendF32(&data, vertex.0)
        stageAppendF32(&data, vertex.1)
        stageAppendF32(&data, vertex.2)
        stageAppendF32(&data, vertex.3)
        stageAppendF32(&data, vertex.4)
    }
    for index: UInt32 in [0, 1, 2] {
        stageAppendU32(&data, index)
    }
    stageAppendU32(&data, 0)
    stageAppendU32(&data, 3)
    stageAppendU32(&data, 0)

    stageAppendU16(&data, materialFlags)
    stageAppendU16(&data, 0)
    stageAppendF32(&data, materialColor.0)
    stageAppendF32(&data, materialColor.1)
    stageAppendF32(&data, materialColor.2)
    stageAppendF32(&data, materialColor.3)
    stageAppendU32(&data, UInt32(bitPattern: texturePath == nil ? -1 : 0))

    if let texturePath {
        let bytes = Array(texturePath.utf8)
        stageAppendU16(&data, UInt16(bytes.count))
        data.append(contentsOf: bytes)
        stageAppendU16(&data, 0)
    }

    return try! GaussianSplatMeshLayer.load(data: data)
}

private final class StageRecordingLogger: GaussianSplatLogging, @unchecked Sendable {
    struct Entry: Equatable {
        let level: GaussianSplatLogLevel
        let message: String
    }

    private let lock = NSLock()
    private var storage: [Entry] = []

    func log(_ level: GaussianSplatLogLevel, _ message: String) {
        lock.lock()
        storage.append(Entry(level: level, message: message))
        lock.unlock()
    }

    var entries: [Entry] {
        lock.lock()
        defer { lock.unlock() }
        return storage
    }
}

// MARK: - Stage ordering and composition validation

final class MeshStageCompositionTests: XCTestCase {
    private let minimalLayer = makeStageMeshLayer()

    func testSceneStagesHaveFixedBackToFrontDrawOrder() {
        XCTAssertEqual(
            GaussianSplatSceneStage.drawOrder,
            [.backgroundMesh, .subjectSplat, .foregroundMesh, .overlay, .hud]
        )
        XCTAssertEqual(
            GaussianSplatSceneStage.allCases.sorted(),
            GaussianSplatSceneStage.drawOrder
        )
        XCTAssertEqual(
            GaussianSplatSceneStage.allCases.map(\.rawValue),
            [0, 1, 2, 3, 4]
        )
        XCTAssertLessThan(
            GaussianSplatSceneStage.backgroundMesh,
            GaussianSplatSceneStage.subjectSplat
        )
        XCTAssertLessThan(
            GaussianSplatSceneStage.subjectSplat,
            GaussianSplatSceneStage.foregroundMesh
        )
        XCTAssertLessThan(
            GaussianSplatSceneStage.foregroundMesh,
            GaussianSplatSceneStage.overlay
        )
        XCTAssertLessThan(
            GaussianSplatSceneStage.overlay,
            GaussianSplatSceneStage.hud
        )
    }

    func testMeshStagesMapOnlyToBackgroundAndForegroundSceneStages() {
        XCTAssertEqual(GaussianSplatMeshLayerStage.background.sceneStage, .backgroundMesh)
        XCTAssertEqual(GaussianSplatMeshLayerStage.foreground.sceneStage, .foregroundMesh)
        XCTAssertEqual(
            GaussianSplatMeshLayerStage.allCases.map(\.sceneStage),
            [.backgroundMesh, .foregroundMesh]
        )
    }

    func testCompositionResolvesStageOrderAndKeepsRegistrationOrderWithinStage() throws {
        let registrations = [
            GaussianSplatMeshLayerRegistration(
                name: "foreground-a",
                stage: .foreground,
                layer: minimalLayer,
                textureBaseURL: nil,
                transform: matrix_identity_float4x4
            ),
            GaussianSplatMeshLayerRegistration(
                name: "background-a",
                stage: .background,
                layer: minimalLayer,
                textureBaseURL: nil,
                transform: matrix_identity_float4x4
            ),
            GaussianSplatMeshLayerRegistration(
                name: "foreground-b",
                stage: .foreground,
                layer: minimalLayer,
                textureBaseURL: nil,
                transform: matrix_identity_float4x4
            ),
            GaussianSplatMeshLayerRegistration(
                name: "background-b",
                stage: .background,
                layer: minimalLayer,
                textureBaseURL: nil,
                transform: matrix_identity_float4x4
            ),
        ]

        let composition = try GaussianSplatSceneComposition(layers: registrations)
        XCTAssertEqual(
            composition.meshLayers.map(\.name),
            ["background-a", "background-b", "foreground-a", "foreground-b"]
        )
        XCTAssertEqual(
            composition.meshLayers.map(\.stage.sceneStage),
            [.backgroundMesh, .backgroundMesh, .foregroundMesh, .foregroundMesh]
        )
        XCTAssertEqual(
            composition.layers(in: .background).map(\.name),
            ["background-a", "background-b"]
        )
        XCTAssertEqual(
            composition.layers(in: .foreground).map(\.name),
            ["foreground-a", "foreground-b"]
        )
        XCTAssertEqual(GaussianSplatSceneComposition().meshLayers, [])
    }

    func testCompositionRejectsEmptyNamesAndNonFiniteTransforms() {
        var nonFinite = matrix_identity_float4x4
        nonFinite.columns.3.x = .nan
        let cases: [(GaussianSplatMeshLayerRegistration, GaussianSplatSceneCompositionError)] = [
            (
                .init(
                    name: "",
                    stage: .background,
                    layer: minimalLayer,
                    textureBaseURL: nil,
                    transform: matrix_identity_float4x4
                ),
                .emptyName(index: 0)
            ),
            (
                .init(
                    name: "   ",
                    stage: .background,
                    layer: minimalLayer,
                    textureBaseURL: nil,
                    transform: matrix_identity_float4x4
                ),
                .emptyName(index: 0)
            ),
            (
                .init(
                    name: "bad-transform",
                    stage: .background,
                    layer: minimalLayer,
                    textureBaseURL: nil,
                    transform: nonFinite
                ),
                .nonFiniteTransform(name: "bad-transform")
            ),
        ]

        for (registration, expected) in cases {
            XCTAssertThrowsError(
                try GaussianSplatSceneComposition(layers: [registration])
            ) { error in
                XCTAssertEqual(error as? GaussianSplatSceneCompositionError, expected)
                XCTAssertFalse(error.localizedDescription.isEmpty)
            }
        }
    }

    func testCompositionRequiresTextureBaseWhenLayerHasTextures() throws {
        let textured = makeStageMeshLayer(texturePath: "env/nebula.png")
        let missingBase = GaussianSplatMeshLayerRegistration(
            name: "sky",
            stage: .background,
            layer: textured,
            textureBaseURL: nil,
            transform: matrix_identity_float4x4
        )
        XCTAssertThrowsError(
            try GaussianSplatSceneComposition(layers: [missingBase])
        ) { error in
            XCTAssertEqual(
                error as? GaussianSplatSceneCompositionError,
                .missingTextureBaseURL(name: "sky")
            )
        }

        let withBase = GaussianSplatMeshLayerRegistration(
            name: "sky",
            stage: .background,
            layer: textured,
            textureBaseURL: URL(fileURLWithPath: "/tmp/mesh-assets", isDirectory: true),
            transform: matrix_identity_float4x4
        )
        let composition = try GaussianSplatSceneComposition(layers: [withBase])
        XCTAssertEqual(composition.meshLayers.map(\.name), ["sky"])
    }

    func testRegistrationLoadUsesFileNameAsDefaultName() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mesh-stage-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: root,
            withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: root) }

        let layerURL = root.appendingPathComponent("sky-dome.gmsl")
        try minimalMeshData().write(to: layerURL)

        let registration = try GaussianSplatMeshLayerRegistration.load(
            from: layerURL,
            stage: .foreground,
            textureBaseURL: nil
        )
        XCTAssertEqual(registration.name, "sky-dome")
        XCTAssertEqual(registration.stage, .foreground)
        XCTAssertEqual(registration.transform, matrix_identity_float4x4)
        XCTAssertEqual(registration.layer.materials[0].flags, [.unlit, .emissive])
        XCTAssertEqual(registration.layer.materials[0].color, SIMD4(2.5, 1.5, 0.5, 1))
    }

    @MainActor
    func testSessionRegistersOrderedMeshLayersAndLogsSummary() throws {
        let logger = StageRecordingLogger()
        let session = GaussianSplatSession(logging: logger)
        let registrations = [
            GaussianSplatMeshLayerRegistration(
                name: "fg-grass",
                stage: .foreground,
                layer: minimalLayer,
                textureBaseURL: nil,
                transform: matrix_identity_float4x4
            ),
            GaussianSplatMeshLayerRegistration(
                name: "bg-sky",
                stage: .background,
                layer: minimalLayer,
                textureBaseURL: nil,
                transform: matrix_identity_float4x4
            ),
        ]

        try session.setMeshLayers(registrations)
        XCTAssertEqual(
            session.meshComposition.meshLayers.map(\.name),
            ["bg-sky", "fg-grass"]
        )
        XCTAssertEqual(
            session.meshLayers.map(\.name),
            ["bg-sky", "fg-grass"]
        )
        let infoMessages = logger.entries
            .filter { $0.level == .info }
            .map(\.message)
        XCTAssertTrue(
            infoMessages.contains { $0.contains("mesh") && $0.contains("2") },
            "Expected one concise mesh stage registration summary, got \(infoMessages)"
        )

        let invalid = GaussianSplatMeshLayerRegistration(
            name: "",
            stage: .background,
            layer: minimalLayer,
            textureBaseURL: nil,
            transform: matrix_identity_float4x4
        )
        XCTAssertThrowsError(try session.setMeshLayers([invalid]))
        XCTAssertEqual(
            session.meshLayers.map(\.name),
            ["bg-sky", "fg-grass"]
        )
    }
}

// MARK: - Internal GPU layout contract

final class MeshStageGPULayoutTests: XCTestCase {
    func testMeshGPULayoutStridesMatchShader() throws {
        try GaussianMeshGPUFormat.validateLayout()
    }
}

private func minimalMeshData() -> Data {
    // 3 vertices, indices, one unlit+emissive HDR material, no textures.
    var data = Data()
    data.append(contentsOf: Array("GMSL".utf8))
    stageAppendU16(&data, 1)
    stageAppendU16(&data, 0)
    stageAppendU32(&data, 3)
    stageAppendU32(&data, 3)
    stageAppendU32(&data, 1)
    stageAppendU32(&data, 0)
    stageAppendU32(&data, 1)
    let vertices: [(Float, Float, Float, Float, Float)] = [
        (0, 0, 0, 0, 0),
        (1, 0, 0, 1, 0),
        (0, 1, 0, 0, 1),
    ]
    for vertex in vertices {
        stageAppendF32(&data, vertex.0)
        stageAppendF32(&data, vertex.1)
        stageAppendF32(&data, vertex.2)
        stageAppendF32(&data, vertex.3)
        stageAppendF32(&data, vertex.4)
    }
    for index: UInt32 in [0, 1, 2] {
        stageAppendU32(&data, index)
    }
    stageAppendU32(&data, 0)
    stageAppendU32(&data, 3)
    stageAppendU32(&data, 0)
    stageAppendU16(&data, 0x3)
    stageAppendU16(&data, 0)
    stageAppendF32(&data, 2.5)
    stageAppendF32(&data, 1.5)
    stageAppendF32(&data, 0.5)
    stageAppendF32(&data, 1)
    stageAppendU32(&data, UInt32(bitPattern: -1))
    return data
}
