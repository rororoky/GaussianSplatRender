import XCTest
import Metal
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

final class MeshRenderContractTests: XCTestCase {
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

    func testBuiltInUniformLayoutStridesAndOffsets() {
        XCTAssertEqual(GaussianMeshGPUFormat.waterMaterialUniformsStride, 368)
        XCTAssertEqual(GaussianMeshGPUFormat.lawnMaterialUniformsStride, 128)
        XCTAssertEqual(GaussianMeshGPUFormat.grassGroundMaterialUniformsStride, 64)
        XCTAssertEqual(GaussianMeshGPUFormat.grassBladesMaterialUniformsStride, 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.stride, 368)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.stride, 128)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.stride, 64)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.stride, 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.color), 0)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.uvScroll), 16)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.emissivePulse), 32)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.params0), 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: \.foamColor), 352)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.color), 0)
        XCTAssertEqual(MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: \.windParams), 112)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.offset(of: \.bandColor), 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.offset(of: \.emissivePulse), 32)
        XCTAssertNoThrow(try GaussianMeshGPUFormat.validateLayout())
    }

    func testMaterialKindEnumValuesMatchFrozenBuiltInCodes() {
        XCTAssertEqual(GaussianSplatMeshMaterialKind.unlit.rawValue, 0)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.stylized.rawValue, 1)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.water.rawValue, 2)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.lawn.rawValue, 3)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.grassGround.rawValue, 4)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.grassBlades.rawValue, 5)
        XCTAssertEqual(GaussianSplatMeshMaterialKind.waterSurface.rawValue, 6)
    }

    func testShaderFamilyDispatchMapsProgramIDsAndRejectsUnknown() throws {
        let layer = try GaussianSplatMeshLayer.load(data: fullBuiltInFixture().encoded())
        let families = try layer.materials.enumerated().map { index, material in
            try GaussianMeshShaderFamily.resolve(
                material: material,
                materialIndex: index
            )
        }
        XCTAssertEqual(
            families,
            [.unlit, .stylized, .water, .waterSurface, .lawn, .grassGround, .grassBlades]
        )
        XCTAssertThrowsError(try GaussianMeshShaderFamily.resolve(
            material: GaussianSplatMeshMaterial(programID: "app.missing"),
            materialIndex: 0
        ))
    }

    func testMixedLayerResourcesDispatchPerSubmeshFamily() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in this test environment")
        }
        var fixture = GMSLFixture()
        fixture.vertices = [
            .init(position: (0, 0, 0), normal: (0, 1, 0), uv: (0, 0)),
            .init(position: (1, 0, 0), normal: (0, 1, 0), uv: (1, 0)),
            .init(position: (0, 1, 0), normal: (0, 1, 0), uv: (0, 1)),
        ]
        fixture.indices = [0, 1, 2, 0, 1, 2]
        fixture.submeshes = [
            .init(indexOffset: 0, indexCount: 3, materialIndex: 0),
            .init(indexOffset: 3, indexCount: 3, materialIndex: 1),
        ]
        fixture.materials = [
            .init(flags: 0x1, programID: "gaussian.unlit"),
            .init(flags: 0x1, programID: "gaussian.stylized", payload: gmslStylePayload()),
        ]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        let registration = GaussianSplatMeshLayerRegistration(
            name: "mixed_v1",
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
            "meshLayerWaterVertex",
            "meshLayerWaterSurfaceFragment",
            "meshLayerLawnVertex",
            "meshLayerLawnFragment",
            "meshLayerGrassGroundFragment",
            "meshLayerGrassBladesVertex",
            "meshLayerGrassBladesFragment",
        ] {
            XCTAssertNotNil(library.makeFunction(name: name), "missing Metal entry point \(name)")
        }
    }

    func testMaterialProgramRegistryDeclaresShaderEntryPoints() throws {
        let shader = try shaderSource()
        let families: [GaussianMeshShaderFamily] = [
            .unlit, .stylized, .water, .waterSurface,
            .lawn, .grassGround, .grassBlades,
        ]
        for family in families {
            let program = try XCTUnwrap(
                GaussianMeshMaterialProgramRegistry.builtIn.program(for: family)
            )
            XCTAssertTrue(shader.contains(program.vertexFunctionName))
            XCTAssertTrue(shader.contains(program.fragmentFunctionName))
        }
    }

    func testStylizedShaderUsesWorldPositionForWindPhase() throws {
        let shader = try shaderSource()
        XCTAssertTrue(shader.contains("worldPosition"))
        XCTAssertTrue(shader.contains("windParams"))
        XCTAssertTrue(shader.contains("MeshStylizedGPUVertex"))
    }
}

private func fullBuiltInFixture() -> GMSLFixture {
    var fixture = GMSLFixture()
    fixture.vertices = [
        .init(position: (0, 0, 0), normal: (0, 1, 0), uv: (0, 0)),
        .init(position: (1, 0, 0), normal: (0, 1, 0), uv: (1, 0)),
        .init(position: (0, 1, 0), normal: (0, 1, 0), uv: (0, 1)),
    ]
    fixture.indices = Array(repeating: [UInt32(0), 1, 2], count: 7).flatMap { $0 }
    fixture.submeshes = (0..<7).map { index in
        .init(indexOffset: UInt32(index * 3), indexCount: 3, materialIndex: UInt32(index))
    }
    fixture.textures = [.init(path: "env/tex.png", wrapFlags: 1)]
    fixture.materials = [
        .init(flags: 0x1, programID: "gaussian.unlit"),
        .init(flags: 0x1, programID: "gaussian.stylized", payload: gmslStylePayload()),
        .init(flags: 0x1, programID: "gaussian.water", payload: gmslWaterPayload()),
        .init(flags: 0x1, programID: "gaussian.water_surface",
              payload: gmslWaterSurfacePayload(), textureIndices: [0]),
        .init(flags: 0x1, programID: "gaussian.lawn",
              payload: gmslLawnPayload(), textureIndices: [0]),
        .init(flags: 0x1, programID: "gaussian.grass_ground",
              payload: gmslGrassGroundPayload(), textureIndices: [0]),
        .init(flags: 0x1, programID: "gaussian.grass_blades"),
    ]
    return fixture
}
