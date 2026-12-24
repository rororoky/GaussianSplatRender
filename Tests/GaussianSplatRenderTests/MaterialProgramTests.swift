import XCTest
import simd
@testable import GaussianSplatRender

final class MaterialProgramTests: XCTestCase {
    private let registry = GaussianMeshMaterialProgramRegistry.builtIn

    func testBuiltInRegistryCoversEveryShaderFamily() throws {
        XCTAssertEqual(registry.count, 7)
        let expectations: [(
            family: GaussianMeshShaderFamily,
            layout: GaussianMeshProgramVertexLayout,
            vertex: String,
            fragment: String
        )] = [
            (.unlit, .legacyUnlit, "meshLayerVertex", "meshLayerFragment"),
            (.stylized, .styled, "meshLayerStylizedVertex", "meshLayerStylizedFragment"),
            (.water, .styled, "meshLayerStylizedVertex", "meshLayerWaterFragment"),
            (.waterSurface, .styled, "meshLayerWaterVertex", "meshLayerWaterSurfaceFragment"),
            (.lawn, .styled, "meshLayerLawnVertex", "meshLayerLawnFragment"),
            (.grassGround, .styled, "meshLayerStylizedVertex", "meshLayerGrassGroundFragment"),
            (.grassBlades, .styled, "meshLayerGrassBladesVertex", "meshLayerGrassBladesFragment"),
        ]
        for expected in expectations {
            let program = try XCTUnwrap(registry.program(for: expected.family))
            XCTAssertEqual(program.family, expected.family)
            XCTAssertEqual(program.vertexLayout, expected.layout)
            XCTAssertEqual(program.vertexFunctionName, expected.vertex)
            XCTAssertEqual(program.fragmentFunctionName, expected.fragment)
        }
    }

    private func family(
        _ material: GaussianSplatMeshMaterial
    ) throws -> GaussianMeshShaderFamily {
        try registry.resolveProgram(material: material, materialIndex: 0).family
    }

    func testResolveProgramMapsGenericProgramIDs() throws {
        let style = GaussianSplatMeshMaterialStyle(isCelEnabled: true)
        XCTAssertEqual(try family(GaussianSplatMeshMaterial()), .unlit)
        XCTAssertEqual(try family(GaussianSplatMeshMaterial(
            programID: "gaussian.unlit"
        )), .unlit)
        XCTAssertEqual(try family(GaussianSplatMeshMaterial(
            style: style, programID: "gaussian.stylized"
        )), .stylized)
        XCTAssertEqual(try family(GaussianSplatMeshMaterial(
            water: GaussianSplatMeshWaterParameters(),
            programID: "gaussian.water"
        )), .water)
        XCTAssertEqual(try family(GaussianSplatMeshMaterial(
            textureIndex: 0,
            lawn: GaussianSplatMeshLawnParameters(),
            programID: "gaussian.lawn"
        )), .lawn)
        XCTAssertEqual(try family(GaussianSplatMeshMaterial(
            textureIndex: 0,
            grassGround: GaussianSplatMeshGrassGroundParameters(),
            programID: "gaussian.grass_ground"
        )), .grassGround)
        XCTAssertEqual(try family(GaussianSplatMeshMaterial(
            programID: "gaussian.grass_blades"
        )), .grassBlades)
        XCTAssertEqual(try family(GaussianSplatMeshMaterial(
            textureIndex: 0,
            waterSurface: GaussianSplatMeshWaterSurfaceParameters(),
            programID: "gaussian.water_surface"
        )), .waterSurface)
        // Programmatic materials still derive the built-in program ID from
        // the legacy kind parameter.
        XCTAssertEqual(try family(GaussianSplatMeshMaterial(
            style: style, kind: .stylized
        )), .stylized)
    }

    func testResolveProgramRejectsMismatchedPayloadsAndTextures() {
        XCTAssertThrowsError(try registry.resolveProgram(
            material: GaussianSplatMeshMaterial(programID: "gaussian.stylized"),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            material: GaussianSplatMeshMaterial(
                water: GaussianSplatMeshWaterParameters(),
                programID: "gaussian.stylized"
            ),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            material: GaussianSplatMeshMaterial(
                lawn: GaussianSplatMeshLawnParameters(),
                programID: "gaussian.lawn"
            ),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            material: GaussianSplatMeshMaterial(
                waterSurface: GaussianSplatMeshWaterSurfaceParameters(),
                programID: "gaussian.water_surface"
            ),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            material: GaussianSplatMeshMaterial(
                textureIndex: 0,
                programID: "gaussian.grass_blades"
            ),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            material: GaussianSplatMeshMaterial(
                textureIndex: 0,
                programID: "gaussian.grass_ground"
            ),
            materialIndex: 0
        ))
    }

    func testResolveProgramRejectsUnregisteredProgramID() {
        XCTAssertThrowsError(try registry.resolveProgram(
            material: GaussianSplatMeshMaterial(programID: "visionsplatar.foliage"),
            materialIndex: 3
        )) { error in
            XCTAssertTrue(error.localizedDescription.contains("unregistered material program"))
            XCTAssertTrue(error.localizedDescription.contains("visionsplatar.foliage"))
        }
    }

    func testLawnProgramOwnsShellInstanceCount() throws {
        let program = try XCTUnwrap(registry.program(for: .lawn))
        var lawn = GaussianSplatMeshLawnParameters()
        lawn.shellCount = 4
        let material = GaussianSplatMeshMaterial(
            textureIndex: 0,
            lawn: lawn,
            programID: "gaussian.lawn"
        )
        XCTAssertEqual(program.instanceCount(for: material), 4)
        XCTAssertEqual(
            program.instanceCount(for: GaussianSplatMeshMaterial(programID: "gaussian.unlit")),
            1
        )
        XCTAssertEqual(program.vertexLayout, .styled)
    }
}
