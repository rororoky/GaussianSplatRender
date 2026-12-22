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

    func testResolveProgramMapsGmslVersionsAndMaterialKinds() throws {
        func family(
            _ version: UInt16,
            _ material: GaussianSplatMeshMaterial
        ) throws -> GaussianMeshShaderFamily {
            try registry.resolveProgram(
                layerVersion: version,
                material: material,
                materialIndex: 0
            ).family
        }

        XCTAssertEqual(
            try family(1, GaussianSplatMeshMaterial(flags: [.unlit])),
            .unlit
        )
        let style = GaussianSplatMeshMaterialStyle(isCelEnabled: true)
        XCTAssertEqual(
            try family(2, GaussianSplatMeshMaterial(style: style)),
            .stylized
        )
        XCTAssertEqual(
            try family(3, GaussianSplatMeshMaterial(kind: .unlit)),
            .unlit
        )
        XCTAssertEqual(
            try family(3, GaussianSplatMeshMaterial(style: style, kind: .stylized)),
            .stylized
        )
        XCTAssertEqual(
            try family(
                3,
                GaussianSplatMeshMaterial(
                    kind: .water,
                    water: GaussianSplatMeshWaterParameters()
                )
            ),
            .water
        )
        XCTAssertEqual(
            try family(
                3,
                GaussianSplatMeshMaterial(
                    textureIndex: 0,
                    kind: .lawn,
                    lawn: GaussianSplatMeshLawnParameters()
                )
            ),
            .lawn
        )
        XCTAssertEqual(
            try family(
                3,
                GaussianSplatMeshMaterial(
                    textureIndex: 0,
                    kind: .grassGround,
                    grassGround: GaussianSplatMeshGrassGroundParameters()
                )
            ),
            .grassGround
        )
        XCTAssertEqual(
            try family(3, GaussianSplatMeshMaterial(kind: .grassBlades)),
            .grassBlades
        )
        XCTAssertEqual(
            try family(
                3,
                GaussianSplatMeshMaterial(
                    textureIndex: 0,
                    kind: .waterSurface,
                    waterSurface: GaussianSplatMeshWaterSurfaceParameters()
                )
            ),
            .waterSurface
        )
    }

    func testResolveProgramRejectsMismatchedPayloadsAndTextures() {
        XCTAssertThrowsError(try registry.resolveProgram(
            layerVersion: 2,
            material: GaussianSplatMeshMaterial(),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            layerVersion: 3,
            material: GaussianSplatMeshMaterial(),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            layerVersion: 3,
            material: GaussianSplatMeshMaterial(
                kind: .stylized,
                water: GaussianSplatMeshWaterParameters()
            ),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            layerVersion: 3,
            material: GaussianSplatMeshMaterial(
                kind: .lawn,
                lawn: GaussianSplatMeshLawnParameters()
            ),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            layerVersion: 3,
            material: GaussianSplatMeshMaterial(
                kind: .waterSurface,
                waterSurface: GaussianSplatMeshWaterSurfaceParameters()
            ),
            materialIndex: 0
        ))
        XCTAssertThrowsError(try registry.resolveProgram(
            layerVersion: 3,
            material: GaussianSplatMeshMaterial(
                textureIndex: 0,
                kind: .grassBlades
            ),
            materialIndex: 0
        ))
    }

    func testLawnProgramOwnsShellInstanceCount() throws {
        let program = try XCTUnwrap(registry.program(for: .lawn))
        var lawn = GaussianSplatMeshLawnParameters()
        lawn.shellCount = 4
        let material = GaussianSplatMeshMaterial(
            textureIndex: 0,
            kind: .lawn,
            lawn: lawn
        )
        XCTAssertEqual(program.instanceCount(for: material), 4)
        XCTAssertEqual(
            program.instanceCount(for: GaussianSplatMeshMaterial(kind: .unlit)),
            1
        )
        XCTAssertEqual(program.vertexLayout, .styled)
    }
}
