import XCTest
import Metal
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

private final class TestOpticalMaterialProgram: GaussianSplatMeshMaterialProgram {
    enum Failure: Error { case rejected }

    var identifier = "app.optical_art"
    var vertexLayout: GaussianSplatMeshMaterialVertexLayout = .styled
    var vertexFunctionName = "testOpticalVertex"
    var fragmentFunctionName = "testOpticalFragment"
    var materialUniformStride = 16

    var rejectValidation = false
    var prepareCount = 0
    var validateCount = 0
    var encodeCount = 0
    var additionalBindingCount = 0
    var teardownCount = 0
    var lastEnvironment: GaussianSplatMeshMaterialProgramEnvironment?

    func prepare(
        environment: GaussianSplatMeshMaterialProgramEnvironment
    ) throws {
        prepareCount += 1
        lastEnvironment = environment
    }

    func validate(
        payload: Data,
        material: GaussianSplatMeshMaterial
    ) throws {
        validateCount += 1
        if rejectValidation {
            throw Failure.rejected
        }
        guard material.programID == identifier else {
            throw Failure.rejected
        }
    }

    func encodeMaterialUniform(
        payload: Data,
        material: GaussianSplatMeshMaterial,
        frame: GaussianSplatMeshMaterialProgramFrame,
        into buffer: UnsafeMutableRawBufferPointer
    ) {
        encodeCount += 1
        buffer.bindMemory(to: SIMD4<Float>.self)[0] =
            SIMD4<Float>(
                Float(payload.count),
                material.color.x,
                frame.time,
                frame.eye0.viewProjectionModel.columns.0.x
            )
    }

    func encodeAdditionalBindings(
        payload: Data,
        material: GaussianSplatMeshMaterial,
        frame: GaussianSplatMeshMaterialProgramFrame,
        encoder: MTLRenderCommandEncoder
    ) {
        additionalBindingCount += 1
    }

    func teardown() {
        teardownCount += 1
    }
}

final class AppMaterialProgramTests: XCTestCase {
    private let metalSource = """
    #include <metal_stdlib>
    using namespace metal;

    struct TestVertex {
        float3 position;
        float3 normal;
        float2 uv;
        float4 color;
        float4 style;
    };
    struct TestEye {
        float4x4 viewProjectionModel;
        float4x4 worldModel;
        float4 cameraWorld;
        float4 lightDirection;
        float4 timeParams;
    };
    struct TestEyeArray {
        TestEye values[2];
    };
    struct TestOut {
        float4 position [[position]];
        float4 color;
    };

    vertex TestOut testOpticalVertex(
        uint vertexID [[vertex_id]],
        ushort amplificationID [[amplification_id]],
        device const TestVertex *vertices [[buffer(0)]],
        constant TestEyeArray &eyes [[buffer(1)]],
        constant float4 &material [[buffer(2)]]
    ) {
        TestEye eye = eyes.values[min(int(amplificationID), 1)];
        TestVertex v = vertices[vertexID];
        TestOut out;
        out.position = eye.viewProjectionModel * float4(v.position, 1.0);
        out.color = v.color * material;
        return out;
    }

    fragment float4 testOpticalFragment(
        TestOut in [[stage_in]],
        constant float4 &material [[buffer(0)]],
        texture2d<float> baseTexture [[texture(0)]],
        sampler baseSampler [[sampler(0)]]
    ) {
        return baseTexture.sample(baseSampler, in.position.xy * 0.001)
            * in.color * material;
    }
    """

    private func makeDevice() throws -> MTLDevice {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in this test environment")
        }
        return device
    }

    private func makeLibrary(device: MTLDevice) throws -> MTLLibrary {
        try device.makeLibrary(source: metalSource, options: nil)
    }

    private func makeCustomLayer() throws -> GaussianSplatMeshLayer {
        var fixture = MeshV4Fixture()
        fixture.materials = [
            .init(
                flags: 0x1,
                kind: 0xFF,
                color: (0.75, 0.5, 1.0, 1.0),
                textureIndex: -1,
                programID: "app.optical_art",
                payload: [1, 2, 3, 4, 5, 6, 7, 8]
            ),
        ]
        return try GaussianSplatMeshLayer.load(data: fixture.encoded())
    }

    private func makeEnvironment(device: MTLDevice) -> GaussianSplatResourceEnvironment {
        GaussianSplatResourceEnvironment(
            device: device,
            colorFormat: .rgba8Unorm,
            depthFormat: .depth32Float,
            stencilFormat: .invalid,
            sampleCount: 1,
            maxVertexAmplificationCount: 1
        )
    }

    func testAppProgramBuildsPipelinesAndTearsDown() throws {
        let device = try makeDevice()
        let library = try makeLibrary(device: device)
        let program = TestOpticalMaterialProgram()
        let registration = GaussianSplatMeshMaterialProgramRegistration(
            program: program,
            library: library
        )
        let layer = try makeCustomLayer()
        let meshRegistration = GaussianSplatMeshLayerRegistration(
            name: "optical",
            stage: .background,
            layer: layer
        )
        let composition = try GaussianSplatSceneComposition(layers: [meshRegistration])
        var failures: [String] = []
        let resources = GaussianSplatMeshResources.make(
            composition: composition,
            environment: makeEnvironment(device: device),
            logger: .disabled,
            appPrograms: [registration],
            onFailure: { failures.append($0) }
        )

        XCTAssertEqual(failures, [])
        let gpuLayer = try XCTUnwrap(resources?.layers.first)
        let submesh = try XCTUnwrap(gpuLayer.submeshes.first)
        XCTAssertEqual(submesh.family, .custom("app.optical_art"))
        XCTAssertEqual(submesh.material.programID, "app.optical_art")
        XCTAssertEqual(submesh.material.payload, Data([1, 2, 3, 4, 5, 6, 7, 8]))
        XCTAssertEqual(submesh.instanceCount, 1)
        XCTAssertEqual(program.prepareCount, 1)
        XCTAssertEqual(program.validateCount, 1)
        XCTAssertTrue(program.lastEnvironment?.library === library)
        XCTAssertNotNil(submesh.pipeline)

        resources?.teardown()
        XCTAssertEqual(program.teardownCount, 1)
        resources?.teardown()
        XCTAssertEqual(program.teardownCount, 1)
    }

    func testAppProgramEncodesMaterialUniformAndAdditionalBindings() throws {
        let device = try makeDevice()
        let library = try makeLibrary(device: device)
        let program = TestOpticalMaterialProgram()
        let registration = GaussianSplatMeshMaterialProgramRegistration(
            program: program,
            library: library
        )
        let layer = try makeCustomLayer()
        let meshRegistration = GaussianSplatMeshLayerRegistration(
            name: "optical",
            stage: .background,
            layer: layer
        )
        let composition = try GaussianSplatSceneComposition(layers: [meshRegistration])
        let resources = GaussianSplatMeshResources.make(
            composition: composition,
            environment: makeEnvironment(device: device),
            logger: .disabled,
            appPrograms: [registration]
        )
        let submesh = try XCTUnwrap(resources?.layers.first?.submeshes.first)
        let adapter = try XCTUnwrap(
            submesh.program as? GaussianMeshAppMaterialProgramAdapter
        )
        let queue = try XCTUnwrap(device.makeCommandQueue())
        let commandBuffer = try XCTUnwrap(queue.makeCommandBuffer())

        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: 1,
            height: 1,
            mipmapped: false
        )
        colorDescriptor.usage = [.renderTarget]
        colorDescriptor.storageMode = .shared
        let colorTexture = try XCTUnwrap(device.makeTexture(descriptor: colorDescriptor))
        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: 1,
            height: 1,
            mipmapped: false
        )
        depthDescriptor.usage = [.renderTarget]
        depthDescriptor.storageMode = .private
        let depthTexture = try XCTUnwrap(device.makeTexture(descriptor: depthDescriptor))

        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = colorTexture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.depthAttachment.texture = depthTexture
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .dontCare

        let encoder = try XCTUnwrap(
            commandBuffer.makeRenderCommandEncoder(descriptor: pass)
        )
        encoder.setRenderPipelineState(submesh.pipeline)
        encoder.setVertexBuffer(submesh.vertexBuffer, offset: 0, index: 0)
        var uniforms = GaussianMeshLayerFrameUniforms(
            legacy: GaussianMeshUniformsArray(
                eye0: GaussianMeshUniforms(
                    viewProjectionModel: matrix_identity_float4x4,
                    timeParams: SIMD4<Float>(2, 0, 0, 0),
                    sway: SIMD4<Float>(repeating: 0)
                ),
                eye1: GaussianMeshUniforms(
                    viewProjectionModel: matrix_identity_float4x4,
                    timeParams: SIMD4<Float>(2, 0, 0, 0),
                    sway: SIMD4<Float>(repeating: 0)
                )
            ),
            stylized: GaussianMeshStylizedUniformsArray(
                eye0: GaussianMeshStylizedUniforms(
                    viewProjectionModel: matrix_identity_float4x4,
                    worldModel: matrix_identity_float4x4,
                    cameraWorld: SIMD4<Float>(0, 0, 0, 1),
                    lightDirection: SIMD4<Float>(0, 1, 0, 0),
                    timeParams: SIMD4<Float>(2, 0, 0, 0)
                ),
                eye1: GaussianMeshStylizedUniforms(
                    viewProjectionModel: matrix_identity_float4x4,
                    worldModel: matrix_identity_float4x4,
                    cameraWorld: SIMD4<Float>(0, 0, 0, 1),
                    lightDirection: SIMD4<Float>(0, 1, 0, 0),
                    timeParams: SIMD4<Float>(2, 0, 0, 0)
                )
            )
        )
        adapter.encode(
            submesh: submesh,
            encoder: encoder,
            uniforms: &uniforms,
            frame: GaussianMeshMaterialFrame(
                time: 2,
                pulseAmplitude: 0.25,
                pulseAngle: 0.5
            )
        )
        encoder.endEncoding()
        commandBuffer.commit()
        XCTAssertEqual(program.encodeCount, 1)
        XCTAssertEqual(program.additionalBindingCount, 1)
        resources?.teardown()
        XCTAssertEqual(program.teardownCount, 1)
    }

    func testUnregisteredCustomProgramFailsLayerSetup() throws {
        let device = try makeDevice()
        let layer = try makeCustomLayer()
        let registration = GaussianSplatMeshLayerRegistration(
            name: "optical",
            stage: .background,
            layer: layer
        )
        let composition = try GaussianSplatSceneComposition(layers: [registration])
        var failures: [String] = []
        let resources = GaussianSplatMeshResources.make(
            composition: composition,
            environment: makeEnvironment(device: device),
            logger: .disabled,
            onFailure: { failures.append($0) }
        )
        XCTAssertNil(resources)
        XCTAssertFalse(failures.isEmpty)
        XCTAssertTrue(failures.joined().contains("unregistered material program"))
    }

    func testProgramValidationFailureRejectsLayerAndTearsDown() throws {
        let device = try makeDevice()
        let library = try makeLibrary(device: device)
        let program = TestOpticalMaterialProgram()
        program.rejectValidation = true
        let registration = GaussianSplatMeshMaterialProgramRegistration(
            program: program,
            library: library
        )
        let layer = try makeCustomLayer()
        let meshRegistration = GaussianSplatMeshLayerRegistration(
            name: "optical",
            stage: .background,
            layer: layer
        )
        let composition = try GaussianSplatSceneComposition(layers: [meshRegistration])
        var failures: [String] = []
        let resources = GaussianSplatMeshResources.make(
            composition: composition,
            environment: makeEnvironment(device: device),
            logger: .disabled,
            appPrograms: [registration],
            onFailure: { failures.append($0) }
        )
        XCTAssertNil(resources)
        XCTAssertTrue(failures.joined().contains("rejected payload"))
        XCTAssertEqual(program.teardownCount, 1)
    }

    func testRegistrationValidationRejectsInvalidPrograms() throws {
        let device = try makeDevice()
        let library = try makeLibrary(device: device)
        let program = TestOpticalMaterialProgram()
        let valid = GaussianSplatMeshMaterialProgramRegistration(
            program: program,
            library: library
        )

        XCTAssertNoThrow(
            try GaussianSplatMeshMaterialProgramRegistration.validate([valid])
        )
        XCTAssertThrowsError(
            try GaussianSplatMeshMaterialProgramRegistration.validate([valid, valid])
        ) { error in
            XCTAssertEqual(
                error as? GaussianSplatMeshMaterialProgramError,
                .duplicateIdentifier("app.optical_art")
            )
        }

        program.identifier = ""
        XCTAssertThrowsError(
            try GaussianSplatMeshMaterialProgramRegistration.validate([valid])
        )
        program.identifier = "bad id"
        XCTAssertThrowsError(
            try GaussianSplatMeshMaterialProgramRegistration.validate([valid])
        )
        program.identifier = "app.optical_art"
        program.vertexFunctionName = " "
        XCTAssertThrowsError(
            try GaussianSplatMeshMaterialProgramRegistration.validate([valid])
        )
        program.vertexFunctionName = "testOpticalVertex"
        program.materialUniformStride = 4097
        XCTAssertThrowsError(
            try GaussianSplatMeshMaterialProgramRegistration.validate([valid])
        )
    }

    @MainActor
    func testSessionStoresValidatedMaterialPrograms() throws {
        let device = try makeDevice()
        let library = try makeLibrary(device: device)
        let program = TestOpticalMaterialProgram()
        let registration = GaussianSplatMeshMaterialProgramRegistration(
            program: program,
            library: library
        )
        let session = GaussianSplatSession(logging: nil)
        try session.setMeshMaterialPrograms([registration])
        XCTAssertEqual(session.meshMaterialPrograms.count, 1)
        XCTAssertTrue(
            session.meshMaterialPrograms.first?.program === program
        )
        XCTAssertThrowsError(try session.setMeshMaterialPrograms([registration, registration]))
        XCTAssertEqual(session.meshMaterialPrograms.count, 1)
    }
}
