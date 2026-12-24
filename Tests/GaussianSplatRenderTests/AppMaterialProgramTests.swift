import XCTest
import Metal
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

private final class TestOpticalMaterialProgram: GaussianSplatMeshMaterialProgram {
    enum Failure: Error { case rejected }

    var identifier = "app.optical_art"
    var vertexLayout: GaussianSplatMeshMaterialVertexLayout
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

    init(vertexLayout: GaussianSplatMeshMaterialVertexLayout = .standard) {
        self.vertexLayout = vertexLayout
    }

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

    private func makeStandardLayer() throws -> GaussianSplatMeshLayer {
        let fixture = gmslMinimalFixture(materials: [
            .init(
                flags: 0x1,
                blend: 1,
                cull: 1,
                depth: 2,
                color: (0.75, 0.5, 1.0, 1.0),
                programID: "app.optical_art",
                payload: [1, 2, 3, 4, 5, 6, 7, 8]
            ),
        ])
        return try GaussianSplatMeshLayer.load(data: fixture.encoded())
    }

    private func makeCustomLayer() throws -> GaussianSplatMeshLayer {
        let fixture = gmslCustomFixture(
            stride: 12,
            programID: "app.optical_art",
            payload: [1, 2, 3, 4, 5, 6, 7, 8]
        )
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

    private func makeResources(
        device: MTLDevice,
        layer: GaussianSplatMeshLayer,
        program: TestOpticalMaterialProgram?,
        onFailure: @escaping (String) -> Void = { _ in }
    ) throws -> GaussianSplatMeshResources? {
        let library = try makeLibrary(device: device)
        var registrations: [GaussianSplatMeshMaterialProgramRegistration] = []
        if let program {
            registrations = [
                GaussianSplatMeshMaterialProgramRegistration(
                    program: program,
                    library: library
                ),
            ]
        }
        let registration = GaussianSplatMeshLayerRegistration(
            name: "optical",
            stage: .background,
            layer: layer
        )
        let composition = try GaussianSplatSceneComposition(layers: [registration])
        return GaussianSplatMeshResources.make(
            composition: composition,
            environment: makeEnvironment(device: device),
            logger: .disabled,
            appPrograms: registrations,
            onFailure: onFailure
        )
    }

    func testAppProgramBuildsPipelinesAndTearsDown() throws {
        let device = try makeDevice()
        let program = TestOpticalMaterialProgram(vertexLayout: .custom(stride: 12))
        var failures: [String] = []
        let resources = try makeResources(
            device: device,
            layer: try makeCustomLayer(),
            program: program,
            onFailure: { failures.append($0) }
        )

        XCTAssertEqual(failures, [])
        let gpuLayer = try XCTUnwrap(resources?.layers.first)
        let submesh = try XCTUnwrap(gpuLayer.submeshes.first)
        XCTAssertEqual(submesh.family, .custom("app.optical_art"))
        XCTAssertEqual(submesh.material.programID, "app.optical_art")
        XCTAssertEqual(submesh.material.payload, Data([1, 2, 3, 4, 5, 6, 7, 8]))
        XCTAssertEqual(submesh.material.blendMode, .opaque)
        XCTAssertEqual(submesh.instanceCount, 1)
        XCTAssertEqual(program.prepareCount, 1)
        XCTAssertEqual(program.validateCount, 1)
        XCTAssertTrue(program.lastEnvironment?.library != nil)
        XCTAssertNotNil(submesh.pipeline)

        resources?.teardown()
        XCTAssertEqual(program.teardownCount, 1)
        resources?.teardown()
        XCTAssertEqual(program.teardownCount, 1)
    }

    func testStandardProgramConsumesExpandedStyledVertices() throws {
        let device = try makeDevice()
        let program = TestOpticalMaterialProgram(vertexLayout: .standard)
        var failures: [String] = []
        let resources = try makeResources(
            device: device,
            layer: try makeStandardLayer(),
            program: program,
            onFailure: { failures.append($0) }
        )
        XCTAssertEqual(failures, [])
        let submesh = try XCTUnwrap(resources?.layers.first?.submeshes.first)
        XCTAssertEqual(submesh.family, .custom("app.optical_art"))
        XCTAssertEqual(submesh.material.blendMode, .alpha)
        XCTAssertEqual(submesh.material.cullMode, .back)
        XCTAssertEqual(submesh.material.depthMode, .testWrite)
        XCTAssertEqual(submesh.premultiplied, true)
        XCTAssertEqual(submesh.textures.count, 1)
        XCTAssertEqual(submesh.samplers.count, 1)
        resources?.teardown()
    }

    func testCustomAndStandardLayoutMismatchFailsSetup() throws {
        let device = try makeDevice()
        var failures: [String] = []
        let standardProgram = TestOpticalMaterialProgram(vertexLayout: .standard)
        let customLayerResources = try makeResources(
            device: device,
            layer: try makeCustomLayer(),
            program: standardProgram,
            onFailure: { failures.append($0) }
        )
        XCTAssertNil(customLayerResources)
        XCTAssertTrue(failures.joined().contains("does not consume the layer's custom 12-byte vertex layout"))

        failures = []
        let customProgram = TestOpticalMaterialProgram(vertexLayout: .custom(stride: 12))
        let standardLayerResources = try makeResources(
            device: device,
            layer: try makeStandardLayer(),
            program: customProgram,
            onFailure: { failures.append($0) }
        )
        XCTAssertNil(standardLayerResources)
        XCTAssertTrue(failures.joined().contains("requires custom raw vertices"))
    }

    func testMaterialBindingBindsEveryTextureSlot() throws {
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable in this test environment")
        }
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("mesh-app-program-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let png = try XCTUnwrap(Data(base64Encoded:
            "iVBORw0KGgoAAAANSUhEUgAAAAIAAAACCAYAAABytg0kAAAADklEQVR4nGP4DwUMMAYAj4IP8TylVlEAAAAASUVORK5CYII="
        ))
        try png.write(to: root.appendingPathComponent("a.png"))
        try png.write(to: root.appendingPathComponent("b.png"))
        var fixture = gmslMinimalFixture(
            materials: [.init(
                flags: 0x1,
                programID: "app.optical_art",
                payload: [1, 2, 3, 4],
                textureIndices: [0, 1]
            )],
            textures: [.init(path: "a.png"), .init(path: "b.png")]
        )
        fixture.materials[0].textureIndices = [0, 1]
        let layer = try GaussianSplatMeshLayer.load(data: fixture.encoded())
        let program = TestOpticalMaterialProgram(vertexLayout: .standard)
        let library = try makeLibrary(device: device)
        let registration = GaussianSplatMeshLayerRegistration(
            name: "optical",
            stage: .background,
            layer: layer,
            textureBaseURL: root
        )
        let composition = try GaussianSplatSceneComposition(layers: [registration])
        var failures: [String] = []
        let resources = GaussianSplatMeshResources.make(
            composition: composition,
            environment: makeEnvironment(device: device),
            logger: .disabled,
            appPrograms: [
                GaussianSplatMeshMaterialProgramRegistration(
                    program: program,
                    library: library
                ),
            ],
            onFailure: { failures.append($0) }
        )
        XCTAssertEqual(failures, [])
        let submesh = try XCTUnwrap(resources?.layers.first?.submeshes.first)
        XCTAssertEqual(submesh.textures.count, 2)
        XCTAssertEqual(submesh.samplers.count, 2)
        XCTAssertEqual(submesh.material.textureIndices, [0, 1])
        resources?.teardown()
    }

    func testAppProgramEncodesMaterialUniformAndAdditionalBindings() throws {
        let device = try makeDevice()
        let program = TestOpticalMaterialProgram(vertexLayout: .custom(stride: 12))
        let resources = try makeResources(
            device: device,
            layer: try makeCustomLayer(),
            program: program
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
        var failures: [String] = []
        let resources = try makeResources(
            device: device,
            layer: try makeCustomLayer(),
            program: nil,
            onFailure: { failures.append($0) }
        )
        XCTAssertNil(resources)
        XCTAssertFalse(failures.isEmpty)
        XCTAssertTrue(failures.joined().contains("unregistered material program"))
    }

    func testProgramValidationFailureRejectsLayerAndTearsDown() throws {
        let device = try makeDevice()
        let program = TestOpticalMaterialProgram(vertexLayout: .custom(stride: 12))
        program.rejectValidation = true
        var failures: [String] = []
        let resources = try makeResources(
            device: device,
            layer: try makeCustomLayer(),
            program: program,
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
