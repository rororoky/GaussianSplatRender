/*
 Adapter that bridges a public, app-supplied material program into the
 internal mesh material-program runtime.
*/

import Foundation
import Metal
import simd
import GaussianSplatCore

final class GaussianMeshAppMaterialProgramAdapter: GaussianMeshMaterialProgram {
    let registration: GaussianSplatMeshMaterialProgramRegistration
    private var isPrepared = false
    private var isTornDown = false

    init(registration: GaussianSplatMeshMaterialProgramRegistration) {
        self.registration = registration
    }

    private var publicProgram: any GaussianSplatMeshMaterialProgram {
        registration.program
    }

    var family: GaussianMeshShaderFamily {
        .custom(publicProgram.identifier)
    }

    var vertexLayout: GaussianMeshProgramVertexLayout {
        switch publicProgram.vertexLayout {
        case .legacyUnlit: return .legacyUnlit
        case .styled: return .styled
        }
    }

    var vertexFunctionName: String { publicProgram.vertexFunctionName }
    var fragmentFunctionName: String { publicProgram.fragmentFunctionName }

    func prepare(environment: GaussianMeshProgramEnvironment) throws {
        guard !isPrepared else { return }
        let publicEnvironment = GaussianSplatMeshMaterialProgramEnvironment(
            device: environment.device,
            library: registration.library,
            colorFormat: environment.colorFormat,
            depthFormat: environment.depthFormat,
            stencilFormat: environment.stencilFormat,
            sampleCount: environment.sampleCount,
            maxVertexAmplificationCount: environment.maxVertexAmplificationCount
        )
        do {
            try publicProgram.prepare(environment: publicEnvironment)
        } catch {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "mesh material program '\(publicProgram.identifier)' prepare failed: \(error.localizedDescription)"
            )
        }
        isPrepared = true
    }

    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws {
        guard material.kind == .custom,
              material.programID == publicProgram.identifier,
              let payload = material.payload else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "material \(materialIndex) does not carry the payload for program '\(publicProgram.identifier)'"
            )
        }
        do {
            try publicProgram.validate(payload: payload, material: material)
        } catch {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "material \(materialIndex) program '\(publicProgram.identifier)' rejected payload: \(error.localizedDescription)"
            )
        }
    }

    func makePipelines(
        environment: GaussianMeshProgramEnvironment
    ) throws -> [GaussianMeshBlendMode: MTLRenderPipelineState] {
        let vertexFunction = try GaussianMeshPipelineFactory.function(
            named: vertexFunctionName,
            in: registration.library
        )
        let fragmentFunction = try GaussianMeshPipelineFactory.function(
            named: fragmentFunctionName,
            in: registration.library
        )
        return try GaussianMeshPipelineFactory.makePipelines(
            environment: environment,
            vertexFunction: vertexFunction,
            fragmentFunction: fragmentFunction
        )
    }

    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    ) {
        switch vertexLayout {
        case .legacyUnlit:
            bindLegacyUniforms(&uniforms, encoder: encoder)
        case .styled:
            bindStyledUniforms(&uniforms, encoder: encoder)
        }

        func publicEye(
            _ value: GaussianMeshStylizedUniforms
        ) -> GaussianSplatMeshMaterialProgramEyeUniforms {
            GaussianSplatMeshMaterialProgramEyeUniforms(
                viewProjectionModel: value.viewProjectionModel,
                worldModel: value.worldModel,
                cameraWorld: value.cameraWorld,
                lightDirection: value.lightDirection,
                time: value.timeParams.x
            )
        }
        let publicFrame = GaussianSplatMeshMaterialProgramFrame(
            time: frame.time,
            pulseAmplitude: frame.pulseAmplitude,
            pulseAngle: frame.pulseAngle,
            eye0: publicEye(uniforms.stylized.eye0),
            eye1: publicEye(uniforms.stylized.eye1)
        )
        let material = submesh.material
        let payload = material.payload ?? Data()
        let stride = publicProgram.materialUniformStride
        if stride > 0 {
            let raw = UnsafeMutableRawPointer.allocate(
                byteCount: stride,
                alignment: 16
            )
            defer { raw.deallocate() }
            raw.initializeMemory(as: UInt8.self, repeating: 0, count: stride)
            let buffer = UnsafeMutableRawBufferPointer(start: raw, count: stride)
            publicProgram.encodeMaterialUniform(
                payload: payload,
                material: material,
                frame: publicFrame,
                into: buffer
            )
            encoder.setVertexBytes(raw, length: stride, index: 2)
            encoder.setFragmentBytes(raw, length: stride, index: 0)
        }
        publicProgram.encodeAdditionalBindings(
            payload: payload,
            material: material,
            frame: publicFrame,
            encoder: encoder
        )
    }

    func teardown() {
        guard isPrepared, !isTornDown else { return }
        isTornDown = true
        publicProgram.teardown()
    }
}
