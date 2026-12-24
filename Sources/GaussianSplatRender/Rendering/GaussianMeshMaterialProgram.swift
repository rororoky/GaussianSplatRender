/*
 Mesh material program seam.

 A material program owns everything that varies between built-in mesh shader
 families: validation of the GMSL material shape, vertex layout, Metal entry
 points, pipeline construction and per-frame material-uniform binding. The
 mesh runtime (layers, submeshes, stage order, stereo, residency and draw
 encoding) stays independent of concrete shader families.
*/

import Foundation
import GaussianSplatCore
import Metal
import simd

/// Identifier of one material program in the mesh shader registry.
///
/// GMSL v1 materials resolve by their generic `programID`: the package's
/// frozen built-in IDs map to the fixed families below, any other identifier
/// resolves to a registered app program.
enum GaussianMeshShaderFamily: Equatable, Hashable {
    case unlit
    case stylized
    case water
    case waterSurface
    case lawn
    case grassGround
    case grassBlades
    case custom(String)

    static func resolve(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws -> GaussianMeshShaderFamily {
        try GaussianMeshMaterialProgramRegistry.builtIn
            .resolveProgram(
                material: material,
                materialIndex: materialIndex
            )
            .family
    }
}

/// Vertex buffer layout consumed by a material program.
enum GaussianMeshProgramVertexLayout: Equatable {
    /// 48-byte legacy unlit GPU vertex (built-in unlit shader only).
    case legacyUnlit
    /// 80-byte styled GPU vertex: position, normal, uv, color, style.
    case styled
    /// Opaque app-defined raw vertex bytes uploaded verbatim.
    case custom(stride: Int)
}

/// Blend mode variant built for every material program.
enum GaussianMeshBlendMode: Int, CaseIterable {
    case opaque = 0
    case alpha = 1
    case additive = 2
}

/// Frame values shared by all material-uniform binders.
struct GaussianMeshMaterialFrame {
    let time: Float
    let pulseAmplitude: Float
    let pulseAngle: Float
}

/// Per-layer eye uniforms for both available vertex uniform layouts.
///
/// Programs read only the layout their vertex function expects; keeping both
/// lets mixed v3 layers share one layer-level uniform build.
struct GaussianMeshLayerFrameUniforms {
    var legacy: GaussianMeshUniformsArray
    var stylized: GaussianMeshStylizedUniformsArray
}

/// Session/device values needed to build one material program's pipelines.
struct GaussianMeshProgramEnvironment {
    let device: MTLDevice
    let library: MTLLibrary
    let colorFormat: MTLPixelFormat
    let depthFormat: MTLPixelFormat
    let stencilFormat: MTLPixelFormat
    let sampleCount: Int
    let maxVertexAmplificationCount: Int

    func function(named name: String) throws -> MTLFunction {
        try GaussianMeshPipelineFactory.function(named: name, in: library)
    }
}

/// One built-in material program: a linked vertex/fragment shader pair plus
/// its GMSL validation, GPU layout and uniform-binding rules.
protocol GaussianMeshMaterialProgram {
    var family: GaussianMeshShaderFamily { get }
    var vertexLayout: GaussianMeshProgramVertexLayout { get }
    var vertexFunctionName: String { get }
    var fragmentFunctionName: String { get }

    /// Validates that the material carries exactly the payload this program
    /// consumes and the texture references it requires.
    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws

    /// Number of instances for one submesh (shell-lawn uses > 1).
    func instanceCount(for material: GaussianSplatMeshMaterial) -> Int

    /// Builds opaque/alpha/additive pipelines for this program.
    func makePipelines(
        environment: GaussianMeshProgramEnvironment
    ) throws -> [GaussianMeshBlendMode: MTLRenderPipelineState]

    /// Binds this program's eye uniforms and material uniform bytes.
    ///
    /// The frame encoder has already set the pipeline, depth/stencil state,
    /// cull mode, vertex buffer, and fragment texture/sampler 0.
    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    )

    /// Releases any program-owned resources after a render session ends.
    func teardown()
}

extension GaussianMeshMaterialProgram {
    func instanceCount(for material: GaussianSplatMeshMaterial) -> Int { 1 }

    func makePipelines(
        environment: GaussianMeshProgramEnvironment
    ) throws -> [GaussianMeshBlendMode: MTLRenderPipelineState] {
        let vertexFunction = try environment.function(named: vertexFunctionName)
        let fragmentFunction = try environment.function(named: fragmentFunctionName)
        return try GaussianMeshPipelineFactory.makePipelines(
            environment: environment,
            vertexFunction: vertexFunction,
            fragmentFunction: fragmentFunction
        )
    }

    func bindLegacyUniforms(
        _ uniforms: inout GaussianMeshLayerFrameUniforms,
        encoder: MTLRenderCommandEncoder
    ) {
        encoder.setVertexBytes(
            &uniforms.legacy,
            length: MemoryLayout<GaussianMeshUniformsArray>.stride,
            index: 1
        )
    }

    func bindStyledUniforms(
        _ uniforms: inout GaussianMeshLayerFrameUniforms,
        encoder: MTLRenderCommandEncoder
    ) {
        encoder.setVertexBytes(
            &uniforms.stylized,
            length: MemoryLayout<GaussianMeshStylizedUniformsArray>.stride,
            index: 1
        )
    }

    func teardown() {}
}

/// Builds the shared render-pipeline variants for one vertex/fragment pair.
enum GaussianMeshPipelineFactory {
    static func function(
        named name: String,
        in library: MTLLibrary
    ) throws -> MTLFunction {
        guard let function = library.makeFunction(name: name) else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "mesh shader function '\(name)' not found"
            )
        }
        return function
    }

    static func makePipelines(
        environment: GaussianMeshProgramEnvironment,
        vertexFunction: MTLFunction,
        fragmentFunction: MTLFunction
    ) throws -> [GaussianMeshBlendMode: MTLRenderPipelineState] {
        var result: [GaussianMeshBlendMode: MTLRenderPipelineState] = [:]
        for mode in GaussianMeshBlendMode.allCases {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vertexFunction
            descriptor.fragmentFunction = fragmentFunction
            descriptor.inputPrimitiveTopology = .triangle
            descriptor.colorAttachments[0].pixelFormat = environment.colorFormat
            descriptor.depthAttachmentPixelFormat = environment.depthFormat
            descriptor.stencilAttachmentPixelFormat = environment.stencilFormat
            descriptor.rasterSampleCount = environment.sampleCount
            descriptor.maxVertexAmplificationCount = max(
                1,
                environment.maxVertexAmplificationCount
            )

            let attachment = descriptor.colorAttachments[0]!
            switch mode {
            case .opaque:
                attachment.isBlendingEnabled = false
            case .alpha:
                attachment.isBlendingEnabled = true
                attachment.rgbBlendOperation = .add
                attachment.alphaBlendOperation = .add
                attachment.sourceRGBBlendFactor = .one
                attachment.destinationRGBBlendFactor = .oneMinusSourceAlpha
                attachment.sourceAlphaBlendFactor = .one
                attachment.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            case .additive:
                attachment.isBlendingEnabled = true
                attachment.rgbBlendOperation = .add
                attachment.alphaBlendOperation = .add
                attachment.sourceRGBBlendFactor = .one
                attachment.destinationRGBBlendFactor = .one
                // Additive light must not brighten the destination alpha.
                attachment.sourceAlphaBlendFactor = .zero
                attachment.destinationAlphaBlendFactor = .one
            }

            do {
                result[mode] = try environment.device.makeRenderPipelineState(
                    descriptor: descriptor
                )
            } catch {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "mesh pipeline mode=\(mode) failed: \(error.localizedDescription)"
                )
            }
        }
        return result
    }
}

/// Registry that maps GMSL material data to a material program.
struct GaussianMeshMaterialProgramRegistry {
    private let programs: [GaussianMeshShaderFamily: any GaussianMeshMaterialProgram]
    private let customPrograms: [String: any GaussianMeshMaterialProgram]

    init(
        programs: [any GaussianMeshMaterialProgram],
        customPrograms: [String: any GaussianMeshMaterialProgram] = [:]
    ) {
        var map: [GaussianMeshShaderFamily: any GaussianMeshMaterialProgram] = [:]
        for program in programs {
            map[program.family] = program
        }
        self.programs = map
        self.customPrograms = customPrograms
    }

    static let builtIn = GaussianMeshMaterialProgramRegistry(programs: [
        GaussianMeshUnlitMaterialProgram(),
        GaussianMeshStylizedMaterialProgram(),
        GaussianMeshWaterMaterialProgram(),
        GaussianMeshWaterSurfaceMaterialProgram(),
        GaussianMeshLawnMaterialProgram(),
        GaussianMeshGrassGroundMaterialProgram(),
        GaussianMeshGrassBladesMaterialProgram(),
    ])

    var count: Int { programs.count + customPrograms.count }

    func program(for family: GaussianMeshShaderFamily) -> (any GaussianMeshMaterialProgram)? {
        programs[family]
    }

    func customProgram(for identifier: String) -> (any GaussianMeshMaterialProgram)? {
        customPrograms[identifier]
    }

    func registering(
        customPrograms extra: [String: any GaussianMeshMaterialProgram]
    ) -> GaussianMeshMaterialProgramRegistry {
        guard !extra.isEmpty else { return self }
        var merged = customPrograms
        for (identifier, program) in extra {
            merged[identifier] = program
        }
        return GaussianMeshMaterialProgramRegistry(
            programs: Array(programs.values),
            customPrograms: merged
        )
    }

    private static func builtInFamily(for programID: String) -> GaussianMeshShaderFamily? {
        switch programID {
        case MeshLayerBinary.programUnlit: return .unlit
        case MeshLayerBinary.programStylized: return .stylized
        case MeshLayerBinary.programWater: return .water
        case MeshLayerBinary.programWaterSurface: return .waterSurface
        case MeshLayerBinary.programLawn: return .lawn
        case MeshLayerBinary.programGrassGround: return .grassGround
        case MeshLayerBinary.programGrassBlades: return .grassBlades
        default: return nil
        }
    }

    func resolveProgram(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws -> any GaussianMeshMaterialProgram {
        let identifier = material.programID
        if let family = Self.builtInFamily(for: identifier) {
            guard let program = programs[family] else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "material \(materialIndex) has no registered material program for \(family)"
                )
            }
            try program.validate(material: material, materialIndex: materialIndex)
            return program
        }
        guard let program = customPrograms[identifier] else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "material \(materialIndex) references unregistered material program '\(identifier)'"
            )
        }
        try program.validate(material: material, materialIndex: materialIndex)
        return program
    }
}
