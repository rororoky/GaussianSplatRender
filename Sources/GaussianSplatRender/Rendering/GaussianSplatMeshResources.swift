/*
 GPU resources and shader-layout contract for generic Mesh environment layers.

 Each registered `GaussianSplatMeshLayerRegistration` is decoded CPU-side
 (`GaussianSplatMeshLayer`), converted once into a GPU vertex/index pair, its
 material textures/samplers and blend-mode pipelines, and drawn in fixed stage
 order without depth interleaving. Setup failures are logged once through the
 injected logger, reported through the renderer error callback, and the
 affected layer is omitted; the renderer keeps running.
*/

import Foundation
import GaussianSplatCore
import Metal
import MetalKit
import simd

// MARK: - GPU layout contract (keep in sync with GaussianSplatShaders.metal)

struct GaussianMeshGPUVertex {
    var position: SIMD3<Float>
    var uv: SIMD2<Float>
    var color: SIMD4<Float>
}

struct GaussianMeshUniforms {
    var viewProjectionModel: simd_float4x4
    /// x: frame time in seconds.
    var timeParams: SIMD4<Float>
    /// x: amplitude (m), y: frequency (rad/m), z: speed (rad/s), w: phase.
    var sway: SIMD4<Float>
}

struct GaussianMeshUniformsArray {
    var eye0: GaussianMeshUniforms
    var eye1: GaussianMeshUniforms
}

struct GaussianMeshMaterialUniforms {
    /// Linear RGBA material multiplier.
    var color: SIMD4<Float>
    /// xy: computed UV scroll offset; z: 1 when output is premultiplied
    /// (alpha/additive blend), 0 for opaque; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: emissive pulse amplitude (0...1); y: phase angle
    /// `2π * frequencyHz * t + phase`; z: 1 for `.emissive` materials, else 0;
    /// w: unused.
    var emissivePulse: SIMD4<Float>
}

// MARK: GMSL v2/v3 stylized Mesh GPU layouts (keep in sync with Metal)

struct GaussianMeshStylizedGPUVertex {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
    var uv: SIMD2<Float>
    var color: SIMD4<Float>
    var style: SIMD4<Float>
}

struct GaussianMeshStylizedUniforms {
    var viewProjectionModel: simd_float4x4
    var worldModel: simd_float4x4
    var cameraWorld: SIMD4<Float>
    /// xyz: scene/world-space key-light direction toward the light, w: 0.
    var lightDirection: SIMD4<Float>
    /// x: gated frame time in seconds.
    var timeParams: SIMD4<Float>
}

struct GaussianMeshStylizedUniformsArray {
    var eye0: GaussianMeshStylizedUniforms
    var eye1: GaussianMeshStylizedUniforms
}

struct GaussianMeshStyleMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
    /// x: cel enabled; y: rim enabled; z: alpha-test enabled; w: wind enabled.
    var flags: SIMD4<Float>
    /// x: cel threshold low; y: cel threshold high; z: alpha cutoff; w: unused.
    var celParams: SIMD4<Float>
    var celShadow: SIMD4<Float>
    var celMid: SIMD4<Float>
    var celLit: SIMD4<Float>
    var rimColor: SIMD4<Float>
    /// x: rim strength; y: rim power; z/w unused.
    var rimParams: SIMD4<Float>
    /// x amplitude; y frequency rad/m; z speed rad/s; w phase rad.
    var windParams: SIMD4<Float>
}

// MARK: GMSL v3 water / lawn Mesh GPU layouts (keep in sync with Metal)

struct GaussianMeshWaterMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
    /// xy: ripple layer A scale; zw: ripple layer B scale.
    var rippleScale: SIMD4<Float>
    /// xy: ripple layer A flow (UV/s); zw: ripple layer B flow (UV/s).
    var flow: SIMD4<Float>
    /// x bandFrequency; y bandSharpness; z rippleContrast; w shallowStrength.
    var rippleParams: SIMD4<Float>
    /// x nearGrazing; y farGrazing; zw unused.
    var viewRamp: SIMD4<Float>
    var nearColor: SIMD4<Float>
    var farColor: SIMD4<Float>
    var bandColor: SIMD4<Float>
    var shallowColor: SIMD4<Float>
}

struct GaussianMeshLawnMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
    /// x shellCount; y shellHeight; z alphaCutoff; w topDensity.
    var shellParams: SIMD4<Float>
    var rootColor: SIMD4<Float>
    var tipColor: SIMD4<Float>
    /// xy tileScale; z windHeightWeight; w unused.
    var tileScale: SIMD4<Float>
    /// x amplitude; y frequency rad/m; z speed rad/s; w phase rad.
    var windParams: SIMD4<Float>
}

enum GaussianMeshGPUFormat {
    static let vertexStride = 48
    static let uniformsStride = 96
    static let uniformsArrayStride = 192
    static let materialUniformsStride = 48
    static let stylizedVertexStride = 80
    static let stylizedUniformsStride = 176
    static let stylizedUniformsArrayStride = 352
    static let styleMaterialUniformsStride = 176
    static let waterMaterialUniformsStride = 176
    static let lawnMaterialUniformsStride = 128

    static func validateLayout() throws {
        guard MemoryLayout<GaussianMeshGPUVertex>.stride == vertexStride,
              MemoryLayout<GaussianMeshUniforms>.stride == uniformsStride,
              MemoryLayout<GaussianMeshUniformsArray>.stride == uniformsArrayStride,
              MemoryLayout<GaussianMeshMaterialUniforms>.stride == materialUniformsStride else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "mesh GPU struct layout mismatch: vertex=\(MemoryLayout<GaussianMeshGPUVertex>.stride) uniforms=\(MemoryLayout<GaussianMeshUniforms>.stride) array=\(MemoryLayout<GaussianMeshUniformsArray>.stride) material=\(MemoryLayout<GaussianMeshMaterialUniforms>.stride)"
            )
        }
        guard MemoryLayout<GaussianMeshStylizedGPUVertex>.stride == stylizedVertexStride,
              MemoryLayout<GaussianMeshStylizedUniforms>.stride == stylizedUniformsStride,
              MemoryLayout<GaussianMeshStylizedUniformsArray>.stride == stylizedUniformsArrayStride,
              MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride == styleMaterialUniformsStride,
              MemoryLayout<GaussianMeshWaterMaterialUniforms>.stride == waterMaterialUniformsStride,
              MemoryLayout<GaussianMeshLawnMaterialUniforms>.stride == lawnMaterialUniformsStride else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "stylized mesh GPU struct layout mismatch: vertex=\(MemoryLayout<GaussianMeshStylizedGPUVertex>.stride) uniforms=\(MemoryLayout<GaussianMeshStylizedUniforms>.stride) array=\(MemoryLayout<GaussianMeshStylizedUniformsArray>.stride) styleMaterial=\(MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride) waterMaterial=\(MemoryLayout<GaussianMeshWaterMaterialUniforms>.stride) lawnMaterial=\(MemoryLayout<GaussianMeshLawnMaterialUniforms>.stride)"
            )
        }
    }
}

// MARK: - GPU resources

private enum GaussianMeshBlendMode: Int, CaseIterable {
    case opaque = 0
    case alpha = 1
    case additive = 2
}

final class GaussianMeshSubmeshDraw {
    let indexOffset: Int
    let indexCount: Int
    let pipeline: MTLRenderPipelineState
    let texture: MTLTexture
    let sampler: MTLSamplerState
    let color: SIMD4<Float>
    let scrollVelocity: SIMD2<Float>
    let premultiplied: Bool
    let isEmissive: Bool
    let style: GaussianSplatMeshMaterialStyle?
    let kind: GaussianSplatMeshMaterialKind?
    let water: GaussianSplatMeshWaterParameters?
    let lawn: GaussianSplatMeshLawnParameters?
    let shellCount: Int

    init(
        indexOffset: Int,
        indexCount: Int,
        pipeline: MTLRenderPipelineState,
        texture: MTLTexture,
        sampler: MTLSamplerState,
        color: SIMD4<Float>,
        scrollVelocity: SIMD2<Float>,
        premultiplied: Bool,
        isEmissive: Bool,
        style: GaussianSplatMeshMaterialStyle? = nil,
        kind: GaussianSplatMeshMaterialKind? = nil,
        water: GaussianSplatMeshWaterParameters? = nil,
        lawn: GaussianSplatMeshLawnParameters? = nil,
        shellCount: Int = 1
    ) {
        self.indexOffset = indexOffset
        self.indexCount = indexCount
        self.pipeline = pipeline
        self.texture = texture
        self.sampler = sampler
        self.color = color
        self.scrollVelocity = scrollVelocity
        self.premultiplied = premultiplied
        self.isEmissive = isEmissive
        self.style = style
        self.kind = kind
        self.water = water
        self.lawn = lawn
        self.shellCount = shellCount
    }
}

final class GaussianMeshLayerGPU {
    let name: String
    let stage: GaussianSplatMeshLayerStage
    let transform: simd_float4x4
    let vertexBuffer: MTLBuffer
    let indexBuffer: MTLBuffer
    let submeshes: [GaussianMeshSubmeshDraw]
    let sway: GaussianSplatMeshVertexSway?
    let emissivePulse: GaussianSplatMeshEmissivePulse?
    let isStylized: Bool

    init(
        name: String,
        stage: GaussianSplatMeshLayerStage,
        transform: simd_float4x4,
        vertexBuffer: MTLBuffer,
        indexBuffer: MTLBuffer,
        submeshes: [GaussianMeshSubmeshDraw],
        sway: GaussianSplatMeshVertexSway?,
        emissivePulse: GaussianSplatMeshEmissivePulse?,
        isStylized: Bool
    ) {
        self.name = name
        self.stage = stage
        self.transform = transform
        self.vertexBuffer = vertexBuffer
        self.indexBuffer = indexBuffer
        self.submeshes = submeshes
        self.sway = sway
        self.emissivePulse = emissivePulse
        self.isStylized = isStylized
    }
}

/// Session-scoped GPU state for all registered Mesh layers.
final class GaussianSplatMeshResources {
    /// Layers in fixed stage order (backgroundMesh then foregroundMesh).
    let layers: [GaussianMeshLayerGPU]
    let backgroundLayers: [GaussianMeshLayerGPU]
    let foregroundLayers: [GaussianMeshLayerGPU]
    /// Buffers, textures and pipeline states that must stay resident for
    /// layered/device rendering.
    let residencyAllocations: [any MTLAllocation]

    private init(
        layers: [GaussianMeshLayerGPU],
        residencyAllocations: [any MTLAllocation]
    ) {
        self.layers = layers
        self.backgroundLayers = layers.filter { $0.stage == .background }
        self.foregroundLayers = layers.filter { $0.stage == .foreground }
        self.residencyAllocations = residencyAllocations
    }

    /// Builds GPU resources for a validated composition. Returns nil when the
    /// composition has no layers or shared setup fails; failed individual
    /// layers are logged, reported through `onFailure`, and skipped.
    static func make(
        composition: GaussianSplatSceneComposition,
        environment: GaussianSplatResourceEnvironment,
        logger: SplatLogger,
        onFailure: (String) -> Void = { _ in }
    ) -> GaussianSplatMeshResources? {
        guard !composition.meshLayers.isEmpty else { return nil }
        let device = environment.device
        let colorFormat = environment.colorFormat
        let depthFormat = environment.depthFormat
        let stencilFormat = environment.stencilFormat
        let sampleCount = environment.sampleCount
        let maxVertexAmplificationCount = environment.maxVertexAmplificationCount
        var failures: [String] = []
        func report(_ message: String) {
            logger.error(message)
            failures.append(message)
        }
        defer {
            if !failures.isEmpty {
                onFailure(failures.joined(separator: "; "))
            }
        }

        do {
            try GaussianMeshGPUFormat.validateLayout()
        } catch {
            report("mesh GPU layout validation failed: \(error.localizedDescription)")
            return nil
        }

        let library: MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
        } catch {
            report("mesh shader library unavailable: \(error.localizedDescription)")
            return nil
        }
        guard let vertexFunction = library.makeFunction(name: "meshLayerVertex"),
              let fragmentFunction = library.makeFunction(name: "meshLayerFragment"),
              let stylizedVertexFunction = library.makeFunction(name: "meshLayerStylizedVertex"),
              let stylizedFragmentFunction = library.makeFunction(name: "meshLayerStylizedFragment"),
              let waterFragmentFunction = library.makeFunction(name: "meshLayerWaterFragment"),
              let lawnVertexFunction = library.makeFunction(name: "meshLayerLawnVertex"),
              let lawnFragmentFunction = library.makeFunction(name: "meshLayerLawnFragment") else {
            report("mesh shader functions not found")
            return nil
        }

        let pipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let stylizedPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let waterPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let lawnPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        do {
            pipelines = try makePipelines(
                device: device,
                vertexFunction: vertexFunction,
                fragmentFunction: fragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            stylizedPipelines = try makePipelines(
                device: device,
                vertexFunction: stylizedVertexFunction,
                fragmentFunction: stylizedFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            waterPipelines = try makePipelines(
                device: device,
                vertexFunction: stylizedVertexFunction,
                fragmentFunction: waterFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            lawnPipelines = try makePipelines(
                device: device,
                vertexFunction: lawnVertexFunction,
                fragmentFunction: lawnFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
        } catch {
            report("mesh pipeline setup failed: \(error.localizedDescription)")
            return nil
        }

        guard let whiteTexture = makeWhiteTexture(device: device),
              let whiteSampler = makeSamplerState(device: device, wrapU: .clampToEdge, wrapV: .clampToEdge) else {
            report("mesh shared fallback texture/sampler setup failed")
            return nil
        }

        var allocations: [any MTLAllocation] = []
        allocations.append(contentsOf: pipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: stylizedPipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: waterPipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: lawnPipelines.values.map { $0 as any MTLAllocation })
        allocations.append(whiteTexture)

        let loader = MTKTextureLoader(device: device)
        var gpuLayers: [GaussianMeshLayerGPU] = []
        gpuLayers.reserveCapacity(composition.meshLayers.count)

        for registration in composition.meshLayers {
            do {
                let built = try makeLayer(
                    registration: registration,
                    device: device,
                    loader: loader,
                    pipelines: pipelines,
                    stylizedPipelines: stylizedPipelines,
                    waterPipelines: waterPipelines,
                    lawnPipelines: lawnPipelines,
                    whiteTexture: whiteTexture,
                    whiteSampler: whiteSampler
                )
                gpuLayers.append(built.layer)
                allocations.append(built.layer.vertexBuffer)
                allocations.append(built.layer.indexBuffer)
                allocations.append(contentsOf: built.textures as [any MTLAllocation])
                let hdr = built.layer.submeshes.contains {
                    max($0.color.x, max($0.color.y, $0.color.z)) > 1
                }
                logger.info(
                    "mesh layer ready name=\(registration.name) stage=\(registration.stage == .background ? "background" : "foreground") submeshes=\(built.layer.submeshes.count) textures=\(built.textures.count) hdr=\(hdr) sway=\(built.layer.sway != nil)"
                )
            } catch {
                report(
                    "mesh layer setup failed name=\(registration.name) stage=\(registration.stage == .background ? "background" : "foreground") error=\(error.localizedDescription)"
                )
            }
        }

        if gpuLayers.isEmpty {
            report("mesh setup produced no drawable layers (\(composition.meshLayers.count) registered)")
            return nil
        }

        let resources = GaussianSplatMeshResources(
            layers: gpuLayers,
            residencyAllocations: allocations
        )
        logger.info(
            "mesh setup complete layers=\(resources.layers.count)/\(composition.meshLayers.count) background=\(resources.backgroundLayers.count) foreground=\(resources.foregroundLayers.count)"
        )
        return resources
    }

    private static func makePipelines(
        device: MTLDevice,
        vertexFunction: MTLFunction,
        fragmentFunction: MTLFunction,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        stencilFormat: MTLPixelFormat,
        sampleCount: Int,
        maxVertexAmplificationCount: Int
    ) throws -> [GaussianMeshBlendMode: MTLRenderPipelineState] {
        var result: [GaussianMeshBlendMode: MTLRenderPipelineState] = [:]
        for mode in GaussianMeshBlendMode.allCases {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vertexFunction
            descriptor.fragmentFunction = fragmentFunction
            descriptor.inputPrimitiveTopology = .triangle
            descriptor.colorAttachments[0].pixelFormat = colorFormat
            descriptor.depthAttachmentPixelFormat = depthFormat
            descriptor.stencilAttachmentPixelFormat = stencilFormat
            descriptor.rasterSampleCount = sampleCount
            descriptor.maxVertexAmplificationCount = max(1, maxVertexAmplificationCount)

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
                result[mode] = try device.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "mesh pipeline mode=\(mode) failed: \(error.localizedDescription)"
                )
            }
        }
        return result
    }

    private static func makeVertexBuffer<Vertex>(
        _ vertices: [Vertex],
        device: MTLDevice
    ) throws -> MTLBuffer {
        guard !vertices.isEmpty,
              let buffer = device.makeBuffer(
                  bytes: vertices,
                  length: vertices.count * MemoryLayout<Vertex>.stride,
                  options: .storageModeShared
              ) else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "vertex buffer allocation failed"
            )
        }
        return buffer
    }

    private struct BuiltLayer {
        let layer: GaussianMeshLayerGPU
        let textures: [MTLTexture]
    }

    private static func makeLayer(
        registration: GaussianSplatMeshLayerRegistration,
        device: MTLDevice,
        loader: MTKTextureLoader,
        pipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        stylizedPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        waterPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        lawnPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        whiteTexture: MTLTexture,
        whiteSampler: MTLSamplerState
    ) throws -> BuiltLayer {
        let layer = registration.layer
        let isStylized = layer.version >= 2
        let vertexBuffer: MTLBuffer
        if isStylized {
            vertexBuffer = try Self.makeVertexBuffer(
                layer.vertices.map { vertex in
                    GaussianMeshStylizedGPUVertex(
                        position: vertex.position,
                        normal: vertex.normal ?? SIMD3<Float>(0, 1, 0),
                        uv: vertex.uv,
                        color: vertex.color ?? SIMD4<Float>(1, 1, 1, 1),
                        style: vertex.style ?? SIMD4<Float>(0, 1, 1, 0.5)
                    )
                },
                device: device
            )
        } else {
            vertexBuffer = try Self.makeVertexBuffer(
                layer.vertices.map { vertex in
                    GaussianMeshGPUVertex(
                        position: vertex.position,
                        uv: vertex.uv,
                        color: vertex.color ?? SIMD4<Float>(1, 1, 1, 1)
                    )
                },
                device: device
            )
        }
        guard !layer.indices.isEmpty,
              let indexBuffer = device.makeBuffer(
                  bytes: layer.indices,
                  length: layer.indices.count * MemoryLayout<UInt32>.stride,
                  options: .storageModeShared
              ) else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "index buffer allocation failed"
            )
        }

        var textures: [MTLTexture] = []
        var samplers: [MTLSamplerState] = []
        if !layer.textures.isEmpty {
            guard let baseURL = registration.textureBaseURL else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "textureBaseURL missing for \(layer.textures.count) textures"
                )
            }
            let options: [MTKTextureLoader.Option: Any] = [
                .SRGB: true,
                .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue),
                .textureStorageMode: NSNumber(value: MTLStorageMode.private.rawValue),
                .generateMipmaps: false,
            ]
            for (index, textureInfo) in layer.textures.enumerated() {
                let url: URL
                do {
                    url = try layer.validatedTextureURL(
                        for: index,
                        relativeTo: baseURL
                    )
                } catch {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "texture \(textureInfo.path): \(error.localizedDescription)"
                    )
                }
                let texture: MTLTexture
                do {
                    texture = try loader.newTexture(URL: url, options: options)
                } catch {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "texture \(textureInfo.path): \(error.localizedDescription)"
                    )
                }
                guard let sampler = makeSamplerState(
                    device: device,
                    wrapU: textureInfo.wrapU,
                    wrapV: textureInfo.wrapV
                ) else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "sampler state allocation failed for \(textureInfo.path)"
                    )
                }
                textures.append(texture)
                samplers.append(sampler)
            }
        }

        var submeshes: [GaussianMeshSubmeshDraw] = []
        submeshes.reserveCapacity(layer.submeshes.count)
        for (submeshIndex, submesh) in layer.submeshes.enumerated() {
            guard layer.materials.indices.contains(submesh.materialIndex) else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "submesh \(submeshIndex) references missing material \(submesh.materialIndex)"
                )
            }
            let material = layer.materials[submesh.materialIndex]
            let kind = material.kind
            if layer.version >= 3 {
                guard let kind else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(submesh.materialIndex) in GMSL v3 layer has no explicit kind"
                    )
                }
                switch kind {
                case .stylized:
                    guard material.style != nil else {
                        throw GaussianSplatRenderError.metalInitializationFailed(
                            "material \(submesh.materialIndex) kind stylized is missing style parameters"
                        )
                    }
                case .water:
                    guard material.water != nil else {
                        throw GaussianSplatRenderError.metalInitializationFailed(
                            "material \(submesh.materialIndex) kind water is missing water parameters"
                        )
                    }
                case .lawn:
                    guard material.lawn != nil else {
                        throw GaussianSplatRenderError.metalInitializationFailed(
                            "material \(submesh.materialIndex) kind lawn is missing lawn parameters"
                        )
                    }
                case .unlit:
                    break
                }
            }
            let mode: GaussianMeshBlendMode
            if material.flags.contains(.additive) {
                mode = .additive
            } else if material.flags.contains(.alpha) {
                mode = .alpha
            } else {
                mode = .opaque
            }
            let pipelineTable: [GaussianMeshBlendMode: MTLRenderPipelineState]
            switch kind {
            case .water:
                pipelineTable = waterPipelines
            case .lawn:
                pipelineTable = lawnPipelines
            default:
                pipelineTable = isStylized ? stylizedPipelines : pipelines
            }
            guard let pipeline = pipelineTable[mode] else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "pipeline missing for blend mode \(mode)"
                )
            }
            var texture = whiteTexture
            var sampler = whiteSampler
            if let textureIndex = material.textureIndex {
                guard textures.indices.contains(textureIndex),
                      samplers.indices.contains(textureIndex) else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(submesh.materialIndex) references missing texture \(textureIndex)"
                    )
                }
                texture = textures[textureIndex]
                sampler = samplers[textureIndex]
            }
            let shellCount: Int
            if kind == .lawn, let lawn = material.lawn {
                shellCount = max(lawn.shellCount, 1)
            } else {
                shellCount = 1
            }
            submeshes.append(GaussianMeshSubmeshDraw(
                indexOffset: submesh.indexOffset,
                indexCount: submesh.indexCount,
                pipeline: pipeline,
                texture: texture,
                sampler: sampler,
                color: material.color,
                scrollVelocity: material.uvScrollVelocity ?? .zero,
                premultiplied: mode != .opaque,
                isEmissive: material.flags.contains(.emissive),
                style: material.style,
                kind: kind,
                water: material.water,
                lawn: material.lawn,
                shellCount: shellCount
            ))
        }
        guard !submeshes.isEmpty else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "mesh layer has no drawable submeshes"
            )
        }

        return BuiltLayer(
            layer: GaussianMeshLayerGPU(
                name: registration.name,
                stage: registration.stage,
                transform: registration.transform,
                vertexBuffer: vertexBuffer,
                indexBuffer: indexBuffer,
                submeshes: submeshes,
                sway: layer.vertexSway,
                emissivePulse: registration.emissivePulse?.validated(),
                isStylized: isStylized
            ),
            textures: textures
        )
    }

    private static func makeWhiteTexture(device: MTLDevice) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            return nil
        }
        let white: [UInt8] = [255, 255, 255, 255]
        white.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0,
                withBytes: base,
                bytesPerRow: 4
            )
        }
        return texture
    }

    private static func makeSamplerState(
        device: MTLDevice,
        wrapU: GaussianSplatMeshTextureWrap,
        wrapV: GaussianSplatMeshTextureWrap
    ) -> MTLSamplerState? {
        let descriptor = MTLSamplerDescriptor()
        descriptor.minFilter = .linear
        descriptor.magFilter = .linear
        descriptor.mipFilter = .notMipmapped
        descriptor.sAddressMode = addressMode(wrapU)
        descriptor.tAddressMode = addressMode(wrapV)
        descriptor.rAddressMode = .clampToEdge
        return device.makeSamplerState(descriptor: descriptor)
    }

    private static func addressMode(
        _ wrap: GaussianSplatMeshTextureWrap
    ) -> MTLSamplerAddressMode {
        switch wrap {
        case .clampToEdge: return .clampToEdge
        case .repeat: return .repeat
        case .mirroredRepeat: return .mirrorRepeat
        }
    }
}
