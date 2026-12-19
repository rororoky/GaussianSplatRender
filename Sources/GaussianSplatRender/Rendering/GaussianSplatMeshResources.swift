/*
 GPU resources and shader-layout contract for generic Mesh environment layers.

 Each registered `GaussianMeshLayerRegistration` is decoded CPU-side
 (`GaussianMeshLayer`), converted once into a GPU vertex/index pair, its
 material textures/samplers and blend-mode pipelines, and drawn in fixed stage
 order without depth interleaving. Setup failures are logged once through the
 injected logger and the affected layer is omitted; the renderer keeps running.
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

enum GaussianMeshGPUFormat {
    static let vertexStride = 48
    static let uniformsStride = 96
    static let uniformsArrayStride = 192
    static let materialUniformsStride = 48

    static func validateLayout() throws {
        guard MemoryLayout<GaussianMeshGPUVertex>.stride == vertexStride,
              MemoryLayout<GaussianMeshUniforms>.stride == uniformsStride,
              MemoryLayout<GaussianMeshUniformsArray>.stride == uniformsArrayStride,
              MemoryLayout<GaussianMeshMaterialUniforms>.stride == materialUniformsStride else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "mesh GPU struct layout mismatch: vertex=\(MemoryLayout<GaussianMeshGPUVertex>.stride) uniforms=\(MemoryLayout<GaussianMeshUniforms>.stride) array=\(MemoryLayout<GaussianMeshUniformsArray>.stride) material=\(MemoryLayout<GaussianMeshMaterialUniforms>.stride)"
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

    init(
        indexOffset: Int,
        indexCount: Int,
        pipeline: MTLRenderPipelineState,
        texture: MTLTexture,
        sampler: MTLSamplerState,
        color: SIMD4<Float>,
        scrollVelocity: SIMD2<Float>,
        premultiplied: Bool,
        isEmissive: Bool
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
    }
}

final class GaussianMeshLayerGPU {
    let name: String
    let stage: GaussianSplatMeshLayerStage
    let transform: simd_float4x4
    let vertexBuffer: MTLBuffer
    let indexBuffer: MTLBuffer
    let submeshes: [GaussianMeshSubmeshDraw]
    let sway: GaussianMeshVertexSway?
    let emissivePulse: GaussianMeshEmissivePulse?

    init(
        name: String,
        stage: GaussianSplatMeshLayerStage,
        transform: simd_float4x4,
        vertexBuffer: MTLBuffer,
        indexBuffer: MTLBuffer,
        submeshes: [GaussianMeshSubmeshDraw],
        sway: GaussianMeshVertexSway?,
        emissivePulse: GaussianMeshEmissivePulse?
    ) {
        self.name = name
        self.stage = stage
        self.transform = transform
        self.vertexBuffer = vertexBuffer
        self.indexBuffer = indexBuffer
        self.submeshes = submeshes
        self.sway = sway
        self.emissivePulse = emissivePulse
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
    /// layers are logged and skipped.
    static func make(
        composition: GaussianSplatSceneComposition,
        device: MTLDevice,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        stencilFormat: MTLPixelFormat,
        sampleCount: Int,
        maxVertexAmplificationCount: Int,
        logger: SplatLogger
    ) -> GaussianSplatMeshResources? {
        guard !composition.meshLayers.isEmpty else { return nil }

        do {
            try GaussianMeshGPUFormat.validateLayout()
        } catch {
            logger.error("mesh GPU layout validation failed: \(error.localizedDescription)")
            return nil
        }

        let library: MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
        } catch {
            logger.error("mesh shader library unavailable: \(error.localizedDescription)")
            return nil
        }
        guard let vertexFunction = library.makeFunction(name: "meshLayerVertex"),
              let fragmentFunction = library.makeFunction(name: "meshLayerFragment") else {
            logger.error("mesh shader functions not found")
            return nil
        }

        let pipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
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
        } catch {
            logger.error("mesh pipeline setup failed: \(error.localizedDescription)")
            return nil
        }

        guard let whiteTexture = makeWhiteTexture(device: device),
              let whiteSampler = makeSamplerState(device: device, wrapU: .clampToEdge, wrapV: .clampToEdge) else {
            logger.error("mesh shared fallback texture/sampler setup failed")
            return nil
        }

        var allocations: [any MTLAllocation] = []
        allocations.append(contentsOf: pipelines.values.map { $0 as any MTLAllocation })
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
                logger.error(
                    "mesh layer setup failed name=\(registration.name) stage=\(registration.stage == .background ? "background" : "foreground") error=\(error.localizedDescription)"
                )
            }
        }

        if gpuLayers.isEmpty {
            logger.error("mesh setup produced no drawable layers (\(composition.meshLayers.count) registered)")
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

    private struct BuiltLayer {
        let layer: GaussianMeshLayerGPU
        let textures: [MTLTexture]
    }

    private static func makeLayer(
        registration: GaussianSplatMeshLayerRegistration,
        device: MTLDevice,
        loader: MTKTextureLoader,
        pipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        whiteTexture: MTLTexture,
        whiteSampler: MTLSamplerState
    ) throws -> BuiltLayer {
        let layer = registration.layer
        let vertices = layer.vertices.map { vertex in
            GaussianMeshGPUVertex(
                position: vertex.position,
                uv: vertex.uv,
                color: vertex.color ?? SIMD4<Float>(1, 1, 1, 1)
            )
        }
        guard !vertices.isEmpty,
              let vertexBuffer = device.makeBuffer(
                  bytes: vertices,
                  length: vertices.count * MemoryLayout<GaussianMeshGPUVertex>.stride,
                  options: .storageModeShared
              ) else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "vertex buffer allocation failed"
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
            do {
                try layer.validateTexturesExist(relativeTo: baseURL)
            } catch {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    error.localizedDescription
                )
            }
            let options: [MTKTextureLoader.Option: Any] = [
                .SRGB: true,
                .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue),
                .textureStorageMode: NSNumber(value: MTLStorageMode.private.rawValue),
                .generateMipmaps: false,
            ]
            for (index, textureInfo) in layer.textures.enumerated() {
                guard let url = layer.textureURL(for: index, relativeTo: baseURL) else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "invalid texture reference \(textureInfo.path)"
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
            let mode: GaussianMeshBlendMode
            if material.flags.contains(.additive) {
                mode = .additive
            } else if material.flags.contains(.alpha) {
                mode = .alpha
            } else {
                mode = .opaque
            }
            guard let pipeline = pipelines[mode] else {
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
            submeshes.append(GaussianMeshSubmeshDraw(
                indexOffset: submesh.indexOffset,
                indexCount: submesh.indexCount,
                pipeline: pipeline,
                texture: texture,
                sampler: sampler,
                color: material.color,
                scrollVelocity: material.uvScrollVelocity ?? .zero,
                premultiplied: mode != .opaque,
                isEmissive: material.flags.contains(.emissive)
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
                emissivePulse: registration.emissivePulse?.validated()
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
        wrapU: GaussianMeshTextureWrap,
        wrapV: GaussianMeshTextureWrap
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
        _ wrap: GaussianMeshTextureWrap
    ) -> MTLSamplerAddressMode {
        switch wrap {
        case .clampToEdge: return .clampToEdge
        case .repeat: return .repeat
        case .mirroredRepeat: return .mirrorRepeat
        }
    }
}
