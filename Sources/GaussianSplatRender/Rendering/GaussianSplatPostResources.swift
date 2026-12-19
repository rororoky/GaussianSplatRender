/*
 Session-scoped Metal resources for the optional stereo post path.

 Scene layers render into per-eye offscreen HDR working-format slices; a
 three-level bloom pyramid feeds the composite shader that writes back into
 the drawable pass before the portal context ends. Every offscreen colour,
 depth, stencil and bloom texture plus the post pipelines is registered with
 the layered residency set on device.
*/

import Foundation
import GaussianSplatCore
import Metal
import simd

/// Working colour format choice for the stereo offscreen post path.
enum GaussianSplatPostFormat {
    /// Whether a working format carries linear HDR values for bloom. The
    /// offscreen target deliberately uses the layer's native drawable colour
    /// format (`rgba16Float` on device, `bgra8Unorm_srgb` on simulator) so the
    /// renderer's scene pipelines, compiled for the drawable colour format,
    /// remain valid and no implicit format conversion is needed.
    static func isHDRWorkingFormat(_ format: MTLPixelFormat) -> Bool {
        format == .rgba16Float || format == .rgba32Float
    }
}

/// Shared multisample array render-target allocation. `.memoryless` keeps
/// MSAA attachments in tile memory and must never be registered in a residency
/// set; devices that reject it fall back to `.private`.
enum GaussianSplatMultisampleTexture {
    static func make(
        device: MTLDevice,
        name: String,
        format: MTLPixelFormat,
        width: Int,
        height: Int,
        arrayLength: Int,
        sampleCount: Int
    ) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DMultisampleArray
        descriptor.pixelFormat = format
        descriptor.width = max(1, width)
        descriptor.height = max(1, height)
        descriptor.arrayLength = max(1, arrayLength)
        descriptor.sampleCount = max(1, sampleCount)
        descriptor.mipmapLevelCount = 1
        descriptor.usage = [.renderTarget]
        descriptor.storageMode = .memoryless
        if let texture = device.makeTexture(descriptor: descriptor) {
            texture.label = name
            return texture
        }
        descriptor.storageMode = .private
        if let texture = device.makeTexture(descriptor: descriptor) {
            texture.label = name
            return texture
        }
        return nil
    }
}

// MARK: - GPU layout contract (keep in sync with GaussianSplatShaders.metal)

struct GaussianSplatPostBloomUniforms {
    /// x: threshold, y: extract (1/0), z: source texel width, w: texel height.
    var params: SIMD4<Float>
}

struct GaussianSplatPostEyeUniforms {
    var inverseViewProjection: simd_float4x4
    var cameraWorld: SIMD4<Float>
}

struct GaussianSplatPostCompositeEyeUniforms {
    var eye0: GaussianSplatPostEyeUniforms
    var eye1: GaussianSplatPostEyeUniforms
}

struct GaussianSplatPostColorUniforms {
    /// x: exposure, y: contrast, z: saturation, w: bloom intensity.
    var color: SIMD4<Float>
    /// x: fog density, yzw: reserved.
    var fog: SIMD4<Float>
    /// xyz: linear RGB fog colour, w: reserved.
    var fogColor: SIMD4<Float>
}

enum GaussianSplatPostGPUFormat {
    static let bloomUniformsStride = 16
    static let eyeUniformsStride = 80
    static let compositeEyesStride = 160
    static let colorUniformsStride = 48

    static func validateLayout() throws {
        guard MemoryLayout<GaussianSplatPostBloomUniforms>.stride == bloomUniformsStride,
              MemoryLayout<GaussianSplatPostEyeUniforms>.stride == eyeUniformsStride,
              MemoryLayout<GaussianSplatPostCompositeEyeUniforms>.stride == compositeEyesStride,
              MemoryLayout<GaussianSplatPostColorUniforms>.stride == colorUniformsStride else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "post GPU struct layout mismatch: bloom=\(MemoryLayout<GaussianSplatPostBloomUniforms>.stride) eye=\(MemoryLayout<GaussianSplatPostEyeUniforms>.stride) eyes=\(MemoryLayout<GaussianSplatPostCompositeEyeUniforms>.stride) color=\(MemoryLayout<GaussianSplatPostColorUniforms>.stride)"
            )
        }
    }
}

enum GaussianSplatPostResourcesError: Error, LocalizedError {
    case shaderLibraryUnavailable(String)
    case shaderFunctionMissing(String)
    case textureAllocationFailed(String)
    case pipelineFailed(String, String)

    var errorDescription: String? {
        switch self {
        case .shaderLibraryUnavailable(let detail):
            return "post shader library unavailable: \(detail)"
        case .shaderFunctionMissing(let name):
            return "post shader function missing: \(name)"
        case .textureAllocationFailed(let name):
            return "post texture allocation failed: \(name)"
        case .pipelineFailed(let name, let detail):
            return "post pipeline '\(name)' failed: \(detail)"
        }
    }
}

// MARK: - Post resources

final class GaussianSplatPostResources {
    static let bloomLevelCount = 3

    let width: Int
    let height: Int
    let eyeCount: Int
    let workingColorFormat: MTLPixelFormat
    let isHDR: Bool
    let sampleCount: Int

    let sceneColor: MTLTexture
    let sceneDepth: MTLTexture
    /// Stencil attachment for the offscreen scene pass. On combined
    /// depth/stencil formats this aliases `sceneDepth`.
    let sceneStencil: MTLTexture?
    let aliasesDepthAsStencil: Bool
    let msaaColor: MTLTexture?
    let msaaDepth: MTLTexture?
    let msaaStencil: MTLTexture?
    let bloomLevels: [MTLTexture]

    let bloomPipeline: MTLRenderPipelineState
    let compositePipeline: MTLRenderPipelineState

    /// Textures and pipelines that must stay resident for layered device
    /// drawing.
    let residencyAllocations: [any MTLAllocation]

    private init(
        width: Int,
        height: Int,
        eyeCount: Int,
        workingColorFormat: MTLPixelFormat,
        isHDR: Bool,
        sampleCount: Int,
        sceneColor: MTLTexture,
        sceneDepth: MTLTexture,
        sceneStencil: MTLTexture?,
        aliasesDepthAsStencil: Bool,
        msaaColor: MTLTexture?,
        msaaDepth: MTLTexture?,
        msaaStencil: MTLTexture?,
        bloomLevels: [MTLTexture],
        bloomPipeline: MTLRenderPipelineState,
        compositePipeline: MTLRenderPipelineState
    ) {
        self.width = width
        self.height = height
        self.eyeCount = eyeCount
        self.workingColorFormat = workingColorFormat
        self.isHDR = isHDR
        self.sampleCount = sampleCount
        self.sceneColor = sceneColor
        self.sceneDepth = sceneDepth
        self.sceneStencil = sceneStencil
        self.aliasesDepthAsStencil = aliasesDepthAsStencil
        self.msaaColor = msaaColor
        self.msaaDepth = msaaDepth
        self.msaaStencil = msaaStencil
        self.bloomLevels = bloomLevels
        self.bloomPipeline = bloomPipeline
        self.compositePipeline = compositePipeline

        var allocations: [any MTLAllocation] = []
        func addResident(_ texture: MTLTexture) {
            // Memoryless MSAA attachments live only in tile memory and must
            // not be registered in a residency set.
            guard texture.storageMode != .memoryless else { return }
            allocations.append(texture)
        }
        addResident(sceneColor)
        addResident(sceneDepth)
        if let sceneStencil, !aliasesDepthAsStencil {
            addResident(sceneStencil)
        }
        if let msaaColor {
            addResident(msaaColor)
        }
        if let msaaDepth {
            addResident(msaaDepth)
        }
        if let msaaStencil,
           (msaaStencil as AnyObject) !== (msaaDepth as AnyObject) {
            addResident(msaaStencil)
        }
        for level in bloomLevels {
            addResident(level)
        }
        allocations.append(bloomPipeline)
        allocations.append(compositePipeline)
        self.residencyAllocations = allocations
    }

    func matches(
        width: Int,
        height: Int,
        eyeCount: Int,
        workingColorFormat: MTLPixelFormat,
        sampleCount: Int
    ) -> Bool {
        self.width == width
            && self.height == height
            && self.eyeCount == eyeCount
            && self.workingColorFormat == workingColorFormat
            && self.sampleCount == sampleCount
    }

    static func make(
        environment: GaussianSplatResourceEnvironment,
        width: Int,
        height: Int,
        eyeCount: Int
    ) throws -> GaussianSplatPostResources {
        try GaussianSplatPostGPUFormat.validateLayout()
        let device = environment.device
        let depthFormat = environment.depthFormat
        let stencilFormat = environment.stencilFormat
        let sampleCount = environment.sampleCount
        let maxVertexAmplificationCount = environment.maxVertexAmplificationCount
        // Deliberate pass-through of the layer's native drawable colour format.
        let workingFormat = environment.colorFormat
        let hdr = GaussianSplatPostFormat.isHDRWorkingFormat(workingFormat)
        let resolvedSampleCount = max(1, sampleCount)
        let resolvedEyes = max(1, eyeCount)

        let library: MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
        } catch {
            throw GaussianSplatPostResourcesError.shaderLibraryUnavailable(
                error.localizedDescription
            )
        }
        guard let vertexFunction = library.makeFunction(name: "postFullscreenVertex") else {
            throw GaussianSplatPostResourcesError.shaderFunctionMissing(
                "postFullscreenVertex"
            )
        }
        guard let bloomFragment = library.makeFunction(name: "postBloomFragment") else {
            throw GaussianSplatPostResourcesError.shaderFunctionMissing(
                "postBloomFragment"
            )
        }
        guard let compositeFragment = library.makeFunction(name: "postCompositeFragment") else {
            throw GaussianSplatPostResourcesError.shaderFunctionMissing(
                "postCompositeFragment"
            )
        }

        let maxAmp = max(1, maxVertexAmplificationCount)

        let bloomPipeline: MTLRenderPipelineState
        do {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = "GaussianSplatPostBloom"
            descriptor.vertexFunction = vertexFunction
            descriptor.fragmentFunction = bloomFragment
            descriptor.inputPrimitiveTopology = .triangle
            descriptor.colorAttachments[0].pixelFormat = workingFormat
            descriptor.rasterSampleCount = 1
            descriptor.maxVertexAmplificationCount = maxAmp
            bloomPipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            throw GaussianSplatPostResourcesError.pipelineFailed(
                "bloom",
                error.localizedDescription
            )
        }

        let compositePipeline: MTLRenderPipelineState
        do {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.label = "GaussianSplatPostComposite"
            descriptor.vertexFunction = vertexFunction
            descriptor.fragmentFunction = compositeFragment
            descriptor.inputPrimitiveTopology = .triangle
            descriptor.colorAttachments[0].pixelFormat = environment.colorFormat
            descriptor.depthAttachmentPixelFormat = depthFormat
            descriptor.stencilAttachmentPixelFormat = stencilFormat
            descriptor.rasterSampleCount = resolvedSampleCount
            descriptor.maxVertexAmplificationCount = maxAmp
            let attachment = descriptor.colorAttachments[0]!
            attachment.isBlendingEnabled = false
            compositePipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            throw GaussianSplatPostResourcesError.pipelineFailed(
                "composite",
                error.localizedDescription
            )
        }

        let colorUsage: MTLTextureUsage = [.renderTarget, .shaderRead]
        guard let sceneColor = makeArrayTexture(
            device: device,
            name: "post.sceneColor",
            format: workingFormat,
            width: width,
            height: height,
            arrayLength: resolvedEyes,
            usage: colorUsage,
            storageMode: .private
        ) else {
            throw GaussianSplatPostResourcesError.textureAllocationFailed("sceneColor")
        }
        guard let sceneDepth = makeArrayTexture(
            device: device,
            name: "post.sceneDepth",
            format: depthFormat,
            width: width,
            height: height,
            arrayLength: resolvedEyes,
            usage: [.renderTarget, .shaderRead],
            storageMode: .private
        ) else {
            throw GaussianSplatPostResourcesError.textureAllocationFailed("sceneDepth")
        }

        let combinedDepthStencil = stencilFormat != .invalid && depthFormat == stencilFormat
        var sceneStencil: MTLTexture?
        var aliasesDepthAsStencil = false
        if combinedDepthStencil {
            sceneStencil = sceneDepth
            aliasesDepthAsStencil = true
        } else if stencilFormat != .invalid {
            guard let stencil = makeArrayTexture(
                device: device,
                name: "post.sceneStencil",
                format: stencilFormat,
                width: width,
                height: height,
                arrayLength: resolvedEyes,
                usage: [.renderTarget],
                storageMode: .private
            ) else {
                throw GaussianSplatPostResourcesError.textureAllocationFailed("sceneStencil")
            }
            sceneStencil = stencil
        }

        var msaaColor: MTLTexture?
        var msaaDepth: MTLTexture?
        var msaaStencil: MTLTexture?
        if resolvedSampleCount > 1 {
            guard let color = GaussianSplatMultisampleTexture.make(
                device: device,
                name: "post.msaaColor",
                format: workingFormat,
                width: width,
                height: height,
                arrayLength: resolvedEyes,
                sampleCount: resolvedSampleCount
            ) else {
                throw GaussianSplatPostResourcesError.textureAllocationFailed("msaaColor")
            }
            guard let depth = GaussianSplatMultisampleTexture.make(
                device: device,
                name: "post.msaaDepth",
                format: depthFormat,
                width: width,
                height: height,
                arrayLength: resolvedEyes,
                sampleCount: resolvedSampleCount
            ) else {
                throw GaussianSplatPostResourcesError.textureAllocationFailed("msaaDepth")
            }
            msaaColor = color
            msaaDepth = depth
            if stencilFormat != .invalid {
                if combinedDepthStencil {
                    // Combined depth/stencil formats use the same multisample
                    // texture as both attachments (never allocate a duplicate).
                    msaaStencil = depth
                } else {
                    guard let stencil = GaussianSplatMultisampleTexture.make(
                        device: device,
                        name: "post.msaaStencil",
                        format: stencilFormat,
                        width: width,
                        height: height,
                        arrayLength: resolvedEyes,
                        sampleCount: resolvedSampleCount
                    ) else {
                        throw GaussianSplatPostResourcesError.textureAllocationFailed(
                            "msaaStencil"
                        )
                    }
                    msaaStencil = stencil
                }
            }
        }

        var bloomLevels: [MTLTexture] = []
        bloomLevels.reserveCapacity(bloomLevelCount)
        var bloomWidth = width
        var bloomHeight = height
        for level in 0..<bloomLevelCount {
            bloomWidth = max(1, bloomWidth / 2)
            bloomHeight = max(1, bloomHeight / 2)
            guard let texture = makeArrayTexture(
                device: device,
                name: "post.bloom\(level)",
                format: workingFormat,
                width: bloomWidth,
                height: bloomHeight,
                arrayLength: resolvedEyes,
                usage: colorUsage,
                storageMode: .private
            ) else {
                throw GaussianSplatPostResourcesError.textureAllocationFailed(
                    "bloom\(level)"
                )
            }
            bloomLevels.append(texture)
        }

        return GaussianSplatPostResources(
            width: width,
            height: height,
            eyeCount: resolvedEyes,
            workingColorFormat: workingFormat,
            isHDR: hdr,
            sampleCount: resolvedSampleCount,
            sceneColor: sceneColor,
            sceneDepth: sceneDepth,
            sceneStencil: sceneStencil,
            aliasesDepthAsStencil: aliasesDepthAsStencil,
            msaaColor: msaaColor,
            msaaDepth: msaaDepth,
            msaaStencil: msaaStencil,
            bloomLevels: bloomLevels,
            bloomPipeline: bloomPipeline,
            compositePipeline: compositePipeline
        )
    }

    private static func makeArrayTexture(
        device: MTLDevice,
        name: String,
        format: MTLPixelFormat,
        width: Int,
        height: Int,
        arrayLength: Int,
        usage: MTLTextureUsage,
        storageMode: MTLStorageMode
    ) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = format
        descriptor.width = max(1, width)
        descriptor.height = max(1, height)
        descriptor.arrayLength = max(1, arrayLength)
        descriptor.mipmapLevelCount = 1
        descriptor.usage = usage
        descriptor.storageMode = storageMode
        let texture = device.makeTexture(descriptor: descriptor)
        texture?.label = name
        return texture
    }
}
