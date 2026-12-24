import CompositorServices
import Foundation
import GaussianSplatCore
import Metal

/// Metal pipeline/state bundle created once per render session.
final class GaussianSplatMetalResources {
    let usesPortalMask: Bool
    let portalStencilFormat: MTLPixelFormat
    let pipelineStencilFormat: MTLPixelFormat
    let pipelineSampleCount: Int
    let amplificationAvailable: Bool
    let renderLayout: GaussianSplatRenderLayout
    let resourceEnvironment: GaussianSplatResourceEnvironment

    let splatPipeline: MTLRenderPipelineState
    let depthState: MTLDepthStencilState
    let depthWriteState: MTLDepthStencilState
    let constantDepthState: MTLDepthStencilState
    /// Depth-tested, non-writing state for mesh materials with
    /// `.testNoWrite` depth mode (greater compare, portal stencil equal).
    let meshDepthTestNoWriteState: MTLDepthStencilState
    let constantDepthPipeline: MTLRenderPipelineState?
    let hudPipeline: MTLRenderPipelineState?
    let quadIndexBuffer: MTLBuffer

    private init(
        usesPortalMask: Bool,
        portalStencilFormat: MTLPixelFormat,
        pipelineStencilFormat: MTLPixelFormat,
        pipelineSampleCount: Int,
        amplificationAvailable: Bool,
        renderLayout: GaussianSplatRenderLayout,
        resourceEnvironment: GaussianSplatResourceEnvironment,
        splatPipeline: MTLRenderPipelineState,
        depthState: MTLDepthStencilState,
        depthWriteState: MTLDepthStencilState,
        constantDepthState: MTLDepthStencilState,
        meshDepthTestNoWriteState: MTLDepthStencilState,
        constantDepthPipeline: MTLRenderPipelineState?,
        hudPipeline: MTLRenderPipelineState?,
        quadIndexBuffer: MTLBuffer
    ) {
        self.usesPortalMask = usesPortalMask
        self.portalStencilFormat = portalStencilFormat
        self.pipelineStencilFormat = pipelineStencilFormat
        self.pipelineSampleCount = pipelineSampleCount
        self.amplificationAvailable = amplificationAvailable
        self.renderLayout = renderLayout
        self.resourceEnvironment = resourceEnvironment
        self.splatPipeline = splatPipeline
        self.depthState = depthState
        self.depthWriteState = depthWriteState
        self.constantDepthState = constantDepthState
        self.meshDepthTestNoWriteState = meshDepthTestNoWriteState
        self.constantDepthPipeline = constantDepthPipeline
        self.hudPipeline = hudPipeline
        self.quadIndexBuffer = quadIndexBuffer
    }

    static func make(layerRenderer: LayerRenderer) throws -> GaussianSplatMetalResources {
        SplatGPUFormat.validateLayout()
        let device = layerRenderer.device
        let configuration = layerRenderer.configuration
        let portalStencilFormat = configuration.drawableRenderContextStencilFormat
        let usesPortalMask = configuration.layout == .layered
            && portalStencilFormat != .invalid
        let pipelineStencilFormat: MTLPixelFormat = usesPortalMask
            ? portalStencilFormat
            : .invalid
        let pipelineSampleCount = usesPortalMask
            ? max(1, configuration.drawableRenderContextRasterSampleCount)
            : 1

        let library: MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
        } catch {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "shader library unavailable: \(error.localizedDescription)"
            )
        }
        guard let vertex = library.makeFunction(name: "splatVertex"),
              let fragment = library.makeFunction(name: "splatFragment") else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "splat shader functions not found"
            )
        }

        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertex
        descriptor.fragmentFunction = fragment
        descriptor.inputPrimitiveTopology = .triangle
        descriptor.colorAttachments[0].pixelFormat = configuration.colorFormat
        descriptor.depthAttachmentPixelFormat = configuration.depthFormat
        descriptor.stencilAttachmentPixelFormat = pipelineStencilFormat
        descriptor.rasterSampleCount = pipelineSampleCount
        descriptor.maxVertexAmplificationCount = layerRenderer.properties.viewCount

        let attachment = descriptor.colorAttachments[0]!
        attachment.isBlendingEnabled = true
        attachment.rgbBlendOperation = .add
        attachment.alphaBlendOperation = .add
        attachment.sourceRGBBlendFactor = .one
        attachment.destinationRGBBlendFactor = .oneMinusSourceAlpha
        attachment.sourceAlphaBlendFactor = .one
        attachment.destinationAlphaBlendFactor = .oneMinusSourceAlpha

        var amplificationAvailable = true
        let splatPipeline: MTLRenderPipelineState
        do {
            splatPipeline = try device.makeRenderPipelineState(descriptor: descriptor)
        } catch {
            descriptor.maxVertexAmplificationCount = 1
            do {
                splatPipeline = try device.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "splat pipeline failed: \(error.localizedDescription)"
                )
            }
            amplificationAvailable = false
        }

        let constantDepthPipeline: MTLRenderPipelineState?
        if let constantVertex = library.makeFunction(name: "constantDepthVertex"),
           let constantFragment = library.makeFunction(name: "constantDepthFragment") {
            let constantDescriptor = MTLRenderPipelineDescriptor()
            constantDescriptor.vertexFunction = constantVertex
            constantDescriptor.fragmentFunction = constantFragment
            constantDescriptor.inputPrimitiveTopology = .triangle
            constantDescriptor.colorAttachments[0].pixelFormat = configuration.colorFormat
            constantDescriptor.colorAttachments[0].writeMask = []
            constantDescriptor.depthAttachmentPixelFormat = configuration.depthFormat
            constantDescriptor.stencilAttachmentPixelFormat = pipelineStencilFormat
            constantDescriptor.rasterSampleCount = pipelineSampleCount
            constantDescriptor.maxVertexAmplificationCount =
                amplificationAvailable ? layerRenderer.properties.viewCount : 1
            constantDepthPipeline = try? device.makeRenderPipelineState(
                descriptor: constantDescriptor
            )
        } else {
            constantDepthPipeline = nil
        }

        let hudPipeline: MTLRenderPipelineState?
        if let hudVertex = library.makeFunction(name: "gaussianSplatHUDVertex"),
           let hudFragment = library.makeFunction(name: "gaussianSplatHUDFragment") {
            let hudDescriptor = MTLRenderPipelineDescriptor()
            hudDescriptor.vertexFunction = hudVertex
            hudDescriptor.fragmentFunction = hudFragment
            hudDescriptor.inputPrimitiveTopology = .triangle
            hudDescriptor.colorAttachments[0].pixelFormat = configuration.colorFormat
            hudDescriptor.depthAttachmentPixelFormat = configuration.depthFormat
            hudDescriptor.stencilAttachmentPixelFormat = pipelineStencilFormat
            hudDescriptor.rasterSampleCount = pipelineSampleCount
            hudDescriptor.maxVertexAmplificationCount =
                amplificationAvailable ? layerRenderer.properties.viewCount : 1
            let hudAttachment = hudDescriptor.colorAttachments[0]!
            hudAttachment.isBlendingEnabled = true
            hudAttachment.rgbBlendOperation = .add
            hudAttachment.alphaBlendOperation = .add
            hudAttachment.sourceRGBBlendFactor = .sourceAlpha
            hudAttachment.destinationRGBBlendFactor = .oneMinusSourceAlpha
            hudAttachment.sourceAlphaBlendFactor = .one
            hudAttachment.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            hudPipeline = try? device.makeRenderPipelineState(descriptor: hudDescriptor)
        } else {
            hudPipeline = nil
        }

        let portalStencil: MTLStencilDescriptor? = {
            guard usesPortalMask else { return nil }
            let stencil = MTLStencilDescriptor()
            stencil.stencilCompareFunction = .equal
            stencil.stencilFailureOperation = .keep
            stencil.depthFailureOperation = .keep
            stencil.depthStencilPassOperation = .keep
            return stencil
        }()

        let colorDepth = MTLDepthStencilDescriptor()
        // Color splats never occlude each other; the depth plane owns depth.
        colorDepth.depthCompareFunction = .always
        colorDepth.isDepthWriteEnabled = false
        colorDepth.frontFaceStencil = portalStencil
        colorDepth.backFaceStencil = portalStencil
        guard let depthState = device.makeDepthStencilState(descriptor: colorDepth) else {
            throw GaussianSplatRenderError.metalInitializationFailed("depth state allocation failed")
        }

        let fallbackDepth = MTLDepthStencilDescriptor()
        fallbackDepth.depthCompareFunction = .always
        fallbackDepth.isDepthWriteEnabled = true
        fallbackDepth.frontFaceStencil = portalStencil
        fallbackDepth.backFaceStencil = portalStencil
        guard let depthWriteState = device.makeDepthStencilState(descriptor: fallbackDepth) else {
            throw GaussianSplatRenderError.metalInitializationFailed("depth state allocation failed")
        }

        let constantDepth = MTLDepthStencilDescriptor()
        constantDepth.depthCompareFunction = .greater
        constantDepth.isDepthWriteEnabled = true
        constantDepth.frontFaceStencil = portalStencil
        constantDepth.backFaceStencil = portalStencil
        guard let constantDepthState = device.makeDepthStencilState(descriptor: constantDepth) else {
            throw GaussianSplatRenderError.metalInitializationFailed("depth state allocation failed")
        }

        let meshDepthTest = MTLDepthStencilDescriptor()
        meshDepthTest.depthCompareFunction = .greater
        meshDepthTest.isDepthWriteEnabled = false
        meshDepthTest.frontFaceStencil = portalStencil
        meshDepthTest.backFaceStencil = portalStencil
        guard let meshDepthTestNoWriteState = device.makeDepthStencilState(descriptor: meshDepthTest) else {
            throw GaussianSplatRenderError.metalInitializationFailed("depth state allocation failed")
        }

        // Corner order: 0=(-1,-1), 1=(-1,+1), 2=(+1,-1), 3=(+1,+1).
        let indexedSplatCount = 1024
        var quadIndices = [UInt32](repeating: 0, count: indexedSplatCount * 6)
        for quad in 0..<indexedSplatCount {
            let vertex = UInt32(quad * 4)
            let base = quad * 6
            quadIndices[base + 0] = vertex + 0
            quadIndices[base + 1] = vertex + 1
            quadIndices[base + 2] = vertex + 2
            quadIndices[base + 3] = vertex + 1
            quadIndices[base + 4] = vertex + 2
            quadIndices[base + 5] = vertex + 3
        }
        guard let quadIndexBuffer = device.makeBuffer(
            bytes: quadIndices,
            length: quadIndices.count * MemoryLayout<UInt32>.stride,
            options: .storageModeShared
        ) else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "quad index buffer allocation failed"
            )
        }

        let renderLayout = GaussianSplatRenderLayout(
            kind: configuration.layout == .layered ? .layered : .dedicated,
            usesPortalStencil: usesPortalMask,
            isFoveated: configuration.isFoveationEnabled,
            eyeCount: max(1, layerRenderer.properties.viewCount)
        )

        let resourceEnvironment = GaussianSplatResourceEnvironment(
            device: device,
            colorFormat: configuration.colorFormat,
            depthFormat: configuration.depthFormat,
            stencilFormat: pipelineStencilFormat,
            sampleCount: pipelineSampleCount,
            maxVertexAmplificationCount: amplificationAvailable
                ? layerRenderer.properties.viewCount
                : 1
        )

        return GaussianSplatMetalResources(
            usesPortalMask: usesPortalMask,
            portalStencilFormat: portalStencilFormat,
            pipelineStencilFormat: pipelineStencilFormat,
            pipelineSampleCount: pipelineSampleCount,
            amplificationAvailable: amplificationAvailable,
            renderLayout: renderLayout,
            resourceEnvironment: resourceEnvironment,
            splatPipeline: splatPipeline,
            depthState: depthState,
            depthWriteState: depthWriteState,
            constantDepthState: constantDepthState,
            meshDepthTestNoWriteState: meshDepthTestNoWriteState,
            constantDepthPipeline: constantDepthPipeline,
            hudPipeline: hudPipeline,
            quadIndexBuffer: quadIndexBuffer
        )
    }

}
