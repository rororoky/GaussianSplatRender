import CompositorServices
import Foundation
import GaussianSplatCore
import Metal
import simd

/// Strong references that keep GPU resources alive until the command buffer
/// completes. Captured by the renderer's completion handler.
final class GaussianSplatFrameRetention: @unchecked Sendable {
    let frame: SplatFrame?
    var portalStencilTexture: MTLTexture?
    var portalContext: LayerRenderer.Drawable.RenderContext?
    var msaaColor: MTLTexture?
    var msaaDepth: MTLTexture?
    var msaaStencil: MTLTexture?
    var meshResources: GaussianSplatMeshResources?
    var postResources: GaussianSplatPostResources?

    init(frame: SplatFrame?) {
        self.frame = frame
    }
}

struct GaussianSplatFrameEncodeRequest {
    let commandBuffer: MTLCommandBuffer
    let drawable: LayerRenderer.Drawable
    let views: [LayerRenderer.Drawable.View]
    let frame: SplatFrame?
    let uniforms: [GaussianSplatUniforms]
    let eyeContexts: [GaussianSplatEyeContext]
    let activeEffects: [any GaussianSplatEffect]
    let unsplitDepthEffects: [any GaussianSplatEffect]
    let depthSplitEntries: [DepthSplitEntry]
    let drawDepthPlane: Bool
    let planeDepths: [Float]
    /// Scene-local to world transform for the current frame.
    let model: simd_float4x4
    /// Effective Mesh-layer animation time in seconds (0 when Mesh animation
    /// is disabled) for UV scroll, vertex sway and emissive pulse.
    let time: Float
    /// Validated scene-local GMSL v2/v3 key-light direction (toward the light).
    let styleLightDirection: SIMD3<Float>
    /// Validated lightweight post configuration for this frame.
    let post: GaussianSplatPostConfiguration
    let retention: GaussianSplatFrameRetention
}

/// Encodes the layered/dedicated splat passes, depth proxy, app effects,
/// scene-depth splits and HUD into a command buffer.
final class GaussianSplatFrameEncoder {
    private let layerRenderer: LayerRenderer
    private let resources: GaussianSplatMetalResources
    private let hud: GaussianSplatHUDOverlay
    private let meshResources: GaussianSplatMeshResources?
    private let logger: SplatLogger
    private let indexedSplatCount = 1024
    /// Portal mask stencil value written by `drawMaskOnStencilAttachment` and
    /// compared with `.equal` by portal depth states in every layered pass.
    private static let portalStencilValue: UInt8 = 200

    private var portalStencilTextures: [LayerRenderer.Drawable.Target: MTLTexture] = [:]
    private var frameResidencySets: [MTLResidencySet] = []
    private var frameResidencyIndex = 0
    private var postResources: GaussianSplatPostResources?
    private var postSetupFailed = false
    private var postUnsupportedLayoutLogged = false

    init(
        layerRenderer: LayerRenderer,
        resources: GaussianSplatMetalResources,
        hud: GaussianSplatHUDOverlay,
        meshResources: GaussianSplatMeshResources? = nil,
        logger: SplatLogger
    ) {
        self.layerRenderer = layerRenderer
        self.resources = resources
        self.hud = hud
        self.meshResources = meshResources
        self.logger = logger
        #if !targetEnvironment(simulator)
        if layerRenderer.configuration.layout == .layered {
            let residencyDescriptor = MTLResidencySetDescriptor()
            residencyDescriptor.initialCapacity = 2
            frameResidencySets = (0..<3).compactMap { _ in
                try? layerRenderer.device.makeResidencySet(descriptor: residencyDescriptor)
            }
        }
        #endif
    }

    func encode(_ request: GaussianSplatFrameEncodeRequest) {
        request.retention.meshResources = meshResources
        let drawable = request.drawable
        let views = request.views
        guard let firstView = views.first else { return }
        let firstTextureIndex = Int(firstView.textureMap.textureIndex)
        guard firstTextureIndex >= 0,
              firstTextureIndex < drawable.colorTextures.count else {
            logger.error("frame has no usable color texture")
            return
        }

        var frameResidencySet: MTLResidencySet?
        if !frameResidencySets.isEmpty {
            frameResidencyIndex = (frameResidencyIndex + 1) % frameResidencySets.count
            let set = frameResidencySets[frameResidencyIndex]
            set.removeAllAllocations()
            set.commit()
            request.commandBuffer.useResidencySet(set)
            frameResidencySet = set
        }

        let firstColor = drawable.colorTextures[firstTextureIndex]
        let sharedTexture = views.allSatisfy {
            Int($0.textureMap.textureIndex) == firstTextureIndex
        }
        let depthTexture: MTLTexture? = firstTextureIndex < drawable.depthTextures.count
            ? drawable.depthTextures[firstTextureIndex]
            : nil
        let depthCoversViews = depthTexture == nil
            || (depthTexture?.arrayLength ?? 1) >= views.count
        let usesLayered = layerRenderer.configuration.layout == .layered
            && resources.amplificationAvailable
            && views.count >= 1
            && views.count == layerRenderer.properties.viewCount
            && sharedTexture
            && firstColor.arrayLength >= views.count
            && depthCoversViews

        if request.post.isEnabled && !usesLayered && !postUnsupportedLayoutLogged {
            postUnsupportedLayoutLogged = true
            logger.warning("post skipped: dedicated layout supports layered/progressive only")
        }
        if usesLayered {
            encodeLayered(
                request,
                firstColor: firstColor,
                depthTexture: depthTexture,
                frameResidencySet: frameResidencySet
            )
        } else {
            encodeDedicated(request)
        }
    }

    // MARK: - Layered / progressive path

    private func encodeLayered(
        _ request: GaussianSplatFrameEncodeRequest,
        firstColor: MTLTexture,
        depthTexture: MTLTexture?,
        frameResidencySet: MTLResidencySet?
    ) {
        if request.post.isEnabled, !postSetupFailed {
            // Deliberately keep the layer's native drawable colour format so
            // scene pipelines compiled for the drawable stay valid.
            let workingFormat = layerRenderer.configuration.colorFormat
            if let existing = postResources,
               existing.matches(
                   width: firstColor.width,
                   height: firstColor.height,
                   eyeCount: request.views.count,
                   workingColorFormat: workingFormat,
                   sampleCount: resources.pipelineSampleCount
               ) {
                encodeLayeredPost(
                    request,
                    firstColor: firstColor,
                    depthTexture: depthTexture,
                    post: existing,
                    frameResidencySet: frameResidencySet
                )
                return
            }
            do {
                let created = try GaussianSplatPostResources.make(
                    environment: resources.resourceEnvironment,
                    width: firstColor.width,
                    height: firstColor.height,
                    eyeCount: request.views.count
                )
                postResources = created
                request.retention.postResources = created
                logger.info(
                    "post enabled workingFormat=\(created.workingColorFormat.rawValue) hdr=\(created.isHDR) size=\(created.width)x\(created.height) eyes=\(created.eyeCount) samples=\(created.sampleCount) bloomLevels=\(created.bloomLevels.count)"
                )
                encodeLayeredPost(
                    request,
                    firstColor: firstColor,
                    depthTexture: depthTexture,
                    post: created,
                    frameResidencySet: frameResidencySet
                )
                return
            } catch {
                postSetupFailed = true
                logger.error(
                    "post setup failed: \(error.localizedDescription); using direct layered path"
                )
            }
        }
        encodeLayeredDirect(
            request,
            firstColor: firstColor,
            depthTexture: depthTexture,
            frameResidencySet: frameResidencySet
        )
    }

    private func makePortalStencilTexture(
        drawable: LayerRenderer.Drawable,
        firstColor: MTLTexture,
        viewsCount: Int,
        device: MTLDevice
    ) -> MTLTexture? {
        if let existing = portalStencilTextures[drawable.target],
           existing.width == firstColor.width,
           existing.height == firstColor.height,
           existing.arrayLength == viewsCount {
            return existing
        }
        let descriptor = MTLTextureDescriptor()
        descriptor.textureType = .type2DArray
        descriptor.pixelFormat = resources.portalStencilFormat
        descriptor.width = firstColor.width
        descriptor.height = firstColor.height
        descriptor.arrayLength = viewsCount
        descriptor.mipmapLevelCount = 1
        descriptor.usage = [.renderTarget]
        descriptor.storageMode = .private
        let created = device.makeTexture(descriptor: descriptor)
        if let created {
            portalStencilTextures[drawable.target] = created
        }
        return created
    }

    // MARK: - Layered post path

    private func encodeLayeredPost(
        _ request: GaussianSplatFrameEncodeRequest,
        firstColor: MTLTexture,
        depthTexture: MTLTexture?,
        post: GaussianSplatPostResources,
        frameResidencySet: MTLResidencySet?
    ) {
        let commandBuffer = request.commandBuffer
        let drawable = request.drawable
        let views = request.views
        let device = layerRenderer.device
        request.retention.postResources = post
        let useMSAA = post.sampleCount > 1

        var compositeStencil: MTLTexture?
        if resources.usesPortalMask {
            if let msaaStencil = post.msaaStencil {
                compositeStencil = msaaStencil
            } else if resources.portalStencilFormat == .stencil8 {
                guard let stencil = makePortalStencilTexture(
                    drawable: drawable,
                    firstColor: firstColor,
                    viewsCount: views.count,
                    device: device
                ) else {
                    logger.error("portal stencil allocation failed; skipping post composite pass")
                    return
                }
                compositeStencil = stencil
            } else {
                guard let depthTexture else {
                    logger.error("combined depth/stencil attachment missing; skipping post composite pass")
                    return
                }
                compositeStencil = depthTexture
            }
        }
        request.retention.portalStencilTexture = compositeStencil
        let portalContext: LayerRenderer.Drawable.RenderContext? = resources.usesPortalMask
            ? drawable.addRenderContext(commandBuffer: commandBuffer)
            : nil
        request.retention.portalContext = portalContext

        if let frameResidencySet {
            var allocations: [any MTLAllocation] = []
            allocations.append(contentsOf: post.residencyAllocations)
            if let meshResources {
                allocations.append(contentsOf: meshResources.residencyAllocations)
            }
            appendResidentTexture(firstColor, to: &allocations)
            if let depthTexture {
                appendResidentTexture(depthTexture, to: &allocations)
            }
            if let stencil = compositeStencil,
               stencil.pixelFormat == resources.portalStencilFormat {
                appendResidentTexture(stencil, to: &allocations)
            }
            frameResidencySet.addAllocations(allocations)
            frameResidencySet.commit()
        }

        encodePostScene(request, post: post, commandBuffer: commandBuffer)

        var bloomSource = post.sceneColor
        var sourceWidth = post.width
        var sourceHeight = post.height
        for (level, destination) in post.bloomLevels.enumerated() {
            encodePostBloom(
                request,
                source: bloomSource,
                sourceWidth: sourceWidth,
                sourceHeight: sourceHeight,
                destination: destination,
                extract: level == 0,
                threshold: request.post.bloomThreshold,
                pipeline: post.bloomPipeline,
                commandBuffer: commandBuffer
            )
            bloomSource = destination
            sourceWidth = destination.width
            sourceHeight = destination.height
        }

        let pass = MTLRenderPassDescriptor()
        configureColorAttachment(
            pass.colorAttachments[0],
            msaa: post.msaaColor,
            resolve: firstColor
        )
        if let depthTexture {
            configureDepthAttachment(
                pass.depthAttachment,
                msaa: post.msaaDepth,
                resolve: depthTexture
            )
        }
        if resources.usesPortalMask, let compositeStencil {
            pass.stencilAttachment.texture = compositeStencil
            pass.stencilAttachment.loadAction = .clear
            pass.stencilAttachment.clearStencil = 0
            pass.stencilAttachment.storeAction = (useMSAA || resources.portalStencilFormat != .stencil8)
                ? .dontCare
                : .store
        }
        // The compositor's rate map is baked into the physical layout of the
        // offscreen scene and the drawable. Like bloom, this full-screen pass
        // reads and writes physical pixels one-to-one and must not attach the
        // rate map or logical viewports, or the result is double-warped and
        // the two eyes can no longer fuse.
        pass.renderTargetArrayLength = views.count

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            logger.error("post composite encoder failed (nil)")
            return
        }
        if let portalContext {
            portalContext.drawMaskOnStencilAttachment(
                commandEncoder: encoder,
                value: Self.portalStencilValue
            )
            encoder.setStencilReferenceValue(UInt32(Self.portalStencilValue))
        }
        let physicalViewport = MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(post.width),
            height: Double(post.height),
            znear: 0,
            zfar: 1
        )
        encoder.setViewports(
            Array(repeating: physicalViewport, count: max(1, views.count))
        )
        setLayeredAmplification(encoder: encoder, eyeCount: views.count)

        var eyeUniforms = makePostCompositeEyeUniforms(request.eyeContexts)
        var colorUniforms = GaussianSplatPostColorUniforms(
            color: SIMD4<Float>(
                request.post.exposure,
                request.post.contrast,
                request.post.saturation,
                request.post.bloomIntensity
            ),
            fog: SIMD4<Float>(request.post.fogDensity, 0, 0, 0),
            fogColor: SIMD4<Float>(
                request.post.fogColor.x,
                request.post.fogColor.y,
                request.post.fogColor.z,
                0
            )
        )
        encoder.setRenderPipelineState(post.compositePipeline)
        encoder.setDepthStencilState(resources.depthState)
        encoder.setCullMode(.none)
        encoder.setFragmentBytes(
            &eyeUniforms,
            length: MemoryLayout<GaussianSplatPostCompositeEyeUniforms>.stride,
            index: 0
        )
        encoder.setFragmentBytes(
            &colorUniforms,
            length: MemoryLayout<GaussianSplatPostColorUniforms>.stride,
            index: 1
        )
        encoder.setFragmentTexture(post.sceneColor, index: 0)
        encoder.setFragmentTexture(post.sceneDepth, index: 1)
        encoder.setFragmentTexture(post.bloomLevels[0], index: 2)
        encoder.setFragmentTexture(post.bloomLevels[1], index: 3)
        encoder.setFragmentTexture(post.bloomLevels[2], index: 4)
        encoder.drawPrimitives(
            type: .triangle,
            vertexStart: 0,
            vertexCount: 3,
            instanceCount: 1
        )

        if request.drawDepthPlane, let pipeline = resources.constantDepthPipeline {
            encodeDepthPlane(
                encoder: encoder,
                pipeline: pipeline,
                state: resources.constantDepthState,
                depths: request.planeDepths
            )
        }
        // HUD is composited straight onto the drawable after post so bloom,
        // tonemapping and fog never soften or tint interface text.
        encodeHUD(
            encoder: encoder,
            views: views,
            pipeline: resources.hudPipeline,
            depthState: resources.depthWriteState,
            device: device
        )
        if let portalContext {
            portalContext.endEncoding(commandEncoder: encoder)
        } else {
            encoder.endEncoding()
        }
    }

    private func encodePostScene(
        _ request: GaussianSplatFrameEncodeRequest,
        post: GaussianSplatPostResources,
        commandBuffer: MTLCommandBuffer
    ) {
        let pass = MTLRenderPassDescriptor()
        configureColorAttachment(
            pass.colorAttachments[0],
            msaa: post.msaaColor,
            resolve: post.sceneColor
        )
        configureDepthAttachment(
            pass.depthAttachment,
            msaa: post.msaaDepth,
            resolve: post.sceneDepth
        )
        if let stencil = post.msaaStencil ?? post.sceneStencil {
            pass.stencilAttachment.texture = stencil
            pass.stencilAttachment.loadAction = .clear
            pass.stencilAttachment.clearStencil = UInt32(Self.portalStencilValue)
            pass.stencilAttachment.storeAction = (post.sampleCount > 1
                || post.sceneStencil?.pixelFormat != .stencil8) ? .dontCare : .store
        }
        pass.rasterizationRateMap = request.drawable.rasterizationRateMaps.first
        pass.renderTargetArrayLength = request.views.count

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            logger.error("post scene pass encoder failed (nil)")
            return
        }
        // Portal depth states compare stencil `.equal`; match the cleared
        // mask value so every staged scene draw (constant depth plane, Mesh
        // layers, splats) passes the stencil test in the offscreen pass.
        if resources.usesPortalMask {
            encoder.setStencilReferenceValue(UInt32(Self.portalStencilValue))
        }
        encoder.setViewports(request.views.map(\.textureMap.viewport))
        setLayeredAmplification(encoder: encoder, eyeCount: request.views.count)

        // Mirror the direct layered contract: when the constant depth proxy is
        // drawn it owns depth (`depthState` compares always and never writes),
        // so Mesh layers and splats leave the proxy depth in `sceneDepth` and
        // the composite's distance fog is evaluated at the proxy/focus plane
        // distance. With the proxy disabled splats write their own depth for
        // per-pixel fog; Mesh layers still never overwrite depth. The compositor
        // still receives a fresh constant depth proxy in the drawable pass for
        // late-latching.
        if request.drawDepthPlane, let pipeline = resources.constantDepthPipeline {
            encodeDepthPlane(
                encoder: encoder,
                pipeline: pipeline,
                state: resources.constantDepthState,
                depths: request.planeDepths
            )
        }
        let meshDepthState = resources.depthState
        let splatDepthState = request.drawDepthPlane
            ? resources.depthState
            : resources.depthWriteState
        encodeMeshLayersLayered(
            encoder: encoder,
            stage: .background,
            request: request,
            depthState: meshDepthState
        )
        for effect in request.activeEffects where effect.placement == .background {
            effect.encodeLayeredDraw(encoder: encoder, eyes: request.eyeContexts)
        }
        for effect in request.unsplitDepthEffects {
            effect.encodeLayeredDraw(encoder: encoder, eyes: request.eyeContexts)
        }
        encodeSplatStreamLayered(
            encoder: encoder,
            request: request,
            splatDepthState: splatDepthState
        )
        encodeMeshLayersLayered(
            encoder: encoder,
            stage: .foreground,
            request: request,
            depthState: meshDepthState
        )
        for effect in request.activeEffects where effect.placement == .foreground {
            effect.encodeLayeredDraw(encoder: encoder, eyes: request.eyeContexts)
        }
        encoder.endEncoding()
    }

    private func encodePostBloom(
        _ request: GaussianSplatFrameEncodeRequest,
        source: MTLTexture,
        sourceWidth: Int,
        sourceHeight: Int,
        destination: MTLTexture,
        extract: Bool,
        threshold: Float,
        pipeline: MTLRenderPipelineState,
        commandBuffer: MTLCommandBuffer
    ) {
        let viewsCount = request.views.count
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = destination
        pass.colorAttachments[0].loadAction = .dontCare
        pass.colorAttachments[0].storeAction = .store
        pass.renderTargetArrayLength = viewsCount
        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            logger.error("post bloom encoder failed (nil)")
            return
        }
        let viewport = MTLViewport(
            originX: 0,
            originY: 0,
            width: Double(destination.width),
            height: Double(destination.height),
            znear: 0,
            zfar: 1
        )
        encoder.setViewports(Array(repeating: viewport, count: max(1, viewsCount)))
        setLayeredAmplification(encoder: encoder, eyeCount: viewsCount)
        var uniforms = GaussianSplatPostBloomUniforms(
            params: SIMD4<Float>(
                threshold,
                extract ? 1 : 0,
                1.0 / Float(max(sourceWidth, 1)),
                1.0 / Float(max(sourceHeight, 1))
            )
        )
        encoder.setRenderPipelineState(pipeline)
        encoder.setFragmentBytes(
            &uniforms,
            length: MemoryLayout<GaussianSplatPostBloomUniforms>.stride,
            index: 0
        )
        encoder.setFragmentTexture(source, index: 0)
        encoder.drawPrimitives(
            type: .triangle,
            vertexStart: 0,
            vertexCount: 3,
            instanceCount: 1
        )
        encoder.endEncoding()
    }

    private func makePostCompositeEyeUniforms(
        _ eyes: [GaussianSplatEyeContext]
    ) -> GaussianSplatPostCompositeEyeUniforms {
        func eyeUniform(_ eye: GaussianSplatEyeContext) -> GaussianSplatPostEyeUniforms {
            GaussianSplatPostEyeUniforms(
                inverseViewProjection: simd_inverse(eye.viewProjection),
                cameraWorld: eye.cameraWorld
            )
        }
        let first = eyes.first.map(eyeUniform)
            ?? GaussianSplatPostEyeUniforms(
                inverseViewProjection: matrix_identity_float4x4,
                cameraWorld: SIMD4<Float>(0, 0, 0, 1)
            )
        let second = eyes.count > 1 ? eyeUniform(eyes[1]) : first
        return GaussianSplatPostCompositeEyeUniforms(eye0: first, eye1: second)
    }

    // MARK: - Layered direct path

    private func encodeLayeredDirect(
        _ request: GaussianSplatFrameEncodeRequest,
        firstColor: MTLTexture,
        depthTexture: MTLTexture?,
        frameResidencySet: MTLResidencySet?
    ) {
        let commandBuffer = request.commandBuffer
        let drawable = request.drawable
        let views = request.views
        let device = layerRenderer.device

        let useMSAA = resources.usesPortalMask && resources.pipelineSampleCount > 1
        if useMSAA {
            request.retention.msaaColor = GaussianSplatMultisampleTexture.make(
                device: device,
                name: "direct.msaaColor",
                format: layerRenderer.configuration.colorFormat,
                width: firstColor.width,
                height: firstColor.height,
                arrayLength: views.count,
                sampleCount: resources.pipelineSampleCount
            )
            let depth = GaussianSplatMultisampleTexture.make(
                device: device,
                name: "direct.msaaDepth",
                format: layerRenderer.configuration.depthFormat,
                width: firstColor.width,
                height: firstColor.height,
                arrayLength: views.count,
                sampleCount: resources.pipelineSampleCount
            )
            request.retention.msaaDepth = depth
            if resources.portalStencilFormat == layerRenderer.configuration.depthFormat {
                // Combined depth/stencil format: one MSAA texture serves both.
                request.retention.msaaStencil = depth
            } else {
                request.retention.msaaStencil = GaussianSplatMultisampleTexture.make(
                    device: device,
                    name: "direct.msaaStencil",
                    format: resources.portalStencilFormat,
                    width: firstColor.width,
                    height: firstColor.height,
                    arrayLength: views.count,
                    sampleCount: resources.pipelineSampleCount
                )
            }
        }

        let pass = MTLRenderPassDescriptor()
        configureColorAttachment(
            pass.colorAttachments[0],
            msaa: request.retention.msaaColor,
            resolve: firstColor
        )
        if let depthTexture {
            configureDepthAttachment(
                pass.depthAttachment,
                msaa: request.retention.msaaDepth,
                resolve: depthTexture
            )
        }
        if resources.usesPortalMask {
            let stencilTexture: MTLTexture
            if let msaaStencil = request.retention.msaaStencil {
                stencilTexture = msaaStencil
            } else if resources.portalStencilFormat == .stencil8 {
                guard let stencil = makePortalStencilTexture(
                    drawable: drawable,
                    firstColor: firstColor,
                    viewsCount: views.count,
                    device: device
                ) else {
                    logger.error("portal stencil allocation failed; skipping layered pass")
                    return
                }
                stencilTexture = stencil
            } else {
                guard let depthTexture else {
                    logger.error("combined depth/stencil attachment missing; skipping layered pass")
                    return
                }
                stencilTexture = depthTexture
            }
            request.retention.portalStencilTexture = stencilTexture
            pass.stencilAttachment.texture = stencilTexture
            pass.stencilAttachment.loadAction = .clear
            pass.stencilAttachment.clearStencil = 0
            pass.stencilAttachment.storeAction = (useMSAA || resources.portalStencilFormat != .stencil8)
                ? .dontCare
                : .store
        }
        let portalContext: LayerRenderer.Drawable.RenderContext? = resources.usesPortalMask
            ? drawable.addRenderContext(commandBuffer: commandBuffer)
            : nil
        request.retention.portalContext = portalContext
        pass.rasterizationRateMap = drawable.rasterizationRateMaps.first
        pass.renderTargetArrayLength = views.count

        if let frameResidencySet {
            var allocations: [any MTLAllocation] = []
            appendResidentTexture(firstColor, to: &allocations)
            if let depthTexture {
                appendResidentTexture(depthTexture, to: &allocations)
            }
            if let stencil = request.retention.portalStencilTexture,
               stencil.pixelFormat == resources.portalStencilFormat {
                appendResidentTexture(stencil, to: &allocations)
            }
            if let meshResources {
                allocations.append(contentsOf: meshResources.residencyAllocations)
            }
            frameResidencySet.addAllocations(allocations)
            frameResidencySet.commit()
        }

        guard let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) else {
            if resources.usesPortalMask {
                logger.error("portal pass encoder failed (nil)")
            }
            return
        }

        if let portalContext {
            portalContext.drawMaskOnStencilAttachment(
                commandEncoder: encoder,
                value: Self.portalStencilValue
            )
            encoder.setStencilReferenceValue(UInt32(Self.portalStencilValue))
        }
        encoder.setViewports(views.map(\.textureMap.viewport))
        // Match the Apple progressive template: the vertex shaders select
        // per-eye uniforms with amplification_id and let the amplification
        // view mapping route each pass to its own viewport/render-target slice.
        setLayeredAmplification(encoder: encoder, eyeCount: views.count)

        let splatDepthState = request.drawDepthPlane
            ? resources.depthState
            : resources.depthWriteState

        if request.drawDepthPlane, let pipeline = resources.constantDepthPipeline {
            encodeDepthPlane(
                encoder: encoder,
                pipeline: pipeline,
                state: resources.constantDepthState,
                depths: request.planeDepths
            )
        }
        // Fixed staged order: backgroundMesh -> backdrop effects ->
        // subject splats -> foregroundMesh -> foreground effects/overlays ->
        // HUD. Mesh draws use the portal-equal depth state and never
        // interleave depth with the splat stream.
        encodeMeshLayersLayered(
            encoder: encoder,
            stage: .background,
            request: request,
            depthState: resources.depthState
        )
        for effect in request.activeEffects where effect.placement == .background {
            effect.encodeLayeredDraw(
                encoder: encoder,
                eyes: request.eyeContexts
            )
        }
        // Scene-depth effects without a split point fall back to the
        // pre-splat position, mirroring the dedicated layout.
        for effect in request.unsplitDepthEffects {
            effect.encodeLayeredDraw(
                encoder: encoder,
                eyes: request.eyeContexts
            )
        }

        encodeSplatStreamLayered(
            encoder: encoder,
            request: request,
            splatDepthState: splatDepthState
        )

        encodeMeshLayersLayered(
            encoder: encoder,
            stage: .foreground,
            request: request,
            depthState: resources.depthState
        )
        for effect in request.activeEffects where effect.placement == .foreground {
            effect.encodeLayeredDraw(
                encoder: encoder,
                eyes: request.eyeContexts
            )
        }

        encodeHUD(
            encoder: encoder,
            views: views,
            pipeline: resources.hudPipeline,
            depthState: resources.depthWriteState,
            device: device
        )
        if let portalContext {
            portalContext.endEncoding(commandEncoder: encoder)
        } else {
            encoder.endEncoding()
        }
    }

    private func encodeSplatStreamLayered(
        encoder: MTLRenderCommandEncoder,
        request: GaussianSplatFrameEncodeRequest,
        splatDepthState: MTLDepthStencilState
    ) {
        let frame = request.frame
        let totalSplats = frame?.count ?? 0
        let splitCounts = frame?.splitCounts ?? []
        let splitsMatch = !request.depthSplitEntries.isEmpty
            && totalSplats > 0
            && splitCounts.count == request.depthSplitEntries.count

        if splitsMatch {
            var cursor = 0
            for (splitIndex, entry) in request.depthSplitEntries.enumerated() {
                let boundary = min(
                    max(splitCounts[splitIndex], cursor),
                    totalSplats
                )
                if boundary > cursor {
                    encodeSplats(
                        encoder: encoder,
                        frame: frame,
                        uniformValues: request.uniforms,
                        pipeline: resources.splatPipeline,
                        depthState: splatDepthState,
                        quadIndexBuffer: resources.quadIndexBuffer,
                        indexRange: cursor..<boundary
                    )
                }
                entry.effect.encodeLayeredDraw(
                    encoder: encoder,
                    eyes: request.eyeContexts
                )
                cursor = boundary
            }
            if cursor < totalSplats {
                encodeSplats(
                    encoder: encoder,
                    frame: frame,
                    uniformValues: request.uniforms,
                    pipeline: resources.splatPipeline,
                    depthState: splatDepthState,
                    quadIndexBuffer: resources.quadIndexBuffer,
                    indexRange: cursor..<totalSplats
                )
            }
        } else {
            for entry in request.depthSplitEntries {
                entry.effect.encodeLayeredDraw(
                    encoder: encoder,
                    eyes: request.eyeContexts
                )
            }
            encodeSplats(
                encoder: encoder,
                frame: frame,
                uniformValues: request.uniforms,
                pipeline: resources.splatPipeline,
                depthState: splatDepthState,
                quadIndexBuffer: resources.quadIndexBuffer
            )
        }
    }

    // MARK: - Dedicated per-eye path

    private func encodeDedicated(_ request: GaussianSplatFrameEncodeRequest) {
        let commandBuffer = request.commandBuffer
        let drawable = request.drawable
        let frame = request.frame
        let rateMap = drawable.rasterizationRateMaps.first
        let splatDepthState = request.drawDepthPlane
            ? resources.depthState
            : resources.depthWriteState

        for (index, view) in request.views.enumerated() {
            let textureIndex = min(
                max(Int(view.textureMap.textureIndex), 0),
                drawable.colorTextures.count - 1
            )
            let sliceIndex = Int(view.textureMap.sliceIndex)
            let color = drawable.colorTextures[textureIndex]
            let depth: MTLTexture? = textureIndex < drawable.depthTextures.count
                ? drawable.depthTextures[textureIndex]
                : nil

            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = color
            pass.colorAttachments[0].slice = sliceIndex
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            pass.colorAttachments[0].clearColor = MTLClearColor(
                red: 0.0,
                green: 0.0,
                blue: 0.0,
                alpha: 1.0
            )
            if let depth {
                pass.depthAttachment.texture = depth
                pass.depthAttachment.slice = min(
                    sliceIndex,
                    max(0, depth.arrayLength - 1)
                )
                pass.depthAttachment.loadAction = .clear
                pass.depthAttachment.storeAction = .store
                pass.depthAttachment.clearDepth = 0.0
            }
            pass.rasterizationRateMap = drawable.rasterizationRateMaps.count > index
                ? drawable.rasterizationRateMaps[index]
                : rateMap

            guard let encoder = commandBuffer.makeRenderCommandEncoder(
                descriptor: pass
            ) else {
                logger.error(
                    "makeRenderCommandEncoder FAILED view=\(index) fmt=\(color.pixelFormat.rawValue) type=\(color.textureType.rawValue) depth=\(depth.map { "\($0.pixelFormat.rawValue)/\($0.textureType.rawValue)" } ?? "nil")"
                )
                continue
            }

            encoder.setViewport(view.textureMap.viewport)
            if request.drawDepthPlane, let pipeline = resources.constantDepthPipeline {
                let depthValue = request.planeDepths.indices.contains(index)
                    ? request.planeDepths[index]
                    : 0.01
                encodeDepthPlane(
                    encoder: encoder,
                    pipeline: pipeline,
                    state: resources.constantDepthState,
                    depths: [depthValue, depthValue]
                )
            }
            let eyeContext = request.eyeContexts.indices.contains(index)
                ? request.eyeContexts[index]
                : nil
            let totalSplats = frame?.count ?? 0
            let splitCounts = frame?.splitCounts ?? []
            let splitsMatch = eyeContext != nil
                && !request.depthSplitEntries.isEmpty
                && totalSplats > 0
                && splitCounts.count == request.depthSplitEntries.count

            if let eyeContext {
                encodeMeshLayersDedicated(
                    encoder: encoder,
                    stage: .background,
                    request: request,
                    eyeContext: eyeContext
                )
                encodeEffects(
                    encoder: encoder,
                    placement: .background,
                    effects: request.activeEffects,
                    eye: eyeContext
                )
                for effect in request.unsplitDepthEffects {
                    effect.encodeDedicatedDraw(encoder: encoder, eye: eyeContext)
                }
            }
            let uniformValues = request.uniforms.indices.contains(index)
                ? [request.uniforms[index]]
                : []
            if let eyeContext, splitsMatch {
                // Interleave sorted splats and scene-depth effects from far to
                // near. Each split boundary is a cumulative far-entry count.
                var cursor = 0
                for (splitIndex, entry) in request.depthSplitEntries.enumerated() {
                    let boundary = min(
                        max(splitCounts[splitIndex], cursor),
                        totalSplats
                    )
                    if boundary > cursor {
                        encodeSplats(
                            encoder: encoder,
                            frame: frame,
                            uniformValues: uniformValues,
                            pipeline: resources.splatPipeline,
                            depthState: splatDepthState,
                            quadIndexBuffer: resources.quadIndexBuffer,
                            indexRange: cursor..<boundary
                        )
                    }
                    entry.effect.encodeDedicatedDraw(
                        encoder: encoder,
                        eye: eyeContext
                    )
                    cursor = boundary
                }
                if cursor < totalSplats {
                    encodeSplats(
                        encoder: encoder,
                        frame: frame,
                        uniformValues: uniformValues,
                        pipeline: resources.splatPipeline,
                        depthState: splatDepthState,
                        quadIndexBuffer: resources.quadIndexBuffer,
                        indexRange: cursor..<totalSplats
                    )
                }
            } else {
                if let eyeContext {
                    for entry in request.depthSplitEntries {
                        entry.effect.encodeDedicatedDraw(
                            encoder: encoder,
                            eye: eyeContext
                        )
                    }
                }
                encodeSplats(
                    encoder: encoder,
                    frame: frame,
                    uniformValues: uniformValues,
                    pipeline: resources.splatPipeline,
                    depthState: splatDepthState,
                    quadIndexBuffer: resources.quadIndexBuffer
                )
            }
            if let eyeContext {
                encodeMeshLayersDedicated(
                    encoder: encoder,
                    stage: .foreground,
                    request: request,
                    eyeContext: eyeContext
                )
                encodeEffects(
                    encoder: encoder,
                    placement: .foreground,
                    effects: request.activeEffects,
                    eye: eyeContext
                )
            }
            encodeHUD(
                encoder: encoder,
                views: [view],
                pipeline: resources.hudPipeline,
                depthState: resources.depthWriteState,
                device: layerRenderer.device
            )
            encoder.endEncoding()
        }
    }

    // MARK: - Mesh environment layers

    private func encodeMeshLayersLayered(
        encoder: MTLRenderCommandEncoder,
        stage: GaussianSplatMeshLayerStage,
        request: GaussianSplatFrameEncodeRequest,
        depthState: MTLDepthStencilState
    ) {
        guard let meshResources else { return }
        let layers = stage == .background
            ? meshResources.backgroundLayers
            : meshResources.foregroundLayers
        guard !layers.isEmpty,
              let firstEye = request.eyeContexts.first else { return }
        let secondEye = request.eyeContexts.count > 1
            ? request.eyeContexts[1]
            : firstEye
        let lightDirection = worldSpaceLightDirection(request)
        for layer in layers {
            let worldTransform = request.model * layer.transform
            var legacyUniforms = GaussianMeshUniformsArray(
                eye0: makeMeshUniforms(
                    layer: layer,
                    worldTransform: worldTransform,
                    viewProjection: firstEye.viewProjection,
                    time: request.time
                ),
                eye1: makeMeshUniforms(
                    layer: layer,
                    worldTransform: worldTransform,
                    viewProjection: secondEye.viewProjection,
                    time: request.time
                )
            )
            var stylizedUniforms = GaussianMeshStylizedUniformsArray(
                eye0: makeStylizedMeshUniforms(
                    layer: layer,
                    worldTransform: worldTransform,
                    viewProjection: firstEye.viewProjection,
                    cameraWorld: firstEye.cameraWorld,
                    lightDirection: lightDirection,
                    time: request.time
                ),
                eye1: makeStylizedMeshUniforms(
                    layer: layer,
                    worldTransform: worldTransform,
                    viewProjection: secondEye.viewProjection,
                    cameraWorld: secondEye.cameraWorld,
                    lightDirection: lightDirection,
                    time: request.time
                )
            )
            encodeMeshLayer(
                layer,
                encoder: encoder,
                legacyUniforms: &legacyUniforms,
                stylizedUniforms: &stylizedUniforms,
                time: request.time,
                depthState: depthState
            )
        }
    }

    private func encodeMeshLayersDedicated(
        encoder: MTLRenderCommandEncoder,
        stage: GaussianSplatMeshLayerStage,
        request: GaussianSplatFrameEncodeRequest,
        eyeContext: GaussianSplatEyeContext
    ) {
        guard let meshResources else { return }
        let layers = stage == .background
            ? meshResources.backgroundLayers
            : meshResources.foregroundLayers
        guard !layers.isEmpty else { return }
        let lightDirection = worldSpaceLightDirection(request)
        for layer in layers {
            let worldTransform = request.model * layer.transform
            let legacyValue = makeMeshUniforms(
                layer: layer,
                worldTransform: worldTransform,
                viewProjection: eyeContext.viewProjection,
                time: request.time
            )
            var legacyUniforms = GaussianMeshUniformsArray(eye0: legacyValue, eye1: legacyValue)
            let stylizedValue = makeStylizedMeshUniforms(
                layer: layer,
                worldTransform: worldTransform,
                viewProjection: eyeContext.viewProjection,
                cameraWorld: eyeContext.cameraWorld,
                lightDirection: lightDirection,
                time: request.time
            )
            var stylizedUniforms = GaussianMeshStylizedUniformsArray(
                eye0: stylizedValue,
                eye1: stylizedValue
            )
            encodeMeshLayer(
                layer,
                encoder: encoder,
                legacyUniforms: &legacyUniforms,
                stylizedUniforms: &stylizedUniforms,
                time: request.time,
                depthState: resources.depthState
            )
        }
    }

    private func worldSpaceLightDirection(
        _ request: GaussianSplatFrameEncodeRequest
    ) -> SIMD4<Float> {
        let source = request.styleLightDirection
        let rotated = request.model * SIMD4<Float>(source.x, source.y, source.z, 0)
        let value = SIMD3<Float>(rotated.x, rotated.y, rotated.z)
        if !value.x.isFinite || !value.y.isFinite || !value.z.isFinite
            || simd_length_squared(value) < 1e-8 {
            return SIMD4<Float>(
                GaussianSplatMeshStyleConfiguration.defaultLightDirection,
                0
            )
        }
        let normalized = simd_normalize(value)
        return SIMD4<Float>(normalized.x, normalized.y, normalized.z, 0)
    }

    private func makeMeshUniforms(
        layer: GaussianMeshLayerGPU,
        worldTransform: simd_float4x4,
        viewProjection: simd_float4x4,
        time: Float
    ) -> GaussianMeshUniforms {
        let sway = layer.sway
        return GaussianMeshUniforms(
            viewProjectionModel: viewProjection * worldTransform,
            timeParams: SIMD4<Float>(time, 0, 0, 0),
            sway: SIMD4<Float>(
                sway?.amplitude ?? 0,
                sway?.frequency ?? 0,
                sway?.speed ?? 0,
                sway?.phase ?? 0
            )
        )
    }

    private func makeStylizedMeshUniforms(
        layer: GaussianMeshLayerGPU,
        worldTransform: simd_float4x4,
        viewProjection: simd_float4x4,
        cameraWorld: SIMD4<Float>,
        lightDirection: SIMD4<Float>,
        time: Float
    ) -> GaussianMeshStylizedUniforms {
        GaussianMeshStylizedUniforms(
            viewProjectionModel: viewProjection * worldTransform,
            worldModel: worldTransform,
            cameraWorld: cameraWorld,
            lightDirection: lightDirection,
            timeParams: SIMD4<Float>(time, 0, 0, 0)
        )
    }

    private func encodeMeshLayer(
        _ layer: GaussianMeshLayerGPU,
        encoder: MTLRenderCommandEncoder,
        legacyUniforms: inout GaussianMeshUniformsArray,
        stylizedUniforms: inout GaussianMeshStylizedUniformsArray,
        time: Float,
        depthState: MTLDepthStencilState
    ) {
        let pulseAngle = GaussianMeshAnimationResolver.pulseAngle(
            pulse: layer.emissivePulse,
            time: time
        )
        let pulseAmplitude = layer.emissivePulse?.amplitude ?? 0
        for submesh in layer.submeshes {
            encoder.setRenderPipelineState(submesh.pipeline)
            encoder.setDepthStencilState(depthState)
            encoder.setCullMode(.none)
            encoder.setVertexBuffer(submesh.vertexBuffer, offset: 0, index: 0)
            switch submesh.family {
            case .unlit:
                encoder.setVertexBytes(
                    &legacyUniforms,
                    length: MemoryLayout<GaussianMeshUniformsArray>.stride,
                    index: 1
                )
                var material = makeMeshMaterialUniform(
                    submesh,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setVertexBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshMaterialUniforms>.stride,
                    index: 2
                )
                encoder.setFragmentBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshMaterialUniforms>.stride,
                    index: 0
                )
            case .stylized:
                encoder.setVertexBytes(
                    &stylizedUniforms,
                    length: MemoryLayout<GaussianMeshStylizedUniformsArray>.stride,
                    index: 1
                )
                var material = makeStyleMaterialUniform(
                    submesh,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setVertexBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride,
                    index: 2
                )
                encoder.setFragmentBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride,
                    index: 0
                )
            case .water:
                encoder.setVertexBytes(
                    &stylizedUniforms,
                    length: MemoryLayout<GaussianMeshStylizedUniformsArray>.stride,
                    index: 1
                )
                var styleMaterial = makeStyleMaterialUniform(
                    submesh,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setVertexBytes(
                    &styleMaterial,
                    length: MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride,
                    index: 2
                )
                let water = submesh.water ?? GaussianSplatMeshWaterParameters()
                var material = makeWaterMaterialUniform(
                    submesh,
                    water: water,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setFragmentBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshWaterMaterialUniforms>.stride,
                    index: 0
                )
            case .waterSurface:
                encoder.setVertexBytes(
                    &stylizedUniforms,
                    length: MemoryLayout<GaussianMeshStylizedUniformsArray>.stride,
                    index: 1
                )
                let waterSurface = submesh.waterSurface
                    ?? GaussianSplatMeshWaterSurfaceParameters()
                var material = makeWaterSurfaceMaterialUniform(
                    submesh,
                    waterSurface: waterSurface,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setVertexBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshWaterSurfaceMaterialUniforms>.stride,
                    index: 2
                )
                encoder.setFragmentBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshWaterSurfaceMaterialUniforms>.stride,
                    index: 0
                )
            case .grassGround:
                encoder.setVertexBytes(
                    &stylizedUniforms,
                    length: MemoryLayout<GaussianMeshStylizedUniformsArray>.stride,
                    index: 1
                )
                var styleMaterial = makeStyleMaterialUniform(
                    submesh,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setVertexBytes(
                    &styleMaterial,
                    length: MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride,
                    index: 2
                )
                let grassGround = submesh.grassGround
                    ?? GaussianSplatMeshGrassGroundParameters()
                var material = makeGrassGroundMaterialUniform(
                    submesh,
                    grassGround: grassGround,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setFragmentBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.stride,
                    index: 0
                )
            case .grassBlades:
                encoder.setVertexBytes(
                    &stylizedUniforms,
                    length: MemoryLayout<GaussianMeshStylizedUniformsArray>.stride,
                    index: 1
                )
                var material = makeGrassBladesMaterialUniform(
                    submesh,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setVertexBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.stride,
                    index: 2
                )
                encoder.setFragmentBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.stride,
                    index: 0
                )
            case .lawn:
                encoder.setVertexBytes(
                    &stylizedUniforms,
                    length: MemoryLayout<GaussianMeshStylizedUniformsArray>.stride,
                    index: 1
                )
                let lawn = submesh.lawn ?? GaussianSplatMeshLawnParameters()
                var material = makeLawnMaterialUniform(
                    submesh,
                    lawn: lawn,
                    time: time,
                    pulseAmplitude: pulseAmplitude,
                    pulseAngle: pulseAngle
                )
                encoder.setVertexBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshLawnMaterialUniforms>.stride,
                    index: 2
                )
                encoder.setFragmentBytes(
                    &material,
                    length: MemoryLayout<GaussianMeshLawnMaterialUniforms>.stride,
                    index: 0
                )
            }
            encoder.setFragmentTexture(submesh.texture, index: 0)
            encoder.setFragmentSamplerState(submesh.sampler, index: 0)
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: submesh.indexCount,
                indexType: .uint32,
                indexBuffer: layer.indexBuffer,
                indexBufferOffset: submesh.indexOffset * MemoryLayout<UInt32>.stride,
                instanceCount: submesh.instanceCount
            )
        }
    }

    private func makeMeshMaterialUniform(
        _ submesh: GaussianMeshSubmeshDraw,
        time: Float,
        pulseAmplitude: Float,
        pulseAngle: Float
    ) -> GaussianMeshMaterialUniforms {
        GaussianMeshMaterialUniforms(
            color: submesh.color,
            uvScroll: SIMD4<Float>(
                submesh.scrollVelocity.x * time,
                submesh.scrollVelocity.y * time,
                submesh.premultiplied ? 1 : 0,
                0
            ),
            emissivePulse: SIMD4<Float>(
                pulseAmplitude,
                pulseAngle,
                submesh.isEmissive ? 1 : 0,
                0
            )
        )
    }

    private func makeStyleMaterialUniform(
        _ submesh: GaussianMeshSubmeshDraw,
        time: Float,
        pulseAmplitude: Float,
        pulseAngle: Float
    ) -> GaussianMeshStyleMaterialUniforms {
        let style = submesh.style ?? GaussianSplatMeshMaterialStyle()
        return GaussianMeshStyleMaterialUniforms(
            color: submesh.color,
            uvScroll: SIMD4<Float>(
                submesh.scrollVelocity.x * time,
                submesh.scrollVelocity.y * time,
                submesh.premultiplied ? 1 : 0,
                0
            ),
            emissivePulse: SIMD4<Float>(
                pulseAmplitude,
                pulseAngle,
                submesh.isEmissive ? 1 : 0,
                0
            ),
            flags: SIMD4<Float>(
                style.isCelEnabled ? 1 : 0,
                style.isRimEnabled ? 1 : 0,
                style.usesAlphaTest ? 1 : 0,
                style.usesWind ? 1 : 0
            ),
            celParams: SIMD4<Float>(
                style.celThresholds.x,
                style.celThresholds.y,
                style.alphaCutoff,
                0
            ),
            celShadow: SIMD4<Float>(
                style.celShadowColor.x,
                style.celShadowColor.y,
                style.celShadowColor.z,
                1
            ),
            celMid: SIMD4<Float>(
                style.celMidColor.x,
                style.celMidColor.y,
                style.celMidColor.z,
                1
            ),
            celLit: SIMD4<Float>(
                style.celLitColor.x,
                style.celLitColor.y,
                style.celLitColor.z,
                1
            ),
            rimColor: SIMD4<Float>(
                style.rimColor.x,
                style.rimColor.y,
                style.rimColor.z,
                1
            ),
            rimParams: SIMD4<Float>(
                style.rimStrength,
                style.rimPower,
                0,
                0
            ),
            windParams: SIMD4<Float>(
                style.windAmplitude,
                style.windFrequency,
                style.windSpeed,
                style.windPhase
            )
        )
    }

    private func makeWaterMaterialUniform(
        _ submesh: GaussianMeshSubmeshDraw,
        water: GaussianSplatMeshWaterParameters,
        time: Float,
        pulseAmplitude: Float,
        pulseAngle: Float
    ) -> GaussianMeshWaterMaterialUniforms {
        let l1 = water.l1Colors
        let lakebed = water.lakebedColors
        let crest = water.crestColors
        func color(_ value: SIMD3<Float>) -> SIMD4<Float> {
            SIMD4<Float>(value, 1)
        }
        func indexed(_ colors: [SIMD3<Float>], _ index: Int) -> SIMD4<Float> {
            colors.indices.contains(index) ? color(colors[index]) : SIMD4<Float>(1, 1, 1, 1)
        }
        return GaussianMeshWaterMaterialUniforms(
            color: submesh.color,
            uvScroll: SIMD4<Float>(
                submesh.scrollVelocity.x * time,
                submesh.scrollVelocity.y * time,
                submesh.premultiplied ? 1 : 0,
                0
            ),
            emissivePulse: SIMD4<Float>(
                pulseAmplitude,
                pulseAngle,
                submesh.isEmissive ? 1 : 0,
                0
            ),
            params0: SIMD4<Float>(
                water.k,
                water.curv,
                water.speed,
                water.origin.x
            ),
            params1: SIMD4<Float>(
                water.origin.y,
                water.shoreFoam.x,
                water.shoreFoam.y,
                water.shoreFoamNoiseOffset
            ),
            params2: SIMD4<Float>(
                water.crestFoam.x,
                water.crestFoam.y,
                water.foamMix,
                water.goldNoise.x
            ),
            params3: SIMD4<Float>(
                water.goldNoise.y,
                water.goldWave.x,
                water.goldWave.y,
                water.lakebedRange.x
            ),
            params4: SIMD4<Float>(
                water.lakebedRange.y,
                water.lakebedStrength,
                water.crestAdd,
                water.alphaCutoff
            ),
            params5: SIMD4<Float>(
                water.waveNoiseScale,
                water.lakebedNoiseScale,
                water.goldNoiseScale,
                0
            ),
            l1Color0: indexed(l1, 0),
            l1Color1: indexed(l1, 1),
            l1Color2: indexed(l1, 2),
            l1Color3: indexed(l1, 3),
            l1Color4: indexed(l1, 4),
            lakebedColor0: indexed(lakebed, 0),
            lakebedColor1: indexed(lakebed, 1),
            crestColor0: indexed(crest, 0),
            crestColor1: indexed(crest, 1),
            crestColor2: indexed(crest, 2),
            crestColor3: indexed(crest, 3),
            crestColor4: indexed(crest, 4),
            goldColor: color(water.goldColor),
            foamColor: color(water.foamColor)
        )
    }

    private func makeWaterSurfaceMaterialUniform(
        _ submesh: GaussianMeshSubmeshDraw,
        waterSurface: GaussianSplatMeshWaterSurfaceParameters,
        time: Float,
        pulseAmplitude: Float,
        pulseAngle: Float
    ) -> GaussianMeshWaterSurfaceMaterialUniforms {
        func color(_ value: SIMD3<Float>) -> SIMD4<Float> {
            SIMD4<Float>(value, 1)
        }
        func indexed(_ colors: [SIMD3<Float>], _ index: Int) -> SIMD4<Float> {
            colors.indices.contains(index) ? color(colors[index]) : SIMD4<Float>(1, 1, 1, 1)
        }
        func wave(
            _ waves: [GaussianSplatMeshWaterSurfaceWave],
            _ index: Int
        ) -> SIMD4<Float> {
            guard waves.indices.contains(index) else {
                return SIMD4<Float>(0, 0, 0, 0)
            }
            let wave = waves[index]
            return SIMD4<Float>(wave.k, wave.direction.x, wave.direction.y, wave.omega)
        }
        func waveAmp(
            _ waves: [GaussianSplatMeshWaterSurfaceWave],
            _ index: Int
        ) -> SIMD4<Float> {
            guard waves.indices.contains(index) else {
                return SIMD4<Float>(0, 0, 0, 0)
            }
            let wave = waves[index]
            return SIMD4<Float>(wave.amplitude, wave.phase0, 0, 0)
        }
        func ripple(
            _ waves: [GaussianSplatMeshWaterSurfaceRippleWave],
            _ index: Int
        ) -> SIMD4<Float> {
            guard waves.indices.contains(index) else {
                return SIMD4<Float>(0, 0, 0, 0)
            }
            let ripple = waves[index]
            return SIMD4<Float>(ripple.k, ripple.direction.x, ripple.direction.y, ripple.omega)
        }
        func rippleAmp(
            _ waves: [GaussianSplatMeshWaterSurfaceRippleWave],
            _ index: Int
        ) -> SIMD4<Float> {
            guard waves.indices.contains(index) else {
                return SIMD4<Float>(0, 0, 0, 0)
            }
            let ripple = waves[index]
            return SIMD4<Float>(
                ripple.amplitude,
                ripple.phase0,
                ripple.phaseNoiseWeight,
                ripple.lineWeight
            )
        }
        return GaussianMeshWaterSurfaceMaterialUniforms(
            color: submesh.color,
            uvScroll: SIMD4<Float>(
                submesh.scrollVelocity.x * time,
                submesh.scrollVelocity.y * time,
                submesh.premultiplied ? 1 : 0,
                0
            ),
            emissivePulse: SIMD4<Float>(
                pulseAmplitude,
                pulseAngle,
                submesh.isEmissive ? 1 : 0,
                0
            ),
            geoWave0: wave(waterSurface.geometryWaves, 0),
            geoWave0Amp: waveAmp(waterSurface.geometryWaves, 0),
            geoWave1: wave(waterSurface.geometryWaves, 1),
            geoWave1Amp: waveAmp(waterSurface.geometryWaves, 1),
            geoWave2: wave(waterSurface.geometryWaves, 2),
            geoWave2Amp: waveAmp(waterSurface.geometryWaves, 2),
            geoWave3: wave(waterSurface.geometryWaves, 3),
            geoWave3Amp: waveAmp(waterSurface.geometryWaves, 3),
            geoWave4: wave(waterSurface.geometryWaves, 4),
            geoWave4Amp: waveAmp(waterSurface.geometryWaves, 4),
            rippleWave0: ripple(waterSurface.rippleWaves, 0),
            rippleWave0Amp: rippleAmp(waterSurface.rippleWaves, 0),
            rippleWave1: ripple(waterSurface.rippleWaves, 1),
            rippleWave1Amp: rippleAmp(waterSurface.rippleWaves, 1),
            rippleWave2: ripple(waterSurface.rippleWaves, 2),
            rippleWave2Amp: rippleAmp(waterSurface.rippleWaves, 2),
            rippleWave3: ripple(waterSurface.rippleWaves, 3),
            rippleWave3Amp: rippleAmp(waterSurface.rippleWaves, 3),
            rippleWave4: ripple(waterSurface.rippleWaves, 4),
            rippleWave4Amp: rippleAmp(waterSurface.rippleWaves, 4),
            rippleWave5: ripple(waterSurface.rippleWaves, 5),
            rippleWave5Amp: rippleAmp(waterSurface.rippleWaves, 5),
            scalars0: SIMD4<Float>(
                waterSurface.alphaCutoff,
                waterSurface.shoreFadeStart,
                waterSurface.shoreFadeEnd,
                waterSurface.warpStrength
            ),
            scalars1: SIMD4<Float>(
                waterSurface.phaseNoiseGain,
                waterSurface.noiseWarpScale,
                waterSurface.noiseBroadScale,
                waterSurface.noiseCaustic1Scale
            ),
            scalars2: SIMD4<Float>(
                waterSurface.noiseCaustic2Scale,
                waterSurface.noiseBedScale,
                waterSurface.noiseGlintScale,
                waterSurface.noiseCrestScale
            ),
            scalars3: SIMD4<Float>(
                waterSurface.noiseShoreScale,
                waterSurface.warpDriftRadius,
                waterSurface.caustic1DriftRadius,
                waterSurface.caustic2DriftRadius
            ),
            scalars4: SIMD4<Float>(
                waterSurface.shoreDriftRadius,
                waterSurface.crestDriftRadius,
                waterSurface.caustic1Width,
                waterSurface.caustic2Width
            ),
            scalars5: SIMD4<Float>(
                waterSurface.caustic2Weight,
                waterSurface.causticStrength,
                waterSurface.causticMax,
                waterSurface.causticPatchLow
            ),
            scalars6: SIMD4<Float>(
                waterSurface.causticPatchHigh,
                waterSurface.softLineLow,
                waterSurface.softLineHigh,
                waterSurface.softLineFactor
            ),
            scalars7: SIMD4<Float>(
                waterSurface.sharpLineLow,
                waterSurface.sharpLineHigh,
                waterSurface.sharpLineFactor,
                waterSurface.lineBreakBase
            ),
            scalars8: SIMD4<Float>(
                waterSurface.lineBreakGain,
                waterSurface.lineBreakLow,
                waterSurface.lineBreakHigh,
                waterSurface.crestGlowLow
            ),
            scalars9: SIMD4<Float>(
                waterSurface.crestGlowHigh,
                waterSurface.crestGlowFactor,
                waterSurface.shadeHnWeight,
                waterSurface.shadeWaveHWeight
            ),
            scalars10: SIMD4<Float>(
                waterSurface.shadeNoiseWeight,
                waterSurface.shadeAddFactor,
                waterSurface.lakebedLow,
                waterSurface.lakebedHigh
            ),
            scalars11: SIMD4<Float>(
                waterSurface.lakebedStrength,
                waterSurface.bedWobble,
                waterSurface.shoreFoamLow,
                waterSurface.shoreFoamHigh
            ),
            scalars12: SIMD4<Float>(
                waterSurface.shoreFoamNoiseOffset,
                waterSurface.crestFoamLow,
                waterSurface.crestFoamHigh,
                waterSurface.crestFoamBreakLow
            ),
            scalars13: SIMD4<Float>(
                waterSurface.crestFoamBreakHigh,
                waterSurface.foamMix,
                waterSurface.glintNoiseLow,
                waterSurface.glintNoiseHigh
            ),
            scalars14: SIMD4<Float>(
                waterSurface.glintWaveLow,
                waterSurface.glintWaveHigh,
                waterSurface.fresnelF0,
                waterSurface.fresnelMapLow
            ),
            scalars15: SIMD4<Float>(
                waterSurface.fresnelMapHigh,
                waterSurface.fresnelWeight,
                waterSurface.lodStart,
                waterSurface.lodEnd
            ),
            l1Color0: indexed(waterSurface.l1Colors, 0),
            l1Color1: indexed(waterSurface.l1Colors, 1),
            l1Color2: indexed(waterSurface.l1Colors, 2),
            l1Color3: indexed(waterSurface.l1Colors, 3),
            l1Color4: indexed(waterSurface.l1Colors, 4),
            lakebedColor0: indexed(waterSurface.lakebedColors, 0),
            lakebedColor1: indexed(waterSurface.lakebedColors, 1),
            crestColor0: indexed(waterSurface.crestColors, 0),
            crestColor1: indexed(waterSurface.crestColors, 1),
            crestColor2: indexed(waterSurface.crestColors, 2),
            crestColor3: indexed(waterSurface.crestColors, 3),
            crestColor4: indexed(waterSurface.crestColors, 4),
            glintColor: color(waterSurface.glintColor),
            foamColor: color(waterSurface.foamColor),
            crestGlowColor: color(waterSurface.crestGlowColor),
            softLineColor: color(waterSurface.softLineColor),
            sharpLineColor: color(waterSurface.sharpLineColor),
            causticLineColor: color(waterSurface.causticLineColor),
            fresnelSkyColor: color(waterSurface.fresnelSkyColor)
        )
    }

    private func makeGrassGroundMaterialUniform(
        _ submesh: GaussianMeshSubmeshDraw,
        grassGround: GaussianSplatMeshGrassGroundParameters,
        time: Float,
        pulseAmplitude: Float,
        pulseAngle: Float
    ) -> GaussianMeshGrassGroundMaterialUniforms {
        GaussianMeshGrassGroundMaterialUniforms(
            color: submesh.color,
            uvScroll: SIMD4<Float>(
                submesh.scrollVelocity.x * time,
                submesh.scrollVelocity.y * time,
                submesh.premultiplied ? 1 : 0,
                0
            ),
            emissivePulse: SIMD4<Float>(
                pulseAmplitude,
                pulseAngle,
                submesh.isEmissive ? 1 : 0,
                0
            ),
            bandColor: grassGround.bandColor
        )
    }

    private func makeGrassBladesMaterialUniform(
        _ submesh: GaussianMeshSubmeshDraw,
        time: Float,
        pulseAmplitude: Float,
        pulseAngle: Float
    ) -> GaussianMeshGrassBladesMaterialUniforms {
        GaussianMeshGrassBladesMaterialUniforms(
            color: submesh.color,
            uvScroll: SIMD4<Float>(
                submesh.scrollVelocity.x * time,
                submesh.scrollVelocity.y * time,
                submesh.premultiplied ? 1 : 0,
                0
            ),
            emissivePulse: SIMD4<Float>(
                pulseAmplitude,
                pulseAngle,
                submesh.isEmissive ? 1 : 0,
                0
            )
        )
    }

    private func makeLawnMaterialUniform(
        _ submesh: GaussianMeshSubmeshDraw,
        lawn: GaussianSplatMeshLawnParameters,
        time: Float,
        pulseAmplitude: Float,
        pulseAngle: Float
    ) -> GaussianMeshLawnMaterialUniforms {
        GaussianMeshLawnMaterialUniforms(
            color: submesh.color,
            uvScroll: SIMD4<Float>(
                submesh.scrollVelocity.x * time,
                submesh.scrollVelocity.y * time,
                submesh.premultiplied ? 1 : 0,
                0
            ),
            emissivePulse: SIMD4<Float>(
                pulseAmplitude,
                pulseAngle,
                submesh.isEmissive ? 1 : 0,
                0
            ),
            shellParams: SIMD4<Float>(
                Float(lawn.shellCount),
                lawn.shellHeight,
                lawn.alphaCutoff,
                lawn.topDensity
            ),
            rootColor: SIMD4<Float>(lawn.rootColor, 1),
            tipColor: SIMD4<Float>(lawn.tipColor, 1),
            tileScale: SIMD4<Float>(
                lawn.tileScale.x,
                lawn.tileScale.y,
                lawn.windHeightWeight,
                0
            ),
            windParams: SIMD4<Float>(
                lawn.windAmplitude,
                lawn.windFrequency,
                lawn.windSpeed,
                lawn.windPhase
            )
        )
    }

    // MARK: - Metal helpers

    /// Configures a colour attachment as either a direct store or an MSAA
    /// render target resolved into the drawable/offscreen texture.
    private func configureColorAttachment(
        _ attachment: MTLRenderPassColorAttachmentDescriptor,
        msaa: MTLTexture?,
        resolve: MTLTexture
    ) {
        if let msaa {
            attachment.texture = msaa
            attachment.resolveTexture = resolve
            attachment.storeAction = .multisampleResolve
        } else {
            attachment.texture = resolve
            attachment.storeAction = .store
        }
        attachment.loadAction = .clear
        attachment.clearColor = MTLClearColor(red: 0.0, green: 0.0, blue: 0.0, alpha: 1.0)
    }

    /// Configures a depth attachment as either a direct store or an MSAA
    /// render target resolved into the persistent depth texture.
    private func configureDepthAttachment(
        _ attachment: MTLRenderPassDepthAttachmentDescriptor,
        msaa: MTLTexture?,
        resolve: MTLTexture
    ) {
        if let msaa {
            attachment.texture = msaa
            attachment.resolveTexture = resolve
            attachment.storeAction = .multisampleResolve
        } else {
            attachment.texture = resolve
            attachment.storeAction = .store
        }
        attachment.loadAction = .clear
        attachment.clearDepth = 0.0
    }

    /// Routes each amplified pass to its own viewport/render-target slice.
    /// Vertex shaders select per-eye uniforms via `amplification_id`; they
    /// must not emit explicit viewport/render-target array indices.
    private func setLayeredAmplification(
        encoder: MTLRenderCommandEncoder,
        eyeCount: Int
    ) {
        guard eyeCount > 1 else { return }
        var mappings = (0..<eyeCount).map {
            MTLVertexAmplificationViewMapping(
                viewportArrayIndexOffset: UInt32($0),
                renderTargetArrayIndexOffset: UInt32($0)
            )
        }
        encoder.setVertexAmplificationCount(eyeCount, viewMappings: &mappings)
    }

    /// Adds a texture to a per-frame residency allocation list unless it is
    /// memoryless (cannot be resident) or already listed.
    private func appendResidentTexture(
        _ texture: MTLTexture,
        to allocations: inout [any MTLAllocation]
    ) {
        guard texture.storageMode != .memoryless else { return }
        guard !allocations.contains(where: { ($0 as AnyObject) === texture }) else {
            return
        }
        allocations.append(texture)
    }

    private func encodeEffects(
        encoder: MTLRenderCommandEncoder,
        placement: GaussianSplatEffectPlacement,
        effects: [any GaussianSplatEffect],
        eye: GaussianSplatEyeContext
    ) {
        for effect in effects where effect.placement == placement {
            effect.encodeDedicatedDraw(encoder: encoder, eye: eye)
        }
    }

    private func encodeDepthPlane(
        encoder: MTLRenderCommandEncoder,
        pipeline: MTLRenderPipelineState,
        state: MTLDepthStencilState,
        depths: [Float]
    ) {
        var values = SIMD2<Float>(
            depths.indices.contains(0) ? depths[0] : 0.01,
            depths.indices.contains(1) ? depths[1] : 0.01
        )
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(state)
        encoder.setVertexBytes(
            &values,
            length: MemoryLayout<SIMD2<Float>>.size,
            index: 0
        )
        encoder.drawPrimitives(
            type: .triangle,
            vertexStart: 0,
            vertexCount: 3,
            instanceCount: 1
        )
    }

    private func encodeSplats(
        encoder: MTLRenderCommandEncoder,
        frame: SplatFrame?,
        uniformValues: [GaussianSplatUniforms],
        pipeline: MTLRenderPipelineState,
        depthState: MTLDepthStencilState,
        quadIndexBuffer: MTLBuffer,
        indexRange: Range<Int>? = nil
    ) {
        guard let frame,
              frame.count > 0,
              frame.indexedSplatCount > 0,
              !uniformValues.isEmpty else { return }
        let start = max(0, indexRange?.lowerBound ?? 0)
        let end = min(indexRange?.upperBound ?? frame.count, frame.count)
        guard start < end else { return }

        let drawUniforms: [GaussianSplatUniforms]
        if indexRange != nil {
            var adjusted = uniformValues
            for i in adjusted.indices {
                adjusted[i].splatCount = UInt32(end)
                adjusted[i].indexOffset = UInt32(start)
            }
            drawUniforms = adjusted
        } else {
            drawUniforms = uniformValues
        }

        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setCullMode(.none)
        encoder.setVertexBuffer(frame.chunkTable, offset: 0, index: 0)
        drawUniforms.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { return }
            encoder.setVertexBytes(
                base,
                length: buffer.count * MemoryLayout<GaussianSplatUniforms>.stride,
                index: 1
            )
        }
        encoder.setVertexBuffer(frame.indexBuffer, offset: 0, index: 2)
        var minAlpha = Float(0.5 / 255.0)
        encoder.setFragmentBytes(
            &minAlpha,
            length: MemoryLayout<Float>.size,
            index: 0
        )
        for chunk in frame.chunks {
            encoder.useResource(chunk.splatBuffer, usage: .read, stages: .vertex)
            if let sh = chunk.shBuffer {
                encoder.useResource(sh, usage: .read, stages: .vertex)
            }
        }
        let drawCount = end - start
        let instanceCount =
            (drawCount + frame.indexedSplatCount - 1) / frame.indexedSplatCount
        encoder.drawIndexedPrimitives(
            type: .triangle,
            indexCount: frame.indexedSplatCount * 6,
            indexType: .uint32,
            indexBuffer: quadIndexBuffer,
            indexBufferOffset: 0,
            instanceCount: instanceCount
        )
    }

    private func encodeHUD(
        encoder: MTLRenderCommandEncoder,
        views: [LayerRenderer.Drawable.View],
        pipeline: MTLRenderPipelineState?,
        depthState: MTLDepthStencilState,
        device: MTLDevice
    ) {
        guard let pipeline,
              let hudTexture = hud.snapshot(),
              hudTexture.device === device,
              let view = views.first else { return }
        let hudLayout = hud.layoutSnapshot()
        let viewport = view.textureMap.viewport
        let viewportWidth = Float(max(viewport.width, 1))
        let viewportHeight = Float(max(viewport.height, 1))
        let widthPixels = viewportWidth * hudLayout.widthFraction
        let heightPixels = widthPixels
            * Float(hudTexture.height)
            / Float(max(hudTexture.width, 1))
        var rect = SIMD4<Float>(
            0.0,
            hudLayout.centerY,
            widthPixels / viewportWidth,
            heightPixels / viewportHeight
        )
        var depth = hudLayout.depth
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        encoder.setFragmentTexture(hudTexture, index: 0)
        encoder.setVertexBytes(
            &rect,
            length: MemoryLayout<SIMD4<Float>>.size,
            index: 0
        )
        encoder.setVertexBytes(
            &depth,
            length: MemoryLayout<Float>.size,
            index: 1
        )
        encoder.drawPrimitives(
            type: .triangleStrip,
            vertexStart: 0,
            vertexCount: 4
        )
    }
}
