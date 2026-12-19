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
    /// Frame time in seconds for mesh UV scroll / vertex sway.
    let time: Float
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

    private var portalStencilTextures: [LayerRenderer.Drawable.Target: MTLTexture] = [:]
    private var frameResidencySets: [MTLResidencySet] = []
    private var frameResidencyIndex = 0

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
        let commandBuffer = request.commandBuffer
        let drawable = request.drawable
        let views = request.views
        let device = layerRenderer.device
        let portalStencilValue: UInt8 = 200
        let portalContext: LayerRenderer.Drawable.RenderContext? = resources.usesPortalMask
            ? drawable.addRenderContext(commandBuffer: commandBuffer)
            : nil
        request.retention.portalContext = portalContext

        let useMSAA = resources.usesPortalMask && resources.pipelineSampleCount > 1
        func makeMSAA(_ pixelFormat: MTLPixelFormat) -> MTLTexture? {
            let descriptor = MTLTextureDescriptor()
            descriptor.textureType = .type2DMultisampleArray
            descriptor.pixelFormat = pixelFormat
            descriptor.width = firstColor.width
            descriptor.height = firstColor.height
            descriptor.arrayLength = views.count
            descriptor.sampleCount = resources.pipelineSampleCount
            descriptor.mipmapLevelCount = 1
            descriptor.usage = [.renderTarget]
            descriptor.storageMode = .memoryless
            return device.makeTexture(descriptor: descriptor)
        }
        if useMSAA {
            request.retention.msaaColor = makeMSAA(layerRenderer.configuration.colorFormat)
            request.retention.msaaDepth = makeMSAA(layerRenderer.configuration.depthFormat)
            request.retention.msaaStencil = makeMSAA(resources.portalStencilFormat)
        }

        let pass = MTLRenderPassDescriptor()
        if let msaaColor = request.retention.msaaColor {
            pass.colorAttachments[0].texture = msaaColor
            pass.colorAttachments[0].resolveTexture = firstColor
            pass.colorAttachments[0].storeAction = .multisampleResolve
        } else {
            pass.colorAttachments[0].texture = firstColor
            pass.colorAttachments[0].storeAction = .store
        }
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].clearColor = MTLClearColor(
            red: 0.0,
            green: 0.0,
            blue: 0.0,
            alpha: 1.0
        )
        if let depthTexture {
            if let msaaDepth = request.retention.msaaDepth {
                pass.depthAttachment.texture = msaaDepth
                pass.depthAttachment.resolveTexture = depthTexture
                pass.depthAttachment.storeAction = .multisampleResolve
            } else {
                pass.depthAttachment.texture = depthTexture
                pass.depthAttachment.storeAction = .store
            }
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.clearDepth = 0.0
        }
        if resources.usesPortalMask {
            let stencilTexture: MTLTexture?
            if let msaaStencil = request.retention.msaaStencil {
                stencilTexture = msaaStencil
            } else if resources.portalStencilFormat == .stencil8 {
                if let existing = portalStencilTextures[drawable.target],
                   existing.width == firstColor.width,
                   existing.height == firstColor.height,
                   existing.arrayLength == views.count {
                    stencilTexture = existing
                } else {
                    let descriptor = MTLTextureDescriptor()
                    descriptor.textureType = .type2DArray
                    descriptor.pixelFormat = resources.portalStencilFormat
                    descriptor.width = firstColor.width
                    descriptor.height = firstColor.height
                    descriptor.arrayLength = views.count
                    descriptor.mipmapLevelCount = 1
                    descriptor.usage = [.renderTarget]
                    descriptor.storageMode = .private
                    let created = device.makeTexture(descriptor: descriptor)
                    if let created {
                        portalStencilTextures[drawable.target] = created
                    }
                    stencilTexture = created
                }
            } else {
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
        pass.rasterizationRateMap = drawable.rasterizationRateMaps.first
        pass.renderTargetArrayLength = views.count

        if let frameResidencySet {
            var allocations: [any MTLAllocation] = [firstColor]
            if let depthTexture { allocations.append(depthTexture) }
            if let stencil = request.retention.portalStencilTexture,
               stencil.pixelFormat == resources.portalStencilFormat,
               stencil.storageMode != .memoryless {
                allocations.append(stencil)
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
                value: portalStencilValue
            )
            encoder.setStencilReferenceValue(UInt32(portalStencilValue))
        }
        encoder.setViewports(views.map(\.textureMap.viewport))
        // Match the Apple progressive template: the vertex shaders select
        // per-eye uniforms with amplification_id and let the amplification
        // view mapping route each pass to its own viewport/render-target slice.
        if views.count > 1 {
            var mappings = (0..<views.count).map {
                MTLVertexAmplificationViewMapping(
                    viewportArrayIndexOffset: UInt32($0),
                    renderTargetArrayIndexOffset: UInt32($0)
                )
            }
            encoder.setVertexAmplificationCount(
                views.count,
                viewMappings: &mappings
            )
        }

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
            request: request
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
            request: request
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
        request: GaussianSplatFrameEncodeRequest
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
        for layer in layers {
            let worldTransform = request.model * layer.transform
            var uniforms = GaussianMeshUniformsArray(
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
            encodeMeshLayer(
                layer,
                encoder: encoder,
                uniforms: &uniforms,
                time: request.time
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
        for layer in layers {
            let worldTransform = request.model * layer.transform
            let value = makeMeshUniforms(
                layer: layer,
                worldTransform: worldTransform,
                viewProjection: eyeContext.viewProjection,
                time: request.time
            )
            var uniforms = GaussianMeshUniformsArray(eye0: value, eye1: value)
            encodeMeshLayer(
                layer,
                encoder: encoder,
                uniforms: &uniforms,
                time: request.time
            )
        }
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

    private func encodeMeshLayer(
        _ layer: GaussianMeshLayerGPU,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshUniformsArray,
        time: Float
    ) {
        // `resources.depthState` is depth-always / no-write with the portal
        // stencil compare-equal state when the portal mask is active. Mesh
        // layers are double-sided and stay in fixed staged order; they never
        // disturb the constant depth proxy or splat depth writes.
        encoder.setVertexBuffer(layer.vertexBuffer, offset: 0, index: 0)
        encoder.setVertexBytes(
            &uniforms,
            length: MemoryLayout<GaussianMeshUniformsArray>.stride,
            index: 1
        )
        for submesh in layer.submeshes {
            var material = GaussianMeshMaterialUniforms(
                color: submesh.color,
                uvScroll: SIMD4<Float>(
                    submesh.scrollVelocity.x * time,
                    submesh.scrollVelocity.y * time,
                    submesh.premultiplied ? 1 : 0,
                    0
                )
            )
            encoder.setRenderPipelineState(submesh.pipeline)
            encoder.setDepthStencilState(resources.depthState)
            encoder.setCullMode(.none)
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
            encoder.setFragmentTexture(submesh.texture, index: 0)
            encoder.setFragmentSamplerState(submesh.sampler, index: 0)
            encoder.drawIndexedPrimitives(
                type: .triangle,
                indexCount: submesh.indexCount,
                indexType: .uint32,
                indexBuffer: layer.indexBuffer,
                indexBufferOffset: submesh.indexOffset * MemoryLayout<UInt32>.stride
            )
        }
    }

    // MARK: - Metal helpers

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
