/*
 Gaussian Splat viewer — Compositor Services render loop.

 This is the non-RealityKit path: LayerRenderer supplies the stereo drawables
 and timing, ARKit supplies the device anchor through the drawable, and Metal
 draws sorted instanced Gaussian quads.

 The stereo path follows the MetalSplatter model:
   - one layered render pass covers both eyes;
   - vertex amplification selects per-eye uniforms/viewports/slices;
   - the drawable's rasterization rate map drives foveation;
   - a shared 1024-quad index pattern is instanced over the sorted index list.

 Splat payloads live in persistent per-chunk buffers. The frame source only
 publishes a small chunk table plus a sorted index list, so camera motion no
 longer rebuilds or reallocates the splat data.
*/

import ARKit
import CompositorServices
import Foundation
import Metal
import QuartzCore
import simd
import SwiftUI

// MARK: - Layer configuration

@MainActor
struct GaussianSplatLayerConfiguration: CompositorLayerConfiguration {
    let preferProgressive: Bool

    init(preferProgressive: Bool = false) {
        self.preferProgressive = preferProgressive
    }

    func makeConfiguration(
        capabilities: LayerRenderer.Capabilities,
        configuration: inout LayerRenderer.Configuration
    ) {
        // Leave colorFormat at the layer default (RGBA16Float). Apple's
        // Compositor Services template never overrides it; the progressive
        // portal compositor expects draws in the layer's native format.
        configuration.depthFormat = .depth32Float

        // Foveation is the single largest fill-rate lever for alpha-blended
        // splats. It also enables the layered layout used for stereo
        // amplification. Both are queried from the layer capabilities so the
        // configuration stays valid on every device. The launch flags exist
        // as a device-debugging fallback if a layer configuration is rejected.
        let allowed = !CommandLine.arguments.contains("--no-foveation")
        let foveationEnabled = capabilities.supportsFoveation && allowed
        configuration.isFoveationEnabled = foveationEnabled
        let options: LayerRenderer.Capabilities.SupportedLayoutsOptions =
            foveationEnabled ? [.foveationEnabled] : []
        let supportedLayouts = capabilities.supportedLayouts(options: options)
        if preferProgressive {
            // Progressive immersion requires layered layout and a portal
            // stencil attachment supplied by the drawable render context.
            var progressiveOptions: LayerRenderer.Capabilities.SupportedLayoutsOptions =
                foveationEnabled ? [.foveationEnabled] : []
            progressiveOptions.insert(.progressiveImmersionEnabled)
            let progressiveLayouts = capabilities.supportedLayouts(
                options: progressiveOptions
            )
            if progressiveLayouts.contains(.layered) || supportedLayouts.contains(.layered) {
                configuration.layout = .layered
                configuration.drawableRenderContextRasterSampleCount = 1
                if capabilities.drawableRenderContextSupportedStencilFormats.contains(.stencil8) {
                    configuration.drawableRenderContextStencilFormat = .stencil8
                } else if capabilities.drawableRenderContextSupportedStencilFormats.contains(
                    .depth32Float_stencil8
                ) {
                    configuration.drawableRenderContextStencilFormat = .depth32Float_stencil8
                    configuration.depthFormat = .depth32Float_stencil8
                }
            } else if supportedLayouts.contains(.dedicated) {
                configuration.layout = .dedicated
            }
        } else {
            // A two-pass renderer must use one texture per eye: rendering a
            // single array slice at a time with a per-layer rasterization rate
            // map gives the second eye the wrong foveation mapping. Layered is
            // only used with the amplified single-pass path, which is opt-in.
            let allowAmplification = CommandLine.arguments.contains("--amplification")
                && !CommandLine.arguments.contains("--no-amplification")
            if !allowAmplification, supportedLayouts.contains(.dedicated) {
                configuration.layout = .dedicated
            } else {
                configuration.layout = supportedLayouts.contains(.layered) ? .layered : .dedicated
            }
        }
        SplatLog.write(
            "layer config preferProgressive=\(preferProgressive) layout=\(configuration.layout) stencilCaps=\(capabilities.drawableRenderContextSupportedStencilFormats.map(\.rawValue)) stencilFmt=\(configuration.drawableRenderContextStencilFormat.rawValue) depthFmt=\(configuration.depthFormat.rawValue) ctxSamples=\(configuration.drawableRenderContextRasterSampleCount) foveation=\(configuration.isFoveationEnabled)"
        )

        // This renderer encodes Metal 3 command buffers and calls
        // drawable.encodePresent(commandBuffer:). The Metal 4 path uses a
        // layer-owned MTL4 queue and a different present call.
        if #available(visionOS 26.0, *) {
            #if !targetEnvironment(simulator)
            configuration.supportsMTL4 = false
            #endif
            // Opt-in render-scale trade-off for fill-rate-bound captures.
            // This is the layer's max quality (texture allocation), not the
            // runtime cp_layer_renderer_set_render_quality call. Never raise
            // it above the platform default; the flag is a reduction only.
            let defaultQuality = capabilities.defaultRenderQuality.rawValue
            if let quality = Self.launchRenderQuality() {
                configuration.maxRenderQuality = LayerRenderer.RenderQuality(
                    rawValue: min(quality, defaultQuality)
                )
            }
        }
    }

    private static func launchRenderQuality() -> Float? {
        let arguments = CommandLine.arguments
        var raw: String?
        if let index = arguments.firstIndex(of: "--render-quality"),
           index + 1 < arguments.count {
            raw = arguments[index + 1]
        }
        if let value = arguments.first(where: { $0.hasPrefix("--render-quality=") }) {
            raw = String(value.dropFirst("--render-quality=".count))
        }
        guard let raw, let value = Float(raw) else { return nil }
        return min(max(value, 0.3), 1.0)
    }
}

// MARK: - Uniforms

/// Keep in sync with `SplatHighlightUniform` in GaussianSplatShaders.metal.
struct GaussianSplatHighlightUniform {
    /// xyz: world-space center, w: shell radius.
    var centerRadius = SIMD4<Float>(repeating: 0)
    /// x: width, y: intensity, z: band frequency, w: band phase.
    var shape = SIMD4<Float>(repeating: 0)
    /// xyz: linear additive color, w: alpha boost.
    var colorAlpha = SIMD4<Float>(repeating: 0)
    /// x: band strength.
    var band = SIMD4<Float>(repeating: 0)
}

/// Keep in sync with `Uniforms` in GaussianSplatShaders.metal.
struct GaussianSplatUniforms {
    var viewProjection: simd_float4x4
    var viewMatrix: simd_float4x4
    var model: simd_float4x4
    /// viewMatrix * model, precomputed once per eye.
    var viewModel: simd_float4x4
    /// projection * viewMatrix * model, precomputed once per eye.
    var viewProjectionModel: simd_float4x4
    /// Upper-left 3x3 is viewLinear * modelLinear (scene-local -> view
    /// linear transform), padded to float4x4 for stable alignment.
    var linearA: simd_float4x4
    var cameraWorld: SIMD4<Float>
    var renderSizeFocal: SIMD4<Float>
    var params0: SIMD4<Float>
    var params1: SIMD4<Float>
    var splatCount: UInt32
    var indexedSplatCount: UInt32
    var chunkCount: UInt32
    var indexOffset: UInt32
    /// x: active highlight count (0...2).
    var highlightMeta: SIMD4<Float>
    var highlight0: GaussianSplatHighlightUniform
    var highlight1: GaussianSplatHighlightUniform
    /// xyz: world-space reveal centre, w: visibility radius.
    var revealCenterRadius: SIMD4<Float>
    /// x: softness, y: enabled (0 or 1).
    var revealParams: SIMD4<Float>
}

private struct ResolvedSplatHighlights {
    var meta = SIMD4<Float>(repeating: 0)
    var first = GaussianSplatHighlightUniform()
    var second = GaussianSplatHighlightUniform()
}

private struct ResolvedSplatReveal {
    var centerRadius = SIMD4<Float>(repeating: 0)
    var params = SIMD4<Float>(repeating: 0)
}

// MARK: - Host

@MainActor
final class GaussianSplatRendererHost {
    static let shared = GaussianSplatRendererHost()

    private var renderer: GaussianSplatRenderer?

    func start(layerRenderer: LayerRenderer, model: GaussianSplatViewerModel) {
        guard model.hasScene else {
            model.fail("No scene selected.")
            return
        }

        renderer?.stop()
        let renderer = GaussianSplatRenderer(
            layerRenderer: layerRenderer,
            radURL: model.radURL,
            rootURL: model.rootURL,
            plyURL: model.plyURL,
            reprojectionEnabled: model.reprojectionEnabled,
            navigation: model.navigation,
            settings: model.viewSettings,
            effects: model.effects,
            onStatus: { [weak model] text in
                Task { @MainActor in model?.report(text) }
            },
            onClosed: { [weak model] in
                Task { @MainActor in model?.isSpaceOpen = false }
            }
        )
        self.renderer = renderer
        renderer.start()
    }

    func stop() {
        renderer?.stop()
        renderer = nil
    }
}

// MARK: - Renderer

private struct DepthSplitEntry {
    let effect: any GaussianSplatEffect
    let distance: Float
    let order: Int
}

nonisolated final class GaussianSplatRenderer: @unchecked Sendable {
    /// Device-debug override: `--detail-budget=700000` forces the streamer
    /// budget regardless of the app's gallery preset / UI slider.
    private static let launchBudgetOverride: Int? = {
        let arguments = CommandLine.arguments
        var raw: String?
        if let index = arguments.firstIndex(of: "--detail-budget"),
           index + 1 < arguments.count {
            raw = arguments[index + 1]
        }
        if let value = arguments.first(where: { $0.hasPrefix("--detail-budget=") }) {
            raw = String(value.dropFirst("--detail-budget=".count))
        }
        guard let raw, let value = Int(raw) else { return nil }
        return min(2_000_000, max(1, value))
    }()

    private let layerRenderer: LayerRenderer
    private let radURL: URL?
    private let rootURL: URL?
    private let plyURL: URL?
    private let reprojectionEnabled: Bool
    private let navigation: SplatNavigationState
    private let settings: SplatViewSettings
    private let effects: [any GaussianSplatEffect]
    private let onStatus: @MainActor @Sendable (String) -> Void
    private let onClosed: @MainActor @Sendable () -> Void

    private var thread: Thread?
    private var shouldStop = false
    private let arSession = ARKitSession()
    private let worldTracking = WorldTrackingProvider()
    private var source: (any SplatFrameSource)?
    private var sceneModel: simd_float4x4?
    private var baseSceneModel: simd_float4x4?
    /// Fixed world-space pivot for virtual yaw. Using the live head position
    /// makes the scene drift when the wearer physically moves, and the turn
    /// axis slides with them. The pivot is reset on placement/recenter.
    private var navigationPivot: SIMD3<Float>?
    private var lastNavigationTime: CFTimeInterval = 0
    private let maxBuffersInFlight = 3
    private let endFrameEvent: MTLSharedEvent
    private var committedFrameIndex: UInt64
    private var portalStencilTextures = [LayerRenderer.Drawable.Target: MTLTexture]()

    /// Shared quad index pattern: 1024 quads as two triangles each. Instancing
    /// this pattern keeps the per-draw instance count low while the vertex
    /// shader looks up one sorted index per quad.
    private static let indexedSplatCount = 1024

    init(
        layerRenderer: LayerRenderer,
        radURL: URL?,
        rootURL: URL?,
        plyURL: URL?,
        reprojectionEnabled: Bool,
        navigation: SplatNavigationState,
        settings: SplatViewSettings,
        effects: [any GaussianSplatEffect] = [],
        onStatus: @escaping @MainActor @Sendable (String) -> Void,
        onClosed: @escaping @MainActor @Sendable () -> Void
    ) {
        self.layerRenderer = layerRenderer
        self.radURL = radURL
        self.rootURL = rootURL
        self.plyURL = plyURL
        self.reprojectionEnabled = reprojectionEnabled
        self.navigation = navigation
        self.settings = settings
        self.effects = effects
        self.onStatus = onStatus
        self.onClosed = onClosed
        let event = layerRenderer.device.makeSharedEvent()!
        event.signaledValue = UInt64(3)
        self.endFrameEvent = event
        self.committedFrameIndex = UInt64(3)
    }

    private static let maxHighlights = 2

    /// Converts app-supplied highlights into fixed uniform values. Values are
    /// sanitized and capped so a misbehaving effect cannot feed NaNs or
    /// unbounded loops into the splat shader.
    private static func resolveHighlights(
        effects: [any GaussianSplatEffect],
        frame: GaussianSplatFrameContext
    ) -> ResolvedSplatHighlights {
        var resolved = ResolvedSplatHighlights()
        guard !effects.isEmpty else { return resolved }
        var count = 0
        for effect in effects {
            for highlight in effect.splatHighlights(frame: frame) {
                guard let uniform = sanitizeHighlight(highlight) else { continue }
                if count == 0 {
                    resolved.first = uniform
                } else if count == 1 {
                    resolved.second = uniform
                } else {
                    resolved.meta.x = Float(count)
                    return resolved
                }
                count += 1
                if count >= maxHighlights { break }
            }
            if count >= maxHighlights { break }
        }
        resolved.meta.x = Float(count)
        return resolved
    }

    private static func sanitizeHighlight(
        _ highlight: GaussianSplatHighlight
    ) -> GaussianSplatHighlightUniform? {
        let center = highlight.center
        guard center.x.isFinite, center.y.isFinite, center.z.isFinite,
              highlight.radius.isFinite, highlight.radius > 0,
              highlight.width.isFinite, highlight.width > 0,
              highlight.intensity.isFinite, highlight.intensity > 0 else {
            return nil
        }
        let color = highlight.color
        guard color.x.isFinite, color.y.isFinite, color.z.isFinite,
              highlight.alphaBoost.isFinite,
              highlight.bandFrequency.isFinite,
              highlight.bandPhase.isFinite,
              highlight.bandStrength.isFinite else {
            return nil
        }
        let red = min(max(color.x, 0), 16)
        let green = min(max(color.y, 0), 16)
        let blue = min(max(color.z, 0), 16)
        let alphaBoost = min(max(highlight.alphaBoost, 0), 1)
        if red <= 0 && green <= 0 && blue <= 0 && alphaBoost <= 0 {
            return nil
        }
        var uniform = GaussianSplatHighlightUniform()
        uniform.centerRadius = SIMD4<Float>(
            center.x, center.y, center.z, highlight.radius
        )
        uniform.shape = SIMD4<Float>(
            max(highlight.width, 1e-4),
            min(highlight.intensity, 1024),
            highlight.bandFrequency,
            highlight.bandPhase
        )
        uniform.colorAlpha = SIMD4<Float>(red, green, blue, alphaBoost)
        uniform.band = SIMD4<Float>(
            min(max(highlight.bandStrength, 0), 1),
            0,
            0,
            0
        )
        return uniform
    }

    /// Resolves the first valid app-supplied visibility sphere. One mask per
    /// frame is enough for an opening reveal and keeps the shader branchless
    /// when idle.
    private static func resolveReveal(
        effects: [any GaussianSplatEffect],
        frame: GaussianSplatFrameContext
    ) -> ResolvedSplatReveal {
        var resolved = ResolvedSplatReveal()
        guard !effects.isEmpty else { return resolved }
        for effect in effects {
            guard let reveal = effect.splatReveal(frame: frame) else { continue }
            guard let uniform = sanitizeReveal(reveal) else { continue }
            return uniform
        }
        return resolved
    }

    private static func sanitizeReveal(
        _ reveal: GaussianSplatRevealSphere
    ) -> ResolvedSplatReveal? {
        let center = reveal.center
        guard center.x.isFinite, center.y.isFinite, center.z.isFinite,
              reveal.radius.isFinite, reveal.radius >= 0,
              reveal.softness.isFinite else {
            return nil
        }
        var uniform = ResolvedSplatReveal()
        uniform.centerRadius = SIMD4<Float>(
            center.x,
            center.y,
            center.z,
            min(reveal.radius, 1e6)
        )
        uniform.params = SIMD4<Float>(
            min(max(reveal.softness, 0), 1e6),
            1,
            0,
            0
        )
        return uniform
    }

    private func report(_ text: String) {
        SplatLog.write("status: \(text)")
        let status = onStatus
        Task { @MainActor in status(text) }
    }

    private func closed() {
        SplatLog.write("renderer closed")
        let handler = onClosed
        Task { @MainActor in handler() }
    }

    func start() {
        let thread = Thread { [weak self] in self?.run() }
        thread.name = "GaussianSplatRenderer"
        thread.qualityOfService = .userInteractive
        thread.stackSize = 1 << 20
        self.thread = thread
        thread.start()
    }

    func stop() {
        shouldStop = true
    }

    // MARK: Render loop

    private func run() {
        SplatLog.write("renderer run scene=\(plyURL?.path ?? radURL?.path ?? "none") root=\(rootURL?.path ?? "none") reprojection=\(reprojectionEnabled) build=stereo-two-pass-foveated-2026-12-14 lib=\(GaussianSplatRenderVersion.current)")
        if WorldTrackingProvider.isSupported {
            Task {
                do {
                    try await self.arSession.run([self.worldTracking])
                    SplatLog.write("ARKit world tracking running")
                } catch {
                    SplatLog.write("ARKit world tracking failed: \(error.localizedDescription)")
                }
            }
        } else {
            SplatLog.write("ARKit world tracking unsupported")
        }
        report("Opening \(plyURL?.lastPathComponent ?? radURL?.lastPathComponent ?? "scene")…")

        let device = layerRenderer.device
        guard let queue = device.makeCommandQueue() else {
            report("Metal command queue unavailable.")
            closed()
            return
        }

        let source: any SplatFrameSource
        if let plyURL {
            source = SplatPLYSource(url: plyURL, device: device) { [weak self] text in
                self?.report(text)
            }
        } else if let radURL, let rootURL {
            let archive: SplatArchive
            do {
                archive = try SplatArchive.load(radURL: radURL, root: rootURL)
            } catch {
                report("RAD load failed: \(error.localizedDescription)")
                closed()
                return
            }
            source = SplatStreamer(
                archive: archive,
                device: device,
                budget: Self.launchBudgetOverride ?? settings.currentBudget()
            )
        } else {
            report("No scene selected.")
            closed()
            return
        }
        self.source = source
        source.start()

        report("Loaded \(plyURL?.lastPathComponent ?? radURL?.lastPathComponent ?? "scene"). Preparing Metal…")

        let portalStencilFormat = layerRenderer.configuration.drawableRenderContextStencilFormat
        let usesPortalMask = layerRenderer.configuration.layout == .layered
            && portalStencilFormat != .invalid
        let pipelineStencilFormat: MTLPixelFormat = usesPortalMask ? portalStencilFormat : .invalid
        let pipelineSampleCount = usesPortalMask
            ? max(1, layerRenderer.configuration.drawableRenderContextRasterSampleCount)
            : 1
        let library: MTLLibrary
        let pipeline: MTLRenderPipelineState
        let depthState: MTLDepthStencilState
        let depthWriteState: MTLDepthStencilState
        let constantDepthState: MTLDepthStencilState
        let constantDepthPipeline: MTLRenderPipelineState?
        let hudPipeline: MTLRenderPipelineState?
        let quadIndexBuffer: MTLBuffer
        var amplificationAvailable = true
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
            guard let vertex = library.makeFunction(name: "splatVertex"),
                  let fragment = library.makeFunction(name: "splatFragment") else {
                throw NSError(domain: "GaussianSplat", code: 1, userInfo: [
                    NSLocalizedDescriptionKey: "splat shader functions not found"
                ])
            }

            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vertex
            descriptor.fragmentFunction = fragment
            descriptor.inputPrimitiveTopology = .triangle
            descriptor.colorAttachments[0].pixelFormat = layerRenderer.configuration.colorFormat
            descriptor.depthAttachmentPixelFormat = layerRenderer.configuration.depthFormat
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

            do {
                pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                // Devices/layers without stereo amplification fall back to
                // one pass per eye rather than failing the whole viewer.
                descriptor.maxVertexAmplificationCount = 1
                pipeline = try device.makeRenderPipelineState(descriptor: descriptor)
                amplificationAvailable = false
            }

            if let constantVertex = library.makeFunction(name: "constantDepthVertex"),
               let constantFragment = library.makeFunction(name: "constantDepthFragment") {
                let constantDescriptor = MTLRenderPipelineDescriptor()
                constantDescriptor.vertexFunction = constantVertex
                constantDescriptor.fragmentFunction = constantFragment
                constantDescriptor.inputPrimitiveTopology = .triangle
                constantDescriptor.colorAttachments[0].pixelFormat =
                    layerRenderer.configuration.colorFormat
                constantDescriptor.colorAttachments[0].writeMask = []
                constantDescriptor.depthAttachmentPixelFormat =
                    layerRenderer.configuration.depthFormat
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

            if let hudVertex = library.makeFunction(name: "gaussianSplatHUDVertex"),
               let hudFragment = library.makeFunction(name: "gaussianSplatHUDFragment") {
                let hudDescriptor = MTLRenderPipelineDescriptor()
                hudDescriptor.vertexFunction = hudVertex
                hudDescriptor.fragmentFunction = hudFragment
                hudDescriptor.inputPrimitiveTopology = .triangle
                hudDescriptor.colorAttachments[0].pixelFormat =
                    layerRenderer.configuration.colorFormat
                hudDescriptor.depthAttachmentPixelFormat =
                    layerRenderer.configuration.depthFormat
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
                hudPipeline = try? device.makeRenderPipelineState(
                    descriptor: hudDescriptor
                )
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
            depthState = device.makeDepthStencilState(descriptor: colorDepth)!

            let fallbackDepth = MTLDepthStencilDescriptor()
            fallbackDepth.depthCompareFunction = .always
            fallbackDepth.isDepthWriteEnabled = true
            fallbackDepth.frontFaceStencil = portalStencil
            fallbackDepth.backFaceStencil = portalStencil
            depthWriteState = device.makeDepthStencilState(descriptor: fallbackDepth)!

            let constantDepth = MTLDepthStencilDescriptor()
            constantDepth.depthCompareFunction = .greater
            constantDepth.isDepthWriteEnabled = true
            constantDepth.frontFaceStencil = portalStencil
            constantDepth.backFaceStencil = portalStencil
            constantDepthState = device.makeDepthStencilState(descriptor: constantDepth)!

            // Corner order: 0=(-1,-1), 1=(-1,+1), 2=(+1,-1), 3=(+1,+1).
            var quadIndices = [UInt32](
                repeating: 0,
                count: Self.indexedSplatCount * 6
            )
            for quad in 0..<Self.indexedSplatCount {
                let vertex = UInt32(quad * 4)
                let base = quad * 6
                quadIndices[base + 0] = vertex + 0
                quadIndices[base + 1] = vertex + 1
                quadIndices[base + 2] = vertex + 2
                quadIndices[base + 3] = vertex + 1
                quadIndices[base + 4] = vertex + 2
                quadIndices[base + 5] = vertex + 3
            }
            guard let indexBuffer = device.makeBuffer(
                bytes: quadIndices,
                length: quadIndices.count * MemoryLayout<UInt32>.stride,
                options: .storageModeShared
            ) else {
                throw NSError(domain: "GaussianSplat", code: 2, userInfo: [
                    NSLocalizedDescriptionKey: "quad index buffer allocation failed"
                ])
            }
            quadIndexBuffer = indexBuffer
        } catch {
            report("Metal pipeline failed: \(error.localizedDescription)")
            closed()
            return
        }

        var activeEffects: [any GaussianSplatEffect] = []
        for effect in effects {
            do {
                try effect.makeResources(
                    device: device,
                    colorFormat: layerRenderer.configuration.colorFormat,
                    depthFormat: layerRenderer.configuration.depthFormat,
                    stencilFormat: pipelineStencilFormat,
                    sampleCount: pipelineSampleCount
                )
                activeEffects.append(effect)
            } catch {
                SplatLog.write(
                    "effect setup failed name=\(String(describing: type(of: effect))) error=\(error.localizedDescription)"
                )
                effect.teardown()
            }
        }
        defer {
            for effect in activeEffects {
                effect.teardown()
            }
        }

        report(plyURL == nil ? "Streaming scene. Waiting for the first cut…" : "Parsing PLY…")

        let disableAmplification = CommandLine.arguments.contains("--no-amplification")
            || !amplificationAvailable
            || (layerRenderer.configuration.layout != .layered
                && !CommandLine.arguments.contains("--amplification"))
        SplatLog.write("stereo path layered-capable=\(amplificationAvailable) disabled=\(disableAmplification) foveation=\(layerRenderer.configuration.isFoveationEnabled) layout=\(layerRenderer.configuration.layout) portalStencilFmt=\(portalStencilFormat.rawValue) portalSamples=\(pipelineSampleCount) usesPortalMask=\(usesPortalMask)")

        // Per-frame residency sets for the layered/portal path, mirroring the
        // Apple Compositor Services template and the minimal probe.
        var frameResidencySets: [MTLResidencySet] = []
        #if !targetEnvironment(simulator)
        if layerRenderer.configuration.layout == .layered {
            let residencyDescriptor = MTLResidencySetDescriptor()
            residencyDescriptor.initialCapacity = 2
            frameResidencySets = (0..<3).compactMap { _ in
                try? device.makeResidencySet(descriptor: residencyDescriptor)
            }
        }
        #endif
        var frameResidencyIndex = 0
        var lastStatusTime: CFTimeInterval = 0
        var lastUserBudget = Self.launchBudgetOverride ?? settings.currentBudget()
        var lastBudget = lastUserBudget
        var appliedBudget = lastBudget
        var budgetChangedAt = CACurrentMediaTime()
        var fpsWindowStart = CACurrentMediaTime()
        var fpsFrames = 0
        var lastRenderMS: Double = 0
        var loggedDisplayInfo = false
        var effectSessionStart: CFTimeInterval = 0
        var lastEffectFrameTime: CFTimeInterval = 0
        var loggedLayeredEffectSkip = false
        // Adaptive quality/budget is opt-in: by default the renderer honours
        // the requested budget and user Gaussian settings exactly.
        let arguments = CommandLine.arguments
        let adaptiveAll = arguments.contains("--adaptive")
        var governor = SplatQualityGovernor(
            qualityEnabled: (adaptiveAll || arguments.contains("--adaptive-quality"))
                && !arguments.contains("--no-adaptive-quality"),
            budgetEnabled: (adaptiveAll || arguments.contains("--adaptive-budget"))
                && !arguments.contains("--no-adaptive-budget")
        )
        let useTimingWait = !CommandLine.arguments.contains("--no-timing-wait")
        var updateAccumMS: Double = 0
        var waitAccumMS: Double = 0
        var effectiveQuality = governor.effective(
            userMaxStdDev: settings.currentMaxStdDev(),
            thermal: ProcessInfo.processInfo.thermalState
        )

        while layerRenderer.state != .invalidated && !shouldStop {
            if layerRenderer.state == .paused {
                layerRenderer.waitUntilRunning()
                continue
            }
            autoreleasepool {
                guard let frame = layerRenderer.queryNextFrame() else { return }
                guard endFrameEvent.wait(
                    untilSignaledValue: committedFrameIndex - UInt64(maxBuffersInFlight),
                    timeoutMS: 10000
                ) else { return }
                frame.startUpdate()
                frame.endUpdate()

                if useTimingWait, let timing = frame.predictTiming() {
                    let waitStart = CACurrentMediaTime()
                    LayerRenderer.Clock().wait(until: timing.optimalInputTime)
                    waitAccumMS += (CACurrentMediaTime() - waitStart) * 1000
                }

                guard let commandBuffer = queue.makeCommandBuffer() else { return }
                let drawables: [LayerRenderer.Drawable]
                if #available(visionOS 26.0, *) {
                    drawables = frame.queryDrawables()
                } else {
                    drawables = frame.queryDrawable().map { [$0] } ?? []
                }
                guard let drawable = drawables.first(where: { $0.target == .builtIn }) ?? drawables.first else {
                    // The frame is invalid when the layer is paused/invalidated.
                    SplatLog.write("frame has no drawables; state=\(String(describing: layerRenderer.state))")
                    return
                }

                frame.startSubmission()

                var frameResidencySet: MTLResidencySet?
                if !frameResidencySets.isEmpty {
                    frameResidencyIndex = (frameResidencyIndex + 1) % frameResidencySets.count
                    let set = frameResidencySets[frameResidencyIndex]
                    set.removeAllAllocations()
                    set.commit()
                    commandBuffer.useResidencySet(set)
                    frameResidencySet = set
                }

                // Compositor Services expects the predicted ARKit device anchor
                // for this frame's presentation time, not the current time.
                let hostNow = CACurrentMediaTime()
                let untilPresentation = LayerRenderer.Clock().now
                    .duration(to: drawable.frameTiming.presentationTime)
                let presentationTimestamp = hostNow
                    + Double(untilPresentation.components.seconds)
                    + Double(untilPresentation.components.attoseconds) * 1e-18
                var head = matrix_identity_float4x4
                if CommandLine.arguments.contains("--fixed-camera") {
                    drawable.deviceAnchor = nil
                } else if worldTracking.state == .running,
                   let anchor = worldTracking.queryDeviceAnchor(atTimestamp: presentationTimestamp) {
                    head = anchor.originFromAnchorTransform
                    drawable.deviceAnchor = reprojectionEnabled ? anchor : nil
                } else if let anchor = drawable.deviceAnchor {
                    head = anchor.originFromAnchorTransform
                }
                let views = drawable.views
                guard let firstView = views.first else {
                    SplatLog.write("frame has no views")
                    frame.endSubmission()
                    return
                }

                if baseSceneModel == nil, let eyeHeight = settings.currentFixedEyeHeight() {
                    let model = simd_float4x4(
                        translation: SIMD3<Float>(0, -eyeHeight, 0)
                    )
                    baseSceneModel = model
                    navigationPivot = SIMD3(
                        head.columns.3.x, head.columns.3.y, head.columns.3.z
                    )
                    navigation.setScale(1)
                    SplatLog.write(
                        "scene placement fixedInterior eyeHeight=\(eyeHeight)"
                    )
                }
                if baseSceneModel == nil, source.isReady {
                    let center = source.placementCenter
                    let extent = source.placementExtent
                    let floorY = source.placementFloorY
                    let walkIn = extent > 4
                    let model = SplatStreamer.placementModel(
                        head: head,
                        center: center,
                        extent: extent,
                        floorY: floorY,
                        walkIn: walkIn
                    )
                    baseSceneModel = model
                    navigationPivot = SIMD3(head.columns.3.x, head.columns.3.y, head.columns.3.z)
                    // Default walk-in capture size is 15 m (30 m base * 0.5).
                    navigation.setScale(walkIn ? 0.5 : 1.0)
                    SplatLog.write("scene placement walkIn=\(walkIn) extent=\(extent) scale=\(simd_length(model.columns.0.xyz)) center=\(center) floorY=\(floorY)")
                }

                let centerCamera = head * firstView.transform
                let centerView = simd_inverse(centerCamera)
                let centerProjection = drawable.computeProjection(
                    convention: .rightUpBack,
                    viewIndex: 0
                )
                let viewport = firstView.textureMap.viewport
                let viewportSize = SIMD2<Float>(
                    max(Float(viewport.width), 1),
                    max(Float(viewport.height), 1)
                )
                let cameraWorld4 = centerView.columns.3
                let cameraWorld = SIMD3(
                    cameraWorld4.x, cameraWorld4.y, cameraWorld4.z
                )
                // Camera +Z points backwards; -Z is the current gaze direction
                // in world space. Extract it from camera-to-world, not from the
                // world-to-view matrix's third column (that is only correct for
                // rotation-free or axis-aligned views).
                let forward = -simd_normalize(centerCamera.columns.2.xyz)
                // Match gaussian-splat-lite's view scoring: pixels per world
                // unit is the larger of the x/y projection scales at one metre.
                let pixelScale = max(
                    0.5 * viewportSize.x * abs(centerProjection[0][0]),
                    0.5 * viewportSize.y * abs(centerProjection[1][1])
                )
                let camera = SplatCamera(
                    position: cameraWorld,
                    forward: forward,
                    viewMatrix: centerView,
                    projectionMatrix: centerProjection,
                    pixelScale: pixelScale,
                    viewportSize: viewportSize
                )

                let userBudget = Self.launchBudgetOverride ?? settings.currentBudget()
                if userBudget != lastUserBudget {
                    // Preserve the currently effective detail budget across a
                    // user slider change instead of spiking back to the new
                    // requested maximum (which would overload the GPU again).
                    governor.adjustBudgetScale(
                        from: lastUserBudget,
                        to: userBudget
                    )
                    lastUserBudget = userBudget
                    budgetChangedAt = CACurrentMediaTime()
                }
                let requestedBudget = governor.effectiveBudget(userBudget: userBudget)
                if requestedBudget != lastBudget {
                    lastBudget = requestedBudget
                    budgetChangedAt = CACurrentMediaTime()
                }
                // Sliding the budget emits many values; wait for it to settle so
                // only one cut is built for the final value.
                if requestedBudget != appliedBudget,
                   CACurrentMediaTime() - budgetChangedAt > 0.25 {
                    appliedBudget = requestedBudget
                    source.setBudget(requestedBudget)
                    source.update(camera: camera)
                    if requestedBudget == userBudget {
                        report("detail budget: \(requestedBudget)")
                    } else {
                        report("detail budget: \(requestedBudget) (requested \(userBudget))")
                    }
                }

                // Virtual locomotion: integrate joystick velocity in the current
                // head basis and move the scene relative to the wearer.
                let now = CACurrentMediaTime()
                let dt = lastNavigationTime == 0 ? 0 : now - lastNavigationTime
                lastNavigationTime = now
                // Steer forward follows where the wearer is currently looking,
                // flattened to the horizontal plane.
                let gazeHorizontal = SIMD3<Float>(
                    -centerCamera.columns.2.x,
                    0,
                    -centerCamera.columns.2.z
                )
                let horizontalForward = simd_length(gazeHorizontal) > 1e-4
                    ? simd_normalize(gazeHorizontal)
                    : SIMD3<Float>(0, 0, -1)
                var navigationOffset = navigation.advance(
                    dt: Float(dt),
                    forwardDirection: horizontalForward
                )
                if navigation.consumeRecenter(), source.isReady {
                    if let eyeHeight = settings.currentFixedEyeHeight() {
                        baseSceneModel = simd_float4x4(
                            translation: SIMD3<Float>(0, -eyeHeight, 0)
                        )
                        navigationPivot = SIMD3(
                            head.columns.3.x,
                            head.columns.3.y,
                            head.columns.3.z
                        )
                        navigation.reset()
                        navigationOffset = .zero
                        SplatLog.write("recentered fixed interior scene")
                    } else {
                        let center = source.placementCenter
                        let extent = source.placementExtent
                        let floorY = source.placementFloorY
                        let recentered = SplatStreamer.placementModel(
                            head: head,
                            center: center,
                            extent: extent,
                            floorY: floorY,
                            walkIn: extent > 4
                        )
                        baseSceneModel = recentered
                        navigationPivot = SIMD3(
                            head.columns.3.x,
                            head.columns.3.y,
                            head.columns.3.z
                        )
                        navigation.reset()
                        navigationOffset = .zero
                        SplatLog.write("recentered scene in front of the current head")
                    }
                }

                if let eyeHeight = settings.currentFixedEyeHeight() {
                    let model = simd_float4x4(
                        translation: SIMD3<Float>(0, -eyeHeight, 0)
                    )
                    sceneModel = model
                    source.setSceneModel(model)
                } else if let baseSceneModel {
                    let scale = navigation.currentScale()
                    // Forward/back translates the scene opposite the virtual
                    // heading. Left/right yaws it about the fixed placement
                    // pivot. Apply the translation first, so the yaw pivot is
                    // the wearer's standing position, not a point that slides
                    // with the accumulated movement.
                    let sceneYaw = navigation.currentSceneYaw()
                    let pivot = navigationPivot ?? SIMD3(
                        head.columns.3.x,
                        head.columns.3.y,
                        head.columns.3.z
                    )
                    let model = simd_float4x4(translation: pivot)
                        * simd_float4x4(rotationY: sceneYaw)
                        * simd_float4x4(translation: -pivot - navigationOffset)
                        * simd_float4x4(scale: scale)
                        * baseSceneModel
                    sceneModel = model
                    source.setSceneModel(model)
                }
                let modelNow = sceneModel ?? matrix_identity_float4x4
                var depthSplitEntries: [DepthSplitEntry] = []
                var unsplitDepthEffects: [any GaussianSplatEffect] = []
                if !activeEffects.isEmpty {
                    for (index, effect) in activeEffects.enumerated()
                    where effect.placement == .sceneDepth {
                        guard let local = effect.depthSplitLocalPoint else {
                            unsplitDepthEffects.append(effect)
                            continue
                        }
                        let world = modelNow * SIMD4<Float>(
                            local.x, local.y, local.z, 1
                        )
                        let distance = simd_distance(
                            camera.position,
                            SIMD3<Float>(world.x, world.y, world.z)
                        )
                        depthSplitEntries.append(DepthSplitEntry(
                            effect: effect,
                            distance: distance,
                            order: index
                        ))
                    }
                    depthSplitEntries.sort {
                        if abs($0.distance - $1.distance) > 1e-4 {
                            return $0.distance > $1.distance
                        }
                        return $0.order < $1.order
                    }
                    source.setDepthSplits(
                        distances: depthSplitEntries.map(\.distance)
                    )
                }
                // The source coalesces and rate-limits rebuilds; calling it every
                // frame is cheap and keeps the cut in sync with locomotion.
                let updateStart = CACurrentMediaTime()
                source.update(camera: camera)
                updateAccumMS += (CACurrentMediaTime() - updateStart) * 1000

                let current = source.currentFrame()
                let model = modelNow
                let renderStart = CACurrentMediaTime()

                if !loggedDisplayInfo {
                    loggedDisplayInfo = true
                    let color = drawable.colorTextures.first
                    let viewport = firstView.textureMap.viewport
                    if let rateMap = drawable.rasterizationRateMaps.first {
                        let physical = rateMap.physicalSize(layer: 0)
                        SplatLog.write("display color=\(color?.width ?? 0)x\(color?.height ?? 0) array=\(color?.arrayLength ?? 0) viewport=\(Int(viewport.width))x\(Int(viewport.height)) rateMaps=\(drawable.rasterizationRateMaps.count) layout=\(layerRenderer.configuration.layout) foveation=\(layerRenderer.configuration.isFoveationEnabled) screen=\(rateMap.screenSize.width)x\(rateMap.screenSize.height) physical=\(physical.width)x\(physical.height)")
                    } else {
                        SplatLog.write("display color=\(color?.width ?? 0)x\(color?.height ?? 0) array=\(color?.arrayLength ?? 0) viewport=\(Int(viewport.width))x\(Int(viewport.height)) rateMaps=0 layout=\(layerRenderer.configuration.layout) foveation=\(layerRenderer.configuration.isFoveationEnabled)")
                    }
                }

                let rateMap = drawable.rasterizationRateMaps.first
                let firstTextureIndex = Int(firstView.textureMap.textureIndex)
                guard firstTextureIndex >= 0,
                      firstTextureIndex < drawable.colorTextures.count else {
                    SplatLog.write("frame has no usable color texture")
                    commandBuffer.commit()
                    frame.endSubmission()
                    return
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
                    && !disableAmplification
                    && views.count >= 1
                    && views.count == layerRenderer.properties.viewCount
                    && sharedTexture
                    && firstColor.arrayLength >= views.count
                    && depthCoversViews
                let drawDepthPlane = settings.constantDepthEnabled()
                    && depthTexture != nil
                    && constantDepthPipeline != nil
                let splatDepthState = drawDepthPlane ? depthState : depthWriteState

                let thermalState = ProcessInfo.processInfo.thermalState
                effectiveQuality = governor.effective(
                    userMaxStdDev: settings.currentMaxStdDev(),
                    thermal: thermalState
                )
                let effectNow = CACurrentMediaTime()
                if effectSessionStart == 0 {
                    effectSessionStart = effectNow
                }
                let effectDt = lastEffectFrameTime == 0
                    ? 0
                    : Float(min(max(effectNow - lastEffectFrameTime, 0), 1.0 / 15.0))
                lastEffectFrameTime = effectNow
                let effectTime = Float(effectNow - effectSessionStart)
                let frameContext = GaussianSplatFrameContext(
                    time: effectTime,
                    dt: effectDt,
                    model: model,
                    cameraWorld: SIMD4(cameraWorld.x, cameraWorld.y, cameraWorld.z, 1),
                    qualityScale: effectiveQuality.scale,
                    thermalState: thermalState,
                    constantDepthProxyEnabled: drawDepthPlane,
                    sceneCenter: source.placementCenter,
                    sceneExtent: source.placementExtent,
                    sceneFloorY: source.placementFloorY,
                    sceneBoundsMin: source.boundsMin,
                    sceneBoundsMax: source.boundsMax
                )
                if !activeEffects.isEmpty {
                    for effect in activeEffects {
                        effect.encodeUpdate(
                            commandBuffer: commandBuffer,
                            frame: frameContext
                        )
                    }
                }
                // App effects may provide generic per-splat highlight shells
                // and a visibility sphere. Resolve once per frame so both eyes
                // share the same values.
                let splatHighlights = Self.resolveHighlights(
                    effects: activeEffects,
                    frame: frameContext
                )
                let splatReveal = Self.resolveReveal(
                    effects: activeEffects,
                    frame: frameContext
                )

                var uniforms: [GaussianSplatUniforms] = []
                uniforms.reserveCapacity(views.count)
                var eyeContexts: [GaussianSplatEyeContext] = []
                eyeContexts.reserveCapacity(views.count)
                var planeDepths: [Float] = []
                planeDepths.reserveCapacity(views.count)
                let focusWorld = model * SIMD4<Float>(
                    source.placementCenter.x,
                    source.placementCenter.y,
                    source.placementCenter.z,
                    1
                )
                let modelLinear = model.linear3x3
                for (index, view) in views.enumerated() {
                    let projection = drawable.computeProjection(
                        convention: .rightUpBack,
                        viewIndex: index
                    )
                    let viewMatrix = simd_inverse(head * view.transform)
                    let viewProjection = projection * viewMatrix
                    let viewModel = viewMatrix * model
                    let viewProjectionModel = viewProjection * model
                    let linearA = simd_float4x4.fromLinear3x3(
                        viewMatrix.linear3x3 * modelLinear
                    )
                    let viewport = view.textureMap.viewport
                    let size = SIMD2<Float>(
                        max(Float(viewport.width), 1),
                        max(Float(viewport.height), 1)
                    )
                    let eyeWorld = (head * view.transform).columns.3
                    let eyeWorld4 = SIMD4<Float>(eyeWorld.x, eyeWorld.y, eyeWorld.z, 1)
                    var clip = projection * viewMatrix * focusWorld
                    if clip.w <= 0 {
                        clip = SIMD4<Float>(0, 0, 0.99, 1)
                    }
                    let depth = max(0.001, min(0.999, clip.z / clip.w))
                    planeDepths.append(depth)
                    uniforms.append(GaussianSplatUniforms(
                        viewProjection: viewProjection,
                        viewMatrix: viewMatrix,
                        model: model,
                        viewModel: viewModel,
                        viewProjectionModel: viewProjectionModel,
                        linearA: linearA,
                        cameraWorld: eyeWorld4,
                        renderSizeFocal: SIMD4(
                            size.x,
                            size.y,
                            size.x * abs(projection[0][0]),
                            size.y * abs(projection[1][1])
                        ),
                        params0: SIMD4(
                            2.0,
                            effectiveQuality.maxStdDev,
                            0.5 / 255.0,
                            effectiveQuality.minPixelRadius
                        ),
                        params1: SIMD4(effectiveQuality.preBlur, 0, 0, 0),
                        splatCount: UInt32(current?.count ?? 0),
                        indexedSplatCount: UInt32(current?.indexedSplatCount ?? 0),
                        chunkCount: UInt32(current?.chunkTableCount ?? 0),
                        indexOffset: 0,
                        highlightMeta: splatHighlights.meta,
                        highlight0: splatHighlights.first,
                        highlight1: splatHighlights.second,
                        revealCenterRadius: splatReveal.centerRadius,
                        revealParams: splatReveal.params
                    ))
                    eyeContexts.append(GaussianSplatEyeContext(
                        viewProjection: viewProjection,
                        viewMatrix: viewMatrix,
                        cameraWorld: eyeWorld4,
                        viewport: GaussianSplatEffectViewport(
                            originX: Float(viewport.originX),
                            originY: Float(viewport.originY),
                            width: Float(viewport.width),
                            height: Float(viewport.height)
                        ),
                        logicalScreenSize: size,
                        eyeIndex: index,
                        eyeCount: views.count
                    ))
                }

                var retainedPortalStencilTexture: MTLTexture?
                var retainedPortalContext: LayerRenderer.Drawable.RenderContext?
                var retainedMSAAColor: MTLTexture?
                var retainedMSAADepth: MTLTexture?
                var retainedMSAAStencil: MTLTexture?
                if usesLayered {
                    let portalStencilValue: UInt8 = 200
                    let portalContext: LayerRenderer.Drawable.RenderContext? = usesPortalMask
                        ? drawable.addRenderContext(commandBuffer: commandBuffer)
                        : nil
                    retainedPortalContext = portalContext
                    let useMSAA = usesPortalMask && pipelineSampleCount > 1
                    func makeMSAA(_ pixelFormat: MTLPixelFormat) -> MTLTexture? {
                        let descriptor = MTLTextureDescriptor()
                        descriptor.textureType = .type2DMultisampleArray
                        descriptor.pixelFormat = pixelFormat
                        descriptor.width = firstColor.width
                        descriptor.height = firstColor.height
                        descriptor.arrayLength = views.count
                        descriptor.sampleCount = pipelineSampleCount
                        descriptor.mipmapLevelCount = 1
                        descriptor.usage = [.renderTarget]
                        descriptor.storageMode = .memoryless
                        return device.makeTexture(descriptor: descriptor)
                    }
                    if useMSAA {
                        retainedMSAAColor = makeMSAA(layerRenderer.configuration.colorFormat)
                        retainedMSAADepth = makeMSAA(layerRenderer.configuration.depthFormat)
                        retainedMSAAStencil = makeMSAA(portalStencilFormat)
                    }
                    let pass = MTLRenderPassDescriptor()
                    if let msaaColor = retainedMSAAColor {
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
                        if let msaaDepth = retainedMSAADepth {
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
                    if usesPortalMask {
                        let stencilTexture: MTLTexture?
                        if let msaaStencil = retainedMSAAStencil {
                            stencilTexture = msaaStencil
                        } else if portalStencilFormat == .stencil8 {
                            if let existing = portalStencilTextures[drawable.target],
                               existing.width == firstColor.width,
                               existing.height == firstColor.height,
                               existing.arrayLength == views.count {
                                stencilTexture = existing
                            } else {
                                let descriptor = MTLTextureDescriptor()
                                descriptor.textureType = .type2DArray
                                descriptor.pixelFormat = portalStencilFormat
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
                        retainedPortalStencilTexture = stencilTexture
                        pass.stencilAttachment.texture = stencilTexture
                        pass.stencilAttachment.loadAction = .clear
                        pass.stencilAttachment.clearStencil = 0
                        pass.stencilAttachment.storeAction = (useMSAA || portalStencilFormat != .stencil8)
                            ? .dontCare
                            : .store
                    }
                    pass.rasterizationRateMap = rateMap
                    pass.renderTargetArrayLength = views.count

                    if let frameResidencySet {
                        var allocations: [any MTLAllocation] = [firstColor]
                        if let depthTexture { allocations.append(depthTexture) }
                        if let stencil = retainedPortalStencilTexture,
                           stencil.pixelFormat == portalStencilFormat,
                           stencil.storageMode != .memoryless {
                            allocations.append(stencil)
                        }
                        frameResidencySet.addAllocations(allocations)
                        frameResidencySet.commit()
                    }

                    if let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass) {
                        if let portalContext {
                            portalContext.drawMaskOnStencilAttachment(
                                commandEncoder: encoder,
                                value: portalStencilValue
                            )
                            encoder.setStencilReferenceValue(UInt32(portalStencilValue))
                        }
                        encoder.setViewports(views.map(\.textureMap.viewport))
                        // Match the Apple progressive template: the vertex
                        // shaders select per-eye uniforms with amplification_id
                        // and let the amplification view mapping route each
                        // pass to its own viewport / render-target slice.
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

                        if drawDepthPlane, let constantDepthPipeline {
                            encodeDepthPlane(
                                encoder: encoder,
                                pipeline: constantDepthPipeline,
                                state: constantDepthState,
                                depths: planeDepths
                            )
                        }
                        for effect in activeEffects where effect.placement == .background {
                            effect.encodeLayeredDraw(
                                encoder: encoder,
                                eyes: eyeContexts
                            )
                        }

                        encodeSplats(
                            encoder: encoder,
                            frame: current,
                            uniformValues: uniforms,
                            pipeline: pipeline,
                            depthState: splatDepthState,
                            quadIndexBuffer: quadIndexBuffer
                        )
                        for effect in activeEffects where effect.placement == .foreground {
                            effect.encodeLayeredDraw(
                                encoder: encoder,
                                eyes: eyeContexts
                            )
                        }

                        encodeHUD(
                            encoder: encoder,
                            views: views,
                            pipeline: hudPipeline,
                            depthState: depthWriteState,
                            device: device
                        )
                        if let portalContext {
                            portalContext.endEncoding(commandEncoder: encoder)
                        } else {
                            encoder.endEncoding()
                        }
                    } else if usesPortalMask {
                        SplatLog.write("portal pass encoder failed (nil)")
                    }
                } else {
                    for (index, view) in views.enumerated() {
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
                            red: 0.0, green: 0.0, blue: 0.0, alpha: 1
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
                            SplatLog.write("makeRenderCommandEncoder FAILED view=\(index) fmt=\(color.pixelFormat.rawValue) type=\(color.textureType.rawValue) depth=\(depth.map { "\($0.pixelFormat.rawValue)/\($0.textureType.rawValue)" } ?? "nil")")
                            continue
                        }
                        encoder.setViewport(view.textureMap.viewport)
                        if drawDepthPlane, let constantDepthPipeline {
                            let depthValue = planeDepths.indices.contains(index)
                                ? planeDepths[index]
                                : 0.01
                            encodeDepthPlane(
                                encoder: encoder,
                                pipeline: constantDepthPipeline,
                                state: constantDepthState,
                                depths: [depthValue, depthValue]
                            )
                        }
                        let eyeContext = eyeContexts.indices.contains(index)
                            ? eyeContexts[index]
                            : nil
                        let totalSplats = current?.count ?? 0
                        let splitCounts = current?.splitCounts ?? []
                        let splitsMatch = eyeContext != nil
                            && !depthSplitEntries.isEmpty
                            && totalSplats > 0
                            && splitCounts.count == depthSplitEntries.count
                        if let eyeContext {
                            encodeEffects(
                                encoder: encoder,
                                placement: .background,
                                effects: activeEffects,
                                eye: eyeContext
                            )
                            for effect in unsplitDepthEffects {
                                effect.encodeDraw(encoder: encoder, eye: eyeContext)
                            }
                        }
                        let uniformValues = [uniforms[index]]
                        if let eyeContext, splitsMatch {
                            // Interleave sorted splats and scene-depth effects
                            // from far to near. Each split boundary is a
                            // cumulative far-entry count for that plane.
                            var cursor = 0
                            for (splitIndex, entry) in depthSplitEntries.enumerated() {
                                let boundary = min(
                                    max(splitCounts[splitIndex], cursor),
                                    totalSplats
                                )
                                if boundary > cursor {
                                    encodeSplats(
                                        encoder: encoder,
                                        frame: current,
                                        // A dedicated pass has no amplification, so the
                                        // shader always reads uniform slot 0.
                                        uniformValues: uniformValues,
                                        pipeline: pipeline,
                                        depthState: splatDepthState,
                                        quadIndexBuffer: quadIndexBuffer,
                                        indexRange: cursor..<boundary
                                    )
                                }
                                entry.effect.encodeDraw(
                                    encoder: encoder,
                                    eye: eyeContext
                                )
                                cursor = boundary
                            }
                            if cursor < totalSplats {
                                encodeSplats(
                                    encoder: encoder,
                                    frame: current,
                                    // A dedicated pass has no amplification, so the
                                    // shader always reads uniform slot 0.
                                    uniformValues: uniformValues,
                                    pipeline: pipeline,
                                    depthState: splatDepthState,
                                    quadIndexBuffer: quadIndexBuffer,
                                    indexRange: cursor..<totalSplats
                                )
                            }
                        } else {
                            // No usable split data (e.g. direct PLY or a frame
                            // still being rebuilt): keep scene-depth effects in
                            // front of far splats as the original fallback did.
                            if let eyeContext {
                                for entry in depthSplitEntries {
                                    entry.effect.encodeDraw(
                                        encoder: encoder,
                                        eye: eyeContext
                                    )
                                }
                            }
                            encodeSplats(
                                encoder: encoder,
                                frame: current,
                                // A dedicated pass has no amplification, so the
                                // shader always reads uniform slot 0.
                                uniformValues: uniformValues,
                                pipeline: pipeline,
                                depthState: splatDepthState,
                                quadIndexBuffer: quadIndexBuffer
                            )
                        }
                        if let eyeContext {
                            encodeEffects(
                                encoder: encoder,
                                placement: .foreground,
                                effects: activeEffects,
                                eye: eyeContext
                            )
                        }
                        encodeHUD(
                            encoder: encoder,
                            views: [view],
                            pipeline: hudPipeline,
                            depthState: depthWriteState,
                            device: device
                        )
                        encoder.endEncoding()
                    }
                }

                // Keep the chunk buffers alive until the GPU is done with this
                // frame, even if the source evicts and releases them first.
                // The frame lease keeps the sorted-index slot from being
                // rewritten while the GPU still reads it; the frame also
                // retains every referenced chunk buffer.
                let retainedFrame = current
                let retainedStencil = retainedPortalStencilTexture
                let retainedContext = retainedPortalContext
                let retainedMSAA = (retainedMSAAColor, retainedMSAADepth, retainedMSAAStencil)
                commandBuffer.addCompletedHandler { completed in
                    if completed.status == .error {
                        SplatLog.write(
                            "command buffer error: \(String(describing: completed.error))"
                        )
                    }
                    SplatStats.shared.recordGPU(
                        ms: max(0, completed.gpuEndTime - completed.gpuStartTime) * 1000
                    )
                    _ = retainedFrame
                    _ = retainedStencil
                    _ = retainedContext
                    _ = retainedMSAA
                }

                // Compositor Services requires a present event for the drawable
                // immediately before the command buffer is committed.
                committedFrameIndex += 1
                commandBuffer.encodeSignalEvent(endFrameEvent, value: committedFrameIndex)
                drawable.encodePresent(commandBuffer: commandBuffer)
                commandBuffer.commit()
                frame.endSubmission()
                lastRenderMS = (CACurrentMediaTime() - renderStart) * 1000
                fpsFrames += 1

                if let current, now - lastStatusTime > 1.0 {
                    lastStatusTime = now
                    let statusNow = CACurrentMediaTime()
                    let elapsed = statusNow - fpsWindowStart
                    let windowFrames = max(1, fpsFrames)
                    let fps = elapsed > 0 ? Double(fpsFrames) / elapsed : 0
                    let frameMS = elapsed > 0 ? elapsed * 1000 / Double(windowFrames) : 0
                    let avgUpdateMS = updateAccumMS / Double(windowFrames)
                    let avgWaitMS = waitAccumMS / Double(windowFrames)
                    updateAccumMS = 0
                    waitAccumMS = 0
                    SplatStats.shared.recordFrame(
                        fps: fps,
                        renderMS: lastRenderMS,
                        frameMS: frameMS,
                        updateMS: avgUpdateMS,
                        waitMS: avgWaitMS
                    )
                    SplatStats.shared.recordReprojection(reprojectionEnabled)
                    fpsFrames = 0
                    fpsWindowStart = statusNow
                    let thermal = ProcessInfo.processInfo.thermalState
                    governor.update(
                        now: statusNow,
                        frameMS: frameMS,
                        waitMS: avgWaitMS,
                        thermal: thermal
                    )
                    let quality = governor.effective(
                        userMaxStdDev: settings.currentMaxStdDev(),
                        thermal: thermal
                    )
                    let effectiveBudget = governor.effectiveBudget(userBudget: userBudget)
                    SplatStats.shared.recordQuality(
                        scale: quality.scale,
                        effectiveMaxStdDev: quality.maxStdDev,
                        minPixelRadius: quality.minPixelRadius,
                        preBlur: quality.preBlur,
                        budgetScale: governor.budgetScale,
                        requestedBudget: userBudget,
                        effectiveBudget: effectiveBudget
                    )
                    let stats = SplatStats.shared.current()
                    SplatLog.write(String(
                        format: "stats fps=%.1f frame=%.1f gpu=%.1f render=%.1f update=%.2f wait=%.2f build=%.0f cut=%.0f sort=%.0f buffer=%.0f splats=%d coarse=%d budget=%d req=%d bscale=%.2f chunks=%d/%d thermal=%d std=%.2f qual=%.2f effStd=%.2f minPx=%.2f preBlur=%.2f mem=%dMB",
                        stats.fps, stats.frameMS, stats.gpuMS, stats.renderMS,
                        stats.updateMS, stats.waitMS,
                        stats.buildTotalMS, stats.cutMS, stats.sortMS,
                        stats.bufferMS, stats.splats, stats.coarse,
                        stats.budget, stats.requestedBudget, stats.budgetScale,
                        stats.residentChunks, stats.totalChunks,
                        thermal.rawValue,
                        settings.currentMaxStdDev(),
                        stats.qualityScale, stats.effectiveMaxStdDev,
                        stats.minPixelRadius, stats.preBlur,
                        device.currentAllocatedSize / 1_048_576
                    ))
                    report("Metal viewer: \(current.count) splats (\(current.coarseCount) coarse / \(current.leafCount) leaves), SH\(current.shDegree), \(source.statusDetail)")
                }
            }
        }

        report("Metal viewer closed.")
        closed()
    }

    // MARK: - Encoding helpers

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

    private func encodeEffects(
        encoder: MTLRenderCommandEncoder,
        placement: GaussianSplatEffectPlacement,
        effects: [any GaussianSplatEffect],
        eye: GaussianSplatEyeContext
    ) {
        for effect in effects where effect.placement == placement {
            effect.encodeDraw(encoder: encoder, eye: eye)
        }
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
        if let indexRange {
            _ = indexRange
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
              let hudTexture = GaussianSplatHUDOverlay.shared.snapshot(),
              hudTexture.device === device,
              let view = views.first else { return }
        let hudLayout = GaussianSplatHUDOverlay.shared.layoutSnapshot()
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
        // Write the requested HUD depth so compositor late-latching
        // reprojects it at that distance.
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

// MARK: - SIMD helpers

private extension SIMD4 where Scalar == Float {
    nonisolated var xyz: SIMD3<Float> { SIMD3(x, y, z) }
}

private extension simd_float4x4 {
    nonisolated var linear3x3: simd_float3x3 {
        simd_float3x3(columns: (
            SIMD3(columns.0.x, columns.0.y, columns.0.z),
            SIMD3(columns.1.x, columns.1.y, columns.1.z),
            SIMD3(columns.2.x, columns.2.y, columns.2.z)
        ))
    }

    nonisolated static func fromLinear3x3(_ matrix: simd_float3x3) -> simd_float4x4 {
        simd_float4x4(columns: (
            SIMD4(matrix.columns.0.x, matrix.columns.0.y, matrix.columns.0.z, 0),
            SIMD4(matrix.columns.1.x, matrix.columns.1.y, matrix.columns.1.z, 0),
            SIMD4(matrix.columns.2.x, matrix.columns.2.y, matrix.columns.2.z, 0),
            SIMD4(0, 0, 0, 1)
        ))
    }

    nonisolated init(scale: Float) {
        self.init(
            SIMD4(scale, 0, 0, 0),
            SIMD4(0, scale, 0, 0),
            SIMD4(0, 0, scale, 0),
            SIMD4(0, 0, 0, 1)
        )
    }

    nonisolated init(translation: SIMD3<Float>) {
        self.init(
            SIMD4(1, 0, 0, 0),
            SIMD4(0, 1, 0, 0),
            SIMD4(0, 0, 1, 0),
            SIMD4(translation.x, translation.y, translation.z, 1)
        )
    }

    nonisolated init(rotationY angle: Float) {
        let c = cos(angle)
        let s = sin(angle)
        self.init(
            SIMD4(c, 0, -s, 0),
            SIMD4(0, 1, 0, 0),
            SIMD4(s, 0, c, 0),
            SIMD4(0, 0, 0, 1)
        )
    }
}
