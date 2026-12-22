/*
 Gaussian Splat viewer — Compositor Services + Metal render loop.

 Driven by one `GaussianSplatSession`. The renderer owns the dedicated thread,
 frame pacing, ARKit anchor lookup, placement/navigation integration and
 uniform preparation; Metal resources, effect lifecycle, scene placement and
 pass encoding live in focused collaborators.
*/

import ARKit
import CompositorServices
import Foundation
import GaussianSplatCore
import Metal
import QuartzCore
import simd

nonisolated final class GaussianSplatRenderer: @unchecked Sendable {
    private static let maxBuffersInFlight = 3

    private let layerRenderer: LayerRenderer
    private let scene: GaussianSplatScene
    private let settings: GaussianSplatRenderSettings
    private let navigation: GaussianSplatNavigationController
    private let effects: [any GaussianSplatEffect]
    private let meshComposition: GaussianSplatSceneComposition
    private let meshMaterialPrograms: [GaussianSplatMeshMaterialProgramRegistration]
    private let stats: GaussianSplatStats
    private let hud: GaussianSplatHUDOverlay
    private let logger: SplatLogger
    private let onStatus: @MainActor @Sendable (String) -> Void
    private let onError: @MainActor @Sendable (String) -> Void
    private let onClosed: @MainActor @Sendable () -> Void

    private var thread: Thread?
    private let stopLock = NSLock()
    private var stopRequested = false

    private let arSession = ARKitSession()
    private let worldTracking = WorldTrackingProvider()
    private var arKitTask: Task<Void, Never>?

    private let endFrameEvent: MTLSharedEvent
    private var committedFrameIndex: UInt64

    init(
        layerRenderer: LayerRenderer,
        scene: GaussianSplatScene,
        settings: GaussianSplatRenderSettings,
        navigation: GaussianSplatNavigationController,
        effects: [any GaussianSplatEffect] = [],
        meshComposition: GaussianSplatSceneComposition = .empty,
        meshMaterialPrograms: [GaussianSplatMeshMaterialProgramRegistration] = [],
        stats: GaussianSplatStats,
        hud: GaussianSplatHUDOverlay,
        logger: SplatLogger,
        onStatus: @escaping @MainActor @Sendable (String) -> Void,
        onError: @escaping @MainActor @Sendable (String) -> Void,
        onClosed: @escaping @MainActor @Sendable () -> Void
    ) {
        self.layerRenderer = layerRenderer
        self.scene = scene
        self.settings = settings
        self.navigation = navigation
        self.effects = effects
        self.meshComposition = meshComposition
        self.meshMaterialPrograms = meshMaterialPrograms
        self.stats = stats
        self.hud = hud
        self.logger = logger
        self.onStatus = onStatus
        self.onError = onError
        self.onClosed = onClosed
        let event = layerRenderer.device.makeSharedEvent()!
        event.signaledValue = UInt64(Self.maxBuffersInFlight)
        self.endFrameEvent = event
        self.committedFrameIndex = UInt64(Self.maxBuffersInFlight)
    }

    private var isStopRequested: Bool {
        stopLock.lock()
        defer { stopLock.unlock() }
        return stopRequested
    }

    private func report(_ text: String) {
        logger.info("status: \(text)")
        let onStatus = onStatus
        Task { @MainActor in onStatus(text) }
    }

    private func forwardError(_ text: String) {
        let onError = onError
        Task { @MainActor in onError(text) }
    }

    private func reportError(_ text: String) {
        logger.error(text)
        forwardError(text)
    }

    private func closed() {
        logger.info("renderer closed")
        let onClosed = onClosed
        Task { @MainActor in onClosed() }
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
        stopLock.lock()
        stopRequested = true
        stopLock.unlock()
    }

    // MARK: - Render loop

    private func run() {
        var source: (any SplatFrameSource)?
        var effectHost: GaussianSplatEffectHost?
        var arKitStarted = false

        defer {
            arKitTask?.cancel()
            arKitTask = nil
            if arKitStarted {
                arSession.stop()
            }
            effectHost?.teardown()
            source?.shutdown()
            closed()
        }

        logger.info(
            "renderer run scene=\(scene.url.path) root=\(scene.rootURL.path) format=\(scene.format.rawValue) lib=\(GaussianSplatRenderVersion.current)"
        )
        if WorldTrackingProvider.isSupported {
            arKitStarted = true
            arKitTask = Task { [weak self] in
                guard let self else { return }
                do {
                    try await self.arSession.run([self.worldTracking])
                    self.logger.info("ARKit world tracking running")
                } catch {
                    self.logger.warning(
                        "ARKit world tracking failed: \(error.localizedDescription)"
                    )
                }
            }
        } else {
            logger.info("ARKit world tracking unsupported")
        }
        report("Opening \(scene.displayName)…")

        let device = layerRenderer.device
        guard let queue = device.makeCommandQueue() else {
            reportError("Metal command queue unavailable.")
            return
        }

        let initialConfig = settings.snapshot()
        do {
            let created = try Self.makeSource(
                scene: scene,
                device: device,
                config: initialConfig,
                logger: logger,
                stats: stats.store,
                onStatus: { [weak self] text in self?.report(text) },
                onError: { [weak self] error in
                    self?.reportError("Scene load failed: \(error.localizedDescription)")
                }
            )
            source = created
            created.start()
        } catch {
            reportError("Scene load failed: \(error.localizedDescription)")
            return
        }
        guard let frameSource = source else { return }
        report(
            scene.format == .rad
                ? "Streaming scene. Waiting for the first cut…"
                : "Parsing PLY…"
        )

        let resources: GaussianSplatMetalResources
        do {
            resources = try GaussianSplatMetalResources.make(layerRenderer: layerRenderer)
        } catch {
            reportError("Metal pipeline failed: \(error.localizedDescription)")
            return
        }

        let meshResources = GaussianSplatMeshResources.make(
            composition: meshComposition,
            environment: resources.resourceEnvironment,
            logger: logger,
            appPrograms: meshMaterialPrograms,
            onFailure: { [weak self] message in
                self?.forwardError(message)
            }
        )
        defer { meshResources?.teardown() }
        if !meshComposition.meshLayers.isEmpty && meshResources == nil {
            logger.error(
                "mesh draw disabled: GPU setup failed for \(meshComposition.meshLayers.count) registered layers"
            )
        }

        let host = GaussianSplatEffectHost(effects: effects, logger: logger)
        effectHost = host
        host.prepare(environment: GaussianSplatEffectEnvironment(
            device: device,
            colorFormat: layerRenderer.configuration.colorFormat,
            depthFormat: layerRenderer.configuration.depthFormat,
            stencilFormat: resources.pipelineStencilFormat,
            sampleCount: resources.pipelineSampleCount,
            layout: resources.renderLayout
        ))
        let encoder = GaussianSplatFrameEncoder(
            layerRenderer: layerRenderer,
            resources: resources,
            hud: hud,
            meshResources: meshResources,
            logger: logger
        )
        let placementController = GaussianSplatPlacementController(
            navigation: navigation,
            logger: logger
        )

        var lastStatusTime: CFTimeInterval = 0
        var lastUserBudget = initialConfig.quality.detailBudget
        var lastBudget = lastUserBudget
        var appliedBudget = lastBudget
        var budgetChangedAt = CACurrentMediaTime()
        var fpsWindowStart = CACurrentMediaTime()
        var fpsFrames = 0
        var lastRenderMS: Double = 0
        var loggedDisplayInfo = false
        var effectSessionStart: CFTimeInterval = 0
        var lastEffectFrameTime: CFTimeInterval = 0
        var updateAccumMS: Double = 0
        var waitAccumMS: Double = 0

        var governor = SplatQualityGovernor(
            qualityEnabled: initialConfig.quality.adaptiveQuality,
            budgetEnabled: initialConfig.quality.adaptiveBudget
        )
        var lastAdaptiveQuality = initialConfig.quality.adaptiveQuality
        var lastAdaptiveBudget = initialConfig.quality.adaptiveBudget
        var lastMeshAnimationEnabled: Bool?
        var effectiveQuality = governor.effective(
            userMaxStdDev: initialConfig.quality.maxGaussianStdDev,
            thermal: ProcessInfo.processInfo.thermalState
        )

        while layerRenderer.state != .invalidated && !isStopRequested {
            if layerRenderer.state == .paused {
                layerRenderer.waitUntilRunning()
                continue
            }
            autoreleasepool {
                guard let frame = layerRenderer.queryNextFrame() else { return }
                guard endFrameEvent.wait(
                    untilSignaledValue: committedFrameIndex - UInt64(Self.maxBuffersInFlight),
                    timeoutMS: 10000
                ) else { return }
                frame.startUpdate()
                frame.endUpdate()

                let config = settings.snapshot()
                if config.compositor.timingWaitEnabled,
                   let timing = frame.predictTiming() {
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
                guard let drawable = drawables.first(where: { $0.target == .builtIn })
                    ?? drawables.first else {
                    logger.warning(
                        "frame has no drawables; state=\(String(describing: layerRenderer.state))"
                    )
                    return
                }

                frame.startSubmission()

                // Compositor Services expects the predicted ARKit device anchor
                // for this frame's presentation time, not the current time.
                let hostNow = CACurrentMediaTime()
                let untilPresentation = LayerRenderer.Clock().now
                    .duration(to: drawable.frameTiming.presentationTime)
                let presentationTimestamp = hostNow
                    + Double(untilPresentation.components.seconds)
                    + Double(untilPresentation.components.attoseconds) * 1e-18
                var head = matrix_identity_float4x4
                if config.compositor.fixedCameraForDebug {
                    drawable.deviceAnchor = nil
                } else if worldTracking.state == .running,
                   let anchor = worldTracking.queryDeviceAnchor(atTimestamp: presentationTimestamp) {
                    head = anchor.originFromAnchorTransform
                    drawable.deviceAnchor = config.compositor.reprojectionEnabled ? anchor : nil
                } else if let anchor = drawable.deviceAnchor {
                    head = anchor.originFromAnchorTransform
                }
                let views = drawable.views
                guard let firstView = views.first else {
                    logger.warning("frame has no views")
                    frame.endSubmission()
                    return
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
                    cameraWorld4.x,
                    cameraWorld4.y,
                    cameraWorld4.z
                )
                // Camera +Z points backwards; -Z is the current gaze direction.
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

                if lastAdaptiveQuality != config.quality.adaptiveQuality
                    || lastAdaptiveBudget != config.quality.adaptiveBudget {
                    governor.setEnabled(
                        quality: config.quality.adaptiveQuality,
                        budget: config.quality.adaptiveBudget
                    )
                    lastAdaptiveQuality = config.quality.adaptiveQuality
                    lastAdaptiveBudget = config.quality.adaptiveBudget
                }

                let now = CACurrentMediaTime()
                let userBudget = config.quality.detailBudget
                if userBudget != lastUserBudget {
                    // Preserve the currently effective detail budget across a
                    // user slider change instead of spiking back to the new
                    // requested maximum.
                    governor.adjustBudgetScale(
                        from: lastUserBudget,
                        to: userBudget
                    )
                    lastUserBudget = userBudget
                    budgetChangedAt = now
                }
                let requestedBudget = governor.effectiveBudget(userBudget: userBudget)
                if requestedBudget != lastBudget {
                    lastBudget = requestedBudget
                    budgetChangedAt = now
                }
                // Sliding the budget emits many values; wait for it to settle
                // so only one cut is built for the final value.
                if requestedBudget != appliedBudget,
                   now - budgetChangedAt > 0.25 {
                    appliedBudget = requestedBudget
                    if requestedBudget == userBudget {
                        report("detail budget: \(requestedBudget)")
                    } else {
                        report("detail budget: \(requestedBudget) (requested \(userBudget))")
                    }
                }

                let geometry = frameSource.geometry
                let sourceReady = frameSource.isReady
                let modelNow = placementController.update(
                    head: head,
                    geometry: geometry,
                    placement: config.placement,
                    centerCamera: centerCamera,
                    now: now,
                    sourceReady: sourceReady
                )

                let depthSplit = host.depthSplits(model: modelNow, camera: camera)
                let request = SplatFrameRequest(
                    camera: camera,
                    model: modelNow,
                    budget: appliedBudget,
                    depthSplitDistances: depthSplit.distances,
                    sorting: config.coreSortingMode,
                    frustumCullingEnabled: config.quality.frustumCullingEnabled
                )
                let updateStart = CACurrentMediaTime()
                frameSource.update(request)
                updateAccumMS += (CACurrentMediaTime() - updateStart) * 1000

                let current = frameSource.currentFrame()
                let renderStart = CACurrentMediaTime()

                if !loggedDisplayInfo {
                    loggedDisplayInfo = true
                    let color = drawable.colorTextures.first
                    let rateMap = drawable.rasterizationRateMaps.first
                    if let rateMap {
                        let physical = rateMap.physicalSize(layer: 0)
                        logger.info(
                            "display color=\(color?.width ?? 0)x\(color?.height ?? 0) array=\(color?.arrayLength ?? 0) viewport=\(Int(viewport.width))x\(Int(viewport.height)) rateMaps=\(drawable.rasterizationRateMaps.count) layout=\(layerRenderer.configuration.layout) foveation=\(layerRenderer.configuration.isFoveationEnabled) screen=\(rateMap.screenSize.width)x\(rateMap.screenSize.height) physical=\(physical.width)x\(physical.height)"
                        )
                    } else {
                        logger.info(
                            "display color=\(color?.width ?? 0)x\(color?.height ?? 0) array=\(color?.arrayLength ?? 0) viewport=\(Int(viewport.width))x\(Int(viewport.height)) rateMaps=0 layout=\(layerRenderer.configuration.layout) foveation=\(layerRenderer.configuration.isFoveationEnabled)"
                        )
                    }
                }

                let firstTextureIndex = Int(firstView.textureMap.textureIndex)
                guard firstTextureIndex >= 0,
                      firstTextureIndex < drawable.colorTextures.count else {
                    logger.error("frame has no usable color texture")
                    commandBuffer.commit()
                    frame.endSubmission()
                    return
                }
                let depthTexture: MTLTexture? = firstTextureIndex < drawable.depthTextures.count
                    ? drawable.depthTextures[firstTextureIndex]
                    : nil
                let drawDepthPlane = config.quality.constantDepthProxy
                    && depthTexture != nil
                    && resources.constantDepthPipeline != nil

                let thermalState = ProcessInfo.processInfo.thermalState
                effectiveQuality = governor.effective(
                    userMaxStdDev: config.quality.maxGaussianStdDev,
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
                if lastMeshAnimationEnabled != config.meshAnimation.isEnabled {
                    lastMeshAnimationEnabled = config.meshAnimation.isEnabled
                    logger.info(
                        "mesh animation \(config.meshAnimation.isEnabled ? "enabled" : "disabled (frozen time 0)")"
                    )
                }
                let meshTime = GaussianMeshAnimationResolver.meshTime(
                    frameTime: effectTime,
                    configuration: config
                )
                let frameContext = GaussianSplatFrameContext(
                    time: effectTime,
                    dt: effectDt,
                    model: modelNow,
                    cameraWorld: SIMD4(cameraWorld.x, cameraWorld.y, cameraWorld.z, 1),
                    qualityScale: effectiveQuality.scale,
                    thermalState: thermalState,
                    constantDepthProxyEnabled: drawDepthPlane,
                    sceneCenter: geometry.placementCenter,
                    sceneExtent: geometry.placementExtent,
                    sceneFloorY: geometry.placementFloorY,
                    sceneBoundsMin: geometry.boundsMin,
                    sceneBoundsMax: geometry.boundsMax
                )
                host.encodeUpdate(commandBuffer: commandBuffer, frame: frameContext)
                let splatHighlights = host.resolveHighlights(frame: frameContext)
                let splatReveal = host.resolveReveal(frame: frameContext)

                var uniforms: [GaussianSplatUniforms] = []
                uniforms.reserveCapacity(views.count)
                var eyeContexts: [GaussianSplatEyeContext] = []
                eyeContexts.reserveCapacity(views.count)
                var planeDepths: [Float] = []
                planeDepths.reserveCapacity(views.count)
                let focusWorld = modelNow * SIMD4<Float>(
                    geometry.placementCenter.x,
                    geometry.placementCenter.y,
                    geometry.placementCenter.z,
                    1
                )
                let modelLinear = modelNow.linear3x3
                for (index, view) in views.enumerated() {
                    let projection = drawable.computeProjection(
                        convention: .rightUpBack,
                        viewIndex: index
                    )
                    let viewMatrix = simd_inverse(head * view.transform)
                    let viewProjection = projection * viewMatrix
                    let viewModel = viewMatrix * modelNow
                    let viewProjectionModel = viewProjection * modelNow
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
                        model: modelNow,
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

                let retention = GaussianSplatFrameRetention(frame: current)
                encoder.encode(GaussianSplatFrameEncodeRequest(
                    commandBuffer: commandBuffer,
                    drawable: drawable,
                    views: views,
                    frame: current,
                    uniforms: uniforms,
                    eyeContexts: eyeContexts,
                    activeEffects: host.activeEffects,
                    unsplitDepthEffects: depthSplit.unsplit,
                    depthSplitEntries: depthSplit.entries,
                    drawDepthPlane: drawDepthPlane,
                    planeDepths: planeDepths,
                    model: modelNow,
                    time: meshTime,
                    styleLightDirection: config.meshStyle.lightDirection,
                    post: config.post,
                    retention: retention
                ))

                commandBuffer.addCompletedHandler { [logger, stats, retention] completed in
                    if completed.status == .error {
                        logger.error(
                            "command buffer error: \(String(describing: completed.error))"
                        )
                    }
                    stats.store.recordGPU(
                        ms: max(0, completed.gpuEndTime - completed.gpuStartTime) * 1000
                    )
                    _ = retention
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
                    stats.store.recordFrame(
                        fps: fps,
                        renderMS: lastRenderMS,
                        frameMS: frameMS,
                        updateMS: avgUpdateMS,
                        waitMS: avgWaitMS
                    )
                    stats.store.recordReprojection(config.compositor.reprojectionEnabled)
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
                        userMaxStdDev: config.quality.maxGaussianStdDev,
                        thermal: thermal
                    )
                    let effectiveBudget = governor.effectiveBudget(userBudget: userBudget)
                    stats.store.recordQuality(
                        scale: quality.scale,
                        effectiveMaxStdDev: quality.maxStdDev,
                        minPixelRadius: quality.minPixelRadius,
                        preBlur: quality.preBlur,
                        budgetScale: governor.budgetScale,
                        requestedBudget: userBudget,
                        effectiveBudget: effectiveBudget
                    )
                    let s = stats.current()
                    logger.info(String(
                        format: "stats fps=%.1f frame=%.1f gpu=%.1f render=%.1f update=%.2f wait=%.2f build=%.0f cut=%.0f sort=%.0f buffer=%.0f splats=%d coarse=%d budget=%d req=%d bscale=%.2f chunks=%d/%d thermal=%d std=%.2f qual=%.2f effStd=%.2f minPx=%.2f preBlur=%.2f mem=%dMB",
                        s.fps, s.frameMS, s.gpuMS, s.renderMS,
                        s.updateMS, s.waitMS,
                        s.buildTotalMS, s.cutMS, s.sortMS,
                        s.bufferMS, s.splats, s.coarse,
                        s.budget, s.requestedBudget, s.budgetScale,
                        s.residentChunks, s.totalChunks,
                        thermal.rawValue,
                        config.quality.maxGaussianStdDev,
                        s.qualityScale, s.effectiveMaxStdDev,
                        s.minPixelRadius, s.preBlur,
                        device.currentAllocatedSize / 1_048_576
                    ))
                    report("Metal viewer: \(current.count) splats (\(current.coarseCount) coarse / \(current.leafCount) leaves), SH\(current.shDegree), \(frameSource.statusDetail)")
                }
            }
        }

        report("Metal viewer closed.")
    }

    // MARK: - Source factory

    private static func makeSource(
        scene: GaussianSplatScene,
        device: MTLDevice,
        config: GaussianSplatRenderConfiguration,
        logger: SplatLogger,
        stats: SplatStatsStore,
        onStatus: @escaping @Sendable (String) -> Void,
        onError: @escaping @Sendable (Error) -> Void
    ) throws -> any SplatFrameSource {
        if scene.format == .rad {
            let archive = try SplatArchive.load(
                radURL: scene.url,
                root: scene.rootURL
            )
            return SplatStreamer(
                archive: archive,
                device: device,
                logger: logger,
                stats: stats
            )
        }
        if scene.format == .ply {
            return SplatPLYSource(
                url: scene.url,
                device: device,
                logger: logger,
                stats: stats,
                onProgress: onStatus,
                onError: onError
            )
        }
        throw GaussianSplatRenderError.unsupportedSceneFormat(scene.format.rawValue)
    }
}
