import CompositorServices
import Foundation
import GaussianSplatCore

/// Runtime controller for one Gaussian-splat render session.
///
/// A session owns the scene selection, configuration, navigation, diagnostics,
/// HUD overlay and effect snapshot. It is independent of SwiftUI; the
/// `GaussianSplatViewerModel` adapter exposes ObservableObject state for
/// SwiftUI apps, and `GaussianSplatCompositorContent` renders the session.
@MainActor
public final class GaussianSplatSession {
    public enum State: Equatable, Sendable {
        case idle
        case ready(GaussianSplatSceneSummary)
    }

    public let navigation = GaussianSplatNavigationController()
    public let stats = GaussianSplatStats()
    public let hud = GaussianSplatHUDOverlay()

    public private(set) var scene: GaussianSplatScene?
    public private(set) var state: State = .idle
    public private(set) var configuration: GaussianSplatRenderConfiguration
    public private(set) var effects: [any GaussianSplatEffect] = []
    /// Validated Mesh-layer registrations in fixed stage order. Snapshotted
    /// when the renderer session starts; call before opening the immersive
    /// space.
    public private(set) var meshComposition: GaussianSplatSceneComposition = .empty
    public var meshLayers: [GaussianSplatMeshLayerRegistration] {
        meshComposition.meshLayers
    }
    /// App-supplied material programs resolved by generic GMSL material `programID`.
    /// Snapshotted when the renderer session starts; call before opening the
    /// immersive space.
    public private(set) var meshMaterialPrograms: [GaussianSplatMeshMaterialProgramRegistration] = []
    public private(set) var status: String = "Choose a scene to open the Gaussian Splat viewer."
    public private(set) var errorMessage: String?

    /// Called on the main actor after any observable session field changes.
    public var onUpdate: (() -> Void)?
    /// Called on the main actor when the renderer loop ends on its own.
    public var onRendererClosed: (() -> Void)?

    /// Thread-safe snapshot read by the renderer thread every frame.
    let settings: GaussianSplatRenderSettings
    let coreLogger: SplatLogger
    let rendererHost = GaussianSplatRendererHost()

    private var scopedURL: URL?

    public init(
        configuration: GaussianSplatRenderConfiguration = .init(),
        logging: (any GaussianSplatLogging)? = nil
    ) {
        let validated = configuration.validated()
        self.configuration = validated
        self.settings = GaussianSplatRenderSettings(validated)
        self.coreLogger = makeCoreLogger(logging)
    }

    public var hasScene: Bool { scene != nil }

    /// Registers a scene descriptor. The actual payload load starts when the
    /// compositor content creates a renderer session.
    public func load(_ scene: GaussianSplatScene, scopedURL: URL? = nil) {
        rendererHost.stop()
        if let previous = self.scopedURL, previous != scopedURL {
            previous.stopAccessingSecurityScopedResource()
        }
        self.scopedURL = scopedURL
        self.scene = scene
        self.state = .ready(scene.summary)
        self.errorMessage = nil
        self.status = "Ready: \(scene.displayName)"
        coreLogger.info("load scene=\(scene.url.path) root=\(scene.rootURL.path) scoped=\(scopedURL?.path ?? "none")")
        notifyUpdate()
    }

    public func clear() {
        rendererHost.stop()
        scene = nil
        state = .idle
        errorMessage = nil
        status = "Choose a scene to open the Gaussian Splat viewer."
        scopedURL?.stopAccessingSecurityScopedResource()
        scopedURL = nil
        notifyUpdate()
    }

    /// Applies a validated configuration snapshot. Quality/placement changes
    /// are picked up by the active renderer; layout/progressive changes take
    /// effect the next time the immersive space is opened.
    public func apply(_ configuration: GaussianSplatRenderConfiguration) {
        let validated = configuration.validated()
        self.configuration = validated
        settings.update(validated)
        notifyUpdate()
    }

    public func updateConfiguration(
        _ update: (inout GaussianSplatRenderConfiguration) -> Void
    ) {
        var copy = configuration
        update(&copy)
        apply(copy)
    }

    /// Effects are snapshotted when the renderer session starts. Call before
    /// opening the immersive space; changes take effect on the next open.
    public func setEffects(_ effects: [any GaussianSplatEffect]) {
        self.effects = effects
        notifyUpdate()
    }

    /// Validates and registers ordered Mesh layers for the next render
    /// session. Registrations are resolved into fixed
    /// backgroundMesh -> foregroundMesh stage order. Throws
    /// `GaussianSplatSceneCompositionError` without changing the current
    /// composition when validation fails.
    public func setMeshLayers(_ layers: [GaussianSplatMeshLayerRegistration]) throws {
        let composition = try GaussianSplatSceneComposition(layers: layers)
        setMeshComposition(composition)
    }

    /// Validates and registers app-supplied Mesh material programs for the
    /// next render session. Identifiers must match `[A-Za-z0-9._:-]+`, be
    /// unique within the session, and expose non-empty shader function names
    /// and a `0...4096` material uniform stride. Throws without changing the
    /// current registrations on validation failure.
    public func setMeshMaterialPrograms(
        _ programs: [GaussianSplatMeshMaterialProgramRegistration]
    ) throws {
        try GaussianSplatMeshMaterialProgramRegistration.validate(programs)
        meshMaterialPrograms = programs
        coreLogger.info(
            "mesh material programs registered count=\(programs.count) ids=\(programs.map { $0.program.identifier }.joined(separator: ","))"
        )
        notifyUpdate()
    }

    /// Applies an already validated Mesh-layer composition and logs a concise
    /// setup summary. Takes effect the next time the immersive space opens.
    public func setMeshComposition(_ composition: GaussianSplatSceneComposition) {
        meshComposition = composition
        let background = composition.layers(in: .background).count
        let foreground = composition.layers(in: .foreground).count
        coreLogger.info(
            "mesh stages registered count=\(composition.meshLayers.count) background=\(background) foreground=\(foreground)"
        )
        notifyUpdate()
    }

    public func report(_ message: String) {
        status = message
        notifyUpdate()
    }

    public func fail(_ message: String) {
        errorMessage = message
        status = message
        coreLogger.error(message)
        notifyUpdate()
    }

    /// Entry point used by `GaussianSplatCompositorContent`.
    func startRenderer(layerRenderer: LayerRenderer) {
        rendererHost.start(layerRenderer: layerRenderer, session: self)
    }

    func rendererDidClose() {
        onRendererClosed?()
        notifyUpdate()
    }

    private func notifyUpdate() {
        onUpdate?()
    }

    deinit {
        scopedURL?.stopAccessingSecurityScopedResource()
    }
}
