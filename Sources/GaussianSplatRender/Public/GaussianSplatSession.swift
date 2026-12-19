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
