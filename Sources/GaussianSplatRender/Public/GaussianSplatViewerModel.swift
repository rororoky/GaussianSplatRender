/*
 SwiftUI adapter for GaussianSplatSession.

 The session owns scene/config/navigation/diagnostics/effects. This adapter
 mirrors the small amount of state SwiftUI observes (scene name, status,
 error, immersive-space flag) and forwards configuration mutations.
*/

import Combine
import Foundation

@MainActor
public final class GaussianSplatViewerModel: ObservableObject {
    public let session: GaussianSplatSession

    @Published public var sceneName: String = ""
    @Published public var status: String = "Choose a scene to open the Gaussian Splat viewer."
    @Published public var error: String?
    @Published public var isSpaceOpen = false

    public var navigation: GaussianSplatNavigationController { session.navigation }
    public var stats: GaussianSplatStats { session.stats }
    public var hud: GaussianSplatHUDOverlay { session.hud }
    public var hasScene: Bool { session.hasScene }
    public var scene: GaussianSplatScene? { session.scene }
    public var configuration: GaussianSplatRenderConfiguration { session.configuration }
    public var effects: [any GaussianSplatEffect] { session.effects }
    public var meshComposition: GaussianSplatSceneComposition { session.meshComposition }
    public var meshLayers: [GaussianSplatMeshLayerRegistration] { session.meshLayers }
    public var meshMaterialPrograms: [GaussianSplatMeshMaterialProgramRegistration] {
        session.meshMaterialPrograms
    }

    public init(
        configuration: GaussianSplatRenderConfiguration = .init(),
        logging: (any GaussianSplatLogging)? = nil
    ) {
        self.session = GaussianSplatSession(
            configuration: configuration,
            logging: logging
        )
        session.onUpdate = { [weak self] in
            self?.syncFromSession()
        }
        session.onRendererClosed = { [weak self] in
            self?.isSpaceOpen = false
        }
        syncFromSession()
    }

    public func load(_ scene: GaussianSplatScene, scopedURL: URL? = nil) {
        session.load(scene, scopedURL: scopedURL)
        syncFromSession()
    }

    public func clear() {
        session.clear()
        syncFromSession()
    }

    public func apply(_ configuration: GaussianSplatRenderConfiguration) {
        session.apply(configuration)
        syncFromSession()
    }

    public func updateConfiguration(
        _ update: (inout GaussianSplatRenderConfiguration) -> Void
    ) {
        session.updateConfiguration(update)
        syncFromSession()
    }

    public func setEffects(_ effects: [any GaussianSplatEffect]) {
        session.setEffects(effects)
        syncFromSession()
    }

    public func setMeshLayers(_ layers: [GaussianSplatMeshLayerRegistration]) throws {
        try session.setMeshLayers(layers)
        syncFromSession()
    }

    public func setMeshComposition(_ composition: GaussianSplatSceneComposition) {
        session.setMeshComposition(composition)
        syncFromSession()
    }

    public func setMeshMaterialPrograms(
        _ programs: [GaussianSplatMeshMaterialProgramRegistration]
    ) throws {
        try session.setMeshMaterialPrograms(programs)
        syncFromSession()
    }

    public func report(_ message: String) {
        session.report(message)
        syncFromSession()
    }

    public func fail(_ message: String) {
        session.fail(message)
        syncFromSession()
    }

    /// Convenience for callers opening a progressive-immersion space.
    public var preferProgressiveImmersion: Bool {
        get { session.configuration.compositor.progressiveImmersion }
        set {
            session.updateConfiguration {
                $0.compositor.progressiveImmersion = newValue
            }
            syncFromSession()
        }
    }

    private func syncFromSession() {
        let name = session.scene?.displayName ?? ""
        if sceneName != name { sceneName = name }
        if status != session.status { status = session.status }
        if error != session.errorMessage { error = session.errorMessage }
    }
}
