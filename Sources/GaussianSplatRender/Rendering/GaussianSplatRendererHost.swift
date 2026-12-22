import CompositorServices
import Foundation
import GaussianSplatCore

/// Owns the render thread for one session. Created per `GaussianSplatSession`
/// instead of a process-wide singleton.
@MainActor
final class GaussianSplatRendererHost {
    private var renderer: GaussianSplatRenderer?

    func start(layerRenderer: LayerRenderer, session: GaussianSplatSession) {
        guard let scene = session.scene else {
            session.fail("No scene selected.")
            return
        }

        renderer?.stop()
        let renderer = GaussianSplatRenderer(
            layerRenderer: layerRenderer,
            scene: scene,
            settings: session.settings,
            navigation: session.navigation,
            effects: session.effects,
            meshComposition: session.meshComposition,
            meshMaterialPrograms: session.meshMaterialPrograms,
            stats: session.stats,
            hud: session.hud,
            logger: session.coreLogger,
            onStatus: { [weak session] text in
                Task { @MainActor in session?.report(text) }
            },
            onError: { [weak session] text in
                Task { @MainActor in session?.fail(text) }
            },
            onClosed: { [weak session] in
                Task { @MainActor in session?.rendererDidClose() }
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
