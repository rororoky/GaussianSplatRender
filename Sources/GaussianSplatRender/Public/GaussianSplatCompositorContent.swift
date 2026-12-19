/*
 Modern Compositor Services content wrapper. Keeping the layer inside a
 CompositorContent type avoids relying on the legacy ImmersiveSpaceContent
 path for the non-RealityKit viewer.
*/

import CompositorServices
import SwiftUI

@MainActor
public struct GaussianSplatCompositorContent: CompositorContent {
    public let session: GaussianSplatSession

    public init(session: GaussianSplatSession) {
        self.session = session
    }

    public var body: some CompositorContent {
        let configuration = session.configuration
        CompositorLayer(
            configuration: GaussianSplatLayerConfiguration(
                preferences: .init(
                    progressiveImmersion: configuration.compositor.progressiveImmersion,
                    foveationEnabled: configuration.compositor.foveationEnabled,
                    preferredLayout: configuration.compositor.preferredLayout,
                    renderQuality: configuration.compositor.renderQuality,
                    logger: session.coreLogger
                )
            )
        ) { layerRenderer in
            session.startRenderer(layerRenderer: layerRenderer)
        }
    }
}
