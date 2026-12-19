/*
 Modern Compositor Services content wrapper. Keeping the layer inside a
 CompositorContent type avoids relying on the legacy ImmersiveSpaceContent
 path for the non-RealityKit viewer.
*/

import CompositorServices
import SwiftUI

@MainActor
public struct GaussianSplatCompositorContent: CompositorContent {
    public let model: GaussianSplatViewerModel

    public init(model: GaussianSplatViewerModel) {
        self.model = model
    }

    public var body: some CompositorContent {
        CompositorLayer(
            configuration: GaussianSplatLayerConfiguration(
                preferProgressive: model.preferProgressiveImmersion
            )
        ) { layerRenderer in
            GaussianSplatRendererHost.shared.start(
                layerRenderer: layerRenderer,
                model: model
            )
        }
    }
}
