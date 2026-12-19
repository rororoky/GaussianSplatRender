import CompositorServices
import Foundation
import GaussianSplatCore
import SwiftUI

/// Pure layer configuration derived from session preferences. All device
/// capabilities are queried here so the renderer receives a valid layout.
@MainActor
struct GaussianSplatLayerConfiguration: CompositorLayerConfiguration {
    struct Preferences: Sendable {
        var progressiveImmersion: Bool
        var foveationEnabled: Bool
        var preferredLayout: GaussianSplatLayerLayout
        var renderQuality: Float?
        var logger: SplatLogger
    }

    let preferences: Preferences

    init(preferences: Preferences) {
        self.preferences = preferences
    }

    func makeConfiguration(
        capabilities: LayerRenderer.Capabilities,
        configuration: inout LayerRenderer.Configuration
    ) {
        configuration.depthFormat = .depth32Float

        let foveationEnabled = preferences.foveationEnabled && capabilities.supportsFoveation
        configuration.isFoveationEnabled = foveationEnabled
        let options: LayerRenderer.Capabilities.SupportedLayoutsOptions =
            foveationEnabled ? [.foveationEnabled] : []
        let supportedLayouts = capabilities.supportedLayouts(options: options)

        if preferences.progressiveImmersion {
            var progressiveOptions = options
            progressiveOptions.insert(.progressiveImmersionEnabled)
            let progressiveLayouts = capabilities.supportedLayouts(
                options: progressiveOptions
            )
            if progressiveLayouts.contains(.layered) {
                configuration.layout = .layered
            } else if supportedLayouts.contains(.layered) {
                configuration.layout = .layered
            } else if supportedLayouts.contains(.dedicated) {
                configuration.layout = .dedicated
            }
            if configuration.layout == .layered {
                configuration.drawableRenderContextRasterSampleCount = 1
                if capabilities.drawableRenderContextSupportedStencilFormats.contains(.stencil8) {
                    configuration.drawableRenderContextStencilFormat = .stencil8
                } else if capabilities.drawableRenderContextSupportedStencilFormats.contains(
                    .depth32Float_stencil8
                ) {
                    configuration.drawableRenderContextStencilFormat = .depth32Float_stencil8
                    configuration.depthFormat = .depth32Float_stencil8
                }
            }
        } else {
            switch preferences.preferredLayout {
            case .dedicated:
                configuration.layout = supportedLayouts.contains(.dedicated)
                    ? .dedicated
                    : (supportedLayouts.contains(.layered) ? .layered : .dedicated)
            case .layered:
                configuration.layout = supportedLayouts.contains(.layered)
                    ? .layered
                    : (supportedLayouts.contains(.dedicated) ? .dedicated : .layered)
            case .automatic:
                // Two-pass renderer uses one texture per eye. Layered is
                // opt-in for the amplified single-pass path.
                configuration.layout = supportedLayouts.contains(.dedicated)
                    ? .dedicated
                    : (supportedLayouts.contains(.layered) ? .layered : .dedicated)
            }
        }

        preferences.logger.info(
            "layer config progressive=\(preferences.progressiveImmersion) layout=\(configuration.layout) stencilCaps=\(capabilities.drawableRenderContextSupportedStencilFormats.map(\.rawValue)) stencilFmt=\(configuration.drawableRenderContextStencilFormat.rawValue) depthFmt=\(configuration.depthFormat.rawValue) ctxSamples=\(configuration.drawableRenderContextRasterSampleCount) foveation=\(configuration.isFoveationEnabled)"
        )

        if #available(visionOS 26.0, *) {
            #if !targetEnvironment(simulator)
            configuration.supportsMTL4 = false
            #endif
            let defaultQuality = capabilities.defaultRenderQuality.rawValue
            if let quality = preferences.renderQuality {
                configuration.maxRenderQuality = LayerRenderer.RenderQuality(
                    rawValue: min(quality, defaultQuality)
                )
            }
        }
    }
}
