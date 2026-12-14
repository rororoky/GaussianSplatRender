/*
 Public file and configuration interface for GaussianSplatRender.

 Other modules should depend on this package and use:
   - GaussianSplatScene to describe a .rad/.ply file without touching the parser
   - GaussianSplatRenderConfiguration to choose quality/runtime behaviour
   - GaussianSplatViewerModel to load a scene and drive the renderer
   - GaussianSplatCompositorContent inside an ImmersiveSpace

 The renderer, RAD parser, PLY parser, streaming/LOD cut and Metal shaders stay
 inside this package so they can be upgraded without changing the app modules.
*/

import Foundation

/// Semantic version of the renderer package, independent of the app version.
public enum GaussianSplatRenderVersion {
    public static let current = "0.1.0"
}

/// A scene file accepted by the Metal renderer.
public struct GaussianSplatScene: Sendable, Equatable {
    public enum Kind: String, Sendable {
        case rad
        case ply
    }

    public let kind: Kind
    /// The .rad or .ply file itself.
    public let url: URL
    /// Folder that owns the .rad and its external .radc siblings.
    public let rootURL: URL?
    /// True when the .rad header references external .radc chunks.
    public let hasExternalChunks: Bool
    public let chunkCount: Int

    /// Reads only the RAD header, not the splat payload.
    public init(radURL: URL, rootURL: URL? = nil) throws {
        let meta = try SplatArchive.readHeader(radURL: radURL)
        self.kind = .rad
        self.url = radURL
        self.rootURL = rootURL
        self.chunkCount = meta.chunks.count
        self.hasExternalChunks = meta.chunks.contains {
            ($0.filename?.isEmpty == false)
        }
    }

    public init(plyURL: URL) {
        self.kind = .ply
        self.url = plyURL
        self.rootURL = nil
        self.hasExternalChunks = false
        self.chunkCount = 0
    }

    public var displayName: String { url.lastPathComponent }
}

/// Runtime configuration for one Metal render session.
///
/// Defaults match the verified device baseline: constant depth proxy on,
/// 700k detail budget and the full 2.828 Gaussian support radius.
public struct GaussianSplatRenderConfiguration: Sendable, Equatable {
    public var detailBudget: Int
    public var maxGaussianStdDev: Float
    public var constantDepthProxy: Bool

    public init(
        detailBudget: Int = 700_000,
        maxGaussianStdDev: Float = 2.8284271,
        constantDepthProxy: Bool = true
    ) {
        self.detailBudget = detailBudget
        self.maxGaussianStdDev = maxGaussianStdDev
        self.constantDepthProxy = constantDepthProxy
    }
}

public extension GaussianSplatViewerModel {
    /// Adopt a scene file and make it the renderer's current source.
    func load(_ scene: GaussianSplatScene, scopedURL: URL? = nil) {
        switch scene.kind {
        case .rad:
            adopt(
                radURL: scene.url,
                rootURL: scene.rootURL ?? scene.url.deletingLastPathComponent(),
                scopedURL: scopedURL
            )
        case .ply:
            adoptPLY(url: scene.url, scopedURL: scopedURL)
        }
    }

    /// Apply a configuration snapshot. Safe to call while the space is open;
    /// budget changes take effect on the next streamer cut.
    func apply(_ configuration: GaussianSplatRenderConfiguration) {
        viewSettings.setBudget(configuration.detailBudget)
        viewSettings.setMaxStdDev(configuration.maxGaussianStdDev)
        viewSettings.setConstantDepth(configuration.constantDepthProxy)
    }

    func configuration() -> GaussianSplatRenderConfiguration {
        GaussianSplatRenderConfiguration(
            detailBudget: viewSettings.currentBudget(),
            maxGaussianStdDev: viewSettings.currentMaxStdDev(),
            constantDepthProxy: viewSettings.constantDepthEnabled()
        )
    }
}
