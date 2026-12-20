/*
 Public scene, configuration and layout types for GaussianSplatRender.

 The app-facing surface is intentionally value-typed and free of app/UI or
 process-global state. Scene loading, session lifecycle, diagnostics and
 effects live in their own files; the Metal/Compositor implementation lives
 behind the public session and compositor content.
*/

import Foundation
import GaussianSplatCore
import simd

/// Semantic version of the renderer package, independent of the app version.
public enum GaussianSplatRenderVersion {
    public static let current = "0.6.0"
}

// MARK: - Errors

public enum GaussianSplatRenderError: Error, LocalizedError, Sendable {
    case unsupportedSceneFormat(String)
    case missingScene
    case sceneLoadFailed(String)
    case metalInitializationFailed(String)
    case effectSetupFailed(String)

    public var errorDescription: String? {
        switch self {
        case .unsupportedSceneFormat(let description):
            return "Unsupported scene format: \(description)"
        case .missingScene:
            return "No scene selected."
        case .sceneLoadFailed(let description):
            return "Scene load failed: \(description)"
        case .metalInitializationFailed(let description):
            return "Metal initialization failed: \(description)"
        case .effectSetupFailed(let description):
            return "Effect setup failed: \(description)"
        }
    }
}

// MARK: - Scene descriptor

/// Extensible scene format identifier. New formats add static constants
/// without breaking callers that compare by value.
public struct GaussianSplatSceneFormat: RawRepresentable, Hashable, Sendable {
    public let rawValue: String

    public init(rawValue: String) {
        self.rawValue = rawValue
    }

    public static let rad = GaussianSplatSceneFormat(rawValue: "rad")
    public static let ply = GaussianSplatSceneFormat(rawValue: "ply")
}

/// Format-agnostic scene metadata available before the full payload is decoded.
public struct GaussianSplatSceneSummary: Sendable, Equatable {
    /// Header-declared splat count when available (PLY headers are decoded at
    /// load time).
    public let splatCount: Int?
    public let chunkCount: Int
    public let shDegree: Int?
    public let supportsLOD: Bool
    public let hasExternalResources: Bool

    public init(
        splatCount: Int?,
        chunkCount: Int,
        shDegree: Int?,
        supportsLOD: Bool,
        hasExternalResources: Bool
    ) {
        self.splatCount = splatCount
        self.chunkCount = chunkCount
        self.shDegree = shDegree
        self.supportsLOD = supportsLOD
        self.hasExternalResources = hasExternalResources
    }
}

/// A scene file accepted by the Metal renderer.
public struct GaussianSplatScene: Sendable, Equatable {
    public let format: GaussianSplatSceneFormat
    /// The `.rad`, `.ply` (or future container) file itself.
    public let url: URL
    /// Folder that owns the scene and any external chunk siblings.
    public let rootURL: URL
    public let summary: GaussianSplatSceneSummary

    /// Reads only the RAD header, not the splat payload.
    public init(radURL: URL, rootURL: URL? = nil) throws {
        let root = rootURL ?? radURL.deletingLastPathComponent()
        let meta = try SplatArchive.readHeader(radURL: radURL)
        self.format = .rad
        self.url = radURL
        self.rootURL = root
        self.summary = GaussianSplatSceneSummary(
            splatCount: meta.count,
            chunkCount: meta.chunks.count,
            shDegree: meta.maxSh ?? 0,
            supportsLOD: meta.lodTree ?? false,
            hasExternalResources: meta.chunks.contains {
                ($0.filename?.isEmpty == false)
            }
        )
    }

    /// Direct PLY scenes are validated and decoded when a render session
    /// actually loads the payload.
    public init(plyURL: URL) {
        self.format = .ply
        self.url = plyURL
        self.rootURL = plyURL.deletingLastPathComponent()
        self.summary = GaussianSplatSceneSummary(
            splatCount: nil,
            chunkCount: 1,
            shDegree: nil,
            supportsLOD: false,
            hasExternalResources: false
        )
    }

    /// Auto-detects the format from the file extension.
    public init(contentsOf url: URL) throws {
        switch url.pathExtension.lowercased() {
        case "rad":
            try self.init(radURL: url)
        case "ply":
            self.init(plyURL: url)
        default:
            throw GaussianSplatRenderError.unsupportedSceneFormat(
                url.lastPathComponent
            )
        }
    }

    public var displayName: String { url.lastPathComponent }
}

// MARK: - Configuration

/// How the renderer positions the scene relative to the wearer.
public enum GaussianSplatPlacement: Sendable, Equatable {
    /// Frame the capture automatically (object or walk-in).
    case automatic
    /// Treat the scene as an interior already authored in scene-local metres:
    /// world = scene-local + (0, -eyeHeight, 0), so a wearer at the world
    /// origin starts at local (0, eyeHeight, 0) facing -Z.
    case fixedInterior(eyeHeight: Float)
}

public enum GaussianSplatSortingMode: Sendable, Equatable {
    /// Sort far-to-near by radial distance from the camera position.
    case radial
    /// Sort far-to-near by signed depth along the camera forward axis.
    case viewDepth
}

public enum GaussianSplatLayerLayout: Sendable, Equatable {
    /// Full immersion defaults to dedicated; progressive immersion selects
    /// layered with the system portal stencil mask.
    case automatic
    case dedicated
    case layered
}

public struct GaussianSplatQualityConfiguration: Sendable, Equatable {
    public var detailBudget: Int
    public var maxGaussianStdDev: Float
    public var constantDepthProxy: Bool
    public var adaptiveQuality: Bool
    public var adaptiveBudget: Bool
    public var frustumCullingEnabled: Bool
    public var sortingMode: GaussianSplatSortingMode

    public init(
        detailBudget: Int = 700_000,
        maxGaussianStdDev: Float = 2.8284271,
        constantDepthProxy: Bool = true,
        adaptiveQuality: Bool = false,
        adaptiveBudget: Bool = false,
        frustumCullingEnabled: Bool = false,
        sortingMode: GaussianSplatSortingMode = .radial
    ) {
        self.detailBudget = detailBudget
        self.maxGaussianStdDev = maxGaussianStdDev
        self.constantDepthProxy = constantDepthProxy
        self.adaptiveQuality = adaptiveQuality
        self.adaptiveBudget = adaptiveBudget
        self.frustumCullingEnabled = frustumCullingEnabled
        self.sortingMode = sortingMode
    }

    public func validated() -> Self {
        var copy = self
        copy.detailBudget = min(max(copy.detailBudget, 1), 2_000_000)
        copy.maxGaussianStdDev = copy.maxGaussianStdDev.isFinite
            ? min(max(copy.maxGaussianStdDev, 1.5), 2.8284271)
            : 2.8284271
        return copy
    }
}

public struct GaussianSplatCompositorConfiguration: Sendable, Equatable {
    /// Foveation is used when the layer capabilities support it.
    public var foveationEnabled: Bool
    /// Preferred compositor layer layout. `.automatic` chooses dedicated
    /// unless progressive immersion is requested.
    public var preferredLayout: GaussianSplatLayerLayout
    /// Open the space with the layered progressive-immersion portal mask.
    public var progressiveImmersion: Bool
    /// Wait for the compositor's optimal input time before encoding.
    public var timingWaitEnabled: Bool
    /// Forward the predicted ARKit device anchor to the drawable for
    /// compositor late-latching reprojection.
    public var reprojectionEnabled: Bool
    /// Optional layer render quality in 0.3...1.0; nil uses the platform
    /// default. Values above the platform default are clamped by the layer.
    public var renderQuality: Float?
    /// Test/debug override that ignores head tracking and uses identity pose.
    public var fixedCameraForDebug: Bool

    public init(
        foveationEnabled: Bool = true,
        preferredLayout: GaussianSplatLayerLayout = .automatic,
        progressiveImmersion: Bool = false,
        timingWaitEnabled: Bool = true,
        reprojectionEnabled: Bool = true,
        renderQuality: Float? = nil,
        fixedCameraForDebug: Bool = false
    ) {
        self.foveationEnabled = foveationEnabled
        self.preferredLayout = preferredLayout
        self.progressiveImmersion = progressiveImmersion
        self.timingWaitEnabled = timingWaitEnabled
        self.reprojectionEnabled = reprojectionEnabled
        self.renderQuality = renderQuality
        self.fixedCameraForDebug = fixedCameraForDebug
    }

    public func validated() -> Self {
        var copy = self
        if let quality = copy.renderQuality {
            copy.renderQuality = quality.isFinite
                ? min(max(quality, 0.3), 1.0)
                : nil
        }
        return copy
    }
}

/// Optional lightweight post-processing for layered/progressive rendering:
/// HDR bloom/glow, tonemapping/color grading and distance fog. Disabled by
/// default so no offscreen post resources/passes are created and the direct
/// layered drawable path is used.
public struct GaussianSplatPostConfiguration: Sendable, Equatable {
    /// Enables the offscreen scene + post + composite path on layered draws.
    /// Has no effect on the dedicated/full-immersion layout.
    public var isEnabled: Bool
    /// Linear exposure multiplier applied before tonemapping.
    public var exposure: Float
    /// Soft linear HDR threshold above which pixels feed bloom.
    public var bloomThreshold: Float
    /// Strength of the summed bloom pyramid added back to the scene.
    public var bloomIntensity: Float
    /// Post-tonemap contrast around mid-grey.
    public var contrast: Float
    /// Post-tonemap saturation, 0 is greyscale and 1 is neutral.
    public var saturation: Float
    /// Exponential distance-fog density per metre; zero disables fog.
    public var fogDensity: Float
    /// Linear RGB distance-fog colour.
    public var fogColor: SIMD3<Float>

    public init(
        isEnabled: Bool = false,
        exposure: Float = 1.0,
        bloomThreshold: Float = 1.0,
        bloomIntensity: Float = 0.45,
        contrast: Float = 1.0,
        saturation: Float = 1.0,
        fogDensity: Float = 0.012,
        fogColor: SIMD3<Float> = SIMD3(0.42, 0.48, 0.58)
    ) {
        self.isEnabled = isEnabled
        self.exposure = exposure
        self.bloomThreshold = bloomThreshold
        self.bloomIntensity = bloomIntensity
        self.contrast = contrast
        self.saturation = saturation
        self.fogDensity = fogDensity
        self.fogColor = fogColor
    }

    public func validated() -> Self {
        var copy = self
        copy.exposure = Self.clamp(
            copy.exposure,
            fallback: 1.0,
            lower: 0.1,
            upper: 4.0
        )
        copy.bloomThreshold = Self.clamp(
            copy.bloomThreshold,
            fallback: 1.0,
            lower: 0.0,
            upper: 8.0
        )
        copy.bloomIntensity = Self.clamp(
            copy.bloomIntensity,
            fallback: 0.45,
            lower: 0.0,
            upper: 3.0
        )
        copy.contrast = Self.clamp(
            copy.contrast,
            fallback: 1.0,
            lower: 0.5,
            upper: 2.0
        )
        copy.saturation = Self.clamp(
            copy.saturation,
            fallback: 1.0,
            lower: 0.0,
            upper: 2.0
        )
        copy.fogDensity = Self.clamp(
            copy.fogDensity,
            fallback: 0.012,
            lower: 0.0,
            upper: 0.2
        )
        copy.fogColor = SIMD3<Float>(
            Self.clamp(copy.fogColor.x, fallback: 0.42, lower: 0.0, upper: 4.0),
            Self.clamp(copy.fogColor.y, fallback: 0.48, lower: 0.0, upper: 4.0),
            Self.clamp(copy.fogColor.z, fallback: 0.58, lower: 0.0, upper: 4.0)
        )
        return copy
    }

    private static func clamp(
        _ value: Float,
        fallback: Float,
        lower: Float,
        upper: Float
    ) -> Float {
        guard value.isFinite else { return fallback }
        return min(max(value, lower), upper)
    }
}

/// Gates time-driven Mesh-layer animation (UV scroll, legacy v1 vertex sway,
/// GMSL v2 vertex wind and per-registration emissive pulse). Enabled by
/// default, preserving the existing animated Mesh behavior. Disabling freezes
/// every Mesh layer at time 0 (the static Gate 1 composition, with v2 wind
/// returned to its authored rest pose) without affecting splats, effects,
/// post-processing or HUD.
public struct GaussianSplatMeshAnimationConfiguration: Sendable, Equatable {
    /// When false, all Mesh-layer animation sees a frozen time of 0 seconds.
    public var isEnabled: Bool

    public init(isEnabled: Bool = true) {
        self.isEnabled = isEnabled
    }

}

/// Scene-level parameters for GMSL v2 stylized Mesh materials.
///
/// `lightDirection` is the single key-light direction in scene-local space,
/// pointing from the surface toward the light source (the app derives it from
/// the cool moon direction). Per-material cel tints, thresholds, rim and wind
/// parameters stay in the GMSL v2 material record.
public struct GaussianSplatMeshStyleConfiguration: Sendable, Equatable {
    /// Unit vector matching normalize(-0.45, 0.75, -0.48).
    public static let defaultLightDirection = SIMD3<Float>(
        -0.4510386,
        0.75173104,
        -0.48110783
    )
    public var lightDirection: SIMD3<Float>

    public init(lightDirection: SIMD3<Float> = GaussianSplatMeshStyleConfiguration.defaultLightDirection) {
        self.lightDirection = lightDirection
    }

    public func validated() -> Self {
        let vector = lightDirection
        guard vector.x.isFinite, vector.y.isFinite, vector.z.isFinite,
              simd_length_squared(vector) > 1e-8 else {
            return GaussianSplatMeshStyleConfiguration(
                lightDirection: Self.defaultLightDirection
            )
        }
        let length = simd_length(vector)
        if abs(length - 1.0) <= 1e-4 {
            return GaussianSplatMeshStyleConfiguration(lightDirection: vector)
        }
        return GaussianSplatMeshStyleConfiguration(
            lightDirection: simd_normalize(vector)
        )
    }
}

/// Runtime configuration for one Metal render session.
public struct GaussianSplatRenderConfiguration: Sendable, Equatable {
    public var quality: GaussianSplatQualityConfiguration
    public var compositor: GaussianSplatCompositorConfiguration
    public var placement: GaussianSplatPlacement
    public var post: GaussianSplatPostConfiguration
    public var meshAnimation: GaussianSplatMeshAnimationConfiguration
    public var meshStyle: GaussianSplatMeshStyleConfiguration

    /// Default configuration (no post-processing, Mesh animation enabled).
    public init() {
        self.quality = .init()
        self.compositor = .init()
        self.placement = .automatic
        self.post = .init()
        self.meshAnimation = .init()
        self.meshStyle = .init()
    }

    public init(
        quality: GaussianSplatQualityConfiguration = .init(),
        compositor: GaussianSplatCompositorConfiguration = .init(),
        placement: GaussianSplatPlacement = .automatic,
        post: GaussianSplatPostConfiguration = .init(),
        meshAnimation: GaussianSplatMeshAnimationConfiguration = .init(),
        meshStyle: GaussianSplatMeshStyleConfiguration = .init()
    ) {
        self.quality = quality
        self.compositor = compositor
        self.placement = placement
        self.post = post
        self.meshAnimation = meshAnimation
        self.meshStyle = meshStyle
    }

    /// Convenience initializer for the common quality/placement preset.
    public init(
        detailBudget: Int = 700_000,
        maxGaussianStdDev: Float = 2.8284271,
        constantDepthProxy: Bool = true,
        placement: GaussianSplatPlacement = .automatic
    ) {
        self.init(
            quality: GaussianSplatQualityConfiguration(
                detailBudget: detailBudget,
                maxGaussianStdDev: maxGaussianStdDev,
                constantDepthProxy: constantDepthProxy
            ),
            placement: placement,
            post: .init(),
            meshAnimation: .init(),
            meshStyle: .init()
        )
    }

    public func validated() -> Self {
        var copy = self
        copy.quality = quality.validated()
        copy.compositor = compositor.validated()
        copy.post = post.validated()
        copy.meshStyle = meshStyle.validated()
        if case .fixedInterior(let eyeHeight) = placement {
            copy.placement = .fixedInterior(
                eyeHeight: eyeHeight.isFinite
                    ? min(max(eyeHeight, 0), 5)
                    : 1.6
            )
        }
        return copy
    }
}

/// Concrete compositor layout chosen for a render session.
public struct GaussianSplatRenderLayout: Sendable, Equatable {
    public enum Kind: Sendable, Equatable {
        case dedicated
        case layered
    }

    public let kind: Kind
    public let usesPortalStencil: Bool
    public let isFoveated: Bool
    public let eyeCount: Int

    public init(
        kind: Kind,
        usesPortalStencil: Bool,
        isFoveated: Bool,
        eyeCount: Int
    ) {
        self.kind = kind
        self.usesPortalStencil = usesPortalStencil
        self.isFoveated = isFoveated
        self.eyeCount = eyeCount
    }
}
