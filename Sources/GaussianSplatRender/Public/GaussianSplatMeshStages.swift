/*
 Public ordered scene-stage and mesh-layer registration API.

 Scene layers compose back-to-front in a fixed stage order without depth
 interleaving between stages:

   backgroundMesh -> subjectSplat -> foregroundMesh -> overlay -> hud

 Mesh layers are generic environment assets (GMSL v1/v2/v3) placed in the
 background or foreground mesh stage. Existing `GaussianSplatEffect` layers
 keep their background/foreground/sceneDepth placement relative to the splat
 pass and overlays/HUD. The package does not assign any theme-specific names
 or asset paths.
*/

import Foundation
import GaussianSplatCore
import simd

// MARK: - Stage order

/// Fixed back-to-front composition stages of a rendered scene.
///
/// The raw value is the draw order. Each stage is drawn completely before the
/// next starts; the renderer never interleaves depth between stages.
public enum GaussianSplatSceneStage: Int, CaseIterable, Sendable, Equatable, Hashable, Comparable {
    /// Far/background environment Mesh layers (sky, distant terrain,
    /// background props).
    case backgroundMesh = 0
    /// Subject Gaussian splats and attached detail.
    case subjectSplat = 1
    /// Foreground environment Mesh layers (near geometry, framing props).
    case foregroundMesh = 2
    /// Lightweight overlay/effect layers (mist, glows, light shafts) supplied
    /// through `GaussianSplatEffect`.
    case overlay = 3
    /// Head-following HUD overlay.
    case hud = 4

    /// The fixed draw order, background to foreground.
    public static let drawOrder: [GaussianSplatSceneStage] = [
        .backgroundMesh,
        .subjectSplat,
        .foregroundMesh,
        .overlay,
        .hud,
    ]

    public static func < (lhs: GaussianSplatSceneStage, rhs: GaussianSplatSceneStage) -> Bool {
        lhs.rawValue < rhs.rawValue
    }
}

/// Which ordered mesh stage a `GaussianSplatMeshLayerRegistration` occupies.
public enum GaussianSplatMeshLayerStage: Int, CaseIterable, Sendable, Equatable, Hashable {
    /// Far/background Mesh layers, drawn before the subject splat pass.
    case background = 0
    /// Foreground Mesh layers, drawn after the subject splat pass and before
    /// overlay effects and the HUD.
    case foreground = 1

    /// The fixed scene stage this mesh-layer stage maps into.
    public var sceneStage: GaussianSplatSceneStage {
        switch self {
        case .background: return .backgroundMesh
        case .foreground: return .foregroundMesh
        }
    }
}

// MARK: - Mesh layer registration

/// Optional per-registration emissive pulse for HDR/emissive materials.
///
/// For materials carrying the `.emissive` flag, the mesh fragment shader
/// multiplies linear RGB by
/// `max(1 + amplitude * sin(2π * frequencyHz * t + phase), 0)`, where `t` is
/// the gated Mesh animation time (0 when `meshAnimation.isEnabled` is false)
/// and `amplitude` is clamped to `0...1`. Only RGB is modulated, before any
/// premultiplied-alpha multiplication; alpha and blend behavior are unchanged.
/// A phase of 0 gives the neutral baseline scale 1.0 at `t = 0`. `nil`
/// (the default) leaves output unchanged.
public struct GaussianSplatMeshEmissivePulse: Sendable, Equatable {
    /// Pulse depth, clamped to `0...1`; non-finite values become 0.
    public var amplitude: Float
    /// Pulse frequency in Hz, clamped to `>= 0`; non-finite values become 0.
    public var frequencyHz: Float
    /// Phase offset in radians; non-finite values become 0.
    public var phase: Float

    public init(
        amplitude: Float = 0,
        frequencyHz: Float = 0,
        phase: Float = 0
    ) {
        self.amplitude = amplitude
        self.frequencyHz = frequencyHz
        self.phase = phase
    }

    /// Returns a normalized copy with finite defaults and clamped ranges.
    public func validated() -> Self {
        var copy = self
        copy.amplitude = amplitude.isFinite
            ? min(max(amplitude, 0), 1)
            : 0
        copy.frequencyHz = frequencyHz.isFinite
            ? max(frequencyHz, 0)
            : 0
        copy.phase = phase.isFinite ? phase : 0
        return copy
    }
}

/// One decoded generic Mesh layer placed at a fixed scene stage.
///
/// `transform` maps asset-local metres into scene-local space; the renderer
/// applies the session's scene placement/navigation transform on top of it.
/// `textureBaseURL` is required whenever the layer references textures; those
/// paths were already validated to be relative and traversal-free by the GMSL
/// decoder and are resolved beneath this directory with symlink resolution and
/// containment checks at load/use time. `emissivePulse` optionally
/// modulates the linear RGB of this layer's `.emissive` materials over the
/// gated Mesh animation time; `nil` leaves them unchanged.
public struct GaussianSplatMeshLayerRegistration: Sendable, Equatable {
    public var name: String
    public var stage: GaussianSplatMeshLayerStage
    public var layer: GaussianSplatMeshLayer
    public var textureBaseURL: URL?
    public var transform: simd_float4x4
    public var emissivePulse: GaussianSplatMeshEmissivePulse?

    public init(
        name: String,
        stage: GaussianSplatMeshLayerStage = .background,
        layer: GaussianSplatMeshLayer,
        textureBaseURL: URL? = nil,
        transform: simd_float4x4 = matrix_identity_float4x4,
        emissivePulse: GaussianSplatMeshEmissivePulse? = nil
    ) {
        self.name = name
        self.stage = stage
        self.layer = layer
        self.textureBaseURL = textureBaseURL
        self.transform = transform
        self.emissivePulse = emissivePulse
    }

    /// Loads a `.gmsl` layer and wraps it as a registration. `name` defaults
    /// to the asset file name without its extension.
    public static func load(
        from url: URL,
        stage: GaussianSplatMeshLayerStage = .background,
        textureBaseURL: URL? = nil,
        transform: simd_float4x4 = matrix_identity_float4x4,
        emissivePulse: GaussianSplatMeshEmissivePulse? = nil,
        name: String? = nil
    ) throws -> GaussianSplatMeshLayerRegistration {
        let layer = try GaussianSplatMeshLayer.load(
            from: url,
            textureBaseURL: textureBaseURL
        )
        return GaussianSplatMeshLayerRegistration(
            name: name ?? url.deletingPathExtension().lastPathComponent,
            stage: stage,
            layer: layer,
            textureBaseURL: textureBaseURL,
            transform: transform,
            emissivePulse: emissivePulse
        )
    }
}

// MARK: - Composition validation and resolution

public enum GaussianSplatSceneCompositionError: Error, LocalizedError, Equatable, Sendable {
    case emptyName(index: Int)
    case nonFiniteTransform(name: String)
    case missingTextureBaseURL(name: String)

    public var errorDescription: String? {
        switch self {
        case .emptyName(let index):
            "Mesh layer registration at index \(index) has an empty name"
        case .nonFiniteTransform(let name):
            "Mesh layer '\(name)' has a non-finite transform"
        case .missingTextureBaseURL(let name):
            "Mesh layer '\(name)' references textures but has no textureBaseURL"
        }
    }
}

/// Validated, resolved ordered set of Mesh layer registrations.
///
/// Registrations may be supplied in any order; `meshLayers` is always resolved
/// into the fixed stage order (`backgroundMesh` then `foregroundMesh`), with
/// registration order preserved among layers in the same stage.
public struct GaussianSplatSceneComposition: Sendable, Equatable {
    /// Mesh layers in resolved fixed stage order.
    public let meshLayers: [GaussianSplatMeshLayerRegistration]

    /// An empty composition (no Mesh layers).
    public init() {
        self.meshLayers = []
    }

    /// Validates registrations and resolves them into fixed stage order.
    ///
    /// Throws `GaussianSplatSceneCompositionError` for an empty/whitespace
    /// name, a non-finite transform, or a layer with textures but no
    /// `textureBaseURL`.
    public init(layers: [GaussianSplatMeshLayerRegistration]) throws {
        var validated: [(offset: Int, registration: GaussianSplatMeshLayerRegistration)] = []
        validated.reserveCapacity(layers.count)
        for (index, registration) in layers.enumerated() {
            guard !registration.name
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .isEmpty else {
                throw GaussianSplatSceneCompositionError.emptyName(index: index)
            }
            guard Self.isFinite(registration.transform) else {
                throw GaussianSplatSceneCompositionError.nonFiniteTransform(
                    name: registration.name
                )
            }
            if !registration.layer.textures.isEmpty,
               registration.textureBaseURL == nil {
                throw GaussianSplatSceneCompositionError.missingTextureBaseURL(
                    name: registration.name
                )
            }
            var normalized = registration
            normalized.emissivePulse = registration.emissivePulse?.validated()
            validated.append((index, normalized))
        }

        // Stable fixed-stage resolution: stage order first, then the caller's
        // registration order within the same stage.
        self.meshLayers = validated
            .sorted { lhs, rhs in
                let leftStage = lhs.registration.stage.sceneStage.rawValue
                let rightStage = rhs.registration.stage.sceneStage.rawValue
                if leftStage != rightStage {
                    return leftStage < rightStage
                }
                return lhs.offset < rhs.offset
            }
            .map(\.registration)
    }

    /// Layers assigned to one mesh stage, in resolved draw order.
    public func layers(
        in stage: GaussianSplatMeshLayerStage
    ) -> [GaussianSplatMeshLayerRegistration] {
        meshLayers.filter { $0.stage == stage }
    }

    /// An empty composition.
    public static let empty = GaussianSplatSceneComposition()

    private static func isFinite(_ transform: simd_float4x4) -> Bool {
        for column in 0..<4 {
            for row in 0..<4 where !transform[column][row].isFinite {
                return false
            }
        }
        return true
    }
}
