/*
 Public generic mesh-layer asset API.

 `GaussianSplatMeshLayer` is the decoded form of a single-version `.gmsl` (GMSL
 v1, documented in docs/mesh-layer-format.md) generic binary asset. Materials
 are program records (programID + opaque payload + texture bindings + pipeline
 state); the package only interprets the payloads of its frozen built-in
 programs. It is intentionally theme-agnostic: environment layers, props or
 overlays can be authored as mesh layers without app-specific naming or paths
 in this package.

 Rendering and GPU resource setup live in later layers; this file only models,
 loads and validates the asset.
*/

import Foundation
import GaussianSplatCore
import simd

// MARK: - Errors

public enum GaussianSplatMeshLayerError: Error, LocalizedError, Equatable, Sendable {
    case fileReadFailed(String)
    case invalidMagic(String)
    case unsupportedVersion(UInt16)
    case truncated(offset: Int, needed: Int, available: Int)
    case invalidData(String)
    case invalidIndex(String)
    case invalidReference(String)
    case missingTexture(String)
    /// A texture path resolves (after symlink resolution) outside its
    /// caller-supplied `textureBaseURL` directory.
    case textureEscapesBaseURL(String)
    case fileTooLarge(bytes: Int)

    public var errorDescription: String? {
        switch self {
        case .fileReadFailed(let detail):
            "Failed to read mesh layer file: \(detail)"
        case .invalidMagic(let found):
            "Invalid mesh layer magic '\(found)' (expected '\(GaussianSplatMeshLayer.magic)')"
        case .unsupportedVersion(let version):
            "Unsupported mesh layer format version \(version) (supported: \(GaussianSplatMeshLayer.supportedVersions.map(String.init).joined(separator: ", ")))"
        case .truncated(let offset, let needed, let available):
            "Truncated mesh layer data at offset \(offset): needed \(needed) bytes, \(available) available"
        case .invalidData(let detail):
            "Invalid mesh layer data: \(detail)"
        case .invalidIndex(let detail):
            "Invalid mesh layer index: \(detail)"
        case .invalidReference(let detail):
            "Invalid mesh layer reference: \(detail)"
        case .missingTexture(let path):
            "Missing mesh layer texture: \(path)"
        case .textureEscapesBaseURL(let path):
            "Mesh layer texture '\(path)' resolves outside its texture base directory"
        case .fileTooLarge(let bytes):
            "Mesh layer file is too large: \(bytes) bytes exceeds the \(GaussianSplatMeshLayer.maximumFileSizeBytes)-byte limit"
        }
    }

    init(_ error: MeshLayerBinaryError) {
        switch error {
        case .invalidMagic(let found):
            self = .invalidMagic(found)
        case .unsupportedVersion(let version):
            self = .unsupportedVersion(version)
        case .truncated(let offset, let needed, let available):
            self = .truncated(offset: offset, needed: needed, available: available)
        case .invalidData(let detail):
            self = .invalidData(detail)
        case .invalidIndex(let detail):
            self = .invalidIndex(detail)
        case .invalidReference(let detail):
            self = .invalidReference(detail)
        }
    }
}

// MARK: - Value types

/// Per-material shading/blending flags from the GMSL material table.
public struct GaussianSplatMeshMaterialFlags: OptionSet, Sendable, Equatable, Hashable {
    public let rawValue: UInt16

    public init(rawValue: UInt16) {
        self.rawValue = rawValue
    }

    /// Legacy-compatible unlit bit; always set on decoded materials (both
    /// built-in and app programs). Pipeline blending uses `blendMode`.
    public static let unlit = GaussianSplatMeshMaterialFlags(rawValue: 1 << 0)
    /// Output linear HDR color; color components above 1.0 are valid and feed
    /// the HDR emissive/post pipeline.
    public static let emissive = GaussianSplatMeshMaterialFlags(rawValue: 1 << 1)
    /// Additive blending. Mutually exclusive with `alpha`.
    public static let additive = GaussianSplatMeshMaterialFlags(rawValue: 1 << 2)
    /// Alpha blending using source alpha. Mutually exclusive with `additive`.
    public static let alpha = GaussianSplatMeshMaterialFlags(rawValue: 1 << 3)
}

/// Vertex buffer layout declared by a GMSL v1 layer header or requested by a
/// material program.
public enum GaussianSplatMeshVertexLayout: Sendable, Equatable {
    /// Canonical 40-byte standard vertex record: position f32x3, normal f32x3,
    /// uv f32x2, color u8x4, style u8x4. Programs consume it as the expanded
    /// 80-byte GPU styled vertex layout.
    case standard
    /// Opaque app-defined raw vertex bytes of exactly `stride` bytes per
    /// vertex. The shader owns the field layout; the package uploads the
    /// bytes verbatim and exposes them as `GaussianSplatMeshLayer.rawVertexData`.
    case custom(stride: Int)
}

/// Per-material colour blending mode.
public enum GaussianSplatMeshBlendMode: UInt8, CaseIterable, Sendable, Equatable {
    case opaque = 0
    case alpha = 1
    case additive = 2
}

/// Per-material triangle culling mode.
public enum GaussianSplatMeshCullMode: UInt8, CaseIterable, Sendable, Equatable {
    case none = 0
    case back = 1
    case front = 2
}

/// Per-material depth testing/writing policy inside a mesh layer.
public enum GaussianSplatMeshDepthMode: UInt8, CaseIterable, Sendable, Equatable {
    /// Stage-ordered draw: always passes depth and never writes it.
    case stageOrder = 0
    /// Depth-tested against the current depth attachment, never writes.
    case testNoWrite = 1
    /// Depth-tested and writes depth (fragments closer than existing depth win).
    case testWrite = 2
}

/// Identifiers of the package's frozen built-in material programs. These
/// payload schemas stay stable for compatibility until built-ins migrate to
/// app-supplied programs.
public enum GaussianSplatMeshBuiltInProgramID {
    public static let unlit = "gaussian.unlit"
    public static let stylized = "gaussian.stylized"
    public static let water = "gaussian.water"
    public static let lawn = "gaussian.lawn"
    public static let grassGround = "gaussian.grass_ground"
    public static let grassBlades = "gaussian.grass_blades"
    public static let waterSurface = "gaussian.water_surface"
}

public enum GaussianSplatMeshTextureWrap: UInt8, Sendable, Equatable {
    case clampToEdge = 0
    case `repeat` = 1
    case mirroredRepeat = 2
}

public struct GaussianSplatMeshTexture: Sendable, Equatable {
    /// Relative path using `/` separators. Never absolute or containing `.`/`..`.
    public var path: String
    public var wrapU: GaussianSplatMeshTextureWrap
    public var wrapV: GaussianSplatMeshTextureWrap

    public init(
        path: String,
        wrapU: GaussianSplatMeshTextureWrap = .clampToEdge,
        wrapV: GaussianSplatMeshTextureWrap = .clampToEdge
    ) {
        self.path = path
        self.wrapU = wrapU
        self.wrapV = wrapV
    }
}

/// Frozen built-in `gaussian.stylized` shading parameters for one material.
///
/// The runtime evaluates a single scene-level key light against vertex
/// normals using a half-Lambert value in 0...1 split into three hard cel
/// bands (`celShadowColor`, `celMidColor`, `celLitColor` are linear RGB
/// multipliers). Rim light, alpha-test cutout and deterministic vertex wind
/// are gated independently by the four boolean flags. `nil` (GMSL v1 and
/// unstyled materials) keeps the legacy unlit path.
public struct GaussianSplatMeshMaterialStyle: Sendable, Equatable {
    public var isCelEnabled: Bool
    public var isRimEnabled: Bool
    public var usesAlphaTest: Bool
    public var usesWind: Bool
    /// Half-Lambert band thresholds (low < high, both in 0...1).
    public var celThresholds: SIMD2<Float>
    public var celShadowColor: SIMD3<Float>
    public var celMidColor: SIMD3<Float>
    public var celLitColor: SIMD3<Float>
    public var rimColor: SIMD3<Float>
    public var rimStrength: Float
    public var rimPower: Float
    public var alphaCutoff: Float
    public var windAmplitude: Float
    public var windFrequency: Float
    public var windSpeed: Float
    public var windPhase: Float

    public init(
        isCelEnabled: Bool = false,
        isRimEnabled: Bool = false,
        usesAlphaTest: Bool = false,
        usesWind: Bool = false,
        celThresholds: SIMD2<Float> = SIMD2(0.35, 0.65),
        celShadowColor: SIMD3<Float> = SIMD3(1, 1, 1),
        celMidColor: SIMD3<Float> = SIMD3(1, 1, 1),
        celLitColor: SIMD3<Float> = SIMD3(1, 1, 1),
        rimColor: SIMD3<Float> = SIMD3(1, 1, 1),
        rimStrength: Float = 0,
        rimPower: Float = 3,
        alphaCutoff: Float = 0.5,
        windAmplitude: Float = 0,
        windFrequency: Float = 1.5,
        windSpeed: Float = 1.8,
        windPhase: Float = 0
    ) {
        self.isCelEnabled = isCelEnabled
        self.isRimEnabled = isRimEnabled
        self.usesAlphaTest = usesAlphaTest
        self.usesWind = usesWind
        self.celThresholds = celThresholds
        self.celShadowColor = celShadowColor
        self.celMidColor = celMidColor
        self.celLitColor = celLitColor
        self.rimColor = rimColor
        self.rimStrength = rimStrength
        self.rimPower = rimPower
        self.alphaCutoff = alphaCutoff
        self.windAmplitude = windAmplitude
        self.windFrequency = windFrequency
        self.windSpeed = windSpeed
        self.windPhase = windPhase
    }
}

/// Frozen built-in material kind derived from a built-in `programID`;
/// app-defined programs leave `GaussianSplatMeshMaterial.kind == nil`.
public enum GaussianSplatMeshMaterialKind: UInt8, CaseIterable, Sendable, Equatable {
    case unlit = 0
    case stylized = 1
    case water = 2
    case lawn = 3
    case grassGround = 4
    case grassBlades = 5
    case waterSurface = 6
    /// Legacy alias retained in source; decoded app programs use
    /// `programID` directly and leave `kind == nil`.
    case custom = 255
}

/// Frozen built-in `gaussian.water` parameters (v21 five-layer procedural lake).
///
/// The built-in water shader is pure procedural and view-independent: it
/// treats render/world XZ (the shaded `worldPosition`, after `worldModel` and
/// layer alignment) minus `origin` as polar coordinates `(r, theta)` around
/// the radial centre. `origin` must be expressed in that same aligned space:
/// for the Hero-aligned progressive scene the viewport/wearer sits at local
/// surface XZ `(0, 0)` (not the unaligned runtime camera XZ `(0, -41)`).
/// The phase `K * (r - speed * t)` advances radii outward from `origin` over
/// gated Mesh time (`t = 0` is the authored static frame), modulated by
/// angular `sin(3*theta + 0.7)`; ripples/crests/glints fade near-to-far
/// (`rippleFade` 14...48 m) into a calm baseline so distant water stays calm.
/// It blends a five-stop deep-to-shore
/// gradient driven by vertex color alpha (`shoreT`), overlays a static lakebed
/// mottle, additive crest lines, static cyan/blue-white glints (stored in the
/// compatible `goldColor` field) mixed twice around semi-transparent foam, and
/// discards fragments with `shoreT > alphaCutoff`. No texture, scene depth,
/// Fresnel or planar reflection is used.
public struct GaussianSplatMeshWaterParameters: Sendable, Equatable {
    /// Radial wave number along radius r (> 0).
    public var k: Float
    /// Angular wavefront irregularity weight for `sin(3*theta + 0.7)` (>= 0).
    public var curv: Float
    /// Outward radial phase speed in metres per second (>= 0).
    public var speed: Float
    /// Radial ripple centre in the same render/world XZ space as shaded
    /// `worldPosition` (after layer alignment). For the Hero-aligned
    /// progressive scene the viewport sits at local XZ `(0, 0)`; radii grow
    /// outward from this point as `K * (r - speed * t)`.
    public var origin: SIMD2<Float>
    /// Shore foam ramp threshold pair (0 <= low < high <= 1).
    public var shoreFoam: SIMD2<Float>
    /// Adds `shoreFoamNoiseOffset * n1` to shoreT before the shore foam ramp.
    public var shoreFoamNoiseOffset: Float
    /// Crest foam ramp threshold pair (0 <= low < high <= 1).
    public var crestFoam: SIMD2<Float>
    /// Foam mix weight in 0...1.
    public var foamMix: Float
    /// Glint noise map-range threshold pair (format field name `goldNoise`).
    public var goldNoise: SIMD2<Float>
    /// Glint wave gate threshold pair (format field name `goldWave`).
    public var goldWave: SIMD2<Float>
    /// Lakebed mottle visible shoreT range (low < high).
    public var lakebedRange: SIMD2<Float>
    /// Lakebed mix weight multiplier (>= 0).
    public var lakebedStrength: Float
    /// Additive crest strength (>= 0).
    public var crestAdd: Float
    /// Discard fragments with `shoreT > alphaCutoff` (0...1).
    public var alphaCutoff: Float
    /// Wave-noise FBM scale (> 0).
    public var waveNoiseScale: Float
    /// Lakebed-noise FBM scale (> 0).
    public var lakebedNoiseScale: Float
    /// Glint-noise FBM scale (> 0; format field name `goldNoiseScale`).
    public var goldNoiseScale: Float
    /// Linear RGB shoreT gradient stops (5, from deep water to shore).
    public var l1Colors: [SIMD3<Float>]
    /// Linear RGB lakebed mottle stop pair.
    public var lakebedColors: [SIMD3<Float>]
    /// Linear RGB additive crest ramp stops (5).
    public var crestColors: [SIMD3<Float>]
    /// Linear RGB glint color (cyan/blue-white for the night lake; the GMSL
    /// field keeps the name `goldColor` for format compatibility).
    public var goldColor: SIMD3<Float>
    /// Linear RGB foam color.
    public var foamColor: SIMD3<Float>

    public init(
        k: Float = 10.5,
        curv: Float = 0.70,
        speed: Float = 0.3590392,
        origin: SIMD2<Float> = SIMD2(0, 0),
        shoreFoam: SIMD2<Float> = SIMD2(0.965, 0.99),
        shoreFoamNoiseOffset: Float = 0.03,
        crestFoam: SIMD2<Float> = SIMD2(0.988, 1.0),
        foamMix: Float = 0.5,
        goldNoise: SIMD2<Float> = SIMD2(0.66, 0.82),
        goldWave: SIMD2<Float> = SIMD2(0.45, 0.75),
        lakebedRange: SIMD2<Float> = SIMD2(0.52, 0.98),
        lakebedStrength: Float = 0.42,
        crestAdd: Float = 0.5,
        alphaCutoff: Float = 0.9925,
        waveNoiseScale: Float = 1.5,
        lakebedNoiseScale: Float = 2.6,
        goldNoiseScale: Float = 12.0,
        l1Colors: [SIMD3<Float>] = [
            SIMD3(0.035, 0.20, 0.34), SIMD3(0.07, 0.34, 0.45),
            SIMD3(0.16, 0.58, 0.60), SIMD3(0.30, 0.76, 0.71),
            SIMD3(0.46, 0.86, 0.80),
        ],
        lakebedColors: [SIMD3<Float>] = [
            SIMD3(0.34, 0.60, 0.50), SIMD3(0.60, 0.84, 0.72),
        ],
        crestColors: [SIMD3<Float>] = [
            SIMD3(0.0, 0.0, 0.0), SIMD3(0.01, 0.03, 0.03),
            SIMD3(0.05, 0.13, 0.11), SIMD3(0.11, 0.24, 0.21),
            SIMD3(0.16, 0.32, 0.28),
        ],
        goldColor: SIMD3<Float> = SIMD3(1.0, 0.82, 0.34),
        foamColor: SIMD3<Float> = SIMD3(0.90, 0.98, 0.94)
    ) {
        self.k = k
        self.curv = curv
        self.speed = speed
        self.origin = origin
        self.shoreFoam = shoreFoam
        self.shoreFoamNoiseOffset = shoreFoamNoiseOffset
        self.crestFoam = crestFoam
        self.foamMix = foamMix
        self.goldNoise = goldNoise
        self.goldWave = goldWave
        self.lakebedRange = lakebedRange
        self.lakebedStrength = lakebedStrength
        self.crestAdd = crestAdd
        self.alphaCutoff = alphaCutoff
        self.waveNoiseScale = waveNoiseScale
        self.lakebedNoiseScale = lakebedNoiseScale
        self.goldNoiseScale = goldNoiseScale
        self.l1Colors = l1Colors
        self.lakebedColors = lakebedColors
        self.crestColors = crestColors
        self.goldColor = goldColor
        self.foamColor = foamColor
    }
}

/// GMSL v3 `grass_ground` parameters: textured hand-painted grass carpet with
/// a procedurally animated wind band (opaque, texture required).
public struct GaussianSplatMeshGrassGroundParameters: Sendable, Equatable {
    /// Linear RGBA wind-band tint end color. RGB finite >= 0; the unused
    /// alpha channel must be 1.0.
    public var bandColor: SIMD4<Float>

    public init(bandColor: SIMD4<Float> = SIMD4(0.72, 0.80, 0.76, 1.0)) {
        self.bandColor = bandColor
    }
}

/// One GMSL v3 `water_surface` geometry (Gerstner) wave: wave number, XZ
/// propagation direction in aligned render space (the 22° shared wind frame
/// or any authored direction), angular frequency, amplitude in metres and
/// initial phase. Inactive slots are zero; a slot with `amplitude > 0` must
/// carry `k > 0` and a non-zero finite direction.
public struct GaussianSplatMeshWaterSurfaceWave: Sendable, Equatable {
    /// Wave number in radians per metre (>= 0; > 0 for active waves).
    public var k: Float
    /// XZ propagation direction in aligned render space (non-zero finite for
    /// active waves; exporters write unit vectors).
    public var direction: SIMD2<Float>
    /// Angular frequency in radians per second. `2π·n/5` (integer n) keeps the
    /// 5-second loop seamless.
    public var omega: Float
    /// Vertical/horizontal Gerstner amplitude in metres (>= 0).
    public var amplitude: Float
    /// Initial phase in radians.
    public var phase0: Float

    public init(
        k: Float = 0,
        direction: SIMD2<Float> = .zero,
        omega: Float = 0,
        amplitude: Float = 0,
        phase0: Float = 0
    ) {
        self.k = k
        self.direction = direction
        self.omega = omega
        self.amplitude = amplitude
        self.phase0 = phase0
    }
}

/// One GMSL v3 `water_surface` ripple (fragment) wave: the geometry wave
/// fields plus the phase-noise weight (0...1) and crest-line weight (0...1)
/// used by the ripple height, analytic gradient and line fields.
public struct GaussianSplatMeshWaterSurfaceRippleWave: Sendable, Equatable {
    /// Wave number in radians per metre (>= 0; > 0 for active waves).
    public var k: Float
    /// XZ propagation direction in aligned render space.
    public var direction: SIMD2<Float>
    /// Angular frequency in radians per second (`2π·n/5`, integer n).
    public var omega: Float
    /// Relative ripple amplitude weight (>= 0).
    public var amplitude: Float
    /// Initial phase in radians.
    public var phase0: Float
    /// 0...1 weight of the B-channel phase noise added to this wave's phase.
    public var phaseNoiseWeight: Float
    /// 0...1 weight of this wave in the crest-line field `lineH`.
    public var lineWeight: Float

    public init(
        k: Float = 0,
        direction: SIMD2<Float> = .zero,
        omega: Float = 0,
        amplitude: Float = 0,
        phase0: Float = 0,
        phaseNoiseWeight: Float = 0,
        lineWeight: Float = 0
    ) {
        self.k = k
        self.direction = direction
        self.omega = omega
        self.amplitude = amplitude
        self.phase0 = phase0
        self.phaseNoiseWeight = phaseNoiseWeight
        self.lineWeight = lineWeight
    }
}

/// GMSL v3 `water_surface` parameters (kind = 6, opaque, requires exactly one
/// base texture — the tileable RGBA noise texture).
///
/// The dedicated `meshLayerWaterVertex`/`meshLayerWaterSurfaceFragment` shader
/// pair displaces the surface with 5 Gerstner geometry waves on aligned
/// render-space XZ (shore-faded to zero at the waterline, `y = 0` centred, no
/// ground bias) and shades 6 ripple waves, domain warp, phase noise, caustic
/// contour lines, crest glow/lines, Schlick Fresnel, shore/crest foam and
/// waveH-gated glints — every procedural field sampled at the undisplaced
/// rest XZ through the single RGBA noise texture (R/G warp vector, B phase
/// noise, A broad/break noise) with circular `2π·t/5` drifts. All motion uses
/// gated Mesh time (`t = 0` is the authored static wave frame); the distance
/// LOD fade (`lodStart`/`lodEnd`) calms crest glow, lines, caustic, crest
/// foam and glints far away. Decoded values are strictly validated against
/// the shared 880-byte block layout (see docs/mesh-layer-format.md): floats
/// finite, `alphaCutoff` in (0, 1], range pairs `low < high`, factors and
/// weights in 0...1, noise scales and caustic widths > 0, drift radii,
/// amplitudes, `caustic2Weight`, `warpStrength`, `phaseNoiseGain` and
/// `bedWobble` >= 0, `causticMax > 0`, reserved scalar slots zero bits, and
/// RGB color channels >= 0.
public struct GaussianSplatMeshWaterSurfaceParameters: Sendable, Equatable {
    /// Five geometry Gerstner wave slots (inactive slots zero).
    public var geometryWaves: [GaussianSplatMeshWaterSurfaceWave]
    /// Six ripple wave slots (inactive slots zero).
    public var rippleWaves: [GaussianSplatMeshWaterSurfaceRippleWave]
    /// Discard fragments with `shoreT > alphaCutoff` (in (0, 1]).
    public var alphaCutoff: Float
    /// Shore fade smoothstep start on `shoreT` (0 = lake centre); waves decay
    /// to zero displacement between `shoreFadeStart` and `shoreFadeEnd`
    /// (`shoreFadeStart < shoreFadeEnd`).
    public var shoreFadeStart: Float
    public var shoreFadeEnd: Float
    /// Domain-warp offset magnitude in metres (>= 0).
    public var warpStrength: Float
    /// Phase-noise gain in radians applied to the B noise channel (>= 0).
    public var phaseNoiseGain: Float
    /// Noise-texture sampling scales (all > 0) for the warp/phase sample,
    /// broad break noise, two caustic contour fields, lakebed mottle, glint
    /// noise, crest-foam break noise and shore-foam noise.
    public var noiseWarpScale: Float
    public var noiseBroadScale: Float
    public var noiseCaustic1Scale: Float
    public var noiseCaustic2Scale: Float
    public var noiseBedScale: Float
    public var noiseGlintScale: Float
    public var noiseCrestScale: Float
    public var noiseShoreScale: Float
    /// Circular `2π·t/5` drift radii in noise-UV units (all >= 0).
    public var warpDriftRadius: Float
    public var caustic1DriftRadius: Float
    public var caustic2DriftRadius: Float
    public var shoreDriftRadius: Float
    public var crestDriftRadius: Float
    /// Caustic contour ridge widths (both > 0).
    public var caustic1Width: Float
    public var caustic2Width: Float
    /// Second caustic field weight (>= 0).
    public var caustic2Weight: Float
    /// Caustic mix strength (0...1).
    public var causticStrength: Float
    /// Caustic factor clamp (> 0).
    public var causticMax: Float
    /// Broad-noise patch gating pair for caustic visibility (`low < high`).
    public var causticPatchLow: Float
    public var causticPatchHigh: Float
    /// Soft crest-line smoothstep pair and mix factor (0...1).
    public var softLineLow: Float
    public var softLineHigh: Float
    public var softLineFactor: Float
    /// Sharp crest-line smoothstep pair and mix factor (0...1).
    public var sharpLineLow: Float
    public var sharpLineHigh: Float
    public var sharpLineFactor: Float
    /// Sharp-line break blend: base plus gain scaled by a broad-noise
    /// smoothstep (both 0...1; break pair `low < high`).
    public var lineBreakBase: Float
    public var lineBreakGain: Float
    public var lineBreakLow: Float
    public var lineBreakHigh: Float
    /// Crest glow smoothstep pair on `waveH` and mix factor (0...1).
    public var crestGlowLow: Float
    public var crestGlowHigh: Float
    public var crestGlowFactor: Float
    /// Shade-band weights (0...1) on ripple height `hN`, geometry `waveH`
    /// and broad noise, plus the additive crest ramp factor (0...1).
    public var shadeHnWeight: Float
    public var shadeWaveHWeight: Float
    public var shadeNoiseWeight: Float
    public var shadeAddFactor: Float
    /// Lakebed mottle visible `shoreT` range (`low < high`), mix strength
    /// (0...1) and ripple-gradient refraction wobble coefficient (>= 0).
    public var lakebedLow: Float
    public var lakebedHigh: Float
    public var lakebedStrength: Float
    public var bedWobble: Float
    /// Shore foam ramp pair (`low < high`) and the noise offset added to
    /// `shoreT` before the ramp (finite).
    public var shoreFoamLow: Float
    public var shoreFoamHigh: Float
    public var shoreFoamNoiseOffset: Float
    /// Crest foam smoothstep pair on `waveH` and the break-noise gate pair
    /// (both pairs `low < high`).
    public var crestFoamLow: Float
    public var crestFoamHigh: Float
    public var crestFoamBreakLow: Float
    public var crestFoamBreakHigh: Float
    /// Foam mix weight (0...1).
    public var foamMix: Float
    /// Glint noise map-range pair and `waveH` smoothstep gate (pairs
    /// `low < high`).
    public var glintNoiseLow: Float
    public var glintNoiseHigh: Float
    public var glintWaveLow: Float
    public var glintWaveHigh: Float
    /// Schlick Fresnel reflectance at normal incidence (0...1).
    public var fresnelF0: Float
    /// Fresnel stylized mapping pair and mix weight (pair `low < high`,
    /// weight 0...1; 0 disables the view-dependent sky gloss entirely).
    public var fresnelMapLow: Float
    public var fresnelMapHigh: Float
    public var fresnelWeight: Float
    /// Distance LOD fade pair in metres on aligned render-space XZ
    /// (`lodStart < lodEnd`); crest glow, soft/sharp lines, caustic, crest
    /// foam and glints fade out beyond it.
    public var lodStart: Float
    public var lodEnd: Float
    /// Linear RGB shoreT depth gradient stops (5, deep water to shore).
    public var l1Colors: [SIMD3<Float>]
    /// Linear RGB lakebed mottle stop pair.
    public var lakebedColors: [SIMD3<Float>]
    /// Linear RGB shade-band crest ramp stops (5).
    public var crestColors: [SIMD3<Float>]
    /// Linear RGB glint (cyan/blue-white sparkle) color.
    public var glintColor: SIMD3<Float>
    /// Linear RGB foam color.
    public var foamColor: SIMD3<Float>
    /// Linear RGB crest glow color.
    public var crestGlowColor: SIMD3<Float>
    /// Linear RGB soft crest-line color.
    public var softLineColor: SIMD3<Float>
    /// Linear RGB sharp crest-line color.
    public var sharpLineColor: SIMD3<Float>
    /// Linear RGB caustic contour-line color.
    public var causticLineColor: SIMD3<Float>
    /// Linear RGB Fresnel sky reflection color.
    public var fresnelSkyColor: SIMD3<Float>

    public init(
        geometryWaves: [GaussianSplatMeshWaterSurfaceWave] = [
            GaussianSplatMeshWaterSurfaceWave(
                k: 0.85,
                direction: SIMD2(0.9271839, 0.3746066),
                omega: 2.5132742,
                amplitude: 0.18,
                phase0: 0.4
            ),
            GaussianSplatMeshWaterSurfaceWave(
                k: 1.30,
                direction: SIMD2(-0.3746066, 0.9271839),
                omega: 3.7699112,
                amplitude: 0.09,
                phase0: 2.1
            ),
            GaussianSplatMeshWaterSurfaceWave(
                k: 2.10,
                direction: SIMD2(0.9271839, 0.3746066),
                omega: 5.0265482,
                amplitude: 0.05,
                phase0: 4.4
            ),
            GaussianSplatMeshWaterSurfaceWave(),
            GaussianSplatMeshWaterSurfaceWave(),
        ],
        rippleWaves: [GaussianSplatMeshWaterSurfaceRippleWave] = [
            GaussianSplatMeshWaterSurfaceRippleWave(
                k: 3.1,
                direction: SIMD2(1.0, 0.15),
                omega: 6.2831853,
                amplitude: 1.0,
                phase0: 0.7,
                phaseNoiseWeight: 0.8,
                lineWeight: 0.9
            ),
            GaussianSplatMeshWaterSurfaceRippleWave(
                k: 5.2,
                direction: SIMD2(-0.45, 0.89),
                omega: 8.7964594,
                amplitude: 0.7,
                phase0: 2.9,
                phaseNoiseWeight: 0.5,
                lineWeight: 0.6
            ),
            GaussianSplatMeshWaterSurfaceRippleWave(
                k: 7.7,
                direction: SIMD2(0.62, -0.78),
                omega: 11.3097336,
                amplitude: 0.5,
                phase0: 5.1,
                phaseNoiseWeight: 0.3,
                lineWeight: 0.4
            ),
            GaussianSplatMeshWaterSurfaceRippleWave(
                k: 11.3,
                direction: SIMD2(0.10, 0.99),
                omega: 13.8230077,
                amplitude: 0.35,
                phase0: 1.3,
                phaseNoiseWeight: 0.6,
                lineWeight: 0.3
            ),
            GaussianSplatMeshWaterSurfaceRippleWave(),
            GaussianSplatMeshWaterSurfaceRippleWave(),
        ],
        alphaCutoff: Float = 0.9925,
        shoreFadeStart: Float = 0.90,
        shoreFadeEnd: Float = 0.992,
        warpStrength: Float = 0.38,
        phaseNoiseGain: Float = 1.25,
        noiseWarpScale: Float = 0.045,
        noiseBroadScale: Float = 0.028,
        noiseCaustic1Scale: Float = 0.085,
        noiseCaustic2Scale: Float = 0.155,
        noiseBedScale: Float = 0.12,
        noiseGlintScale: Float = 0.26,
        noiseCrestScale: Float = 0.19,
        noiseShoreScale: Float = 0.09,
        warpDriftRadius: Float = 0.16,
        caustic1DriftRadius: Float = 0.11,
        caustic2DriftRadius: Float = 0.23,
        shoreDriftRadius: Float = 0.19,
        crestDriftRadius: Float = 0.27,
        caustic1Width: Float = 0.055,
        caustic2Width: Float = 0.075,
        caustic2Weight: Float = 0.65,
        causticStrength: Float = 0.55,
        causticMax: Float = 0.42,
        causticPatchLow: Float = 0.32,
        causticPatchHigh: Float = 0.72,
        softLineLow: Float = 0.34,
        softLineHigh: Float = 0.62,
        softLineFactor: Float = 0.36,
        sharpLineLow: Float = 0.55,
        sharpLineHigh: Float = 0.81,
        sharpLineFactor: Float = 0.52,
        lineBreakBase: Float = 0.45,
        lineBreakGain: Float = 0.55,
        lineBreakLow: Float = 0.35,
        lineBreakHigh: Float = 0.78,
        crestGlowLow: Float = 0.36,
        crestGlowHigh: Float = 0.76,
        crestGlowFactor: Float = 0.30,
        shadeHnWeight: Float = 0.34,
        shadeWaveHWeight: Float = 0.38,
        shadeNoiseWeight: Float = 0.28,
        shadeAddFactor: Float = 0.50,
        lakebedLow: Float = 0.52,
        lakebedHigh: Float = 0.98,
        lakebedStrength: Float = 0.42,
        bedWobble: Float = 0.08,
        shoreFoamLow: Float = 0.90,
        shoreFoamHigh: Float = 0.985,
        shoreFoamNoiseOffset: Float = 0.035,
        crestFoamLow: Float = 0.72,
        crestFoamHigh: Float = 0.94,
        crestFoamBreakLow: Float = 0.33,
        crestFoamBreakHigh: Float = 0.73,
        foamMix: Float = 0.50,
        glintNoiseLow: Float = 0.60,
        glintNoiseHigh: Float = 0.82,
        glintWaveLow: Float = 0.42,
        glintWaveHigh: Float = 0.78,
        fresnelF0: Float = 0.02,
        fresnelMapLow: Float = 0.25,
        fresnelMapHigh: Float = 0.90,
        fresnelWeight: Float = 0.13,
        lodStart: Float = 14.0,
        lodEnd: Float = 48.0,
        l1Colors: [SIMD3<Float>] = [
            SIMD3(0.020, 0.075, 0.170), SIMD3(0.042, 0.210, 0.330),
            SIMD3(0.090, 0.395, 0.480), SIMD3(0.240, 0.700, 0.690),
            SIMD3(0.390, 0.860, 0.830),
        ],
        lakebedColors: [SIMD3<Float>] = [
            SIMD3(0.09, 0.31, 0.26), SIMD3(0.30, 0.65, 0.52),
        ],
        crestColors: [SIMD3<Float>] = [
            SIMD3(0.0, 0.0, 0.0), SIMD3(0.008, 0.026, 0.028),
            SIMD3(0.045, 0.125, 0.115), SIMD3(0.105, 0.245, 0.215),
            SIMD3(0.165, 0.335, 0.290),
        ],
        glintColor: SIMD3<Float> = SIMD3(0.62, 0.90, 1.0),
        foamColor: SIMD3<Float> = SIMD3(0.88, 0.97, 0.96),
        crestGlowColor: SIMD3<Float> = SIMD3(0.30, 0.62, 0.66),
        softLineColor: SIMD3<Float> = SIMD3(0.36, 0.74, 0.78),
        sharpLineColor: SIMD3<Float> = SIMD3(0.55, 0.95, 0.98),
        causticLineColor: SIMD3<Float> = SIMD3(0.42, 0.86, 0.90),
        fresnelSkyColor: SIMD3<Float> = SIMD3(0.10, 0.16, 0.24)
    ) {
        self.geometryWaves = geometryWaves
        self.rippleWaves = rippleWaves
        self.alphaCutoff = alphaCutoff
        self.shoreFadeStart = shoreFadeStart
        self.shoreFadeEnd = shoreFadeEnd
        self.warpStrength = warpStrength
        self.phaseNoiseGain = phaseNoiseGain
        self.noiseWarpScale = noiseWarpScale
        self.noiseBroadScale = noiseBroadScale
        self.noiseCaustic1Scale = noiseCaustic1Scale
        self.noiseCaustic2Scale = noiseCaustic2Scale
        self.noiseBedScale = noiseBedScale
        self.noiseGlintScale = noiseGlintScale
        self.noiseCrestScale = noiseCrestScale
        self.noiseShoreScale = noiseShoreScale
        self.warpDriftRadius = warpDriftRadius
        self.caustic1DriftRadius = caustic1DriftRadius
        self.caustic2DriftRadius = caustic2DriftRadius
        self.shoreDriftRadius = shoreDriftRadius
        self.crestDriftRadius = crestDriftRadius
        self.caustic1Width = caustic1Width
        self.caustic2Width = caustic2Width
        self.caustic2Weight = caustic2Weight
        self.causticStrength = causticStrength
        self.causticMax = causticMax
        self.causticPatchLow = causticPatchLow
        self.causticPatchHigh = causticPatchHigh
        self.softLineLow = softLineLow
        self.softLineHigh = softLineHigh
        self.softLineFactor = softLineFactor
        self.sharpLineLow = sharpLineLow
        self.sharpLineHigh = sharpLineHigh
        self.sharpLineFactor = sharpLineFactor
        self.lineBreakBase = lineBreakBase
        self.lineBreakGain = lineBreakGain
        self.lineBreakLow = lineBreakLow
        self.lineBreakHigh = lineBreakHigh
        self.crestGlowLow = crestGlowLow
        self.crestGlowHigh = crestGlowHigh
        self.crestGlowFactor = crestGlowFactor
        self.shadeHnWeight = shadeHnWeight
        self.shadeWaveHWeight = shadeWaveHWeight
        self.shadeNoiseWeight = shadeNoiseWeight
        self.shadeAddFactor = shadeAddFactor
        self.lakebedLow = lakebedLow
        self.lakebedHigh = lakebedHigh
        self.lakebedStrength = lakebedStrength
        self.bedWobble = bedWobble
        self.shoreFoamLow = shoreFoamLow
        self.shoreFoamHigh = shoreFoamHigh
        self.shoreFoamNoiseOffset = shoreFoamNoiseOffset
        self.crestFoamLow = crestFoamLow
        self.crestFoamHigh = crestFoamHigh
        self.crestFoamBreakLow = crestFoamBreakLow
        self.crestFoamBreakHigh = crestFoamBreakHigh
        self.foamMix = foamMix
        self.glintNoiseLow = glintNoiseLow
        self.glintNoiseHigh = glintNoiseHigh
        self.glintWaveLow = glintWaveLow
        self.glintWaveHigh = glintWaveHigh
        self.fresnelF0 = fresnelF0
        self.fresnelMapLow = fresnelMapLow
        self.fresnelMapHigh = fresnelMapHigh
        self.fresnelWeight = fresnelWeight
        self.lodStart = lodStart
        self.lodEnd = lodEnd
        self.l1Colors = l1Colors
        self.lakebedColors = lakebedColors
        self.crestColors = crestColors
        self.glintColor = glintColor
        self.foamColor = foamColor
        self.crestGlowColor = crestGlowColor
        self.softLineColor = softLineColor
        self.sharpLineColor = sharpLineColor
        self.causticLineColor = causticLineColor
        self.fresnelSkyColor = fresnelSkyColor
    }
}

/// Frozen built-in `gaussian.lawn` shell-lawn parameters.
///
/// The mesh is drawn once per shell (`shellCount` instances, 1...8). Each
/// shell is extruded along the vertex normal by
/// `shellHeight * (instanceID + 1) / shellCount` and samples the same tileable
/// RGBA grass texture at `uv * tileScale`. Color blends `rootColor -> tipColor`
/// from the lowest to the highest shell; alpha is alpha-tested against
/// `alphaCutoff` with lower shells denser (`topDensity` scales the top shell).
/// Wind amplitude scales with shell height by `pow(heightFraction,
/// windHeightWeight)` and is driven by gated Mesh time (`t = 0` rest pose).
public struct GaussianSplatMeshLawnParameters: Sendable, Equatable {
    /// Number of extruded shells (1...8; expected 4).
    public var shellCount: Int
    /// Total grass shell height in metres (> 0); shell spacing is
    /// `shellHeight / shellCount`.
    public var shellHeight: Float
    /// Alpha-test cutoff in `0...1`.
    public var alphaCutoff: Float
    /// Linear RGB color at the lowest shell/root.
    public var rootColor: SIMD3<Float>
    /// Linear RGB color at the top shell/tip.
    public var tipColor: SIMD3<Float>
    /// Tileable grass texture UV scale (both components > 0).
    public var tileScale: SIMD2<Float>
    /// Wind displacement amplitude in metres (>= 0).
    public var windAmplitude: Float
    /// Wind spatial frequency in radians per metre (>= 0).
    public var windFrequency: Float
    /// Wind speed in radians per second.
    public var windSpeed: Float
    /// Wind phase in radians.
    public var windPhase: Float
    /// Exponent applied to the normalized shell height for wind weighting (>= 0).
    public var windHeightWeight: Float
    /// Alpha multiplier at the top shell in `0...1` (lower shells use 1).
    public var topDensity: Float

    public init(
        shellCount: Int = 4,
        shellHeight: Float = 0.22,
        alphaCutoff: Float = 0.5,
        rootColor: SIMD3<Float> = SIMD3(0, 0, 0),
        tipColor: SIMD3<Float> = SIMD3(1, 1, 1),
        tileScale: SIMD2<Float> = SIMD2(1, 1),
        windAmplitude: Float = 0,
        windFrequency: Float = 1.5,
        windSpeed: Float = 1.8,
        windPhase: Float = 0,
        windHeightWeight: Float = 1,
        topDensity: Float = 1
    ) {
        self.shellCount = shellCount
        self.shellHeight = shellHeight
        self.alphaCutoff = alphaCutoff
        self.rootColor = rootColor
        self.tipColor = tipColor
        self.tileScale = tileScale
        self.windAmplitude = windAmplitude
        self.windFrequency = windFrequency
        self.windSpeed = windSpeed
        self.windPhase = windPhase
        self.windHeightWeight = windHeightWeight
        self.topDensity = topDensity
    }
}

public struct GaussianSplatMeshMaterial: Sendable, Equatable {
    /// Legacy-compatible aggregate flags derived from the generic record by
    /// the decoder: bit0 unlit, bit1 emissive, bit2 additive, bit3 alpha.
    /// Pipeline selection uses `blendMode`; `emissive` still feeds the HDR pulse.
    public var flags: GaussianSplatMeshMaterialFlags
    public var blendMode: GaussianSplatMeshBlendMode
    public var cullMode: GaussianSplatMeshCullMode
    public var depthMode: GaussianSplatMeshDepthMode
    /// Linear RGBA multiplier. RGB may exceed 1.0 for HDR emissive surfaces;
    /// alpha is in 0...1.
    public var color: SIMD4<Float>
    /// Ordered fragment texture bindings, index into
    /// `GaussianSplatMeshLayer.textures`. Slot 0 is the base texture; empty
    /// binds the package's white fallback texture.
    public var textureIndices: [Int]
    /// UV scroll velocity in UV units per second; zero disables motion.
    public var uvScrollVelocity: SIMD2<Float>
    /// Identifier of the material program that interprets this material and
    /// `payload`. Built-in IDs are listed in
    /// `GaussianSplatMeshBuiltInProgramID`; app programs register their own.
    public var programID: String
    /// Opaque program-owned parameter bytes. Built-in programs use frozen
    /// legacy block layouts; app programs define their own schema.
    public var payload: Data
    /// Built-in frozen-compat kind derived from `programID`; nil for
    /// app-defined programs.
    public var kind: GaussianSplatMeshMaterialKind?
    /// Built-in stylized parameters (`gaussian.stylized`).
    public var style: GaussianSplatMeshMaterialStyle?
    /// Built-in water parameters (`gaussian.water`).
    public var water: GaussianSplatMeshWaterParameters?
    /// Built-in shell-lawn parameters (`gaussian.lawn`).
    public var lawn: GaussianSplatMeshLawnParameters?
    /// Built-in grass_ground parameters (`gaussian.grass_ground`).
    public var grassGround: GaussianSplatMeshGrassGroundParameters?
    /// Built-in water_surface parameters (`gaussian.water_surface`).
    public var waterSurface: GaussianSplatMeshWaterSurfaceParameters?

    /// Convenience view of the base (slot 0) texture binding.
    public var textureIndex: Int? {
        get { textureIndices.first }
        set {
            if let newValue {
                if textureIndices.isEmpty {
                    textureIndices = [newValue]
                } else {
                    textureIndices[0] = newValue
                }
            } else {
                textureIndices.removeAll()
            }
        }
    }

    public init(
        flags: GaussianSplatMeshMaterialFlags = [],
        color: SIMD4<Float> = SIMD4(1, 1, 1, 1),
        textureIndex: Int? = nil,
        uvScrollVelocity: SIMD2<Float>? = nil,
        style: GaussianSplatMeshMaterialStyle? = nil,
        kind: GaussianSplatMeshMaterialKind? = nil,
        water: GaussianSplatMeshWaterParameters? = nil,
        lawn: GaussianSplatMeshLawnParameters? = nil,
        grassGround: GaussianSplatMeshGrassGroundParameters? = nil,
        waterSurface: GaussianSplatMeshWaterSurfaceParameters? = nil,
        programID: String? = nil,
        payload: Data? = nil,
        blendMode: GaussianSplatMeshBlendMode? = nil,
        cullMode: GaussianSplatMeshCullMode = .none,
        depthMode: GaussianSplatMeshDepthMode = .stageOrder,
        textureIndices: [Int] = []
    ) {
        let resolvedBlend: GaussianSplatMeshBlendMode
        if let blendMode {
            resolvedBlend = blendMode
        } else if flags.contains(.additive) {
            resolvedBlend = .additive
        } else if flags.contains(.alpha) {
            resolvedBlend = .alpha
        } else {
            resolvedBlend = .opaque
        }
        self.flags = flags
        self.blendMode = resolvedBlend
        self.cullMode = cullMode
        self.depthMode = depthMode
        self.color = color
        if !textureIndices.isEmpty {
            self.textureIndices = textureIndices
        } else if let textureIndex {
            self.textureIndices = [textureIndex]
        } else {
            self.textureIndices = []
        }
        self.uvScrollVelocity = uvScrollVelocity ?? .zero
        if let programID {
            self.programID = programID
        } else {
            switch kind {
            case .unlit: self.programID = GaussianSplatMeshBuiltInProgramID.unlit
            case .stylized: self.programID = GaussianSplatMeshBuiltInProgramID.stylized
            case .water: self.programID = GaussianSplatMeshBuiltInProgramID.water
            case .lawn: self.programID = GaussianSplatMeshBuiltInProgramID.lawn
            case .grassGround: self.programID = GaussianSplatMeshBuiltInProgramID.grassGround
            case .grassBlades: self.programID = GaussianSplatMeshBuiltInProgramID.grassBlades
            case .waterSurface: self.programID = GaussianSplatMeshBuiltInProgramID.waterSurface
            default: self.programID = GaussianSplatMeshBuiltInProgramID.unlit
            }
        }
        self.payload = payload ?? Data()
        self.kind = kind
        self.style = style
        self.water = water
        self.lawn = lawn
        self.grassGround = grassGround
        self.waterSurface = waterSurface
    }
}

public struct GaussianSplatMeshVertex: Sendable, Equatable {
    public var position: SIMD3<Float>
    /// Standard-layout vertex normal (may be a custom/envelope normal).
    public var normal: SIMD3<Float>?
    public var uv: SIMD2<Float>
    /// Linear RGBA vertex color, or nil when the asset has no vertex colors.
    public var color: SIMD4<Float>?
    /// Standard-layout style weights (x wind, y rim mask, z cel weight, w light bias).
    public var style: SIMD4<Float>?

    public init(
        position: SIMD3<Float>,
        normal: SIMD3<Float>? = nil,
        uv: SIMD2<Float> = .zero,
        color: SIMD4<Float>? = nil,
        style: SIMD4<Float>? = nil
    ) {
        self.position = position
        self.normal = normal
        self.uv = uv
        self.color = color
        self.style = style
    }
}

public struct GaussianSplatMeshSubmesh: Sendable, Equatable {
    /// Offset in indices (always a multiple of 3).
    public var indexOffset: Int
    /// Number of indices (always a positive multiple of 3).
    public var indexCount: Int
    /// Index into `GaussianSplatMeshLayer.materials`.
    public var materialIndex: Int

    public init(indexOffset: Int, indexCount: Int, materialIndex: Int) {
        self.indexOffset = indexOffset
        self.indexCount = indexCount
        self.materialIndex = materialIndex
    }

    public var indexRange: Range<Int> {
        indexOffset..<(indexOffset + indexCount)
    }
}

public struct GaussianSplatMeshBounds: Sendable, Equatable {
    public let min: SIMD3<Float>
    public let max: SIMD3<Float>

    public init(min: SIMD3<Float>, max: SIMD3<Float>) {
        self.min = min
        self.max = max
    }

    public var center: SIMD3<Float> { (min + max) * 0.5 }
    public var size: SIMD3<Float> { max - min }
    public var maxExtent: Float {
        let extent = size
        return Swift.max(extent.x, Swift.max(extent.y, extent.z))
    }
}

// MARK: - Asset

/// Decoded GMSL v1 mesh-layer asset (single generic container format).
public struct GaussianSplatMeshLayer: Sendable, Equatable {
    public static let magic = "GMSL"
    public static let formatVersion: UInt16 = 1
    public static let supportedVersions: [UInt16] = [1]
    public static let fileExtension = "gmsl"
    /// Upper bound checked before reading a `.gmsl` file into memory.
    public static let maximumFileSizeBytes = 512 * 1024 * 1024

    public let version: UInt16
    /// Declared vertex layout. `.standard` layers populate `vertices`;
    /// `.custom(stride:)` layers populate `rawVertexData` instead.
    public let vertexLayout: GaussianSplatMeshVertexLayout
    /// Byte stride of one vertex in the layer's vertex layout.
    public let vertexStride: Int
    /// Parsed standard vertices; empty for `.custom` layers.
    public let vertices: [GaussianSplatMeshVertex]
    /// Raw vertex bytes for `.custom` layers; nil for `.standard` layers.
    public let rawVertexData: Data?
    /// Triangle-list indices into `vertices`.
    public let indices: [UInt32]
    /// Ordered triangle ranges. Submeshes partition `indices` contiguously and
    /// draw in table order, each using one material.
    public let submeshes: [GaussianSplatMeshSubmesh]
    public let materials: [GaussianSplatMeshMaterial]
    /// Texture reference table; paths are relative to a caller-supplied root.
    public let textures: [GaussianSplatMeshTexture]
    /// Axis-aligned bounds computed from vertex positions (metres, asset space).
    public let bounds: GaussianSplatMeshBounds

    public var hasVertexColors: Bool {
        vertices.contains { $0.color != nil }
    }

    /// True when the layer carries standard vertex normals/style weights.
    public var hasVertexNormals: Bool {
        vertices.contains { $0.normal != nil }
    }

    /// True when any material uses the built-in stylized program.
    public var hasStylizedMaterials: Bool {
        materials.contains { $0.style != nil }
    }

    public var versionDescription: String {
        "GMSL v\(version)"
    }

    // MARK: Loading

    /// Decodes and validates a GMSL binary payload.
    public static func load(data: Data) throws -> GaussianSplatMeshLayer {
        do {
            let decoded = try MeshLayerBinary.decode(data)
            return GaussianSplatMeshLayer(decoded: decoded)
        } catch let error as MeshLayerBinaryError {
            throw GaussianSplatMeshLayerError(error)
        }
    }

    /// Reads, decodes and validates a `.gmsl` file.
    ///
    /// When `textureBaseURL` is provided every referenced texture path is
    /// resolved relative to it (with symlink resolution and containment
    /// checks), must remain inside that directory, and must exist as a regular
    /// file; otherwise only structural references inside the binary are
    /// validated. Files larger than `maximumFileSizeBytes` are rejected before
    /// reading.
    public static func load(
        from url: URL,
        textureBaseURL: URL? = nil
    ) throws -> GaussianSplatMeshLayer {
        if let fileSize = try? url.resourceValues(forKeys: [.fileSizeKey]).fileSize,
           fileSize > maximumFileSizeBytes {
            throw GaussianSplatMeshLayerError.fileTooLarge(bytes: fileSize)
        }
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw GaussianSplatMeshLayerError.fileReadFailed(
                "\(url.lastPathComponent): \(error.localizedDescription)"
            )
        }
        guard data.count <= maximumFileSizeBytes else {
            throw GaussianSplatMeshLayerError.fileTooLarge(bytes: data.count)
        }
        let layer = try load(data: data)
        if let textureBaseURL {
            try layer.validateTexturesExist(relativeTo: textureBaseURL)
        }
        return layer
    }

    /// Verifies that every referenced texture exists as a regular file under
    /// `baseURL`. Lexical validation happens in the decoder; this also resolves
    /// symlinks and rejects targets that escape the base directory.
    public func validateTexturesExist(relativeTo baseURL: URL) throws {
        let manager = FileManager.default
        for index in textures.indices {
            let resolved = try validatedTextureURL(for: index, relativeTo: baseURL)
            var isDirectory: ObjCBool = false
            let exists = manager.fileExists(
                atPath: resolved.path,
                isDirectory: &isDirectory
            )
            guard exists, !isDirectory.boolValue else {
                throw GaussianSplatMeshLayerError.missingTexture(textures[index].path)
            }
        }
    }

    /// Resolves a texture reference to a file URL under `baseURL`, rejecting
    /// paths whose resolved symlink target is outside `baseURL`.
    public func validatedTextureURL(
        for index: Int,
        relativeTo baseURL: URL
    ) throws -> URL {
        guard let candidate = lexicalTextureURL(for: index, relativeTo: baseURL) else {
            throw GaussianSplatMeshLayerError.invalidReference(
                "texture index \(index) is out of range"
            )
        }
        guard Self.isContained(candidate, in: baseURL) else {
            throw GaussianSplatMeshLayerError.textureEscapesBaseURL(
                textures[index].path
            )
        }
        return candidate
    }

    /// Resolves a texture reference to a file URL under `baseURL`. Returns nil
    /// for an out-of-range index or a path whose resolved target escapes
    /// `baseURL`; use `validatedTextureURL` when the reason matters.
    public func textureURL(for index: Int, relativeTo baseURL: URL) -> URL? {
        guard let candidate = lexicalTextureURL(for: index, relativeTo: baseURL) else {
            return nil
        }
        guard Self.isContained(candidate, in: baseURL) else {
            return nil
        }
        return candidate
    }

    private func lexicalTextureURL(for index: Int, relativeTo baseURL: URL) -> URL? {
        guard textures.indices.contains(index) else { return nil }
        return textures[index].path
            .split(separator: "/")
            .reduce(baseURL) { url, component in
                url.appendingPathComponent(String(component))
            }
    }

    private static func isContained(_ candidate: URL, in baseURL: URL) -> Bool {
        let root = baseURL.standardizedFileURL.resolvingSymlinksInPath()
        let target = candidate.standardizedFileURL.resolvingSymlinksInPath()
        let rootPath = root.path.hasSuffix("/") ? root.path : root.path + "/"
        return target.path.hasPrefix(rootPath)
    }

    private init(decoded: MeshLayerBinaryData) {
        self.version = decoded.version
        self.vertexStride = decoded.vertexStride
        if decoded.vertexLayout == MeshLayerBinary.vertexLayoutCustomRaw {
            self.vertexLayout = .custom(stride: decoded.vertexStride)
        } else {
            self.vertexLayout = .standard
        }
        self.rawVertexData = decoded.rawVertexData
        self.vertices = decoded.vertices.map {
            GaussianSplatMeshVertex(
                position: $0.position,
                normal: $0.normal,
                uv: $0.uv,
                color: $0.color,
                style: $0.style
            )
        }
        self.indices = decoded.indices
        self.submeshes = decoded.submeshes.map {
            GaussianSplatMeshSubmesh(
                indexOffset: $0.indexOffset,
                indexCount: $0.indexCount,
                materialIndex: $0.materialIndex
            )
        }
        self.materials = decoded.materials.map { material in
            let style = material.style.map { value in
                GaussianSplatMeshMaterialStyle(
                    isCelEnabled: value.flags & MeshLayerBinaryData.MaterialStyle.flagCel != 0,
                    isRimEnabled: value.flags & MeshLayerBinaryData.MaterialStyle.flagRim != 0,
                    usesAlphaTest: value.flags & MeshLayerBinaryData.MaterialStyle.flagAlphaTest != 0,
                    usesWind: value.flags & MeshLayerBinaryData.MaterialStyle.flagWind != 0,
                    celThresholds: value.celThresholds,
                    celShadowColor: value.celShadowColor,
                    celMidColor: value.celMidColor,
                    celLitColor: value.celLitColor,
                    rimColor: value.rimColor,
                    rimStrength: value.rimStrength,
                    rimPower: value.rimPower,
                    alphaCutoff: value.alphaCutoff,
                    windAmplitude: value.windAmplitude,
                    windFrequency: value.windFrequency,
                    windSpeed: value.windSpeed,
                    windPhase: value.windPhase
                )
            }
            let kind = material.kind.flatMap(GaussianSplatMeshMaterialKind.init(rawValue:))
            let water = material.water.map { value in
                GaussianSplatMeshWaterParameters(
                    k: value.k,
                    curv: value.curv,
                    speed: value.speed,
                    origin: value.origin,
                    shoreFoam: value.shoreFoam,
                    shoreFoamNoiseOffset: value.shoreFoamNoiseOffset,
                    crestFoam: value.crestFoam,
                    foamMix: value.foamMix,
                    goldNoise: value.goldNoise,
                    goldWave: value.goldWave,
                    lakebedRange: value.lakebedRange,
                    lakebedStrength: value.lakebedStrength,
                    crestAdd: value.crestAdd,
                    alphaCutoff: value.alphaCutoff,
                    waveNoiseScale: value.waveNoiseScale,
                    lakebedNoiseScale: value.lakebedNoiseScale,
                    goldNoiseScale: value.goldNoiseScale,
                    l1Colors: [
                        value.l1Color0, value.l1Color1, value.l1Color2,
                        value.l1Color3, value.l1Color4,
                    ],
                    lakebedColors: [value.lakebedColor0, value.lakebedColor1],
                    crestColors: [
                        value.crestColor0, value.crestColor1, value.crestColor2,
                        value.crestColor3, value.crestColor4,
                    ],
                    goldColor: value.goldColor,
                    foamColor: value.foamColor
                )
            }
            let lawn = material.lawn.map { value in
                GaussianSplatMeshLawnParameters(
                    shellCount: value.shellCount,
                    shellHeight: value.shellHeight,
                    alphaCutoff: value.alphaCutoff,
                    rootColor: value.rootColor,
                    tipColor: value.tipColor,
                    tileScale: value.tileScale,
                    windAmplitude: value.windAmplitude,
                    windFrequency: value.windFrequency,
                    windSpeed: value.windSpeed,
                    windPhase: value.windPhase,
                    windHeightWeight: value.windHeightWeight,
                    topDensity: value.topDensity
                )
            }
            let grassGround = material.grassGround.map { value in
                GaussianSplatMeshGrassGroundParameters(bandColor: value.bandColor)
            }
            let waterSurface = material.waterSurface.map { value in
                GaussianSplatMeshWaterSurfaceParameters(
                    geometryWaves: value.geometryWaves.map {
                        GaussianSplatMeshWaterSurfaceWave(
                            k: $0.k,
                            direction: SIMD2($0.dirX, $0.dirZ),
                            omega: $0.omega,
                            amplitude: $0.amplitude,
                            phase0: $0.phase0
                        )
                    },
                    rippleWaves: value.rippleWaves.map {
                        GaussianSplatMeshWaterSurfaceRippleWave(
                            k: $0.k,
                            direction: SIMD2($0.dirX, $0.dirZ),
                            omega: $0.omega,
                            amplitude: $0.amplitude,
                            phase0: $0.phase0,
                            phaseNoiseWeight: $0.phaseNoiseWeight,
                            lineWeight: $0.lineWeight
                        )
                    },
                    alphaCutoff: value.alphaCutoff,
                    shoreFadeStart: value.shoreFadeStart,
                    shoreFadeEnd: value.shoreFadeEnd,
                    warpStrength: value.warpStrength,
                    phaseNoiseGain: value.phaseNoiseGain,
                    noiseWarpScale: value.noiseWarpScale,
                    noiseBroadScale: value.noiseBroadScale,
                    noiseCaustic1Scale: value.noiseCaustic1Scale,
                    noiseCaustic2Scale: value.noiseCaustic2Scale,
                    noiseBedScale: value.noiseBedScale,
                    noiseGlintScale: value.noiseGlintScale,
                    noiseCrestScale: value.noiseCrestScale,
                    noiseShoreScale: value.noiseShoreScale,
                    warpDriftRadius: value.warpDriftRadius,
                    caustic1DriftRadius: value.caustic1DriftRadius,
                    caustic2DriftRadius: value.caustic2DriftRadius,
                    shoreDriftRadius: value.shoreDriftRadius,
                    crestDriftRadius: value.crestDriftRadius,
                    caustic1Width: value.caustic1Width,
                    caustic2Width: value.caustic2Width,
                    caustic2Weight: value.caustic2Weight,
                    causticStrength: value.causticStrength,
                    causticMax: value.causticMax,
                    causticPatchLow: value.causticPatchLow,
                    causticPatchHigh: value.causticPatchHigh,
                    softLineLow: value.softLineLow,
                    softLineHigh: value.softLineHigh,
                    softLineFactor: value.softLineFactor,
                    sharpLineLow: value.sharpLineLow,
                    sharpLineHigh: value.sharpLineHigh,
                    sharpLineFactor: value.sharpLineFactor,
                    lineBreakBase: value.lineBreakBase,
                    lineBreakGain: value.lineBreakGain,
                    lineBreakLow: value.lineBreakLow,
                    lineBreakHigh: value.lineBreakHigh,
                    crestGlowLow: value.crestGlowLow,
                    crestGlowHigh: value.crestGlowHigh,
                    crestGlowFactor: value.crestGlowFactor,
                    shadeHnWeight: value.shadeHnWeight,
                    shadeWaveHWeight: value.shadeWaveHWeight,
                    shadeNoiseWeight: value.shadeNoiseWeight,
                    shadeAddFactor: value.shadeAddFactor,
                    lakebedLow: value.lakebedLow,
                    lakebedHigh: value.lakebedHigh,
                    lakebedStrength: value.lakebedStrength,
                    bedWobble: value.bedWobble,
                    shoreFoamLow: value.shoreFoamLow,
                    shoreFoamHigh: value.shoreFoamHigh,
                    shoreFoamNoiseOffset: value.shoreFoamNoiseOffset,
                    crestFoamLow: value.crestFoamLow,
                    crestFoamHigh: value.crestFoamHigh,
                    crestFoamBreakLow: value.crestFoamBreakLow,
                    crestFoamBreakHigh: value.crestFoamBreakHigh,
                    foamMix: value.foamMix,
                    glintNoiseLow: value.glintNoiseLow,
                    glintNoiseHigh: value.glintNoiseHigh,
                    glintWaveLow: value.glintWaveLow,
                    glintWaveHigh: value.glintWaveHigh,
                    fresnelF0: value.fresnelF0,
                    fresnelMapLow: value.fresnelMapLow,
                    fresnelMapHigh: value.fresnelMapHigh,
                    fresnelWeight: value.fresnelWeight,
                    lodStart: value.lodStart,
                    lodEnd: value.lodEnd,
                    l1Colors: [
                        value.l1Color0, value.l1Color1, value.l1Color2,
                        value.l1Color3, value.l1Color4,
                    ],
                    lakebedColors: [value.lakebedColor0, value.lakebedColor1],
                    crestColors: [
                        value.crestColor0, value.crestColor1, value.crestColor2,
                        value.crestColor3, value.crestColor4,
                    ],
                    glintColor: value.glintColor,
                    foamColor: value.foamColor,
                    crestGlowColor: value.crestGlowColor,
                    softLineColor: value.softLineColor,
                    sharpLineColor: value.sharpLineColor,
                    causticLineColor: value.causticLineColor,
                    fresnelSkyColor: value.fresnelSkyColor
                )
            }
            return GaussianSplatMeshMaterial(
                flags: GaussianSplatMeshMaterialFlags(rawValue: material.flags),
                color: material.color,
                uvScrollVelocity: material.scrollVelocity,
                style: style,
                kind: kind,
                water: water,
                lawn: lawn,
                grassGround: grassGround,
                waterSurface: waterSurface,
                programID: material.programID,
                payload: material.payload,
                blendMode: GaussianSplatMeshBlendMode(rawValue: material.blendMode),
                cullMode: GaussianSplatMeshCullMode(rawValue: material.cullMode) ?? .none,
                depthMode: GaussianSplatMeshDepthMode(rawValue: material.depthMode) ?? .stageOrder,
                textureIndices: material.textureIndices
            )
        }
        self.textures = decoded.textures.map { texture in
            GaussianSplatMeshTexture(
                path: texture.path,
                wrapU: GaussianSplatMeshTextureWrap(rawValue: texture.wrapU) ?? .clampToEdge,
                wrapV: GaussianSplatMeshTextureWrap(rawValue: texture.wrapV) ?? .clampToEdge
            )
        }
        self.bounds = GaussianSplatMeshBounds(
            min: decoded.boundsMin,
            max: decoded.boundsMax
        )
    }
}
