/*
 Public generic mesh-layer asset API.

 `GaussianSplatMeshLayer` is the decoded form of a versioned `.gmsl` binary asset
 (GMSL v1/v2/v3, documented in docs/mesh-layer-format.md). It is intentionally
 theme-agnostic: environment layers, props or overlays can be authored as mesh
 layers without app-specific naming or paths in this package.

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

    /// GMSL v1 pre-baked unlit shading (texture and vertex/material color are
    /// the final lighting). GMSL v2 keeps base colors pre-baked in textures but
    /// selects the built-in stylized shader from its material style record
    /// (cel/rim/alpha-test/wind); the flag remains validated and reserved.
    public static let unlit = GaussianSplatMeshMaterialFlags(rawValue: 1 << 0)
    /// Output linear HDR color; color components above 1.0 are valid and feed
    /// the HDR emissive/post pipeline.
    public static let emissive = GaussianSplatMeshMaterialFlags(rawValue: 1 << 1)
    /// Additive blending. Mutually exclusive with `alpha`.
    public static let additive = GaussianSplatMeshMaterialFlags(rawValue: 1 << 2)
    /// Alpha blending using source alpha. Mutually exclusive with `additive`.
    public static let alpha = GaussianSplatMeshMaterialFlags(rawValue: 1 << 3)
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

/// Optional GMSL v2/v3 stylized shading parameters for one material.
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

/// Explicit GMSL v3 per-material shading kind. v1/v2 materials do not carry
/// an explicit kind (`GaussianSplatMeshMaterial.kind == nil`); v1 layers render
/// unlit and v2 layers render stylized.
public enum GaussianSplatMeshMaterialKind: UInt8, CaseIterable, Sendable, Equatable {
    case unlit = 0
    case stylized = 1
    case water = 2
    case lawn = 3
}

/// GMSL v3 opaque water material parameters.
///
/// The built-in water shader blends `nearColor -> farColor` by the view
/// grazing factor `1 - saturate(dot(N, V))` remapped from
/// `nearGrazing...farGrazing`, overlays two opposing scrolling cel ripple
/// bands (`flowA`/`flowB` in UV units per second, driven by gated Mesh time so
/// `t = 0` is the authored static pose), and adds baked shore/shallow
/// brightening `shallowColor * shallowStrength * vertexColor.a`. It never
/// binds scene depth and does no planar reflection or vertex wave motion.
public struct GaussianSplatMeshWaterParameters: Sendable, Equatable {
    /// UV scale of ripple layer A (both components > 0).
    public var rippleScaleA: SIMD2<Float>
    /// UV scale of ripple layer B (both components > 0).
    public var rippleScaleB: SIMD2<Float>
    /// UV velocity of ripple layer A in UV units per second.
    public var flowA: SIMD2<Float>
    /// UV velocity of ripple layer B in UV units per second. Must oppose
    /// `flowA` (`dot(flowA, flowB) < 0`).
    public var flowB: SIMD2<Float>
    /// Cel ripple band frequency (> 0).
    public var bandFrequency: Float
    /// Cel band edge sharpness (>= 0).
    public var bandSharpness: Float
    /// Ripple band tint strength in `0...1`.
    public var rippleContrast: Float
    /// Baked shallow/shore brightening strength (>= 0).
    public var shallowStrength: Float
    /// Grazing threshold where the near color starts (0...1).
    public var nearGrazing: Float
    /// Grazing threshold where the far color is reached (0...1, > nearGrazing).
    public var farGrazing: Float
    /// Linear RGB deep/steep-view water color.
    public var nearColor: SIMD3<Float>
    /// Linear RGB far/grazing luminous water color.
    public var farColor: SIMD3<Float>
    /// Linear RGB cel ripple band tint.
    public var bandColor: SIMD3<Float>
    /// Linear RGB baked shallow/shore highlight color.
    public var shallowColor: SIMD3<Float>

    public init(
        rippleScaleA: SIMD2<Float> = SIMD2(1, 1),
        rippleScaleB: SIMD2<Float> = SIMD2(1, 1),
        flowA: SIMD2<Float> = SIMD2(0, 0),
        flowB: SIMD2<Float> = SIMD2(0, 0),
        bandFrequency: Float = 1,
        bandSharpness: Float = 0.1,
        rippleContrast: Float = 0.5,
        shallowStrength: Float = 0,
        nearGrazing: Float = 0.2,
        farGrazing: Float = 0.8,
        nearColor: SIMD3<Float> = SIMD3(0, 0, 0),
        farColor: SIMD3<Float> = SIMD3(1, 1, 1),
        bandColor: SIMD3<Float> = SIMD3(1, 1, 1),
        shallowColor: SIMD3<Float> = SIMD3(1, 1, 1)
    ) {
        self.rippleScaleA = rippleScaleA
        self.rippleScaleB = rippleScaleB
        self.flowA = flowA
        self.flowB = flowB
        self.bandFrequency = bandFrequency
        self.bandSharpness = bandSharpness
        self.rippleContrast = rippleContrast
        self.shallowStrength = shallowStrength
        self.nearGrazing = nearGrazing
        self.farGrazing = farGrazing
        self.nearColor = nearColor
        self.farColor = farColor
        self.bandColor = bandColor
        self.shallowColor = shallowColor
    }
}

/// GMSL v3 GPU shell-lawn material parameters.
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
    public var flags: GaussianSplatMeshMaterialFlags
    /// Linear RGBA multiplier. RGB may exceed 1.0 for HDR emissive surfaces;
    /// alpha is in 0...1.
    public var color: SIMD4<Float>
    /// Index into `GaussianSplatMeshLayer.textures`, or nil when untextured.
    public var textureIndex: Int?
    /// UV scroll velocity in UV units per second. Present when the asset sets
    /// the UV-scroll header flag; zero disables motion for this material.
    public var uvScrollVelocity: SIMD2<Float>?
    /// GMSL v2/v3 stylized material parameters; nil for other kinds.
    public var style: GaussianSplatMeshMaterialStyle?
    /// Explicit GMSL v3 material kind; nil for v1/v2 assets.
    public var kind: GaussianSplatMeshMaterialKind?
    /// GMSL v3 water parameters; present only for `.water` materials.
    public var water: GaussianSplatMeshWaterParameters?
    /// GMSL v3 shell-lawn parameters; present only for `.lawn` materials.
    public var lawn: GaussianSplatMeshLawnParameters?

    public init(
        flags: GaussianSplatMeshMaterialFlags = [],
        color: SIMD4<Float> = SIMD4(1, 1, 1, 1),
        textureIndex: Int? = nil,
        uvScrollVelocity: SIMD2<Float>? = nil,
        style: GaussianSplatMeshMaterialStyle? = nil,
        kind: GaussianSplatMeshMaterialKind? = nil,
        water: GaussianSplatMeshWaterParameters? = nil,
        lawn: GaussianSplatMeshLawnParameters? = nil
    ) {
        self.flags = flags
        self.color = color
        self.textureIndex = textureIndex
        self.uvScrollVelocity = uvScrollVelocity
        self.style = style
        self.kind = kind
        self.water = water
        self.lawn = lawn
    }
}

public struct GaussianSplatMeshVertex: Sendable, Equatable {
    public var position: SIMD3<Float>
    /// GMSL v2/v3 vertex normal (may be a custom/envelope normal); nil for v1.
    public var normal: SIMD3<Float>?
    public var uv: SIMD2<Float>
    /// Linear RGBA vertex color, or nil when the asset has no vertex colors.
    public var color: SIMD4<Float>?
    /// GMSL v2/v3 style weights (x wind, y rim mask, z cel weight, w light bias);
    /// nil for v1.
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

/// Optional per-asset vertex-sway animation parameters.
///
/// Suggested shader displacement: offset XZ by
/// `sin(time * speed + (position.x + position.z) * frequency + phase) * amplitude * weight`
/// where `weight` can be derived from UV.y (0 at root, 1 at tip) so anchored
/// geometry stays planted. Values are unitless except amplitude (metres) and
/// frequency (radians per metre).
public struct GaussianSplatMeshVertexSway: Sendable, Equatable {
    public var amplitude: Float
    public var frequency: Float
    public var speed: Float
    public var phase: Float

    public init(amplitude: Float, frequency: Float, speed: Float, phase: Float) {
        self.amplitude = amplitude
        self.frequency = frequency
        self.speed = speed
        self.phase = phase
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

/// Decoded GMSL v1/v2/v3 mesh-layer asset.
public struct GaussianSplatMeshLayer: Sendable, Equatable {
    public static let magic = "GMSL"
    /// Highest supported GMSL version (v1/v2 assets stay readable).
    public static let formatVersion: UInt16 = 3
    public static let supportedVersions: [UInt16] = [1, 2, 3]
    public static let fileExtension = "gmsl"
    /// Upper bound checked before reading a `.gmsl` file into memory.
    public static let maximumFileSizeBytes = 512 * 1024 * 1024

    public let version: UInt16
    public let vertices: [GaussianSplatMeshVertex]
    /// Triangle-list indices into `vertices`.
    public let indices: [UInt32]
    /// Ordered triangle ranges. Submeshes partition `indices` contiguously and
    /// draw in table order, each using one material.
    public let submeshes: [GaussianSplatMeshSubmesh]
    public let materials: [GaussianSplatMeshMaterial]
    /// Texture reference table; paths are relative to a caller-supplied root.
    public let textures: [GaussianSplatMeshTexture]
    public let vertexSway: GaussianSplatMeshVertexSway?
    /// Axis-aligned bounds computed from vertex positions (metres, asset space).
    public let bounds: GaussianSplatMeshBounds

    public var hasVertexColors: Bool {
        vertices.contains { $0.color != nil }
    }

    /// True when the layer carries GMSL v2/v3 vertex normals/style weights.
    public var hasVertexNormals: Bool {
        vertices.contains { $0.normal != nil }
    }

    /// True when any material carries GMSL v2/v3 stylized parameters.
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
                    rippleScaleA: value.rippleScaleA,
                    rippleScaleB: value.rippleScaleB,
                    flowA: value.flowA,
                    flowB: value.flowB,
                    bandFrequency: value.bandFrequency,
                    bandSharpness: value.bandSharpness,
                    rippleContrast: value.rippleContrast,
                    shallowStrength: value.shallowStrength,
                    nearGrazing: value.nearGrazing,
                    farGrazing: value.farGrazing,
                    nearColor: value.nearColor,
                    farColor: value.farColor,
                    bandColor: value.bandColor,
                    shallowColor: value.shallowColor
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
            return GaussianSplatMeshMaterial(
                flags: GaussianSplatMeshMaterialFlags(rawValue: material.flags),
                color: material.color,
                textureIndex: material.textureIndex >= 0 ? Int(material.textureIndex) : nil,
                uvScrollVelocity: material.scrollVelocity,
                style: style,
                kind: kind,
                water: water,
                lawn: lawn
            )
        }
        self.textures = decoded.textures.map { texture in
            GaussianSplatMeshTexture(
                path: texture.path,
                wrapU: GaussianSplatMeshTextureWrap(rawValue: texture.wrapU) ?? .clampToEdge,
                wrapV: GaussianSplatMeshTextureWrap(rawValue: texture.wrapV) ?? .clampToEdge
            )
        }
        self.vertexSway = decoded.sway.map {
            GaussianSplatMeshVertexSway(
                amplitude: $0.amplitude,
                frequency: $0.frequency,
                speed: $0.speed,
                phase: $0.phase
            )
        }
        self.bounds = GaussianSplatMeshBounds(
            min: decoded.boundsMin,
            max: decoded.boundsMax
        )
    }
}
