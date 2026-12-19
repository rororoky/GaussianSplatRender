/*
 Public generic mesh-layer asset API.

 `GaussianMeshLayer` is the decoded form of a versioned `.gmsl` binary asset
 (GMSL v1, documented in docs/mesh-layer-format.md). It is intentionally
 theme-agnostic: environment layers, props or overlays can be authored as mesh
 layers without shrine-specific naming or paths in this package.

 Rendering and GPU resource setup live in later layers; this file only models,
 loads and validates the asset.
*/

import Foundation
import GaussianSplatCore
import simd

// MARK: - Errors

public enum GaussianMeshLayerError: Error, LocalizedError, Equatable, Sendable {
    case fileReadFailed(String)
    case invalidMagic(String)
    case unsupportedVersion(UInt16)
    case truncated(offset: Int, needed: Int, available: Int)
    case invalidData(String)
    case invalidIndex(String)
    case invalidReference(String)
    case missingTexture(String)

    public var errorDescription: String? {
        switch self {
        case .fileReadFailed(let detail):
            "Failed to read mesh layer file: \(detail)"
        case .invalidMagic(let found):
            "Invalid mesh layer magic '\(found)' (expected '\(GaussianMeshLayer.magic)')"
        case .unsupportedVersion(let version):
            "Unsupported mesh layer format version \(version) (supported: \(GaussianMeshLayer.formatVersion))"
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
public struct GaussianMeshMaterialFlags: OptionSet, Sendable, Equatable, Hashable {
    public let rawValue: UInt16

    public init(rawValue: UInt16) {
        self.rawValue = rawValue
    }

    /// Pre-baked unlit shading: use texture and vertex/material color directly.
    public static let unlit = GaussianMeshMaterialFlags(rawValue: 1 << 0)
    /// Output linear HDR color; color components above 1.0 are valid and feed
    /// the HDR emissive/post pipeline.
    public static let emissive = GaussianMeshMaterialFlags(rawValue: 1 << 1)
    /// Additive blending. Mutually exclusive with `alpha`.
    public static let additive = GaussianMeshMaterialFlags(rawValue: 1 << 2)
    /// Alpha blending using source alpha. Mutually exclusive with `additive`.
    public static let alpha = GaussianMeshMaterialFlags(rawValue: 1 << 3)
}

public enum GaussianMeshTextureWrap: UInt8, Sendable, Equatable {
    case clampToEdge = 0
    case `repeat` = 1
    case mirroredRepeat = 2
}

public struct GaussianMeshTexture: Sendable, Equatable {
    /// Relative path using `/` separators. Never absolute or containing `.`/`..`.
    public var path: String
    public var wrapU: GaussianMeshTextureWrap
    public var wrapV: GaussianMeshTextureWrap

    public init(
        path: String,
        wrapU: GaussianMeshTextureWrap = .clampToEdge,
        wrapV: GaussianMeshTextureWrap = .clampToEdge
    ) {
        self.path = path
        self.wrapU = wrapU
        self.wrapV = wrapV
    }
}

public struct GaussianMeshMaterial: Sendable, Equatable {
    public var flags: GaussianMeshMaterialFlags
    /// Linear RGBA multiplier. RGB may exceed 1.0 for HDR emissive surfaces;
    /// alpha is in 0...1.
    public var color: SIMD4<Float>
    /// Index into `GaussianMeshLayer.textures`, or nil when untextured.
    public var textureIndex: Int?
    /// UV scroll velocity in UV units per second. Present when the asset sets
    /// the UV-scroll header flag; zero disables motion for this material.
    public var uvScrollVelocity: SIMD2<Float>?

    public init(
        flags: GaussianMeshMaterialFlags = [],
        color: SIMD4<Float> = SIMD4(1, 1, 1, 1),
        textureIndex: Int? = nil,
        uvScrollVelocity: SIMD2<Float>? = nil
    ) {
        self.flags = flags
        self.color = color
        self.textureIndex = textureIndex
        self.uvScrollVelocity = uvScrollVelocity
    }
}

public struct GaussianMeshVertex: Sendable, Equatable {
    public var position: SIMD3<Float>
    public var uv: SIMD2<Float>
    /// Linear RGBA vertex color, or nil when the asset has no vertex colors.
    public var color: SIMD4<Float>?

    public init(
        position: SIMD3<Float>,
        uv: SIMD2<Float> = .zero,
        color: SIMD4<Float>? = nil
    ) {
        self.position = position
        self.uv = uv
        self.color = color
    }
}

public struct GaussianMeshSubmesh: Sendable, Equatable {
    /// Offset in indices (always a multiple of 3).
    public var indexOffset: Int
    /// Number of indices (always a positive multiple of 3).
    public var indexCount: Int
    /// Index into `GaussianMeshLayer.materials`.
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
public struct GaussianMeshVertexSway: Sendable, Equatable {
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

public struct GaussianMeshBounds: Sendable, Equatable {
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

/// Decoded GMSL v1 mesh-layer asset.
public struct GaussianMeshLayer: Sendable, Equatable {
    public static let magic = "GMSL"
    public static let formatVersion: UInt16 = 1
    public static let fileExtension = "gmsl"

    public let version: UInt16
    public let vertices: [GaussianMeshVertex]
    /// Triangle-list indices into `vertices`.
    public let indices: [UInt32]
    /// Ordered triangle ranges. Submeshes partition `indices` contiguously and
    /// draw in table order, each using one material.
    public let submeshes: [GaussianMeshSubmesh]
    public let materials: [GaussianMeshMaterial]
    /// Texture reference table; paths are relative to a caller-supplied root.
    public let textures: [GaussianMeshTexture]
    public let vertexSway: GaussianMeshVertexSway?
    /// Axis-aligned bounds computed from vertex positions (metres, asset space).
    public let bounds: GaussianMeshBounds

    public var hasVertexColors: Bool {
        vertices.contains { $0.color != nil }
    }

    public var versionDescription: String {
        "GMSL v\(version)"
    }

    // MARK: Loading

    /// Decodes and validates a GMSL binary payload.
    public static func load(data: Data) throws -> GaussianMeshLayer {
        do {
            let decoded = try MeshLayerBinary.decode(data)
            return GaussianMeshLayer(decoded: decoded)
        } catch let error as MeshLayerBinaryError {
            throw GaussianMeshLayerError(error)
        }
    }

    /// Reads, decodes and validates a `.gmsl` file.
    ///
    /// When `textureBaseURL` is provided every referenced texture path is
    /// resolved relative to it and must exist as a regular file; otherwise
    /// only structural references inside the binary are validated.
    public static func load(
        from url: URL,
        textureBaseURL: URL? = nil
    ) throws -> GaussianMeshLayer {
        let data: Data
        do {
            data = try Data(contentsOf: url)
        } catch {
            throw GaussianMeshLayerError.fileReadFailed(
                "\(url.lastPathComponent): \(error.localizedDescription)"
            )
        }
        let layer = try load(data: data)
        if let textureBaseURL {
            try layer.validateTexturesExist(relativeTo: textureBaseURL)
        }
        return layer
    }

    /// Verifies that every referenced texture exists as a regular file under
    /// `baseURL`. Paths were already checked to be relative and traversal-free.
    public func validateTexturesExist(relativeTo baseURL: URL) throws {
        let manager = FileManager.default
        for texture in textures {
            let resolved = texture.path
                .split(separator: "/")
                .reduce(baseURL) { url, component in
                    url.appendingPathComponent(String(component))
                }
            var isDirectory: ObjCBool = false
            let exists = manager.fileExists(
                atPath: resolved.path,
                isDirectory: &isDirectory
            )
            guard exists, !isDirectory.boolValue else {
                throw GaussianMeshLayerError.missingTexture(texture.path)
            }
        }
    }

    /// Resolves a texture reference to a file URL under `baseURL`.
    public func textureURL(for index: Int, relativeTo baseURL: URL) -> URL? {
        guard textures.indices.contains(index) else { return nil }
        return textures[index].path
            .split(separator: "/")
            .reduce(baseURL) { url, component in
                url.appendingPathComponent(String(component))
            }
    }

    private init(decoded: MeshLayerBinaryData) {
        self.version = GaussianMeshLayer.formatVersion
        self.vertices = decoded.vertices.map {
            GaussianMeshVertex(position: $0.position, uv: $0.uv, color: $0.color)
        }
        self.indices = decoded.indices
        self.submeshes = decoded.submeshes.map {
            GaussianMeshSubmesh(
                indexOffset: $0.indexOffset,
                indexCount: $0.indexCount,
                materialIndex: $0.materialIndex
            )
        }
        self.materials = decoded.materials.map { material in
            GaussianMeshMaterial(
                flags: GaussianMeshMaterialFlags(rawValue: material.flags),
                color: material.color,
                textureIndex: material.textureIndex >= 0 ? Int(material.textureIndex) : nil,
                uvScrollVelocity: material.scrollVelocity
            )
        }
        self.textures = decoded.textures.map { texture in
            GaussianMeshTexture(
                path: texture.path,
                wrapU: GaussianMeshTextureWrap(rawValue: texture.wrapU) ?? .clampToEdge,
                wrapV: GaussianMeshTextureWrap(rawValue: texture.wrapV) ?? .clampToEdge
            )
        }
        self.vertexSway = decoded.sway.map {
            GaussianMeshVertexSway(
                amplitude: $0.amplitude,
                frequency: $0.frequency,
                speed: $0.speed,
                phase: $0.phase
            )
        }
        self.bounds = GaussianMeshBounds(
            min: decoded.boundsMin,
            max: decoded.boundsMax
        )
    }
}
