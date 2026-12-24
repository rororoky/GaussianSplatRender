/*
 Public app-supplied mesh material programs.

 A program pairs an app-owned Metal library with a shader function pair, a
 vertex layout, an optional material-uniform payload encoder and an optional
 GMSL v1 material payload validator. The package owns stage order, submesh
 draws, stereo amplification, residency, standard eye uniforms, the ordered
 texture/sampler bindings declared by the material, blend/cull/depth state and
 per-draw material bytes; the program owns only its shading and bindings.
*/

import Foundation
import Metal
import simd

/// Vertex buffer layout consumed by an app-supplied material program.
public enum GaussianSplatMeshMaterialVertexLayout: Sendable, Equatable {
    /// Standard GMSL v1 vertices: the package expands the canonical 40-byte
    /// record (position, normal, uv, color, style) to the 80-byte GPU styled
    /// vertex layout.
    case standard
    /// Opaque app-defined raw vertices. The layer must declare the same
    /// `.custom(stride:)` vertex layout; the package uploads the bytes
    /// verbatim and the shader owns the struct definition.
    case custom(stride: Int)
}

/// Per-eye standard uniform values available to a material program.
public struct GaussianSplatMeshMaterialProgramEyeUniforms: Sendable, Equatable {
    public let viewProjectionModel: simd_float4x4
    public let worldModel: simd_float4x4
    public let cameraWorld: SIMD4<Float>
    public let lightDirection: SIMD4<Float>
    public let time: Float

    public init(
        viewProjectionModel: simd_float4x4,
        worldModel: simd_float4x4,
        cameraWorld: SIMD4<Float>,
        lightDirection: SIMD4<Float>,
        time: Float
    ) {
        self.viewProjectionModel = viewProjectionModel
        self.worldModel = worldModel
        self.cameraWorld = cameraWorld
        self.lightDirection = lightDirection
        self.time = time
    }
}

/// Per-draw values passed to an app-supplied material program.
public struct GaussianSplatMeshMaterialProgramFrame: Sendable, Equatable {
    /// Gated Mesh animation time in seconds.
    public let time: Float
    /// Emissive pulse amplitude (`0...1`) and phase angle, precomputed by the renderer.
    public let pulseAmplitude: Float
    public let pulseAngle: Float
    /// First eye's standard values.
    public let eye0: GaussianSplatMeshMaterialProgramEyeUniforms
    /// Second eye's standard values; equals `eye0` in dedicated single-eye passes.
    public let eye1: GaussianSplatMeshMaterialProgramEyeUniforms

    public init(
        time: Float,
        pulseAmplitude: Float,
        pulseAngle: Float,
        eye0: GaussianSplatMeshMaterialProgramEyeUniforms,
        eye1: GaussianSplatMeshMaterialProgramEyeUniforms
    ) {
        self.time = time
        self.pulseAmplitude = pulseAmplitude
        self.pulseAngle = pulseAngle
        self.eye0 = eye0
        self.eye1 = eye1
    }
}

/// Session/device values handed to a material program once per render session.
public struct GaussianSplatMeshMaterialProgramEnvironment: @unchecked Sendable {
    public let device: MTLDevice
    /// The app-supplied library registered with this program.
    public let library: MTLLibrary
    public let colorFormat: MTLPixelFormat
    public let depthFormat: MTLPixelFormat
    public let stencilFormat: MTLPixelFormat
    public let sampleCount: Int
    public let maxVertexAmplificationCount: Int

    public init(
        device: MTLDevice,
        library: MTLLibrary,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        stencilFormat: MTLPixelFormat,
        sampleCount: Int,
        maxVertexAmplificationCount: Int
    ) {
        self.device = device
        self.library = library
        self.colorFormat = colorFormat
        self.depthFormat = depthFormat
        self.stencilFormat = stencilFormat
        self.sampleCount = sampleCount
        self.maxVertexAmplificationCount = maxVertexAmplificationCount
    }
}

/// App-supplied material program implementation.
///
/// Lifecycle (all callbacks run on the renderer thread):
/// `prepare` once per render session, `validate` during layer setup,
/// `encodeMaterialUniform` + `encodeAdditionalBindings` per submesh draw,
/// `teardown` when the renderer session ends.
///
/// The package binds the standard eye uniform buffer at vertex buffer index 1
/// according to `vertexLayout` before calling `encodeMaterialUniform`
/// (standard: 176-byte `MeshStylizedUniformsArray` per eye). It binds every
/// material texture binding in `material.textureIndices` to fragment texture
/// and sampler slots starting at 0 (empty bindings fall back to a white
/// texture at slot 0), zeroes and writes the material buffer at vertex buffer
/// 2 and fragment buffer 0, then calls `encodeAdditionalBindings`.
public protocol GaussianSplatMeshMaterialProgram: AnyObject {
    /// Stable program identifier matching GMSL v1 material `programID`.
    var identifier: String { get }
    var vertexLayout: GaussianSplatMeshMaterialVertexLayout { get }
    var vertexFunctionName: String { get }
    var fragmentFunctionName: String { get }
    /// Size in bytes of the material uniform block bound at vertex buffer 2
    /// and fragment buffer 0; `0` skips material-uniform binding. Maximum 4096.
    var materialUniformStride: Int { get }

    func prepare(environment: GaussianSplatMeshMaterialProgramEnvironment) throws

    /// Validates the material payload and partner fields before GPU setup.
    /// Throw to reject the layer with a logged setup error.
    func validate(payload: Data, material: GaussianSplatMeshMaterial) throws

    /// Writes this draw's material uniform bytes into the zeroed buffer.
    func encodeMaterialUniform(
        payload: Data,
        material: GaussianSplatMeshMaterial,
        frame: GaussianSplatMeshMaterialProgramFrame,
        into buffer: UnsafeMutableRawBufferPointer
    )

    /// Binds any program-specific textures, samplers or buffers after the
    /// standard bindings above. Material texture bindings occupy fragment
    /// slots 0..<textureIndices.count.
    func encodeAdditionalBindings(
        payload: Data,
        material: GaussianSplatMeshMaterial,
        frame: GaussianSplatMeshMaterialProgramFrame,
        encoder: MTLRenderCommandEncoder
    )

    func teardown()
}

public extension GaussianSplatMeshMaterialProgram {
    var materialUniformStride: Int { 0 }
    func prepare(environment: GaussianSplatMeshMaterialProgramEnvironment) throws {}
    func validate(payload: Data, material: GaussianSplatMeshMaterial) throws {}
    func encodeMaterialUniform(
        payload: Data,
        material: GaussianSplatMeshMaterial,
        frame: GaussianSplatMeshMaterialProgramFrame,
        into buffer: UnsafeMutableRawBufferPointer
    ) {}
    func encodeAdditionalBindings(
        payload: Data,
        material: GaussianSplatMeshMaterial,
        frame: GaussianSplatMeshMaterialProgramFrame,
        encoder: MTLRenderCommandEncoder
    ) {}
    func teardown() {}
}

public enum GaussianSplatMeshMaterialProgramError: Error, LocalizedError, Equatable, Sendable {
    case emptyIdentifier(index: Int)
    case invalidIdentifier(String)
    case duplicateIdentifier(String)
    case emptyFunctionName(identifier: String, role: String)
    case invalidMaterialUniformStride(identifier: String, bytes: Int)

    public var errorDescription: String? {
        switch self {
        case .emptyIdentifier(let index):
            "Mesh material program at index \(index) has an empty identifier"
        case .invalidIdentifier(let identifier):
            "Mesh material program identifier '\(identifier)' must match [A-Za-z0-9._:-]+ and be at most \(GaussianSplatMeshMaterialProgramRegistration.maximumIdentifierUTF8Bytes) UTF-8 bytes"
        case .duplicateIdentifier(let identifier):
            "Mesh material program identifier '\(identifier)' is registered more than once"
        case .emptyFunctionName(let identifier, let role):
            "Mesh material program '\(identifier)' has an empty \(role) function name"
        case .invalidMaterialUniformStride(let identifier, let bytes):
            "Mesh material program '\(identifier)' material uniform stride \(bytes) must be within 0...\(GaussianSplatMeshMaterialProgramRegistration.maximumMaterialUniformBytes)"
        }
    }
}

/// Binds one app-supplied material program to the Metal library containing its
/// vertex and fragment functions. Snapshotted when the renderer session starts.
public struct GaussianSplatMeshMaterialProgramRegistration: @unchecked Sendable {
    public static let maximumIdentifierUTF8Bytes = 256
    public static let maximumMaterialUniformBytes = 4096

    public let program: any GaussianSplatMeshMaterialProgram
    public let library: MTLLibrary

    public init(
        program: any GaussianSplatMeshMaterialProgram,
        library: MTLLibrary
    ) {
        self.program = program
        self.library = library
    }

    /// Validates identifiers, function names and uniform strides for a
    /// registration list. Duplicate identifiers are rejected.
    static func validate(
        _ registrations: [GaussianSplatMeshMaterialProgramRegistration]
    ) throws {
        var seen: Set<String> = []
        for (index, registration) in registrations.enumerated() {
            let program = registration.program
            let identifier = program.identifier
            guard !identifier.isEmpty else {
                throw GaussianSplatMeshMaterialProgramError.emptyIdentifier(index: index)
            }
            guard isValidIdentifier(identifier) else {
                throw GaussianSplatMeshMaterialProgramError.invalidIdentifier(identifier)
            }
            guard !seen.contains(identifier) else {
                throw GaussianSplatMeshMaterialProgramError.duplicateIdentifier(identifier)
            }
            guard !program.vertexFunctionName
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .isEmpty else {
                throw GaussianSplatMeshMaterialProgramError.emptyFunctionName(
                    identifier: identifier,
                    role: "vertex"
                )
            }
            guard !program.fragmentFunctionName
                .trimmingCharacters(in: .whitespacesAndNewlines)
                .isEmpty else {
                throw GaussianSplatMeshMaterialProgramError.emptyFunctionName(
                    identifier: identifier,
                    role: "fragment"
                )
            }
            let stride = program.materialUniformStride
            guard stride >= 0,
                  stride <= Self.maximumMaterialUniformBytes else {
                throw GaussianSplatMeshMaterialProgramError.invalidMaterialUniformStride(
                    identifier: identifier,
                    bytes: stride
                )
            }
            seen.insert(identifier)
        }
    }

    private static func isValidIdentifier(_ identifier: String) -> Bool {
        guard identifier.utf8.count <= maximumIdentifierUTF8Bytes else {
            return false
        }
        for scalar in identifier.unicodeScalars {
            let value = scalar.value
            let isAlphaNumeric = (48...57).contains(value)
                || (65...90).contains(value)
                || (97...122).contains(value)
            let isPunctuation = value == 46 // .
                || value == 95 // _
                || value == 58 // :
                || value == 45 // -
            guard isAlphaNumeric || isPunctuation else {
                return false
            }
        }
        return !identifier.isEmpty
    }
}
