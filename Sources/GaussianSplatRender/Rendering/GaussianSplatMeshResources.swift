/*
 GPU resources and shader-layout contract for generic Mesh environment layers.

 Each registered `GaussianSplatMeshLayerRegistration` is decoded CPU-side
 (`GaussianSplatMeshLayer`), converted once into a GPU vertex/index pair, its
 material textures/samplers and blend-mode pipelines, and drawn in fixed stage
 order without depth interleaving. Setup failures are logged once through the
 injected logger, reported through the renderer error callback, and the
 affected layer is omitted; the renderer keeps running.
*/

import Foundation
import GaussianSplatCore
import Metal
import MetalKit
import simd

// MARK: - GPU layout contract (keep in sync with GaussianSplatShaders.metal)

struct GaussianMeshGPUVertex {
    var position: SIMD3<Float>
    var uv: SIMD2<Float>
    var color: SIMD4<Float>
}

struct GaussianMeshUniforms {
    var viewProjectionModel: simd_float4x4
    /// x: frame time in seconds.
    var timeParams: SIMD4<Float>
    /// x: amplitude (m), y: frequency (rad/m), z: speed (rad/s), w: phase.
    var sway: SIMD4<Float>
}

struct GaussianMeshUniformsArray {
    var eye0: GaussianMeshUniforms
    var eye1: GaussianMeshUniforms
}

struct GaussianMeshMaterialUniforms {
    /// Linear RGBA material multiplier.
    var color: SIMD4<Float>
    /// xy: computed UV scroll offset; z: 1 when output is premultiplied
    /// (alpha/additive blend), 0 for opaque; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: emissive pulse amplitude (0...1); y: phase angle
    /// `2π * frequencyHz * t + phase`; z: 1 for `.emissive` materials, else 0;
    /// w: unused.
    var emissivePulse: SIMD4<Float>
}

// MARK: GMSL v2/v3 stylized Mesh GPU layouts (keep in sync with Metal)

struct GaussianMeshStylizedGPUVertex {
    var position: SIMD3<Float>
    var normal: SIMD3<Float>
    var uv: SIMD2<Float>
    var color: SIMD4<Float>
    var style: SIMD4<Float>
}

struct GaussianMeshStylizedUniforms {
    var viewProjectionModel: simd_float4x4
    var worldModel: simd_float4x4
    var cameraWorld: SIMD4<Float>
    /// xyz: scene/world-space key-light direction toward the light, w: 0.
    var lightDirection: SIMD4<Float>
    /// x: gated frame time in seconds.
    var timeParams: SIMD4<Float>
}

struct GaussianMeshStylizedUniformsArray {
    var eye0: GaussianMeshStylizedUniforms
    var eye1: GaussianMeshStylizedUniforms
}

struct GaussianMeshStyleMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
    /// x: cel enabled; y: rim enabled; z: alpha-test enabled; w: wind enabled.
    var flags: SIMD4<Float>
    /// x: cel threshold low; y: cel threshold high; z: alpha cutoff; w: unused.
    var celParams: SIMD4<Float>
    var celShadow: SIMD4<Float>
    var celMid: SIMD4<Float>
    var celLit: SIMD4<Float>
    var rimColor: SIMD4<Float>
    /// x: rim strength; y: rim power; z/w unused.
    var rimParams: SIMD4<Float>
    /// x amplitude; y frequency rad/m; z speed rad/s; w phase rad.
    var windParams: SIMD4<Float>
}

// MARK: GMSL v3 water / lawn / grass Mesh GPU layouts
// Keep in sync with MeshWaterMaterialUniforms / MeshLawnMaterialUniforms /
// MeshGrassGroundMaterialUniforms / MeshGrassBladesMaterialUniforms in
// GaussianSplatShaders.metal.

/// Keep in sync with `MeshWaterMaterialUniforms` in GaussianSplatShaders.metal.
struct GaussianMeshWaterMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
    /// x K; y curv; z speed; w originX.
    var params0: SIMD4<Float>
    /// x originZ; y shoreFoam low; z shoreFoam high; w shoreFoamNoiseOffset.
    var params1: SIMD4<Float>
    /// x crestFoam low; y crestFoam high; z foamMix; w goldNoise low.
    var params2: SIMD4<Float>
    /// x goldNoise high; y goldWave low; z goldWave high; w lakebedRange low.
    var params3: SIMD4<Float>
    /// x lakebedRange high; y lakebedStrength; z crestAdd; w alphaCutoff.
    var params4: SIMD4<Float>
    /// x waveNoiseScale; y lakebedNoiseScale; z goldNoiseScale; w reserved 0.
    var params5: SIMD4<Float>
    var l1Color0: SIMD4<Float>
    var l1Color1: SIMD4<Float>
    var l1Color2: SIMD4<Float>
    var l1Color3: SIMD4<Float>
    var l1Color4: SIMD4<Float>
    var lakebedColor0: SIMD4<Float>
    var lakebedColor1: SIMD4<Float>
    var crestColor0: SIMD4<Float>
    var crestColor1: SIMD4<Float>
    var crestColor2: SIMD4<Float>
    var crestColor3: SIMD4<Float>
    var crestColor4: SIMD4<Float>
    var goldColor: SIMD4<Float>
    var foamColor: SIMD4<Float>
}

/// Keep in sync with `MeshLawnMaterialUniforms` in GaussianSplatShaders.metal.
struct GaussianMeshLawnMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
    /// x shellCount; y shellHeight; z alphaCutoff; w topDensity.
    var shellParams: SIMD4<Float>
    var rootColor: SIMD4<Float>
    var tipColor: SIMD4<Float>
    /// xy tileScale; z windHeightWeight; w unused.
    var tileScale: SIMD4<Float>
    /// x amplitude; y frequency rad/m; z speed rad/s; w phase rad.
    var windParams: SIMD4<Float>
}

/// Keep in sync with `MeshGrassGroundMaterialUniforms` in GaussianSplatShaders.metal.
struct GaussianMeshGrassGroundMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
    /// Wind-band tint end color (linear RGBA; alpha unused = 1).
    var bandColor: SIMD4<Float>
}

/// Keep in sync with `MeshGrassBladesMaterialUniforms` in GaussianSplatShaders.metal.
struct GaussianMeshGrassBladesMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
}

/// GMSL v3 `water_surface` material uniform (960 bytes).
///
/// Keep in sync with `MeshWaterSurfaceMaterialUniforms` in
/// GaussianSplatShaders.metal. Layout: 3 base fields, then each of the 5
/// geometry Gerstner waves as two float4 (`k, dirX, dirZ, omega` and
/// `amplitude, phase0, 0, 0`), each of the 6 ripple waves as two float4
/// (`k, dirX, dirZ, omega` and `amplitude, phase0, phaseNoiseWeight,
/// lineWeight`), the 64 block scalars packed in order into `scalars0..15`,
/// and the 19 palette colors as float4 with alpha 1.
struct GaussianMeshWaterSurfaceMaterialUniforms {
    var color: SIMD4<Float>
    /// xy: scroll offset; z: 1 when output is premultiplied; w: unused.
    var uvScroll: SIMD4<Float>
    /// x: pulse amplitude; y: pulse phase angle; z: 1 for emissive; w: unused.
    var emissivePulse: SIMD4<Float>
    // 5 geometry waves: k, dirX, dirZ, omega + amplitude, phase0, 0, 0.
    var geoWave0: SIMD4<Float>
    var geoWave0Amp: SIMD4<Float>
    var geoWave1: SIMD4<Float>
    var geoWave1Amp: SIMD4<Float>
    var geoWave2: SIMD4<Float>
    var geoWave2Amp: SIMD4<Float>
    var geoWave3: SIMD4<Float>
    var geoWave3Amp: SIMD4<Float>
    var geoWave4: SIMD4<Float>
    var geoWave4Amp: SIMD4<Float>
    // 6 ripple waves: k, dirX, dirZ, omega + amplitude, phase0,
    // phaseNoiseWeight, lineWeight.
    var rippleWave0: SIMD4<Float>
    var rippleWave0Amp: SIMD4<Float>
    var rippleWave1: SIMD4<Float>
    var rippleWave1Amp: SIMD4<Float>
    var rippleWave2: SIMD4<Float>
    var rippleWave2Amp: SIMD4<Float>
    var rippleWave3: SIMD4<Float>
    var rippleWave3Amp: SIMD4<Float>
    var rippleWave4: SIMD4<Float>
    var rippleWave4Amp: SIMD4<Float>
    var rippleWave5: SIMD4<Float>
    var rippleWave5Amp: SIMD4<Float>
    /// 64 block scalars in the documented order, four per group.
    var scalars0: SIMD4<Float>
    var scalars1: SIMD4<Float>
    var scalars2: SIMD4<Float>
    var scalars3: SIMD4<Float>
    var scalars4: SIMD4<Float>
    var scalars5: SIMD4<Float>
    var scalars6: SIMD4<Float>
    var scalars7: SIMD4<Float>
    var scalars8: SIMD4<Float>
    var scalars9: SIMD4<Float>
    var scalars10: SIMD4<Float>
    var scalars11: SIMD4<Float>
    var scalars12: SIMD4<Float>
    var scalars13: SIMD4<Float>
    var scalars14: SIMD4<Float>
    var scalars15: SIMD4<Float>
    // 19 palette colors, alpha written 1.
    var l1Color0: SIMD4<Float>
    var l1Color1: SIMD4<Float>
    var l1Color2: SIMD4<Float>
    var l1Color3: SIMD4<Float>
    var l1Color4: SIMD4<Float>
    var lakebedColor0: SIMD4<Float>
    var lakebedColor1: SIMD4<Float>
    var crestColor0: SIMD4<Float>
    var crestColor1: SIMD4<Float>
    var crestColor2: SIMD4<Float>
    var crestColor3: SIMD4<Float>
    var crestColor4: SIMD4<Float>
    var glintColor: SIMD4<Float>
    var foamColor: SIMD4<Float>
    var crestGlowColor: SIMD4<Float>
    var softLineColor: SIMD4<Float>
    var sharpLineColor: SIMD4<Float>
    var causticLineColor: SIMD4<Float>
    var fresnelSkyColor: SIMD4<Float>
}

enum GaussianMeshGPUFormat {
    static let vertexStride = 48
    static let uniformsStride = 96
    static let uniformsArrayStride = 192
    static let materialUniformsStride = 48
    static let stylizedVertexStride = 80
    static let stylizedUniformsStride = 176
    static let stylizedUniformsArrayStride = 352
    static let styleMaterialUniformsStride = 176
    static let waterMaterialUniformsStride = 368
    static let waterSurfaceMaterialUniformsStride = 960
    static let lawnMaterialUniformsStride = 128
    static let grassGroundMaterialUniformsStride = 64
    static let grassBladesMaterialUniformsStride = 48

    static func validateLayout() throws {
        guard MemoryLayout<GaussianMeshGPUVertex>.stride == vertexStride,
              MemoryLayout<GaussianMeshUniforms>.stride == uniformsStride,
              MemoryLayout<GaussianMeshUniformsArray>.stride == uniformsArrayStride,
              MemoryLayout<GaussianMeshMaterialUniforms>.stride == materialUniformsStride else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "mesh GPU struct layout mismatch: vertex=\(MemoryLayout<GaussianMeshGPUVertex>.stride) uniforms=\(MemoryLayout<GaussianMeshUniforms>.stride) array=\(MemoryLayout<GaussianMeshUniformsArray>.stride) material=\(MemoryLayout<GaussianMeshMaterialUniforms>.stride)"
            )
        }
        guard MemoryLayout<GaussianMeshStylizedGPUVertex>.stride == stylizedVertexStride,
              MemoryLayout<GaussianMeshStylizedUniforms>.stride == stylizedUniformsStride,
              MemoryLayout<GaussianMeshStylizedUniformsArray>.stride == stylizedUniformsArrayStride,
              MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride == styleMaterialUniformsStride,
              MemoryLayout<GaussianMeshWaterMaterialUniforms>.stride == waterMaterialUniformsStride,
              MemoryLayout<GaussianMeshWaterSurfaceMaterialUniforms>.stride == waterSurfaceMaterialUniformsStride,
              MemoryLayout<GaussianMeshLawnMaterialUniforms>.stride == lawnMaterialUniformsStride,
              MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.stride == grassGroundMaterialUniformsStride,
              MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.stride == grassBladesMaterialUniformsStride else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "stylized mesh GPU struct layout mismatch: vertex=\(MemoryLayout<GaussianMeshStylizedGPUVertex>.stride) uniforms=\(MemoryLayout<GaussianMeshStylizedUniforms>.stride) array=\(MemoryLayout<GaussianMeshStylizedUniformsArray>.stride) styleMaterial=\(MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride) waterMaterial=\(MemoryLayout<GaussianMeshWaterMaterialUniforms>.stride) waterSurfaceMaterial=\(MemoryLayout<GaussianMeshWaterSurfaceMaterialUniforms>.stride) lawnMaterial=\(MemoryLayout<GaussianMeshLawnMaterialUniforms>.stride) grassGroundMaterial=\(MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.stride) grassBladesMaterial=\(MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.stride)"
            )
        }
        let waterFields: [(String, KeyPath<GaussianMeshWaterMaterialUniforms, SIMD4<Float>>, Int)] = [
            ("color", \.color, 0),
            ("uvScroll", \.uvScroll, 16),
            ("emissivePulse", \.emissivePulse, 32),
            ("params0", \.params0, 48),
            ("params1", \.params1, 64),
            ("params2", \.params2, 80),
            ("params3", \.params3, 96),
            ("params4", \.params4, 112),
            ("params5", \.params5, 128),
            ("l1Color0", \.l1Color0, 144),
            ("l1Color1", \.l1Color1, 160),
            ("l1Color2", \.l1Color2, 176),
            ("l1Color3", \.l1Color3, 192),
            ("l1Color4", \.l1Color4, 208),
            ("lakebedColor0", \.lakebedColor0, 224),
            ("lakebedColor1", \.lakebedColor1, 240),
            ("crestColor0", \.crestColor0, 256),
            ("crestColor1", \.crestColor1, 272),
            ("crestColor2", \.crestColor2, 288),
            ("crestColor3", \.crestColor3, 304),
            ("crestColor4", \.crestColor4, 320),
            ("goldColor", \.goldColor, 336),
            ("foamColor", \.foamColor, 352),
        ]
        for (name, keyPath, expected) in waterFields {
            guard MemoryLayout<GaussianMeshWaterMaterialUniforms>.offset(of: keyPath) == expected else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "water mesh material uniform field offset mismatch: \(name)"
                )
            }
        }
        let waterSurfaceFields: [(String, KeyPath<GaussianMeshWaterSurfaceMaterialUniforms, SIMD4<Float>>, Int)] = [
            ("color", \.color, 0),
            ("uvScroll", \.uvScroll, 16),
            ("emissivePulse", \.emissivePulse, 32),
            ("geoWave0", \.geoWave0, 48),
            ("geoWave0Amp", \.geoWave0Amp, 64),
            ("geoWave1", \.geoWave1, 80),
            ("geoWave1Amp", \.geoWave1Amp, 96),
            ("geoWave2", \.geoWave2, 112),
            ("geoWave2Amp", \.geoWave2Amp, 128),
            ("geoWave3", \.geoWave3, 144),
            ("geoWave3Amp", \.geoWave3Amp, 160),
            ("geoWave4", \.geoWave4, 176),
            ("geoWave4Amp", \.geoWave4Amp, 192),
            ("rippleWave0", \.rippleWave0, 208),
            ("rippleWave0Amp", \.rippleWave0Amp, 224),
            ("rippleWave1", \.rippleWave1, 240),
            ("rippleWave1Amp", \.rippleWave1Amp, 256),
            ("rippleWave2", \.rippleWave2, 272),
            ("rippleWave2Amp", \.rippleWave2Amp, 288),
            ("rippleWave3", \.rippleWave3, 304),
            ("rippleWave3Amp", \.rippleWave3Amp, 320),
            ("rippleWave4", \.rippleWave4, 336),
            ("rippleWave4Amp", \.rippleWave4Amp, 352),
            ("rippleWave5", \.rippleWave5, 368),
            ("rippleWave5Amp", \.rippleWave5Amp, 384),
            ("scalars0", \.scalars0, 400),
            ("scalars1", \.scalars1, 416),
            ("scalars2", \.scalars2, 432),
            ("scalars3", \.scalars3, 448),
            ("scalars4", \.scalars4, 464),
            ("scalars5", \.scalars5, 480),
            ("scalars6", \.scalars6, 496),
            ("scalars7", \.scalars7, 512),
            ("scalars8", \.scalars8, 528),
            ("scalars9", \.scalars9, 544),
            ("scalars10", \.scalars10, 560),
            ("scalars11", \.scalars11, 576),
            ("scalars12", \.scalars12, 592),
            ("scalars13", \.scalars13, 608),
            ("scalars14", \.scalars14, 624),
            ("scalars15", \.scalars15, 640),
            ("l1Color0", \.l1Color0, 656),
            ("l1Color1", \.l1Color1, 672),
            ("l1Color2", \.l1Color2, 688),
            ("l1Color3", \.l1Color3, 704),
            ("l1Color4", \.l1Color4, 720),
            ("lakebedColor0", \.lakebedColor0, 736),
            ("lakebedColor1", \.lakebedColor1, 752),
            ("crestColor0", \.crestColor0, 768),
            ("crestColor1", \.crestColor1, 784),
            ("crestColor2", \.crestColor2, 800),
            ("crestColor3", \.crestColor3, 816),
            ("crestColor4", \.crestColor4, 832),
            ("glintColor", \.glintColor, 848),
            ("foamColor", \.foamColor, 864),
            ("crestGlowColor", \.crestGlowColor, 880),
            ("softLineColor", \.softLineColor, 896),
            ("sharpLineColor", \.sharpLineColor, 912),
            ("causticLineColor", \.causticLineColor, 928),
            ("fresnelSkyColor", \.fresnelSkyColor, 944),
        ]
        for (name, keyPath, expected) in waterSurfaceFields {
            guard MemoryLayout<GaussianMeshWaterSurfaceMaterialUniforms>.offset(of: keyPath) == expected else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "water_surface mesh material uniform field offset mismatch: \(name)"
                )
            }
        }
        let lawnFields: [(String, KeyPath<GaussianMeshLawnMaterialUniforms, SIMD4<Float>>, Int)] = [
            ("color", \.color, 0),
            ("uvScroll", \.uvScroll, 16),
            ("emissivePulse", \.emissivePulse, 32),
            ("shellParams", \.shellParams, 48),
            ("rootColor", \.rootColor, 64),
            ("tipColor", \.tipColor, 80),
            ("tileScale", \.tileScale, 96),
            ("windParams", \.windParams, 112),
        ]
        for (name, keyPath, expected) in lawnFields {
            guard MemoryLayout<GaussianMeshLawnMaterialUniforms>.offset(of: keyPath) == expected else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "lawn mesh material uniform field offset mismatch: \(name)"
                )
            }
        }
        let grassGroundFields: [(String, KeyPath<GaussianMeshGrassGroundMaterialUniforms, SIMD4<Float>>, Int)] = [
            ("color", \.color, 0),
            ("uvScroll", \.uvScroll, 16),
            ("emissivePulse", \.emissivePulse, 32),
            ("bandColor", \.bandColor, 48),
        ]
        for (name, keyPath, expected) in grassGroundFields {
            guard MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.offset(of: keyPath) == expected else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "grass_ground mesh material uniform field offset mismatch: \(name)"
                )
            }
        }
        let grassBladesFields: [(String, KeyPath<GaussianMeshGrassBladesMaterialUniforms, SIMD4<Float>>, Int)] = [
            ("color", \.color, 0),
            ("uvScroll", \.uvScroll, 16),
            ("emissivePulse", \.emissivePulse, 32),
        ]
        for (name, keyPath, expected) in grassBladesFields {
            guard MemoryLayout<GaussianMeshGrassBladesMaterialUniforms>.offset(of: keyPath) == expected else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "grass_blades mesh material uniform field offset mismatch: \(name)"
                )
            }
        }
    }
}

/// Per-material shader pipeline family for a Mesh layer submesh.
///
/// GMSL v1 materials render through the legacy unlit pipeline, GMSL v2
/// materials through the stylized pipeline, and GMSL v3 materials dispatch
/// explicitly on their per-material kind. Mixed v3 layers therefore select a
/// pipeline, vertex buffer layout and uniform layout per submesh material.
enum GaussianMeshShaderFamily: Equatable {
    case unlit
    case stylized
    case water
    case waterSurface
    case lawn
    case grassGround
    case grassBlades

    static func resolve(
        layerVersion: UInt16,
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws -> GaussianMeshShaderFamily {
        switch layerVersion {
        case 1:
            return .unlit
        case 2:
            guard material.style != nil,
                  material.water == nil,
                  material.lawn == nil,
                  material.grassGround == nil,
                  material.waterSurface == nil else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "material \(materialIndex) in GMSL v2 layer is missing its stylized style record"
                )
            }
            return .stylized
        case 3:
            guard let kind = material.kind else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "material \(materialIndex) in GMSL v3 layer has no explicit kind"
                )
            }
            switch kind {
            case .unlit:
                guard material.style == nil,
                      material.water == nil,
                      material.lawn == nil,
                      material.grassGround == nil,
                      material.waterSurface == nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind unlit must not carry style/water/lawn/grass parameters"
                    )
                }
                return .unlit
            case .stylized:
                guard material.style != nil,
                      material.water == nil,
                      material.lawn == nil,
                      material.grassGround == nil,
                      material.waterSurface == nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind stylized requires only style parameters"
                    )
                }
                return .stylized
            case .water:
                guard material.water != nil,
                      material.style == nil,
                      material.lawn == nil,
                      material.grassGround == nil,
                      material.waterSurface == nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind water requires only water parameters"
                    )
                }
                return .water
            case .waterSurface:
                guard material.waterSurface != nil,
                      material.style == nil,
                      material.water == nil,
                      material.lawn == nil,
                      material.grassGround == nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind water_surface requires only water_surface parameters"
                    )
                }
                guard material.textureIndex != nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind water_surface requires the noise texture"
                    )
                }
                return .waterSurface
            case .lawn:
                guard material.lawn != nil,
                      material.style == nil,
                      material.water == nil,
                      material.grassGround == nil,
                      material.waterSurface == nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind lawn requires only lawn parameters"
                    )
                }
                guard material.textureIndex != nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind lawn requires a texture"
                    )
                }
                return .lawn
            case .grassGround:
                guard material.grassGround != nil,
                      material.style == nil,
                      material.water == nil,
                      material.lawn == nil,
                      material.waterSurface == nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind grass_ground requires only grass_ground parameters"
                    )
                }
                guard material.textureIndex != nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind grass_ground requires a texture"
                    )
                }
                return .grassGround
            case .grassBlades:
                guard material.style == nil,
                      material.water == nil,
                      material.lawn == nil,
                      material.grassGround == nil,
                      material.waterSurface == nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind grass_blades requires no parameters"
                    )
                }
                guard material.textureIndex == nil else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(materialIndex) kind grass_blades must be untextured"
                    )
                }
                return .grassBlades
            }
        default:
            throw GaussianSplatRenderError.metalInitializationFailed(
                "unsupported GMSL layer version \(layerVersion)"
            )
        }
    }
}

// MARK: - GPU resources

private enum GaussianMeshBlendMode: Int, CaseIterable {
    case opaque = 0
    case alpha = 1
    case additive = 2
}

final class GaussianMeshSubmeshDraw {
    let indexOffset: Int
    let indexCount: Int
    let family: GaussianMeshShaderFamily
    let vertexBuffer: MTLBuffer
    let pipeline: MTLRenderPipelineState
    let texture: MTLTexture
    let sampler: MTLSamplerState
    let color: SIMD4<Float>
    let scrollVelocity: SIMD2<Float>
    let premultiplied: Bool
    let isEmissive: Bool
    let style: GaussianSplatMeshMaterialStyle?
    let water: GaussianSplatMeshWaterParameters?
    let waterSurface: GaussianSplatMeshWaterSurfaceParameters?
    let lawn: GaussianSplatMeshLawnParameters?
    let grassGround: GaussianSplatMeshGrassGroundParameters?

    init(
        indexOffset: Int,
        indexCount: Int,
        family: GaussianMeshShaderFamily,
        vertexBuffer: MTLBuffer,
        pipeline: MTLRenderPipelineState,
        texture: MTLTexture,
        sampler: MTLSamplerState,
        color: SIMD4<Float>,
        scrollVelocity: SIMD2<Float>,
        premultiplied: Bool,
        isEmissive: Bool,
        style: GaussianSplatMeshMaterialStyle? = nil,
        water: GaussianSplatMeshWaterParameters? = nil,
        waterSurface: GaussianSplatMeshWaterSurfaceParameters? = nil,
        lawn: GaussianSplatMeshLawnParameters? = nil,
        grassGround: GaussianSplatMeshGrassGroundParameters? = nil
    ) {
        self.indexOffset = indexOffset
        self.indexCount = indexCount
        self.family = family
        self.vertexBuffer = vertexBuffer
        self.pipeline = pipeline
        self.texture = texture
        self.sampler = sampler
        self.color = color
        self.scrollVelocity = scrollVelocity
        self.premultiplied = premultiplied
        self.isEmissive = isEmissive
        self.style = style
        self.water = water
        self.waterSurface = waterSurface
        self.lawn = lawn
        self.grassGround = grassGround
    }

    /// Shell-lawn submeshes draw `shellCount` instances; every other shader
    /// family draws a single instance.
    var instanceCount: Int {
        guard family == .lawn else { return 1 }
        return max(lawn?.shellCount ?? 1, 1)
    }
}

final class GaussianMeshLayerGPU {
    let name: String
    let stage: GaussianSplatMeshLayerStage
    let transform: simd_float4x4
    /// Vertex buffers backing the layer submeshes (legacy and/or styled
    /// layout; mixed v3 layers may own both).
    let vertexBuffers: [MTLBuffer]
    let indexBuffer: MTLBuffer
    let submeshes: [GaussianMeshSubmeshDraw]
    let sway: GaussianSplatMeshVertexSway?
    let emissivePulse: GaussianSplatMeshEmissivePulse?

    init(
        name: String,
        stage: GaussianSplatMeshLayerStage,
        transform: simd_float4x4,
        vertexBuffers: [MTLBuffer],
        indexBuffer: MTLBuffer,
        submeshes: [GaussianMeshSubmeshDraw],
        sway: GaussianSplatMeshVertexSway?,
        emissivePulse: GaussianSplatMeshEmissivePulse?
    ) {
        self.name = name
        self.stage = stage
        self.transform = transform
        self.vertexBuffers = vertexBuffers
        self.indexBuffer = indexBuffer
        self.submeshes = submeshes
        self.sway = sway
        self.emissivePulse = emissivePulse
    }
}

/// Session-scoped GPU state for all registered Mesh layers.
final class GaussianSplatMeshResources {
    /// Layers in fixed stage order (backgroundMesh then foregroundMesh).
    let layers: [GaussianMeshLayerGPU]
    let backgroundLayers: [GaussianMeshLayerGPU]
    let foregroundLayers: [GaussianMeshLayerGPU]
    /// Buffers, textures and pipeline states that must stay resident for
    /// layered/device rendering.
    let residencyAllocations: [any MTLAllocation]

    private init(
        layers: [GaussianMeshLayerGPU],
        residencyAllocations: [any MTLAllocation]
    ) {
        self.layers = layers
        self.backgroundLayers = layers.filter { $0.stage == .background }
        self.foregroundLayers = layers.filter { $0.stage == .foreground }
        self.residencyAllocations = residencyAllocations
    }

    /// Builds GPU resources for a validated composition. Returns nil when the
    /// composition has no layers or shared setup fails; failed individual
    /// layers are logged, reported through `onFailure`, and skipped.
    static func make(
        composition: GaussianSplatSceneComposition,
        environment: GaussianSplatResourceEnvironment,
        logger: SplatLogger,
        onFailure: (String) -> Void = { _ in }
    ) -> GaussianSplatMeshResources? {
        guard !composition.meshLayers.isEmpty else { return nil }
        let device = environment.device
        let colorFormat = environment.colorFormat
        let depthFormat = environment.depthFormat
        let stencilFormat = environment.stencilFormat
        let sampleCount = environment.sampleCount
        let maxVertexAmplificationCount = environment.maxVertexAmplificationCount
        var failures: [String] = []
        func report(_ message: String) {
            logger.error(message)
            failures.append(message)
        }
        defer {
            if !failures.isEmpty {
                onFailure(failures.joined(separator: "; "))
            }
        }

        do {
            try GaussianMeshGPUFormat.validateLayout()
        } catch {
            report("mesh GPU layout validation failed: \(error.localizedDescription)")
            return nil
        }

        let library: MTLLibrary
        do {
            library = try device.makeDefaultLibrary(bundle: Bundle.module)
        } catch {
            report("mesh shader library unavailable: \(error.localizedDescription)")
            return nil
        }
        guard let vertexFunction = library.makeFunction(name: "meshLayerVertex"),
              let fragmentFunction = library.makeFunction(name: "meshLayerFragment"),
              let stylizedVertexFunction = library.makeFunction(name: "meshLayerStylizedVertex"),
              let stylizedFragmentFunction = library.makeFunction(name: "meshLayerStylizedFragment"),
              let waterFragmentFunction = library.makeFunction(name: "meshLayerWaterFragment"),
              let waterVertexFunction = library.makeFunction(name: "meshLayerWaterVertex"),
              let waterSurfaceFragmentFunction = library.makeFunction(name: "meshLayerWaterSurfaceFragment"),
              let lawnVertexFunction = library.makeFunction(name: "meshLayerLawnVertex"),
              let lawnFragmentFunction = library.makeFunction(name: "meshLayerLawnFragment"),
              let grassGroundFragmentFunction = library.makeFunction(name: "meshLayerGrassGroundFragment"),
              let grassBladesVertexFunction = library.makeFunction(name: "meshLayerGrassBladesVertex"),
              let grassBladesFragmentFunction = library.makeFunction(name: "meshLayerGrassBladesFragment") else {
            report("mesh shader functions not found")
            return nil
        }

        let pipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let stylizedPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let waterPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let waterSurfacePipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let lawnPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let grassGroundPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        let grassBladesPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState]
        do {
            pipelines = try makePipelines(
                device: device,
                vertexFunction: vertexFunction,
                fragmentFunction: fragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            stylizedPipelines = try makePipelines(
                device: device,
                vertexFunction: stylizedVertexFunction,
                fragmentFunction: stylizedFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            waterPipelines = try makePipelines(
                device: device,
                vertexFunction: stylizedVertexFunction,
                fragmentFunction: waterFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            waterSurfacePipelines = try makePipelines(
                device: device,
                vertexFunction: waterVertexFunction,
                fragmentFunction: waterSurfaceFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            lawnPipelines = try makePipelines(
                device: device,
                vertexFunction: lawnVertexFunction,
                fragmentFunction: lawnFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            grassGroundPipelines = try makePipelines(
                device: device,
                vertexFunction: stylizedVertexFunction,
                fragmentFunction: grassGroundFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
            grassBladesPipelines = try makePipelines(
                device: device,
                vertexFunction: grassBladesVertexFunction,
                fragmentFunction: grassBladesFragmentFunction,
                colorFormat: colorFormat,
                depthFormat: depthFormat,
                stencilFormat: stencilFormat,
                sampleCount: sampleCount,
                maxVertexAmplificationCount: maxVertexAmplificationCount
            )
        } catch {
            report("mesh pipeline setup failed: \(error.localizedDescription)")
            return nil
        }

        guard let whiteTexture = makeWhiteTexture(device: device),
              let whiteSampler = makeSamplerState(device: device, wrapU: .clampToEdge, wrapV: .clampToEdge) else {
            report("mesh shared fallback texture/sampler setup failed")
            return nil
        }

        var allocations: [any MTLAllocation] = []
        allocations.append(contentsOf: pipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: stylizedPipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: waterPipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: waterSurfacePipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: lawnPipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: grassGroundPipelines.values.map { $0 as any MTLAllocation })
        allocations.append(contentsOf: grassBladesPipelines.values.map { $0 as any MTLAllocation })
        allocations.append(whiteTexture)

        let loader = MTKTextureLoader(device: device)
        var gpuLayers: [GaussianMeshLayerGPU] = []
        gpuLayers.reserveCapacity(composition.meshLayers.count)

        for registration in composition.meshLayers {
            do {
                let built = try makeLayer(
                    registration: registration,
                    device: device,
                    loader: loader,
                    pipelines: pipelines,
                    stylizedPipelines: stylizedPipelines,
                    waterPipelines: waterPipelines,
                    waterSurfacePipelines: waterSurfacePipelines,
                    lawnPipelines: lawnPipelines,
                    grassGroundPipelines: grassGroundPipelines,
                    grassBladesPipelines: grassBladesPipelines,
                    whiteTexture: whiteTexture,
                    whiteSampler: whiteSampler
                )
                gpuLayers.append(built.layer)
                allocations.append(contentsOf: built.layer.vertexBuffers.map { $0 as any MTLAllocation })
                allocations.append(built.layer.indexBuffer)
                allocations.append(contentsOf: built.textures as [any MTLAllocation])
                let hdr = built.layer.submeshes.contains {
                    max($0.color.x, max($0.color.y, $0.color.z)) > 1
                }
                logger.info(
                    "mesh layer ready name=\(registration.name) stage=\(registration.stage == .background ? "background" : "foreground") submeshes=\(built.layer.submeshes.count) textures=\(built.textures.count) hdr=\(hdr) sway=\(built.layer.sway != nil)"
                )
            } catch {
                report(
                    "mesh layer setup failed name=\(registration.name) stage=\(registration.stage == .background ? "background" : "foreground") error=\(error.localizedDescription)"
                )
            }
        }

        if gpuLayers.isEmpty {
            report("mesh setup produced no drawable layers (\(composition.meshLayers.count) registered)")
            return nil
        }

        let resources = GaussianSplatMeshResources(
            layers: gpuLayers,
            residencyAllocations: allocations
        )
        logger.info(
            "mesh setup complete layers=\(resources.layers.count)/\(composition.meshLayers.count) background=\(resources.backgroundLayers.count) foreground=\(resources.foregroundLayers.count)"
        )
        return resources
    }

    private static func makePipelines(
        device: MTLDevice,
        vertexFunction: MTLFunction,
        fragmentFunction: MTLFunction,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        stencilFormat: MTLPixelFormat,
        sampleCount: Int,
        maxVertexAmplificationCount: Int
    ) throws -> [GaussianMeshBlendMode: MTLRenderPipelineState] {
        var result: [GaussianMeshBlendMode: MTLRenderPipelineState] = [:]
        for mode in GaussianMeshBlendMode.allCases {
            let descriptor = MTLRenderPipelineDescriptor()
            descriptor.vertexFunction = vertexFunction
            descriptor.fragmentFunction = fragmentFunction
            descriptor.inputPrimitiveTopology = .triangle
            descriptor.colorAttachments[0].pixelFormat = colorFormat
            descriptor.depthAttachmentPixelFormat = depthFormat
            descriptor.stencilAttachmentPixelFormat = stencilFormat
            descriptor.rasterSampleCount = sampleCount
            descriptor.maxVertexAmplificationCount = max(1, maxVertexAmplificationCount)

            let attachment = descriptor.colorAttachments[0]!
            switch mode {
            case .opaque:
                attachment.isBlendingEnabled = false
            case .alpha:
                attachment.isBlendingEnabled = true
                attachment.rgbBlendOperation = .add
                attachment.alphaBlendOperation = .add
                attachment.sourceRGBBlendFactor = .one
                attachment.destinationRGBBlendFactor = .oneMinusSourceAlpha
                attachment.sourceAlphaBlendFactor = .one
                attachment.destinationAlphaBlendFactor = .oneMinusSourceAlpha
            case .additive:
                attachment.isBlendingEnabled = true
                attachment.rgbBlendOperation = .add
                attachment.alphaBlendOperation = .add
                attachment.sourceRGBBlendFactor = .one
                attachment.destinationRGBBlendFactor = .one
                // Additive light must not brighten the destination alpha.
                attachment.sourceAlphaBlendFactor = .zero
                attachment.destinationAlphaBlendFactor = .one
            }

            do {
                result[mode] = try device.makeRenderPipelineState(descriptor: descriptor)
            } catch {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "mesh pipeline mode=\(mode) failed: \(error.localizedDescription)"
                )
            }
        }
        return result
    }

    private static func makeVertexBuffer<Vertex>(
        _ vertices: [Vertex],
        device: MTLDevice
    ) throws -> MTLBuffer {
        guard !vertices.isEmpty,
              let buffer = device.makeBuffer(
                  bytes: vertices,
                  length: vertices.count * MemoryLayout<Vertex>.stride,
                  options: .storageModeShared
              ) else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "vertex buffer allocation failed"
            )
        }
        return buffer
    }

    private struct BuiltLayer {
        let layer: GaussianMeshLayerGPU
        let textures: [MTLTexture]
    }

    private static func makeLayer(
        registration: GaussianSplatMeshLayerRegistration,
        device: MTLDevice,
        loader: MTKTextureLoader,
        pipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        stylizedPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        waterPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        waterSurfacePipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        lawnPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        grassGroundPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        grassBladesPipelines: [GaussianMeshBlendMode: MTLRenderPipelineState],
        whiteTexture: MTLTexture,
        whiteSampler: MTLSamplerState
    ) throws -> BuiltLayer {
        let layer = registration.layer
        let resolvedSubmeshes: [(submesh: GaussianSplatMeshSubmesh, material: GaussianSplatMeshMaterial, family: GaussianMeshShaderFamily)] = try layer.submeshes.enumerated().map { submeshIndex, submesh in
            guard layer.materials.indices.contains(submesh.materialIndex) else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "submesh \(submeshIndex) references missing material \(submesh.materialIndex)"
                )
            }
            let material = layer.materials[submesh.materialIndex]
            let family = try GaussianMeshShaderFamily.resolve(
                layerVersion: layer.version,
                material: material,
                materialIndex: submesh.materialIndex
            )
            return (submesh, material, family)
        }
        let needsLegacyVertices = resolvedSubmeshes.contains { $0.family == .unlit }
        let needsStyledVertices = resolvedSubmeshes.contains { $0.family != .unlit }
        var vertexBuffers: [MTLBuffer] = []
        let legacyVertexBuffer: MTLBuffer?
        if needsLegacyVertices {
            let buffer = try Self.makeVertexBuffer(
                layer.vertices.map { vertex in
                    GaussianMeshGPUVertex(
                        position: vertex.position,
                        uv: vertex.uv,
                        color: vertex.color ?? SIMD4<Float>(1, 1, 1, 1)
                    )
                },
                device: device
            )
            vertexBuffers.append(buffer)
            legacyVertexBuffer = buffer
        } else {
            legacyVertexBuffer = nil
        }
        let styledVertexBuffer: MTLBuffer?
        if needsStyledVertices {
            let buffer = try Self.makeVertexBuffer(
                layer.vertices.map { vertex in
                    GaussianMeshStylizedGPUVertex(
                        position: vertex.position,
                        normal: vertex.normal ?? SIMD3<Float>(0, 1, 0),
                        uv: vertex.uv,
                        color: vertex.color ?? SIMD4<Float>(1, 1, 1, 1),
                        style: vertex.style ?? SIMD4<Float>(0, 1, 1, 0.5)
                    )
                },
                device: device
            )
            vertexBuffers.append(buffer)
            styledVertexBuffer = buffer
        } else {
            styledVertexBuffer = nil
        }
        guard !layer.indices.isEmpty,
              let indexBuffer = device.makeBuffer(
                  bytes: layer.indices,
                  length: layer.indices.count * MemoryLayout<UInt32>.stride,
                  options: .storageModeShared
              ) else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "index buffer allocation failed"
            )
        }

        var textures: [MTLTexture] = []
        var samplers: [MTLSamplerState] = []
        if !layer.textures.isEmpty {
            guard let baseURL = registration.textureBaseURL else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "textureBaseURL missing for \(layer.textures.count) textures"
                )
            }
            let options: [MTKTextureLoader.Option: Any] = [
                .SRGB: true,
                .textureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue),
                .textureStorageMode: NSNumber(value: MTLStorageMode.private.rawValue),
                .generateMipmaps: false,
            ]
            for (index, textureInfo) in layer.textures.enumerated() {
                let url: URL
                do {
                    url = try layer.validatedTextureURL(
                        for: index,
                        relativeTo: baseURL
                    )
                } catch {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "texture \(textureInfo.path): \(error.localizedDescription)"
                    )
                }
                let texture: MTLTexture
                do {
                    texture = try loader.newTexture(URL: url, options: options)
                } catch {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "texture \(textureInfo.path): \(error.localizedDescription)"
                    )
                }
                guard let sampler = makeSamplerState(
                    device: device,
                    wrapU: textureInfo.wrapU,
                    wrapV: textureInfo.wrapV
                ) else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "sampler state allocation failed for \(textureInfo.path)"
                    )
                }
                textures.append(texture)
                samplers.append(sampler)
            }
        }

        var submeshes: [GaussianMeshSubmeshDraw] = []
        submeshes.reserveCapacity(resolvedSubmeshes.count)
        for resolved in resolvedSubmeshes {
            let submesh = resolved.submesh
            let material = resolved.material
            let family = resolved.family
            let mode: GaussianMeshBlendMode
            if material.flags.contains(.additive) {
                mode = .additive
            } else if material.flags.contains(.alpha) {
                mode = .alpha
            } else {
                mode = .opaque
            }
            let pipelineTable: [GaussianMeshBlendMode: MTLRenderPipelineState]
            switch family {
            case .unlit:
                pipelineTable = pipelines
            case .stylized:
                pipelineTable = stylizedPipelines
            case .water:
                pipelineTable = waterPipelines
            case .waterSurface:
                pipelineTable = waterSurfacePipelines
            case .lawn:
                pipelineTable = lawnPipelines
            case .grassGround:
                pipelineTable = grassGroundPipelines
            case .grassBlades:
                pipelineTable = grassBladesPipelines
            }
            guard let pipeline = pipelineTable[mode] else {
                throw GaussianSplatRenderError.metalInitializationFailed(
                    "pipeline missing for family \(family) blend mode \(mode)"
                )
            }
            let vertexBuffer: MTLBuffer
            switch family {
            case .unlit:
                guard let legacyVertexBuffer else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "legacy vertex buffer missing for unlit submesh"
                    )
                }
                vertexBuffer = legacyVertexBuffer
            case .stylized, .water, .waterSurface, .lawn, .grassGround, .grassBlades:
                guard let styledVertexBuffer else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "styled vertex buffer missing for \(family) submesh"
                    )
                }
                vertexBuffer = styledVertexBuffer
            }
            var texture = whiteTexture
            var sampler = whiteSampler
            if let textureIndex = material.textureIndex {
                guard textures.indices.contains(textureIndex),
                      samplers.indices.contains(textureIndex) else {
                    throw GaussianSplatRenderError.metalInitializationFailed(
                        "material \(submesh.materialIndex) references missing texture \(textureIndex)"
                    )
                }
                texture = textures[textureIndex]
                sampler = samplers[textureIndex]
            }
            submeshes.append(GaussianMeshSubmeshDraw(
                indexOffset: submesh.indexOffset,
                indexCount: submesh.indexCount,
                family: family,
                vertexBuffer: vertexBuffer,
                pipeline: pipeline,
                texture: texture,
                sampler: sampler,
                color: material.color,
                scrollVelocity: material.uvScrollVelocity ?? .zero,
                premultiplied: mode != .opaque,
                isEmissive: material.flags.contains(.emissive),
                style: material.style,
                water: material.water,
                waterSurface: material.waterSurface,
                lawn: material.lawn,
                grassGround: material.grassGround
            ))
        }
        guard !submeshes.isEmpty else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "mesh layer has no drawable submeshes"
            )
        }

        return BuiltLayer(
            layer: GaussianMeshLayerGPU(
                name: registration.name,
                stage: registration.stage,
                transform: registration.transform,
                vertexBuffers: vertexBuffers,
                indexBuffer: indexBuffer,
                submeshes: submeshes,
                sway: layer.vertexSway,
                emissivePulse: registration.emissivePulse?.validated()
            ),
            textures: textures
        )
    }

    private static func makeWhiteTexture(device: MTLDevice) -> MTLTexture? {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .rgba8Unorm,
            width: 1,
            height: 1,
            mipmapped: false
        )
        descriptor.usage = [.shaderRead]
        descriptor.storageMode = .shared
        guard let texture = device.makeTexture(descriptor: descriptor) else {
            return nil
        }
        let white: [UInt8] = [255, 255, 255, 255]
        white.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            texture.replace(
                region: MTLRegionMake2D(0, 0, 1, 1),
                mipmapLevel: 0,
                withBytes: base,
                bytesPerRow: 4
            )
        }
        return texture
    }

    private static func makeSamplerState(
        device: MTLDevice,
        wrapU: GaussianSplatMeshTextureWrap,
        wrapV: GaussianSplatMeshTextureWrap
    ) -> MTLSamplerState? {
        let descriptor = MTLSamplerDescriptor()
        descriptor.minFilter = .linear
        descriptor.magFilter = .linear
        descriptor.mipFilter = .notMipmapped
        descriptor.sAddressMode = addressMode(wrapU)
        descriptor.tAddressMode = addressMode(wrapV)
        descriptor.rAddressMode = .clampToEdge
        return device.makeSamplerState(descriptor: descriptor)
    }

    private static func addressMode(
        _ wrap: GaussianSplatMeshTextureWrap
    ) -> MTLSamplerAddressMode {
        switch wrap {
        case .clampToEdge: return .clampToEdge
        case .repeat: return .repeat
        case .mirroredRepeat: return .mirrorRepeat
        }
    }
}
