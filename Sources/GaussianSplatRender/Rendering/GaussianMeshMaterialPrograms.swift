/*
 Built-in mesh material programs.

 Each existing shader family is a small program value that declares its GPU
 layout, Metal entry points, GMSL material validation and uniform packing.
 Adding a new built-in shader family means adding one program type and one
 registry entry; the frame encoder and resource builder do not switch on the
 family.
*/

import Foundation
import Metal
import simd

// MARK: - Shared uniform construction

struct GaussianMeshMaterialBaseUniforms {
    let color: SIMD4<Float>
    let uvScroll: SIMD4<Float>
    let emissivePulse: SIMD4<Float>
}

enum GaussianMeshBuiltInUniforms {
    static func base(
        submesh: GaussianMeshSubmeshDraw,
        frame: GaussianMeshMaterialFrame
    ) -> GaussianMeshMaterialBaseUniforms {
        GaussianMeshMaterialBaseUniforms(
            color: submesh.color,
            uvScroll: SIMD4<Float>(
                submesh.scrollVelocity.x * frame.time,
                submesh.scrollVelocity.y * frame.time,
                submesh.premultiplied ? 1 : 0,
                0
            ),
            emissivePulse: SIMD4<Float>(
                frame.pulseAmplitude,
                frame.pulseAngle,
                submesh.isEmissive ? 1 : 0,
                0
            )
        )
    }

    static func style(
        submesh: GaussianMeshSubmeshDraw,
        frame: GaussianMeshMaterialFrame
    ) -> GaussianMeshStyleMaterialUniforms {
        let style = submesh.style ?? GaussianSplatMeshMaterialStyle()
        let base = base(submesh: submesh, frame: frame)
        return GaussianMeshStyleMaterialUniforms(
            color: base.color,
            uvScroll: base.uvScroll,
            emissivePulse: base.emissivePulse,
            flags: SIMD4<Float>(
                style.isCelEnabled ? 1 : 0,
                style.isRimEnabled ? 1 : 0,
                style.usesAlphaTest ? 1 : 0,
                style.usesWind ? 1 : 0
            ),
            celParams: SIMD4<Float>(
                style.celThresholds.x,
                style.celThresholds.y,
                style.alphaCutoff,
                0
            ),
            celShadow: SIMD4<Float>(
                style.celShadowColor.x,
                style.celShadowColor.y,
                style.celShadowColor.z,
                1
            ),
            celMid: SIMD4<Float>(
                style.celMidColor.x,
                style.celMidColor.y,
                style.celMidColor.z,
                1
            ),
            celLit: SIMD4<Float>(
                style.celLitColor.x,
                style.celLitColor.y,
                style.celLitColor.z,
                1
            ),
            rimColor: SIMD4<Float>(
                style.rimColor.x,
                style.rimColor.y,
                style.rimColor.z,
                1
            ),
            rimParams: SIMD4<Float>(
                style.rimStrength,
                style.rimPower,
                0,
                0
            ),
            windParams: SIMD4<Float>(
                style.windAmplitude,
                style.windFrequency,
                style.windSpeed,
                style.windPhase
            )
        )
    }

    static func water(
        submesh: GaussianMeshSubmeshDraw,
        water: GaussianSplatMeshWaterParameters,
        frame: GaussianMeshMaterialFrame
    ) -> GaussianMeshWaterMaterialUniforms {
        let base = base(submesh: submesh, frame: frame)
        let l1 = water.l1Colors
        let lakebed = water.lakebedColors
        let crest = water.crestColors
        func color(_ value: SIMD3<Float>) -> SIMD4<Float> {
            SIMD4<Float>(value, 1)
        }
        func indexed(_ colors: [SIMD3<Float>], _ index: Int) -> SIMD4<Float> {
            colors.indices.contains(index) ? color(colors[index]) : SIMD4<Float>(1, 1, 1, 1)
        }
        return GaussianMeshWaterMaterialUniforms(
            color: base.color,
            uvScroll: base.uvScroll,
            emissivePulse: base.emissivePulse,
            params0: SIMD4<Float>(
                water.k,
                water.curv,
                water.speed,
                water.origin.x
            ),
            params1: SIMD4<Float>(
                water.origin.y,
                water.shoreFoam.x,
                water.shoreFoam.y,
                water.shoreFoamNoiseOffset
            ),
            params2: SIMD4<Float>(
                water.crestFoam.x,
                water.crestFoam.y,
                water.foamMix,
                water.goldNoise.x
            ),
            params3: SIMD4<Float>(
                water.goldNoise.y,
                water.goldWave.x,
                water.goldWave.y,
                water.lakebedRange.x
            ),
            params4: SIMD4<Float>(
                water.lakebedRange.y,
                water.lakebedStrength,
                water.crestAdd,
                water.alphaCutoff
            ),
            params5: SIMD4<Float>(
                water.waveNoiseScale,
                water.lakebedNoiseScale,
                water.goldNoiseScale,
                0
            ),
            l1Color0: indexed(l1, 0),
            l1Color1: indexed(l1, 1),
            l1Color2: indexed(l1, 2),
            l1Color3: indexed(l1, 3),
            l1Color4: indexed(l1, 4),
            lakebedColor0: indexed(lakebed, 0),
            lakebedColor1: indexed(lakebed, 1),
            crestColor0: indexed(crest, 0),
            crestColor1: indexed(crest, 1),
            crestColor2: indexed(crest, 2),
            crestColor3: indexed(crest, 3),
            crestColor4: indexed(crest, 4),
            goldColor: color(water.goldColor),
            foamColor: color(water.foamColor)
        )
    }

    static func waterSurface(
        submesh: GaussianMeshSubmeshDraw,
        waterSurface: GaussianSplatMeshWaterSurfaceParameters,
        frame: GaussianMeshMaterialFrame
    ) -> GaussianMeshWaterSurfaceMaterialUniforms {
        let base = base(submesh: submesh, frame: frame)
        func color(_ value: SIMD3<Float>) -> SIMD4<Float> {
            SIMD4<Float>(value, 1)
        }
        func indexed(_ colors: [SIMD3<Float>], _ index: Int) -> SIMD4<Float> {
            colors.indices.contains(index) ? color(colors[index]) : SIMD4<Float>(1, 1, 1, 1)
        }
        func wave(
            _ waves: [GaussianSplatMeshWaterSurfaceWave],
            _ index: Int
        ) -> SIMD4<Float> {
            guard waves.indices.contains(index) else {
                return SIMD4<Float>(0, 0, 0, 0)
            }
            let wave = waves[index]
            return SIMD4<Float>(wave.k, wave.direction.x, wave.direction.y, wave.omega)
        }
        func waveAmp(
            _ waves: [GaussianSplatMeshWaterSurfaceWave],
            _ index: Int
        ) -> SIMD4<Float> {
            guard waves.indices.contains(index) else {
                return SIMD4<Float>(0, 0, 0, 0)
            }
            let wave = waves[index]
            return SIMD4<Float>(wave.amplitude, wave.phase0, 0, 0)
        }
        func ripple(
            _ waves: [GaussianSplatMeshWaterSurfaceRippleWave],
            _ index: Int
        ) -> SIMD4<Float> {
            guard waves.indices.contains(index) else {
                return SIMD4<Float>(0, 0, 0, 0)
            }
            let ripple = waves[index]
            return SIMD4<Float>(ripple.k, ripple.direction.x, ripple.direction.y, ripple.omega)
        }
        func rippleAmp(
            _ waves: [GaussianSplatMeshWaterSurfaceRippleWave],
            _ index: Int
        ) -> SIMD4<Float> {
            guard waves.indices.contains(index) else {
                return SIMD4<Float>(0, 0, 0, 0)
            }
            let ripple = waves[index]
            return SIMD4<Float>(
                ripple.amplitude,
                ripple.phase0,
                ripple.phaseNoiseWeight,
                ripple.lineWeight
            )
        }
        return GaussianMeshWaterSurfaceMaterialUniforms(
            color: base.color,
            uvScroll: base.uvScroll,
            emissivePulse: base.emissivePulse,
            geoWave0: wave(waterSurface.geometryWaves, 0),
            geoWave0Amp: waveAmp(waterSurface.geometryWaves, 0),
            geoWave1: wave(waterSurface.geometryWaves, 1),
            geoWave1Amp: waveAmp(waterSurface.geometryWaves, 1),
            geoWave2: wave(waterSurface.geometryWaves, 2),
            geoWave2Amp: waveAmp(waterSurface.geometryWaves, 2),
            geoWave3: wave(waterSurface.geometryWaves, 3),
            geoWave3Amp: waveAmp(waterSurface.geometryWaves, 3),
            geoWave4: wave(waterSurface.geometryWaves, 4),
            geoWave4Amp: waveAmp(waterSurface.geometryWaves, 4),
            rippleWave0: ripple(waterSurface.rippleWaves, 0),
            rippleWave0Amp: rippleAmp(waterSurface.rippleWaves, 0),
            rippleWave1: ripple(waterSurface.rippleWaves, 1),
            rippleWave1Amp: rippleAmp(waterSurface.rippleWaves, 1),
            rippleWave2: ripple(waterSurface.rippleWaves, 2),
            rippleWave2Amp: rippleAmp(waterSurface.rippleWaves, 2),
            rippleWave3: ripple(waterSurface.rippleWaves, 3),
            rippleWave3Amp: rippleAmp(waterSurface.rippleWaves, 3),
            rippleWave4: ripple(waterSurface.rippleWaves, 4),
            rippleWave4Amp: rippleAmp(waterSurface.rippleWaves, 4),
            rippleWave5: ripple(waterSurface.rippleWaves, 5),
            rippleWave5Amp: rippleAmp(waterSurface.rippleWaves, 5),
            scalars0: SIMD4<Float>(
                waterSurface.alphaCutoff,
                waterSurface.shoreFadeStart,
                waterSurface.shoreFadeEnd,
                waterSurface.warpStrength
            ),
            scalars1: SIMD4<Float>(
                waterSurface.phaseNoiseGain,
                waterSurface.noiseWarpScale,
                waterSurface.noiseBroadScale,
                waterSurface.noiseCaustic1Scale
            ),
            scalars2: SIMD4<Float>(
                waterSurface.noiseCaustic2Scale,
                waterSurface.noiseBedScale,
                waterSurface.noiseGlintScale,
                waterSurface.noiseCrestScale
            ),
            scalars3: SIMD4<Float>(
                waterSurface.noiseShoreScale,
                waterSurface.warpDriftRadius,
                waterSurface.caustic1DriftRadius,
                waterSurface.caustic2DriftRadius
            ),
            scalars4: SIMD4<Float>(
                waterSurface.shoreDriftRadius,
                waterSurface.crestDriftRadius,
                waterSurface.caustic1Width,
                waterSurface.caustic2Width
            ),
            scalars5: SIMD4<Float>(
                waterSurface.caustic2Weight,
                waterSurface.causticStrength,
                waterSurface.causticMax,
                waterSurface.causticPatchLow
            ),
            scalars6: SIMD4<Float>(
                waterSurface.causticPatchHigh,
                waterSurface.softLineLow,
                waterSurface.softLineHigh,
                waterSurface.softLineFactor
            ),
            scalars7: SIMD4<Float>(
                waterSurface.sharpLineLow,
                waterSurface.sharpLineHigh,
                waterSurface.sharpLineFactor,
                waterSurface.lineBreakBase
            ),
            scalars8: SIMD4<Float>(
                waterSurface.lineBreakGain,
                waterSurface.lineBreakLow,
                waterSurface.lineBreakHigh,
                waterSurface.crestGlowLow
            ),
            scalars9: SIMD4<Float>(
                waterSurface.crestGlowHigh,
                waterSurface.crestGlowFactor,
                waterSurface.shadeHnWeight,
                waterSurface.shadeWaveHWeight
            ),
            scalars10: SIMD4<Float>(
                waterSurface.shadeNoiseWeight,
                waterSurface.shadeAddFactor,
                waterSurface.lakebedLow,
                waterSurface.lakebedHigh
            ),
            scalars11: SIMD4<Float>(
                waterSurface.lakebedStrength,
                waterSurface.bedWobble,
                waterSurface.shoreFoamLow,
                waterSurface.shoreFoamHigh
            ),
            scalars12: SIMD4<Float>(
                waterSurface.shoreFoamNoiseOffset,
                waterSurface.crestFoamLow,
                waterSurface.crestFoamHigh,
                waterSurface.crestFoamBreakLow
            ),
            scalars13: SIMD4<Float>(
                waterSurface.crestFoamBreakHigh,
                waterSurface.foamMix,
                waterSurface.glintNoiseLow,
                waterSurface.glintNoiseHigh
            ),
            scalars14: SIMD4<Float>(
                waterSurface.glintWaveLow,
                waterSurface.glintWaveHigh,
                waterSurface.fresnelF0,
                waterSurface.fresnelMapLow
            ),
            scalars15: SIMD4<Float>(
                waterSurface.fresnelMapHigh,
                waterSurface.fresnelWeight,
                waterSurface.lodStart,
                waterSurface.lodEnd
            ),
            l1Color0: indexed(waterSurface.l1Colors, 0),
            l1Color1: indexed(waterSurface.l1Colors, 1),
            l1Color2: indexed(waterSurface.l1Colors, 2),
            l1Color3: indexed(waterSurface.l1Colors, 3),
            l1Color4: indexed(waterSurface.l1Colors, 4),
            lakebedColor0: indexed(waterSurface.lakebedColors, 0),
            lakebedColor1: indexed(waterSurface.lakebedColors, 1),
            crestColor0: indexed(waterSurface.crestColors, 0),
            crestColor1: indexed(waterSurface.crestColors, 1),
            crestColor2: indexed(waterSurface.crestColors, 2),
            crestColor3: indexed(waterSurface.crestColors, 3),
            crestColor4: indexed(waterSurface.crestColors, 4),
            glintColor: color(waterSurface.glintColor),
            foamColor: color(waterSurface.foamColor),
            crestGlowColor: color(waterSurface.crestGlowColor),
            softLineColor: color(waterSurface.softLineColor),
            sharpLineColor: color(waterSurface.sharpLineColor),
            causticLineColor: color(waterSurface.causticLineColor),
            fresnelSkyColor: color(waterSurface.fresnelSkyColor)
        )
    }

    static func grassGround(
        submesh: GaussianMeshSubmeshDraw,
        grassGround: GaussianSplatMeshGrassGroundParameters,
        frame: GaussianMeshMaterialFrame
    ) -> GaussianMeshGrassGroundMaterialUniforms {
        let base = base(submesh: submesh, frame: frame)
        return GaussianMeshGrassGroundMaterialUniforms(
            color: base.color,
            uvScroll: base.uvScroll,
            emissivePulse: base.emissivePulse,
            bandColor: grassGround.bandColor
        )
    }

    static func grassBlades(
        submesh: GaussianMeshSubmeshDraw,
        frame: GaussianMeshMaterialFrame
    ) -> GaussianMeshGrassBladesMaterialUniforms {
        let base = base(submesh: submesh, frame: frame)
        return GaussianMeshGrassBladesMaterialUniforms(
            color: base.color,
            uvScroll: base.uvScroll,
            emissivePulse: base.emissivePulse
        )
    }

    static func lawn(
        submesh: GaussianMeshSubmeshDraw,
        lawn: GaussianSplatMeshLawnParameters,
        frame: GaussianMeshMaterialFrame
    ) -> GaussianMeshLawnMaterialUniforms {
        let base = base(submesh: submesh, frame: frame)
        return GaussianMeshLawnMaterialUniforms(
            color: base.color,
            uvScroll: base.uvScroll,
            emissivePulse: base.emissivePulse,
            shellParams: SIMD4<Float>(
                Float(lawn.shellCount),
                lawn.shellHeight,
                lawn.alphaCutoff,
                lawn.topDensity
            ),
            rootColor: SIMD4<Float>(lawn.rootColor, 1),
            tipColor: SIMD4<Float>(lawn.tipColor, 1),
            tileScale: SIMD4<Float>(
                lawn.tileScale.x,
                lawn.tileScale.y,
                lawn.windHeightWeight,
                0
            ),
            windParams: SIMD4<Float>(
                lawn.windAmplitude,
                lawn.windFrequency,
                lawn.windSpeed,
                lawn.windPhase
            )
        )
    }
}

private func bindVertexMaterial<T>(
    _ material: inout T,
    in encoder: MTLRenderCommandEncoder
) {
    withUnsafeBytes(of: &material) { buffer in
        let length = MemoryLayout<T>.stride
        let base = buffer.baseAddress!
        encoder.setVertexBytes(base, length: length, index: 2)
        encoder.setFragmentBytes(base, length: length, index: 0)
    }
}

private func bindVertexStyleMaterial(
    _ material: inout GaussianMeshStyleMaterialUniforms,
    in encoder: MTLRenderCommandEncoder
) {
    encoder.setVertexBytes(
        &material,
        length: MemoryLayout<GaussianMeshStyleMaterialUniforms>.stride,
        index: 2
    )
}

// MARK: - Built-in programs

struct GaussianMeshUnlitMaterialProgram: GaussianMeshMaterialProgram {
    let family = GaussianMeshShaderFamily.unlit
    let vertexLayout = GaussianMeshProgramVertexLayout.legacyUnlit
    let vertexFunctionName = "meshLayerVertex"
    let fragmentFunctionName = "meshLayerFragment"

    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws {
        guard material.style == nil,
              material.water == nil,
              material.lawn == nil,
              material.grassGround == nil,
              material.waterSurface == nil else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "material \(materialIndex) kind unlit must not carry style/water/lawn/grass parameters"
            )
        }
    }

    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    ) {
        let base = GaussianMeshBuiltInUniforms.base(submesh: submesh, frame: frame)
        var material = GaussianMeshMaterialUniforms(
            color: base.color,
            uvScroll: base.uvScroll,
            emissivePulse: base.emissivePulse
        )
        bindLegacyUniforms(&uniforms, encoder: encoder)
        bindVertexMaterial(&material, in: encoder)
    }
}

struct GaussianMeshStylizedMaterialProgram: GaussianMeshMaterialProgram {
    let family = GaussianMeshShaderFamily.stylized
    let vertexLayout = GaussianMeshProgramVertexLayout.styled
    let vertexFunctionName = "meshLayerStylizedVertex"
    let fragmentFunctionName = "meshLayerStylizedFragment"

    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws {
        guard material.style != nil,
              material.water == nil,
              material.lawn == nil,
              material.grassGround == nil,
              material.waterSurface == nil else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "material \(materialIndex) kind stylized requires only style parameters"
            )
        }
    }

    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    ) {
        var material = GaussianMeshBuiltInUniforms.style(submesh: submesh, frame: frame)
        bindStyledUniforms(&uniforms, encoder: encoder)
        bindVertexMaterial(&material, in: encoder)
    }
}

struct GaussianMeshWaterMaterialProgram: GaussianMeshMaterialProgram {
    let family = GaussianMeshShaderFamily.water
    let vertexLayout = GaussianMeshProgramVertexLayout.styled
    let vertexFunctionName = "meshLayerStylizedVertex"
    let fragmentFunctionName = "meshLayerWaterFragment"

    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws {
        guard material.water != nil,
              material.style == nil,
              material.lawn == nil,
              material.grassGround == nil,
              material.waterSurface == nil else {
            throw GaussianSplatRenderError.metalInitializationFailed(
                "material \(materialIndex) kind water requires only water parameters"
            )
        }
    }

    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    ) {
        let water = submesh.water ?? GaussianSplatMeshWaterParameters()
        var vertexMaterial = GaussianMeshBuiltInUniforms.style(submesh: submesh, frame: frame)
        var fragmentMaterial = GaussianMeshBuiltInUniforms.water(
            submesh: submesh,
            water: water,
            frame: frame
        )
        bindStyledUniforms(&uniforms, encoder: encoder)
        bindVertexStyleMaterial(&vertexMaterial, in: encoder)
        encoder.setFragmentBytes(
            &fragmentMaterial,
            length: MemoryLayout<GaussianMeshWaterMaterialUniforms>.stride,
            index: 0
        )
    }
}

struct GaussianMeshLawnMaterialProgram: GaussianMeshMaterialProgram {
    let family = GaussianMeshShaderFamily.lawn
    let vertexLayout = GaussianMeshProgramVertexLayout.styled
    let vertexFunctionName = "meshLayerLawnVertex"
    let fragmentFunctionName = "meshLayerLawnFragment"

    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws {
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
    }

    func instanceCount(for material: GaussianSplatMeshMaterial) -> Int {
        max(material.lawn?.shellCount ?? 1, 1)
    }

    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    ) {
        let lawn = submesh.lawn ?? GaussianSplatMeshLawnParameters()
        var material = GaussianMeshBuiltInUniforms.lawn(
            submesh: submesh,
            lawn: lawn,
            frame: frame
        )
        bindStyledUniforms(&uniforms, encoder: encoder)
        bindVertexMaterial(&material, in: encoder)
    }
}

struct GaussianMeshGrassGroundMaterialProgram: GaussianMeshMaterialProgram {
    let family = GaussianMeshShaderFamily.grassGround
    let vertexLayout = GaussianMeshProgramVertexLayout.styled
    let vertexFunctionName = "meshLayerStylizedVertex"
    let fragmentFunctionName = "meshLayerGrassGroundFragment"

    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws {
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
    }

    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    ) {
        let grassGround = submesh.grassGround ?? GaussianSplatMeshGrassGroundParameters()
        var vertexMaterial = GaussianMeshBuiltInUniforms.style(submesh: submesh, frame: frame)
        var fragmentMaterial = GaussianMeshBuiltInUniforms.grassGround(
            submesh: submesh,
            grassGround: grassGround,
            frame: frame
        )
        bindStyledUniforms(&uniforms, encoder: encoder)
        bindVertexStyleMaterial(&vertexMaterial, in: encoder)
        encoder.setFragmentBytes(
            &fragmentMaterial,
            length: MemoryLayout<GaussianMeshGrassGroundMaterialUniforms>.stride,
            index: 0
        )
    }
}

struct GaussianMeshGrassBladesMaterialProgram: GaussianMeshMaterialProgram {
    let family = GaussianMeshShaderFamily.grassBlades
    let vertexLayout = GaussianMeshProgramVertexLayout.styled
    let vertexFunctionName = "meshLayerGrassBladesVertex"
    let fragmentFunctionName = "meshLayerGrassBladesFragment"

    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws {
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
    }

    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    ) {
        var material = GaussianMeshBuiltInUniforms.grassBlades(
            submesh: submesh,
            frame: frame
        )
        bindStyledUniforms(&uniforms, encoder: encoder)
        bindVertexMaterial(&material, in: encoder)
    }
}

struct GaussianMeshWaterSurfaceMaterialProgram: GaussianMeshMaterialProgram {
    let family = GaussianMeshShaderFamily.waterSurface
    let vertexLayout = GaussianMeshProgramVertexLayout.styled
    let vertexFunctionName = "meshLayerWaterVertex"
    let fragmentFunctionName = "meshLayerWaterSurfaceFragment"

    func validate(
        material: GaussianSplatMeshMaterial,
        materialIndex: Int
    ) throws {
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
    }

    func encode(
        submesh: GaussianMeshSubmeshDraw,
        encoder: MTLRenderCommandEncoder,
        uniforms: inout GaussianMeshLayerFrameUniforms,
        frame: GaussianMeshMaterialFrame
    ) {
        let waterSurface = submesh.waterSurface ?? GaussianSplatMeshWaterSurfaceParameters()
        var material = GaussianMeshBuiltInUniforms.waterSurface(
            submesh: submesh,
            waterSurface: waterSurface,
            frame: frame
        )
        bindStyledUniforms(&uniforms, encoder: encoder)
        bindVertexMaterial(&material, in: encoder)
    }
}
