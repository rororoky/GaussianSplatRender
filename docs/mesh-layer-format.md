# GMSL v1/v2/v3/v4 — Mesh Layer Binary Format

`GMSL` ("Gaussian Mesh Layer") is the package's versioned, deterministic,
lightweight runtime format for generic environment mesh layers. It is designed
for offline export (Blender/Python scripts) and one-shot loading into
`GaussianSplatMeshLayer`:

```swift
let layer = try GaussianSplatMeshLayer.load(from: assetURL, textureBaseURL: resourceRoot)
```

- File extension: `.gmsl`
- Magic: ASCII `GMSL` (`47 4D 53 4C`)
- Version: `1` (unlit layers), `2` (stylized v2 layers), `3` (explicit
  built-in material kinds) or `4` (v3 kinds plus app-supplied custom material
  programs); all are little-endian `UInt16`. See "GMSL v2 stylized extension",
  "GMSL v3 explicit material kinds" and "GMSL v4 custom material programs"
  below.
- Encoding: every integer is unsigned little-endian; every float is an
  IEEE-754 binary32 little-endian value. There is no padding or alignment
  between records.
- One file describes exactly **one** mesh layer (one vertex/index buffer,
  partitioned into submeshes and materials). Multi-layer scenes are expressed
  by multiple `.gmsl` assets plus an app-side manifest.
- Trailing bytes after the last section are rejected.

All values are in metres, asset-local coordinates, right-handed Y-up (the same
convention as the rest of the package / USD assets). The renderer applies the
layer transform.

## Layout overview

Sections appear in this fixed order:

1. Header (28 bytes)
2. Vertex records (`vertexCount` records)
3. Index buffer (`indexCount` × `UInt32`)
4. Submesh table (`submeshCount` × 12 bytes)
5. Material table (`materialCount` variable records)
6. Texture table (`textureCount` variable records)
7. Optional vertex sway block (16 bytes, v1 only when header flag bit 2 is set)

In v2, v3 and v4, vertex records are fixed 40 bytes (position + normal + UV +
color + style weights), the legacy sway block is not present, and header flag
bit 2 must be 0. v2 follows every material record with a fixed 112-byte style
record; v3 and v4 add an explicit `kind` byte and a kind-dependent block (see
"GMSL v3 explicit material kinds"): `unlit` 0 bytes, `stylized` 112, `water`
320 (v21 five-layer procedural lake), `lawn` 76 (legacy shell lawn),
`grass_ground` 16, `grass_blades` 0 and `water_surface` 880 (v22 animated
lake with a required noise texture). v4 additionally allows `kind = 0xFF`
custom with a program identifier and an opaque payload (see "GMSL v4 custom
material programs").

## Header (28 bytes)

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 4 | bytes | `magic` | `"GMSL"` |
| 4 | 2 | `u16` | `version` | `1`, `2`, `3` or `4`; other values return `.unsupportedVersion` |
| 6 | 2 | `u16` | `flags` | bit 0 `hasVertexColors`, bit 1 `hasUVScroll`, bit 2 `hasVertexSway` (v1 only); in v2/v3/v4 bit 0 must be set, bit 2 and bits 3–15 must be 0 |
| 8 | 4 | `u32` | `vertexCount` | ≥ 1 |
| 12 | 4 | `u32` | `indexCount` | ≥ 3, multiple of 3 |
| 16 | 4 | `u32` | `materialCount` | ≥ 1 |
| 20 | 4 | `u32` | `textureCount` | ≥ 0 |
| 24 | 4 | `u32` | `submeshCount` | ≥ 1 |

`bounds` is not stored on disk: the decoder computes the axis-aligned bounds
from the vertex positions and exposes `min`, `max`, `center`, `size` and
`maxExtent`. This keeps the file free of redundant data that could disagree
with geometry.

## Vertex records

Each vertex is 20 bytes without vertex colors, 24 bytes with them.

| Size | Type | Field | Notes |
|---:|---|---|---|
| 12 | 3 × `f32` | `position` | x, y, z; must be finite |
| 8 | 2 × `f32` | `uv` | u, v; must be finite |
| 4 | 4 × `u8` | `color` | present only when `flags` bit 0 is set: R, G, B, A linear values normalized by `/ 255` |

Vertex colors are **linear** RGBA in `0...1` (alpha included). When bit 0 is
clear, `GaussianSplatMeshVertex.color` is `nil` for every vertex.

## Index buffer

`indexCount` little-endian `UInt32` values. Triangles are listed three indices
at a time (triangle list); every index must be `< vertexCount`. Winding is not
significant because mesh layers draw double-sided (no back-face culling).

## Submesh table

Each submesh is 12 bytes:

| Size | Type | Field | Notes |
|---:|---|---|---|
| 4 | `u32` | `indexOffset` | offset in indices; multiple of 3 |
| 4 | `u32` | `indexCount` | positive, multiple of 3 |
| 4 | `u32` | `materialIndex` | must be `< materialCount` |

Submeshes must **partition the index buffer contiguously in table order**:
the first starts at 0, each next starts where the previous ended, and the last
ends exactly at `indexCount`. The table order is the draw order within the
layer. This gives deterministic multi-material assignment and lets a renderer
draw the whole index buffer with per-submesh ranges.

## Material table

Each material record is 24 bytes without UV scroll, 32 bytes when header flag
bit 1 (`hasUVScroll`) is set.

| Size | Type | Field | Notes |
|---:|---|---|---|
| 2 | `u16` | `flags` | bit 0 `unlit`, bit 1 `emissive`, bit 2 `additive`, bit 3 `alpha`; bits 4–15 must be 0 |
| 2 | `u16` | `reserved` | must be 0 |
| 16 | 4 × `f32` | `color` | linear RGBA multiplier: R, G, B finite and ≥ 0; A finite in `0...1` |
| 4 | `i32` | `textureIndex` | `-1` = untextured; otherwise `0 <= textureIndex < textureCount` |
| 8 | 2 × `f32` | `uvScrollVelocity` | present only when `hasUVScroll`: du/dt, dv/dt in UV units per second; finite |

Semantics:

- `unlit` — base colours are fully baked; the renderer multiplies texture
  sample, vertex color and material `color` without realtime PBR lighting.
  GMSL v1 layers render through the legacy unlit path. GMSL v2 layers keep
  pre-baked base colours but use the built-in stylized shader selected by the
  per-material v2 style record (`cel`/`rim`/`alpha-test`/`wind`); the flag is
  validated and reserved for v1 compatibility.
- `emissive` — output is linear HDR color; `color` RGB components above `1.0`
  are valid and intended to feed the HDR emissive/post pipeline (bloom/glow).
  `color` RGB above `1.0` is accepted regardless of the flag so exporters can
  choose; the flag records intent.
- Source alpha is the product of texture alpha, vertex alpha and material
  color alpha, clamped to `0...1`.
- `alpha` — premultiplied alpha blending: output `(rgb * alpha, alpha)` with
  source factor one and destination factor one-minus-source-alpha.
- `additive` — additive blending: output `(rgb * alpha, alpha)` with RGB
  source factor one and destination one, and alpha blend factors zero/one so
  destination alpha is unchanged. Alpha therefore scales the added RGB (use
  material/vertex/texture alpha below 1 to dim additive light).
- Neither blend flag means opaque: output RGB uses the full multiplier and
  output alpha is forced to `1` (source alpha is ignored for opaque output).
  `additive` and `alpha` together are rejected.
- Texture pixels are authored in sRGB (standard PNG/JPEG); the renderer is
  expected to sample them into linear space. Material `color` and vertex
  colors are already linear.
- `uvScrollVelocity` scrolls UVs over time: `uv + velocity * timeSeconds`.
  When bit 1 is clear, `GaussianSplatMeshMaterial.uvScrollVelocity` is `nil` for
  every material; when set it is non-nil (possibly zero) for every material.

## Texture table

Each texture record is variable-length:

| Size | Type | Field | Notes |
|---:|---|---|---|
| 2 | `u16` | `pathLength` | UTF-8 byte length, > 0 |
| `pathLength` | bytes | `path` | relative POSIX path with `/` separators |
| 2 | `u16` | `wrapFlags` | bits 0–1 wrapU, bits 2–3 wrapV, bits 4–15 must be 0 |

Wrap mode values (for both axes): `0` clamp-to-edge, `1` repeat, `2`
mirror-repeat; `3` is invalid. `repeat` is the normal choice for scrolling
textures.

Path rules (validated on load):

- Valid UTF-8, may not contain NUL or `\`.
- Must be relative (no leading `/`).
- No empty, `.` or `..` components (no `a//b`, no traversal).
- Resolved relative to the caller-supplied texture base directory.

`GaussianSplatMeshLayer.load(from:)` only validates these rules structurally unless
`textureBaseURL` is provided; with `textureBaseURL`, every referenced file must
resolve (after symlink resolution) inside the base directory and exist as a
regular file, otherwise loading throws `.missingTexture(path)` or
`.textureEscapesBaseURL(path)`. Files larger than
`GaussianSplatMeshLayer.maximumFileSizeBytes` (512 MiB) are rejected with
`.fileTooLarge(bytes:)` before reading into memory.

## GMSL v2 stylized extension

`version == 2` keeps the same header, index/submesh/texture tables and blend
flags but fixes the vertex and material layouts so the renderer can select a
built-in stylized mesh shader without any per-asset shader injection.

### v2 vertex record (40 bytes)

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 12 | 3 × `f32` | `position` | finite |
| 12 | 12 | 3 × `f32` | `normal` | finite, non-zero; may be a custom/envelope normal (e.g. spherical canopy normals) |
| 24 | 8 | 2 × `f32` | `uv` | finite |
| 32 | 4 | 4 × `u8` | `color` | linear RGBA multiplier, normalized by `/ 255` (always present in v2) |
| 36 | 4 | 4 × `u8` | `style` | normalized style weights `x` wind, `y` rim mask, `z` cel weight, `w` light bias (`bias = w - 0.5`) |

### v2 material record

The v1 material fields (`flags` u16, reserved u16, `color` 4×f32,
`textureIndex` i32, optional UV scroll 2×f32 when header bit 1 is set) are
followed by a fixed 112-byte style record:

| Size | Type | Field | Notes |
|---:|---|---|---|
| 2+2 | 2 × `u16` | style flags + reserved | flags: bit0 cel, bit1 rim, bit2 alpha-test, bit3 wind; reserved must be 0 |
| 8 | 2 × `f32` | cel thresholds | low, high; `0 <= low < high <= 1` (half-Lambert bands) |
| 16 | 4 × `f32` | cel shadow color | linear RGB in `xyz`, alpha channel finite/unused; RGB ≥ 0 |
| 16 | 4 × `f32` | cel mid color | linear RGB multiplier |
| 16 | 4 × `f32` | cel lit color | linear RGB multiplier |
| 16 | 4 × `f32` | rim color | linear RGB in `xyz`, alpha channel finite/unused |
| 16 | 4 × `f32` | rim params | `x` strength ≥ 0, `y` power ≥ 0, `z/w` finite unused |
| 4 | `f32` | alpha cutoff | `0...1` |
| 16 | 4 × `f32` | wind params | amplitude (m) ≥ 0, spatial frequency (rad/m) ≥ 0, speed (rad/s), phase (rad) |

Style rules:

- `alpha-test` is mutually exclusive with the legacy `.alpha` / `.additive`
  blend flags; it discards fragments with `alpha < cutoff` and otherwise writes
  opaque output.
- `cel` evaluates one scene key light from
  `GaussianSplatRenderConfiguration.meshStyle.lightDirection` (scene-local
  unit vector toward the light): `halfLambert = dot(N, L) * 0.5 + 0.5`,
  biased by `style.w - 0.5`, split into shadow/mid/lit hard steps. The linear
  material `color`, vertex `color` and base texture multiply first; cel tints
  multiply the base colour; `style.z` blends cel weight, `style.y` masks rim.
- `rim` adds `rimColor * pow(1 - clamp(dot(N, V)), rimPower) * rimStrength`
  where `V` is the per-eye camera direction; rim is vertex-masked by `style.y`.
- `wind` displaces local XZ by
  `amplitude * style.x * (sin(t * speed + spatial + phase) - sin(spatial + phase))`
  where `spatial = (worldRestX + worldRestZ) * frequency` uses the vertex's
  world-space rest position (`worldModel * position`) for world-position phase.
  The rest term makes `t = 0` exactly the authored static pose; gated Mesh
  time (`meshAnimation.isEnabled == false`, Reduce Motion) freezes it at `t = 0`.
- GMSL v1 layers keep their original unlit vertex/fragment path, vertex stride
  and optional legacy sway block unchanged. The Python offline codec also
  accepts `version=2` via `MeshLayer(version=2, ...)`.

## GMSL v3 explicit material kinds

`version == 3` keeps the v2 40-byte vertex record, index/submesh/texture tables
and header flag rules (bit 0 must be set, bit 1 optional, bits 2–15 zero, no
sway block) byte-for-byte, and replaces the implicit "all materials are
stylized" rule with an explicit per-material `kind` plus a fixed parameter
block per kind. v1/v2 assets remain readable through their original paths.

### v3 material record

The base record is 24 bytes (or 32 bytes when header flag bit 1
`hasUVScroll` is set, in which case the 8-byte scroll velocity is present on
every material record just like v2):

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 2 | `u16` | `flags` | same bits as v1/v2 (`0x000F`); additive + alpha rejected |
| 2 | 1 | `u8` | `kind` | `0` unlit, `1` stylized, `2` water, `3` lawn, `4` grass_ground, `5` grass_blades, `6` water_surface; other values rejected |
| 3 | 1 | `u8` | `reserved` | must be 0 |
| 4 | 16 | 4 × `f32` | `color` | linear RGBA; RGB finite ≥ 0, A finite in `0...1` |
| 20 | 4 | `i32` | `textureIndex` | `-1` or `0 <= index < textureCount` |
| 24 | 8 | 2 × `f32` | `uvScrollVelocity` | present only when header flag bit 1 is set; finite |

The kind parameter block follows immediately (offset 24 without UV scroll, 32
with UV scroll). Every multi-byte value is little-endian, every float is
IEEE-754 binary32 and there is no padding between records or fields.

| `kind` | Name | Block bytes | Texture |
|---:|---|---:|---|
| 0 | `unlit` | 0 | optional |
| 1 | `stylized` | 112 | optional |
| 2 | `water` | 320 | optional (ignored; pure procedural) |
| 3 | `lawn` | 76 | required (legacy shell lawn) |
| 4 | `grass_ground` | 16 | required |
| 5 | `grass_blades` | 0 | must be `-1` (untextured) |
| 6 | `water_surface` | 880 | required (tileable RGBA noise texture) |

- **`kind = 0` unlit** — 0-byte block. Any valid blend flags. Renders through
  the base unlit pipeline (`meshLayerVertex`/`meshLayerFragment`: multiply +
  emissive-pulse path; no cel/rim/alpha-test/wind).
- **`kind = 1` stylized** — 112-byte block, byte-for-byte identical to the v2
  style record above (`style flags/reserved`, cel thresholds and colors, rim
  color/params, alpha cutoff, wind params). Validation matches v2, including
  alpha-test being mutually exclusive with `alpha`/`additive` blend flags.
- **`kind = 2` water** — 320-byte block (v21 five-layer procedural lake). The
  `alpha` and `additive` blend flags must be clear (opaque output; out-of-lake
  fragments discard). A referenced texture is optional and ignored by the
  shader. All scalar values are finite; all color channels are linear RGB
  (finite ≥ 0) stored as RGBA with an unused finite alpha channel that the
  deterministic encoder writes as `1.0`.
- **`kind = 3` lawn** — 76-byte legacy shell-lawn block. `alpha` and `additive`
  clear; `textureIndex >= 0` required. Still decoded/encoded for compatibility,
  but current scene bundles no longer use it.
- **`kind = 4` grass_ground** — 16-byte block: `bandColor` RGBA linear (RGB
  finite ≥ 0; alpha is unused and MUST be exactly `1.0`). `alpha`/`additive`
  clear; `textureIndex >= 0` required.
- **`kind = 5` grass_blades** — 0-byte block. `alpha`/`additive` clear;
  `textureIndex` MUST be `-1`. Standard material `color` (linear RGBA) is the
  only color multiplier.
- **`kind = 6` water_surface** — 880-byte block (v22 animated lake). The
  `alpha` and `additive` blend flags must be clear (opaque output with a
  `shoreT > alphaCutoff` discard); the material is expected non-emissive and
  the shader applies (but normally skips) the shared emissive-pulse path.
  `textureIndex >= 0` is REQUIRED and must reference the tileable RGBA noise
  texture (repeat wrap on both axes, 512×512 recommended); the shader ignores
  UV scrolling. See the block layout below.

#### `kind = 2` water block (320 bytes)

Offsets are relative to the start of the water block. Scalars come first as
six 16-byte groups (`params0..params5`, 24 floats total; `params5.w` is a
reserved zero float slot):

| Offset | Bytes | Field(s) | Validation |
|---:|---:|---|---|
| 0 | 16 | `params0`: `K`, `curv`, `speed`, `originX` | `K > 0`; `curv >= 0`; `speed >= 0`; finite |
| 16 | 16 | `params1`: `originZ`, `shoreFoamLow`, `shoreFoamHigh`, `shoreFoamNoiseOffset` | `0 <= low < high <= 1`; offset finite |
| 32 | 16 | `params2`: `crestFoamLow`, `crestFoamHigh`, `foamMix`, `goldNoiseLow` | range pair `0 <= low < high <= 1`; `foamMix in 0...1` |
| 48 | 16 | `params3`: `goldNoiseHigh`, `goldWaveLow`, `goldWaveHigh`, `lakebedLow` | range pairs `0 <= low < high <= 1` |
| 64 | 16 | `params4`: `lakebedHigh`, `lakebedStrength`, `crestAdd`, `alphaCutoff` | range pair; strengths `>= 0`; cutoff `0...1` |
| 80 | 16 | `params5`: `waveNoiseScale`, `lakebedNoiseScale`, `goldNoiseScale`, `reserved` | scales `> 0`; `reserved` raw bits MUST be zero |

Then 14 RGBA color entries (224 bytes), each four little-endian `f32` values
(RGB linear finite ≥ 0, alpha finite unused, encoder writes `1.0`):

| Offset | Color | Meaning |
|---:|---|---|
| 96 | `l1Color0` | L1 depth gradient stop at `shoreT = 0.0` (deep water) |
| 112 | `l1Color1` | L1 stop at `shoreT = 0.3` |
| 128 | `l1Color2` | L1 stop at `shoreT = 0.62` |
| 144 | `l1Color3` | L1 stop at `shoreT = 0.85` |
| 160 | `l1Color4` | L1 stop at `shoreT = 1.0` (shore) |
| 176 | `lakebedColor0` | L1b lakebed mottle ramp at noise 0 |
| 192 | `lakebedColor1` | L1b lakebed mottle ramp at noise 1 |
| 208 | `crestColor0` | L2 additive crest stop at `wave01 = 0.0` |
| 224 | `crestColor1` | L2 stop at `wave01 = 0.55` |
| 240 | `crestColor2` | L2 stop at `wave01 = 0.78` |
| 256 | `crestColor3` | L2 stop at `wave01 = 0.92` |
| 272 | `crestColor4` | L2 stop at `wave01 = 1.0` |
| 288 | `goldColor` | L4/L4b mixed glint color (cyan/blue-white for the night lake; legacy field name) |
| 304 | `foamColor` | L5 mixed foam color |

Encoding reference defaults (v21 Blender constants/colors; scenes override the
palette, e.g. the night teal palette lives in the asset generator):
`K=10.5`, `curv=0.70`, `speed=0.3590392`, `origin=(0,0)` (aligned Hero viewport local XZ; the unaligned runtime eye is `(0,-41)`),
`shoreFoam=(0.965,0.99)`, `shoreFoamNoiseOffset=0.03`,
`crestFoam=(0.988,1.0)`, `foamMix=0.5`, `goldNoise=(0.66,0.82)`,
`goldWave=(0.45,0.75)`, `lakebedRange=(0.52,0.98)`, `lakebedStrength=0.42`,
`crestAdd=0.5`, `alphaCutoff=0.9925`, noise scales `(1.5,2.6,12.0)`; L1
`(0.035,0.20,0.34) (0.07,0.34,0.45) (0.16,0.58,0.60) (0.30,0.76,0.71)
(0.46,0.86,0.80)`; lakebed `(0.34,0.60,0.50) (0.60,0.84,0.72)`; crest
`(0,0,0) (0.01,0.03,0.03) (0.05,0.13,0.11) (0.11,0.24,0.21)
(0.16,0.32,0.28)`; glint `goldColor` `(1.0,0.82,0.34)` format default (night lake palette uses cyan/blue-white `(0.62,0.90,1.0)`); foam `(0.90,0.98,0.94)`.

#### `kind = 3` lawn block (76 bytes, legacy)

| Offset | Bytes | Field(s) | Validation |
|---:|---:|---|---|
| 0 | 4 | `shellCount` (`u32`) | `1...8` (expected 4) |
| 4 | 4 | `shellHeight` (`f32`) | `> 0` |
| 8 | 4 | `alphaCutoff` | `0...1` |
| 12, 28 | 16 | `rootColor`, `tipColor` (RGBA each) | RGB ≥ 0, A unused |
| 44 | 8 | `tileScale` (2 × `f32`) | both `> 0` |
| 52 | 16 | `windParams` (4 × `f32`) | amplitude/frequency ≥ 0; speed/phase finite |
| 68 | 4 | `windHeightWeight` | `>= 0` |
| 72 | 4 | `topDensity` | `0...1` |

#### `kind = 4` grass_ground block (16 bytes)

| Offset | Bytes | Field(s) | Validation |
|---:|---:|---|---|
| 0 | 16 | `bandColor` RGBA (4 × `f32`) | RGB finite ≥ 0; A MUST equal `1.0` |

#### `kind = 5` grass_blades block (0 bytes)

No parameter block. Material `color`, vertex colors and vertex style bytes
carry all inputs.

#### `kind = 6` water_surface block (880 bytes)

Offsets are relative to the start of the water_surface block. All floats are
little-endian IEEE-754 binary32.

| Offset | Bytes | Field(s) | Validation |
|---:|---:|---|---|
| 0 | 120 | 5 geometry waves × 6 `f32`: `k, dirX, dirZ, omega, amplitude, phase0` | all finite; `k >= 0`; `amplitude >= 0`; if `amplitude > 0` then `k > 0` and `(dirX, dirZ)` non-zero (inactive slots are zero; unit directions are the authoring convention) |
| 120 | 192 | 6 ripple waves × 8 `f32`: `k, dirX, dirZ, omega, amplitude, phase0, phaseNoiseWeight, lineWeight` | as above plus `phaseNoiseWeight` and `lineWeight` each in `0...1` |
| 312 | 256 | 64 named scalars (see the order below) | see the scalar rules below |
| 568 | 8 | 2 reserved `f32` slots | raw bits MUST be zero |
| 576 | 304 | 19 RGBA entries (4 × `f32` each) | linear RGB finite `>= 0`; alpha channel finite and unused (the deterministic encoder writes `1.0`) |

The 64 scalars appear in this exact order:

`alphaCutoff`, `shoreFadeStart`, `shoreFadeEnd`, `warpStrength`,
`phaseNoiseGain`, `noiseWarpScale`, `noiseBroadScale`,
`noiseCaustic1Scale`, `noiseCaustic2Scale`, `noiseBedScale`,
`noiseGlintScale`, `noiseCrestScale`, `noiseShoreScale`, `warpDriftRadius`,
`caustic1DriftRadius`, `caustic2DriftRadius`, `shoreDriftRadius`,
`crestDriftRadius`, `caustic1Width`, `caustic2Width`, `caustic2Weight`,
`causticStrength`, `causticMax`, `causticPatchLow`, `causticPatchHigh`,
`softLineLow`, `softLineHigh`, `softLineFactor`, `sharpLineLow`,
`sharpLineHigh`, `sharpLineFactor`, `lineBreakBase`, `lineBreakGain`,
`lineBreakLow`, `lineBreakHigh`, `crestGlowLow`, `crestGlowHigh`,
`crestGlowFactor`, `shadeHnWeight`, `shadeWaveHWeight`, `shadeNoiseWeight`,
`shadeAddFactor`, `lakebedLow`, `lakebedHigh`, `lakebedStrength`,
`bedWobble`, `shoreFoamLow`, `shoreFoamHigh`, `shoreFoamNoiseOffset`,
`crestFoamLow`, `crestFoamHigh`, `crestFoamBreakLow`, `crestFoamBreakHigh`,
`foamMix`, `glintNoiseLow`, `glintNoiseHigh`, `glintWaveLow`, `glintWaveHigh`,
`fresnelF0`, `fresnelMapLow`, `fresnelMapHigh`, `fresnelWeight`, `lodStart`,
`lodEnd`.

Scalar rules (each value finite):

- `alphaCutoff` in `(0, 1]`.
- Range pairs must satisfy `low < high`: `shoreFadeStart/End`,
  `causticPatchLow/High`, `softLineLow/High`, `sharpLineLow/High`,
  `lineBreakLow/High`, `crestGlowLow/High`, `lakebedLow/High`,
  `shoreFoamLow/High`, `crestFoamLow/High`, `crestFoamBreakLow/High`,
  `glintNoiseLow/High`, `glintWaveLow/High`, `fresnelMapLow/High`,
  `lodStart/lodEnd`.
- Factors/weights in `0...1`: `softLineFactor`, `sharpLineFactor`,
  `lineBreakBase`, `lineBreakGain`, `crestGlowFactor`, `shadeHnWeight`,
  `shadeWaveHWeight`, `shadeNoiseWeight`, `shadeAddFactor`,
  `lakebedStrength`, `foamMix`, `causticStrength`, `fresnelWeight`,
  `fresnelF0` (a reflectance).
- Positive: the eight noise scales (`noiseWarpScale`, `noiseBroadScale`,
  `noiseCaustic1Scale`, `noiseCaustic2Scale`, `noiseBedScale`,
  `noiseGlintScale`, `noiseCrestScale`, `noiseShoreScale`) and
  `causticMax` (the caustic ridge smoothstep also needs `caustic1Width` and
  `caustic2Width > 0`).
- Non-negative: the five drift radii (`warpDriftRadius`,
  `caustic1DriftRadius`, `caustic2DriftRadius`, `shoreDriftRadius`,
  `crestDriftRadius`), `warpStrength`, `phaseNoiseGain`, `caustic2Weight` and
  `bedWobble`.
- Finite only: `shoreFoamNoiseOffset`.

The 19 RGBA entries in order: `l1Color0..4` (depth stops at `shoreT`
0.0/0.30/0.62/0.85/1.0), `lakebedColor0..1`, `crestColor0..4` (shade stops at
`shadeT` 0.0/0.55/0.78/0.92/1.0), `glintColor`, `foamColor`, `crestGlowColor`,
`softLineColor`, `sharpLineColor`, `causticLineColor`, `fresnelSkyColor`.

Authoring notes (checked by the asset pipeline, not the decoder): angular
frequencies use `omega = 2π·n/5` (integer `n`) and noise drifts use the
circular `θ = 2π·t/5` so the loop closes seamlessly over 5 seconds; the
`shoreFade` band should be wider than about `0.02` because the 8-bit vertex
alpha quantizes `shoreT` in steps of ~0.0039; geometry wave lengths should
stay at least four times the lake mesh edge length; `alphaCutoff` keeps the
v21-compatible `0.9925` default.

### v3 shader behavior and GPU layouts

- **Per-material dispatch:** every GMSL v3 material selects its pipeline
  explicitly from its `kind` byte — `unlit` through the base unlit pipeline
  (`meshLayerVertex`/`meshLayerFragment`, legacy GPU vertex/uniform layout),
  `stylized` through `meshLayerStylizedVertex`/`meshLayerStylizedFragment`,
  `water` through `meshLayerStylizedVertex` + `meshLayerWaterFragment`,
  `water_surface` through `meshLayerWaterVertex` +
  `meshLayerWaterSurfaceFragment`,
  `lawn` through `meshLayerLawnVertex`/`meshLayerLawnFragment`,
  `grass_ground` through `meshLayerStylizedVertex` +
  `meshLayerGrassGroundFragment`, and `grass_blades` through
  `meshLayerGrassBladesVertex`/`meshLayerGrassBladesFragment`. Mixed v3 layers
  (for example `grass_ground` + `grass_blades` + `stylized` submeshes, or
  `unlit` + `stylized`) choose the pipeline, vertex buffer layout and uniform
  layout per submesh material; v1 layers stay on the unlit path and v2 layers
  on the stylized path. At runtime each version/kind resolves to a registered
  `GaussianMeshMaterialProgram`, which owns the entry-point names, vertex
  layout, payload validation, pipeline construction and material-uniform
  binding for that family.
- **Shared time and frames:** all procedural motion uses the gated Mesh time
  `t` (`meshAnimation.isEnabled == false` freezes it at `0`, the authored
  static frame). Grass/ground use runtime world XZ with the shared 22° wind
  frame `W = (0.9271839, 0, 0.3746066)` and
  `perp(W) = (-0.3746066, 0, 0.9271839)`; water instead uses polar coordinates
  `(r, theta)` around `origin`, expressed in the same render/world XZ space
  as shaded `worldPosition` (after `worldModel`/layer alignment);
  water_surface wave directions and all its procedural fields are authored
  in that same aligned render-space XZ (geometry waves typically share the
  22° wind frame `W`/`perp(W)` so the lake reads as wind-driven with the
  grass). In the
  Hero-aligned progressive scene the viewport/wearer sits at local surface XZ
  `(0, 0)`, so radii grow outward from there toward the island and far shore
  as `K * (r - speed * t)`. Noise is a
  deterministic Blender-like 3D value-noise FBM approximation: `detail` is the
  rounded octave count above the base octave (detail 2 → 3 octaves, detail 1
  → 2 octaves), `roughness` is the per-octave amplitude falloff, and output is
  normalized to `0...1` (~0.5 mean). ColorRamp EASE interpolation is smoothstep
  `e(t) = t²(3 - 2t)` within each stop span.
- **Water (v21 five-layer, view-independent):** pure procedural, opaque with
  fragment discard. `origin` is the radial ripple centre in the same
  render/world XZ space as `world.xz` (`worldPosition` after layer alignment;
  the Hero-aligned progressive viewport is local XZ `(0, 0)`, while the
  unaligned runtime eye `(0,-41)` belongs only to unaligned previews). Let
  `p = world.xz - origin`, `r = length(p)`,
  `theta = atan2(p.y, p.x)`, `ud = r - speed * t` (radii grow outward from
  `origin` as `t` advances), `phase = K * ud + curv * sin(3・theta + 0.7)`, and
  `shoreT = vertexColor.a` (the water mesh stores `shoreT` in the alpha byte;
  vertex RGB is unused). Distance attenuation is
  `rippleFade = 1 - smoothstep(14, 48, r)` (full near ≤14 m, zero by 48 m).
  Wave noise samples
  `noiseFBM(vec3(1.6・cos(3.5・ud), 1.6・sin(3.5・ud), 0.9・sin(2・theta + 0.5))
  * waveNoiseScale; detail 2, roughness 0.6)`, mapped linearly from
  `0.3...0.7` to `-1.1...1.1` as `n1`, then `n1 *= mix(0.35, 1.0, rippleFade)`.
  Compute `rawWave01 = 0.5・sin(phase + n1) + 0.5` and blend toward the calm
  baseline `wave01 = mix(0.40, rawWave01, rippleFade)` (0.40 is below the
  crest 0.55 and glint 0.45 gates, so far water shows no crests/glints). If
  `shoreT > alphaCutoff` the fragment is discarded. Then:
  1. `L1 = easeRamp5(shoreT)` over `l1Color0..4` at stops `0, 0.3, 0.62,
     0.85, 1.0`.
  2. `lakebed = mix(lakebedColor0, lakebedColor1, ease(noiseFBM(vec3(p.x,
     p.y, 0) * lakebedNoiseScale; detail 2, roughness 0.5)))`;
     `lakebedMask = clamp((shoreT - lakebedLow) / (lakebedHigh - lakebedLow),
     0, 1) * lakebedStrength`; `base = mix(L1, lakebed, lakebedMask)`.
  3. `crest = easeRamp5(wave01)` over `crestColor0..4` at stops `0, 0.55,
     0.78, 0.92, 1.0`; `rgb = base + crestAdd * crest` (unclamped).
  4. Static glint mask: `goldNoiseMask = clamp((noiseFBM(vec3(p.x, p.y, 0) *
     goldNoiseScale; detail 1, roughness 0.5) - goldNoiseLow) / (goldNoiseHigh
     - goldNoiseLow), 0, 1)`; `goldWaveMask = clamp((wave01 - goldWaveLow) /
     (goldWaveHigh - goldWaveLow), 0, 1)`;
     `goldMask = goldNoiseMask * goldWaveMask * rippleFade`.
     `rgb = mix(rgb, goldColor, goldMask)`. The format field keeps the name
     `goldColor`; the night lake palette sets it to cyan/blue-white.
  5. `shoreFoam = easeRamp(shoreT + shoreFoamNoiseOffset * n1,
     shoreFoamLow, shoreFoamHigh)`; `crestFoam = easeRamp(wave01, crestFoamLow,
     crestFoamHigh)`; `foamMask = max(shoreFoam, crestFoam)`;
     `rgb = mix(rgb, foamColor, foamMix * foamMask)`.
  6. Apply glint a second time: `rgb = mix(rgb, goldColor, goldMask)`. Then
     multiply by linear material `color.rgb` and the optional emissive pulse;
     output alpha is opaque `1.0`.

  There are no view-angle/Fresnel, scene-depth, reflection or texture terms.
  GPU material uniform (`MeshWaterMaterialUniforms`) is 368 bytes: 3 base
  `float4` (`color`, `uvScroll`, `emissivePulse`), `params0..params5` (6 ×
  `float4` at offsets 48..128), `l1Color0..4` (144..208), `lakebedColor0..1`
  (224..240), `crestColor0..4` (256..320), `goldColor` (336), `foamColor`
  (352). Color alphas in the uniform are written `1.0`.
- **Water surface (`kind = 6`, v22 animated lake):** opaque, one draw call per
  submesh, dedicated `meshLayerWaterVertex` + `meshLayerWaterSurfaceFragment`
  pipeline, no new render stage/attachment/depth/cull behavior. The vertex
  stage transforms the rest position by `worldModel` into aligned render
  space, takes `shoreT` from the vertex color alpha and computes
  `shoreFade = 1 - smoothstep(shoreFadeStart, shoreFadeEnd, shoreT)`. Five
  Gerstner geometry waves with `phase = k*dot(restWorld.xz, D) - omega*t +
  phase0` (gated Mesh time) sum to a vertical displacement
  `shoreFade * Σ A sin(phase)` centred on `y = 0` (no ground bias) and a
  horizontal orbital displacement `shoreFade * Σ A*D cos(phase)`; the
  normalized height is `waveH = clamp(shoreFade * Σ A sin / max(Σ A, 1e-4),
  -1, 1)` and the analytic world Y-up normal comes from the tangent/binormal
  partial-derivative cross product of the same shore-faded sum. The world
  displacement is mapped back through the inverse of the layer transform's
  linear part so local, clip and displaced world positions stay exact.
  Varyings: displaced `worldPosition`, undisplaced `restWorldXZ`, `waveH`,
  analytic `geoNormal`, `shoreT`, per-eye `cameraWorld` and flat gated
  `time`. The fragment discards `shoreT > alphaCutoff` and evaluates every
  procedural field on `restWorldXZ` (never the displaced `worldPosition`,
  which is used only for the distance LOD and the Fresnel view vector): one
  RGBA sample at `noiseWarpScale` with the circular `θ = 2π·t/5` drift at
  `warpDriftRadius` supplies the domain-warp vector (RG; offset
  `(warp - 0.5) * 2 * warpStrength`) and phase noise (B; `(B - 0.5) * 2 *
  phaseNoiseGain`), the A channel at `noiseBroadScale` is the static
  broad/break noise, and further samples reuse the channels at their own
  scales/drifts (caustic fields rotate the sample coordinates to
  decorrelate). Six ripple waves with `phase = k*dot(warpedXZ, D) -
  omega*t + phase0 + phaseNoiseWeight * phaseNoise` produce the normalized
  height `hN`, the analytic gradient `(gx, gy) = Σ A*k*D*cos(phase)` and the
  crest-line field `lineH = Σ lineWeight*A*sin / max(Σ lineWeight*A, 1e-4)`.
  Layers: L1 five-stop EASE ramp on `shoreT` (stops 0.30/0.62/0.85); L1b
  lakebed mottle (B channel at `noiseBedScale`, sampled at
  `restXZ - bedWobble*(gx, gy)`) gated to `lakebedLow..High` by
  `lakebedStrength`; L2 shade bands `clamp(0.5 + shadeHnWeight*hN +
  shadeWaveHWeight*waveH + shadeNoiseWeight*(broad - 0.5), 0, 1)` through
  the five-stop crest ramp added with `shadeAddFactor`; crest glow
  `smoothstep(crestGlowLow, crestGlowHigh, waveH) * crestGlowFactor`; soft
  line, sharp line (with the `lineBreakBase + lineBreakGain*smoothstep(...)`
  break mix) and two caustic contour fields `1 - smoothstep(0, width,
  |N - 0.5|)` combined as `min((C1 + caustic2Weight*C2) * causticStrength,
  causticMax)` and gated by `smoothstep(causticPatchLow, causticPatchHigh,
  broad)`; then the moving normal `normalize(float3(geoNormal.x/max(geoNormal.y,
  0.05) - gx, 1, ... - gy))` drives Schlick Fresnel
  `fresnelF0 + (1 - fresnelF0)*(1 - N·V)^5` mapped by
  `smoothstep(fresnelMapLow, fresnelMapHigh, F) * fresnelWeight` toward
  `fresnelSkyColor` (before foam/glint; weight 0 disables); foam = MAX of the
  shore band (`shoreT + shoreFoamNoiseOffset*(shoreNoise - 0.5)` ramp, kept
  unfaded for a clean waterline) and the crest foam
  (`smoothstep(crestFoamLow, crestFoamHigh, waveH) * smoothstep(crestFoamBreakLow,
  crestFoamBreakHigh, crestNoise)`, distance faded) mixed with `foamMix`;
  finally a single glint mix after foam:
  `clamp((glintNoise - glintNoiseLow)/(glintNoiseHigh - glintNoiseLow), 0, 1)
  * smoothstep(glintWaveLow, glintWaveHigh, waveH) * lodFade` toward
  `glintColor`. Crest glow, soft/sharp lines, caustic, crest foam and glint
  all multiply the distance envelope `lodFade = 1 - smoothstep(lodStart,
  lodEnd, length((worldPosition - cameraWorld).xz))`. Output multiplies the
  linear material color, applies the shared emissive-pulse helper and writes
  opaque alpha 1. GPU material uniform
  (`MeshWaterSurfaceMaterialUniforms`) is 960 bytes: 3 base `float4`, each of
  the 5 geometry waves as `float4 (k, dirX, dirZ, omega)` +
  `float4 (amplitude, phase0, 0, 0)` at offsets 48..192, each of the 6 ripple
  waves as `float4 (k, dirX, dirZ, omega)` + `float4 (amplitude, phase0,
  phaseNoiseWeight, lineWeight)` at 208..384, the 64 block scalars packed in
  order into `scalars0..15` at 400..656, and the 19 palette colors at
  656..960 (alphas written `1.0`).
- **Grass ground (`kind = 4`):** opaquely samples the material texture at
  `uv + uvScroll`. Let `p = world.xz`, `u = dot(p, W)`,
  `phase = 1.3 * u - 1.2566371 * t` (5 s loop),
  `wave01 = 0.5 * sin(phase) + 0.5`,
  `bandMask = easeRamp(wave01, 0.55, 0.95)`,
  `gust = mix(0.55, 1.0, clamp((noiseFBM(vec3(p.x, p.y, 0) * 0.85; detail 1,
  roughness 0.5) - 0.3) / 0.4, 0, 1))`, `band = bandMask * gust`,
  `mult = mix(1, bandColor.rgb, band)`, and outputs linear
  `material.color.rgb * texture.rgb * mult` (vertex color is not used), alpha
  opaque `1.0`, plus optional emissive pulse. Uses the stylized vertex shader
  for world position/gated time. GPU material uniform
  (`MeshGrassGroundMaterialUniforms`) is 64 bytes: `color` (0), `uvScroll`
  (16), `emissivePulse` (32), `bandColor` (48).
- **Grass blades (`kind = 5`):** opaque untextured vertex-color blades. The v3
  vertex layout still carries normal/UV/style bytes: `style.x` encodes the
  blade height in metres as a normalized `u8 / 255` value in `0...1` m;
  `style.y` encodes wind weight/fade (`u8 / 255`, where `0` is treated as the
  default weight `1.0`); `style.z`/`style.w` are unused (write 0). Vertex
  colors hold the baked root-to-tip gradient. Vertex wind uses the rest world
  position `rest = worldModel * position`:
  `restPhase = 2.4106779 * rest.x + 0.9739771 * rest.z` (= `2.6 * dot(rest.xz,
  W)`), `phase = restPhase - 2.5132742 * t` (= `-0.8π・t`, 2.5 s period),
  `wave(φ) = sin(φ) + 0.30 * sin(2.3 * φ + 1.7)`,
  `bend(φ) = (wave(φ) + 1) / 2` (unclamped), and
  `offset = (bend(phase) - bend(restPhase)) * 7.0 * heightMetres * 0.055 *
  windWeight`; local XZ is displaced along `W` by `offset * (Wx, Wz)` so
  `t = 0` is exactly the authored rest pose. The fragment multiplies vertex
  color by a subtle world-space
  `shade = mix(0.92, 1.04, clamp((noiseFBM(worldPosition * 9.0; detail 1,
  roughness 0.5) - 0.35) / 0.30, 0, 1))` and linear material `color.rgb`, plus
  the optional emissive pulse; alpha is opaque `1.0`. GPU material uniform
  (`MeshGrassBladesMaterialUniforms`) is 48 bytes: `color` (0), `uvScroll`
  (16), `emissivePulse` (32).
- **Lawn (legacy shell lawn):** the submesh is drawn with
  `instanceCount = shellCount`; the vertex shader extrudes each shell along
  the vertex normal by `shellHeight * (instanceID + 1) / shellCount`, samples
  the tileable RGBA grass texture at `uv * tileScale + uvScroll`, blends
  `rootColor -> tipColor` from the lowest to the highest shell, multiplies
  alpha by `mix(1, topDensity, gradient)` and discards below `alphaCutoff`.
  Wind weight is `pow(heightFraction, windHeightWeight)` with world-position
  phase and `sin(t * speed + spatial) - sin(spatial)`, so gated `t = 0` is the
  rest pose. GPU material uniform is 128 bytes.
- **GPU layouts:** v3 kinds use the v2 40-byte CPU vertex layout (80-byte GPU
  vertex) and the 176-byte per-eye stylized uniforms (`viewProjectionModel`,
  `worldModel`, `cameraWorld`, `lightDirection`, `timeParams`); unlit keeps
  the 48-byte GPU vertex, 96-byte legacy uniforms and 48-byte material
  uniform. Material uniform strides: stylized 176, water 368, water_surface
  960, lawn 128,
  grass_ground 64, grass_blades 48. All Mesh shaders use
  `[[amplification_id]]` only and never emit render-target/viewport indices.

## GMSL v4 custom material programs

`version == 4` keeps the v3 header, 40-byte vertex record, index/submesh/
texture tables and all built-in kind blocks byte-for-byte. It adds one
material kind:

| `kind` | Name | Block bytes | Texture |
|---:|---|---:|---|
| `0xFF` | `custom` | variable (see below) | optional |

### v4 custom material record

The v3 base material record is unchanged: `flags` u16, `kind` u8 (`0xFF`),
`reserved` u8 (must be 0), linear RGBA `color` 4×f32, `textureIndex` i32, and
the optional 2×f32 `uvScrollVelocity` when header flag bit 1 is set. The
custom block follows immediately:

| Size | Type | Field | Notes |
|---:|---|---|---|
| 2 | `u16` | `programIDLength` | 1...256 UTF-8 bytes |
| N | bytes | `programID` | UTF-8, matching `[A-Za-z0-9._:-]+` |
| 4 | `u32` | `payloadLength` | 0...65536 bytes |
| M | bytes | `payload` | opaque; interpreted by the registered app program |

Semantics:

- `kind = 0xFF` is valid only in v4; v3 decoders reject it.
- Only `custom` materials may carry `programID`/`payload`; built-in kinds
  carry neither.
- Material `flags` keep the same bit meanings and additive+alpha rejection.
  Custom materials may be opaque, alpha-blended or additive; the app program
  decides whether that matches its shader output. `emissive` still drives the
  optional pulse flag available to the program.
- `textureIndex` is optional (`-1` or a valid texture-table reference). The
  referenced texture is loaded and bound at fragment texture/sampler 0 when
  present; otherwise the package's white fallback is bound.
- The package validates framing, bounds, identifier syntax and references; it
  treats `payload` as opaque and delegates semantic validation to the
  registered `GaussianSplatMeshMaterialProgram` with the same `programID`.
  An unregistered or rejecting program causes that layer's GPU setup to fail
  and be omitted without stopping other layers or the renderer.
- Runtime programs declare a vertex layout (`.legacyUnlit` 48-byte or `.styled`
  80-byte), vertex/fragment function names in an app-supplied `MTLLibrary`,
  and a `0...4096`-byte material uniform block. Standard eye uniforms are
  bound at vertex buffer 1; material bytes are bound at vertex buffer 2 and
  fragment buffer 0; shaders read per-eye values through
  `[[amplification_id]]`.

GMSL v1–v3 decoding and rendering are unchanged.

## Optional vertex sway block (v1 only)

Present only when header flag bit 2 (`hasVertexSway`) is set in a v1 file, at
the very end of the file. Four `f32` values in this order:

| Field | Notes |
|---|---|
| `amplitude` | metres, finite, ≥ 0 |
| `frequency` | radians per metre, finite, ≥ 0 |
| `speed` | radians per second, finite |
| `phase` | radians, finite |

Suggested shader displacement (renderer detail, not part of validation):
offset XZ by
`sin(time * speed + (position.x + position.z) * frequency + phase) * amplitude * weight`,
where `weight` is derived from UV.y (`0` at rooted base, `1` at tip) so anchored
geometry stays planted. When bit 2 is clear, `GaussianSplatMeshLayer.vertexSway` is
`nil`.

## Runtime animation gating and emissive pulse

Animation gating and emissive pulse are renderer registration/config features,
not GMSL v1 binary fields:

- `GaussianSplatRenderConfiguration.meshAnimation.isEnabled` (default `true`)
  gates Mesh-layer time. When `false`, UV scroll, vertex sway and emissive
  pulse all receive `t = 0`; splats/effects/post keep running normally.
- `GaussianSplatMeshLayerRegistration.emissivePulse` optionally takes a
  `GaussianSplatMeshEmissivePulse(amplitude:frequencyHz:phase:)`, validated to
  `amplitude in 0...1`, `frequencyHz >= 0` and finite `phase` (non-finite
  values become `0`). Only `.emissive` materials are affected; linear RGB is
  scaled by `max(1 + amplitude * sin(2π * frequencyHz * t + phase), 0)`
  before premultiplication. Alpha and blending are unchanged, `nil` leaves
  output unchanged, and `phase == 0` gives a neutral baseline of `1.0` when
  frozen at `t = 0`.

The legacy Mesh material GPU uniform is 48 bytes (`color`, `uvScroll`, and
`emissivePulse` with amplitude, phase angle and emissive flag). GMSL v2/v3/v4
layers use the 80-byte stylized vertex, 176-byte per-eye uniform (view/model
matrices, camera position, world light direction, gated time) and per-kind
material uniforms: stylized 176 bytes, water 368 bytes, water_surface 960
bytes, legacy shell-lawn 128
bytes, grass_ground 64 bytes, grass_blades 48 bytes.
`GaussianMeshGPUFormat.validateLayout()` checks all strides and every field
offset at setup.

## Errors

`GaussianSplatMeshLayer.load` throws `GaussianSplatMeshLayerError` with:

- `.fileReadFailed(detail)` — file missing/unreadable at the URL seam.
- `.invalidMagic(found)` — first four bytes are not `GMSL`.
- `.unsupportedVersion(version)` — version is not `1`, `2`, `3` or `4`.
- `.truncated(offset, needed, available)` — header or any section shorter than
  declared; checked before allocating arrays.
- `.invalidData(detail)` — reserved bits set, non-finite floats, out-of-range
  color/alpha, misaligned or non-partitioning submeshes, invalid wrap mode,
  trailing bytes, etc.
- `.invalidIndex(detail)` — index buffer references a vertex ≥ `vertexCount`.
- `.invalidReference(detail)` — submesh/material texture or material references
  out of range, invalid texture path, empty texture path, or an out-of-range
  texture index passed to `validatedTextureURL`.
- `.missingTexture(path)` — referenced texture file not found (only with
  `textureBaseURL` or `validateTexturesExist(relativeTo:)`).
- `.textureEscapesBaseURL(path)` — a texture path resolves through symlinks to
  a target outside its `textureBaseURL` directory.
- `.fileTooLarge(bytes)` — file exceeds `maximumFileSizeBytes` (512 MiB),
  checked from filesystem metadata before reading.

## Python packer sketch

```python
import struct

def u16(v): return struct.pack('<H', v)
def u32(v): return struct.pack('<I', v)
def f32(v): return struct.pack('<f', v)

def pack_gmsl(vertices, indices, submeshes, materials, textures, sway=None):
    """vertices: [(x,y,z,u,v,rgba_bytes_or_None)]
       submeshes: [(index_offset, index_count, material_index)]
       materials: [(flags, (r,g,b,a), texture_index, (scroll_u, scroll_v) or None)]
       textures: [(path, wrap_u, wrap_v)]"""
    has_colors = any(v[5] is not None for v in vertices)
    has_scroll = any(m[3] is not None for m in materials)
    flags = (1 if has_colors else 0) | (2 if has_scroll else 0) | (4 if sway else 0)
    out = bytearray(b'GMSL')
    out += u16(1) + u16(flags)
    out += u32(len(vertices)) + u32(len(indices)) + u32(len(materials))
    out += u32(len(textures)) + u32(len(submeshes))
    for x, y, z, u, v, rgba in vertices:
        out += f32(x) + f32(y) + f32(z) + f32(u) + f32(v)
        if has_colors:
            out += bytes(rgba or (255, 255, 255, 255))
    for i in indices:
        out += u32(i)
    for offset, count, material in submeshes:
        out += u32(offset) + u32(count) + u32(material)
    for mflags, (r, g, b, a), tex, scroll in materials:
        out += u16(mflags) + u16(0)
        out += f32(r) + f32(g) + f32(b) + f32(a)
        out += struct.pack('<i', tex)
        if has_scroll:
            out += f32(scroll[0] if scroll else 0) + f32(scroll[1] if scroll else 0)
    for path, wrap_u, wrap_v in textures:
        raw = path.encode('utf-8')
        out += u16(len(raw)) + raw + u16((wrap_u & 3) | ((wrap_v & 3) << 2))
    if sway:
        out += f32(sway['amplitude']) + f32(sway['frequency'])
        out += f32(sway['speed']) + f32(sway['phase'])
    return bytes(out)
```

Export determinism: emit vertices/indices/submeshes/materials/textures in a
stable order (e.g. sorted collection/material names), write textures with
linear-space vertex/material values and sRGB image files, and compute the same
partition order every run so asset checksums are reproducible.

## Versioning

Any change to the byte layout, flag meanings or record sizes requires a new
`version` value and a corresponding decoder update. Version 1, 2, 3 and 4
decoders reject unknown versions rather than guessing. Header/material/texture/style
reserved bits are reserved for forward-compatible flag additions only within a
version when explicitly documented; currently they must be zero. v1 assets
remain readable and render through the legacy unlit mesh shader; v2 assets
render through the built-in stylized mesh shader (`cel`/`rim`/`alpha-test`/
`wind`) selected by material style flags; v3 assets dispatch on each
material's explicit kind (`unlit`/`stylized`/`water`/`lawn`/`grass_ground`/
`grass_blades`/`water_surface`) to the matching built-in shader branch. The
v3 `water` parameter block is the v21 five-layer procedural layout (320
bytes) and the v3 `water_surface` block is the v22 animated-lake layout
(880 bytes, one required tileable RGBA noise texture), both defined above;
legacy shell-lawn stays readable at 76 bytes. v4 keeps all v3 built-in kinds
byte-for-byte and adds `kind = 0xFF` custom materials (`programID` +
opaque `payload`) resolved by an app-registered material program; see "GMSL
v4 custom material programs".
