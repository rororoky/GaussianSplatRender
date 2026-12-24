# GMSL v1 — Mesh Layer Binary Format

`GMSL` is the single-version generic binary container for one mesh layer. The
runtime decoder lives in `Sources/GaussianSplatCore/Loading/MeshLayerBinary.swift`;
the offline encoder/decoder lives in VisionSplatAR's
`scripts/asset-pipeline/gmsl.py`.

## Versioning policy

There is exactly one format version: **v1** (`version = 1`). Historical
versions v2/v3/v4 are removed and rejected. Ordinary material, shader,
pipeline-state and app-program evolution edits v1 in place; the format version
is bumped only when a package-level capability cannot be expressed in the
current container (for example skeletal binding/skinning).

All multi-byte integers and floats are little-endian. There is no padding.

## Container layout

```
header (36 bytes)
vertices      (vertexCount records; standard 40B each or custom raw bytes)
indices       (indexCount * u32)
submeshes     (submeshCount * 12 bytes)
materials     (materialCount variable-length generic records)
textures      (textureCount variable-length records)
```

### Header (36 bytes)

| Offset | Size | Type | Field | Meaning |
|---:|---:|---|---|---|
| 0 | 4 | bytes | `magic` | ASCII `GMSL` |
| 4 | 2 | `u16` | `version` | must be `1` |
| 6 | 2 | `u16` | `headerFlags` | must be `0` |
| 8 | 4 | `u32` | `vertexCount` | >= 1 |
| 12 | 4 | `u32` | `indexCount` | positive multiple of 3 |
| 16 | 4 | `u32` | `materialCount` | >= 1 |
| 20 | 4 | `u32` | `textureCount` | >= 0 |
| 24 | 4 | `u32` | `submeshCount` | >= 1 |
| 28 | 2 | `u16` | `vertexLayout` | `0` = standard 40-byte, `1` = custom raw |
| 30 | 2 | `u16` | `reserved` | must be `0` |
| 32 | 4 | `u32` | `vertexStride` | bytes per vertex |

`vertexLayout = 0` requires `vertexStride = 40`. `vertexLayout = 1` requires
`1 <= vertexStride <= 4096`. Any other layout/stride is rejected.

### Standard vertices (`vertexLayout = 0`)

Every vertex is the canonical 40-byte record:

| Offset | Type | Field |
|---:|---|---|
| 0 | `f32 x 3` | `position` (finite; asset space metres) |
| 12 | `f32 x 3` | `normal` (finite, non-zero length; normalized on input) |
| 24 | `f32 x 2` | `uv` (finite) |
| 32 | `u8 x 4` | `color`, normalized linear RGBA |
| 36 | `u8 x 4` | `style`, normalized per-vertex weights |

The package decodes every vertex and exposes `vertices` plus axis-aligned
`bounds`. GPU upload expands this record to the 80-byte GPU styled vertex
layout for `.standard` programs (`position, normal, uv, color, style`).

### Custom raw vertices (`vertexLayout = 1`)

The vertex section is `vertexCount * vertexStride` opaque bytes. The package
does not parse them or compute bounds (`bounds = 0`), and exposes them as
`GaussianSplatMeshLayer.rawVertexData`. The material program identifies the
layout; its shader defines the vertex struct. The layer is accepted only when
every submesh material program declares the matching
`GaussianSplatMeshMaterialVertexLayout.custom(stride:)`.

### Indices and submeshes

`indices` is a `u32` triangle list (`index < vertexCount`). Submeshes partition
the index list contiguously in table order (`indexOffset` starts at 0 and each
submesh starts where the previous ended); each range is non-empty and
triangle-aligned. Each submesh references a material index.

Submesh record (12 bytes): `indexOffset u32`, `indexCount u32`,
`materialIndex u32`.

## Generic material records

There is no built-in material-kind switch in the container. Every material is
a program record:

| Offset | Type | Field | Constraints |
|---:|---|---|---|
| 0 | `u16` | `flags` | bit 0 `emissive` (HDR color/output pulse); bits 1–15 must be 0 |
| 2 | `u8` | `blendMode` | `0` opaque, `1` alpha, `2` additive |
| 3 | `u8` | `cullMode` | `0` none, `1` back, `2` front |
| 4 | `u8` | `depthMode` | `0` stage-order, `1` test-no-write, `2` test-write |
| 5 | `u8` | `reserved` | must be `0` |
| 6 | `f32 x 4` | `color` | linear RGBA; RGB >= 0 (may exceed 1 for HDR), alpha in 0...1 |
| 22 | `f32 x 2` | `scrollVelocity` | UV units/second; finite; `(0, 0)` disables scroll |
| 30 | `u16` + bytes | `programID` | 1...256 UTF-8 bytes matching `[A-Za-z0-9._:-]+` |
| | `u32` + bytes | `payload` | 0...65536 opaque program bytes |
| | `u16` + `i32 x n` | `textureBindings` | `n <= 16`; each index references `textures` |

Blend modes select the pipeline variant (opaque, source-alpha, additive).
Cull mode is applied per draw. Depth modes are evaluated against the current
depth attachment (reverse-Z `greater` compare, same as the scene depth plane):

- `stageOrder`: always passes, never writes depth (default; preserves fixed
  stage ordering).
- `testNoWrite`: depth-tested, never writes.
- `testWrite`: depth-tested and writes depth.

`textureBindings` is ordered: slot 0 is the base texture, slots `1...n-1` are
additional textures. An empty list binds the package white fallback at slot 0.
A material's decoded convenience `textureIndex` is slot 0 (`nil` when empty).

## Texture records

| Offset | Type | Field |
|---:|---|---|
| 0 | `u16` | path byte length (> 0) |
| 2 | bytes | relative path: UTF-8, `/` separators, no absolute path, no `.`/`..`, no empty components, no NUL |
| | `u16` | `wrapFlags`: bits 0–1 U wrap, bits 2–3 V wrap; bits 4–15 must be 0 |

Wrap values: `0` clamp-to-edge, `1` repeat, `2` mirrored repeat (`3` invalid).

## Frozen built-in material programs

Until built-in materials migrate to app-supplied programs, the package ships
seven frozen built-in program IDs as compatibility debt. Their payload bytes
are the historical parameter block bytes, validated and decoded by the
package's internal built-in programs. New assets should continue to encode
them through `gmsl.builtin_encode_payload` / Blender export so existing layers
stay byte-consistent; do not extend these payload schemas.

| `programID` | Payload bytes | Payload block | Constraints |
|---|---:|---|---|
| `gaussian.unlit` | 0 | none | can be textured or untextured; any blend/cull/depth |
| `gaussian.stylized` | 112 | style block (flags, cel thresholds, 3 cel colors, rim color/strength/power, alpha cutoff, wind params) | style alpha-test excludes alpha/additive blend |
| `gaussian.water` | 320 | v21 procedural lake parameters | must be opaque |
| `gaussian.water_surface` | 880 | v22 lake: 5 geometry waves, 6 ripple waves, 64 scalars, 2 zero reserved floats, 19 RGB colors (alpha 1) | must be opaque; requires a base texture binding |
| `gaussian.lawn` | 76 | shell-lawn parameters | must be opaque; requires a base texture binding |
| `gaussian.grass_ground` | 16 | RGBA wind-band color (alpha must be 1.0) | must be opaque; requires a base texture binding |
| `gaussian.grass_blades` | 0 | none | must be opaque; must have no texture bindings |

Built-in block layouts remain the same as the package's structs
(`GaussianSplatMeshMaterialStyle`, `GaussianSplatMeshWaterParameters`,
`GaussianSplatMeshWaterSurfaceParameters`, `GaussianSplatMeshLawnParameters`,
`GaussianSplatMeshGrassGroundParameters`); see `GaussianSplatMeshLayer.swift`
for field definitions. The package still detects `kind` on decoded built-in
materials (`unlit`, `stylized`, ...), derived from `programID`; app programs
leave `kind == nil`.

## App-supplied material programs

Any other `programID` resolves to an app program registered with
`GaussianSplatMeshMaterialProgramRegistration` (via `MTLLibrary`). The package
never interprets that material's payload; it forwards the decoded material
(including `programID`, `payload`, `textureIndices`, `color`,
`blendMode`, `cullMode`, `depthMode`, `flags`) to the program:

- `GaussianSplatMeshMaterialProgram.vertexLayout`:
  - `.standard` — consumes the expanded 80-byte GPU styled vertex layout from
    a standard layer.
  - `.custom(stride:)` — consumes raw vertex bytes verbatim; the layer must
    declare the same custom stride.
- Per-draw standard bindings: eye uniforms at vertex buffer 1 (176-byte
  `MeshStylizedUniformsArray` for both `.standard` and `.custom`), ordered
  material textures/samplers at fragment slots starting at 0, zeroed material
  uniform buffer at vertex buffer 2 / fragment buffer 0 (stride <= 4096),
  then `encodeAdditionalBindings`.
- Validation (`validate(payload:material:)`) runs during layer setup and can
  reject a layer with a logged error.

See `README.md` for a registration example.

## Removal of historical versions

v1/v2/v3/v4 files from before this format are not accepted. The parser
rejects any `version != 1` with `unsupportedVersion`. Vertex sway, header
feature flags, per-material kind codes and kind-dependent fixed blocks are
gone; the corresponding data is represented by the generic vertex layouts,
material record fields and program payloads above.
