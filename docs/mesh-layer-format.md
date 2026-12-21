# GMSL v1/v2/v3 — Mesh Layer Binary Format

`GMSL` ("Gaussian Mesh Layer") is the package's versioned, deterministic,
lightweight runtime format for generic environment mesh layers. It is designed
for offline export (Blender/Python scripts) and one-shot loading into
`GaussianSplatMeshLayer`:

```swift
let layer = try GaussianSplatMeshLayer.load(from: assetURL, textureBaseURL: resourceRoot)
```

- File extension: `.gmsl`
- Magic: ASCII `GMSL` (`47 4D 53 4C`)
- Version: `1` (unlit layers), `2` (stylized v2 layers) or `3` (explicit
  material kinds); all are little-endian `UInt16`. See "GMSL v2 stylized
  extension" and "GMSL v3 explicit material kinds" below.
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

In v2 and v3, vertex records are fixed 40 bytes (position + normal + UV + color
+ style weights), the legacy sway block is not present, and header flag bit 2
must be 0. v2 follows every material record with a fixed 112-byte style record;
v3 adds an explicit `kind` byte and a kind-dependent fixed parameter block
(see "GMSL v3 explicit material kinds").

## Header (28 bytes)

| Offset | Size | Type | Field | Notes |
|---:|---:|---|---|---|
| 0 | 4 | bytes | `magic` | `"GMSL"` |
| 4 | 2 | `u16` | `version` | `1`, `2` or `3`; other values return `.unsupportedVersion` |
| 6 | 2 | `u16` | `flags` | bit 0 `hasVertexColors`, bit 1 `hasUVScroll`, bit 2 `hasVertexSway` (v1 only); in v2/v3 bit 0 must be set, bit 2 and bits 3–15 must be 0 |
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
| 2 | 1 | `u8` | `kind` | `0` unlit, `1` stylized, `2` water, `3` lawn; other values rejected |
| 3 | 1 | `u8` | `reserved` | must be 0 |
| 4 | 16 | 4 × `f32` | `color` | linear RGBA; RGB finite ≥ 0, A finite in `0...1` |
| 20 | 4 | `i32` | `textureIndex` | `-1` or `0 <= index < textureCount` |
| 24 | 8 | 2 × `f32` | `uvScrollVelocity` | present only when header flag bit 1 is set; finite |

The kind parameter block follows immediately (offset 24 without UV scroll, 32
with UV scroll):

- **`kind = 0` unlit** — 0-byte block. Any valid blend flags. Renders through
  the base unlit pipeline (`meshLayerVertex`/`meshLayerFragment`: multiply +
  emissive-pulse path; no cel/rim/alpha-test/wind).
- **`kind = 1` stylized** — 112-byte block, byte-for-byte identical to the v2
  style record above (`style flags/reserved`, cel thresholds and colors, rim
  color/params, alpha cutoff, wind params). Validation matches v2, including
  alpha-test being mutually exclusive with `alpha`/`additive` blend flags.
- **`kind = 2` water** — 120-byte block. `alpha` and `additive` blend flags
  must be clear (opaque water); texture optional. All floats finite:
  - `0`: `rippleScaleA` (2 × `f32`, each > 0)
  - `8`: `rippleScaleB` (2 × `f32`, each > 0)
  - `16`: `flowA` (2 × `f32`, UV/s, finite)
  - `24`: `flowB` (2 × `f32`, UV/s, finite; must oppose `flowA`, i.e.
    `flowA.x * flowB.x + flowA.y * flowB.y < 0`)
  - `32`: `bandFrequency` (`f32`, > 0)
  - `36`: `bandSharpness` (`f32`, ≥ 0)
  - `40`: `rippleContrast` (`f32`, `0...1`)
  - `44`: `shallowStrength` (`f32`, ≥ 0)
  - `48`: `nearGrazing` (`f32`, `0...1`)
  - `52`: `farGrazing` (`f32`, `0...1`, strictly > `nearGrazing`)
  - `56`, `72`, `88`, `104`: `nearColor`, `farColor`, `bandColor`,
    `shallowColor` (4 × `f32` each; RGB finite ≥ 0, A finite unused — write 1)
- **`kind = 3` lawn** — 76-byte block. `alpha` and `additive` blend flags must
  be clear (alpha-test cutout opaque) and `textureIndex` must be `>= 0`. All
  floats finite:
  - `0`: `shellCount` (`u32`, `1...8`; expected 4)
  - `4`: `shellHeight` (`f32`, metres, > 0; expected 0.22)
  - `8`: `alphaCutoff` (`f32`, `0...1`)
  - `12`, `28`: `rootColor`, `tipColor` (4 × `f32` each; RGB ≥ 0, A unused)
  - `44`: `tileScale` (2 × `f32`, each > 0)
  - `52`: `windParams` (4 × `f32`: amplitude ≥ 0, frequency ≥ 0, speed finite,
    phase finite)
  - `68`: `windHeightWeight` (`f32`, ≥ 0)
  - `72`: `topDensity` (`f32`, `0...1`)

### v3 shader behavior and GPU layouts

- **Per-material dispatch:** every GMSL v3 material selects its pipeline
  explicitly from its `kind` byte — `unlit` through the base unlit pipeline
  (`meshLayerVertex`/`meshLayerFragment`, legacy GPU vertex/uniform layout),
  `stylized` through `meshLayerStylizedVertex`/`meshLayerStylizedFragment`,
  `water` through the stylized vertex + `meshLayerWaterFragment`, and `lawn`
  through `meshLayerLawnVertex`/`meshLayerLawnFragment`. Mixed v3 layers (for
  example `lawn` + `stylized` submeshes, or `unlit` + `stylized`) choose the
  pipeline, vertex buffer layout and uniform layout per submesh material; v1
  layers stay on the unlit path and v2 layers on the stylized path.
- **Water:** opaque; `ramp = clamp((grazing - nearGrazing) /
  (farGrazing - nearGrazing), 0, 1)` where `grazing = 1 - saturate(dot(N, V))`,
  `rampColor = mix(nearColor, farColor, ramp)`. Two cel ripple layers sample
  `uv * rippleScaleA + flowA * t` and `uv * rippleScaleB + flowB * t` using the
  gated Mesh time `t` (`t = 0` is the authored static pose). Ripple bands tint
  by `bandColor * rippleContrast`; baked shore/shallow brightening adds
  `shallowColor * shallowStrength * vertexColor.a` (no scene-depth binding, no
  planar reflection, no vertex waves). GPU material uniform is 176 bytes.
- **Lawn:** the submesh is drawn with `instanceCount = shellCount`; the vertex
  shader extrudes each shell along the vertex normal by
  `shellHeight * (instanceID + 1) / shellCount`, samples the tileable RGBA
  grass texture at `uv * tileScale + uvScroll`, blends `rootColor -> tipColor`
  from the lowest to the highest shell, multiplies alpha by
  `mix(1, topDensity, gradient)` and discards below `alphaCutoff`. Wind weight
  is `pow(heightFraction, windHeightWeight)` with world-position phase and
  `sin(t * speed + spatial) - sin(spatial)`, so gated `t = 0` is the rest pose.
  GPU material uniform is 128 bytes.
- Both v3 kinds use the v2 40-byte vertex layout (80-byte GPU vertex) and the
  176-byte per-eye stylized uniforms; all Mesh shaders use
  `[[amplification_id]]` only and never emit render-target/viewport indices.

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
`emissivePulse` with amplitude, phase angle and emissive flag). GMSL v2/v3
layers use the 80-byte stylized vertex, 176-byte per-eye uniform (view/model
matrices, camera position, world light direction, gated time) and 176-byte
style material uniform; GMSL v3 water uses a 176-byte material uniform and
shell-lawn a 128-byte material uniform. `GaussianMeshGPUFormat.validateLayout()`
checks all strides at setup.

## Errors

`GaussianSplatMeshLayer.load` throws `GaussianSplatMeshLayerError` with:

- `.fileReadFailed(detail)` — file missing/unreadable at the URL seam.
- `.invalidMagic(found)` — first four bytes are not `GMSL`.
- `.unsupportedVersion(version)` — version is not `1`, `2` or `3`.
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
`version` value and a corresponding decoder update. Version 1, 2 and 3 decoders
reject unknown versions rather than guessing. Header/material/texture/style
reserved bits are reserved for forward-compatible flag additions only within a
version when explicitly documented; currently they must be zero. v1 assets
remain readable and render through the legacy unlit mesh shader; v2 assets
render through the built-in stylized mesh shader (`cel`/`rim`/`alpha-test`/
`wind`) selected by material style flags; v3 assets dispatch on each
material's explicit kind (`unlit`/`stylized`/`water`/`lawn`) to the matching
built-in shader branch.
