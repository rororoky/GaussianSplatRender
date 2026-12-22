# GaussianSplatRender

Self-contained visionOS Gaussian-splat renderer built on **Compositor Services +
Metal**. It does not use RealityKit. The package owns scene loading, the
streaming LOD cut, CPU sort, Metal buffers, the compositor loop, effect
injection and shaders, so it can be upgraded without changing the app modules
that consume it.

- Location: `~/Development/GaussianSplatRender`
- Version: `0.9.0`
- The app project references it as the local package `../GaussianSplatRender`.

Supported scene formats today:

- RAD (`.rad` + optional `.radc` siblings) with LOD tree streaming
- PLY (binary 3DGS, direct render without LOD)

`GaussianSplatScene` is format-tagged through an extensible
`GaussianSplatSceneFormat` value; new containers can be added by extending the
loader/source factory without changing `GaussianSplatRenderConfiguration` or
the renderer loop.

## Mesh layer assets

Generic environment mesh layers load from the versioned `GMSL` v1/v2/v3/v4 binary
(`.gmsl`, documented in [`docs/mesh-layer-format.md`](docs/mesh-layer-format.md)):

```swift
let layer = try GaussianSplatMeshLayer.load(from: assetURL, textureBaseURL: resourceRoot)
// layer.version, .vertices, .indices, .submeshes, .materials, .textures, .vertexSway, .bounds
```

v1 carries positions, UVs, optional linear RGBA vertex colors, triangle
indices, contiguous multi-material submeshes, a material table
(`unlit`, `emissive`/HDR, `additive`, `alpha` flags with linear RGBA color and
optional UV scroll), a relative-path texture table with wrap modes, and
optional vertex-sway parameters. v2 adds a vertex normal + style weights and a
112-byte stylized material record (`cel` three-tone ramp, `rim`, `alpha-test`
cutout, deterministic vertex `wind`) selected automatically by the built-in
stylized mesh shader; v1 layers keep their original unlit path. GMSL v3 keeps
the v2 40-byte vertex layout and explicit per-material `kind`
(`unlit`, `stylized`, `water`, `lawn`, `grass_ground`, `grass_blades`,
`water_surface`) with
fixed per-kind parameter blocks: stylized reuses the 112-byte v2 style record,
water carries the 320-byte v21 five-layer procedural lake block (14 RGBA
palette entries plus radial wave, lakebed, cyan/blue-white glint and foam
constants), legacy
lawn keeps its 76-byte shell block, grass_ground adds a 16-byte RGBA wind-band
tint, grass_blades has a zero-byte block (untextured vertex-color blade
carpet with baked blade height/style bytes), and water_surface carries the
880-byte v22 animated-lake block (5 Gerstner geometry waves, 6 ripple waves,
64 named scalars, 19 linear RGB colors) with a required single base texture —
the tileable RGBA noise texture. GMSL v4 keeps the v3 layout and adds the
`custom` material kind (`0xFF`) carrying an app-supplied `programID` and a
bounded opaque payload (up to 64 KiB) for app-registered material programs.
Malformed, truncated,
unsupported-version or
bad-reference inputs throw typed `GaussianSplatMeshLayerError` values. Texture
paths are resolved relative to `textureBaseURL` with symlink resolution and
root-containment validation; `.gmsl` files larger than
`GaussianSplatMeshLayer.maximumFileSizeBytes` (512 MiB) are rejected before
reading.

### Mesh material programs

The built-in mesh shader families live behind a material-program seam
(`GaussianMeshMaterialProgram` + `GaussianMeshMaterialProgramRegistry`). One
program owns the linked vertex/fragment entry points, GPU vertex layout,
material-payload validation, pipeline construction and per-frame uniform
binding for its family (`unlit`, `stylized`, `water`, `water_surface`, `lawn`,
`grass_ground`, `grass_blades`). The frame encoder and mesh resource builder
iterate layers and submeshes without switching on the family, and build
pipelines only for programs used by the loaded composition.

Apps can register their own programs before opening the immersive space:

```swift
final class OpticalArtProgram: GaussianSplatMeshMaterialProgram {
    let identifier = "app.optical_art"          // matches GMSL v4 custom programID
    let vertexLayout: GaussianSplatMeshMaterialVertexLayout = .styled
    let vertexFunctionName = "opticalArtVertex"
    let fragmentFunctionName = "opticalArtFragment"
    let materialUniformStride = 16              // 0...4096 bytes

    func validate(payload: Data, material: GaussianSplatMeshMaterial) throws {
        guard payload.count == 4 else { throw MyError.badPayload }
    }

    func encodeMaterialUniform(
        payload: Data,
        material: GaussianSplatMeshMaterial,
        frame: GaussianSplatMeshMaterialProgramFrame,
        into buffer: UnsafeMutableRawBufferPointer
    ) {
        buffer.bindMemory(to: SIMD4<Float>.self)[0] = SIMD4<Float>(
            Float(payload.count), material.color.x, frame.time, frame.pulseAmplitude
        )
    }
}

let library = try device.makeDefaultLibrary(bundle: appBundle)
try session.setMeshMaterialPrograms([
    GaussianSplatMeshMaterialProgramRegistration(
        program: OpticalArtProgram(),
        library: library
    )
])
```

A GMSL v4 material with `kind = 0xFF` selects the program by `programID` and
passes its opaque `payload` to the app. The package binds the standard eye
uniform buffer at vertex buffer 1 for the declared `vertexLayout` (`.styled`:
80-byte vertex at buffer 0 plus the 176-byte `MeshStylizedUniformsArray` per
eye; `.legacyUnlit`: 48-byte vertex at buffer 0 plus the 96-byte
`MeshUniformsArray`), the base texture/sampler at fragment 0/0, and the
program's zeroed, 16-byte-aligned material bytes at vertex buffer 2 and
fragment buffer 0. `encodeAdditionalBindings` can bind extra app resources.
Programs receive `prepare` once per render session, `validate` during layer
setup, per-draw encode callbacks, and `teardown` when the session ends.
Shaders must select per-eye uniforms with `[[amplification_id]]` and must not
emit render-target/viewport indices. Registration changes take effect on the
next immersive space open.

### Staged mesh rendering

Mesh layers are generic: the package assigns no theme assets or paths. Load a
layer, choose its fixed stage, and register it on the session before opening
the immersive space:

```swift
let backgroundLayer = try GaussianSplatMeshLayerRegistration.load(
    from: backgroundURL,             // .gmsl
    stage: .background,              // far/background Mesh stage
    textureBaseURL: resourceRoot
)
let foregroundLayer = try GaussianSplatMeshLayerRegistration.load(
    from: foregroundURL,
    stage: .foreground,              // foreground Mesh stage
    textureBaseURL: resourceRoot,
    transform: foregroundTransform   // asset-local -> scene-local
)
let emissiveProp = try GaussianSplatMeshLayerRegistration.load(
    from: propURL,
    stage: .foreground,
    textureBaseURL: resourceRoot,
    transform: propTransform,
    emissivePulse: GaussianSplatMeshEmissivePulse( // optional, nil = unchanged
        amplitude: 0.25,             // clamped 0...1
        frequencyHz: 0.35,
        phase: 0                     // phase 0 = neutral baseline at t = 0
    )
)
try session.setMeshLayers([foregroundLayer, backgroundLayer, emissiveProp])
// resolved into fixed stage order
```

- **Fixed stage order:** `GaussianSplatSceneStage.drawOrder` is
  `backgroundMesh -> subjectSplat -> foregroundMesh -> overlay -> hud`.
  `GaussianSplatSceneComposition` resolves registrations in any input order
  into that order, preserving registration order within a stage. It rejects
  empty names, non-finite transforms and textured layers without a
  `textureBaseURL`. `GaussianSplatSession.setMeshLayers(_:)` validates and
  stores the composition and logs a concise registration summary; existing
  `GaussianSplatEffect` placement semantics are unchanged.
- **Draw order per pass:** constant depth plane -> background Mesh layers ->
  existing background effects -> unsplit scene-depth effects -> splat stream
  (interleaved with scene-depth effects) -> foreground Mesh layers ->
  foreground effects/overlays -> HUD. Stages are never depth-interleaved;
  Mesh layers are double-sided (`cullMode = .none`) and draw with the portal
  stencil compare-equal depth state without writing depth, so the constant
  depth proxy stays intact in both the direct and offscreen post scene passes.
- **Materials:** base colour is linear
  `texture (sRGB -> linear) * vertex color * material color`; `alpha` is
  `texture.a * vertex.a * material.a`. GMSL v1 outputs this base colour unlit
  (`opaque` forces destination alpha to `1`; `alpha` writes premultiplied
  `(rgb * alpha, alpha)` with standard alpha blending; `additive` writes
  premultiplied `(rgb * alpha, alpha)` with RGB source factor one / destination
  one and leaves destination alpha unchanged so alpha scales additive RGB;
  `additive` + `alpha` is rejected by the decoder). `unlit` is validated and
  reserved for v1 compatibility. GMSL v2 materials keep the baked base colour
  and use the built-in stylized shader: cel shading from one scene key light
  (`GaussianSplatRenderConfiguration.meshStyle.lightDirection`, scene-local
  unit vector toward the light), per-vertex spherical/weighted normals, rim
  light, alpha-test discard (no blending; mutually exclusive with alpha/
  additive), and low-amplitude vertex wind gated by Mesh animation time.
  GMSL v3 materials dispatch explicitly per material on `material.kind`:
  `unlit` uses the base unlit pipeline (`meshLayerVertex`/`meshLayerFragment`),
  `stylized` uses the stylized shader, `water` uses the opaque built-in v21
  water shader (pure procedural, view-independent: radial concentric ripples
  around `origin` in render/world space (same space as shaded `worldPosition`;
  the Hero-aligned viewport is local XZ `(0, 0)`) spread outward with
  `r - speed*t`, angular irregularity `sin(3*theta+0.7)`, and near-to-far
  `rippleFade` 14...48 m into a calm 0.40 baseline; `shoreT` from vertex alpha
  drives a five-stop L1 depth gradient, static L1b lakebed mottle, L2 additive
  crest lines, static L4 cyan/blue-white glints mixed twice around L5
  shore/crest foam, fragment discard where `shoreT > alphaCutoff`, wave
  constant defaults `K=10.5`, `CURV=0.70`, `SPEED=0.3590392`; no texture,
  scene-depth binding, Fresnel, planar reflection or vertex waves), `lawn`
  keeps the legacy
  shell-lawn shader (`shellCount` instanced shells extruded along vertex
  normals by `shellHeight * (instanceID + 1) / shellCount`, same tileable RGBA
  grass texture with alpha-test cutout, `rootColor -> tipColor` gradient,
  density falloff toward the top shell, and gated Mesh-time wind whose weight
  rises with shell height and is exactly the rest pose at `t = 0`),
  `grass_ground` uses the textured wind-band shader (texture * wind-band
  `mix(1, bandColor.rgb, band)` * material color, `phase = 1.3 * dot(world.xz,
  W) - t * 1.2566371`, FBM gust modulation, gated Mesh time), and
  `grass_blades` uses the untextured opaque vertex-color blade shader
  (vertex style `x` carries blade height in metres, style `y` wind weight
  `0 = 1.0`; vertex wind `phase = 2.6 * dot(restWorld.xz, W) - 0.8π・t`,
  `wave = sin(phase) + 0.30 * sin(2.3 * phase + 1.7)`, unclamped
  `bend = (wave + 1) / 2`, offset along `W = (bend(t) - bend(0)) * 7.0 *
  height * 0.055 * weight` so `t = 0` is the authored rest pose; fragment
  multiplies vertex color by world-space FBM shading at scale 9 and material
  color), and `water_surface` uses the dedicated
  `meshLayerWaterVertex`/`meshLayerWaterSurfaceFragment` pair (opaque, one
  required tileable RGBA noise texture, no UV scroll): the vertex stage sums
  5 shore-faded Gerstner geometry waves on aligned render-space XZ (phases
  `k*dot(restWorld.xz, D) - omega*t + phase0`, vertical and horizontal
  displacement centred on `y = 0` with no ground bias, analytic world-Y-up
  normal and normalized `waveH`) and the fragment stage evaluates every
  procedural field on the undisplaced rest XZ — 6 ripple waves with domain
  warp, B-channel phase noise and crest-line fields, the L1 depth gradient,
  gradient-wobbled lakebed mottle, shade bands, crest glow, soft/sharp crest
  lines, two drifted caustic contour fields, Schlick Fresnel toward
  `fresnelSkyColor` (before foam/glint, weight 0 disables), shore and crest
  foam, and a single waveH-gated glint — sampling the noise texture (R/G warp
  vector, B phase noise, A broad/break noise) at per-field scales with
  circular `2πt/5` drifts; `shoreT > alphaCutoff` discards, and crest
  glow/lines/caustic/crest foam/glint fade out over the `lodStart..lodEnd`
  distance envelope. RGB above
  `1.0` linear is passed through untouched for HDR emissive elements into HDR
  targets (`RGBA16Float` on device; simulator's native LDR color format clamps
  as expected).
- **Animation:** only configured parameters animate. Per-material
  `uvScrollVelocity` offsets UVs by `velocity * frameTime`; layer
  `vertexSway` offsets local XZ by
  `sin(time * speed + (x + z) * frequency + phase) * amplitude * weight`
  with `weight = clamp(uv.y, 0, 1)`.
- **Animation gating:** `GaussianSplatRenderConfiguration.meshAnimation`
  (`GaussianSplatMeshAnimationConfiguration`, `isEnabled` default `true`)
  gates all time-driven Mesh-layer animation. The renderer reads the current
  configuration snapshot every frame, so live
  `session.updateConfiguration { $0.meshAnimation.isEnabled = false }` works.
  When disabled, every Mesh layer receives a frozen animation time of `0`
  (UV scroll stops, v1 vertex sway evaluates its static `t = 0` pose, v2/v3
  stylized wind returns to its authored rest pose, v3 water ripples hold the
  static `t = 0` authored pose, v3 water_surface Gerstner waves, ripple phases
  and circular noise drifts freeze on the authored `t = 0` wave frame, v3
  grass_ground bands, grass_blades wind and
  shell-lawn wind rest, and an emissive pulse freezes at its phase). Splats,
  effects, post-processing and HUD keep their own animation time and are
  unaffected.
- **Emissive pulse:** optional per-registration
  `GaussianSplatMeshEmissivePulse` applies only to materials carrying the
  `.emissive` flag. Linear RGB is multiplied by
  `max(1 + amplitude * sin(2π * frequencyHz * t + phase), 0)` before any
  premultiplied-alpha multiplication; alpha and blend behavior are unchanged.
  `amplitude` is clamped to `0...1` (non-finite becomes `0`), `frequencyHz`
  is clamped to `>= 0` and `phase` is finite (non-finite values default to
  `0`); `GaussianSplatSceneComposition` normalizes the descriptor. The scale
  stays in `0...2`; with `phase == 0` the frozen `t = 0` baseline is exactly
  `1.0`, and `nil` (default) skips the pulse entirely so output is unchanged.
- **Layouts and residency:** layered/progressive draws use vertex
  amplification with `[[amplification_id]]` per-eye uniforms and never emit
  explicit render-target/viewport indices; dedicated/full-immersion draws
  each eye in its own pass. On device layered sessions all mesh buffers,
  textures and pipelines are added to the per-frame `MTLResidencySet`;
  simulator keeps skipping residency sets. Setup failures are logged once
  through the injected `SplatLogger`, reported through the renderer error
  callback / session error state, and the affected layer is omitted without
  stopping the renderer.

## Lightweight post-processing

Optional layered/progressive post is configured through
`GaussianSplatRenderConfiguration.post`
(`GaussianSplatPostConfiguration`, disabled by default). When disabled, no
post resources are created and the direct layered drawable path is used;
`GaussianSplatRenderConfiguration.validated()` clamps every tunable and
replaces non-finite values with defaults:

```swift
session.updateConfiguration {
    $0.post.isEnabled = true
    $0.post.exposure = 1.0            // clamped 0.1...4
    $0.post.bloomThreshold = 1.0      // clamped 0...8 (linear HDR)
    $0.post.bloomIntensity = 0.45     // clamped 0...3
    $0.post.contrast = 1.0            // clamped 0.5...2
    $0.post.saturation = 1.0          // clamped 0...2
    $0.post.fogDensity = 0.012        // clamped 0...0.2 per metre
    $0.post.fogColor = SIMD3(0.42, 0.48, 0.58) // linear RGB, clamped 0...4
}
```

- **Path:** layered/progressive frames render scene layers (`backgroundMesh`,
  effects, subject splats, foreground mesh and overlays) to per-eye offscreen
  colour/depth textures, run a three-level half/quarter/eighth-resolution
  bloom pyramid, then composite bloom + exposure + ACES-style tonemapping,
  contrast/saturation grading and view-distance fog back into the drawable.
  Dedicated/full-immersion layers stay on the direct path; requesting post
  there logs a one-time warning and is ignored.
- **Formats:** offscreen colour uses the layer's native colour format:
  `RGBA16Float` on device where available (HDR emissive layers above 1.0 feed
  bloom), falling back to the simulator's native LDR format. Scene colour,
  depth, stencil, bloom levels and post pipelines are sized and compiled for
  the same sample count and depth/stencil formats as the scene pipelines.
  MSAA textures are allocated once, owned by the post resources (combined
  depth/stencil formats alias one texture for both attachments), preferred
  `.memoryless` and excluded from residency; only non-memoryless resources are
  registered. The offscreen scene pass uses the same portal stencil compare
  value as the direct path and keeps the direct depth contract: with the
  constant depth proxy enabled, Mesh layers and splats do not write offscreen
  depth, so distance fog is evaluated at the proxy/focus-plane depth; with the
  proxy disabled, splats write per-pixel depth for fog. The compositor's
  constant depth proxy is still written into the drawable pass for
  late-latching.
- **Portal protocol:** the final composite owns the drawable render context
  (`addRenderContext`), draws the portal mask with `drawMaskOnStencilAttachment`
  (value/reference 200) with the drawable's rate map and logical viewports,
  resets viewports/amplification/depth state afterwards, then writes the depth
  proxy and HUD before `endEncoding(commandEncoder:)`; presentation is encoded
  by the renderer before `commit`. Fullscreen post shaders select per-eye slices
  with `[[amplification_id]]` and never emit render-target/viewport indices.
- **Foveation and fullscreen passes:** the offscreen scene pass attaches the
  drawable's rasterization rate map and renders in logical screen space, but
  its outputs are physical-layout textures. Bloom passes stay physical (no
  rate map, physical-size viewports) and read/write physical pixels one-to-one.
  The final composite/portal pass must attach the drawable's rate map and
  logical viewports: `drawMaskOnStencilAttachment` requires the encoder's rate
  map to match the drawable, and without it the portal stencil mask is
  rasterized in physical coordinates while the foveated content lives in
  logical screen coordinates, distorting and misaligning the portal edge
  between eyes (device-only; the simulator has no foveation). Under an
  attached rate map, fragment `[[position]]` is in physical target pixels while
  interpolated screen UV is in logical viewport coordinates: the composite
  shader samples the physical offscreen scene/depth/bloom textures at
  `position / physicalSize` and uses the logical UV for fog NDC.
- **HUD:** drawn directly into the drawable after the post composite, so bloom,
  tonemapping and fog do not soften or tint interface text.
- **Residency and diagnostics:** offscreen scene, depth/stencil, bloom textures
  and post pipelines join the per-frame layered `MTLResidencySet` on device
  (simulator keeps skipping residency sets). Setup logs one concise enabled
  summary (`workingFormat`, HDR flag, size, eyes, samples, bloom levels);
  failures are logged once via the injected logger and fall back to the direct
  layered path.

## Module layout

The package builds two targets:

| Target | Responsibility |
|---|---|
| `GaussianSplatCore` | Scene models, RAD/PLY/GMSL loaders and validation, GPU splat layout and buffers, radix index sort, streaming LOD cut, frame publisher, placement math, quality governor, thread-safe stats/logger. Uses `package` access and has no Compositor/SwiftUI/ARKit/CommandLine dependency. |
| `GaussianSplatRender` | Public app-facing API, session/configuration, Compositor Services + Metal renderer, effect host, pass encoder, CompositorContent, SwiftUI adapter, HUD and Metal shaders. Apps keep importing `GaussianSplatRender`. |

## Public interface

### Scene descriptor

`GaussianSplatScene` is the file interface. RAD construction reads the header
only; PLY scenes are validated/decoded when a render session loads them:

```swift
let rad = try GaussianSplatScene(radURL: radURL, rootURL: radURL.deletingLastPathComponent())
// rad.format == .rad, rad.summary.chunkCount / .supportsLOD / .hasExternalResources

let ply = GaussianSplatScene(plyURL: plyURL)
let auto = try GaussianSplatScene(contentsOf: fileURL) // .rad/.ply by extension
```

`GaussianSplatSceneSummary` exposes format-agnostic metadata:
`splatCount` (optional), `chunkCount`, `shDegree`, `supportsLOD`,
`hasExternalResources`.

### Configuration

`GaussianSplatRenderConfiguration` is a value type with grouped settings:

```swift
var configuration = GaussianSplatRenderConfiguration(
    quality: .init(
        detailBudget: 700_000,
        maxGaussianStdDev: 2.8284271,
        constantDepthProxy: true,
        adaptiveQuality: false,
        adaptiveBudget: false,
        frustumCullingEnabled: false,
        sortingMode: .radial
    ),
    compositor: .init(
        foveationEnabled: true,
        preferredLayout: .automatic, // .dedicated / .layered
        progressiveImmersion: false,
        timingWaitEnabled: true,
        reprojectionEnabled: true,
        renderQuality: nil,
        fixedCameraForDebug: false
    ),
    placement: .automatic // or .fixedInterior(eyeHeight: 1.6)
)
configuration = configuration.validated() // clamp/normalize
```

A convenience initializer keeps the common
`init(detailBudget:maxGaussianStdDev:constantDepthProxy:placement:)` form.
`validated()` centralizes bounds: detail budget `1...2_000_000`, Gaussian
standard deviation `1.5...2.8284271`, render quality `0.3...1.0`, fixed
interior eye height `0...5`. `meshAnimation` defaults to enabled; disable it
to freeze Mesh-layer animation at time `0`. `meshStyle`
(`GaussianSplatMeshStyleConfiguration`) holds the validated scene-local key
light direction for GMSL v2/v3/v4 stylized materials; non-finite/zero vectors fall
back to the default cool key direction.

The package does **not** read `CommandLine.arguments`. App launch/debug flags
(`--detail-budget`, `--adaptive`, `--frustum-cull`, `--sort-view-depth`,
`--no-foveation`, `--amplification` / `--no-amplification`, `--render-quality`,
`--no-timing-wait`, `--fixed-camera`, `--no-reprojection`, etc.) are parsed by
the host app and mapped into this configuration (see VisionSplatAR's
`SplatLaunchOptions`).

### Session

`GaussianSplatSession` is the runtime controller. It owns the loaded scene,
configuration, navigation, per-session stats, HUD overlay and effect snapshot:

```swift
let session = GaussianSplatSession(logging: appLogger) // logging optional; noop by default
let scene = try GaussianSplatScene(radURL: radURL)
session.load(scene, scopedURL: nil)
session.apply(configuration)
session.setEffects(effects)
try session.setMeshLayers(meshLayers) // fixed backgroundMesh -> foregroundMesh order
try session.setMeshMaterialPrograms(materialPrograms) // app-supplied GMSL v4 custom programs
```

Useful members:

- `session.navigation: GaussianSplatNavigationController` — lock-protected
  locomotion/height/turn command surface.
- `session.stats: GaussianSplatStats` — per-session diagnostics snapshots
  (`current()`, `reset()`), no global singleton.
- `session.hud: GaussianSplatHUDOverlay` — per-session head-following HUD
  texture/layout provider.
- `session.meshComposition` / `session.meshLayers` — validated Mesh-layer
  registrations resolved into fixed stage order; set through
  `setMeshLayers(_:)` or `setMeshComposition(_:)` before opening the space.
  The `GaussianSplatViewerModel` SwiftUI adapter mirrors these accessors and
  setters (`meshComposition`, `meshLayers`, `setMeshLayers(_:)`,
  `setMeshComposition(_:)`).
- `session.onUpdate` / `session.onRendererClosed` — main-actor change hooks.
- `session.updateConfiguration { $0.quality.detailBudget = ... }` — validated
  configuration mutation; settings are applied atomically.

`GaussianSplatViewerModel` is a thin `@MainActor ObservableObject` adapter for
SwiftUI. It mirrors scene name/status/error/space-open state, forwards mutation
methods to `session`, and keeps the existing `@EnvironmentObject` usage simple:

```swift
@StateObject private var viewer = GaussianSplatViewerModel(
    configuration: initialConfiguration,
    logging: SplatLog.shared
)

ImmersiveSpace(id: "GaussianSplatSpace") {
    GaussianSplatCompositorContent(session: viewer.session)
}
.immersionStyle(selection: .constant(.full), in: .full)
```

Progressive immersion is requested through configuration before opening:

```swift
viewer.updateConfiguration {
    $0.compositor.progressiveImmersion = true
}
ImmersiveSpace(id: "ProgressiveSpace") {
    GaussianSplatCompositorContent(session: viewer.session)
}
.immersionStyle(selection: .constant(.progressive), in: .progressive)
```

### Compositor layouts

`GaussianSplatCompositorContent` creates a `CompositorLayer` from the session's
configuration and starts the session-owned renderer when the layer attaches:

- Full immersion defaults to the dedicated per-eye two-pass layout; `.layered`
  opts into the amplified single-pass path.
- Progressive immersion uses `.layered`, the portal stencil mask, the layer's
  native color format (`RGBA16Float` on device), one sample and persistent
  per-drawable stencil textures registered with residency sets.
- `constantDepthProxy` should remain enabled for compositor late-latching
  reprojection.
- `fixedInterior(eyeHeight:)` maps scene-local metres to
  `world = scene-local + (0, -eyeHeight, 0)` without auto-fitting.

Progressive notes for host apps:

- Do not open another window (or manipulate the main window) immediately after
  `openImmersiveSpace` on device; wait or open auxiliary windows beforehand.
- All built-in shaders select per-eye uniforms with `[[amplification_id]]` and
  must not write `[[render_target_array_index]]` / `[[viewport_array_index]]`.

## Effects

`GaussianSplatEffect` receives a single prepared environment and a set of
thread-safe callbacks. All callbacks are serialized on the renderer thread.

```swift
public struct GaussianSplatEffectEnvironment: @unchecked Sendable {
    public let device: MTLDevice
    public let colorFormat: MTLPixelFormat
    public let depthFormat: MTLPixelFormat
    public let stencilFormat: MTLPixelFormat
    public let sampleCount: Int
    public let layout: GaussianSplatRenderLayout // kind/portal/foveation/eyeCount
}

public protocol GaussianSplatEffect: AnyObject {
    var placement: GaussianSplatEffectPlacement { get } // background / foreground / sceneDepth
    var depthSplitLocalPoint: SIMD3<Float>? { get }

    func prepare(environment: GaussianSplatEffectEnvironment) throws
    func encodeUpdate(commandBuffer: MTLCommandBuffer, frame: GaussianSplatFrameContext)
    func encodeDedicatedDraw(encoder: MTLRenderCommandEncoder, eye: GaussianSplatEyeContext)
    func encodeLayeredDraw(encoder: MTLRenderCommandEncoder, eyes: [GaussianSplatEyeContext])
    func teardown()
}
```

Defaults exist for `placement`, `depthSplitLocalPoint`, `prepare`, all draw
callbacks and `teardown`. Optional capabilities are separate protocols so
simple effects do not carry unused hooks:

- `GaussianSplatHighlightingEffect` — `splatHighlights(frame:)` world-space glow
  shells (up to 2 per frame in registration order).
- `GaussianSplatRevealEffect` — `splatReveal(frame:)` world-space visibility
  sphere (first valid sphere per frame).

Highlights and reveal spheres are evaluated per splat in the vertex shader,
work in dedicated and layered layouts, include streamed chunks automatically
and are shared by both eyes. Values are sanitized in the renderer; effects only
compute parameters and never inject shader code.

`.sceneDepth` effects split the sorted splat stream in both dedicated and
layered layouts. In a layered/progressive scene the effect must implement
`encodeLayeredDraw(encoder:eyes:)` and emit a vertex-amplified draw reading
`amplification_id`; the renderer preserves its viewport/amplification mapping
and resets splat state between split segments. Dedicated effects implement
`encodeDedicatedDraw(encoder:eye:)`. Effects are prepared before the first
frame; a failed `prepare` is logged, torn down and omitted from the active
effect list.

## Diagnostics and logging

- `GaussianSplatStats` is per-session; `GaussianSplatStatsSnapshot` exposes
  frame/GPU/update/wait timings, cut/sort/buffer build timings, splat counts,
  chunk residency, quality/budget governor state and mode flags.
- `GaussianSplatLogging` is an injected sink:

```swift
public enum GaussianSplatLogLevel: String, Sendable { case debug, info, warning, error }
public protocol GaussianSplatLogging: Sendable {
    func log(_ level: GaussianSplatLogLevel, _ message: String)
}
```

The package defaults to a no-op logger. VisionSplatAR supplies a file/console
logger through `GaussianSplatSession(logging:)` / `GaussianSplatViewerModel`.
The package itself performs no file I/O.

## Streaming LOD cut

RAD scenes are cut in two phases under a strict visible-splat budget:

1. **Global coarse cover.** A breadth-first frontier of
   `clamp(5% × budget, 4096, 32768)` nodes covers the whole scene regardless of
   view direction. Chunks that are not resident yet keep their parent in the
   cover until they decode, so a fast head turn always has coarse geometry in
   every direction.
2. **View-aware refinement.** The cover seeds a priority queue scored by
   viewport-weighted projected pixel size: `pixelRadius × visibilityWeight`.
   Viewport pixels get full priority with a mild foveal falloff (centre 1.0 to
   edge 0.6); off-screen nodes taper to 1% and nodes behind the camera get 1%,
   so they stop refining once their raw projected radius exceeds 100 px.
   `model × view × projection` is evaluated inline per node, and `pixelScale`
   uses the larger of the x/y projection scales from the rate-mapped render
   viewport (for example ~5087×4081 on Vision Pro, not the physical texture
   size). Nodes refine while the weighted size exceeds a distance-dependent
   pixel threshold: 1 px within 4 m, rising linearly by 0.5 px/m to a cap of
   80 px near 162 m. Distant background forest/sky therefore stops at merged
   coarse splats while the nearby subject keeps dense leaf detail. Children
   must fit the remaining budget and all child chunks must be resident; leaf
   children are emitted directly.

The queue uses 1024 size buckets (4 per float exponent, ~9% precision), a 5%
refinement hysteresis band evaluated against each node's distance threshold,
and a hard budget. Node radius uses `2 × mean(|scale axes|) × opacityRadius`,
matching gaussian-splat-lite's current RAD scoring.

`SplatStreamer` receives complete `SplatFrameRequest` values (camera, model,
budget, far-to-near depth split distances, sorting mode, frustum-culling flag).
It rebuilds the cut when the camera moves more than 5 cm, when the head turns
more than about 2° (forward dot below 0.9994), or when budget, scene model,
sorting mode or active split planes change. Builds are limited to roughly
12 Hz and pending requests keep only the latest request. Both RAD and PLY
sources share `SplatFramePublisher` for index-ring acquisition, 4-pass LSD
radix sort, scene-depth split counts and immutable `SplatFrame` construction.

Direct PLY scenes render every decoded splat (no LOD and no budget slicing);
they now also produce scene-depth split counts through the shared publisher.

## Shaders

`GaussianSplatShaders.metal` is compiled by SwiftPM into `default.metallib`
inside the package resource bundle. The renderer loads it with
`device.makeDefaultLibrary(bundle: Bundle.module)`. GPU structs are validated
against their Metal layout at resource creation (`SplatGPU` 36 bytes,
`ChunkedSplatIndex` 8 bytes, `GPUChunkInfo` 32 bytes). Legacy GMSL v1 Mesh GPU
structs are validated the same way: vertex 48 bytes, per-eye uniforms 96 bytes
(array 192 bytes) and material uniforms 48 bytes (`color`, `uvScroll`,
`emissivePulse`). GMSL v2/v3 stylized Mesh structs add an 80-byte vertex (the
v3 40-byte record uses the same GPU layout), 176-byte per-eye uniforms (array
352 bytes; model/world matrices, camera world, light direction and gated time),
and 176-byte style material uniform (`color`, `uvScroll`, `emissivePulse`,
flags, cel thresholds/colours, rim, wind). GMSL v3 water adds a 368-byte v21
water material uniform (`color`, `uvScroll`, `emissivePulse`, `params0..5`,
five L1 color stops, two lakebed colors, five crest colors, `goldColor` and
`foamColor`); v3 `water_surface` adds a 960-byte uniform (the 3 base fields,
each of the 5 Gerstner waves and 6 ripple waves as two `float4`, the 64 block
scalars packed in order into `scalars0..15`, and the 19 palette colors);
v3 `grass_ground` adds a 64-byte uniform (band color plus
stylized fields), v3 `grass_blades` uses a 48-byte uniform, and v3 lawn adds a
128-byte lawn material uniform (`color`, `uvScroll`, `emissivePulse`, shell
params, root/tip colors, tile scale/wind weight and wind params) and draws each
lawn submesh with `instanceCount = shellCount` for shell extrusion. All Mesh
shaders select per-eye uniforms with `[[amplification_id]]` and never emit
render-target/viewport indices.

## Performance and adaptive quality

Splat rendering in this package is fill-rate bound: the offscreen benchmark in
`Experiments/GPUWorkloadBench` measured the vertex stage at ~7-15% of the frame
at 700k-2M splats, while transparent fragment blending over quad coverage
dominates. With the view-aware tree cut and distance-scaled threshold, current
Vision Pro Release logs at the default 2M request facing the scene show
roughly 1.1-1.2M selected splats; the tree cut takes ~75-107 ms and frames run
at ~45-56 ms (~94-107 ms GPU, 18-22 fps). At 700k the budget binds earlier and
the frame cadence is substantially shorter (roughly 25-46 ms in earlier runs).
High-load frame intervals mean Compositor Services late-latching/reprojection
can briefly expose clear colour (black in full immersion) in newly visible
screen regions during fast camera motion until the next full frame completes;
that is a frame-latency effect, not a cut coverage miss.

`SplatQualityGovernor` is **opt-in** through
`quality.adaptiveQuality` / `quality.adaptiveBudget` (or both via
`--adaptive` in the host app). By default it is disabled, so the renderer
honours the requested detail budget and Gaussian settings exactly. When enabled
it has two stages driven by the frame overrun (`frameMS - waitMS`) and
`ProcessInfo.thermalState`:

1. Trim fragment coverage: lower effective `maxStdDev`, raise `minPixelRadius`,
   lower `preBlur`. Floor: ~2.0 stdDev / 1.75 px / 0.15 preBlur.
2. If quality is already at the floor and the frame still misses the
   compositor slot, reduce the effective LOD splat budget proportionally,
   with hysteresis, a 2.5 s settle cooldown, a 50k floor, and slow recovery
   when there is headroom. A user budget change preserves the current
   effective budget rather than spiking back to the requested maximum.

On Vision Pro, enabling the governor converged the default 2M request to
~104-140k effective splats at ~73-90 fps (11-13 ms frame) and thermal
nominal/fair.

## Building and testing

```sh
# Package (visionOS device generic)
xcodebuild -scheme GaussianSplatRender -configuration Release \
  -destination 'generic/platform=visionOS' build

# Unit tests (visionOS simulator)
xcodebuild -scheme GaussianSplatRender -configuration Debug \
  -destination 'platform=visionOS Simulator,id=<UDID>' test

# App
xcodebuild -project ../VisionSplatAR/VisionSplatAR.xcodeproj \
  -scheme VisionSplatAR -configuration Release \
  -destination 'generic/platform=visionOS' build
```

Tests cover radix sorting (serial and parallel), placement bounds/solver,
RAD codec primitives and path-escape rejection, GMSL v1/v2/v3/v4 mesh-layer
decoding and validation, mesh stage composition/validation and GPU layout
strides (including v3 water/lawn uniforms and shader source constraints),
quality governor behavior and public configuration/post validation.

## Adding it to another target

The project already links the product into the `VisionSplatAR` target. For a
new target:

```sh
xcrun xcodeproj pkg link GaussianSplatRender \
  --package GaussianSplatRender \
  --target <TargetName> \
  --project VisionSplatAR.xcodeproj
```

Then `import GaussianSplatRender` in that target. The public app-facing types
live in `GaussianSplatRender`; `GaussianSplatCore` is an implementation target
with `package`-level visibility and is not required in app imports.

## Upgrade contract

- Keep `GaussianSplatScene`, `GaussianSplatRenderConfiguration`,
  `GaussianSplatSession` (`load`/`apply`/`updateConfiguration`/`setEffects`),
  `GaussianSplatCompositorContent`, `GaussianSplatEffect` and
  `GaussianSplatViewerModel` source-compatible within the 0.9 API line.
- Renderer internals (RAD/PLY decoders, streamer, sort, placement solver,
  encoder, shaders) can change freely behind those types.
- The current verified device behavior is the constant-depth-proxy baseline;
  its toggle remains part of `GaussianSplatQualityConfiguration`.
