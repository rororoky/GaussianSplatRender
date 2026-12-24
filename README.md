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

Generic environment mesh layers load from the single-version `GMSL` v1 binary
(`.gmsl`, documented in [`docs/mesh-layer-format.md`](docs/mesh-layer-format.md)):

```swift
let layer = try GaussianSplatMeshLayer.load(from: assetURL, textureBaseURL: resourceRoot)
// layer.version, .vertexLayout, .vertexStride, .vertices / .rawVertexData,
// .indices, .submeshes, .materials, .textures, .bounds
```

GMSL v1 is a generic container: it stores counts, a vertex layout (`standard`
40-byte position/normal/UV/color/style records, or `custom(stride:)` opaque raw
vertex bytes uploaded verbatim), triangle indices, contiguous multi-material
submeshes, generic material program records and a relative-path texture table
with wrap modes. Each material record carries `programID`, an opaque bounded
`payload` (up to 64 KiB), ordered `textureBindings` (up to 16 textures, slot 0
is the base), linear RGBA `color`, UV `scrollVelocity`, an `emissive` flag, and
per-material `blendMode` (opaque/alpha/additive), `cullMode`
(none/back/front) and `depthMode` (stage-order/test-no-write/test-write).
There is no per-format built-in kind switch in the container. Seven built-in
program IDs are frozen compatibility payload schemas (`gaussian.unlit`,
`gaussian.stylized`, `gaussian.water`, `gaussian.water_surface`,
`gaussian.lawn`, `gaussian.grass_ground`, `gaussian.grass_blades`); any other
`programID` belongs to an app-registered material program. Historical GMSL
v2/v3/v4 files are no longer accepted; format evolution edits v1 in place
until a package-level capability (for example skeletal binding/skinning)
requires a new version. Malformed, truncated, wrong-version or bad-reference
inputs throw typed `GaussianSplatMeshLayerError` values. Texture paths are
resolved relative to `textureBaseURL` with symlink resolution and
root-containment validation; `.gmsl` files larger than
`GaussianSplatMeshLayer.maximumFileSizeBytes` (512 MiB) are rejected before
reading.

### Mesh material programs

The mesh shader families live behind a material-program seam
(`GaussianMeshMaterialProgram` + `GaussianMeshMaterialProgramRegistry`). One
program owns the linked vertex/fragment entry points, GPU vertex layout,
material-payload validation, pipeline construction and per-frame uniform
binding. The package ships seven frozen built-in programs (`gaussian.unlit`,
`gaussian.stylized`, `gaussian.water`, `gaussian.water_surface`,
`gaussian.lawn`, `gaussian.grass_ground`, `gaussian.grass_blades`) and resolves
every material by its generic `programID`; other IDs resolve to app programs.
The frame encoder and mesh resource builder iterate layers and submeshes
without switching on the family, and build pipelines only for programs used by
the loaded composition.

Apps can register their own programs before opening the immersive space:

```swift
final class OpticalArtProgram: GaussianSplatMeshMaterialProgram {
    let identifier = "app.optical_art"          // matches GMSL material programID
    let vertexLayout: GaussianSplatMeshMaterialVertexLayout = .standard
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

A material selects the program by its generic `programID` and passes its opaque
`payload` to the app. `.standard` consumes the 80-byte GPU vertex expanded from
the layer's canonical 40-byte record; `.custom(stride:)` consumes raw layer
vertex bytes verbatim (the layer must declare the same custom stride). The
package binds the standard eye uniform buffer at vertex buffer 1 (176-byte
`MeshStylizedUniformsArray` per eye), every material texture binding and
sampler at fragment slots starting at 0 (empty bindings fall back to white at
slot 0), per-material blend/cull/depth state, and the program's zeroed
material bytes at vertex buffer 2 and fragment buffer 0. `encodeAdditionalBindings`
can bind extra app resources. Programs receive `prepare` once per render
session, `validate` during layer setup, per-draw encode callbacks, and
`teardown` when the session ends. Shaders must select per-eye uniforms with
`[[amplification_id]]` and must not emit render-target/viewport indices.
Registration changes take effect on the next immersive space open.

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
  foreground effects/overlays -> HUD. Stages are never depth-interleaved.
  Each material applies its own `cullMode` and `depthMode`; the default
  `stageOrder` mode draws with the portal stencil compare-equal depth state
  without writing depth, so the constant depth proxy stays intact in both the
  direct and offscreen post scene passes. `testNoWrite` / `testWrite` depth
  modes test against (and optionally write) the current depth attachment.
- **Materials:** base colour is linear
  `texture (sRGB -> linear) * vertex color * material color`; `alpha` is
  `texture.a * vertex.a * material.a`. `blendMode` selects opaque (destination
  alpha forced to `1`), alpha (premultiplied `(rgb * alpha, alpha)` with
  standard alpha blending) or additive (RGB source factor one / destination one
  with destination alpha unchanged so alpha scales additive RGB). Materials are
  dispatched by generic `programID`. `gaussian.unlit` outputs the base colour
  unlit. The frozen built-in `gaussian.stylized` shader keeps the baked base colour
  and uses cel shading from one scene key light
  (`GaussianSplatRenderConfiguration.meshStyle.lightDirection`, scene-local
  unit vector toward the light), per-vertex spherical/weighted normals, rim
  light, alpha-test discard (no blending; mutually exclusive with alpha/
  additive), and low-amplitude vertex wind gated by Mesh animation time.
  `gaussian.unlit` uses the base unlit pipeline
  (`meshLayerVertex`/`meshLayerFragment`), `gaussian.stylized` uses the
  stylized shader, `gaussian.water` uses the opaque built-in v21
  water shader (pure procedural, view-independent: radial concentric ripples
  around `origin` in render/world space (same space as shaded `worldPosition`;
  the Hero-aligned viewport is local XZ `(0, 0)`) spread outward with
  `r - speed*t`, angular irregularity `sin(3*theta+0.7)`, and near-to-far
  `rippleFade` 14...48 m into a calm 0.40 baseline; `shoreT` from vertex alpha
  drives a five-stop L1 depth gradient, static L1b lakebed mottle, L2 additive
  crest lines, static L4 cyan/blue-white glints mixed twice around L5
  shore/crest foam, fragment discard where `shoreT > alphaCutoff`, wave
  constant defaults `K=10.5`, `CURV=0.70`, `SPEED=0.3590392`; no texture,
  scene-depth binding, Fresnel, planar reflection or vertex waves),
  `gaussian.lawn` keeps the legacy
  shell-lawn shader (`shellCount` instanced shells extruded along vertex
  normals by `shellHeight * (instanceID + 1) / shellCount`, same tileable RGBA
  grass texture with alpha-test cutout, `rootColor -> tipColor` gradient,
  density falloff toward the top shell, and gated Mesh-time wind whose weight
  rises with shell height and is exactly the rest pose at `t = 0`),
  `gaussian.grass_ground` uses the textured wind-band shader (texture * wind-band
  `mix(1, bandColor.rgb, band)` * material color, `phase = 1.3 * dot(world.xz,
  W) - t * 1.2566371`, FBM gust modulation, gated Mesh time), and
  `gaussian.grass_blades` uses the untextured opaque vertex-color blade shader
  (vertex style `x` carries blade height in metres, style `y` wind weight
  `0 = 1.0`; vertex wind `phase = 2.6 * dot(restWorld.xz, W) - 0.8π・t`,
  `wave = sin(phase) + 0.30 * sin(2.3 * phase + 1.7)`, unclamped
  `bend = (wave + 1) / 2`, offset along `W = (bend(t) - bend(0)) * 7.0 *
  height * 0.055 * weight` so `t = 0` is the authored rest pose; fragment
  multiplies vertex color by world-space FBM shading at scale 9 and material
  color), and `gaussian.water_surface` uses the dedicated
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
  `scrollVelocity` offsets UVs by `velocity * frameTime`; each material
  program owns its vertex/fragment animation from the gated Mesh time uniform,
  payload and per-vertex attributes (the built-in shaders implement stylized
  wind, water flow, grass wind and water_surface waves; app programs receive
  `frame.time`).
- **Animation gating:** `GaussianSplatRenderConfiguration.meshAnimation`
  (`GaussianSplatMeshAnimationConfiguration`, `isEnabled` default `true`)
  gates all time-driven Mesh-layer animation. The renderer reads the current
  configuration snapshot every frame, so live
  `session.updateConfiguration { $0.meshAnimation.isEnabled = false }` works.
  When disabled, every Mesh layer receives a frozen animation time of `0`
  (UV scroll stops, stylized wind returns to its authored rest pose, water
  ripples hold the static `t = 0` authored pose, water_surface Gerstner waves,
  ripple phases and circular noise drifts freeze on the authored `t = 0` wave
  frame, grass_ground bands, grass_blades wind and shell-lawn wind rest, app
  programs receive `time = 0`, and an emissive pulse freezes at its phase). Splats,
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
light direction for the frozen built-in stylized shader and app programs; non-finite/zero vectors fall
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
try session.setMeshMaterialPrograms(materialPrograms) // app-supplied material programs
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
`ChunkedSplatIndex` 8 bytes, `GPUChunkInfo` 32 bytes). Built-in Mesh GPU
structs are validated the same way: the frozen legacy unlit vertex is 48 bytes
with 96-byte per-eye uniforms and a 48-byte material uniform; the frozen
stylized/standard layout expands the canonical 40-byte file vertex to an
80-byte GPU vertex with 176-byte per-eye uniforms and 176-byte style material
uniform; `gaussian.water` uses a 368-byte material uniform, `gaussian.water_surface`
a 960-byte uniform (waves, 64 scalars, 19 palette colors), `gaussian.grass_ground`
a 64-byte uniform, `gaussian.grass_blades` a 48-byte uniform, and `gaussian.lawn`
a 128-byte uniform with `instanceCount = shellCount` shell extrusion. App
programs receive the same per-eye standard uniform and choose their own
material-uniform layout (0...4096 bytes). All Mesh shaders select per-eye
uniforms with `[[amplification_id]]` and never emit render-target/viewport
indices.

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
RAD codec primitives and path-escape rejection, single-version GMSL v1
mesh-layer decoding/validation (standard and custom raw vertices, generic
material records, frozen built-in payloads), app material program lifecycle,
mesh stage composition/validation and GPU layout strides (including built-in
water/lawn uniforms and shader source constraints), quality governor behavior
and public configuration/post validation.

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
