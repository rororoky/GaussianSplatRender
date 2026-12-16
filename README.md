# GaussianSplatRender

Self-contained visionOS Gaussian-splat renderer built on **Compositor Services +
Metal**. It does not use RealityKit. The package owns scene loading, the
streaming LOD cut, CPU sort, Metal buffers, compositor loop and shaders, so it
can be upgraded without changing the app modules that consume it.

- Location: `~/Development/GaussianSplatRender`
- Version: `0.4.0`
- The app project references it as the local package `../GaussianSplatRender`.

Supported scene formats today:

- RAD (`.rad` + optional `.radc` siblings)
- PLY (binary 3DGS)

The public `GaussianSplatScene` is format-tagged, so SPZ, SOG and other
Gaussian-splat containers can be added as new `Kind` cases and loaders without
changing `GaussianSplatRenderConfiguration` or the renderer loop.

## Public interface

`GaussianSplatScene` is the file interface. It reads the RAD header only (no splat
payload) and describes either a `.rad` file plus its optional `.radc` folder,
or a direct `.ply` file:

```swift
let scene = try GaussianSplatScene(
    radURL: radURL,
    rootURL: radURL.deletingLastPathComponent()
)
// scene.hasExternalChunks / scene.chunkCount are available to the caller.

let ply = GaussianSplatScene(plyURL: plyURL)
```

`GaussianSplatRenderConfiguration` is the quality/runtime configuration:

```swift
let configuration = GaussianSplatRenderConfiguration(
    detailBudget: 700_000,
    maxGaussianStdDev: 2.8284271,
    constantDepthProxy: true
)
```

`GaussianSplatViewerModel` is the session controller. It owns the loaded scene, the
navigation state, the view settings and the space-open flag:

```swift
let model = GaussianSplatViewerModel()
model.load(scene, scopedURL: nil)
model.apply(configuration)
```

Inside an `ImmersiveSpace`, use the public compositor content:

```swift
ImmersiveSpace(id: "GaussianSplatSpace") {
    GaussianSplatCompositorContent(model: model)
}
.immersionStyle(selection: .constant(.full), in: .full)
```

The app-side window/controls/stats views are intentionally not part of this
package. They depend on the public API above and can be replaced independently.

## App-owned effects and per-splat highlights

`GaussianSplatEffect` is the app-owned injection interface used by
`GaussianSplatViewerModel.setEffects(_:)`. Besides drawing its own foreground,
background or scene-depth passes, an effect can optionally modulate individual
splats through a generic world-space highlight hook:

```swift
public extension GaussianSplatEffect {
    func splatHighlights(
        frame: GaussianSplatFrameContext
    ) -> [GaussianSplatHighlight] { [] }
}
```

`GaussianSplatHighlight` describes a spherical glow shell in world space:
`center`, `radius`, `width`, `intensity`, linear RGB `color`, `alphaBoost`,
and optional stripe parameters (`bandFrequency`, `bandPhase`, `bandStrength`).
The renderer sanitizes the values, uploads at most two highlights per frame in
effect registration order, and evaluates them per splat in the vertex shader.
Because the hook is part of the splat pass, it works in both dedicated and
layered amplification layouts, includes streamed chunks automatically, and is
shared by both eyes. Effects only compute parameters (for example a pulse
progress, radius and colour); they cannot inject shader code or touch renderer
resources. `splatHighlights(frame:)` runs on the renderer thread once per frame,
so app-side state must be synchronized.

An effect can also hide splats with a generic world-space visibility sphere:

```swift
func splatReveal(
    frame: GaussianSplatFrameContext
) -> GaussianSplatRevealSphere? // default: nil (all visible)
```

`GaussianSplatRevealSphere` carries a world-space `center`, `radius` and
`softness`. Splats whose centres are outside `radius` are culled in the vertex
shader; inside, opacity fades linearly across the inner band of width
`softness` ending at `radius` (radius 0 hides all splats, `softness` 0 is a
hard edge). The renderer sanitizes the values and uses the first valid sphere
per frame in effect registration order, shared by both eyes and compatible
with dedicated and layered layouts. The sphere and highlights are resolved
once per frame before splat uniforms are built; a zero-radius sphere or a
missing sphere adds no extra render pass. `GaussianSplatFrameContext` also
exposes `sceneBoundsMin` and `sceneBoundsMax`, the full axis-aligned bounds of
all splat centres (including far background shells outside the placement
bounds), so an effect can size a reveal sphere to cover the whole scene.

## What lives here

| Area | Files |
|---|---|
| RAD container/decoding | `RADTypes.swift`, `RADBinary.swift`, `SplatArchive.swift` |
| PLY loading | `SplatPLYSource.swift` |
| Streaming/LOD/sort | `SplatStreamer.swift`, `SplatSort.swift` |
| Metal loop/compositor | `GaussianSplatRenderer.swift`, `GaussianSplatShaders.metal` |
| Session/config/navigation | `GaussianSplatViewerModel.swift`, `SplatViewSettings.swift`, `SplatNavigation.swift` |
| Diagnostics | `SplatLog.swift`, `SplatStats.swift` |
| Public facade | `GaussianSplatRenderAPI.swift`, `GaussianSplatEffects.swift`, `GaussianSplatCompositorContent.swift` |

The RAD container helpers are duplicated inside this package on purpose: the
renderer can then be upgraded and versioned without depending on the streaming
engine's private modules. The streaming engine keeps its own copy.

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
   edge 0.6); off-screen nodes taper to 5% and nodes behind the camera get 5%.
   `model × view × projection` is evaluated inline per node, and `pixelScale`
   uses the larger of the x/y projection scales. Nodes refine while the
   weighted size exceeds 1 px, the children fit the remaining budget, and all
   child chunks are resident. Leaf children are emitted directly; the removed
   all-leaves fast path no longer bypasses view selection at high budgets.

The queue uses 1024 size buckets (4 per float exponent, ~9% precision), a 5%
refinement hysteresis band based on the previous cut, and a hard budget. Node
radius uses `2 × mean(|scale axes|) × opacityRadius`, matching
gaussian-splat-lite's current RAD scoring.

## Shaders

`GaussianSplatShaders.metal` is compiled by SwiftPM into `default.metallib` inside
the package resource bundle. The renderer loads it with
`device.makeDefaultLibrary(bundle: Bundle.module)`. The app product embeds
`GaussianSplatRender_GaussianSplatRender.bundle`; no manual shader copying is required.

## Performance and adaptive quality

Splat rendering in this package is fill-rate bound: the offscreen benchmark in
`Experiments/GPUWorkloadBench` measured the vertex stage at ~7-15% of the frame
at 700k-2M splats, while transparent fragment blending over quad coverage
dominates. With the view-aware tree cut, Vision Pro Release logs show roughly
25-46 ms frame intervals at 700k (43-81 ms GPU, 40-66 ms cut) and 56-107 ms
frame intervals at 2M (108-154 ms GPU, 140-175 ms tree cut, 9-20 fps).
High-load frame intervals mean Compositor Services late-latching/reprojection
can briefly expose clear colour (black in full immersion) in newly visible
screen regions during fast camera motion until the next full frame completes;
that is a frame-latency effect, not a cut coverage miss.

`SplatQualityGovernor` is **opt-in** (`--adaptive`, or selectively
`--adaptive-quality` / `--adaptive-budget`). By default it is disabled, so the
renderer honours the requested detail budget and user Gaussian settings
exactly. When enabled it has two stages driven by the frame overrun
(`frameMS - compositorWaitMS`) and `ProcessInfo.thermalState`:

1. Trim fragment coverage: lower effective `maxStdDev`, raise `minPixelRadius`,
   lower `preBlur`. Floor: ~2.0 stdDev / 1.75 px / 0.15 preBlur.
2. If quality is already at the floor and the frame still misses the
   compositor slot, reduce the effective LOD splat budget proportionally,
   with hysteresis, a 2.5 s settle cooldown, a 50k floor, and slow recovery
   when there is headroom. A user budget change preserves the current
   effective budget rather than spiking back to the requested maximum.

On Vision Pro, enabling the governor converged the default 2M request to
~104-140k effective splats at ~73-90 fps (11-13 ms frame) and thermal
nominal/fair. Use `--detail-budget=<n>` to force a requested budget. Other
device debug flags: `--fixed-camera` (ignores head tracking for repeatable A/B
runs), `--no-timing-wait`, `--frustum-cull` (off by default; the shader
early-out is cheaper), and `--render-quality=<0.3...1>` (lowers the layer
rasterization quality). The once-per-second log reports frame, GPU, source
update, compositor wait, build timings, requested/effective budget, budget
scale and effective quality parameters. See
`Experiments/GPUWorkloadBench/README.md` for measurements and ablation tools.

## Adding it to another target

The project already links the product into the `VisionSplatAR` target. For a
new target:

```sh
xcrun xcodeproj pkg link GaussianSplatRender \
  --package GaussianSplatRender \
  --target <TargetName> \
  --project VisionSplatAR.xcodeproj
```

Then `import GaussianSplatRender` in that target.

## Upgrade contract

- Keep `GaussianSplatScene`, `GaussianSplatRenderConfiguration`,
  `GaussianSplatViewerModel.load/apply/configuration`, and
  `GaussianSplatCompositorContent` source-compatible.
- Renderer internals (RAD/PLY decoders, streamer, sort, shaders) can change
  freely behind those types.
- The current verified device behaviour is the constant-depth-proxy baseline;
  its toggle remains part of `GaussianSplatRenderConfiguration`.
