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

## Shaders

`GaussianSplatShaders.metal` is compiled by SwiftPM into `default.metallib` inside
the package resource bundle. The renderer loads it with
`device.makeDefaultLibrary(bundle: Bundle.module)`. The app product embeds
`GaussianSplatRender_GaussianSplatRender.bundle`; no manual shader copying is required.

## Performance and adaptive quality

Splat rendering in this package is fill-rate bound: the offscreen benchmark in
`Experiments/GPUWorkloadBench` measured the vertex stage at ~7-15% of the frame
at 700k-2M splats, while transparent fragment blending over quad coverage
dominates. Device measurements on Vision Pro showed the same thing at much
higher absolute cost: at the gallery's 2M preset the Release GPU frame time was
64-102 ms (~15-24 fps), while the CPU cut/sort/build path was only 14-22 ms.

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
