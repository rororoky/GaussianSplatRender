# GaussianSplatRender

Self-contained visionOS Gaussian-splat renderer built on **Compositor Services +
Metal**. It does not use RealityKit. The package owns scene loading, the
streaming LOD cut, CPU sort, Metal buffers, compositor loop and shaders, so it
can be upgraded without changing the app modules that consume it.

- Location: `~/Development/GaussianSplatRender`
- Version: `0.1.0`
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

## What lives here

| Area | Files |
|---|---|
| RAD container/decoding | `RADTypes.swift`, `RADBinary.swift`, `SplatArchive.swift` |
| PLY loading | `SplatPLYSource.swift` |
| Streaming/LOD/sort | `SplatStreamer.swift`, `SplatSort.swift` |
| Metal loop/compositor | `GaussianSplatRenderer.swift`, `GaussianSplatShaders.metal` |
| Session/config/navigation | `GaussianSplatViewerModel.swift`, `SplatViewSettings.swift`, `SplatNavigation.swift` |
| Diagnostics | `SplatLog.swift`, `SplatStats.swift` |
| Public facade | `GaussianSplatRenderAPI.swift`, `GaussianSplatCompositorContent.swift` |

The RAD container helpers are duplicated inside this package on purpose: the
renderer can then be upgraded and versioned without depending on the streaming
engine's private modules. The streaming engine keeps its own copy.

## Shaders

`GaussianSplatShaders.metal` is compiled by SwiftPM into `default.metallib` inside
the package resource bundle. The renderer loads it with
`device.makeDefaultLibrary(bundle: Bundle.module)`. The app product embeds
`GaussianSplatRender_GaussianSplatRender.bundle`; no manual shader copying is required.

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
