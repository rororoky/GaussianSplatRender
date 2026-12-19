# GPU workload benchmark

A macOS offscreen harness that compiles the package's real `SplatArchive`,
`SplatStreamer`, `SplatIndexSorter`, `SplatPLYSource` and
`GaussianSplatShaders.metal`, then measures the CPU cut/sort path and the GPU
frame cost of the actual splat shader. It exists because the Apple Vision Pro
is not always connected to the build machine and on-device timing alone cannot
separate vertex, fragment, overdraw and build costs.

## Run

```sh
# CPU + GPU, default scene refined.rad and budgets 700k / 1.2M / 2M
Experiments/GPUWorkloadBench/run.sh

# One budget, shorter runs, 1830x1600 per eye
Experiments/GPUWorkloadBench/run.sh --size 1830x1600 --frames 4 2000000

# CPU only / GPU only
Experiments/GPUWorkloadBench/run.sh --cpu-only 700000 2000000
Experiments/GPUWorkloadBench/run.sh --gpu-only --frames 4 1200000

# Pick shader ablations or parameter overrides
Experiments/GPUWorkloadBench/run.sh --gpu-only --frames 5 \
  --variants baseline,vertex-only,frag-trivial+blend,maxStdDev=2.0,minPixelRadius=2

# Other scene (direct PLY path; run from the repo root)
Experiments/GPUWorkloadBench/run.sh --gpu-only \
  ../VisionSplatAR/VisionSplatAR/plant.ply
```

The GPU section interleaves every case with a baseline command buffer inside
the same round and reports the median `case / baseline` ratio. The M6 GPU clock
and power state drifts by ~2x during sustained offscreen load, so sequential
per-variant timings are unreliable; ratios cancel that drift.

## Reference measurements (MacBook Pro M6, 12-core GPU, 1830x1600 per eye,
## both eyes rendered into separate passes)

### `refined.rad` — 2,809,875 nodes, 2,000,000 leaves, 43 chunks, SH0

2M budget (`leafEntries` fast path, 2,000,000 visible splats), stable
interleaved run before the shader refactor:

| Case | GPU ms | ratio vs baseline |
|---|---:|---:|
| baseline | 27.43 | 1.000 |
| vertex-only (quads moved off-screen) | 2.51 | 0.091 |
| fragment trivial (constant colour, blend on) | 13.77 | 0.502 |
| fragment real, blending off | 28.64 | 1.044 |
| fragment no discard | 28.86 | 1.052 |
| fragment pass colour (no exp/discard) | 27.54 | 1.004 |
| fragment no exp | 26.54 | 0.968 |
| fragment normal-only (no wide kernel branch) | 26.69 | 0.973 |
| no sRGB pow (SH0) | 26.50 | 0.966 |
| maxStdDev = 2.2 | 23.08 | 0.841 |
| maxStdDev = 2.0 | 22.78 | 0.831 |
| maxStdDev = 1.8 | 20.71 | 0.755 |
| minPixelRadius = 2 | 23.47 | 0.856 |
| preBlur = 0 | 28.34 | 1.033 |
| combo (std 2.2, minPx 1.5, preBlur 0.15) | 21.17 | 0.772 |
| pre-culled (CPU removed behind/clip splats) | 26.97 | 0.983 |
| layered + vertex amplification (one pass) | 27.53 | 1.004 |

Interpretation:

- **Raster/fragment coverage dominates.** The vertex stage (projection,
  covariance, SH, colour) is only ~9% of the frame at 2M splats. Any fragment
  shader that emits a varying, semi-transparent colour costs ~2x a constant
  output; removing `exp`, `discard`, or the SH/wide-kernel code changes almost
  nothing (0.97-1.05). The expensive part is the per-fragment transparent blend
  over the rasterized quad area.
- **Quad area is the lever.** Gaussian support radius shrinks quad area as
  `maxStdDev²`: 2.828 -> 2.0 cuts GPU time by ~17-23% at high budgets. At
  lower/foveated resolutions `minPixelRadius` and `preBlur` matter much more:
  at 640x560 and 2M splats, `maxStdDev=2.0` was 0.66x, `minPixelRadius=2` was
  0.48x, `preBlur=0` was 0.71x (baseline 16.9 ms).
- **The budget is mostly synthetic overdraw.** At 2M budget the 2M leaf list
  covers the whole capture; 10% of splats are behind/outside the view, and at
  700k the 770k frontier contains ~20% hidden splats. CPU frustum culling
  removed those entries but added ~12 ms CPU per 770k cut (five sphere-plane
  tests per node) while the vertex shader already rejects them cheaply; the
  default is therefore culling off (`--frustum-cull` opts in for experiments).
- **Stereo configuration is not the bottleneck.** One layered pass with
  vertex amplification measured the same as two dedicated per-eye passes
  (ratio 1.004); keep the verified dedicated layout.
- **Mid-budget cuts have wide LOD kernels.** At 700k, ~25% of frame entries
  (29.6% of the shader-surviving subset) are merged coarse nodes with
  `shape > 0`; at 1.2M, ~15%. Removing the wide kernel path saves only ~3% at
  1.2M (0.967), so the extra coverage is the cost, not the `pow`.
- **Low-alpha splats are not an issue** on refined.rad: fewer than 20 splats
  of 2M fall below 16/255 opacity; raising `minAlpha` is ineffective there.
- **Direct PLY can be pathological.** `plant.ply` (51k splats, SH3) rendered in
  ~1.29 s per frame at 1830x1600 because a handful of giant Gaussians cover the
  screen many times: trivial fragment dropped it to 75 ms, and
  `maxStdDev=2.0` roughly halved it. Its cost is almost purely fill-rate.

1.2M budget pre-change baseline 23.4 ms; stable interleaved parameter run:
`maxStdDev=2.2` 0.828, `maxStdDev=2.0` 0.772, `minPixelRadius=1.5` 0.990,
no-wide-kernel 0.967.

### CPU cut/sort (streamer build thread)

| Budget | Visible splats | Before: total / cut / sort | After: total / cut* / sort |
|---|---:|---:|---:|
| 700k | 770,001 | 73.9 / 47.5 / 4.6 ms | 53.0 / 51.5 / 1.5 ms |
| 1.2M | 1,320,001 | 143.0 / 83.8 / 8.7 ms | 116.8 / 113.6 / 3.0 ms |
| 2M | 2,000,000 | 29.0 / 0 / 24.3 ms | 13.0-17.9 / 0 / 9.6-12.7 ms |

\* After the fused cut builder, `cut` includes entry packing and depth emission
that used to appear in the unlabelled remainder of `buildTotal`. Pure sort
microbenchmark dropped from 4.9/8.7/12.6 ms to 1.9/3.4/5.7-6.6 ms via parallel
radix scatter. At the 12 Hz build cadence, 1.2M still takes >83 ms on this CPU
and will be slower on Vision Pro's M2-class cores; a full traversal cost model
or GPU cut/sort is the next CPU step.

## What changed in the renderer based on these measurements

- `SplatQualityGovernor` watches `gpuMS` (completion-handler GPU time) and
  `ProcessInfo.ThermalState`, trimming `maxStdDev`, raising `minPixelRadius`,
  and lowering `preBlur` in closed-loop steps. It starts at full user quality,
  reaches the floor (~2.0 stdDev, 1.75 px min radius, 0.15 preBlur) in ~3 s
  under sustained overload, and recovers slowly with headroom. Measured
  combined reduction on M6: ~0.70x at 700k, ~0.77-0.80x at 2M. Disable with
  `--no-adaptive-quality`; thermal caps: serious 0.85, critical 0.72.
- Per-eye `viewModel`, `viewProjectionModel` and `linearA` are precomputed on
  the CPU and passed in uniforms; the vertex shader no longer does three 4x4
  multiplies plus a 3x3 multiply per vertex. SH0 base colour is converted
  sRGB->linear once at chunk decode, removing per-vertex `pow`.
- Large CPU builds use parallel radix hists/scatter and parallel leaf-depth
  fill; the tree cut fuses packing/depth emission into the heap loop and uses
  a value-type cut builder with model-column inline metrics. Optional
  conservative frustum culling is available behind `--frustum-cull`.
- Extended `SplatStats` and the once-per-second log with frame interval, source
  update time, clock wait time and effective governor parameters so a device
  capture shows whether a frame is GPU-bound (`gpu≈frame`), CPU-encode bound
  (`render≈frame`) or waiting on input (`wait`).

## On-device measurements (Vision Pro, Release build, `refined.rad` SH0)

The visibility-dependent view and thermal state make absolute on-device frame
times vary, so these were taken with `--fixed-camera` and `--no-timing-wait`
where noted. The app was built with the local VisionSplatAR project
(`xcodebuild ... -configuration Release`) and installed via `devicectl`.

- **CPU vs GPU**: at the 2M gallery preset, Release build reported
  `build=14-22 ms cut=0 sort=7-11 buffer=4-7` (CPU is fine; Debug was 678/359/
  273 ms) while `frame=60-80 ms` and `fps=12-24`. The splat renderer is
  GPU-bound on device too.
- **Splat budget scaling (fixed camera, full quality, no effects, no timing
  wait)**: 1k splats 7.3 ms, 50k 15.8 ms, 700k 35.6 ms, 2M 66.7 ms. The low
  budget has a higher coarse/wide-kernel fraction (46% at 50k, 0% at 2M), so
  cost does not scale purely linearly at the very low end.
- **Effects discovery**: the app's full-screen `StormCloudEffect` raymarch cost
  ~10.3 ms/frame by itself at 50k splats (frame 25.9 ms with storm vs 15.6 ms
  with `--no-storm`; petals/markers were ~0 ms). Its shader was optimized with
  an elevation early-out before the slab intersection/march, 4-6 raymarch
  steps instead of 8-12, and a single noise sample on reduced-quality steps.
- **Quality sweep with fixed view**: 700k splats at full quality was ~48 ms
  frame; the quality floor (`effStd=1.98 minPx=1.75 preBlur=0.15`) brought it to
  ~23 ms with the optimized storm.
- **Adaptive budget result** (opt-in with `--adaptive`; disabled by default so
  the requested budget is honoured unless requested): default 2M gallery launch
  with the governor enabled (normal head tracking, timing wait active)
  converged after ~10 s to an effective budget around 104-140k (from 2M),
  `frame=11.1-13.5 ms`, `fps=73-90`, thermal nominal/fair. The log shows
  `detail budget: <effective> (requested 2000000)` and `bscale=0.05-0.07`.
  Earlier iterations of the controller showed two pitfalls fixed here: total
  frame time includes the compositor timing wait (must use `frameMS - waitMS`
  as the load signal, otherwise a 45 Hz cadence looks like overload), and a
  budget change needs a settle cooldown with smoothed samples reset to avoid
  overshooting to the floor.
- **Useful device flags**: `--metal-auto` (app hook, enters gallery Metal viewer
  without a pinch), `--detail-budget=<n>`, `--fixed-camera`,
  `--no-timing-wait`, `--adaptive` / `--adaptive-quality` / `--adaptive-budget`
  (and `--no-adaptive-quality` / `--no-adaptive-budget`),
  `--no-effects`, `--no-storm`, `--render-quality=0.3...1`.

## Caveats

- Measurements are on an M6 MacBook Pro offscreen, not Vision Pro. The
  compositor's foveated rasterization rate map and 90 Hz cadence change
  absolute ms; the relative shares and parameter sensitivities are the useful
  signal. Vision Pro's GPU is slower per pixel, so the fill-bound share grows.
- Run the harness plugged in and preferably cool; sustained benchmark runs
  throttled the M6 by ~2x and the interleaved ratios were added for that reason.
- The visionOS app builds now that the optional `MetalToolchain` component is
  installed (`xcodebuild -downloadComponent MetalToolchain`); the Swift sources
  also type-check against the visionOS 27.3 SDK and the shaders compile at
  runtime through the macOS Metal compiler in this harness.
- The on-device results above include changes outside this package: the app's
  `StormCloudEffect` raymarch optimization and the `--metal-auto` /
  `--no-effects` / `--no-storm` test hooks in `VisionSplatAR/UI/ContentView.swift`.
