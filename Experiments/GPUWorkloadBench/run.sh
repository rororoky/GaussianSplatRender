#!/bin/sh
# Build and run the GPU workload benchmark on macOS (Apple Silicon).
# Usage: Experiments/GPUWorkloadBench/run.sh [scene path] [budget ...]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SRC="$ROOT/Sources/GaussianSplatRender"
OUT="$HERE/.build"
mkdir -p "$OUT"
swiftc -O -swift-version 5 \
  -o "$OUT/gpu-workload-bench" \
  "$SRC/RADTypes.swift" \
  "$SRC/RADBinary.swift" \
  "$SRC/SplatArchive.swift" \
  "$SRC/SplatGPUData.swift" \
  "$SRC/SplatFrameSource.swift" \
  "$SRC/SplatSort.swift" \
  "$SRC/SplatStreamer.swift" \
  "$SRC/SplatPLYSource.swift" \
  "$SRC/SplatStats.swift" \
  "$HERE/main.swift" \
  -framework Metal -framework QuartzCore -framework Foundation -lz
exec "$OUT/gpu-workload-bench" "$@"
