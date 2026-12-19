#!/bin/sh
# Build and run the GPU workload benchmark on macOS (Apple Silicon).
# Usage: Experiments/GPUWorkloadBench/run.sh [scene path] [budget ...]
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
SRC="$ROOT/Sources/GaussianSplatRender"
CORE="$ROOT/Sources/GaussianSplatCore"
OUT="$HERE/.build"
mkdir -p "$OUT"
swiftc -O -swift-version 5 \
  -o "$OUT/gpu-workload-bench" \
  -package-name gpu-workload-bench \
  "$CORE/Diagnostics/SplatLogger.swift" \
  "$CORE/Diagnostics/SplatStats.swift" \
  "$CORE/Loading/PLYLayout.swift" \
  "$CORE/Loading/RADBinary.swift" \
  "$CORE/Loading/RADTypes.swift" \
  "$CORE/Loading/SplatArchive.swift" \
  "$CORE/Loading/SplatPLYSource.swift" \
  "$CORE/Model/SplatBounds.swift" \
  "$CORE/Model/SplatFrameSource.swift" \
  "$CORE/Model/SplatGPUData.swift" \
  "$CORE/Model/SplatSort.swift" \
  "$CORE/Placement/SplatPlacementBoundsAnalyzer.swift" \
  "$CORE/Placement/SplatPlacementSolver.swift" \
  "$CORE/Quality/SplatQualityGovernor.swift" \
  "$CORE/Streaming/SplatFramePublisher.swift" \
  "$CORE/Streaming/SplatStreamer.swift" \
  "$HERE/main.swift" \
  -framework Metal -framework QuartzCore -framework Foundation -lz
exec "$OUT/gpu-workload-bench" "$@"
