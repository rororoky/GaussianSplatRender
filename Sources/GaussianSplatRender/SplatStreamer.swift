/*
 Gaussian Splat viewer — streaming page selection and frame publication.

 The renderer calls `update(camera:)` every frame. The streamer coalesces and
 rate-limits those updates, selects a gaussian-splat-lite style LoD frontier
 under a splat budget, and publishes an immutable sorted index list plus a
 small chunk table. Splat payloads are decoded once into per-chunk Metal
 buffers and reused until evicted; camera motion never repacks or reallocates
 the splat arrays.
*/

import Foundation
import Metal
import QuartzCore
import simd

nonisolated struct SplatCamera: Sendable {
    /// World-space camera position.
    var position: SIMD3<Float>
    /// World-space forward direction (unit).
    var forward: SIMD3<Float>
    /// World -> view for the centre of the two eyes.
    var viewMatrix: simd_float4x4
    /// View -> clip for the centre of the two eyes.
    var projectionMatrix: simd_float4x4
    /// Approximate pixels per unit at one metre.
    var pixelScale: Float
    var viewportSize: SIMD2<Float>
}

/// Conservative view-frustum test in scene-local space. Each plane is from the
/// clipped-space inequalities with the same 1.3x NDC margin the vertex shader
/// uses, expanded by the node's bounding sphere. A node passes only when its
/// whole sphere may contribute on screen, so culling cannot remove visible
/// Gaussians.
nonisolated struct SplatFrustumCuller {
    /// node.radius only represents 2 sigma of the Gaussian support; the shader
    /// renders up to maxStdDev (2.828) sigma plus merged-kernel dilation. The
    /// worst case ratio is maxStdDev / 2 = 1.414, so 1.5 is conservative.
    static let radiusScale: Float = 1.5

    private let p0: SIMD4<Float>
    private let p1: SIMD4<Float>
    private let p2: SIMD4<Float>
    private let p3: SIMD4<Float>
    private let p4: SIMD4<Float>
    private let n0: Float
    private let n1: Float
    private let n2: Float
    private let n3: Float
    private let n4: Float

    init?(
        projection: simd_float4x4,
        view: simd_float4x4,
        model: simd_float4x4,
        margin: Float = 1.3
    ) {
        let m = projection * view * model
        func row(_ index: Int) -> SIMD4<Float> {
            SIMD4(
                m.columns.0[index],
                m.columns.1[index],
                m.columns.2[index],
                m.columns.3[index]
            )
        }
        let rx = row(0)
        let ry = row(1)
        let rw = row(3)
        let mx = rw * margin
        p0 = mx + rx
        p1 = mx - rx
        p2 = mx + ry
        p3 = mx - ry
        // w > 0 is the region in front of the camera for a perspective clip
        // matrix; the vertex shader culls clip.w <= 0 as well.
        p4 = rw
        func spatialLength(_ p: SIMD4<Float>) -> Float {
            let length = simd_length(SIMD3(p.x, p.y, p.z))
            return length.isFinite ? length : 0
        }
        n0 = spatialLength(p0)
        n1 = spatialLength(p1)
        n2 = spatialLength(p2)
        n3 = spatialLength(p3)
        n4 = spatialLength(p4)
        for plane in [p0, p1, p2, p3, p4] {
            if !plane.x.isFinite || !plane.y.isFinite
                || !plane.z.isFinite || !plane.w.isFinite {
                return nil
            }
        }
    }

    @inline(__always)
    func isOutside(center: SIMD3<Float>, radius: Float) -> Bool {
        let p = SIMD4<Float>(center.x, center.y, center.z, 1)
        func culled(_ plane: SIMD4<Float>, _ normalLength: Float) -> Bool {
            simd_dot(plane, p) + radius * normalLength < 0
        }
        return culled(p0, n0) || culled(p1, n1) || culled(p2, n2)
            || culled(p3, n3) || culled(p4, n4)
    }
}

/// Tunables for the view-aware LoD cut. Full priority inside the viewport
/// with a small foveal falloff so the viewed object refines first. Off-screen
/// and behind-camera nodes keep a 1% weight: with the 1 px refinement
/// threshold that bounds their raw projected radius to 100 px instead of the
/// 20 px produced by GSL's 5% floor, which otherwise spends hundreds of
/// thousands of frontier entries refining geometry the wearer cannot see.
/// Far geometry uses a coarser screen-space threshold: beyond 4 m the
/// threshold rises linearly to 80 px near 162 m, so background forest/sky
/// subtrees stop at merged coarse splats instead of expanding every leaf
/// while nodes within 4 m keep the 1 px detail threshold. The viewport is
/// the rate-mapped render target (~5087x4081 on Vision Pro), so the far cap
/// is larger than the physical display resolution.
private enum CutPriority {
    static let outsideWeight: Float = 0.01
    static let outsideTaper: Float = 0.5
    static let foveaEdgeWeight: Float = 0.6
    static let pixelThreshold: Float = 1.0
    static let farThresholdStart: Float = 4
    static let farThresholdSlope: Float = 0.5
    static let farThresholdMax: Float = 80
    static let hysteresis: Float = 0.05
    static let coarseFraction: Float = 0.05
    static let minimumCoarseSplats = 4096
    static let maximumCoarseSplats = 32768

    /// Refinement pixel threshold at a given view-space distance. Near nodes
    /// keep the base 1 px budget; distant nodes tolerate progressively larger
    /// projected sizes up to the cap.
    @inline(__always)
    static func threshold(atDistance distance: Float) -> Float {
        let ramp = 1 + max(0, distance - farThresholdStart) * farThresholdSlope
        return pixelThreshold * min(farThresholdMax, ramp)
    }
}

/// Per-build matrices and scale for projected-size scoring in object space.
private struct CutScoring {
    let viewModel: simd_float4x4
    let projection: simd_float4x4
    let modelScale: Float
    let pixelScale: Float
    let orthographic: Bool
}

nonisolated final class SplatStreamer: @unchecked Sendable {
    /// Constant-time priority buckets keyed by floor(log2(projected size)).
    /// A comparison heap costs O(log n) over millions of refinements and was
    /// the dominant build cost at high budgets. Four buckets per float
    /// exponent keep the largest-first refinement within ~9% of the true
    /// weighted priority at O(1) push/pop.
    private struct HeapItem {
        var node: Int32
        var prioritySquared: Float
        var distanceSquared: Float
    }

    private final class NodeHeap {
        private static let bucketCount = 1024
        private struct Bucket {
            var items: [HeapItem] = []
        }

        private var buckets = [Bucket](repeating: Bucket(), count: bucketCount)
        private var total = 0
        private var highest = -1

        var isEmpty: Bool { total == 0 }
        var count: Int { total }

        func reset() {
            for index in buckets.indices {
                buckets[index].items.removeAll(keepingCapacity: true)
            }
            total = 0
            highest = -1
        }

        func push(_ node: Int, prioritySquared: Float, distanceSquared: Float) {
            let bucket: Int
            if prioritySquared.isFinite, prioritySquared > 0 {
                let bits = prioritySquared.bitPattern
                let exponent = Int((bits >> 23) & 0xff) - 127
                let mantissa = Int((bits >> 21) & 0x3)
                let octave = max(0, min(255, exponent + 80))
                bucket = octave * 4 + mantissa
            } else if prioritySquared.isFinite {
                bucket = 0
            } else {
                bucket = Self.bucketCount - 1
            }
            buckets[bucket].items.append(HeapItem(
                node: Int32(node),
                prioritySquared: prioritySquared,
                distanceSquared: distanceSquared
            ))
            total += 1
            if bucket > highest { highest = bucket }
        }

        func pop() -> HeapItem? {
            while highest >= 0, buckets[highest].items.isEmpty {
                highest -= 1
            }
            guard highest >= 0 else { return nil }
            let item = buckets[highest].items.removeLast()
            total -= 1
            return item
        }
    }

    let archive: SplatArchive
    private let device: MTLDevice
    private var budget: Int
    private let buildQueue = DispatchQueue(
        label: "GaussianSplat.streamer",
        qos: .userInitiated
    )
    private let decodeQueue = DispatchQueue(
        label: "GaussianSplat.decode",
        qos: .userInitiated,
        attributes: .concurrent
    )
    private let prefetchQueue = DispatchQueue(
        label: "GaussianSplat.prefetch",
        qos: .utility
    )
    private let lock = NSLock()
    private var frame: SplatFrame?
    private var pendingCamera: SplatCamera?
    private var lastRequestedCamera: SplatCamera?
    private var lastBuildPosition = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
    private var lastBuildForward = SIMD3<Float>(0, 0, -1)
    /// Distances from the camera (far to near) at which `.sceneDepth` effects
    /// split the sorted splat list. Empty disables splitting.
    private var depthSplitDistances: [Float] = []
    private var lastBuildTime: CFTimeInterval = 0
    private var forceRebuild = true
    private var deferredRebuild = false
    private var isBuilding = false
    private var chunks: [Int: SplatChunkGPU] = [:]
    private var resident: Set<Int> = []
    private var activeChunks: Set<Int> = []
    private var lastUsed: [Int: Int] = [:]
    private var tick = 0
    private let cacheLimit: Int
    private var decoding: Set<Int> = []
    private var prefetchStarted = false
    private let maxConcurrentDecodes = 2
    private let indexRing: SplatIndexBufferRing
    private let sorter = SplatIndexSorter()
    private var cutEntries = [ChunkedSplatIndex]()
    private var cutDepths = [Float]()
    /// 5% refinement hysteresis: nodes expanded by the previous cut stay
    /// expanded while their weighted projected size is within the dead band.
    /// Only touched from the serial build queue.
    private var previousExpandedBits: [UInt64] = []
    private var currentExpandedBits: [UInt64] = []
    private let nodeHeap = NodeHeap()
    private let chunkBases: [Int]
    private let chunkCounts: [Int]
    /// Opt-in CPU frustum culling. Benchmarking showed the 5-plane sphere test
    /// costs ~12 ms per 770k-splat cut on the CPU while the vertex shader's
    /// early clip rejection already discards these splats for much less, so the
    /// default stays off. Pass `--frustum-cull` to experiment on device.
    private let frustumCullingEnabled = CommandLine.arguments.contains("--frustum-cull")

    /// A moving camera does not need a new cut and sort every display frame.
    /// 12 Hz is responsive for walk-in scenes and leaves the render thread and
    /// GPU the memory bandwidth they need.
    private let minimumBuildInterval: CFTimeInterval = 0.083
    private let moveThresholdSquared: Float = 0.05 * 0.05
    /// Rebuild the view-weighted cut once the head has turned about 2°.
    /// Smaller gaze shifts reuse the published frame while a still head
    /// never rebuilds; larger turns refresh the cut at the cadence above.
    private static let turnRebuildCosine: Float = 0.9994
    /// Radial distance is stable but not the true rasterization order.
    /// View-depth matches the perspective camera's back-to-front order.
    private let sortByViewDepth = CommandLine.arguments.contains("--sort-view-depth")

    init(archive: SplatArchive, device: MTLDevice, budget: Int = 220_000) {
        self.archive = archive
        self.device = device
        self.budget = max(1, budget)
        self.cacheLimit = min(archive.chunks.count, archive.maxSh == 0 ? 64 : 12)
        self.chunkBases = archive.chunks.map(\.base)
        self.chunkCounts = archive.chunks.map(\.count)
        self.indexRing = SplatIndexBufferRing(device: device)
    }

    func currentFrame() -> SplatFrame? {
        lock.lock()
        defer { lock.unlock() }
        return frame
    }

    func setBudget(_ value: Int) {
        lock.lock()
        budget = max(1, min(2_000_000, value))
        forceRebuild = true
        let camera = lastRequestedCamera
        lock.unlock()
        if let camera { update(camera: camera) }
    }

    private func currentBudget() -> Int {
        lock.lock()
        defer { lock.unlock() }
        return budget
    }

    func residentChunkCount() -> Int {
        lock.lock()
        defer { lock.unlock() }
        return resident.count
    }

    /// Load the coarse root before the first frame is requested, then start
    /// the background prefetch pass.
    func start() {
        buildQueue.async { [weak self] in
            guard let self else { return }
            _ = self.loadChunk(0)
            self.startPrefetch()
            self.lock.lock()
            self.forceRebuild = true
            let camera = self.lastRequestedCamera
            self.lock.unlock()
            if let camera { self.update(camera: camera) }
        }
    }

    /// Decode every chunk in the background for SH0 captures. Those chunks
    /// all fit in the cache, and prefetching removes the black holes that
    /// appear when the viewer turns toward a not-yet-decoded part of a scene.
    private func startPrefetch() {
        lock.lock()
        let canPrefetch = archive.maxSh == 0
            && !prefetchStarted
            && cacheLimit >= archive.chunks.count
        if canPrefetch { prefetchStarted = true }
        lock.unlock()
        guard canPrefetch else { return }

        prefetchQueue.async { [weak self] in
            guard let self else { return }
            var order: [(index: Int, distance: Float)] = []
            order.reserveCapacity(self.archive.chunks.count)
            for (index, chunk) in self.archive.chunks.enumerated() {
                let start = max(0, chunk.base)
                let end = min(self.archive.nodes.count, chunk.base + chunk.count)
                var center = SIMD3<Float>.zero
                if start < end {
                    let step = max(1, (end - start) / 16)
                    var count = 0
                    var i = start
                    while i < end {
                        center += self.archive.nodes[i].center
                        count += 1
                        i += step
                    }
                    if count > 0 { center /= Float(count) }
                }
                order.append((index, simd_distance(center, self.archive.center)))
            }
            order.sort { $0.distance < $1.distance }
            for entry in order {
                if self.loadChunk(entry.index) != nil {
                    self.noteChunkLoaded()
                }
            }
            SplatLog.write("prefetch finished: \(self.residentChunkCount()) chunks resident")
        }
    }

    /// Called from the render thread; coalesces camera updates and limits how
    /// often the cut/sort pipeline runs.
    func update(camera: SplatCamera) {
        lock.lock()
        lastRequestedCamera = camera
        let moved = simd_distance_squared(camera.position, lastBuildPosition)
            > moveThresholdSquared
        // The view-weighted cut changes with gaze even when the wearer stays
        // in place, so pure head rotation must rebuild it. Radial depth order
        // stays rotation-invariant unless `--sort-view-depth` is set; either
        // way the rebuild publishes the new frontier from the latest camera.
        let turned = simd_dot(camera.forward, lastBuildForward)
            < Self.turnRebuildCosine
        guard forceRebuild || deferredRebuild || moved || turned else {
            lock.unlock()
            return
        }
        let now = CACurrentMediaTime()
        guard now - lastBuildTime >= minimumBuildInterval else {
            lock.unlock()
            return
        }
        pendingCamera = camera
        if isBuilding {
            lock.unlock()
            return
        }
        isBuilding = true
        lock.unlock()

        buildQueue.async { [weak self] in
            guard let self else { return }
            self.drain()
        }
    }

    private func drain() {
        while true {
            lock.lock()
            let camera = pendingCamera
            pendingCamera = nil
            if camera == nil {
                isBuilding = false
                lock.unlock()
                return
            }
            lock.unlock()

            guard let camera else { return }
            build(camera: camera)
        }
    }

    private func noteChunkLoaded() {
        lock.lock()
        deferredRebuild = true
        let camera = lastRequestedCamera
        lock.unlock()
        if let camera { update(camera: camera) }
    }

    private struct CutResult {
        var missing: Set<Int>
        var usedChunks: [Int]
        var coarseCount: Int
        var leafCount: Int
    }

    /// Accumulates emitted frontier entries. Keeping this as a value type with
    /// mutating methods avoids boxing captured locals the way a nested closure
    /// would on the 1-2M-entry cut hot path.
    private struct CutBuilder {
        var entries: [ChunkedSplatIndex]
        var depths: [Float]
        var usedFlags: [Bool]
        var usedChunks: [Int] = []
        var coarseCount = 0
        var leafCount = 0
        var selectedCount = 0
        let chunkLookup: [SplatChunkGPU?]
        let chunkBases: [Int]
        let frustum: SplatFrustumCuller?

        init(
            entries: [ChunkedSplatIndex],
            depths: [Float],
            chunkCount: Int,
            chunkLookup: [SplatChunkGPU?],
            chunkBases: [Int],
            frustum: SplatFrustumCuller?
        ) {
            self.entries = entries
            self.depths = depths
            self.usedFlags = [Bool](repeating: false, count: chunkCount)
            self.usedChunks.reserveCapacity(min(chunkCount, 64))
            self.chunkLookup = chunkLookup
            self.chunkBases = chunkBases
            self.frustum = frustum
        }

        @inline(__always)
        mutating func emit(
            nodeIndex: Int,
            node: SplatNode,
            distanceSquared: Float,
            isCoarse: Bool
        ) {
            selectedCount += 1
            if let frustum, frustum.isOutside(
                center: node.center,
                radius: node.radius * SplatFrustumCuller.radiusScale
            ) {
                return
            }
            let chunkIndex = Int(node.chunkIndex)
            guard chunkIndex < chunkLookup.count,
                  let chunk = chunkLookup[chunkIndex],
                  chunkIndex < chunkBases.count else { return }
            let base = chunkBases[chunkIndex]
            guard nodeIndex >= base else { return }
            let local = nodeIndex - base
            guard local >= 0, local < chunk.count else { return }
            entries.append(ChunkedSplatIndex(
                chunkIndex: UInt16(chunkIndex),
                splatIndex: UInt32(local)
            ))
            depths.append(distanceSquared)
            if !usedFlags[chunkIndex] {
                usedFlags[chunkIndex] = true
                usedChunks.append(chunkIndex)
            }
            if isCoarse { coarseCount += 1 } else { leafCount += 1 }
        }
    }

    private func build(camera: SplatCamera) {
        lock.lock()
        tick &+= 1
        let buildTick = tick
        // Clear the triggers at the start of a build: anything that changes
        // while this build runs leaves its trigger set for the next pass.
        forceRebuild = false
        deferredRebuild = false
        let cache = chunks
        let budgetLimit = max(1, budget)
        let splitDistances = depthSplitDistances
        lock.unlock()

        let buildStart = CACurrentMediaTime()
        let model = sceneModel(camera: camera)

        let frustum = frustumCuller(camera: camera, model: model)
        let cut = selectCut(
            camera: camera,
            model: model,
            cache: cache,
            frustum: frustum,
            budget: budgetLimit
        )
        let cutMS = (CACurrentMediaTime() - buildStart) * 1000

        if !cut.missing.isEmpty {
            scheduleDecodes(for: cut.missing)
        }

        guard !cutEntries.isEmpty else {
            lock.lock()
            lastBuildTime = CACurrentMediaTime()
            lock.unlock()
            return
        }

        cutEntries.withUnsafeBufferPointer { entries in
            cutDepths.withUnsafeBufferPointer { depths in
                publish(
                    entries: entries.baseAddress!,
                    depths: depths.baseAddress!,
                    count: cutEntries.count,
                    cache: cache,
                    usedChunks: cut.usedChunks,
                    coarseCount: cut.coarseCount,
                    leafCount: cut.leafCount,
                    camera: camera,
                    buildStart: buildStart,
                    cutMS: cutMS,
                    buildTick: buildTick,
                    splitDistances: splitDistances
                )
            }
        }
    }

    private func frustumCuller(
        camera: SplatCamera,
        model: simd_float4x4
    ) -> SplatFrustumCuller? {
        guard frustumCullingEnabled else { return nil }
        return SplatFrustumCuller(
            projection: camera.projectionMatrix,
            view: camera.viewMatrix,
            model: model
        )
    }

    private func publish(
        entries: UnsafePointer<ChunkedSplatIndex>,
        depths: UnsafePointer<Float>,
        count: Int,
        cache: [Int: SplatChunkGPU],
        usedChunks: [Int],
        coarseCount: Int,
        leafCount: Int,
        camera: SplatCamera,
        buildStart: CFTimeInterval,
        cutMS: Double,
        buildTick: Int,
        splitDistances: [Float]
    ) {
        guard count > 0 else { return }
        guard let acquired = indexRing.acquire(minimumCount: count) else {
            return
        }
        let indexBuffer = acquired.buffer
        let indexPointer = acquired.pointer
        let lease = acquired.lease

        let sortStart = CACurrentMediaTime()
        sorter.sort(
            entries: entries,
            depths: depths,
            count: count,
            into: indexPointer
        )
        let sortMS = (CACurrentMediaTime() - sortStart) * 1000

        let bufferStart = CACurrentMediaTime()
        var splitCounts: [Int] = []
        if !splitDistances.isEmpty, count > 0 {
            splitCounts.reserveCapacity(splitDistances.count)
            for distance in splitDistances {
                let threshold = sortByViewDepth ? distance : distance * distance
                var far = 0
                for i in 0..<count where depths[i] > threshold {
                    far += 1
                }
                splitCounts.append(far)
            }
        }
        let chunkInfos = buildChunkTable(cache: cache)
        guard let chunkTable = device.makeBuffer(
            bytes: chunkInfos,
            length: chunkInfos.count * MemoryLayout<GPUChunkInfo>.stride,
            options: .storageModeShared
        ) else { return }

        let usedChunkObjects = usedChunks.compactMap { cache[$0] }
        let next = SplatFrame(
            chunkTable: chunkTable,
            chunkTableCount: chunkInfos.count,
            indexBuffer: indexBuffer,
            lease: lease,
            chunks: usedChunkObjects,
            count: count,
            indexedSplatCount: min(count, 1024),
            splitCounts: splitCounts,
            coarseCount: coarseCount,
            leafCount: leafCount,
            shDegree: archive.maxSh,
            builtAt: CACurrentMediaTime()
        )

        let now = CACurrentMediaTime()
        lock.lock()
        frame = next
        activeChunks = Set(usedChunks)
        lastBuildPosition = camera.position
        lastBuildForward = camera.forward
        lastBuildTime = now
        // Touch the LRU line for every chunk used by this cut, then trim
        // anything the new cut no longer references.
        for chunk in usedChunks { lastUsed[chunk] = buildTick }
        evictIfNeededLocked()
        lock.unlock()

        let bufferMS = (CACurrentMediaTime() - bufferStart) * 1000
        let totalMS = (CACurrentMediaTime() - buildStart) * 1000
        SplatStats.shared.recordBuild(
            totalMS: totalMS,
            cutMS: cutMS,
            sortMS: sortMS,
            bufferMS: bufferMS,
            splats: count,
            coarse: coarseCount,
            leaves: leafCount,
            budget: currentBudget()
        )
        SplatStats.shared.recordChunks(
            resident: residentChunkCount(),
            total: archive.chunks.count
        )
    }

    private func buildChunkTable(cache: [Int: SplatChunkGPU]) -> [GPUChunkInfo] {
        var infos = [GPUChunkInfo]()
        infos.reserveCapacity(archive.chunks.count)
        for index in 0..<archive.chunks.count {
            if let chunk = cache[index] {
                infos.append(chunk.chunkInfo())
            } else {
                infos.append(GPUChunkInfo(
                    splatsAddress: 0,
                    shAddress: 0,
                    splatCount: 0,
                    shTriplets: 0,
                    shDegree: 0,
                    padding: 0
                ))
            }
        }
        return infos
    }

    // MARK: - Decoding

    /// Decode a chunk into a persistent GPU buffer. Safe to call from the
    /// build, prefetch and demand decode queues.
    @discardableResult
    private func loadChunk(_ index: Int) -> SplatChunkGPU? {
        lock.lock()
        if let existing = chunks[index] {
            lastUsed[index] = tick
            lock.unlock()
            return existing
        }
        if decoding.contains(index) {
            lock.unlock()
            return nil
        }
        decoding.insert(index)
        lock.unlock()

        do {
            let chunk = try archive.decodeChunkGPU(at: index, device: device)
            lock.lock()
            chunks[index] = chunk
            resident.insert(index)
            lastUsed[index] = tick
            decoding.remove(index)
            evictIfNeededLocked()
            lock.unlock()
            return chunk
        } catch {
            lock.lock()
            decoding.remove(index)
            lock.unlock()
            SplatLog.write("RAD chunk \(index) decode failed: \(error)")
            return nil
        }
    }

    /// Start demand decodes for chunks the current cut is waiting on. The
    /// decode itself runs off the build queue, so a large chunk never stalls
    /// cut/sort work.
    private func scheduleDecodes(for missing: Set<Int>) {
        lock.lock()
        let inFlight = decoding.count
        let slots = max(0, maxConcurrentDecodes - inFlight)
        var batch: [Int] = []
        if slots > 0 {
            for index in missing where chunks[index] == nil
                && !decoding.contains(index) {
                batch.append(index)
                if batch.count == slots { break }
            }
        }
        lock.unlock()

        for index in batch {
            decodeQueue.async { [weak self] in
                guard let self else { return }
                if self.loadChunk(index) != nil {
                    self.noteChunkLoaded()
                }
            }
        }
    }

    private func evictIfNeededLocked() {
        while chunks.count > cacheLimit {
            var victim: Int?
            var oldest = Int.max
            for (index, used) in lastUsed {
                // Never evict the root, and keep everything the published cut
                // still references stable.
                if index == 0 || activeChunks.contains(index) { continue }
                if used < oldest {
                    oldest = used
                    victim = index
                }
            }
            guard let victim else { break }
            chunks.removeValue(forKey: victim)
            resident.remove(victim)
            lastUsed.removeValue(forKey: victim)
        }
    }

    // MARK: - Cut selection

    /// Weighted projected pixel size and squared view distance for a node.
    /// The node centre is transformed through view*model and the projection
    /// inline, avoiding a full 4x4 multiply with a temporary vector per
    /// frontier node. Visibility: full priority inside the viewport, a taper
    /// to 1% off-screen, and 1% behind the camera; a small foveal falloff
    /// favours the viewed centre.
    @inline(__always)
    private func nodeMetrics(
        _ index: Int,
        scoring: CutScoring
    ) -> (prioritySquared: Float, distanceSquared: Float) {
        let node = archive.nodes[index]
        let p = node.center
        let vm = scoring.viewModel.columns
        let vx = vm.0.x * p.x + vm.1.x * p.y + vm.2.x * p.z + vm.3.x
        let vy = vm.0.y * p.x + vm.1.y * p.y + vm.2.y * p.z + vm.3.y
        let vz = vm.0.z * p.x + vm.1.z * p.y + vm.2.z * p.z + vm.3.z
        let distanceSquared = max(vx * vx + vy * vy + vz * vz, 1e-8)

        let pixelRadius = node.radius * scoring.modelScale * scoring.pixelScale
        let rawSquared: Float
        if scoring.orthographic {
            rawSquared = pixelRadius * pixelRadius
        } else {
            rawSquared = (pixelRadius * pixelRadius) / distanceSquared
        }

        let pc = scoring.projection.columns
        let clipX = pc.0.x * vx + pc.1.x * vy + pc.2.x * vz + pc.3.x
        let clipY = pc.0.y * vx + pc.1.y * vy + pc.2.y * vz + pc.3.y
        let clipW = pc.0.w * vx + pc.1.w * vy + pc.2.w * vz + pc.3.w

        let weight: Float
        if !clipW.isFinite || clipW <= 1e-6 {
            weight = CutPriority.outsideWeight
        } else {
            let invW = 1 / clipW
            let ndcX = clipX * invW
            let ndcY = clipY * invW
            let over = max(abs(ndcX) - 1, abs(ndcY) - 1)
            if over <= 0 {
                // 0 at the view centre, 1 at the viewport corners.
                let r2 = min(1, (ndcX * ndcX + ndcY * ndcY) * 0.5)
                weight = 1 - (1 - CutPriority.foveaEdgeWeight) * r2
            } else {
                let t = min(1, over / CutPriority.outsideTaper)
                weight = max(
                    CutPriority.outsideWeight,
                    1 - (1 - CutPriority.outsideWeight) * t
                )
            }
        }
        let prioritySquared: Float
        if rawSquared.isFinite, weight.isFinite, rawSquared > 0, weight > 0 {
            let squared = rawSquared * weight * weight
            prioritySquared = squared.isFinite ? squared : Float.greatestFiniteMagnitude
        } else if rawSquared.isFinite, rawSquared > 0, weight > 0 {
            prioritySquared = Float.greatestFiniteMagnitude
        } else {
            prioritySquared = 0
        }
        return (prioritySquared, distanceSquared)
    }

    /// View-space distance squared only, for leaf splats that are emitted
    /// directly without entering the refinement heap.
    @inline(__always)
    private func viewDistanceSquared(
        _ index: Int,
        scoring: CutScoring
    ) -> Float {
        let p = archive.nodes[index].center
        let vm = scoring.viewModel.columns
        let vx = vm.0.x * p.x + vm.1.x * p.y + vm.2.x * p.z + vm.3.x
        let vy = vm.0.y * p.x + vm.1.y * p.y + vm.2.y * p.z + vm.3.y
        let vz = vm.0.z * p.x + vm.1.z * p.y + vm.2.z * p.z + vm.3.z
        return max(vx * vx + vy * vy + vz * vz, 1e-8)
    }

    @inline(__always)
    private static func bitIsSet(_ bits: [UInt64], _ index: Int) -> Bool {
        let word = index >> 6
        guard word >= 0, word < bits.count else { return false }
        return (bits[word] >> UInt64(index & 63)) & 1 != 0
    }

    @inline(__always)
    private static func setBit(_ bits: inout [UInt64], _ index: Int) {
        let word = index >> 6
        guard word >= 0, word < bits.count else { return }
        bits[word] |= UInt64(1) << UInt64(index & 63)
    }

    private func selectCut(
        camera: SplatCamera,
        model: simd_float4x4,
        cache: [Int: SplatChunkGPU],
        frustum: SplatFrustumCuller?,
        budget: Int
    ) -> CutResult {
        guard archive.hasLOD else {
            return selectFlat(
                camera: camera,
                model: model,
                cache: cache,
                frustum: frustum,
                budget: budget
            )
        }

        lock.lock()
        let residentSnapshot = resident
        lock.unlock()
        let allResident = residentSnapshot.count >= archive.chunks.count
        var residentFlags = [Bool](repeating: false, count: archive.chunks.count)
        if !allResident {
            for chunk in residentSnapshot where chunk < residentFlags.count {
                residentFlags[chunk] = true
            }
        }
        var chunkLookup = [SplatChunkGPU?](repeating: nil, count: archive.chunks.count)
        for (index, chunk) in cache where index < chunkLookup.count {
            chunkLookup[index] = chunk
        }

        let scoring = CutScoring(
            viewModel: camera.viewMatrix * model,
            projection: camera.projectionMatrix,
            modelScale: simd_length(model.columns.0.xyz),
            pixelScale: camera.pixelScale,
            orthographic: abs(camera.projectionMatrix.columns.3.w) > 0.5
        )
        let budgetCap = max(1, budget)
        let coarseTarget = min(
            budgetCap,
            max(
                CutPriority.minimumCoarseSplats,
                min(
                    CutPriority.maximumCoarseSplats,
                    Int(Float(budgetCap) * CutPriority.coarseFraction)
                )
            )
        )

        cutEntries.removeAll(keepingCapacity: true)
        cutDepths.removeAll(keepingCapacity: true)
        if cutEntries.capacity < budgetCap {
            cutEntries.reserveCapacity(budgetCap)
            cutDepths.reserveCapacity(budgetCap)
        }
        var builder = CutBuilder(
            entries: [],
            depths: [],
            chunkCount: archive.chunks.count,
            chunkLookup: chunkLookup,
            chunkBases: chunkBases,
            frustum: frustum
        )
        swap(&builder.entries, &cutEntries)
        swap(&builder.depths, &cutDepths)
        var missing = Set<Int>()

        let wordCount = (archive.nodes.count + 63) >> 6
        if previousExpandedBits.count != wordCount {
            previousExpandedBits = [UInt64](repeating: 0, count: wordCount)
        }
        currentExpandedBits = [UInt64](repeating: 0, count: wordCount)

        let heap = nodeHeap
        heap.reset()

        // Phase 1: uniform global coarse cover. Build a breadth-first
        // frontier across the whole scene, independent of view direction, so
        // any part of the scene has coarse coverage even while the wearer
        // turns quickly toward it. Chunks that are not resident yet keep the
        // parent in the cover until they arrive.
        var coverFrontier: [Int32] = []
        coverFrontier.reserveCapacity(coarseTarget)
        var coverQueue: [Int32] = [0]
        coverQueue.reserveCapacity(coarseTarget * 2)
        var coverHead = 0
        var coverCount = 1
        while coverHead < coverQueue.count {
            let nodeIndex = Int(coverQueue[coverHead])
            coverHead += 1
            let node = archive.nodes[nodeIndex]
            let childCount = Int(node.childCount)
            let childStart = Int(node.childStart)
            let hasChildren = childCount > 0
                && childStart >= 0
                && childStart + childCount <= archive.nodes.count
            guard hasChildren else {
                coverFrontier.append(Int32(nodeIndex))
                continue
            }
            let extra = childCount - 1
            guard coverCount + extra <= coarseTarget else {
                coverFrontier.append(Int32(nodeIndex))
                continue
            }
            if !allResident {
                var allChildrenResident = true
                for child in childStart..<(childStart + childCount) {
                    let chunk = Int(archive.nodes[child].chunkIndex)
                    if chunk < residentFlags.count, residentFlags[chunk] { continue }
                    allChildrenResident = false
                    missing.insert(chunk)
                }
                if !allChildrenResident {
                    coverFrontier.append(Int32(nodeIndex))
                    continue
                }
            }
            Self.setBit(&currentExpandedBits, nodeIndex)
            coverCount += extra
            for child in childStart..<(childStart + childCount) {
                coverQueue.append(Int32(child))
            }
        }

        var frontierCount = 0
        for nodeIndex in coverFrontier {
            let ni = Int(nodeIndex)
            let node = archive.nodes[ni]
            let childCount = Int(node.childCount)
            let childStart = Int(node.childStart)
            let hasChildren = childCount > 0
                && childStart >= 0
                && childStart + childCount <= archive.nodes.count
            if hasChildren {
                let metrics = nodeMetrics(ni, scoring: scoring)
                heap.push(
                    ni,
                    prioritySquared: metrics.prioritySquared,
                    distanceSquared: metrics.distanceSquared
                )
            } else {
                // Leaves can never refine; emit them without a heap round-trip.
                builder.emit(
                    nodeIndex: ni,
                    node: node,
                    distanceSquared: viewDistanceSquared(ni, scoring: scoring),
                    isCoarse: false
                )
            }
            frontierCount += 1
        }

        // Phase 2: view-prioritised refinement under the remaining budget.
        // The pixel threshold grows with distance so distant background
        // subtrees stay at merged coarse splats instead of expanding to every
        // leaf, while nodes near the viewed subject keep the 1 px threshold.
        let hysteresis = CutPriority.hysteresis

        while let item = heap.pop() {
            let nodeIndex = Int(item.node)
            let distance = sqrt(max(item.distanceSquared, 0))
            let threshold = CutPriority.threshold(atDistance: distance)
            let thresholdSquared = threshold * threshold
            let lowStop = thresholdSquared * (1 - hysteresis) * (1 - hysteresis)
            let highRefine = thresholdSquared * (1 + hysteresis) * (1 + hysteresis)
            let node = archive.nodes[nodeIndex]
            let childCount = Int(node.childCount)
            let childStart = Int(node.childStart)
            let hasChildren = childCount > 0
                && childStart >= 0
                && childStart + childCount <= archive.nodes.count

            if !hasChildren {
                builder.emit(
                    nodeIndex: nodeIndex,
                    node: node,
                    distanceSquared: item.distanceSquared,
                    isCoarse: false
                )
                continue
            }

            let refineByScore: Bool
            if item.prioritySquared <= lowStop {
                refineByScore = false
            } else if item.prioritySquared >= highRefine {
                refineByScore = true
            } else {
                // Inside the hysteresis dead band: keep the previous cut's
                // decision for this node.
                refineByScore = Self.bitIsSet(previousExpandedBits, nodeIndex)
            }
            if !refineByScore {
                builder.emit(
                    nodeIndex: nodeIndex,
                    node: node,
                    distanceSquared: item.distanceSquared,
                    isCoarse: true
                )
                continue
            }

            let extra = childCount - 1
            if frontierCount + extra > budgetCap {
                builder.emit(
                    nodeIndex: nodeIndex,
                    node: node,
                    distanceSquared: item.distanceSquared,
                    isCoarse: true
                )
                continue
            }

            if !allResident {
                var allChildrenResident = true
                for child in childStart..<(childStart + childCount) {
                    let chunk = Int(archive.nodes[child].chunkIndex)
                    if chunk < residentFlags.count, residentFlags[chunk] { continue }
                    allChildrenResident = false
                    missing.insert(chunk)
                }
                if !allChildrenResident {
                    // Keep the coarse parent visible until every child chunk
                    // is decoded, then refine on a later pass.
                    builder.emit(
                        nodeIndex: nodeIndex,
                        node: node,
                        distanceSquared: item.distanceSquared,
                        isCoarse: true
                    )
                    continue
                }
            }

            Self.setBit(&currentExpandedBits, nodeIndex)
            frontierCount += extra
            for child in childStart..<(childStart + childCount) {
                let childNode = archive.nodes[child]
                let grandChildCount = Int(childNode.childCount)
                let grandChildStart = Int(childNode.childStart)
                let childHasChildren = grandChildCount > 0
                    && grandChildStart >= 0
                    && grandChildStart + grandChildCount <= archive.nodes.count
                if childHasChildren {
                    let metrics = nodeMetrics(child, scoring: scoring)
                    heap.push(
                        child,
                        prioritySquared: metrics.prioritySquared,
                        distanceSquared: metrics.distanceSquared
                    )
                } else {
                    // Leaf children are final once the parent expands; emit
                    // them directly to avoid ~1.5M heap pushes/pops at 2M.
                    builder.emit(
                        nodeIndex: child,
                        node: childNode,
                        distanceSquared: viewDistanceSquared(child, scoring: scoring),
                        isCoarse: false
                    )
                }
            }
        }

        swap(&previousExpandedBits, &currentExpandedBits)
        swap(&builder.entries, &cutEntries)
        swap(&builder.depths, &cutDepths)
        return CutResult(
            missing: missing,
            usedChunks: builder.usedChunks,
            coarseCount: builder.coarseCount,
            leafCount: builder.leafCount
        )
    }

    private func selectFlat(
        camera: SplatCamera,
        model: simd_float4x4,
        cache: [Int: SplatChunkGPU],
        frustum: SplatFrustumCuller?,
        budget: Int
    ) -> CutResult {
        lock.lock()
        let residentNow = resident
        lock.unlock()
        let budgetNow = max(1, budget)
        var order: [(index: Int, distance: Float)] = []
        order.reserveCapacity(archive.chunks.count)
        for (index, chunk) in archive.chunks.enumerated() {
            var center = SIMD3<Float>.zero
            let base = chunk.base
            let end = min(base + chunk.count, archive.nodes.count)
            if base < end {
                for i in base..<end { center += archive.nodes[i].center }
                center /= Float(end - base)
            }
            let world = model * SIMD4(center, 1)
            order.append((index, simd_distance(world.xyz, camera.position)))
        }
        order.sort { $0.distance < $1.distance }

        var chunkLookup = [SplatChunkGPU?](repeating: nil, count: archive.chunks.count)
        for (index, chunk) in cache where index < chunkLookup.count {
            chunkLookup[index] = chunk
        }
        let scoring = CutScoring(
            viewModel: camera.viewMatrix * model,
            projection: camera.projectionMatrix,
            modelScale: simd_length(model.columns.0.xyz),
            pixelScale: camera.pixelScale,
            orthographic: abs(camera.projectionMatrix.columns.3.w) > 0.5
        )
        cutEntries.removeAll(keepingCapacity: true)
        cutDepths.removeAll(keepingCapacity: true)
        if cutEntries.capacity < budgetNow {
            cutEntries.reserveCapacity(budgetNow)
            cutDepths.reserveCapacity(budgetNow)
        }
        var builder = CutBuilder(
            entries: [],
            depths: [],
            chunkCount: archive.chunks.count,
            chunkLookup: chunkLookup,
            chunkBases: chunkBases,
            frustum: frustum
        )
        swap(&builder.entries, &cutEntries)
        swap(&builder.depths, &cutDepths)
        var missing = Set<Int>()

        for entry in order {
            if builder.selectedCount >= budgetNow { break }
            let chunk = archive.chunks[entry.index]
            if !residentNow.contains(entry.index) {
                missing.insert(entry.index)
                continue
            }
            let end = min(chunk.base + chunk.count, archive.nodes.count)
            guard chunk.base < end else { continue }
            for nodeIndex in chunk.base..<end {
                if builder.selectedCount >= budgetNow { break }
                let node = archive.nodes[nodeIndex]
                let metrics = nodeMetrics(nodeIndex, scoring: scoring)
                builder.emit(
                    nodeIndex: nodeIndex,
                    node: node,
                    distanceSquared: metrics.distanceSquared,
                    isCoarse: node.childCount > 0
                )
            }
        }
        swap(&builder.entries, &cutEntries)
        swap(&builder.depths, &cutDepths)
        return CutResult(
            missing: missing,
            usedChunks: builder.usedChunks,
            coarseCount: builder.coarseCount,
            leafCount: builder.leafCount
        )
    }

    // MARK: - Scene model

    /// The renderer owns placement; the streamer mirrors it for cut/sort.
    private var fixedModel: simd_float4x4?

    func setDepthSplits(distances: [Float]) {
        let sorted = distances
            .filter { $0.isFinite && $0 > 0 }
            .sorted(by: >)
        lock.lock()
        var changed = depthSplitDistances.count != sorted.count
        if !changed {
            for index in sorted.indices
            where abs(depthSplitDistances[index] - sorted[index]) > 0.05 {
                changed = true
                break
            }
        }
        if changed {
            depthSplitDistances = sorted
            forceRebuild = true
        }
        lock.unlock()
    }

    func setSceneModel(_ model: simd_float4x4) {
        lock.lock()
        let changed = fixedModel == nil || !Self.sameMatrix(fixedModel!, model)
        if changed {
            fixedModel = model
            forceRebuild = true
        }
        let camera = lastRequestedCamera
        lock.unlock()
        if changed, let camera { update(camera: camera) }
    }

    private static func sameMatrix(_ a: simd_float4x4, _ b: simd_float4x4) -> Bool {
        for column in 0..<4 {
            for row in 0..<4 where abs(a[column][row] - b[column][row]) > 1e-5 {
                return false
            }
        }
        return true
    }

    private func sceneModel(camera: SplatCamera) -> simd_float4x4 {
        lock.lock()
        let model = fixedModel
        lock.unlock()
        if let model { return model }
        return Self.placementModel(
            head: simd_inverse(camera.viewMatrix),
            center: archive.center,
            extent: archive.extent,
            floorY: archive.placementMin.y,
            walkIn: archive.extent > 20
        )
    }

    /// Small assets are shown as objects 2 m ahead. Large captures are scaled
    /// to ~30 m and anchored with the floor at y = 0 so the wearer stands
    /// inside the scene instead of looking at a tiny exterior blob.
    static func placementModel(
        head: simd_float4x4,
        center: SIMD3<Float>,
        extent: Float,
        floorY: Float,
        walkIn: Bool
    ) -> simd_float4x4 {
        if walkIn {
            let scale = 30.0 / max(extent, 0.001)
            // Start outside the capture looking at its centre. Mapping the
            // centre onto the head puts the densest part of the scene at the
            // wearer's face, where a few leaf splats fill the whole view.
            let rawForward = SIMD3<Float>(-head.columns.2.x, 0, -head.columns.2.z)
            let forward = simd_length(rawForward) > 1e-4
                ? simd_normalize(rawForward)
                : SIMD3<Float>(0, 0, -1)
            let distance: Float = 40 // base units: 20 m at the default 0.5 size
            let anchor = forward * distance
            return simd_float4x4(translation: anchor)
                * simd_float4x4(scale: scale)
                * simd_float4x4(translation: SIMD3(-center.x, -floorY, -center.z))
        }
        let scale = 2.0 / max(extent, 0.001)
        return head
            * simd_float4x4(translation: SIMD3(0, 0, -2))
            * simd_float4x4(scale: scale)
            * simd_float4x4(translation: -center)
    }
}

private extension SIMD4 where Scalar == Float {
    nonisolated var xyz: SIMD3<Float> { SIMD3(x, y, z) }
}

private extension simd_float4x4 {
    nonisolated init(translation: SIMD3<Float>) {
        self.init(
            SIMD4(1, 0, 0, 0),
            SIMD4(0, 1, 0, 0),
            SIMD4(0, 0, 1, 0),
            SIMD4(translation.x, translation.y, translation.z, 1)
        )
    }

    nonisolated init(scale: Float) {
        self.init(
            SIMD4(scale, 0, 0, 0),
            SIMD4(0, scale, 0, 0),
            SIMD4(0, 0, scale, 0),
            SIMD4(0, 0, 0, 1)
        )
    }
}

// MARK: - Frame source

extension SplatStreamer: SplatFrameSource {
    var isReady: Bool { true }
    var placementCenter: SIMD3<Float> { archive.center }
    var placementExtent: Float { archive.extent }
    var placementFloorY: Float { archive.placementMin.y }
    var boundsMin: SIMD3<Float> { archive.boundsMin }
    var boundsMax: SIMD3<Float> { archive.boundsMax }
    var chunkCount: Int { archive.chunks.count }
    var statusDetail: String {
        "\(residentChunkCount())/\(archive.chunks.count) chunks"
    }
}
