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

nonisolated final class SplatStreamer: @unchecked Sendable {
    /// Constant-time priority buckets keyed by floor(log2(projected size)).
    /// A comparison heap costs O(log n) over millions of refinements and was
    /// the dominant build cost at high budgets. Buckets keep the same
    /// largest-first refinement within a 2x size band at O(1) push/pop.
    private struct HeapItem {
        var node: Int32
        var sizeSquared: Float
        var distanceSquared: Float
    }

    private final class NodeHeap {
        private struct Bucket {
            var items: [HeapItem] = []
        }

        private var buckets = [Bucket](repeating: Bucket(), count: 96)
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

        func push(_ node: Int, sizeSquared: Float, distanceSquared: Float) {
            let bucket: Int
            if sizeSquared.isFinite, sizeSquared > 1 {
                // floor(log2(size)) from the squared size's exponent. The
                // bucket only needs to be within a 2x band.
                let exponent = Int((sizeSquared.bitPattern >> 23) & 0xff) - 127
                bucket = min(95, max(0, exponent >= 0 ? exponent / 2 : (exponent - 1) / 2))
            } else {
                bucket = 0
            }
            buckets[bucket].items.append(HeapItem(
                node: Int32(node),
                sizeSquared: sizeSquared,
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
    private let sortThreshold: Float = 1.0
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
    private var leafDepths = [Float]()
    private let nodeHeap = NodeHeap()
    private let chunkBases: [Int]
    private let chunkCounts: [Int]
    /// Opt-in CPU frustum culling. Benchmarking showed the 5-plane sphere test
    /// costs ~12 ms per 770k-splat cut on the CPU while the vertex shader's
    /// early clip rejection already discards these splats for much less, so the
    /// default stays off. Pass `--frustum-cull` to experiment on device.
    private let frustumCullingEnabled = CommandLine.arguments.contains("--frustum-cull")
    private var lastBuiltCount = 0

    /// A moving camera does not need a new cut and sort every display frame.
    /// 12 Hz is responsive for walk-in scenes and leaves the render thread and
    /// GPU the memory bandwidth they need.
    private let minimumBuildInterval: CFTimeInterval = 0.083
    private let moveThresholdSquared: Float = 0.05 * 0.05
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
        // View-depth order changes with head rotation. Only the all-leaves
        // fast path can afford to re-sort on turns; mid-budget tree cuts stay
        // on the rotation-invariant radial order.
        let leafCapable = lastBuiltCount >= archive.leafEntries.count
            && chunks.count >= archive.chunks.count
        let turned = sortByViewDepth
            && leafCapable
            && simd_dot(camera.forward, lastBuildForward) < 0.9995
        guard forceRebuild || deferredRebuild || moved || turned else {
            lock.unlock()
            return
        }
        // The all-leaves fast path makes even a 2M rebuild cheap enough to
        // run at the normal cadence. Frequent re-sorting matters more than
        // the cut itself when the head is moving through dense splats.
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
        let budgetCap = Int(Float(budget) * 1.1)
        let splitDistances = depthSplitDistances
        lock.unlock()

        let buildStart = CACurrentMediaTime()
        let model = sceneModel(camera: camera)

        // Fast path for a budget that covers every leaf, with everything
        // resident: the frontier is the complete leaf list, so tree traversal
        // and entry packing can be skipped. This is the common 2M preset on a
        // large SH0 capture, where the tree cut dominated frame construction.
        if cache.count >= archive.chunks.count,
           !archive.leafEntries.isEmpty,
           budgetCap >= archive.leafEntries.count {
            let count = archive.leafEntries.count
            if leafDepths.count != count {
                leafDepths = [Float](repeating: 0, count: count)
            }
            fillLeafDepths(
                count: count,
                model: model,
                camera: camera.position,
                forward: camera.forward
            )
            let usedChunks = Array(cache.keys)
            archive.leafEntries.withUnsafeBufferPointer { entries in
                leafDepths.withUnsafeBufferPointer { depths in
                    publish(
                        entries: entries.baseAddress!,
                        depths: depths.baseAddress!,
                        count: count,
                        cache: cache,
                        usedChunks: usedChunks,
                        coarseCount: 0,
                        leafCount: count,
                        camera: camera,
                        buildStart: buildStart,
                        cutMS: 0,
                        buildTick: buildTick,
                        splitDistances: splitDistances
                    )
                }
            }
            return
        }

        let frustum = frustumCuller(camera: camera, model: model)
        let cut = selectCut(camera: camera, model: model, cache: cache, frustum: frustum)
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

    private func fillLeafDepths(
        count: Int,
        model: simd_float4x4,
        camera: SIMD3<Float>,
        forward: SIMD3<Float>
    ) {
        let column0 = model.columns.0
        let column1 = model.columns.1
        let column2 = model.columns.2
        let column3 = model.columns.3
        let cameraX = camera.x
        let cameraY = camera.y
        let cameraZ = camera.z
        let sortView = sortByViewDepth
        let workers = count >= 200_000
            ? min(6, max(1, ProcessInfo.processInfo.activeProcessorCount))
            : 1
        archive.nodes.withUnsafeBufferPointer { nodes in
            archive.leafNodes.withUnsafeBufferPointer { indices in
                leafDepths.withUnsafeMutableBufferPointer { depths in
                    let nodeBase = nodes.baseAddress!
                    let indexBase = indices.baseAddress!
                    let depthBase = depths.baseAddress!
                    if workers <= 1 {
                        for i in 0..<count {
                            let p = nodeBase[Int(indexBase[i])].center
                            let dx = column0.x * p.x + column1.x * p.y + column2.x * p.z
                                + column3.x - cameraX
                            let dy = column0.y * p.x + column1.y * p.y + column2.y * p.z
                                + column3.y - cameraY
                            let dz = column0.z * p.x + column1.z * p.y + column2.z * p.z
                                + column3.z - cameraZ
                            if sortView {
                                depthBase[i] = max(
                                    0,
                                    dx * forward.x + dy * forward.y + dz * forward.z
                                )
                            } else {
                                depthBase[i] = dx * dx + dy * dy + dz * dz
                            }
                        }
                        return
                    }
                    let slice = (count + workers - 1) / workers
                    let nodesRef = UnsafeSendablePointer(raw: nodeBase)
                    let indicesRef = UnsafeSendablePointer(raw: indexBase)
                    let depthsRef = UnsafeSendableMutablePointer(raw: depthBase)
                    DispatchQueue.concurrentPerform(iterations: workers) { worker in
                        let start = worker * slice
                        let end = min(count, start + slice)
                        guard start < end else { return }
                        for i in start..<end {
                            let p = nodesRef[Int(indicesRef[i])].center
                            let dx = column0.x * p.x + column1.x * p.y + column2.x * p.z
                                + column3.x - cameraX
                            let dy = column0.y * p.x + column1.y * p.y + column2.y * p.z
                                + column3.y - cameraY
                            let dz = column0.z * p.x + column1.z * p.y + column2.z * p.z
                                + column3.z - cameraZ
                            if sortView {
                                depthsRef[i] = max(
                                    0,
                                    dx * forward.x + dy * forward.y + dz * forward.z
                                )
                            } else {
                                depthsRef[i] = dx * dx + dy * dy + dz * dz
                            }
                        }
                    }
                }
            }
        }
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
        lastBuiltCount = count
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

    /// Combined projected-size metric and squared distance. Transforming the
    /// node centre through the model columns inline (and folding in the camera
    /// offset once) avoids a full 4x4 multiply per frontier node.
    @inline(__always)
    private func nodeMetrics(
        _ index: Int,
        column0: SIMD4<Float>,
        column1: SIMD4<Float>,
        column2: SIMD4<Float>,
        originX: Float,
        originY: Float,
        originZ: Float,
        radiusScale: Float
    ) -> (sizeSquared: Float, distanceSquared: Float) {
        let node = archive.nodes[index]
        let p = node.center
        let dx = column0.x * p.x + column1.x * p.y + column2.x * p.z + originX
        let dy = column0.y * p.x + column1.y * p.y + column2.y * p.z + originY
        let dz = column0.z * p.x + column1.z * p.y + column2.z * p.z + originZ
        let distanceSquared = max(dx * dx + dy * dy + dz * dz, 1e-8)
        let projected = node.radius * radiusScale
        return ((projected * projected) / distanceSquared, distanceSquared)
    }

    private func selectCut(
        camera: SplatCamera,
        model: simd_float4x4,
        cache: [Int: SplatChunkGPU],
        frustum: SplatFrustumCuller?
    ) -> CutResult {
        guard archive.hasLOD else {
            return selectFlat(
                camera: camera, model: model, cache: cache, frustum: frustum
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

        let column0 = model.columns.0
        let column1 = model.columns.1
        let column2 = model.columns.2
        let originX = model.columns.3.x - camera.position.x
        let originY = model.columns.3.y - camera.position.y
        let originZ = model.columns.3.z - camera.position.z
        let modelScale = simd_length(model.columns.0.xyz)
        let radiusScale = modelScale * camera.pixelScale
        let thresholdSquared = sortThreshold * sortThreshold
        let heap = nodeHeap
        heap.reset()
        let rootMetrics = nodeMetrics(
            0,
            column0: column0, column1: column1, column2: column2,
            originX: originX, originY: originY, originZ: originZ,
            radiusScale: radiusScale
        )
        heap.push(
            0,
            sizeSquared: rootMetrics.sizeSquared,
            distanceSquared: rootMetrics.distanceSquared
        )

        let budgetCap = Int(Float(currentBudget()) * 1.1)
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

        while let item = heap.pop() {
            let nodeIndex = Int(item.node)
            let node = archive.nodes[nodeIndex]
            let childCount = Int(node.childCount)
            let childStart = Int(node.childStart)
            let hasChildren = childCount > 0
                && childStart >= 0
                && childStart + childCount <= archive.nodes.count

            if !hasChildren || item.sizeSquared <= thresholdSquared {
                builder.emit(
                    nodeIndex: nodeIndex,
                    node: node,
                    distanceSquared: item.distanceSquared,
                    isCoarse: hasChildren
                )
                continue
            }

            // builder.selectedCount alone ignores the frontier still in the
            // heap, so a deep traversal could emit several times the budget.
            // Count the whole frontier: refining replaces one node with
            // childCount. Culled nodes still consume budget so culling frees
            // GPU/CPU work instead of refining more visible splats into
            // higher overdraw.
            let frontier = builder.selectedCount + heap.count
            let extra = childCount - 1
            if frontier + extra > budgetCap {
                builder.emit(
                    nodeIndex: nodeIndex,
                    node: node,
                    distanceSquared: item.distanceSquared,
                    isCoarse: true
                )
                continue
            }

            if allResident {
                // All chunks are prefetched (SH0): skip the per-parent Set.
                for child in childStart..<(childStart + childCount) {
                    let metrics = nodeMetrics(
                        child,
                        column0: column0, column1: column1, column2: column2,
                        originX: originX, originY: originY, originZ: originZ,
                        radiusScale: radiusScale
                    )
                    heap.push(
                        child,
                        sizeSquared: metrics.sizeSquared,
                        distanceSquared: metrics.distanceSquared
                    )
                }
            } else {
                // Most parents have a handful of children. Checking a Bool
                // flag avoids a per-parent Set allocation on the cut hot path.
                var allChildrenResident = true
                for child in childStart..<(childStart + childCount) {
                    let chunk = Int(archive.nodes[child].chunkIndex)
                    if chunk < residentFlags.count, residentFlags[chunk] { continue }
                    allChildrenResident = false
                    missing.insert(chunk)
                }
                if allChildrenResident {
                    for child in childStart..<(childStart + childCount) {
                        let metrics = nodeMetrics(
                            child,
                            column0: column0, column1: column1, column2: column2,
                            originX: originX, originY: originY, originZ: originZ,
                            radiusScale: radiusScale
                        )
                        heap.push(
                            child,
                            sizeSquared: metrics.sizeSquared,
                            distanceSquared: metrics.distanceSquared
                        )
                    }
                } else {
                    // Keep the coarse parent visible until every child chunk
                    // is decoded, then refine on a later pass.
                    builder.emit(
                        nodeIndex: nodeIndex,
                        node: node,
                        distanceSquared: item.distanceSquared,
                        isCoarse: true
                    )
                }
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

    private func selectFlat(
        camera: SplatCamera,
        model: simd_float4x4,
        cache: [Int: SplatChunkGPU],
        frustum: SplatFrustumCuller?
    ) -> CutResult {
        lock.lock()
        let residentNow = resident
        let budgetNow = budget
        lock.unlock()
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
        let column0 = model.columns.0
        let column1 = model.columns.1
        let column2 = model.columns.2
        let originX = model.columns.3.x - camera.position.x
        let originY = model.columns.3.y - camera.position.y
        let originZ = model.columns.3.z - camera.position.z
        let modelScale = simd_length(model.columns.0.xyz)
        let radiusScale = modelScale * camera.pixelScale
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
                let metrics = nodeMetrics(
                    nodeIndex,
                    column0: column0, column1: column1, column2: column2,
                    originX: originX, originY: originY, originZ: originZ,
                    radiusScale: radiusScale
                )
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
