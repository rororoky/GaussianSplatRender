/*
 Gaussian Splat viewer — direct PLY splat source.

 Loads a standard binary 3DGS PLY (x/y/z, rot_0..3 as w,x,y,z, log scales,
 logit opacity, SH DC colour) and renders every splat. No LoD tree, no chunk
 streaming and no visible-splat budget: this is the reference path for testing
 the Metal projection and blending.

 The file is decoded once into a persistent GPU-ready buffer (36-byte splat
 records with precomputed covariance). Camera motion only rebuilds the sorted
 index list through the shared `SplatFramePublisher`.
*/

import Foundation
import Metal
import QuartzCore
import simd

nonisolated package final class SplatPLYSource: SplatFrameSource, @unchecked Sendable {
    private let url: URL
    private let device: MTLDevice
    private let logger: SplatLogger
    private let stats: SplatStatsStore
    private let onProgress: @Sendable (String) -> Void
    private let onError: @Sendable (Error) -> Void
    private let queue = DispatchQueue(label: "GaussianSplat.ply", qos: .userInitiated)
    private let lock = NSLock()

    private var frame: SplatFrame?
    private var ready = false
    private var loaded = false
    private var started = false
    private var sceneGeometry = SplatSceneGeometry(
        fullBounds: .unit,
        placementBounds: .unit
    )
    private var pendingRequest: SplatFrameRequest?
    private var sorting = false
    private var lastSortedPosition: SIMD3<Float>?
    private var lastSortedModel: simd_float4x4?
    private var lastSortedSorting: SplatSortingMode?
    private var lastSortedSplitDistances: [Float]?
    private var lastSortTime: CFTimeInterval = 0

    private var chunk: SplatChunkGPU?
    private var chunkTable: MTLBuffer?
    private var splatCount = 0
    private var entries = [ChunkedSplatIndex]()
    private var depths = [Float]()

    private let publisher: SplatFramePublisher
    private let minimumSortInterval: CFTimeInterval = 0.066
    private let moveThresholdSquared: Float = 0.05 * 0.05

    package init(
        url: URL,
        device: MTLDevice,
        logger: SplatLogger = .disabled,
        stats: SplatStatsStore,
        onProgress: @escaping @Sendable (String) -> Void,
        onError: @escaping @Sendable (Error) -> Void = { _ in }
    ) {
        self.url = url
        self.device = device
        self.logger = logger
        self.stats = stats
        self.onProgress = onProgress
        self.onError = onError
        self.publisher = SplatFramePublisher(device: device)
    }

    package var isReady: Bool {
        lock.lock(); defer { lock.unlock() }
        return ready
    }

    package var geometry: SplatSceneGeometry {
        lock.lock(); defer { lock.unlock() }
        return sceneGeometry
    }

    package var chunkCount: Int { 1 }
    package var statusDetail: String { "direct PLY" }
    package func residentChunkCount() -> Int { 1 }

    package func start() {
        lock.lock()
        guard !started else { lock.unlock(); return }
        started = true
        lock.unlock()
        queue.async { [weak self] in self?.load() }
    }

    package func update(_ request: SplatFrameRequest) {
        lock.lock()
        pendingRequest = request
        guard loaded, !sorting else {
            lock.unlock()
            return
        }
        guard needsSortLocked(request),
              CACurrentMediaTime() - lastSortTime >= minimumSortInterval else {
            lock.unlock()
            return
        }
        sorting = true
        lock.unlock()
        queue.async { [weak self] in self?.drainSorts() }
    }

    package func currentFrame() -> SplatFrame? {
        lock.lock(); defer { lock.unlock() }
        return frame
    }

    package func shutdown() {
        lock.lock()
        pendingRequest = nil
        lock.unlock()
    }

    // MARK: - Load

    private func load() {
        let name = url.lastPathComponent
        let loadStart = CACurrentMediaTime()
        onProgress("Loading PLY \(name)…")
        do {
            let data = try Data(contentsOf: url, options: [.mappedIfSafe])
            let layout = try PLYLayout(data: data)
            let count = layout.count
            guard count > 0 else {
                throw PLYError.invalid("PLY has no vertices")
            }
            let length = count * MemoryLayout<SplatGPU>.stride
            guard let buffer = device.makeBuffer(length: length, options: .storageModeShared) else {
                throw PLYError.invalid("Could not allocate \(length / 1_048_576) MiB splat buffer")
            }
            let pointer = buffer.contents().bindMemory(to: SplatGPU.self, capacity: count)

            var shBuffer: MTLBuffer?
            var shPointer: UnsafeMutablePointer<Float16>?
            if layout.shTriplets > 0 {
                let shValues = count * layout.shTriplets * 3
                let shLength = shValues * MemoryLayout<Float16>.stride
                guard let allocated = device.makeBuffer(
                    length: shLength,
                    options: .storageModeShared
                ) else {
                    throw PLYError.invalid(
                        "Could not allocate \(shLength / 1_048_576) MiB SH buffer"
                    )
                }
                shBuffer = allocated
                shPointer = allocated.contents().bindMemory(
                    to: Float16.self,
                    capacity: shValues
                )
            }
            do {
                try layout.decode(
                    into: pointer,
                    shPointer: shPointer,
                    shTriplets: layout.shTriplets
                )
            }

            let fullBounds = SplatPlacementBoundsAnalyzer.fullBounds(
                count: count,
                center: { index in
                    let sample = pointer[index]
                    guard Float(sample.colorOpacity.w) > 0.002 else { return nil }
                    let p = sample.position
                    let point = SIMD3<Float>(p.x, p.y, p.z)
                    guard point.x.isFinite, point.y.isFinite, point.z.isFinite else { return nil }
                    return point
                },
                fallback: .unit
            )
            let placementBounds = SplatPlacementBoundsAnalyzer.focusBounds(
                count: count,
                detailCenter: { index in
                    let sample = pointer[index]
                    guard Float(sample.colorOpacity.w) > 0.002,
                          sample.maxAxisStdDev.isFinite,
                          sample.maxAxisStdDev < 2 else { return nil }
                    let p = sample.position
                    let point = SIMD3<Float>(p.x, p.y, p.z)
                    guard point.x.isFinite, point.y.isFinite, point.z.isFinite else { return nil }
                    return point
                },
                fallback: fullBounds
            )
            let sceneGeometry = SplatPlacementBoundsAnalyzer.geometry(
                fullBounds: fullBounds,
                placementBounds: placementBounds
            )

            let chunk = SplatChunkGPU(
                splatBuffer: buffer,
                shBuffer: shBuffer,
                count: count,
                shTriplets: layout.shTriplets,
                shDegree: layout.shDegree
            )
            let info = chunk.chunkInfo()
            guard let chunkTable = device.makeBuffer(
                bytes: [info],
                length: MemoryLayout<GPUChunkInfo>.stride,
                options: .storageModeShared
            ) else {
                throw PLYError.invalid("Could not allocate the chunk table")
            }

            var entries = [ChunkedSplatIndex]()
            entries.reserveCapacity(count)
            for index in 0..<count {
                entries.append(ChunkedSplatIndex(
                    chunkIndex: 0,
                    splatIndex: UInt32(index)
                ))
            }
            let depths = [Float](repeating: 0, count: count)

            lock.lock()
            self.chunk = chunk
            self.chunkTable = chunkTable
            self.entries = entries
            self.depths = depths
            splatCount = count
            self.sceneGeometry = sceneGeometry
            loaded = true
            let request = pendingRequest
            lock.unlock()

            // Keep the renderer on "loading" until the first order is ready;
            // an unsorted alpha-blended frame looks like scrambled blobs.
            if let request {
                sortAndPublish(request: request)
            } else {
                lock.lock()
                ready = true
                lock.unlock()
            }
            let totalMS = (CACurrentMediaTime() - loadStart) * 1000
            stats.recordBuild(
                totalMS: totalMS,
                cutMS: 0,
                sortMS: 0,
                bufferMS: totalMS,
                splats: count,
                coarse: 0,
                leaves: count,
                budget: 0
            )
            stats.recordChunks(resident: 1, total: 1)
            stats.recordDirectPLY(true)
            onProgress("PLY ready: \(count) splats")
        } catch {
            logger.error("PLY load failed: \(error.localizedDescription)")
            onProgress("PLY failed: \(error.localizedDescription)")
            onError(error)
        }
    }

    // MARK: - Sorting

    private func needsSortLocked(_ request: SplatFrameRequest) -> Bool {
        guard let lastSortedPosition,
              let lastSortedModel,
              let lastSortedSorting else { return true }
        if lastSortedSorting != request.sorting { return true }
        if simd_distance_squared(lastSortedPosition, request.camera.position)
            > moveThresholdSquared { return true }
        if !Self.sameMatrix(lastSortedModel, request.model) { return true }
        return false
    }

    private func needsSort(_ request: SplatFrameRequest) -> Bool {
        lock.lock(); defer { lock.unlock() }
        return needsSortLocked(request)
    }

    private func drainSorts() {
        while true {
            lock.lock()
            let request = pendingRequest
            pendingRequest = nil
            if request == nil {
                sorting = false
                lock.unlock()
                return
            }
            lock.unlock()
            guard let request else { return }
            if needsSort(request) {
                sortAndPublish(request: request)
            }
        }
    }

    private func sortAndPublish(request: SplatFrameRequest) {
        let sortStart = CACurrentMediaTime()
        lock.lock()
        let chunkObject = chunk
        let buffer = chunkObject?.splatBuffer
        let table = chunkTable
        let count = splatCount
        let entriesSnapshot = entries
        let shDegree = chunkObject?.shDegree ?? 0
        var depths = self.depths
        self.depths = []
        lock.unlock()
        guard let buffer, let table, count > 0 else { return }

        let splatPointer = buffer.contents().bindMemory(to: SplatGPU.self, capacity: count)
        if depths.count != count {
            depths = [Float](repeating: 0, count: count)
        }
        let model = request.model
        let camera = request.camera
        switch request.sorting {
        case .radial:
            for i in 0..<count {
                let p = splatPointer[i].position
                let world = model * SIMD4<Float>(p.x, p.y, p.z, 1)
                depths[i] = simd_distance_squared(
                    SIMD3<Float>(world.x, world.y, world.z),
                    camera.position
                )
            }
        case .viewDepth:
            let viewModel = camera.viewMatrix * model
            for i in 0..<count {
                let p = splatPointer[i].position
                let view = viewModel * SIMD4<Float>(p.x, p.y, p.z, 1)
                depths[i] = max(-view.z, 0)
            }
        }

        let published: SplatPublishedFrame? = entriesSnapshot.withUnsafeBufferPointer { entries in
            depths.withUnsafeBufferPointer { depthBuffer in
                guard let entriesBase = entries.baseAddress,
                      let depthBase = depthBuffer.baseAddress else { return nil }
                return publisher.publish(
                    entries: entriesBase,
                    depths: depthBase,
                    count: count,
                    sorting: request.sorting,
                    splitDistances: request.depthSplitDistances,
                    chunkTable: table,
                    chunkTableCount: 1,
                    chunks: chunkObject.map { [$0] } ?? [],
                    coarseCount: 0,
                    leafCount: count,
                    shDegree: shDegree
                )
            }
        }
        guard let published else {
            lock.lock()
            self.depths = depths
            lock.unlock()
            return
        }

        lock.lock()
        frame = published.frame
        lastSortedPosition = camera.position
        lastSortedModel = model
        lastSortedSorting = request.sorting
        lastSortedSplitDistances = request.depthSplitDistances
        lastSortTime = CACurrentMediaTime()
        ready = true
        self.depths = depths
        lock.unlock()

        let totalMS = (CACurrentMediaTime() - sortStart) * 1000
        stats.recordBuild(
            totalMS: totalMS,
            cutMS: 0,
            sortMS: published.sortMS,
            bufferMS: 0,
            splats: count,
            coarse: 0,
            leaves: count,
            budget: request.budget
        )
    }

    private static func sameMatrix(_ a: simd_float4x4, _ b: simd_float4x4) -> Bool {
        for column in 0..<4 {
            for row in 0..<4 where abs(a[column][row] - b[column][row]) > 1e-5 {
                return false
            }
        }
        return true
    }
}
