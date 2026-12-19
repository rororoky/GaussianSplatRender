/*
 Gaussian Splat viewer — direct PLY splat source.

 Loads a standard binary 3DGS PLY (x/y/z, rot_0..3 as w,x,y,z, log scales,
 logit opacity, SH DC colour) and renders every splat. No LoD tree, no chunk
 streaming and no visible-splat budget: this is the reference path for testing
 the Metal projection and blending.

 The file is decoded once into a persistent GPU-ready buffer (36-byte splat
 records with precomputed covariance). Camera motion only rebuilds the sorted
 index list into a reusable ring buffer.
*/

import Dispatch
import Foundation
import Metal
import QuartzCore
import simd

nonisolated final class SplatPLYSource: SplatFrameSource, @unchecked Sendable {
    private let url: URL
    private let device: MTLDevice
    private let onProgress: @Sendable (String) -> Void
    private let queue = DispatchQueue(label: "GaussianSplat.ply", qos: .userInitiated)
    private let lock = NSLock()

    private var frame: SplatFrame?
    private var ready = false
    private var loaded = false
    private var started = false
    private var sceneModel = matrix_identity_float4x4
    private var pendingCamera: SplatCamera?
    private var sorting = false
    private var lastSortedPosition: SIMD3<Float>?
    private var lastSortTime: CFTimeInterval = 0

    private var chunk: SplatChunkGPU?
    private var chunkTable: MTLBuffer?
    private var splatCount = 0
    private var budget = 700_000
    private var center = SIMD3<Float>.zero
    private var extentValue: Float = 1
    private var floorValue: Float = 0
    private var boundsMinValue = SIMD3<Float>(repeating: -0.5)
    private var boundsMaxValue = SIMD3<Float>(repeating: 0.5)

    private let indexRing: SplatIndexBufferRing
    private let sorter = SplatIndexSorter()
    private var entries = [ChunkedSplatIndex]()
    private var depths = [Float]()

    private let minimumSortInterval: CFTimeInterval = 0.066
    private let moveThresholdSquared: Float = 0.05 * 0.05

    init(
        url: URL,
        device: MTLDevice,
        onProgress: @escaping @Sendable (String) -> Void
    ) {
        self.url = url
        self.device = device
        self.onProgress = onProgress
        self.indexRing = SplatIndexBufferRing(device: device)
    }

    var isReady: Bool {
        lock.lock(); defer { lock.unlock() }
        return ready
    }

    var placementCenter: SIMD3<Float> {
        lock.lock(); defer { lock.unlock() }
        return center
    }

    var placementExtent: Float {
        lock.lock(); defer { lock.unlock() }
        return extentValue
    }

    var placementFloorY: Float {
        lock.lock(); defer { lock.unlock() }
        return floorValue
    }

    var boundsMin: SIMD3<Float> {
        lock.lock(); defer { lock.unlock() }
        return boundsMinValue
    }

    var boundsMax: SIMD3<Float> {
        lock.lock(); defer { lock.unlock() }
        return boundsMaxValue
    }

    var chunkCount: Int { 1 }
    var statusDetail: String { "direct PLY" }
    func residentChunkCount() -> Int { 1 }

    func start() {
        lock.lock()
        guard !started else { lock.unlock(); return }
        started = true
        lock.unlock()
        queue.async { [weak self] in self?.load() }
    }

    func setBudget(_ value: Int) {
        lock.lock()
        budget = max(0, min(2_000_000, value))
        lastSortedPosition = nil
        let camera = pendingCamera
        lock.unlock()
        if let camera { update(camera: camera) }
    }

    func setSceneModel(_ model: simd_float4x4) {
        lock.lock()
        if !Self.sameMatrix(sceneModel, model) {
            sceneModel = model
            // Depth order depends on the scene transform, not just the head.
            lastSortedPosition = nil
        }
        let camera = pendingCamera
        lock.unlock()
        if let camera { update(camera: camera) }
    }

    private static func sameMatrix(_ a: simd_float4x4, _ b: simd_float4x4) -> Bool {
        for column in 0..<4 {
            for row in 0..<4 where abs(a[column][row] - b[column][row]) > 1e-5 {
                return false
            }
        }
        return true
    }

    func currentFrame() -> SplatFrame? {
        lock.lock(); defer { lock.unlock() }
        return frame
    }

    func update(camera: SplatCamera) {
        lock.lock()
        pendingCamera = camera
        guard loaded, !sorting else {
            lock.unlock()
            return
        }
        let moved = simd_distance_squared(camera.position, lastSortedPosition ?? SIMD3(repeating: .greatestFiniteMagnitude))
            > moveThresholdSquared
        guard moved, CACurrentMediaTime() - lastSortTime >= minimumSortInterval else {
            lock.unlock()
            return
        }
        sorting = true
        lock.unlock()
        queue.async { [weak self] in self?.drainSorts() }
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

            let focus = Self.focusBounds(pointer, count: count)
            let fullBounds = Self.fullBounds(pointer, count: count)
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
            center = focus.center
            extentValue = focus.extent
            floorValue = focus.floorY
            boundsMinValue = fullBounds.min
            boundsMaxValue = fullBounds.max
            loaded = true
            let camera = pendingCamera
            lock.unlock()

            // Keep the renderer on "loading" until the first order is ready;
            // an unsorted alpha-blended frame looks like scrambled blobs.
            if let camera {
                sortAndPublish(camera: camera)
            } else {
                lock.lock()
                ready = true
                lock.unlock()
            }
            let totalMS = (CACurrentMediaTime() - loadStart) * 1000
            SplatStats.shared.recordBuild(
                totalMS: totalMS,
                cutMS: 0,
                sortMS: 0,
                bufferMS: totalMS,
                splats: count,
                coarse: 0,
                leaves: count,
                budget: 0
            )
            SplatStats.shared.recordChunks(resident: 1, total: 1)
            SplatStats.shared.recordDirectPLY(true)
            onProgress("PLY ready: \(count) splats")
        } catch {
            SplatLog.write("PLY load failed: \(error)")
            onProgress("PLY failed: \(error.localizedDescription)")
        }
    }

    // MARK: - Sorting

    private func drainSorts() {
        while true {
            lock.lock()
            let camera = pendingCamera
            pendingCamera = nil
            if camera == nil {
                sorting = false
                lock.unlock()
                return
            }
            lock.unlock()
            guard let camera else { return }
            if needsSort(camera: camera) {
                sortAndPublish(camera: camera)
            }
        }
    }

    private func needsSort(camera: SplatCamera) -> Bool {
        lock.lock()
        let position = lastSortedPosition
        lock.unlock()
        guard let position else { return true }
        // Radial order depends on camera position only; head rotation alone
        // never requires a re-sort.
        return simd_distance_squared(position, camera.position) > moveThresholdSquared
    }

    private func sortAndPublish(camera: SplatCamera) {
        let sortStart = CACurrentMediaTime()
        lock.lock()
        let chunkObject = chunk
        let buffer = chunkObject?.splatBuffer
        let table = chunkTable
        let model = sceneModel
        let count = splatCount
        let entriesSnapshot = entries
        let budgetNow = budget
        let shDegree = chunkObject?.shDegree ?? 0
        // Take sole ownership of the depth scratch so filling it does not
        // trigger a copy-on-write allocation on every sort.
        var depths = self.depths
        self.depths = []
        lock.unlock()
        guard let buffer, let table, count > 0 else { return }

        let splatPointer = buffer.contents().bindMemory(to: SplatGPU.self, capacity: count)
        if depths.count != count {
            depths = [Float](repeating: 0, count: count)
        }
        for i in 0..<count {
            let p = splatPointer[i].position
            let world = model * SIMD4<Float>(p.x, p.y, p.z, 1)
            depths[i] = simd_distance_squared(
                SIMD3<Float>(world.x, world.y, world.z),
                camera.position
            )
        }

        guard let acquired = indexRing.acquire(minimumCount: count) else {
            return
        }
        let indexBuffer = acquired.buffer
        let indexPointer = acquired.pointer
        let lease = acquired.lease
        entriesSnapshot.withUnsafeBufferPointer { entryBuffer in
            depths.withUnsafeBufferPointer { depthBuffer in
                sorter.sort(
                    entries: entryBuffer.baseAddress!,
                    depths: depthBuffer.baseAddress!,
                    count: count,
                    into: indexPointer
                )
            }
        }
        let sortMS = (CACurrentMediaTime() - sortStart) * 1000

        let next = SplatFrame(
            chunkTable: table,
            chunkTableCount: 1,
            indexBuffer: indexBuffer,
            lease: lease,
            chunks: chunkObject.map { [$0] } ?? [],
            count: count,
            indexedSplatCount: min(count, 1024),
            splitCounts: [],
            coarseCount: 0,
            leafCount: count,
            shDegree: shDegree,
            builtAt: CACurrentMediaTime()
        )
        lock.lock()
        frame = next
        lastSortedPosition = camera.position
        lastSortTime = CACurrentMediaTime()
        ready = true
        self.depths = depths
        lock.unlock()
        SplatStats.shared.recordBuild(
            totalMS: sortMS,
            cutMS: 0,
            sortMS: sortMS,
            bufferMS: 0,
            splats: count,
            coarse: 0,
            leaves: count,
            budget: budgetNow
        )
    }

    // MARK: - Placement

    private struct Focus {
        var center: SIMD3<Float>
        var extent: Float
        var floorY: Float
    }

    private static func focusBounds(
        _ pointer: UnsafeMutablePointer<SplatGPU>,
        count: Int
    ) -> Focus {
        let cell: Float = 5
        let radius: Float = 8
        let detailScale: Float = 2
        var grid: [SIMD3<Int32>: Int] = [:]
        grid.reserveCapacity(8192)
        for i in 0..<count {
            let s = pointer[i]
            guard Float(s.colorOpacity.w) > 0.002 else { continue }
            guard s.maxAxisStdDev.isFinite, s.maxAxisStdDev < detailScale else { continue }
            let p = s.position
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { continue }
            let key = SIMD3<Int32>(
                Int32(floor(p.x / cell)),
                Int32(floor(p.y / cell)),
                Int32(floor(p.z / cell))
            )
            grid[key, default: 0] += 1
        }
        guard let peak = grid.max(by: { $0.value < $1.value }), peak.value >= 64 else {
            return fallbackBounds(pointer, count: count)
        }
        let peakCenter = (SIMD3<Float>(
            Float(peak.key.x), Float(peak.key.y), Float(peak.key.z)
        ) + SIMD3(repeating: 0.5)) * cell

        var xs: [Float] = []
        var ys: [Float] = []
        var zs: [Float] = []
        xs.reserveCapacity(400_000)
        ys.reserveCapacity(400_000)
        zs.reserveCapacity(400_000)
        for i in 0..<count {
            let s = pointer[i]
            guard Float(s.colorOpacity.w) > 0.002 else { continue }
            guard s.maxAxisStdDev.isFinite, s.maxAxisStdDev < detailScale else { continue }
            let p = s.position
            guard p.x.isFinite, p.y.isFinite, p.z.isFinite else { continue }
            guard simd_distance(SIMD3<Float>(p.x, p.y, p.z), peakCenter) < radius else { continue }
            xs.append(p.x); ys.append(p.y); zs.append(p.z)
        }
        guard xs.count >= 16 else { return fallbackBounds(pointer, count: count) }
        xs.sort(); ys.sort(); zs.sort()
        func pick(_ a: [Float], _ p: Double) -> Float {
            a[min(a.count - 1, Int(Double(a.count - 1) * p))]
        }
        let lo = SIMD3<Float>(pick(xs, 0.005), pick(ys, 0.005), pick(zs, 0.005))
        let hi = SIMD3<Float>(pick(xs, 0.995), pick(ys, 0.995), pick(zs, 0.995))
        let extent = hi - lo
        let maxExtent = max(extent.x, max(extent.y, extent.z))
        guard maxExtent.isFinite, maxExtent >= 0.01 else {
            return fallbackBounds(pointer, count: count)
        }
        return Focus(center: (lo + hi) * 0.5, extent: maxExtent, floorY: lo.y)
    }

    private static func fullBounds(
        _ pointer: UnsafeMutablePointer<SplatGPU>,
        count: Int
    ) -> (min: SIMD3<Float>, max: SIMD3<Float>) {
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for i in 0..<count {
            let s = pointer[i]
            guard Float(s.colorOpacity.w) > 0.002 else { continue }
            let p = s.position
            let point = SIMD3<Float>(p.x, p.y, p.z)
            guard point.x.isFinite, point.y.isFinite, point.z.isFinite else { continue }
            lo = simd_min(lo, point)
            hi = simd_max(hi, point)
        }
        guard lo.x.isFinite else {
            return (
                SIMD3<Float>(repeating: -0.5),
                SIMD3<Float>(repeating: 0.5)
            )
        }
        return (lo, hi)
    }

    private static func fallbackBounds(
        _ pointer: UnsafeMutablePointer<SplatGPU>,
        count: Int
    ) -> Focus {
        var lo = SIMD3<Float>(repeating: .greatestFiniteMagnitude)
        var hi = SIMD3<Float>(repeating: -.greatestFiniteMagnitude)
        for i in 0..<count {
            guard Float(pointer[i].colorOpacity.w) > 0.002 else { continue }
            let p = pointer[i].position
            let point = SIMD3<Float>(p.x, p.y, p.z)
            guard point.x.isFinite, point.y.isFinite, point.z.isFinite else { continue }
            lo = simd_min(lo, point)
            hi = simd_max(hi, point)
        }
        guard lo.x.isFinite else { return Focus(center: .zero, extent: 1, floorY: 0) }
        let extent = hi - lo
        return Focus(
            center: (lo + hi) * 0.5,
            extent: max(extent.x, max(extent.y, extent.z)),
            floorY: lo.y
        )
    }
}

// MARK: - PLY parsing

@inline(__always)
private func plyFloat(_ raw: UnsafeRawBufferPointer, _ offset: Int) -> Float {
    raw.loadUnaligned(fromByteOffset: offset, as: Float.self)
}

private enum PLYError: LocalizedError {
    case invalid(String)
    var errorDescription: String? {
        switch self { case .invalid(let text): return text }
    }
}

private struct PLYLayout {
    let count: Int
    let dataOffset: Int
    let strideBytes: Int
    let shDegree: Int
    let shTriplets: Int
    let shCoefficientOffsets: [SIMD3<Int>]
    private let offsets: [String: Int]
    private let data: Data

    init(data: Data) throws {
        self.data = data
        let headerEnd = try Self.headerEnd(in: data)
        let header = String(decoding: data.prefix(headerEnd), as: UTF8.self)
        let lines = header.split(whereSeparator: \.isNewline).map(String.init)
        guard lines.first?.trimmingCharacters(in: .whitespaces) == "ply" else {
            throw PLYError.invalid("Not a PLY file")
        }
        guard lines.contains(where: { $0.contains("binary_little_endian") }) else {
            throw PLYError.invalid("Only binary_little_endian PLY is supported")
        }

        struct Element {
            var name: String
            var count: Int
            var properties: [(type: String, name: String)]
            var hasList = false
        }

        var elements: [Element] = []
        var current: Element?
        for line in lines.dropFirst() {
            let fields = line.split(separator: " ").map(String.init)
            guard let first = fields.first else { continue }
            if first == "element" {
                if let current { elements.append(current) }
                guard fields.count >= 3, let count = Int(fields[2]) else {
                    throw PLYError.invalid("Malformed PLY element line: \(line)")
                }
                current = Element(name: fields[1], count: count, properties: [])
            } else if first == "property", current != nil {
                if fields.count >= 2, fields[1] == "list" {
                    current?.hasList = true
                } else if fields.count >= 3 {
                    current?.properties.append((fields[1], fields[2]))
                }
            }
        }
        if let current { elements.append(current) }

        // PLY files may declare elements before `vertex` (Apple captures do:
        // extrinsic, intrinsic, image_size, flags). Their payload precedes the
        // vertex payload, so the vertex offset is the sum of every earlier
        // element's size, not just the end of the header.
        let typeSize: [String: Int] = [
            "char": 1, "uchar": 1, "int8": 1, "uint8": 1,
            "short": 2, "ushort": 2, "int16": 2, "uint16": 2,
            "int": 4, "uint": 4, "int32": 4, "uint32": 4, "float": 4,
            "double": 8, "float64": 8
        ]

        var vertexCount: Int?
        var vertexOffset: Int?
        var vertexStride: Int?
        var vertexOffsets: [String: Int] = [:]
        var vertexPropertyNames: [String] = []
        var dataOffset = headerEnd

        for element in elements {
            if element.hasList {
                // List elements have a variable stride. The viewer never needs
                // data after `vertex`, so only reject lists that precede it.
                if vertexCount == nil {
                    throw PLYError.invalid(
                        "PLY list properties before the vertex element are not supported"
                    )
                }
                break
            }
            var stride = 0
            var floatOffsets: [String: Int] = [:]
            for property in element.properties {
                guard let size = typeSize[property.type] else {
                    throw PLYError.invalid("Unsupported PLY property type \(property.type)")
                }
                if property.type == "float" {
                    floatOffsets[property.name] = stride
                }
                stride += size
            }
            if element.name == "vertex" {
                guard element.count > 0 else {
                    throw PLYError.invalid("PLY has no vertices")
                }
                vertexCount = element.count
                vertexOffset = dataOffset
                vertexStride = stride
                vertexOffsets = floatOffsets
                vertexPropertyNames = element.properties.map(\.name)
            }
            dataOffset += element.count * stride
        }

        guard let count = vertexCount,
              let vertexOffset,
              let vertexStride else {
            throw PLYError.invalid("PLY has no vertex element")
        }
        let required = [
            "x", "y", "z", "rot_0", "rot_1", "rot_2", "rot_3",
            "scale_0", "scale_1", "scale_2", "opacity",
            "f_dc_0", "f_dc_1", "f_dc_2"
        ]
        for name in required where vertexOffsets[name] == nil {
            throw PLYError.invalid("PLY is missing float property \(name)")
        }
        let needed = vertexOffset + count * vertexStride
        guard data.count >= needed else {
            throw PLYError.invalid("PLY is truncated (\(data.count) < \(needed) bytes)")
        }

        // Higher-order SH lives in consecutive f_rest_0..N-1 properties,
        // stored channel-by-channel (all R, then all G, then all B). Collect
        // the run and interleave it into RGB coefficient triplets.
        // `vertexOffsets` stores byte offsets within a vertex record.
        func byteOffset(_ name: String) -> Int {
            vertexOffsets[name]!
        }
        var restCount = 0
        while vertexOffsets["f_rest_\(restCount)"] != nil { restCount += 1 }
        let declaredRestCount = vertexPropertyNames.filter {
            $0.hasPrefix("f_rest_")
        }.count
        let shDegree: Int
        let shTriplets: Int
        var shCoefficientOffsets: [SIMD3<Int>] = []
        if restCount == 0 {
            guard declaredRestCount == 0 else {
                throw PLYError.invalid("PLY has non-contiguous f_rest properties")
            }
            shDegree = 0
            shTriplets = 0
        } else {
            guard declaredRestCount == restCount else {
                throw PLYError.invalid("PLY has non-contiguous f_rest properties")
            }
            guard restCount % 3 == 0 else {
                throw PLYError.invalid("PLY f_rest count \(restCount) is not divisible by 3")
            }
            let extraCoefficients = restCount / 3
            switch extraCoefficients {
            case 3: shDegree = 1
            case 8: shDegree = 2
            case 15: shDegree = 3
            default:
                throw PLYError.invalid(
                    "PLY f_rest count \(restCount) does not match SH degree 1-3"
                )
            }
            shTriplets = extraCoefficients
            shCoefficientOffsets = (0..<extraCoefficients).map { coefficient in
                SIMD3(
                    byteOffset("f_rest_\(coefficient)"),
                    byteOffset("f_rest_\(coefficient + extraCoefficients)"),
                    byteOffset("f_rest_\(coefficient + 2 * extraCoefficients)")
                )
            }
        }

        self.count = count
        self.dataOffset = vertexOffset
        self.strideBytes = vertexStride
        self.shDegree = shDegree
        self.shTriplets = shTriplets
        self.shCoefficientOffsets = shCoefficientOffsets
        self.offsets = vertexOffsets
    }

    private static func headerEnd(in data: Data) throws -> Int {
        let marker = Data("end_header".utf8)
        guard let range = data.range(of: marker) else {
            throw PLYError.invalid("PLY header has no end_header")
        }
        var end = range.upperBound
        if end < data.count, data[end] == 0x0D { end += 1 }
        if end < data.count, data[end] == 0x0A { end += 1 }
        return end
    }

    func decode(
        into pointer: UnsafeMutablePointer<SplatGPU>,
        shPointer: UnsafeMutablePointer<Float16>?,
        shTriplets: Int
    ) throws {
        // Resolve property offsets once; the hot loop below only does typed
        // unaligned loads.
        // `offsets` stores byte offsets within a vertex record.
        func byteOffset(_ name: String) -> Int {
            offsets[name]!
        }
        let ox = byteOffset("x")
        let oy = byteOffset("y")
        let oz = byteOffset("z")
        let orot0 = byteOffset("rot_0")
        let orot1 = byteOffset("rot_1")
        let orot2 = byteOffset("rot_2")
        let orot3 = byteOffset("rot_3")
        let oscale0 = byteOffset("scale_0")
        let oscale1 = byteOffset("scale_1")
        let oscale2 = byteOffset("scale_2")
        let oopacity = byteOffset("opacity")
        let odc0 = byteOffset("f_dc_0")
        let odc1 = byteOffset("f_dc_1")
        let odc2 = byteOffset("f_dc_2")
        let dataOffset = self.dataOffset
        let strideBytes = self.strideBytes
        let shOffsets = shTriplets == shCoefficientOffsets.count
            ? shCoefficientOffsets
            : []
        let shStride = shTriplets * 3
        let workers = max(1, min(8, ProcessInfo.processInfo.activeProcessorCount))
        let perWorker = (count + workers - 1) / workers

        data.withUnsafeBytes { raw in
            DispatchQueue.concurrentPerform(iterations: workers) { worker in
                let start = worker * perWorker
                let end = min(count, start + perWorker)
                guard start < end else { return }
                @inline(__always)
                func clampLogScale(_ value: Float) -> Float {
                    value.isFinite ? min(max(value, -20), 5.5) : -20
                }
                @inline(__always)
                func channel(_ value: Float, _ scale: Float, _ bias: Float) -> Float {
                    guard value.isFinite else { return 0 }
                    return min(1, max(0, bias + scale * value))
                }
                for i in start..<end {
                    let base = dataOffset + i * strideBytes
                    let px = plyFloat(raw, base + ox)
                    let py = plyFloat(raw, base + oy)
                    let pz = plyFloat(raw, base + oz)
                    let c0 = channel(plyFloat(raw, base + odc0), 0.28209479177387814, 0.5)
                    let c1 = channel(plyFloat(raw, base + odc1), 0.28209479177387814, 0.5)
                    let c2 = channel(plyFloat(raw, base + odc2), 0.28209479177387814, 0.5)
                    let logit = plyFloat(raw, base + oopacity)
                    let alpha = logit.isFinite
                        ? 1 / (1 + exp(-min(max(logit, -30), 30)))
                        : 0
                    let scale = SIMD3<Float>(
                        exp(clampLogScale(plyFloat(raw, base + oscale0))),
                        exp(clampLogScale(plyFloat(raw, base + oscale1))),
                        exp(clampLogScale(plyFloat(raw, base + oscale2)))
                    )
                    let quaternion = SIMD4<Float>(
                        plyFloat(raw, base + orot1),
                        plyFloat(raw, base + orot2),
                        plyFloat(raw, base + orot3),
                        plyFloat(raw, base + orot0)
                    )
                    // Invalid positions must not reach the covariance math or
                    // the shader; store an invisible degenerated splat instead.
                    if !px.isFinite || !py.isFinite || !pz.isFinite {
                        pointer[i] = SplatGPU.make(
                            center: .zero,
                            scale: SIMD3(repeating: 1e-8),
                            quaternion: SIMD4(0, 0, 0, 1),
                            opacity: 0,
                            color: .zero,
                            shape: 0,
                            linearBaseColor: shTriplets == 0
                        )
                        if let shPointer {
                            for d in 0..<shStride {
                                shPointer[i * shStride + d] = 0
                            }
                        }
                        continue
                    }
                    pointer[i] = SplatGPU.make(
                        center: SIMD3(px, py, pz),
                        scale: scale,
                        quaternion: quaternion,
                        opacity: alpha,
                        color: SIMD3(c0, c1, c2),
                        shape: 0,
                        linearBaseColor: shTriplets == 0
                    )
                    if let shPointer, !shOffsets.isEmpty {
                        let destination = i * shStride
                        for (coefficient, offset) in shOffsets.enumerated() {
                            let out = destination + coefficient * 3
                            shPointer[out + 0] = Float16(plyFloat(raw, base + offset.x))
                            shPointer[out + 1] = Float16(plyFloat(raw, base + offset.y))
                            shPointer[out + 2] = Float16(plyFloat(raw, base + offset.z))
                        }
                    }
                }
            }
        }
    }
}
