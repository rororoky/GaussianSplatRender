/*
 PLY binary little-endian header and vertex decoder for standard 3DGS files.

 Kept separate from SplatPLYSource so parsing/decoding can be tested and reused
 without the streaming frame source.
*/

import Foundation
import Metal
import simd

// MARK: - PLY parsing

@inline(__always)
func plyFloat(_ raw: UnsafeRawBufferPointer, _ offset: Int) -> Float {
    raw.loadUnaligned(fromByteOffset: offset, as: Float.self)
}

enum PLYError: LocalizedError {
    case invalid(String)
    var errorDescription: String? {
        switch self { case .invalid(let text): return text }
    }
}

struct PLYLayout {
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
