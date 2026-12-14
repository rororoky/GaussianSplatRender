/*
 Raw DEFLATE and RAD property decoding.

 Spark writes RAD chunk properties with flate2's DeflateEncoder, which is a
 raw DEFLATE stream (RFC 1951), not a zlib wrapper (RFC 1950). zlib's
 inflateInit2 with windowBits = -15 is the correct decoder.
*/

import Foundation
import zlib

nonisolated enum RADBinaryError: Error, LocalizedError {
    case inflateFailed(String)
    case truncated
    case unsupportedEncoding(String)
    case invalidData(String)

    var errorDescription: String? {
        switch self {
        case .inflateFailed(let message): "DEFLATE 解压失败：\(message)"
        case .truncated: "RAD 数据被截断"
        case .unsupportedEncoding(let name): "不支持的 RAD 编码：\(name)"
        case .invalidData(let message): "RAD 数据无效：\(message)"
        }
    }
}

// MARK: - Raw DEFLATE

nonisolated func inflateRaw(_ input: Data) throws -> Data {
    guard !input.isEmpty else { return Data() }

    var stream = z_stream()
    let initResult = inflateInit2_(
        &stream,
        -15,
        zlibVersion(),
        Int32(MemoryLayout<z_stream>.size)
    )
    guard initResult == Z_OK else {
        throw RADBinaryError.inflateFailed("inflateInit2 \(initResult)")
    }
    defer { inflateEnd(&stream) }

    let chunkSize = 64 * 1024
    var output = Data()
    output.reserveCapacity(max(input.count * 3, chunkSize))
    var outputBuffer = [UInt8](repeating: 0, count: chunkSize)

    return try input.withUnsafeBytes { inputRaw in
        guard let inputBase = inputRaw.baseAddress else { return Data() }
        stream.next_in = UnsafeMutablePointer<Bytef>(
            mutating: inputBase.assumingMemoryBound(to: Bytef.self)
        )
        stream.avail_in = uInt(min(inputRaw.count, Int(UInt32.max)))

        while true {
            let produced: Int = try outputBuffer.withUnsafeMutableBytes { outRaw in
                guard let outBase = outRaw.baseAddress else { return 0 }
                stream.next_out = outBase.assumingMemoryBound(to: Bytef.self)
                stream.avail_out = uInt(chunkSize)

                let result = inflate(&stream, Z_NO_FLUSH)
                if result != Z_OK && result != Z_STREAM_END {
                    if result == Z_BUF_ERROR && stream.avail_in == 0 {
                        throw RADBinaryError.truncated
                    }
                    throw RADBinaryError.inflateFailed("inflate \(result)")
                }
                let count = chunkSize - Int(stream.avail_out)
                if count > 0 {
                    output.append(outBase.assumingMemoryBound(to: UInt8.self), count: count)
                }
                if result == Z_STREAM_END { return -1 }
                if count == 0 && stream.avail_in == 0 {
                    throw RADBinaryError.truncated
                }
                return count
            }
            if produced < 0 { break }
        }
        return output
    }
}

// MARK: - Property decoding

nonisolated func decodeFloatProperty(
    _ data: Data,
    encoding: RADPropertyEncoding,
    dims: Int,
    count: Int,
    minimum: Float?,
    maximum: Float?
) throws -> [Float] {
    let neededBytes: Int
    switch encoding {
    case .f32, .f32LeBytes:
        neededBytes = count * dims * 4
    case .f16, .f16LeBytes, .lnF16:
        neededBytes = count * dims * 2
    case .r8, .r8Delta, .s8, .s8Delta, .ln0R8:
        neededBytes = count * dims
    case .oct88r8:
        neededBytes = count * 3
    case .u16, .u32:
        throw RADBinaryError.unsupportedEncoding("float property with \(encoding.rawValue)")
    }
    guard data.count >= neededBytes else {
        throw RADBinaryError.truncated
    }

    var result = [Float](repeating: 0, count: dims * count)
    return try data.withUnsafeBytes { raw in
        // The property payload length was validated by the caller; read with
        // typed unaligned loads instead of a per-byte bounds-checked accessor.
        func f32(_ offset: Int) -> Float {
            raw.loadUnaligned(fromByteOffset: offset, as: Float.self)
        }
        func f16(_ offset: Int) -> Float {
            Float(raw.loadUnaligned(fromByteOffset: offset, as: Float16.self))
        }

        switch encoding {
        case .f32:
            for dim in 0..<dims {
                let plane = dim * count * 4
                for splat in 0..<count {
                    result[splat * dims + dim] = f32(plane + splat * 4)
                }
            }

        case .f16:
            for dim in 0..<dims {
                let plane = dim * count * 2
                for splat in 0..<count {
                    result[splat * dims + dim] = f16(plane + splat * 2)
                }
            }

        case .f32LeBytes:
            let stride = count * dims
            for dim in 0..<dims {
                let plane = dim * count
                for splat in 0..<count {
                    let base = plane + splat
                    let bits = UInt32(raw[base])
                        | (UInt32(raw[base + stride]) << 8)
                        | (UInt32(raw[base + stride * 2]) << 16)
                        | (UInt32(raw[base + stride * 3]) << 24)
                    result[splat * dims + dim] = Float(bitPattern: bits)
                }
            }

        case .f16LeBytes:
            let stride = count * dims
            for dim in 0..<dims {
                let plane = dim * count
                for splat in 0..<count {
                    let base = plane + splat
                    let bits = UInt16(raw[base]) | (UInt16(raw[base + stride]) << 8)
                    result[splat * dims + dim] = Float(Float16(bitPattern: bits))
                }
            }

        case .r8, .r8Delta:
            let low = minimum ?? 0
            let high = maximum ?? 1
            let span = high - low
            for dim in 0..<dims {
                let plane = dim * count
                var last: UInt8 = 0
                for splat in 0..<count {
                    var byte = raw[plane + splat]
                    if encoding == .r8Delta {
                        last = last &+ byte
                        byte = last
                    }
                    result[splat * dims + dim] = (Float(byte) / 255) * span + low
                }
            }

        case .s8, .s8Delta:
            let scale = maximum ?? 1
            for dim in 0..<dims {
                let plane = dim * count
                var last: UInt8 = 0
                for splat in 0..<count {
                    var byte = raw[plane + splat]
                    if encoding == .s8Delta {
                        last = last &+ byte
                        byte = last
                    }
                    result[splat * dims + dim] = Float(Int8(bitPattern: byte)) / 127 * scale
                }
            }

        case .ln0R8:
            let low = minimum ?? -12
            let high = maximum ?? 9
            let step = (high - low) / 254
            for dim in 0..<dims {
                let plane = dim * count
                for splat in 0..<count {
                    let byte = raw[plane + splat]
                    result[splat * dims + dim] = byte == 0
                        ? 0
                        : exp(low + Float(byte - 1) * step)
                }
            }

        case .lnF16:
            for dim in 0..<dims {
                let plane = dim * count * 2
                for splat in 0..<count {
                    result[splat * dims + dim] = exp(f16(plane + splat * 2))
                }
            }

        case .oct88r8:
            guard dims == 4 else {
                throw RADBinaryError.invalidData("oct88r8 must decode to 4 components")
            }
            for splat in 0..<count {
                let index = splat * 3
                let quat = decodeQuatOct888(
                    raw[index], raw[index + 1], raw[index + 2]
                )
                result[splat * 4 + 0] = quat.0
                result[splat * 4 + 1] = quat.1
                result[splat * 4 + 2] = quat.2
                result[splat * 4 + 3] = quat.3
            }

        case .u16, .u32:
            throw RADBinaryError.unsupportedEncoding("float property with \(encoding.rawValue)")
        }

        return result
    }
}

nonisolated func decodeIntegerProperty(
    _ data: Data,
    encoding: RADPropertyEncoding,
    count: Int
) throws -> [Int] {
    try data.withUnsafeBytes { raw in
        switch encoding {
        case .u16:
            guard data.count >= count * 2 else { throw RADBinaryError.truncated }
            var result = [Int](repeating: 0, count: count)
            for i in 0..<count {
                result[i] = Int(raw.loadUnaligned(fromByteOffset: i * 2, as: UInt16.self))
            }
            return result
        case .u32:
            guard data.count >= count * 4 else { throw RADBinaryError.truncated }
            var result = [Int](repeating: 0, count: count)
            for i in 0..<count {
                result[i] = Int(raw.loadUnaligned(fromByteOffset: i * 4, as: UInt32.self))
            }
            return result
        default:
            throw RADBinaryError.unsupportedEncoding(encoding.rawValue)
        }
    }
}

// MARK: - Spark's compact quaternion / scale codecs

@inline(__always)
nonisolated func decodeQuatOct888(_ u: UInt8, _ v: UInt8, _ r: UInt8) -> (Float, Float, Float, Float) {
    var x = Float(u) / 255 * 2 - 1
    var y = Float(v) / 255 * 2 - 1
    let z = 1 - abs(x) - abs(y)
    let t = max(-z, 0)
    x = x >= 0 ? x - t : x + t
    y = y >= 0 ? y - t : y + t
    let length = max(sqrt(x * x + y * y + z * z), 1e-12)
    let axis = (x / length, y / length, z / length)

    let halfTheta = Float(r) / 255 * 0.5 * .pi
    let s = sin(halfTheta)
    let w = cos(halfTheta)
    return (axis.0 * s, axis.1 * s, axis.2 * s, w)
}
