/*
 RAD container types and small binary helpers.

 The RAD format is Spark 2.0's streamable Gaussian-splat container: a JSON
 header followed by independently seekable chunks. Each chunk stores splat
 properties column-wise, compressed with raw DEFLATE. This file only models the
 container; decoding lives in RADReader.swift.

 Research/demo module. It is intentionally independent of the existing PLY
 pipeline and of AppModel.
*/

import Foundation
import simd

// MARK: - Container metadata

/// `RAD0` little-endian, as written by Spark's `RadEncoder`.
let radMagic: UInt32 = 0x3044_4152
/// `RADC` little-endian, the magic at the start of every chunk.
let radChunkMagic: UInt32 = 0x4344_4152

nonisolated enum RADPropertyName: String, Decodable, Sendable {
    case center
    case alpha
    case rgb
    case scales
    case orientation
    case sh1
    case sh2
    case sh3
    case childCount = "child_count"
    case childStart = "child_start"
    case sh1Code = "sh1_code"
    case sh2Code = "sh2_code"
    case sh3Code = "sh3_code"
    case shLabel = "sh_label"
}

nonisolated enum RADPropertyEncoding: String, Decodable, Sendable {
    case f32
    case f16
    case f32LeBytes = "f32_lebytes"
    case f16LeBytes = "f16_lebytes"
    case r8
    case r8Delta = "r8_delta"
    case s8
    case s8Delta = "s8_delta"
    case ln0R8 = "ln_0r8"
    case lnF16 = "ln_f16"
    case oct88r8
    case u16
    case u32
}

nonisolated enum RADCompression: String, Decodable, Sendable {
    /// Despite the "gz" name Spark writes a raw DEFLATE stream (no zlib
    /// header/checksum), so decoding uses inflateInit2(windowBits: -15).
    case gz
}

nonisolated struct RADProperty: Decodable, Sendable {
    let offset: Int
    let bytes: Int
    let property: RADPropertyName
    let encoding: RADPropertyEncoding
    let compression: RADCompression?
    let minimum: Float?
    let maximum: Float?

    enum CodingKeys: String, CodingKey {
        case offset
        case bytes
        case property
        case encoding
        case compression
        case minimum = "min"
        case maximum = "max"
    }
}

nonisolated struct RADSplatEncoding: Decodable, Sendable {
    let rgbMin: Float?
    let rgbMax: Float?
    let lnScaleMin: Float?
    let lnScaleMax: Float?
    let sh1Max: Float?
    let sh2Max: Float?
    let sh3Max: Float?
    let lodOpacity: Bool?

    var rgbMinValue: Float { rgbMin ?? 0 }
    var rgbMaxValue: Float { rgbMax ?? 1 }
    var lnScaleMinValue: Float { lnScaleMin ?? -12 }
    var lnScaleMaxValue: Float { lnScaleMax ?? 9 }
    var sh1MaxValue: Float { sh1Max ?? 1 }
    var sh2MaxValue: Float { sh2Max ?? 1 }
    var sh3MaxValue: Float { sh3Max ?? 1 }
    var lodOpacityValue: Bool { lodOpacity ?? false }
}

nonisolated struct RADChunkRange: Decodable, Sendable {
    let offset: Int
    let bytes: Int
    let filename: String?

    enum CodingKeys: String, CodingKey {
        case offset
        case bytes
        case filename
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        offset = (try? container.decode(Int.self, forKey: .offset)) ?? 0
        bytes = (try? container.decode(Int.self, forKey: .bytes)) ?? 0
        filename = try? container.decodeIfPresent(String.self, forKey: .filename)
    }
}

nonisolated struct RADMeta: Decodable, Sendable {
    let version: Int
    let type: String
    let count: Int
    let maxSh: Int?
    let lodTree: Bool?
    let chunkSize: Int?
    let allChunkBytes: Int
    let chunks: [RADChunkRange]
    let splatEncoding: RADSplatEncoding?
    let shCodeCount: Int?
    let comment: String?
}

nonisolated struct RADChunkMeta: Decodable, Sendable {
    let version: Int
    let base: Int
    let count: Int
    let payloadBytes: Int
    let maxSh: Int?
    let lodTree: Bool?
    let splatEncoding: RADSplatEncoding?
    let properties: [RADProperty]
}

// MARK: - Small binary helpers

@inline(__always)
nonisolated func readU32LE(_ data: Data, _ offset: Int) -> UInt32 {
    data.withUnsafeBytes { raw in
        guard offset >= 0, offset + 4 <= raw.count else { return 0 }
        return UInt32(raw[offset])
            | (UInt32(raw[offset + 1]) << 8)
            | (UInt32(raw[offset + 2]) << 16)
            | (UInt32(raw[offset + 3]) << 24)
    }
}

@inline(__always)
nonisolated func roundUp8(_ value: Int) -> Int {
    (value + 7) & ~7
}
