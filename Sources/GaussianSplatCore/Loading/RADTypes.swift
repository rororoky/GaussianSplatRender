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

nonisolated package enum RADPropertyName: String, Decodable, Sendable {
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

nonisolated package enum RADPropertyEncoding: String, Decodable, Sendable {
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

nonisolated package enum RADCompression: String, Decodable, Sendable {
    /// Despite the "gz" name Spark writes a raw DEFLATE stream (no zlib
    /// header/checksum), so decoding uses inflateInit2(windowBits: -15).
    case gz
}

nonisolated package struct RADProperty: Decodable, Sendable {
    package let offset: Int
    package let bytes: Int
    package let property: RADPropertyName
    package let encoding: RADPropertyEncoding
    package let compression: RADCompression?
    package let minimum: Float?
    package let maximum: Float?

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

nonisolated package struct RADSplatEncoding: Decodable, Sendable {
    package let rgbMin: Float?
    package let rgbMax: Float?
    package let lnScaleMin: Float?
    package let lnScaleMax: Float?
    package let sh1Max: Float?
    package let sh2Max: Float?
    package let sh3Max: Float?
    package let lodOpacity: Bool?

    package var rgbMinValue: Float { rgbMin ?? 0 }
    package var rgbMaxValue: Float { rgbMax ?? 1 }
    package var lnScaleMinValue: Float { lnScaleMin ?? -12 }
    package var lnScaleMaxValue: Float { lnScaleMax ?? 9 }
    package var sh1MaxValue: Float { sh1Max ?? 1 }
    package var sh2MaxValue: Float { sh2Max ?? 1 }
    package var sh3MaxValue: Float { sh3Max ?? 1 }
    package var lodOpacityValue: Bool { lodOpacity ?? false }
}

nonisolated package struct RADChunkRange: Decodable, Sendable {
    package let offset: Int
    package let bytes: Int
    package let filename: String?

    enum CodingKeys: String, CodingKey {
        case offset
        case bytes
        case filename
    }

    package init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        offset = (try? container.decode(Int.self, forKey: .offset)) ?? 0
        bytes = (try? container.decode(Int.self, forKey: .bytes)) ?? 0
        filename = try? container.decodeIfPresent(String.self, forKey: .filename)
    }
}

nonisolated package struct RADMeta: Decodable, Sendable {
    package let version: Int
    package let type: String
    package let count: Int
    package let maxSh: Int?
    package let lodTree: Bool?
    package let chunkSize: Int?
    package let allChunkBytes: Int
    package let chunks: [RADChunkRange]
    package let splatEncoding: RADSplatEncoding?
    package let shCodeCount: Int?
    package let comment: String?
}

nonisolated package struct RADChunkMeta: Decodable, Sendable {
    package let version: Int
    package let base: Int
    package let count: Int
    package let payloadBytes: Int
    package let maxSh: Int?
    package let lodTree: Bool?
    package let splatEncoding: RADSplatEncoding?
    package let properties: [RADProperty]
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
