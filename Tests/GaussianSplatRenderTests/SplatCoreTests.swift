import XCTest
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

final class SplatLayoutTests: XCTestCase {
    func testGPULayoutStridesMatchShader() {
        SplatGPUFormat.validateLayout()
    }
}

final class SplatSortTests: XCTestCase {
    func testRadixSortOrdersFarToNear() {
        let count = 12_345
        let entries = (0..<count).map {
            ChunkedSplatIndex(
                chunkIndex: UInt16($0 % 17),
                splatIndex: UInt32($0)
            )
        }
        let depths = (0..<count).map { Float(($0 * 7919) % count) }
        var output = [ChunkedSplatIndex](
            repeating: ChunkedSplatIndex(chunkIndex: 0, splatIndex: 0),
            count: count
        )
        let sorter = SplatIndexSorter()
        entries.withUnsafeBufferPointer { entryBuffer in
            depths.withUnsafeBufferPointer { depthBuffer in
                output.withUnsafeMutableBufferPointer { outputBuffer in
                    sorter.sort(
                        entries: entryBuffer.baseAddress!,
                        depths: depthBuffer.baseAddress!,
                        count: count,
                        into: outputBuffer.baseAddress!
                    )
                }
            }
        }
        var previous = Float.greatestFiniteMagnitude
        for entry in output {
            let depth = depths[Int(entry.splatIndex)]
            XCTAssertLessThanOrEqual(depth, previous)
            XCTAssertEqual(entry.chunkIndex, UInt16(Int(entry.splatIndex) % 17))
            previous = depth
        }
    }

    func testParallelRadixSortOrdersLargeInput() {
        let count = 250_000
        let entries = (0..<count).map {
            ChunkedSplatIndex(chunkIndex: UInt16($0 % 3), splatIndex: UInt32($0))
        }
        let depths = (0..<count).map { Float(($0 * 104_729) % count) }
        var output = [ChunkedSplatIndex](
            repeating: ChunkedSplatIndex(chunkIndex: 0, splatIndex: 0),
            count: count
        )
        let sorter = SplatIndexSorter()
        entries.withUnsafeBufferPointer { entryBuffer in
            depths.withUnsafeBufferPointer { depthBuffer in
                output.withUnsafeMutableBufferPointer { outputBuffer in
                    sorter.sort(
                        entries: entryBuffer.baseAddress!,
                        depths: depthBuffer.baseAddress!,
                        count: count,
                        into: outputBuffer.baseAddress!
                    )
                }
            }
        }
        var previous = Float.greatestFiniteMagnitude
        for entry in output {
            let depth = depths[Int(entry.splatIndex)]
            XCTAssertLessThanOrEqual(depth, previous)
            previous = depth
        }
    }
}

final class SplatPlacementTests: XCTestCase {
    func testFixedInteriorModelMapsSceneLocalToWorld() {
        let model = SplatPlacementSolver.fixedInteriorModel(eyeHeight: 1.6)
        let origin = model * SIMD4<Float>(0, 0, 0, 1)
        XCTAssertEqual(origin.x, 0, accuracy: 1e-6)
        XCTAssertEqual(origin.y, -1.6, accuracy: 1e-6)
        XCTAssertEqual(origin.z, 0, accuracy: 1e-6)
    }

    func testAutomaticObjectModelFramesCenterTwoMetresAhead() {
        let head = matrix_identity_float4x4
        let model = SplatPlacementSolver.automaticModel(
            head: head,
            center: SIMD3(0, 1, 0),
            extent: 2,
            floorY: 0,
            walkIn: false
        )
        let mapped = model * SIMD4<Float>(0, 1, 0, 1)
        XCTAssertEqual(mapped.x, 0, accuracy: 1e-5)
        XCTAssertEqual(mapped.y, 0, accuracy: 1e-5)
        XCTAssertEqual(mapped.z, -2, accuracy: 1e-5)
        XCTAssertFalse(SplatPlacementSolver.isWalkIn(placementExtent: 4))
        XCTAssertTrue(SplatPlacementSolver.isWalkIn(placementExtent: 4.01))
    }

    func testFocusBoundsClustersDetailLeaves() {
        var centers: [SIMD3<Float>] = []
        for x in 0..<10 {
            for y in 0..<10 {
                centers.append(SIMD3(Float(x) * 0.1 + 20, Float(y) * 0.1, 5))
            }
        }
        let fallback = SplatBounds(
            min: SIMD3(repeating: -100),
            max: SIMD3(repeating: 100)
        )
        let bounds = SplatPlacementBoundsAnalyzer.focusBounds(
            count: centers.count,
            detailCenter: { centers[$0] },
            fallback: fallback
        )
        // The peak 5 m cell contains point (20, 0, 5), while a few 0.9 m
        // spread points within the 8 m focus radius are included — the result
        // should be dramatically tighter than the fallback.
        XCTAssertLessThan(bounds.extent, 10)
        XCTAssertGreaterThan(bounds.min.x, 10)
        XCTAssertNotEqual(bounds, fallback)
    }

    func testRobustBoundsIgnoresOutliers() {
        var centers = (0..<1000).map {
            SIMD3(Float($0) * 0.01, 0, 0)
        }
        centers.append(SIMD3(10_000, 0, 0))
        let fallback = SplatBounds.unit
        let bounds = SplatPlacementBoundsAnalyzer.robustBounds(
            count: centers.count,
            center: { centers[$0] },
            fallback: fallback
        )
        XCTAssertLessThan(bounds.max.x, 20)
        XCTAssertGreaterThan(bounds.min.x, -1)
    }

    func testFocusBoundsRequiresMinimumPeak() {
        let centers = [SIMD3<Float>(0, 0, 0), SIMD3<Float>(1, 0, 0)]
        let fallback = SplatBounds.unit
        let bounds = SplatPlacementBoundsAnalyzer.focusBounds(
            count: centers.count,
            detailCenter: { centers[$0] },
            fallback: fallback
        )
        XCTAssertEqual(bounds, fallback)
    }
}

final class RADCodecTests: XCTestCase {
    func testOct888QuaternionIsUnitLength() {
        for u: UInt8 in stride(from: 0, through: 255, by: 17) {
            for v: UInt8 in stride(from: 0, through: 255, by: 51) {
                let (x, y, z, w) = decodeQuatOct888(u, v, 128)
                let length = sqrt(x * x + y * y + z * z + w * w)
                XCTAssertEqual(length, 1, accuracy: 1e-4)
            }
        }
    }

    func testFloatPropertyDecodingFormats() throws {
        // RAD stores f32 properties column-major: all x values, then y, then z.
        let values: [Float] = [1, 2, 3, 4, 5, 6]
        let data = values.withUnsafeBytes { Data($0) }
        let decoded = try decodeFloatProperty(
            data,
            encoding: .f32,
            dims: 3,
            count: 2,
            minimum: nil,
            maximum: nil
        )
        XCTAssertEqual(decoded, [1, 3, 5, 2, 4, 6])
    }

    func testRadExternalChunkPathEscapeRejected() throws {
        let json = """
        {"version":1,"type":"gsplat","count":1,"allChunkBytes":0,\
        "chunks":[{"offset":0,"bytes":0,"filename":"../evil.radc"}]}
        """
        let jsonData = Data(json.utf8)
        var data = Data()
        func appendU32(_ value: UInt32) {
            var little = value.littleEndian
            withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
        }
        appendU32(radMagic)
        appendU32(UInt32(jsonData.count))
        data.append(jsonData)
        let padded = roundUp8(jsonData.count)
        data.append(Data(count: padded - jsonData.count))
        let tempRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("rad-path-test-\(UUID().uuidString)")
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: tempRoot) }
        let file = tempRoot.appendingPathComponent("scene.rad")
        try data.write(to: file)
        XCTAssertThrowsError(try SplatArchive.load(radURL: file, root: tempRoot)) { error in
            XCTAssertTrue(error.localizedDescription.contains("escapes"))
        }
    }
}

final class QualityGovernorTests: XCTestCase {
    func testEffectiveBudgetRespectsFloorAndRequest() {
        var governor = SplatQualityGovernor(qualityEnabled: false, budgetEnabled: true)
        XCTAssertEqual(governor.effectiveBudget(userBudget: 700_000), 700_000)
        governor = SplatQualityGovernor(qualityEnabled: true, budgetEnabled: true)
        XCTAssertEqual(governor.effectiveBudget(userBudget: 20_000), 20_000)
        XCTAssertEqual(
            governor.effective(userMaxStdDev: 2.8284271, thermal: .nominal).maxStdDev,
            2.8284271,
            accuracy: 1e-5
        )
    }

    func testOverrunReducesQualityThenBudget() {
        var governor = SplatQualityGovernor(qualityEnabled: true, budgetEnabled: true)
        // First update establishes the smoothed baseline; a second overrun
        // sample must move quality down.
        var changed = governor.update(
            now: 10,
            frameMS: 30,
            waitMS: 10,
            thermal: .nominal
        )
        XCTAssertTrue(changed)
        let scaleAfterFirst = governor.scale
        XCTAssertLessThan(scaleAfterFirst, 1.0)
        changed = governor.update(now: 12, frameMS: 30, waitMS: 10, thermal: .nominal)
        XCTAssertTrue(changed)
        XCTAssertLessThan(governor.scale, scaleAfterFirst)
    }
}

final class PublicConfigurationTests: XCTestCase {
    func testConfigurationValidationClampsValues() {
        let config = GaussianSplatRenderConfiguration(
            quality: GaussianSplatQualityConfiguration(
                detailBudget: -10,
                maxGaussianStdDev: 99
            ),
            compositor: GaussianSplatCompositorConfiguration(
                renderQuality: 5
            ),
            placement: .fixedInterior(eyeHeight: 99)
        )
        let validated = config.validated()
        XCTAssertEqual(validated.quality.detailBudget, 1)
        XCTAssertEqual(validated.quality.maxGaussianStdDev, 2.8284271, accuracy: 1e-5)
        XCTAssertEqual(validated.compositor.renderQuality, 1.0)
        XCTAssertEqual(validated.placement, .fixedInterior(eyeHeight: 5))
    }
}
