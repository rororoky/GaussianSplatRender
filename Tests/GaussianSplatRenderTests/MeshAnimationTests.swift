import XCTest
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

// Independent minimal GMSL v1 fixture: one triangle, one material.
private func makeAnimationTestMeshLayer(
    flags: UInt16 = 0x3,
    scrollVelocity: (Float, Float)? = nil,
    sway: (Float, Float, Float, Float)? = nil
) -> GaussianMeshLayer {
    func appendU16(_ data: inout Data, _ value: UInt16) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
    }
    func appendU32(_ data: inout Data, _ value: UInt32) {
        data.append(UInt8(value & 0xFF))
        data.append(UInt8((value >> 8) & 0xFF))
        data.append(UInt8((value >> 16) & 0xFF))
        data.append(UInt8((value >> 24) & 0xFF))
    }
    func appendF32(_ data: inout Data, _ value: Float) {
        appendU32(&data, value.bitPattern)
    }

    var headerFlags: UInt16 = 0
    if scrollVelocity != nil { headerFlags |= 1 << 1 }
    if sway != nil { headerFlags |= 1 << 2 }

    var data = Data()
    data.append(contentsOf: Array("GMSL".utf8))
    appendU16(&data, 1)
    appendU16(&data, headerFlags)
    appendU32(&data, 3)
    appendU32(&data, 3)
    appendU32(&data, 1)
    appendU32(&data, 0)
    appendU32(&data, 1)

    let vertices: [(Float, Float, Float, Float, Float)] = [
        (0, 0, 0, 0, 0),
        (1, 0, 0, 1, 0),
        (0, 1, 0, 0, 1),
    ]
    for vertex in vertices {
        appendF32(&data, vertex.0)
        appendF32(&data, vertex.1)
        appendF32(&data, vertex.2)
        appendF32(&data, vertex.3)
        appendF32(&data, vertex.4)
    }
    for index: UInt32 in [0, 1, 2] {
        appendU32(&data, index)
    }
    appendU32(&data, 0)
    appendU32(&data, 3)
    appendU32(&data, 0)

    appendU16(&data, flags)
    appendU16(&data, 0)
    appendF32(&data, 1)
    appendF32(&data, 1)
    appendF32(&data, 1)
    appendF32(&data, 1)
    appendU32(&data, UInt32(bitPattern: -1))
    if let scrollVelocity {
        appendF32(&data, scrollVelocity.0)
        appendF32(&data, scrollVelocity.1)
    }
    if let sway {
        appendF32(&data, sway.0)
        appendF32(&data, sway.1)
        appendF32(&data, sway.2)
        appendF32(&data, sway.3)
    }
    return try! GaussianMeshLayer.load(data: data)
}

// MARK: - Configuration

final class MeshAnimationConfigurationTests: XCTestCase {
    func testMeshAnimationDefaultsEnabledAndValidationPreservesToggle() {
        let configuration = GaussianSplatRenderConfiguration()
        XCTAssertTrue(configuration.meshAnimation.isEnabled)
        XCTAssertTrue(configuration.validated().meshAnimation.isEnabled)

        let disabled = GaussianSplatRenderConfiguration(
            meshAnimation: GaussianSplatMeshAnimationConfiguration(isEnabled: false)
        )
        XCTAssertFalse(disabled.meshAnimation.isEnabled)
        XCTAssertFalse(disabled.validated().meshAnimation.isEnabled)

        let convenience = GaussianSplatRenderConfiguration(detailBudget: 100_000)
        XCTAssertTrue(convenience.validated().meshAnimation.isEnabled)
    }

    @MainActor
    func testSessionStoresLiveMeshAnimationUpdates() {
        let session = GaussianSplatSession()
        XCTAssertTrue(session.configuration.meshAnimation.isEnabled)
        session.updateConfiguration {
            $0.meshAnimation.isEnabled = false
        }
        XCTAssertFalse(session.configuration.meshAnimation.isEnabled)
        XCTAssertFalse(session.settings.snapshot().meshAnimation.isEnabled)
        session.updateConfiguration {
            $0.meshAnimation.isEnabled = true
        }
        XCTAssertTrue(session.configuration.meshAnimation.isEnabled)
    }
}

// MARK: - Emissive pulse value and composition validation

final class MeshEmissivePulseValidationTests: XCTestCase {
    func testPulseDefaultsAndValidationClampsAmplitudeAndSanitizesNonFinite() {
        let pulse = GaussianMeshEmissivePulse()
        XCTAssertEqual(pulse.amplitude, 0)
        XCTAssertEqual(pulse.frequencyHz, 0)
        XCTAssertEqual(pulse.phase, 0)
        XCTAssertEqual(pulse.validated(), pulse)

        let high = GaussianMeshEmissivePulse(
            amplitude: 4,
            frequencyHz: 0.35,
            phase: 1.2
        ).validated()
        XCTAssertEqual(high.amplitude, 1.0)
        XCTAssertEqual(high.frequencyHz, 0.35)
        XCTAssertEqual(high.phase, 1.2)

        let low = GaussianMeshEmissivePulse(
            amplitude: -2,
            frequencyHz: -3,
            phase: -0.5
        ).validated()
        XCTAssertEqual(low.amplitude, 0.0)
        XCTAssertEqual(low.frequencyHz, 0.0)
        XCTAssertEqual(low.phase, -0.5)

        let nonFinite = GaussianMeshEmissivePulse(
            amplitude: .nan,
            frequencyHz: .infinity,
            phase: -.infinity
        ).validated()
        XCTAssertEqual(nonFinite.amplitude, 0.0)
        XCTAssertEqual(nonFinite.frequencyHz, 0.0)
        XCTAssertEqual(nonFinite.phase, 0.0)
    }

    func testCompositionNormalizesRegistrationPulseAndPreservesNilDefault() throws {
        let layer = makeAnimationTestMeshLayer()
        let nilPulse = GaussianSplatMeshLayerRegistration(
            name: "plain",
            stage: .background,
            layer: layer
        )
        XCTAssertNil(nilPulse.emissivePulse)

        let pulsed = GaussianSplatMeshLayerRegistration(
            name: "lantern",
            stage: .foreground,
            layer: layer,
            emissivePulse: GaussianMeshEmissivePulse(
                amplitude: 9,
                frequencyHz: .nan,
                phase: .infinity
            )
        )
        let composition = try GaussianSplatSceneComposition(layers: [pulsed, nilPulse])
        XCTAssertEqual(composition.meshLayers.map(\.name), ["plain", "lantern"])
        XCTAssertNil(composition.meshLayers[0].emissivePulse)
        let normalized = try XCTUnwrap(composition.meshLayers[1].emissivePulse)
        XCTAssertEqual(normalized.amplitude, 1.0)
        XCTAssertEqual(normalized.frequencyHz, 0.0)
        XCTAssertEqual(normalized.phase, 0.0)
    }

    @MainActor
    func testSessionSetMeshLayersStoresValidatedPulse() throws {
        let session = GaussianSplatSession()
        try session.setMeshLayers([
            GaussianSplatMeshLayerRegistration(
                name: "glow",
                stage: .foreground,
                layer: makeAnimationTestMeshLayer(flags: 0x3),
                emissivePulse: GaussianMeshEmissivePulse(amplitude: -4, frequencyHz: 0.5, phase: 0)
            )
        ])
        let pulse = try XCTUnwrap(session.meshLayers.first?.emissivePulse)
        XCTAssertEqual(pulse.amplitude, 0.0)
        XCTAssertEqual(pulse.frequencyHz, 0.5)
    }

    func testMaterialUniformLayoutIncludesEmissivePulse() throws {
        XCTAssertEqual(GaussianMeshGPUFormat.materialUniformsStride, 48)
        XCTAssertEqual(MemoryLayout<GaussianMeshMaterialUniforms>.stride, 48)
        try GaussianMeshGPUFormat.validateLayout()
    }
}

// MARK: - Frozen time and pulse semantics

final class MeshAnimationResolverTests: XCTestCase {
    private let enabled = GaussianSplatRenderConfiguration(
        meshAnimation: GaussianSplatMeshAnimationConfiguration(isEnabled: true)
    )
    private let disabled = GaussianSplatRenderConfiguration(
        meshAnimation: GaussianSplatMeshAnimationConfiguration(isEnabled: false)
    )

    func testMeshTimeFreezesToZeroWhenAnimationDisabled() {
        XCTAssertEqual(
            GaussianMeshAnimationResolver.meshTime(
                frameTime: 12.5,
                configuration: enabled
            ),
            12.5
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.meshTime(
                frameTime: 12.5,
                configuration: disabled
            ),
            0.0
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.meshTime(
                frameTime: .nan,
                configuration: enabled
            ),
            0.0
        )
    }

    func testEmissivePulsePhaseAndScaleFollowFormula() {
        let pulse = GaussianMeshEmissivePulse(
            amplitude: 0.4,
            frequencyHz: 0.25,
            phase: 0.5
        )
        let time: Float = 2.0
        let expectedAngle = 2.0 * Float.pi * 0.25 * time + 0.5
        XCTAssertEqual(
            GaussianMeshAnimationResolver.pulseAngle(pulse: pulse, time: time),
            expectedAngle,
            accuracy: 1e-5
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.pulseScale(pulse: pulse, time: time),
            1.0 + 0.4 * sin(expectedAngle),
            accuracy: 1e-5
        )

        // Frozen time evaluates at t = 0, so phase 0 yields the neutral 1.0.
        let baseline = GaussianMeshEmissivePulse(amplitude: 0.8, frequencyHz: 0.1, phase: 0)
        XCTAssertEqual(
            GaussianMeshAnimationResolver.pulseAngle(pulse: baseline, time: 0),
            0,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.pulseScale(pulse: baseline, time: 0),
            1.0,
            accuracy: 1e-6
        )

        // Amplitude is validated to 0...1 so the scale stays bounded in 0...2.
        let extreme = GaussianMeshEmissivePulse(
            amplitude: 10,
            frequencyHz: 0.25,
            phase: Float.pi / 2
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.pulseScale(pulse: extreme, time: 0),
            2.0,
            accuracy: 1e-6
        )
        let trough = GaussianMeshEmissivePulse(
            amplitude: 1,
            frequencyHz: 0.25,
            phase: -Float.pi / 2
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.pulseScale(pulse: trough, time: 0),
            0.0,
            accuracy: 1e-6
        )
        XCTAssertEqual(
            GaussianMeshAnimationResolver.pulseScale(pulse: nil, time: 3.0),
            1.0
        )
    }
}
