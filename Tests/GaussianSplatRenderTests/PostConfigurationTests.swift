import XCTest
import simd
@testable import GaussianSplatCore
@testable import GaussianSplatRender

final class PostConfigurationTests: XCTestCase {
    func testPostDefaultsAreDisabledWithExpectedBaseline() {
        let post = GaussianSplatPostConfiguration()
        XCTAssertFalse(post.isEnabled)
        XCTAssertEqual(post.exposure, 1.0)
        XCTAssertEqual(post.bloomThreshold, 1.0)
        XCTAssertEqual(post.bloomIntensity, 0.45)
        XCTAssertEqual(post.contrast, 1.0)
        XCTAssertEqual(post.saturation, 1.0)
        XCTAssertEqual(post.fogDensity, 0.012)
        XCTAssertEqual(post.fogColor, SIMD3<Float>(0.42, 0.48, 0.58))

        let configuration = GaussianSplatRenderConfiguration()
        XCTAssertFalse(configuration.post.isEnabled)
        XCTAssertEqual(configuration.validated().post, post)
    }

    func testPostValidationClampsEveryTunableRange() {
        let post = GaussianSplatPostConfiguration(
            isEnabled: true,
            exposure: 99,
            bloomThreshold: -2,
            bloomIntensity: 10,
            contrast: 0.01,
            saturation: -1,
            fogDensity: 5,
            fogColor: SIMD3<Float>(99, -4, 10)
        ).validated()

        XCTAssertTrue(post.isEnabled)
        XCTAssertEqual(post.exposure, 4.0)
        XCTAssertEqual(post.bloomThreshold, 0.0)
        XCTAssertEqual(post.bloomIntensity, 3.0)
        XCTAssertEqual(post.contrast, 0.5)
        XCTAssertEqual(post.saturation, 0.0)
        XCTAssertEqual(post.fogDensity, 0.2)
        XCTAssertEqual(post.fogColor, SIMD3<Float>(4.0, 0.0, 4.0))
    }

    func testPostValidationReplacesNonFiniteValuesWithDefaults() {
        let post = GaussianSplatPostConfiguration(
            isEnabled: true,
            exposure: .nan,
            bloomThreshold: .infinity,
            bloomIntensity: -.infinity,
            contrast: .nan,
            saturation: .infinity,
            fogDensity: -.infinity,
            fogColor: SIMD3<Float>(.nan, 1.5, .infinity)
        ).validated()

        XCTAssertEqual(post.exposure, 1.0)
        XCTAssertEqual(post.bloomThreshold, 1.0)
        XCTAssertEqual(post.bloomIntensity, 0.45)
        XCTAssertEqual(post.contrast, 1.0)
        XCTAssertEqual(post.saturation, 1.0)
        XCTAssertEqual(post.fogDensity, 0.012)
        XCTAssertEqual(post.fogColor, SIMD3<Float>(0.42, 1.5, 0.58))
    }

    func testRenderConfigurationValidationPropagatesPost() {
        let configuration = GaussianSplatRenderConfiguration(
            post: GaussianSplatPostConfiguration(
                isEnabled: true,
                exposure: -10,
                saturation: 9
            )
        ).validated()

        XCTAssertTrue(configuration.post.isEnabled)
        XCTAssertEqual(configuration.post.exposure, 0.1)
        XCTAssertEqual(configuration.post.saturation, 2.0)
    }

    @MainActor
    func testSessionStoresValidatedPostUpdates() {
        let session = GaussianSplatSession()
        session.updateConfiguration {
            $0.post.isEnabled = true
            $0.post.bloomIntensity = 100
            $0.post.fogDensity = -3
        }
        XCTAssertTrue(session.configuration.post.isEnabled)
        XCTAssertEqual(session.configuration.post.bloomIntensity, 3.0)
        XCTAssertEqual(session.configuration.post.fogDensity, 0.0)
    }

    func testPostFormatFallsBackWhenLayeredColorIsNotFloatHDR() {
        XCTAssertEqual(
            GaussianSplatPostFormat.workingColorFormat(drawableColorFormat: .rgba16Float),
            .rgba16Float
        )
        XCTAssertEqual(
            GaussianSplatPostFormat.workingColorFormat(drawableColorFormat: .bgra8Unorm_srgb),
            .bgra8Unorm_srgb
        )
        XCTAssertFalse(
            GaussianSplatPostFormat.isHDRWorkingFormat(.bgra8Unorm_srgb)
        )
        XCTAssertTrue(
            GaussianSplatPostFormat.isHDRWorkingFormat(.rgba16Float)
        )
    }

    func testPostGPULayoutStridesMatchShader() {
        XCTAssertNoThrow(try GaussianSplatPostGPUFormat.validateLayout())
    }
}
