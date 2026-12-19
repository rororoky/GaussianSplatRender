// swift-tools-version: 6.2
import PackageDescription

let package = Package(
    name: "GaussianSplatRender",
    platforms: [
        .visionOS(.v26)
    ],
    products: [
        .library(
            name: "GaussianSplatRender",
            targets: ["GaussianSplatRender"]
        )
    ],
    targets: [
        .target(
            name: "GaussianSplatCore",
            path: "Sources/GaussianSplatCore"
        ),
        .target(
            name: "GaussianSplatRender",
            dependencies: ["GaussianSplatCore"],
            path: "Sources/GaussianSplatRender"
        ),
        .testTarget(
            name: "GaussianSplatRenderTests",
            dependencies: ["GaussianSplatCore", "GaussianSplatRender"],
            path: "Tests/GaussianSplatRenderTests"
        )
    ],
    swiftLanguageModes: [.v5]
)
