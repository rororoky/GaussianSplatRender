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
            name: "GaussianSplatRender",
            path: "Sources/GaussianSplatRender"
        )
    ],
    swiftLanguageModes: [.v5]
)
