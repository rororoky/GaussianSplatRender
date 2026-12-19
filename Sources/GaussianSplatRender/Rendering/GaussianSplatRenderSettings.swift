import Foundation
import GaussianSplatCore

/// Lock-protected configuration snapshot shared between the main-actor
/// session and the renderer thread.
final class GaussianSplatRenderSettings: @unchecked Sendable {
    private let lock = NSLock()
    private var value: GaussianSplatRenderConfiguration

    init(_ value: GaussianSplatRenderConfiguration) {
        self.value = value.validated()
    }

    func snapshot() -> GaussianSplatRenderConfiguration {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func update(_ newValue: GaussianSplatRenderConfiguration) {
        let validated = newValue.validated()
        lock.lock()
        value = validated
        lock.unlock()
    }
}

extension GaussianSplatRenderConfiguration {
    var coreSortingMode: SplatSortingMode {
        switch quality.sortingMode {
        case .radial: return .radial
        case .viewDepth: return .viewDepth
        }
    }
}
