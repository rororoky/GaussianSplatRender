import Foundation
import GaussianSplatCore

public enum GaussianSplatLogLevel: String, Sendable {
    case debug
    case info
    case warning
    case error
}

/// App-supplied logging sink. The package defaults to no logging; pass a
/// conforming object to `GaussianSplatSession(logging:)` to receive diagnostics.
public protocol GaussianSplatLogging: Sendable {
    func log(_ level: GaussianSplatLogLevel, _ message: String)
}

package struct GaussianSplatLogSinkBridge: SplatLogSink {
    let target: any GaussianSplatLogging

    package init(target: any GaussianSplatLogging) {
        self.target = target
    }

    package func log(level: SplatLogLevel, message: String) {
        let mapped: GaussianSplatLogLevel
        switch level {
        case .debug: mapped = .debug
        case .info: mapped = .info
        case .warning: mapped = .warning
        case .error: mapped = .error
        }
        target.log(mapped, message)
    }
}

package func makeCoreLogger(
    _ logging: (any GaussianSplatLogging)?
) -> SplatLogger {
    guard let logging else { return .disabled }
    return SplatLogger(sink: GaussianSplatLogSinkBridge(target: logging))
}
