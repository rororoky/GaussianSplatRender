import Foundation

package enum SplatLogLevel: String, Sendable {
    case debug
    case info
    case warning
    case error
}

package protocol SplatLogSink: Sendable {
    func log(level: SplatLogLevel, message: String)
}

/// Lightweight logger passed explicitly to loaders, streamers and the renderer.
/// The default logger discards messages; apps inject their own sink.
package final class SplatLogger: Sendable {
    package static let disabled = SplatLogger(sink: nil)

    private let sink: (any SplatLogSink)?

    package init(sink: (any SplatLogSink)?) {
        self.sink = sink
    }

    @inline(__always)
    package func debug(_ message: @autoclosure () -> String) {
        guard let sink else { return }
        sink.log(level: .debug, message: message())
    }

    @inline(__always)
    package func info(_ message: @autoclosure () -> String) {
        guard let sink else { return }
        sink.log(level: .info, message: message())
    }

    @inline(__always)
    package func warning(_ message: @autoclosure () -> String) {
        guard let sink else { return }
        sink.log(level: .warning, message: message())
    }

    @inline(__always)
    package func error(_ message: @autoclosure () -> String) {
        guard let sink else { return }
        sink.log(level: .error, message: message())
    }
}
