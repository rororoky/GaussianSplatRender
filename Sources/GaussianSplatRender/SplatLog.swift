/*
 Small file logger for the Gaussian Splat viewer. Device testing cannot see SwiftUI
 status text from inside a full-immersion space, and devicectl console output is
 not always available. The log lives in Documents/GaussianSplatViewer.log and can be
 pulled with devicectl device copy from.
*/

import Foundation

nonisolated public enum SplatLog {
    private static let lock = NSLock()

    public static var url: URL {
        let documents = FileManager.default.urls(
            for: .documentDirectory,
            in: .userDomainMask
        ).first ?? URL(fileURLWithPath: NSTemporaryDirectory())
        return documents.appendingPathComponent("GaussianSplatViewer.log")
    }

    public static func write(_ message: String) {
        let stamp = ISO8601DateFormatter().string(from: Date())
        let thread = Thread.isMainThread ? "main" : "bg"
        let line = "\(stamp) [\(thread)] \(message)\n"
        lock.lock()
        defer { lock.unlock() }
        if let data = line.data(using: .utf8) {
            if FileManager.default.fileExists(atPath: url.path) {
                if let handle = try? FileHandle(forWritingTo: url) {
                    _ = try? handle.seekToEnd()
                    try? handle.write(contentsOf: data)
                    try? handle.close()
                }
            } else {
                try? data.write(to: url, options: .atomic)
            }
        }
        print(line, terminator: "")
    }
}
