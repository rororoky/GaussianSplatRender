/*
 Gaussian Splat viewer — launcher state.

 Kept separate from AppModel/StreamingLabModel so the existing preview and
 streaming paths are untouched.
*/

import Combine
import Foundation
import SwiftUI

@MainActor
public final class GaussianSplatViewerModel: ObservableObject {
    @Published public var sceneName: String = ""
    @Published public var status: String = "Choose a scene to open the Gaussian Splat viewer."
    @Published public var error: String?
    @Published public var isSpaceOpen = false
    /// Set before opening the space to request the layered progressive-
    /// immersion Metal configuration.
    public var preferProgressiveImmersion = false

    public let navigation = SplatNavigationState()
    public let viewSettings = SplatViewSettings()

    /// Effects injected into the next renderer session. The renderer takes a
    /// snapshot when the immersive space opens; changing this while the space
    /// is open takes effect on the next session.
    public private(set) var effects: [any GaussianSplatEffect] = []

    public private(set) var radURL: URL?
    public private(set) var rootURL: URL?
    public private(set) var plyURL: URL?
    private var scopedURL: URL?

    public var hasScene: Bool { radURL != nil || plyURL != nil }
    public var autoOpenDemo: Bool { CommandLine.arguments.contains("--splat-demo") }
    public var reprojectionEnabled: Bool {
        !CommandLine.arguments.contains("--no-reprojection")
    }
    public var hasAutoDemoed = false

    public init() {
        SplatLog.write("GaussianSplatViewerModel init args=\(CommandLine.arguments)")
    }

    public func adopt(radURL: URL, rootURL: URL, scopedURL: URL?) {
        self.radURL = radURL
        self.rootURL = rootURL
        self.plyURL = nil
        self.sceneName = radURL.lastPathComponent
        self.error = nil
        self.status = "Ready: \(radURL.lastPathComponent)"
        SplatLog.write("adopt rad=\(radURL.path) root=\(rootURL.path) scoped=\(scopedURL?.path ?? "none")")
        if let previous = self.scopedURL, previous != scopedURL {
            previous.stopAccessingSecurityScopedResource()
        }
        self.scopedURL = scopedURL
    }

    public func adoptPLY(url: URL, scopedURL: URL?) {
        plyURL = url
        radURL = nil
        rootURL = nil
        sceneName = url.lastPathComponent
        error = nil
        status = "Ready: \(url.lastPathComponent) (direct PLY)"
        SplatLog.write("adopt PLY=\(url.path) scoped=\(scopedURL?.path ?? "none")")
        if let previous = self.scopedURL, previous != scopedURL {
            previous.stopAccessingSecurityScopedResource()
        }
        self.scopedURL = scopedURL
    }

    public func clear() {
        radURL = nil
        rootURL = nil
        plyURL = nil
        sceneName = ""
        status = "Choose a scene to open the Gaussian Splat viewer."
        error = nil
        scopedURL?.stopAccessingSecurityScopedResource()
        scopedURL = nil
    }

    /// Set the effects for the next renderer session. Call before opening the
    /// immersive space; changes made while the space is open are picked up
    /// the next time the space opens.
    public func setEffects(_ effects: [any GaussianSplatEffect]) {
        self.effects = effects
    }

    public func report(_ message: String) {
        status = message
    }

    public func fail(_ message: String) {
        error = message
        status = message
    }

    deinit {
        scopedURL?.stopAccessingSecurityScopedResource()
    }
}
