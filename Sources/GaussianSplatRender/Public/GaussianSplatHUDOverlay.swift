/*
 Head-following HUD texture drawn as a screen-space quad in each eye. The app
 renders its SwiftUI HUD to an image and installs the texture on the session's
 `hud` overlay; the renderer owns draw encoding.
*/

import Foundation
import Metal

public struct GaussianSplatHUDLayout: Sendable, Equatable {
    /// Reverse-Z depth. Smaller is farther away.
    public var depth: Float
    /// NDC y centre. Positive is above the horizon.
    public var centerY: Float
    /// Fraction of the viewport width covered by the HUD.
    public var widthFraction: Float

    public init(
        depth: Float = 0.002,
        centerY: Float = 0.28,
        widthFraction: Float = 0.07
    ) {
        self.depth = depth
        self.centerY = centerY
        self.widthFraction = widthFraction
    }
}

public final class GaussianSplatHUDOverlay: @unchecked Sendable {
    private let lock = NSLock()
    private var texture: MTLTexture?
    private var visible = true
    private var layout = GaussianSplatHUDLayout()

    public init() {}

    public func setTexture(_ texture: MTLTexture?) {
        lock.lock()
        self.texture = texture
        lock.unlock()
    }

    public func setVisible(_ value: Bool) {
        lock.lock()
        visible = value
        lock.unlock()
    }

    public var isVisible: Bool {
        lock.lock()
        defer { lock.unlock() }
        return visible
    }

    public func setLayout(_ layout: GaussianSplatHUDLayout) {
        lock.lock()
        self.layout = layout
        lock.unlock()
    }

    public func layoutSnapshot() -> GaussianSplatHUDLayout {
        lock.lock()
        defer { lock.unlock() }
        return layout
    }

    package func snapshot() -> MTLTexture? {
        lock.lock()
        defer { lock.unlock() }
        return visible ? texture : nil
    }
}
