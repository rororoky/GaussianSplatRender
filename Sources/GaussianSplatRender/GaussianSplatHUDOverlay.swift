/*
 Head-following HUD texture shared between the app (which renders the SwiftUI
 HUD to an image) and the Metal renderer (which draws it as a screen-space quad
 in each eye). A texture is used instead of a Window so the HUD stays fixed in
 front of the wearer and cannot linger after the immersive space closes.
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
    public static let shared = GaussianSplatHUDOverlay()

    private let lock = NSLock()
    private var texture: MTLTexture?
    private var visible = true
    private var layout = GaussianSplatHUDLayout()

    private init() {}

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

    public func currentLayout() -> GaussianSplatHUDLayout {
        lock.lock()
        defer { lock.unlock() }
        return layout
    }

    func layoutSnapshot() -> GaussianSplatHUDLayout {
        lock.lock()
        defer { lock.unlock() }
        return layout
    }

    func snapshot() -> MTLTexture? {
        lock.lock()
        defer { lock.unlock() }
        return visible ? texture : nil
    }
}
