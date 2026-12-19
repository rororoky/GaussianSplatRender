/*
 Gaussian Splat viewer — virtual locomotion state.

 The renderer owns the Metal loop; SwiftUI controls publish velocity/height
 here. The renderer integrates velocity with the current head basis and applies
 the resulting offset to the scene model. Access is lock-protected because the
 renderer runs on its own thread.
*/

import Foundation
import simd

public final class GaussianSplatNavigationController: @unchecked Sendable {
    private let lock = NSLock()
    private var forwardVelocity: Float = 0
    /// Right stick input turns the virtual heading instead of strafing.
    private var turnVelocity: Float = 0
    private var speed: Float = 4
    private var height: Float = 1.9
    private var scale: Float = 1
    private var offset = SIMD3<Float>.zero
    /// Right-handed yaw of the scene about the wearer's head. Positive turns
    /// the virtual view to the right.
    private var sceneYaw: Float = 0
    private var pendingForward: Float = 0
    private var pendingTurn: Float = 0
    private var lastVelocityTime = ProcessInfo.processInfo.systemUptime
    private var recenterRequested = false
    /// Full-stick turn rate in radians per second. Turning is deliberately
    /// slower than translation; a full stick is a comfortable look-around,
    /// not a spin.
    private var turnSpeed: Float = 0.9
    private var smoothedTurn: Float = 0
    private let buttonTurnStep: Float = 0.12

    public init() {}

    public func setVelocity(forward: Float, right: Float) {
        lock.lock()
        forwardVelocity = forward
        turnVelocity = right
        lastVelocityTime = ProcessInfo.processInfo.systemUptime
        lock.unlock()
    }

    public func setSpeed(_ value: Float) {
        lock.lock()
        speed = max(0.25, min(20, value))
        lock.unlock()
    }

    public func setScale(_ value: Float) {
        lock.lock()
        scale = max(0.2, min(2.0, value))
        lock.unlock()
    }

    public func currentScale() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return scale
    }

    public func currentSpeed() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return speed
    }

    public func setTurnSpeed(_ value: Float) {
        lock.lock()
        turnSpeed = max(0.25, min(2.5, value))
        lock.unlock()
    }

    public func currentTurnSpeed() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return turnSpeed
    }

    public func setHeight(_ value: Float) {
        lock.lock()
        height = max(-5, min(10, value))
        offset.y = height
        lock.unlock()
    }

    public func currentHeight() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return height
    }

    /// Queue a step in the wearer's current horizontal basis. The renderer
    /// applies it on the next frame, so "forward" follows where they look.
    public func nudge(forward: Float = 0, right: Float = 0, up: Float = 0) {
        lock.lock()
        pendingForward += forward
        pendingTurn += right
        height = max(-5, min(10, height + up))
        offset.y = height
        lock.unlock()
    }

    public func reset() {
        lock.lock()
        offset = SIMD3<Float>(0, 1.9, 0)
        height = 1.9
        sceneYaw = 0
        forwardVelocity = 0
        turnVelocity = 0
        smoothedTurn = 0
        pendingForward = 0
        pendingTurn = 0
        lock.unlock()
    }

    /// Current scene yaw in radians. The renderer rotates the scene about the
    /// wearer's head by this angle.
    func currentSceneYaw() -> Float {
        lock.lock()
        defer { lock.unlock() }
        return sceneYaw
    }

    /// Ask the renderer to put the scene back in front of the current head.
    public func requestRecenter() {
        lock.lock()
        recenterRequested = true
        lock.unlock()
    }

    func consumeRecenter() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        let requested = recenterRequested
        recenterRequested = false
        return requested
    }

    /// Advances the virtual locomotion. The forward/back axis translates
    /// along the current virtual heading; the left/right axis turns that
    /// heading (yaw) about the wearer. Both can be active at once.
    func advance(
        dt: Float,
        forwardDirection: SIMD3<Float>
    ) -> SIMD3<Float> {
        lock.lock()
        defer { lock.unlock() }
        let now = ProcessInfo.processInfo.systemUptime
        // A gesture that ends outside the panel can leave velocity set; stop
        // turning quickly, and translation a little later. A long turn
        // run-on is far more disorienting than a little forward drift.
        if now - lastVelocityTime > 0.12 { turnVelocity = 0 }
        if now - lastVelocityTime > 0.5 { forwardVelocity = 0 }
        let step = max(0, min(dt, 0.05))

        let turnInput = abs(turnVelocity) < 0.06 ? 0 : turnVelocity
        // Low-pass the stick so start/stop does not step the scene.
        let turnAlpha = 1 - exp(-step / 0.09)
        smoothedTurn += (turnInput - smoothedTurn) * turnAlpha
        sceneYaw += smoothedTurn * turnSpeed * step
        sceneYaw += pendingTurn * buttonTurnStep
        pendingTurn = 0
        // Wrap to keep the float precise over a long session.
        let twoPi = Float.pi * 2
        if sceneYaw > .pi { sceneYaw -= twoPi }
        if sceneYaw < -.pi { sceneYaw += twoPi }

        // Movement follows the virtual heading, not the physical head.
        let heading = rotateY(forwardDirection, by: -sceneYaw)
        offset += heading * pendingForward
        pendingForward = 0
        offset += heading * (forwardVelocity * speed * step)
        offset.y = height
        let limit: Float = 150
        offset.x = max(-limit, min(limit, offset.x))
        offset.z = max(-limit, min(limit, offset.z))
        return offset
    }

    @inline(__always)
    private func rotateY(_ vector: SIMD3<Float>, by angle: Float) -> SIMD3<Float> {
        let c = cos(angle)
        let s = sin(angle)
        return SIMD3(
            vector.x * c + vector.z * s,
            vector.y,
            -vector.x * s + vector.z * c
        )
    }
}
