/*
 Public effect injection interface for GaussianSplatRender.

 An effect is an app-owned object that receives a narrow hook into the
 Compositor/Metal render loop. The renderer keeps ownership of drawables,
 command buffers, render passes, depth and color formats, and presentation;
 effects only create their own Metal resources and encode draws into the
 encoder they are given.

 Effects run on the renderer's background thread. `makeResources`, its
 matching `teardown`, and every `encodeUpdate` / `encodeDraw` call are
 serialized on that thread; effects must not touch SwiftUI or main-actor
 state without their own synchronization.
*/

import Foundation
import Metal
import simd

/// Viewport in the layer's logical screen coordinates.
public struct GaussianSplatEffectViewport: Sendable, Equatable {
    public let originX: Float
    public let originY: Float
    public let width: Float
    public let height: Float

    public init(originX: Float, originY: Float, width: Float, height: Float) {
        self.originX = originX
        self.originY = originY
        self.width = width
        self.height = height
    }
}

/// Frame-wide, view-independent context. Built once per rendered frame.
public struct GaussianSplatFrameContext: Sendable {
    /// Seconds since the first rendered frame of this renderer session.
    public let time: Float
    /// Clamped delta since the previous rendered frame; zero on the first frame.
    public let dt: Float
    /// Scene-local to world transform, including navigation and placement.
    public let model: simd_float4x4
    /// Centre-eye camera position in world space (w = 1).
    public let cameraWorld: SIMD4<Float>
    /// Current render quality setting in 0.5...1.0. Effects may use it to
    /// reduce particle counts or visual complexity under load.
    public let qualityScale: Float
    /// Process thermal state at the time the frame context was built.
    public let thermalState: ProcessInfo.ThermalState
    /// True when the constant depth proxy plane was written this frame.
    public let constantDepthProxyEnabled: Bool
    /// Placement center of the scene in scene-local coordinates.
    public let sceneCenter: SIMD3<Float>
    /// Placement extent of the scene (largest placement-bounds axis).
    public let sceneExtent: Float
    /// Placement floor height in scene-local coordinates.
    public let sceneFloorY: Float
    /// Axis-aligned bounds of all decoded splat centres in scene-local
    /// coordinates, including far background shells trimmed out of the
    /// placement bounds.
    public let sceneBoundsMin: SIMD3<Float>
    public let sceneBoundsMax: SIMD3<Float>

    public init(
        time: Float,
        dt: Float,
        model: simd_float4x4,
        cameraWorld: SIMD4<Float>,
        qualityScale: Float,
        thermalState: ProcessInfo.ThermalState,
        constantDepthProxyEnabled: Bool,
        sceneCenter: SIMD3<Float>,
        sceneExtent: Float,
        sceneFloorY: Float,
        sceneBoundsMin: SIMD3<Float>? = nil,
        sceneBoundsMax: SIMD3<Float>? = nil
    ) {
        self.time = time
        self.dt = dt
        self.model = model
        self.cameraWorld = cameraWorld
        self.qualityScale = qualityScale
        self.thermalState = thermalState
        self.constantDepthProxyEnabled = constantDepthProxyEnabled
        self.sceneCenter = sceneCenter
        self.sceneExtent = sceneExtent
        self.sceneFloorY = sceneFloorY
        let fallbackHalf = SIMD3<Float>(repeating: max(sceneExtent, 0) * 0.5)
        self.sceneBoundsMin = sceneBoundsMin ?? (sceneCenter - fallbackHalf)
        self.sceneBoundsMax = sceneBoundsMax ?? (sceneCenter + fallbackHalf)
    }
}

/// A world-space spherical glow shell applied to individual splats while they
/// are rasterized.
///
/// For each splat the renderer evaluates
/// `falloff = exp(-((distance - radius) / width)^2) * intensity`
/// using the splat's world-space position, adds
/// `color * falloff * bands` to its linear RGB, and adds
/// `alphaBoost * falloff` to its alpha. `bands` is
/// `1 - bandStrength + bandStrength * sin(distance * bandFrequency + bandPhase)`.
///
/// Highlights are evaluated per splat in the vertex stage, so they work in
/// both dedicated and layered layouts, automatically include streamed chunks,
/// and are shared by both eyes. Non-finite or degenerate fields are ignored by
/// the renderer.
public struct GaussianSplatHighlight: Sendable, Equatable {
    /// Sphere centre in world space.
    public var center: SIMD3<Float>
    /// Shell radius in world units (metres); must be positive.
    public var radius: Float
    /// Gaussian shell thickness in world units; must be positive.
    public var width: Float
    /// Overall strength multiplying the shell falloff; must be positive.
    public var intensity: Float
    /// Linear RGB added at the shell peak, before premultiplied blending.
    public var color: SIMD3<Float>
    /// Extra splat opacity at the shell peak, clamped to 0...1.
    public var alphaBoost: Float
    /// Spatial stripe frequency in radians per world unit. Zero removes stripes.
    public var bandFrequency: Float
    /// Stripe phase offset in radians.
    public var bandPhase: Float
    /// Stripe modulation depth, clamped to 0...1. Zero gives a uniform shell.
    public var bandStrength: Float

    public init(
        center: SIMD3<Float>,
        radius: Float,
        width: Float,
        intensity: Float,
        color: SIMD3<Float>,
        alphaBoost: Float = 0,
        bandFrequency: Float = 0,
        bandPhase: Float = 0,
        bandStrength: Float = 0
    ) {
        self.center = center
        self.radius = radius
        self.width = width
        self.intensity = intensity
        self.color = color
        self.alphaBoost = alphaBoost
        self.bandFrequency = bandFrequency
        self.bandPhase = bandPhase
        self.bandStrength = bandStrength
    }
}

/// A world-space spherical visibility mask applied to individual splats while
/// they are rasterized.
///
/// A splat is evaluated by its world-space centre: it is hidden when the
/// distance to `center` reaches `radius`, and fades linearly from fully
/// visible to hidden across the inner band of width `softness` ending at
/// `radius`. With `softness == 0` the boundary is hard. Radius 0 hides all
/// splats. Non-finite or negative values are ignored by the renderer.
public struct GaussianSplatRevealSphere: Sendable, Equatable {
    /// Sphere centre in world space.
    public var center: SIMD3<Float>
    /// Outer visibility radius in world units (metres); must be non-negative.
    public var radius: Float
    /// Inner fade band width in world units; zero gives a hard edge.
    public var softness: Float

    public init(
        center: SIMD3<Float>,
        radius: Float,
        softness: Float = 0
    ) {
        self.center = center
        self.radius = radius
        self.softness = softness
    }
}

/// Per-eye context for drawing into a dedicated per-eye render pass.
public struct GaussianSplatEyeContext: Sendable {
    /// Projection * view for this eye.
    public let viewProjection: simd_float4x4
    /// World-to-view transform for this eye.
    public let viewMatrix: simd_float4x4
    /// Eye camera position in world space (w = 1).
    public let cameraWorld: SIMD4<Float>
    /// Logical viewport for this eye. Foveation is handled by the render
    /// pass's rasterization rate map; use NDC or this logical size rather
    /// than the physical texture size for projection math.
    public let viewport: GaussianSplatEffectViewport
    /// Logical screen size (viewport width and height) for this eye.
    public let logicalScreenSize: SIMD2<Float>
    /// Zero-based eye index.
    public let eyeIndex: Int
    /// Number of eyes in the frame (normally 2).
    public let eyeCount: Int

    public init(
        viewProjection: simd_float4x4,
        viewMatrix: simd_float4x4,
        cameraWorld: SIMD4<Float>,
        viewport: GaussianSplatEffectViewport,
        logicalScreenSize: SIMD2<Float>,
        eyeIndex: Int,
        eyeCount: Int
    ) {
        self.viewProjection = viewProjection
        self.viewMatrix = viewMatrix
        self.cameraWorld = cameraWorld
        self.viewport = viewport
        self.logicalScreenSize = logicalScreenSize
        self.eyeIndex = eyeIndex
        self.eyeCount = eyeCount
    }
}

/// Where an effect is inserted relative to the splat pass.
///
/// - `.background`: drawn after the depth plane and before all splats; splats
///   blend over the effect.
/// - `.foreground`: drawn after all splats and before the HUD; the effect
///   blends over the scene.
/// - `.sceneDepth`: the renderer splits the sorted splat stream at the
///   distance of `depthSplitLocalPoint` (transformed to world space). Splats
///   farther than the split draw first, then the effect, then nearer splats.
///   This places an effect inside the scene without a per-splat depth buffer.
///   Multiple `.sceneDepth` effects each get their own split plane; the
///   renderer interleaves them far to near (effects at the same distance draw
///   in registration order).
public enum GaussianSplatEffectPlacement: Sendable {
    case background
    case foreground
    case sceneDepth
}

/// An app-owned effect injected into the renderer session.
///
/// The renderer is the only owner of drawables, command buffers, render
/// passes and presentation. An effect must not create its own render pass,
/// present a drawable, or change the viewport.
public protocol GaussianSplatEffect: AnyObject {
    /// Background, foreground or scene-depth insertion relative to the splat pass.
    var placement: GaussianSplatEffectPlacement { get }

    /// Scene-local point used to split the sorted splat stream when
    /// `placement == .sceneDepth`. The renderer transforms it by the current
    /// scene model and splits at its distance from the centre eye. Each
    /// `.sceneDepth` effect with a non-nil point contributes one split plane.
    var depthSplitLocalPoint: SIMD3<Float>? { get }

    /// Called once when a render session starts and before the first frame.
    /// Create pipelines, buffers and textures here. May be called again on a
    /// later session after `teardown()`; implementations must be able to
    /// rebuild their resources.
    func makeResources(
        device: MTLDevice,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        sampleCount: Int
    ) throws

    /// Progressive-immersion variant that also receives the compositor's
    /// portal stencil format. The default forwards to the legacy method.
    func makeResources(
        device: MTLDevice,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        stencilFormat: MTLPixelFormat,
        sampleCount: Int
    ) throws

    /// Called once per rendered frame, before any render encoder is created.
    /// Use it to encode compute updates into the shared command buffer.
    func encodeUpdate(
        commandBuffer: MTLCommandBuffer,
        frame: GaussianSplatFrameContext
    )

    /// Called once per rendered frame on the renderer thread before splat
    /// uniforms are built. Return world-space highlight shells to modulate
    /// splat colour and alpha for this frame. The renderer applies at most two
    /// highlights per frame, in effect registration order, and ignores
    /// non-finite or degenerate entries. Highlights are applied in both
    /// dedicated and layered layouts and do not require a render pass, so a
    /// highlight-only effect can implement just this method.
    func splatHighlights(frame: GaussianSplatFrameContext) -> [GaussianSplatHighlight]

    /// Called once per rendered frame on the renderer thread before splat
    /// uniforms are built. Return a world-space sphere mask to hide splats
    /// outside the sphere and fade them in across its soft inner band, or
    /// `nil` to leave every splat visible. The renderer uses at most one mask
    /// per frame, in effect registration order, and ignores invalid entries.
    /// The mask is shared by both eyes and works in dedicated and layered
    /// layouts without a render pass.
    func splatReveal(frame: GaussianSplatFrameContext) -> GaussianSplatRevealSphere?

    /// Called once per eye inside a dedicated render encoder, after the
    /// renderer has set the pass and viewport. Set your own pipeline, depth
    /// state, resources and buffers; do not call `endEncoding`.
    ///
    /// The dedicated two-pass layout calls this once per eye. The layered
    /// (progressive or opt-in amplification) layout calls
    /// `encodeLayeredDraw(encoder:eyes:)` instead.
    func encodeDraw(
        encoder: MTLRenderCommandEncoder,
        eye: GaussianSplatEyeContext
    )

    /// Layered-layout draw callback. The renderer has already configured the
    /// layered pass, viewport array and vertex amplification; the effect must
    /// emit a vertex-amplified draw (reading `amplification_id`) so both eyes
    /// are written in one pass. Defaults to no-op.
    func encodeLayeredDraw(
        encoder: MTLRenderCommandEncoder,
        eyes: [GaussianSplatEyeContext]
    )

    /// Called on the renderer thread after the render loop exits, or after a
    /// failed `makeResources` call. Release heavy resources here.
    func teardown()
}

public extension GaussianSplatEffect {
    var placement: GaussianSplatEffectPlacement { .foreground }
    var depthSplitLocalPoint: SIMD3<Float>? { nil }

    func makeResources(
        device: MTLDevice,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        sampleCount: Int
    ) throws {}

    func makeResources(
        device: MTLDevice,
        colorFormat: MTLPixelFormat,
        depthFormat: MTLPixelFormat,
        stencilFormat: MTLPixelFormat,
        sampleCount: Int
    ) throws {
        try makeResources(
            device: device,
            colorFormat: colorFormat,
            depthFormat: depthFormat,
            sampleCount: sampleCount
        )
    }

    func encodeDraw(
        encoder: MTLRenderCommandEncoder,
        eye: GaussianSplatEyeContext
    ) {}

    func encodeLayeredDraw(
        encoder: MTLRenderCommandEncoder,
        eyes: [GaussianSplatEyeContext]
    ) {}

    func encodeUpdate(
        commandBuffer: MTLCommandBuffer,
        frame: GaussianSplatFrameContext
    ) {}

    func splatHighlights(frame: GaussianSplatFrameContext) -> [GaussianSplatHighlight] {
        []
    }

    func splatReveal(frame: GaussianSplatFrameContext) -> GaussianSplatRevealSphere? {
        nil
    }

    func teardown() {}
}
