import Metal

/// Shared attachment/layout description for renderer-owned GPU resources.
/// Keeps mesh/post setup aligned with the same formats and amplification
/// limit selected for the compositor layer.
struct GaussianSplatResourceEnvironment {
    let device: MTLDevice
    let colorFormat: MTLPixelFormat
    let depthFormat: MTLPixelFormat
    let stencilFormat: MTLPixelFormat
    let sampleCount: Int
    let maxVertexAmplificationCount: Int
}
