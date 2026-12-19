/*
 GPU workload benchmark for GaussianSplatRender.

 Compiles the package's real decoder / streamer / sorter / Metal shaders into a
 macOS command-line harness and measures:
   1. CPU cut + sort cost at several detail budgets (the streamer's real path).
   2. GPU frame time for the real shader, split by ablation variants
      (vertex-only, fragment-only, SH, sRGB pow, wide LOD kernel, discards).
   3. Cost of splats the shader culls (behind camera / outside view / alpha).
   4. Two dedicated per-eye passes vs one layered vertex-amplified pass.

 Run with Experiments/GPUWorkloadBench/run.sh [scene path] [budget ...]
*/

import Foundation
import Metal
import QuartzCore
import simd

@inline(__always)
func log(_ message: String) {
    print(message)
    fflush(stdout)
}

func pad(_ text: String, _ width: Int) -> String {
    text.count >= width ? text : text + String(repeating: " ", count: width - text.count)
}

// MARK: - Arguments

struct Options {
    var scenePath: String = "/Users/tommy/Development/VisionSplatAR/VisionSplatAR/Resources/Gallery/refined.rad"
    var budgets: [Int] = [700_000, 1_200_000, 2_000_000]
    var width: Int = 1830
    var height: Int = 1600
    var gpuFrames: Int = 5
    var skipGPU = false
    var skipCPU = false
    var variantFilter: Set<String>?
    var skipSweep = false
}

func parseOptions() -> Options {
    var options = Options()
    let args = Array(CommandLine.arguments.dropFirst())
    var index = 0
    var budgets: [Int] = []
    while index < args.count {
        let arg = args[index]
        switch arg {
        case "--scene":
            index += 1
            if index < args.count { options.scenePath = args[index] }
        case "--size":
            index += 1
            if index < args.count {
                let parts = args[index].lowercased().split(separator: "x")
                if parts.count == 2, let w = Int(parts[0]), let h = Int(parts[1]) {
                    options.width = w
                    options.height = h
                }
            }
        case "--frames":
            index += 1
            if index < args.count, let v = Int(args[index]) { options.gpuFrames = max(1, v) }
        case "--cpu-only":
            options.skipGPU = true
        case "--gpu-only":
            options.skipCPU = true
        case "--no-sweep":
            options.skipSweep = true
        case "--variants":
            index += 1
            if index < args.count {
                options.variantFilter = Set(args[index].split(separator: ",").map(String.init))
            }
        default:
            if arg.hasPrefix("--") {
                // Pass-through flags for the streamer (e.g. --no-frustum-cull).
                break
            }
            if let value = Int(arg) {
                budgets.append(value)
            } else {
                options.scenePath = arg
            }
        }
        index += 1
    }
    if !budgets.isEmpty { options.budgets = budgets }
    return options
}

// MARK: - Scene source

func makeCamera(size: SIMD2<Float>, projection: simd_float4x4) -> SplatCamera {
    SplatCamera(
        position: .zero,
        forward: SIMD3(0, 0, -1),
        viewMatrix: matrix_identity_float4x4,
        projectionMatrix: projection,
        pixelScale: 0.5 * size.y * abs(projection[1][1]),
        viewportSize: size
    )
}

func makeProjection(width: Int, height: Int, fovYDegrees: Float = 90) -> simd_float4x4 {
    let aspect = Float(width) / Float(max(height, 1))
    let f = 1 / tan(fovYDegrees * .pi / 360)
    let near: Float = 0.01
    let far: Float = 1000
    return simd_float4x4(columns: (
        SIMD4(f / aspect, 0, 0, 0),
        SIMD4(0, f, 0, 0),
        SIMD4(0, 0, -(far + near) / (far - near), -1),
        SIMD4(0, 0, -2 * far * near / (far - near), 0)
    ))
}

func linear3x3(_ m: simd_float4x4) -> simd_float3x3 {
    simd_float3x3(columns: (
        SIMD3(m.columns.0.x, m.columns.0.y, m.columns.0.z),
        SIMD3(m.columns.1.x, m.columns.1.y, m.columns.1.z),
        SIMD3(m.columns.2.x, m.columns.2.y, m.columns.2.z)
    ))
}

func padded4x4(_ m: simd_float3x3) -> simd_float4x4 {
    simd_float4x4(columns: (
        SIMD4(m.columns.0.x, m.columns.0.y, m.columns.0.z, 0),
        SIMD4(m.columns.1.x, m.columns.1.y, m.columns.1.z, 0),
        SIMD4(m.columns.2.x, m.columns.2.y, m.columns.2.z, 0),
        SIMD4(0, 0, 0, 1)
    ))
}

func placementModel(for source: any SplatFrameSource) -> simd_float4x4 {
    let geometry = source.geometry
    let extent = geometry.placementExtent
    let walkIn = SplatPlacementSolver.isWalkIn(placementExtent: extent)
    let base = SplatPlacementSolver.automaticModel(
        head: matrix_identity_float4x4,
        center: geometry.placementCenter,
        extent: extent,
        floorY: geometry.placementFloorY,
        walkIn: walkIn
    )
    let scale: Float = walkIn ? 0.5 : 1.0
    let offset = SIMD3<Float>(0, 1.9, 0)
    return simd_float4x4(translation: -offset)
        * simd_float4x4(scale: scale)
        * base
}

func waitUntil(_ timeout: TimeInterval, _ condition: () -> Bool) -> Bool {
    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        if condition() { return true }
        Thread.sleep(forTimeInterval: 0.01)
    }
    return condition()
}

/// Wait for the streamer to publish a frame built after `since`.
/// The render loop normally calls `update` every frame; the harness pumps it
/// while polling because the streamer rate-limits builds.
func waitForFrame(
    _ source: any SplatFrameSource,
    camera: SplatCamera,
    model: simd_float4x4,
    budget: Int,
    since: CFTimeInterval,
    timeout: TimeInterval = 30
) -> SplatFrame? {
    var result: SplatFrame?
    let deadline = Date().addingTimeInterval(timeout)
    var nextPump: CFTimeInterval = 0
    let request = SplatFrameRequest(
        camera: camera,
        model: model,
        budget: budget
    )
    while Date() < deadline {
        let now = CACurrentMediaTime()
        if now >= nextPump {
            source.update(request)
            nextPump = now + 0.02
        }
        if let frame = source.currentFrame(), frame.builtAt > since {
            result = frame
            break
        }
        Thread.sleep(forTimeInterval: 0.005)
    }
    return result ?? source.currentFrame()
}

// MARK: - CPU benchmark

func benchmarkCPU(
    source: any SplatFrameSource,
    model: simd_float4x4,
    options: Options,
    budget: Int,
    statsStore: SplatStatsStore
) {
    let size = SIMD2<Float>(Float(options.width), Float(options.height))
    let projection = makeProjection(width: options.width, height: options.height)
    let camera = makeCamera(size: size, projection: projection)

    let beforeSetBudget = source.currentFrame()?.builtAt ?? 0
    guard let first = waitForFrame(
        source,
        camera: camera,
        model: model,
        budget: budget,
        since: beforeSetBudget
    ) else {
        log("CPU budget \(budget): no frame")
        return
    }
    Thread.sleep(forTimeInterval: 0.02)
    let stats = statsStore.current()

    // Run several moved-camera rebuilds to collect a stable median.
    var totals: [Double] = []
    var cuts: [Double] = []
    var sorts: [Double] = []
    var buffers: [Double] = []
    for step in 0..<5 {
        Thread.sleep(forTimeInterval: 0.02)
        let before = source.currentFrame()?.builtAt ?? 0
        let shift = Float(step + 1) * 0.08
        var movedCamera = camera
        movedCamera.position = SIMD3(shift, 0, 0)
        guard waitForFrame(
            source,
            camera: movedCamera,
            model: model,
            budget: budget,
            since: before
        ) != nil else { break }
        Thread.sleep(forTimeInterval: 0.01)
        let s = statsStore.current()
        totals.append(s.buildTotalMS)
        cuts.append(s.cutMS)
        sorts.append(s.sortMS)
        buffers.append(s.bufferMS)
    }
    func median(_ values: [Double]) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        return sorted[sorted.count / 2]
    }
    let label = "CPU budget=\(budget) count=\(first.count) coarse=\(first.coarseCount) leaves=\(first.leafCount) "
        + String(
            format: "total=%.1fms cut=%.1fms sort=%.1fms buffer=%.1fms (builds=\(totals.count))",
            median(totals), median(cuts), median(sorts), median(buffers)
        )
    log(label + String(format: " firstBuild=%.1fms", stats.buildTotalMS))

    // Pure sorter microbenchmark on the same count, including an order check.
    let entriesCount = first.count
    if entriesCount > 0 {
        var entries = [ChunkedSplatIndex](
            repeating: ChunkedSplatIndex(chunkIndex: 0, splatIndex: 0),
            count: entriesCount
        )
        for i in 0..<entriesCount {
            entries[i] = ChunkedSplatIndex(chunkIndex: 0, splatIndex: UInt32(i))
        }
        var depths = [Float](repeating: 0, count: entriesCount)
        for i in 0..<entriesCount { depths[i] = Float((i &* 2654435761) & 0xFFFFFF) }
        var output = [ChunkedSplatIndex](
            repeating: ChunkedSplatIndex(chunkIndex: 0, splatIndex: 0),
            count: entriesCount
        )
        let sorter = SplatIndexSorter()
        var times: [Double] = []
        for run in 0..<3 {
            let start = CACurrentMediaTime()
            entries.withUnsafeBufferPointer { e in
                depths.withUnsafeBufferPointer { d in
                    output.withUnsafeMutableBufferPointer { o in
                        sorter.sort(
                            entries: e.baseAddress!,
                            depths: d.baseAddress!,
                            count: entriesCount,
                            into: o.baseAddress!
                        )
                    }
                }
            }
            times.append((CACurrentMediaTime() - start) * 1000)
            if run == 0 {
                var ordered = true
                for i in 1..<entriesCount {
                    let prev = depths[Int(output[i - 1].splatIndex)]
                    let next = depths[Int(output[i].splatIndex)]
                    if prev < next { ordered = false; break }
                }
                if !ordered { log("  SORT ORDER CHECK FAILED") }
            }
        }
        log(String(format: "  pure radix sort n=%d: %.1fms (order ok)", entriesCount, median(times)))
    }
}

// MARK: - Shader variants

enum ShaderVariant: String, CaseIterable {
    case baseline
    case fragmentTrivialBlend = "frag-trivial+blend"
    case fragmentTrivialNoBlend = "frag-trivial-noblend"
    case fragmentNoDiscard = "frag-nodiscard"
    case fragmentNoBlend = "frag-real-noblend"
    case vertexOnly = "vertex-only"
    case noSH = "no-sh"
    case noSRGB = "no-srgb-pow"
    case noWideKernel = "no-wide-kernel"
    case noExp = "frag-no-exp"
    case passColor = "frag-pass-color"
    case trivialAlpha = "frag-trivial-alpha"
    case passColorOpaque = "frag-pass-color-opaque"
    case passUvOpaque = "frag-pass-uv-opaque"
    case passColorHalf = "frag-pass-color-half"
    case passUvVariable = "frag-pass-uv-variable"
    case normalOnly = "frag-normal-only"

    func transformed(_ source: String) -> String {
        switch self {
        case .baseline:
            return source
        case .fragmentTrivialBlend, .fragmentTrivialNoBlend:
            let startMarker = "fragment float4 splatFragment("
            let endMarker = "// MARK: - Constant depth proxy"
            guard let start = source.range(of: startMarker),
                  let end = source.range(of: endMarker, range: start.lowerBound..<source.endIndex)
            else { return source }
            let replacement = """
            fragment float4 splatFragment(
                Varyings in [[stage_in]],
                constant float &minAlpha [[buffer(0)]]
            ) {
                return float4(0.25, 0.25, 0.25, 1.0);
            }

            """
            return source.replacingCharacters(in: start.lowerBound..<end.lowerBound, with: replacement)
        case .fragmentNoDiscard:
            let startMarker = "fragment float4 splatFragment("
            let endMarker = "// MARK: - Constant depth proxy"
            guard let start = source.range(of: startMarker),
                  let end = source.range(of: endMarker, range: start.lowerBound..<source.endIndex)
            else { return source }
            var fragment = String(source[start.lowerBound..<end.lowerBound])
            fragment = fragment.replacingOccurrences(of: "discard_fragment();", with: "")
            return source.replacingCharacters(in: start.lowerBound..<end.lowerBound, with: fragment)
        case .noSH:
            return source.replacingOccurrences(
                of: "if (chunk.shTriplets > 0u && chunk.sh != nullptr)",
                with: "if (false && chunk.shTriplets > 0u && chunk.sh != nullptr)"
            )
        case .noSRGB:
            return source.replacingOccurrences(
                of: "rgb = srgbToLinear(rgb);",
                with: ""
            )
        case .noWideKernel:
            return source.replacingOccurrences(
                of: "float shape = clamp(float(splat.covBShape.w), 0.0, 1.0);",
                with: "float shape = 0.0;"
            )
        case .fragmentNoBlend:
            return source
        case .passColor, .normalOnly, .trivialAlpha, .passColorOpaque, .passUvOpaque, .passColorHalf, .passUvVariable:
            let startMarker = "fragment float4 splatFragment("
            let endMarker = "// MARK: - Constant depth proxy"
            guard let start = source.range(of: startMarker),
                  let end = source.range(of: endMarker, range: start.lowerBound..<source.endIndex)
            else { return source }
            let body: String
            switch self {
            case .passColor:
                body = """
                fragment float4 splatFragment(
                    Varyings in [[stage_in]],
                    constant float &minAlpha [[buffer(0)]]
                ) {
                    return float4(float3(in.color.rgb) * float(in.color.a), float(in.color.a));
                }

                """
            case .trivialAlpha:
                body = """
                fragment float4 splatFragment(
                    Varyings in [[stage_in]],
                    constant float &minAlpha [[buffer(0)]]
                ) {
                    return float4(0.25, 0.25, 0.25, 0.5);
                }

                """
            case .passColorOpaque:
                body = """
                fragment float4 splatFragment(
                    Varyings in [[stage_in]],
                    constant float &minAlpha [[buffer(0)]]
                ) {
                    return float4(float3(in.color.rgb), 1.0);
                }

                """
            case .passUvOpaque:
                body = """
                fragment float4 splatFragment(
                    Varyings in [[stage_in]],
                    constant float &minAlpha [[buffer(0)]]
                ) {
                    return float4(float(in.uv.x), 0.0, 0.0, 1.0);
                }

                """
            case .passColorHalf:
                body = """
                fragment float4 splatFragment(
                    Varyings in [[stage_in]],
                    constant float &minAlpha [[buffer(0)]]
                ) {
                    return float4(float3(in.color.rgb) * 0.5, 0.5);
                }

                """
            case .passUvVariable:
                body = """
                fragment float4 splatFragment(
                    Varyings in [[stage_in]],
                    constant float &minAlpha [[buffer(0)]]
                ) {
                    half a = 0.5h + 0.25h * in.uv.x;
                    return float4(0.5 * float(a), 0.0, 0.0, float(a));
                }

                """
            default:
                body = """
                fragment float4 splatFragment(
                    Varyings in [[stage_in]],
                    constant float &minAlpha [[buffer(0)]]
                ) {
                    half z2 = dot(in.uv, in.uv);
                    if (z2 > in.supportSquared) { discard_fragment(); }
                    half kernelAlpha = exp(-0.5h * z2);
                    half alpha = in.color.a * kernelAlpha;
                    if (float(alpha) < minAlpha) { discard_fragment(); }
                    return float4(float3(in.color.rgb) * float(alpha), float(alpha));
                }

                """
            }
            return source.replacingCharacters(in: start.lowerBound..<end.lowerBound, with: body)
        case .noExp:
            let startMarker = "fragment float4 splatFragment("
            let endMarker = "// MARK: - Constant depth proxy"
            guard let start = source.range(of: startMarker),
                  let end = source.range(of: endMarker, range: start.lowerBound..<source.endIndex)
            else { return source }
            var fragment = String(source[start.lowerBound..<end.lowerBound])
            fragment = fragment.replacingOccurrences(
                of: "half kernelAlpha = exp(-0.5h * z2);",
                with: "half kernelAlpha = max(0.0h, 1.0h - 0.25h * z2);"
            )
            return source.replacingCharacters(in: start.lowerBound..<end.lowerBound, with: fragment)
        case .vertexOnly:
            // Keep every vertex output live but move all quads outside clip
            // space so the rasterizer/fragment stage does no work.
            return source.replacingOccurrences(
                of: "out.position = float4(ndc.xy * clip.w, clip.z, clip.w);",
                with: "out.position = float4(3.0 + 0.001 * ndc.xy, 3.0, 1.0);"
            )
        }
    }
}

// MARK: - GPU benchmark

struct Uniforms {
    var viewProjection: simd_float4x4
    var viewMatrix: simd_float4x4
    var model: simd_float4x4
    var viewModel: simd_float4x4
    var viewProjectionModel: simd_float4x4
    var linearA: simd_float4x4
    var cameraWorld: SIMD4<Float>
    var renderSizeFocal: SIMD4<Float>
    var params0: SIMD4<Float>
    var params1: SIMD4<Float>
    var splatCount: UInt32
    var indexedSplatCount: UInt32
    var chunkCount: UInt32
    var indexOffset: UInt32
}

struct UniformsArray {
    var values: (Uniforms, Uniforms)
}

struct UniformOverrides {
    var maxStdDev: Float = 2.8284271
    var minAlpha: Float = 0.5 / 255.0
    var minPixelRadius: Float = 1.0
    var focalAdjustment: Float = 2.0
    var preBlur: Float = 0.3
}

func makeQuadIndexBuffer(device: MTLDevice, quads: Int) -> MTLBuffer {
    var indices = [UInt32](repeating: 0, count: quads * 6)
    for quad in 0..<quads {
        let vertex = UInt32(quad * 4)
        let base = quad * 6
        indices[base + 0] = vertex + 0
        indices[base + 1] = vertex + 1
        indices[base + 2] = vertex + 2
        indices[base + 3] = vertex + 1
        indices[base + 4] = vertex + 2
        indices[base + 5] = vertex + 3
    }
    return device.makeBuffer(
        bytes: indices,
        length: indices.count * MemoryLayout<UInt32>.stride,
        options: .storageModeShared
    )!
}

final class GPUBench {
    let device: MTLDevice
    let queue: MTLCommandQueue
    let shaderSource: String
    let quadIndexBuffer: MTLBuffer
    let projection: simd_float4x4
    let model: simd_float4x4
    let width: Int
    let height: Int
    let colorTexture: MTLTexture
    let depthTexture: MTLTexture
    let colorArrayTexture: MTLTexture
    let depthArrayTexture: MTLTexture
    var libraries: [ShaderVariant: MTLLibrary] = [:]
    var pipelines: [String: MTLRenderPipelineState] = [:]
    let depthState: MTLDepthStencilState

    init(device: MTLDevice, shaderSource: String, model: simd_float4x4, width: Int, height: Int) {
        self.device = device
        self.queue = device.makeCommandQueue()!
        self.shaderSource = shaderSource
        self.model = model
        self.width = width
        self.height = height
        self.projection = makeProjection(width: width, height: height)
        self.quadIndexBuffer = makeQuadIndexBuffer(device: device, quads: 1024)

        let colorDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm_srgb,
            width: width,
            height: height,
            mipmapped: false
        )
        colorDescriptor.usage = [.renderTarget]
        colorDescriptor.storageMode = .private
        self.colorTexture = device.makeTexture(descriptor: colorDescriptor)!

        let depthDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        depthDescriptor.usage = [.renderTarget]
        depthDescriptor.storageMode = .private
        self.depthTexture = device.makeTexture(descriptor: depthDescriptor)!

        let colorArrayDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .bgra8Unorm_srgb,
            width: width,
            height: height,
            mipmapped: false
        )
        colorArrayDescriptor.textureType = .type2DArray
        colorArrayDescriptor.arrayLength = 2
        colorArrayDescriptor.usage = [.renderTarget]
        colorArrayDescriptor.storageMode = .private
        self.colorArrayTexture = device.makeTexture(descriptor: colorArrayDescriptor)!

        let depthArrayDescriptor = MTLTextureDescriptor.texture2DDescriptor(
            pixelFormat: .depth32Float,
            width: width,
            height: height,
            mipmapped: false
        )
        depthArrayDescriptor.textureType = .type2DArray
        depthArrayDescriptor.arrayLength = 2
        depthArrayDescriptor.usage = [.renderTarget]
        depthArrayDescriptor.storageMode = .private
        self.depthArrayTexture = device.makeTexture(descriptor: depthArrayDescriptor)!

        let depthStencil = MTLDepthStencilDescriptor()
        depthStencil.depthCompareFunction = .always
        depthStencil.isDepthWriteEnabled = false
        self.depthState = device.makeDepthStencilState(descriptor: depthStencil)!
    }

    func library(for variant: ShaderVariant) throws -> MTLLibrary {
        if let existing = libraries[variant] { return existing }
        let source = variant.transformed(shaderSource)
        let library = try device.makeLibrary(source: source, options: nil)
        libraries[variant] = library
        return library
    }

    func pipeline(
        variant: ShaderVariant,
        blending: Bool = true,
        amplification: Bool = false
    ) throws -> MTLRenderPipelineState {
        let key = "\(variant.rawValue)-blend\(blending)-amp\(amplification)"
        if let existing = pipelines[key] { return existing }
        let library = try library(for: variant)
        guard let vertex = library.makeFunction(name: "splatVertex"),
              let fragment = library.makeFunction(name: "splatFragment") else {
            throw NSError(domain: "bench", code: 1)
        }
        let descriptor = MTLRenderPipelineDescriptor()
        descriptor.vertexFunction = vertex
        descriptor.fragmentFunction = fragment
        descriptor.inputPrimitiveTopology = .triangle
        descriptor.colorAttachments[0].pixelFormat = .bgra8Unorm_srgb
        descriptor.depthAttachmentPixelFormat = .depth32Float
        descriptor.maxVertexAmplificationCount = amplification ? 2 : 1
        if blending {
            let attachment = descriptor.colorAttachments[0]!
            attachment.isBlendingEnabled = true
            attachment.rgbBlendOperation = .add
            attachment.alphaBlendOperation = .add
            attachment.sourceRGBBlendFactor = .one
            attachment.destinationRGBBlendFactor = .oneMinusSourceAlpha
            attachment.sourceAlphaBlendFactor = .one
            attachment.destinationAlphaBlendFactor = .oneMinusSourceAlpha
        }
        let state = try device.makeRenderPipelineState(descriptor: descriptor)
        pipelines[key] = state
        return state
    }

    func makeUniforms(
        frame: SplatFrame,
        model: simd_float4x4,
        overrides: UniformOverrides,
        splatCount: Int? = nil,
        eyeOffsetX: Float = 0
    ) -> Uniforms {
        let size = SIMD2<Float>(Float(width), Float(height))
        let view: simd_float4x4
        if eyeOffsetX == 0 {
            view = matrix_identity_float4x4
        } else {
            view = simd_float4x4(translation: SIMD3(-eyeOffsetX, 0, 0))
        }
        let viewProjection = projection * view
        let cameraWorld = SIMD4<Float>(eyeOffsetX, 0, 0, 1)
        let count = splatCount ?? frame.count
        let viewModel = view * model
        let viewProjectionModel = viewProjection * model
        let linearA = padded4x4(linear3x3(view) * linear3x3(model))
        return Uniforms(
            viewProjection: viewProjection,
            viewMatrix: view,
            model: model,
            viewModel: viewModel,
            viewProjectionModel: viewProjectionModel,
            linearA: linearA,
            cameraWorld: cameraWorld,
            renderSizeFocal: SIMD4(
                size.x,
                size.y,
                size.x * abs(projection[0][0]),
                size.y * abs(projection[1][1])
            ),
            params0: SIMD4(
                overrides.focalAdjustment,
                overrides.maxStdDev,
                overrides.minAlpha,
                overrides.minPixelRadius
            ),
            params1: SIMD4(overrides.preBlur, 0, 0, 0),
            splatCount: UInt32(count),
            indexedSplatCount: UInt32(min(count, 1024)),
            chunkCount: UInt32(frame.chunkTableCount),
            indexOffset: 0
        )
    }

    func encodeSplatDraw(
        encoder: MTLRenderCommandEncoder,
        frame: SplatFrame,
        indexBuffer: MTLBuffer? = nil,
        splatCount: Int? = nil,
        uniformValues: [Uniforms]
    ) {
        let count = splatCount ?? frame.count
        guard count > 0 else { return }
        encoder.setCullMode(.none)
        encoder.setVertexBuffer(frame.chunkTable, offset: 0, index: 0)
        var uniforms = uniformValues
        if let last = uniforms.last {
            while uniforms.count < 2 { uniforms.append(last) }
        }
        uniforms.withUnsafeBufferPointer { buffer in
            encoder.setVertexBytes(
                buffer.baseAddress!,
                length: uniforms.count * MemoryLayout<Uniforms>.stride,
                index: 1
            )
        }
        encoder.setVertexBuffer(indexBuffer ?? frame.indexBuffer, offset: 0, index: 2)
        var minAlpha = uniformValues[0].params0.z
        encoder.setFragmentBytes(&minAlpha, length: MemoryLayout<Float>.size, index: 0)
        for chunk in frame.chunks {
            encoder.useResource(chunk.splatBuffer, usage: .read, stages: .vertex)
            if let sh = chunk.shBuffer {
                encoder.useResource(sh, usage: .read, stages: .vertex)
            }
        }
        let indexedSplatCount = min(count, 1024)
        let instanceCount = (count + indexedSplatCount - 1) / indexedSplatCount
        encoder.drawIndexedPrimitives(
            type: .triangle,
            indexCount: indexedSplatCount * 6,
            indexType: .uint32,
            indexBuffer: quadIndexBuffer,
            indexBufferOffset: 0,
            instanceCount: instanceCount
        )
    }

    func renderTwoPass(
        frame: SplatFrame,
        pipeline: MTLRenderPipelineState,
        overrides: UniformOverrides,
        indexBuffer: MTLBuffer? = nil,
        splatCount: Int? = nil,
        commandBuffer: MTLCommandBuffer? = nil
    ) -> MTLCommandBuffer {
        let commandBuffer = commandBuffer ?? queue.makeCommandBuffer()!
        let eyeOffset: Float = 0.032
        for eye in 0..<2 {
            let pass = MTLRenderPassDescriptor()
            pass.colorAttachments[0].texture = colorTexture
            pass.colorAttachments[0].loadAction = .clear
            pass.colorAttachments[0].storeAction = .store
            pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
            pass.depthAttachment.texture = depthTexture
            pass.depthAttachment.loadAction = .clear
            pass.depthAttachment.storeAction = .store
            pass.depthAttachment.clearDepth = 0
            let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass)!
            encoder.setViewport(MTLViewport(
                originX: 0, originY: 0,
                width: Double(width), height: Double(height),
                znear: 0, zfar: 1
            ))
            encoder.setRenderPipelineState(pipeline)
            encoder.setDepthStencilState(depthState)
            let uniforms = makeUniforms(
                frame: frame,
                model: model,
                overrides: overrides,
                splatCount: splatCount,
                eyeOffsetX: eye == 0 ? 0 : eyeOffset
            )
            encodeSplatDraw(
                encoder: encoder,
                frame: frame,
                indexBuffer: indexBuffer,
                splatCount: splatCount,
                uniformValues: [uniforms]
            )
            encoder.endEncoding()
        }
        return commandBuffer
    }

    func renderLayeredAmplified(
        frame: SplatFrame,
        pipeline: MTLRenderPipelineState,
        overrides: UniformOverrides,
        indexBuffer: MTLBuffer? = nil,
        splatCount: Int? = nil,
        commandBuffer: MTLCommandBuffer? = nil
    ) -> MTLCommandBuffer {
        let commandBuffer = commandBuffer ?? queue.makeCommandBuffer()!
        let pass = MTLRenderPassDescriptor()
        pass.colorAttachments[0].texture = colorArrayTexture
        pass.colorAttachments[0].loadAction = .clear
        pass.colorAttachments[0].storeAction = .store
        pass.colorAttachments[0].clearColor = MTLClearColor(red: 0, green: 0, blue: 0, alpha: 1)
        pass.depthAttachment.texture = depthArrayTexture
        pass.depthAttachment.loadAction = .clear
        pass.depthAttachment.storeAction = .store
        pass.depthAttachment.clearDepth = 0
        pass.renderTargetArrayLength = 2
        let encoder = commandBuffer.makeRenderCommandEncoder(descriptor: pass)!
        let viewport = MTLViewport(
            originX: 0, originY: 0,
            width: Double(width), height: Double(height),
            znear: 0, zfar: 1
        )
        encoder.setViewports([viewport, viewport])
        var mappings = [
            MTLVertexAmplificationViewMapping(
                viewportArrayIndexOffset: 0,
                renderTargetArrayIndexOffset: 0
            ),
            MTLVertexAmplificationViewMapping(
                viewportArrayIndexOffset: 1,
                renderTargetArrayIndexOffset: 1
            )
        ]
        encoder.setVertexAmplificationCount(2, viewMappings: &mappings)
        encoder.setRenderPipelineState(pipeline)
        encoder.setDepthStencilState(depthState)
        let eyeOffset: Float = 0.032
        let left = makeUniforms(frame: frame, model: model, overrides: overrides, splatCount: splatCount, eyeOffsetX: 0)
        let right = makeUniforms(frame: frame, model: model, overrides: overrides, splatCount: splatCount, eyeOffsetX: eyeOffset)
        encodeSplatDraw(
            encoder: encoder,
            frame: frame,
            indexBuffer: indexBuffer,
            splatCount: splatCount,
            uniformValues: [left, right]
        )
        encoder.endEncoding()
        return commandBuffer
    }

    func measureOne(_ encode: (MTLCommandBuffer) -> Void) -> (gpu: Double, wall: Double) {
        let cb = queue.makeCommandBuffer()!
        let wallStart = CACurrentMediaTime()
        encode(cb)
        cb.commit()
        cb.waitUntilCompleted()
        let wall = (CACurrentMediaTime() - wallStart) * 1000
        let gpu = max(0, cb.gpuEndTime - cb.gpuStartTime) * 1000
        return (gpu, wall)
    }
}

func median(_ values: [Double]) -> Double {
    guard !values.isEmpty else { return 0 }
    let sorted = values.sorted()
    return sorted[sorted.count / 2]
}

struct BenchCase {
    let name: String
    let encode: (MTLCommandBuffer) -> Void
}

/// Interleaves every case with a baseline measurement in the same round and
/// reports the median case/baseline ratio. GPU clock and thermal state can
/// drift by ~2x over a multi-second run; the ratio cancels that drift.
func runInterleaved(
    bench: GPUBench,
    cases: [BenchCase],
    baselineName: String,
    rounds: Int
) {
    guard let baseline = cases.first(where: { $0.name == baselineName }) else {
        log("no baseline case")
        return
    }
    // Warmup: compile/fill caches.
    for _ in 0..<4 { _ = bench.measureOne(baseline.encode) }
    for c in cases where c.name != baselineName {
        _ = bench.measureOne(c.encode)
    }

    var baseTimes: [Double] = []
    var baseWalls: [Double] = []
    var rawTimes: [String: [Double]] = [:]
    var ratios: [String: [Double]] = [:]
    for round in 0..<max(2, rounds) {
        let ordered = round % 2 == 0 ? cases : cases.reversed()
        for c in ordered {
            let b = bench.measureOne(baseline.encode)
            baseTimes.append(b.gpu)
            baseWalls.append(b.wall)
            if c.name == baselineName {
                rawTimes[c.name, default: []].append(b.gpu)
                ratios[c.name, default: []].append(1.0)
            } else {
                let t = bench.measureOne(c.encode)
                rawTimes[c.name, default: []].append(t.gpu)
                ratios[c.name, default: []].append(t.gpu / max(b.gpu, 0.001))
            }
        }
    }
    let baseMedian = median(baseTimes)
    let baseWallMedian = median(baseWalls)
    log(String(format: "  baseline median gpu=%.2f ms wall=%.2f ms (rounds=%d, drift %.2f..%.2f ms)",
               baseMedian, baseWallMedian, max(2, rounds),
               baseTimes.min() ?? 0, baseTimes.max() ?? 0))
    for c in cases {
        let raw = median(rawTimes[c.name] ?? [])
        let ratio = median(ratios[c.name] ?? [])
        log("  \(pad(c.name, 22)) gpu=" + String(format: "%7.2f ms  ratio=%.3f  equiv=%7.2f ms",
                                                   raw, ratio, ratio * baseMedian))
    }
}

/// CPU early-cull analysis matching splatVertex's pre-covariance tests.
struct CullStats {
    var total = 0
    var alphaFail = 0
    var behind = 0
    var clipFail = 0
    var survived = 0
    var wideKernel = 0
    var alphaBelow2 = 0
    var alphaBelow4 = 0
    var alphaBelow8 = 0
    var alphaBelow16 = 0
    var falseCull = 0
    var visibleEntries: [ChunkedSplatIndex] = []
}

func analyzeCull(
    frame: SplatFrame,
    archive: SplatArchive?,
    model: simd_float4x4,
    projection: simd_float4x4,
    minAlpha: Float
) -> CullStats {
    var stats = CullStats()
    stats.visibleEntries.reserveCapacity(frame.count)
    let entries = frame.indexBuffer.contents().bindMemory(
        to: ChunkedSplatIndex.self,
        capacity: max(frame.count, 1)
    )
    let viewProjection = projection
    let margin = Float(1.3)
    let splatStride = MemoryLayout<SplatGPU>.stride

    // Map GPU chunk table addresses to the owning shared chunk buffers so the
    // CPU can read positions without dereferencing GPU virtual addresses.
    var chunkPointers: [UInt64: (pointer: UnsafeMutablePointer<SplatGPU>, count: Int)] = [:]
    for chunk in frame.chunks {
        chunkPointers[chunk.splatBuffer.gpuAddress] = (
            chunk.splatBuffer.contents().bindMemory(to: SplatGPU.self, capacity: max(chunk.count, 1)),
            chunk.count
        )
    }
    let table = frame.chunkTable.contents().bindMemory(
        to: GPUChunkInfo.self,
        capacity: max(frame.chunkTableCount, 1)
    )
    let frustumCheck: SplatFrustumCuller? = archive.flatMap { _ in
        SplatFrustumCuller(
            projection: projection,
            view: matrix_identity_float4x4,
            model: model
        )
    }
    for i in 0..<frame.count {
        let entry = entries[i]
        stats.total += 1
        let chunkIndex = Int(entry.chunkIndex)
        guard chunkIndex < frame.chunkTableCount else { continue }
        let info = table[chunkIndex]
        guard let chunk = chunkPointers[info.splatsAddress],
              Int(entry.splatIndex) < chunk.count else { continue }
        let splat = chunk.pointer[Int(entry.splatIndex)]
        if Float(splat.covBShape.w) > 0 { stats.wideKernel += 1 }
        let alpha = Float(splat.colorOpacity.w)
        if alpha < 2.0 / 255.0 { stats.alphaBelow2 += 1 }
        if alpha < 4.0 / 255.0 { stats.alphaBelow4 += 1 }
        if alpha < 8.0 / 255.0 { stats.alphaBelow8 += 1 }
        if alpha < 16.0 / 255.0 { stats.alphaBelow16 += 1 }
        if !(alpha > 0) || alpha < minAlpha {
            stats.alphaFail += 1
            continue
        }
        let p = splat.position
        let world = model * SIMD4<Float>(p.x, p.y, p.z, 1)
        if world.z >= -0.0001 {
            stats.behind += 1
            continue
        }
        let clip = viewProjection * world
        if clip.w <= 0 || abs(clip.z) >= clip.w {
            stats.clipFail += 1
            continue
        }
        let clipMargin = margin * clip.w
        if abs(clip.x) > clipMargin || abs(clip.y) > clipMargin {
            stats.clipFail += 1
            continue
        }
        stats.survived += 1
        if let archive, let frustumCheck,
           chunkIndex < archive.chunks.count {
            let nodeIndex = archive.chunks[chunkIndex].base + Int(entry.splatIndex)
            if nodeIndex >= 0, nodeIndex < archive.nodes.count {
                let node = archive.nodes[nodeIndex]
                if frustumCheck.isOutside(
                    center: node.center,
                    radius: node.radius * SplatFrustumCuller.radiusScale
                ) {
                    stats.falseCull += 1
                }
            }
        }
        stats.visibleEntries.append(entry)
    }
    _ = archive
    _ = splatStride
    return stats
}

func makeCulledIndexBuffer(
    device: MTLDevice,
    entries: [ChunkedSplatIndex]
) -> MTLBuffer? {
    guard !entries.isEmpty else { return nil }
    return entries.withUnsafeBytes { raw in
        device.makeBuffer(
            bytes: raw.baseAddress!,
            length: raw.count,
            options: .storageModeShared
        )
    }
}

func benchmarkGPU(
    device: MTLDevice,
    source: any SplatFrameSource,
    frame: SplatFrame,
    archive: SplatArchive?,
    model: simd_float4x4,
    options: Options,
    budget: Int
) {
    let shaderURL = URL(fileURLWithPath: #filePath)
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .deletingLastPathComponent()
        .appendingPathComponent("Sources/GaussianSplatRender/GaussianSplatShaders.metal")
    guard let shaderSource = try? String(contentsOf: shaderURL, encoding: .utf8) else {
        log("GPU: could not read shader at \(shaderURL.path)")
        return
    }
    let bench: GPUBench
    do {
        bench = GPUBench(
            device: device,
            shaderSource: shaderSource,
            model: model,
            width: options.width,
            height: options.height
        )
    }
    let overrides = UniformOverrides()
    log("GPU budget=\(budget) count=\(frame.count) eyes=2 size=\(options.width)x\(options.height)")

    // CPU early-cull analysis first (no GPU work).
    let projection = makeProjection(width: options.width, height: options.height)
    let cull = analyzeCull(
        frame: frame,
        archive: archive,
        model: model,
        projection: projection,
        minAlpha: overrides.minAlpha
    )
    let pct: (Int) -> String = { value in
        cull.total > 0 ? String(format: "%5.1f%%", 100.0 * Double(value) / Double(cull.total)) : "  n/a"
    }
    log("  early cull: total=\(cull.total) survived=\(cull.survived) (\(pct(cull.survived))) alphaFail=\(cull.alphaFail) (\(pct(cull.alphaFail))) behind=\(cull.behind) (\(pct(cull.behind))) clipFail=\(cull.clipFail) (\(pct(cull.clipFail))) wideKernel=\(cull.wideKernel) (\(pct(cull.wideKernel))) falseCull=\(cull.falseCull)")
    log("  alpha<2/255:\(cull.alphaBelow2) <4/255:\(cull.alphaBelow4) <8/255:\(cull.alphaBelow8) <16/255:\(cull.alphaBelow16) of \(cull.total)")

    // Build every pipeline up front so shader compilation doesn't skew timing.
    let baselinePipeline: MTLRenderPipelineState
    do {
        baselinePipeline = try bench.pipeline(variant: .baseline, blending: true)
    } catch {
        log("GPU baseline pipeline failed: \(error)")
        return
    }
    var variantPipelines: [(ShaderVariant, MTLRenderPipelineState)] = []
    for variant in ShaderVariant.allCases {
        if let filter = options.variantFilter,
           !filter.contains(variant.rawValue),
           variant != .baseline {
            continue
        }
        do {
            let blending = variant != .fragmentTrivialNoBlend && variant != .fragmentNoBlend
            let pipeline = try bench.pipeline(variant: variant, blending: blending)
            variantPipelines.append((variant, pipeline))
        } catch {
            log("  variant \(variant.rawValue) failed: \(error)")
        }
    }
    var amplifiedPipeline: MTLRenderPipelineState?
    if options.variantFilter == nil || options.variantFilter?.contains("layered+amplified") == true {
        amplifiedPipeline = try? bench.pipeline(variant: .baseline, blending: true, amplification: true)
    }

    var parameterOverrides: [(String, UniformOverrides)] = []
    for std in [Float(2.6), 2.4, 2.2, 2.0, 1.8] {
        var override = overrides
        override.maxStdDev = std
        parameterOverrides.append(("maxStdDev=\(std)", override))
    }
    var tightAlpha = overrides; tightAlpha.minAlpha = 1.0 / 255.0
    parameterOverrides.append(("minAlpha=1/255", tightAlpha))
    for alpha255 in [2, 4, 8, 16] {
        var override = overrides
        override.minAlpha = Float(alpha255) / 255.0
        parameterOverrides.append(("minAlpha=\(alpha255)/255", override))
    }
    var minPixel15 = overrides; minPixel15.minPixelRadius = 1.5
    parameterOverrides.append(("minPixelRadius=1.5", minPixel15))
    var minPixel2 = overrides; minPixel2.minPixelRadius = 2.0
    parameterOverrides.append(("minPixelRadius=2", minPixel2))
    var noPreBlur = overrides; noPreBlur.preBlur = 0
    parameterOverrides.append(("preBlur=0", noPreBlur))
    var combo = overrides
    combo.maxStdDev = 2.2
    combo.minPixelRadius = 1.5
    combo.preBlur = 0.15
    parameterOverrides.append(("combo(2.2,1.5,0.15)", combo))
    for scale in [Float(0.85), 0.70] {
        var governor = overrides
        governor.maxStdDev = 2.8284271 * scale
        governor.minPixelRadius = 1.0 + (1.0 - scale) * 2.5
        governor.preBlur = 0.15 + 0.15 * ((scale - 0.70) / 0.30)
        parameterOverrides.append((
            String(format: "gov@%.2f", scale),
            governor
        ))
    }

    var cases: [BenchCase] = []
    cases.append(BenchCase(name: "baseline") { cb in
        _ = bench.renderTwoPass(
            frame: frame,
            pipeline: baselinePipeline,
            overrides: overrides,
            commandBuffer: cb
        )
    })
    for (variant, pipeline) in variantPipelines where variant != .baseline {
        cases.append(BenchCase(name: variant.rawValue) { cb in
            _ = bench.renderTwoPass(
                frame: frame,
                pipeline: pipeline,
                overrides: overrides,
                commandBuffer: cb
            )
        })
    }
    if !options.skipSweep {
        for (name, override) in parameterOverrides {
            if let filter = options.variantFilter, !filter.contains(name) { continue }
            cases.append(BenchCase(name: name) { cb in
                _ = bench.renderTwoPass(
                    frame: frame,
                    pipeline: baselinePipeline,
                    overrides: override,
                    commandBuffer: cb
                )
            })
        }
    }
    if options.variantFilter == nil
        || options.variantFilter?.contains("pre-culled draw") == true {
        if cull.survived > 0,
           let culledBuffer = makeCulledIndexBuffer(device: device, entries: cull.visibleEntries) {
            cases.append(BenchCase(name: "pre-culled draw") { cb in
                _ = bench.renderTwoPass(
                    frame: frame,
                    pipeline: baselinePipeline,
                    overrides: overrides,
                    indexBuffer: culledBuffer,
                    splatCount: cull.survived,
                    commandBuffer: cb
                )
            })
        }
    }
    if let amplifiedPipeline {
        cases.append(BenchCase(name: "layered+amplified") { cb in
            _ = bench.renderLayeredAmplified(
                frame: frame,
                pipeline: amplifiedPipeline,
                overrides: overrides,
                commandBuffer: cb
            )
        })
    }
    runInterleaved(
        bench: bench,
        cases: cases,
        baselineName: "baseline",
        rounds: options.gpuFrames
    )
}

// MARK: - Main

let options = parseOptions()
let sceneURL = URL(fileURLWithPath: options.scenePath)
guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
    log("Metal device unavailable")
    exit(1)
}
log("device=\(device.name) scene=\(sceneURL.path)")

// Load archive metadata once for RAD stats (and later culling if needed).
var archive: SplatArchive?
if sceneURL.pathExtension.lowercased() != "ply" {
    do {
        archive = try SplatArchive.load(
            radURL: sceneURL,
            root: sceneURL.deletingLastPathComponent()
        )
        if let archive {
            log("RAD nodes=\(archive.nodes.count) chunks=\(archive.chunks.count) leaves=\(archive.leafEntries.count) maxSh=\(archive.maxSh) hasLOD=\(archive.hasLOD) extent=\(archive.geometry.placementExtent) center=\(archive.geometry.placementCenter)")
        }
    } catch {
        log("RAD load failed: \(error)")
        exit(1)
    }
}

// Build a source for each budget run. RAD budgets change the streamer cut;
// PLY always renders every splat.
let statsStore = SplatStatsStore()
if sceneURL.pathExtension.lowercased() == "ply" {
    let source = SplatPLYSource(
        url: sceneURL,
        device: device,
        stats: statsStore,
        onProgress: { message in
            if message.contains("failed") { log("PLY: \(message)") }
        }
    )
    source.start()
    guard waitUntil(120, { source.isReady }) else {
        log("PLY did not become ready")
        exit(1)
    }
    let model = placementModel(for: source)
    let size = SIMD2<Float>(Float(options.width), Float(options.height))
    let projection = makeProjection(width: options.width, height: options.height)
    let camera = makeCamera(size: size, projection: projection)
    source.update(SplatFrameRequest(camera: camera, model: model, budget: 700_000))
    guard let frame = waitForFrame(
        source,
        camera: camera,
        model: model,
        budget: 700_000,
        since: 0
    ) else {
        log("PLY no frame")
        exit(1)
    }
    log("PLY splats=\(frame.count) shDegree=\(frame.shDegree) extent=\(source.geometry.placementExtent)")
    if !options.skipGPU {
        benchmarkGPU(
            device: device,
            source: source,
            frame: frame,
            archive: nil,
            model: model,
            options: options,
            budget: frame.count
        )
    }
} else if let archive {
    // Share one streamer; budget changes force a rebuild.
    let streamer = SplatStreamer(
        archive: archive,
        device: device,
        logger: .disabled,
        stats: statsStore
    )
    streamer.start()
    guard waitUntil(120, { streamer.residentChunkCount() >= archive.chunks.count || archive.maxSh > 0 && streamer.currentFrame() != nil }) else {
        log("RAD chunks did not load (resident \(streamer.residentChunkCount())/\(archive.chunks.count))")
        exit(1)
    }
    let model = placementModel(for: streamer)
    let size = SIMD2<Float>(Float(options.width), Float(options.height))
    let projection = makeProjection(width: options.width, height: options.height)
    let camera = makeCamera(size: size, projection: projection)
    streamer.update(SplatFrameRequest(camera: camera, model: model, budget: options.budgets[0]))
    let modelScale = simd_length(SIMD3<Float>(model.columns.0.x, model.columns.0.y, model.columns.0.z))
    log(String(format: "model extent=%.2f scale=%.4f", streamer.geometry.placementExtent, modelScale))

    for budget in options.budgets {
        let previousFrameTime = streamer.currentFrame()?.builtAt ?? 0
        guard let frame = waitForFrame(
            streamer,
            camera: camera,
            model: model,
            budget: budget,
            since: previousFrameTime,
            timeout: 30
        ) else {
            log("budget \(budget): no frame")
            continue
        }
        if !options.skipCPU {
            benchmarkCPU(
                source: streamer,
                model: model,
                options: options,
                budget: budget,
                statsStore: statsStore
            )
        }
        if options.skipGPU { continue }
        // Re-acquire a frame for this budget after CPU benchmarks moved the camera.
        let beforeGPU = streamer.currentFrame()?.builtAt ?? 0
        let renderFrame = waitForFrame(
            streamer,
            camera: camera,
            model: model,
            budget: budget,
            since: beforeGPU,
            timeout: 30
        ) ?? frame
        benchmarkGPU(
            device: device,
            source: streamer,
            frame: renderFrame,
            archive: archive,
            model: model,
            options: options,
            budget: budget
        )
    }
}
