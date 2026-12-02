import CryptoKit
import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

/// A seeded SplitMix64 generator, so every random frame is the same on every run.
private struct SeededGenerator: RandomNumberGenerator {
    var state: UInt64
    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var z = state
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        return z ^ (z >> 31)
    }
}

private func fourCC(_ code: String) -> UInt32 { code.utf8.reduce(0) { $0 << 8 | UInt32($1) } }

/// One frame: its descriptor, the CPU planes and the matching Metal plane textures.
private struct Frame {
    let descriptor: VideoSourceDescriptor
    let planes: [VideoSourcePlane]
    let textures: [any MTLTexture]

    var fetch: VideoSourceFetch { get throws { try VideoSourceFetch(descriptor: descriptor, planes: planes) } }
}

private func texture<T>(
    _ values: [T], format: MTLPixelFormat, width: Int, height: Int, texelBytes: Int, device: any MTLDevice
) throws -> any MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
    d.storageMode = .shared
    d.usage = .shaderRead
    let texture = try #require(device.makeTexture(descriptor: d))
    values.withUnsafeBytes {
        texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                        withBytes: $0.baseAddress!, bytesPerRow: width * texelBytes)
    }
    return texture
}

/// A bi-planar frame with integer codes (Cb, Cr per chroma texel). Codes wider than 8 bits are
/// left-justified in 16-bit storage.
private func biPlanarFrame(
    bits: Int, chroma: VideoChromaSampling, width: Int, height: Int, signal: VideoSignalDescription,
    device: any MTLDevice, codes: (_ plane: Int, _ index: Int) -> UInt16
) throws -> Frame {
    let code: UInt32 = switch bits {
    case 8: fourCC(chroma == .yuv420 ? "420v" : chroma == .yuv422 ? "422v" : "444v")
    case 10: fourCC(chroma == .yuv420 ? "x420" : chroma == .yuv422 ? "x422" : "x444")
    default: 0
    }
    let packing: SamplePacking = switch bits {
    case 8: .native(bits: 8)
    case 10, 12: .msbPacked(bits: bits)
    default: .native(bits: 16)
    }
    let descriptor = try VideoSourceDescriptor(
        pixelFormat: code, width: width, height: height, layout: .biPlanarYCbCr, chroma: chroma,
        packing: packing, signal: signal, hasAlpha: false)
    let sizes = descriptor.planes
    let luma = (0..<width * height).map { codes(0, $0) }
    let pairs = (0..<sizes[1].width * sizes[1].height * 2).map { codes(1, $0) }
    if bits == 8 {
        let y = luma.map { UInt8($0) }, c = pairs.map { UInt8($0) }
        return Frame(
            descriptor: descriptor,
            planes: [try VideoSourcePlane(width: width, height: height, components: 1, uInt8: y),
                     try VideoSourcePlane(width: sizes[1].width, height: sizes[1].height, components: 2, uInt8: c)],
            textures: [try texture(y, format: .r8Unorm, width: width, height: height, texelBytes: 1, device: device),
                       try texture(c, format: .rg8Unorm, width: sizes[1].width, height: sizes[1].height,
                                   texelBytes: 2, device: device)])
    }
    let y = luma.map { $0 << (16 - bits) }, c = pairs.map { $0 << (16 - bits) }
    return Frame(
        descriptor: descriptor,
        planes: [try VideoSourcePlane(width: width, height: height, components: 1, uInt16: y),
                 try VideoSourcePlane(width: sizes[1].width, height: sizes[1].height, components: 2, uInt16: c)],
        textures: [try texture(y, format: .r16Unorm, width: width, height: height, texelBytes: 2, device: device),
                   try texture(c, format: .rg16Unorm, width: sizes[1].width, height: sizes[1].height,
                               texelBytes: 4, device: device)])
}

private func packed422Frame(from planar: Frame, device: any MTLDevice) throws -> Frame {
    let (width, height) = (planar.descriptor.width, planar.descriptor.height)
    let pairWidth = (width + 1) / 2
    guard case .uInt16(let luma) = planar.planes[0].storage,
          case .uInt16(let chroma) = planar.planes[1].storage else {
        throw ColorError("The v216 fixture needs bi-planar 16-bit words.")
    }
    var words: [UInt16] = []
    for y in 0..<height {
        for pair in 0..<pairWidth {
            let x = pair * 2
            let c = (y * pairWidth + pair) * 2
            words.append(chroma[c])
            words.append(luma[y * width + x])
            words.append(chroma[c + 1])
            words.append(x + 1 < width ? luma[y * width + x + 1] : .max)
        }
    }
    let descriptor = try VideoSourceDescriptor(
        pixelFormat: fourCC("v216"), width: width, height: height, layout: .packedYCbCr422, chroma: .yuv422,
        packing: .native(bits: 16), signal: planar.descriptor.signal, hasAlpha: false)
    return Frame(
        descriptor: descriptor,
        planes: [try VideoSourcePlane(width: pairWidth, height: height, components: 4, uInt16: words)],
        textures: [try texture(words, format: .rgba16Unorm, width: pairWidth, height: height,
                               texelBytes: 8, device: device)])
}

private func rgbaFloatFrame(
    _ values: [SIMD4<Float>], width: Int, height: Int, hasAlpha: Bool = true, device: any MTLDevice
) throws -> Frame {
    let descriptor = try VideoSourceDescriptor(
        pixelFormat: fourCC("RGfA"), width: width, height: height, layout: .interleavedRGBA, chroma: .yuv444,
        packing: .normalizedFloat,
        signal: VideoSignalDescription(primaries: .bt2020, transfer: .linear, matrix: .identity, range: .full),
        hasAlpha: hasAlpha)
    let flat = values.flatMap { [$0.x, $0.y, $0.z, $0.w] }
    return Frame(
        descriptor: descriptor,
        planes: [try VideoSourcePlane(width: width, height: height, components: 4, float32: flat)],
        textures: [try texture(flat, format: .rgba32Float, width: width, height: height, texelBytes: 16, device: device)])
}

private func dispatch(
    _ pipeline: any MTLComputePipelineState, width: Int, height: Int, device: any MTLDevice,
    encode: (any MTLComputeCommandEncoder) -> Void
) throws {
    let queue = try #require(device.makeCommandQueue())
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    encode(encoder)
    encoder.dispatchThreads(.init(width: width, height: height, depth: 1),
                            threadsPerThreadgroup: .init(width: 8, height: 8, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
}

private func fetchPipeline(device: any MTLDevice) throws -> any MTLComputePipelineState {
    let source = "#include <metal_stdlib>\nusing namespace metal;\n" + VideoUniforms.mslSource + VideoSourceKernel.fetchSource
        + """
        kernel void fetch(texture2d<float, access::read> p0 [[texture(0)]], texture2d<float, access::read> p1 [[texture(1)]],
                          constant PrismVideoSource& s [[buffer(0)]], device float4* out [[buffer(1)]],
                          uint2 p [[thread_position_in_grid]]) {
            if (p.x >= s.size.x || p.y >= s.size.y) return;
            out[p.y * s.size.x + p.x] = prismFetchSource(p0, p1, s, p);
        }
        """
    let library = try device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
    return try device.makeComputePipelineState(function: try #require(library.makeFunction(name: "fetch")))
}

private func gpuFetch(_ frame: Frame, pipeline: any MTLComputePipelineState, device: any MTLDevice) throws -> [SIMD4<Float>] {
    let count = frame.descriptor.width * frame.descriptor.height
    let output = try #require(device.makeBuffer(length: count * 16))
    var uniforms = VideoSourceUniforms(frame.descriptor)
    try dispatch(pipeline, width: frame.descriptor.width, height: frame.descriptor.height, device: device) { encoder in
        encoder.setTexture(frame.textures[0], index: 0)
        encoder.setTexture(frame.textures.count > 1 ? frame.textures[1] : frame.textures[0], index: 1)
        withUnsafeBytes(of: &uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        encoder.setBuffer(output, offset: 0, index: 1)
    }
    return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: count))
}

/// Runs `kernel` on `frame` with `pipeline` and reads the output texture back as `Float`.
private func runFused(
    _ kernel: FusedVideoKernel, frame: Frame, pipeline: any MTLComputePipelineState, device: any MTLDevice,
    output format: MTLPixelFormat = .rgba32Float
) throws -> [SIMD4<Float>] {
    let (width, height) = (frame.descriptor.width, frame.descriptor.height)
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
    d.storageMode = .shared
    d.usage = .shaderWrite
    let output = try #require(device.makeTexture(descriptor: d))
    let tables = try MetalTables(kernel.program, device: device)
    var uniforms = kernel.uniforms
    try dispatch(pipeline, width: width, height: height, device: device) { encoder in
        encoder.setTexture(frame.textures[0], index: 0)
        encoder.setTexture(frame.textures.count > 1 ? frame.textures[1] : frame.textures[0], index: 1)
        tables.bind(to: encoder)
        encoder.setTexture(output, index: 3)
        withUnsafeBytes(of: &uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 1) }
    }
    let region = MTLRegionMake2D(0, 0, width, height)
    if format == .rgba16Float {
        var texels = [SIMD4<Float16>](repeating: .zero, count: width * height)
        texels.withUnsafeMutableBytes { output.getBytes($0.baseAddress!, bytesPerRow: width * 8, from: region, mipmapLevel: 0) }
        return texels.map { SIMD4<Float>($0) }
    }
    var texels = [SIMD4<Float>](repeating: .zero, count: width * height)
    texels.withUnsafeMutableBytes { output.getBytes($0.baseAddress!, bytesPerRow: width * 16, from: region, mipmapLevel: 0) }
    return texels
}

private func compile(_ kernel: FusedVideoKernel, device: any MTLDevice) throws -> any MTLComputePipelineState {
    let library = try device.makeLibrary(source: kernel.source, options: VideoUniforms.compileOptions())
    let function = try #require(library.makeFunction(name: FusedVideoKernel.functionName))
    return try device.makeComputePipelineState(function: function)
}

/// Scene-linear error (docs/video.md "Accuracy budgets"): relative to the reference above `floor`, absolute below it.
private func linearError(_ gpu: SIMD4<Float>, _ expected: SIMD4<Double>, floor: Double) -> Double {
    var worst = 0.0
    for lane in 0..<3 {
        let difference = abs(Double(gpu[lane]) - expected[lane])
        worst = max(worst, abs(expected[lane]) > floor ? difference / abs(expected[lane]) : difference / floor)
    }
    return worst
}

// MARK: - Source fetch

/// The Metal fetch against `VideoSourceFetch.fetch` on every bridge format and layout, every chroma location,
/// odd and even sizes, random codes.
@Test func fetchMatchesReferenceOnEveryFormat() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let pipeline = try fetchPipeline(device: device)
    var rng = SeededGenerator(state: 0x5EED_F37C)
    var worst = [String: Double]()

    // Budgets in code values at each format's depth (docs/video.md "Accuracy budgets"): `ulps` units of 2⁻²⁴ (one Float ulp in [0.5, 1))
    // times each lane's codes per normalized unit. A single unorm read rounds `code / max` to Float, within half
    // an ulp, so plain reads get one unit: measured 0.50 (y416 0.0019 codes, 10-bit 4:4:4 3.0e-5 codes, l10r
    // 3.0e-5 codes). Bilinear chroma adds a subtraction, a product and a sum in Float on top of the reads, so
    // interpolated chroma gets four units: measured 1.2 (10-bit 4:2:0 7.3e-5 codes, 4:2:2 6.1e-5 codes; 8-bit
    // 1.5e-5 codes). Float reads involve no arithmetic and must be exact.
    func compare(_ frame: Frame, name: String, codes: SIMD4<Double>, ulps: Double) throws {
        let expected = try frame.fetch.fetch()
        let gpu = try gpuFetch(frame, pipeline: pipeline, device: device)
        for (index, (e, g)) in zip(expected, gpu).enumerated() {
            let difference = simd_abs(SIMD4<Double>(g) - e)
            worst[name] = max(worst[name] ?? 0, simd_reduce_max(difference * codes))
            if simd_reduce_max(difference) > ulps * 0x1p-24 {
                Issue.record("\(name) \(frame.descriptor.width)×\(frame.descriptor.height) texel \(index): \(g) vs \(e)")
                return
            }
        }
    }

    for bits in [8, 10] {
        // Codes at the format's depth: 8-bit reads are code / 255; 10-bit MSB-packed reads are code · 64 / 65535.
        let code = bits == 8 ? 255.0 : 65535.0 / 64
        for chroma in [VideoChromaSampling.yuv444, .yuv422, .yuv420] {
            for location in ChromaLocation.allCases {
                for (width, height) in [(6, 4), (7, 5), (1, 1)] {
                    let signal = VideoSignalDescription(
                        primaries: .bt709, transfer: .bt709, matrix: .bt709, chromaLocation: location)
                    let frame = try biPlanarFrame(
                        bits: bits, chroma: chroma, width: width, height: height, signal: signal, device: device
                    ) { _, _ in UInt16.random(in: 0...(bits == 8 ? 255 : 1023), using: &rng) }
                    try compare(frame, name: "\(bits)-bit \(chroma)", codes: SIMD4(repeating: code),
                                ulps: chroma == .yuv444 ? 1 : 4)
                }
            }
        }
    }

    for (width, height) in [(6, 4), (7, 5)] {
        let count = width * height
        for hasAlpha in [true, false] {
            // `y416`: rgba16Unorm A Y′ Cb Cr, 16-bit codes.
            let ayuv = (0..<count * 4).map { _ in UInt16.random(in: 0...UInt16.max, using: &rng) }
            let ayuvDescriptor = try VideoSourceDescriptor(
                pixelFormat: fourCC("y416"), width: width, height: height, layout: .interleavedAYCbCr, chroma: .yuv444,
                packing: .native(bits: 16),
                signal: VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709), hasAlpha: hasAlpha)
            try compare(
                Frame(descriptor: ayuvDescriptor,
                      planes: [try VideoSourcePlane(width: width, height: height, components: 4, uInt16: ayuv)],
                      textures: [try texture(ayuv, format: .rgba16Unorm, width: width, height: height, texelBytes: 8,
                                             device: device)]),
                name: "y416", codes: SIMD4(repeating: 65535), ulps: 1)

            // `RGhA` and `RGfA`: float reads with no arithmetic, so they are exact.
            let rgbaSignal = VideoSignalDescription(primaries: .bt2020, transfer: .linear, matrix: .identity, range: .full)
            let half = (0..<count * 4).map { _ in Float16(Float.random(in: -2...64, using: &rng)) }
            let halfDescriptor = try VideoSourceDescriptor(
                pixelFormat: fourCC("RGhA"), width: width, height: height, layout: .interleavedRGBA, chroma: .yuv444,
                packing: .normalizedFloat, signal: rgbaSignal, hasAlpha: hasAlpha)
            try compare(
                Frame(descriptor: halfDescriptor,
                      planes: [try VideoSourcePlane(width: width, height: height, components: 4, float16: half)],
                      textures: [try texture(half, format: .rgba16Float, width: width, height: height, texelBytes: 8,
                                             device: device)]),
                name: "RGhA", codes: SIMD4(repeating: 1), ulps: 0)
            let single = (0..<count * 4).map { _ in Float.random(in: -2...1000, using: &rng) }
            try compare(try rgbaFloatFrame(
                (0..<count).map { SIMD4(single[4 * $0..<4 * $0 + 4]) }, width: width, height: height,
                hasAlpha: hasAlpha, device: device), name: "RGfA", codes: SIMD4(repeating: 1), ulps: 0)

            // `l10r`: bgr10a2Unorm, 10-bit RGB codes and a 2-bit alpha code.
            let words = (0..<count).map { _ in UInt32.random(in: 0...UInt32.max, using: &rng) }
            let packedDescriptor = try VideoSourceDescriptor(
                pixelFormat: fourCC("l10r"), width: width, height: height, layout: .interleavedRGBA, chroma: .yuv444,
                packing: .native(bits: 10), signal: rgbaSignal, hasAlpha: hasAlpha)
            try compare(
                Frame(descriptor: packedDescriptor,
                      planes: [try VideoSourcePlane(width: width, height: height, argb2101010LEPacked: words)],
                      textures: [try texture(words, format: .bgr10a2Unorm, width: width, height: height, texelBytes: 4,
                                             device: device)]),
                name: "l10r", codes: SIMD4(1023, 1023, 1023, 3), ulps: 1)
        }
    }
    for name in worst.keys.sorted() { print("Metal fetch maximum code error", name, worst[name]!) }
}

@Test func packed422MetalFetchMatchesBiPlanarBitForBit() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let pipeline = try fetchPipeline(device: device)
    var rng = SeededGenerator(state: 0x7632_3136)
    for bits in [10, 12, 14, 16] {
        let maxCode = UInt16.max >> (16 - bits)
        for location in ChromaLocation.allCases.map(Optional.some) + [nil] {
            let signal = VideoSignalDescription(
                primaries: .bt709, transfer: .bt709, matrix: .bt709, chromaLocation: location)
            for (width, height) in [(6, 4), (7, 5), (1, 1)] {
                let planar = try biPlanarFrame(
                    bits: bits, chroma: .yuv422, width: width, height: height, signal: signal, device: device
                ) { _, _ in UInt16.random(in: 0...maxCode, using: &rng) }
                let packed = try packed422Frame(from: planar, device: device)
                let p = try gpuFetch(packed, pipeline: pipeline, device: device)
                let b = try gpuFetch(planar, pipeline: pipeline, device: device)
                for (i, (lhs, rhs)) in zip(p, b).enumerated() {
                    #expect((0..<4).allSatisfy { lhs[$0].bitPattern == rhs[$0].bitPattern },
                            "\(bits)-bit \(width)×\(height) \(String(describing: location)), pixel \(i): \(lhs) vs \(rhs)")
                }
            }
        }
    }
}

// MARK: - End to end

private struct EndToEnd {
    let name: String
    let chroma: VideoChromaSampling
    let signal: VideoSignalDescription
    let transfer: TransferFunction
    /// Relative budget above `floor`; below it the budget is absolute, `budget · floor`.
    let budget: Double
    let floor: Double
}

/// The fused kernel against `VideoSourceFetch.fetchRGB` and the color plan in CPU `Double`, on 10-bit
/// sources with codes over the legal range and over the full container.
///
/// Budgets are scene-linear (docs/video.md "Accuracy budgets"): relative above a floor of 0.01 (cd/m² for PQ), absolute below it, both
/// written as one number `e` (relative error, or absolute error divided by the floor). Measured maxima:
/// - S-Log3 and HLG: budget 1e-5, measured 2.2e-6 and 1.8e-6, from Float rounding of the reads, the signal
///   matrix and the curve.
/// - BT.2020 constant luminance: budget 3e-5, measured 9.2e-6. Its inverse forms linear green by subtracting
///   the red and blue contributions from linear luma, which leaves about 1e-7 absolute error: 9e-6 relative
///   to a green just above the floor.
/// - PQ: budget 2e-4, measured 8.0e-5. ST 2084's Float decode is the limit: `c2 − c3·E^(1/m2)` cancels as E
///   approaches white and the 1/m1 power multiplies the residue, so the CPU's own Float PQ on exact Float
///   inputs already reaches 5.9e-5 over E in [0, 1]. Above 10,000 cd/m² (E > 1, outside ST 2084's range) the
///   denominator heads to zero: budget 2e-2, measured 4.7e-3.
@Test func fusedKernelMatchesReference() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    var rng = SeededGenerator(state: 0xE2E)
    let cases = [
        // 10-bit narrow Rec.2020 PQ to display-linear cd/m².
        EndToEnd(name: "PQ", chroma: .yuv420,
                 signal: VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant,
                                                chromaLocation: .topLeft),
                 transfer: .pq, budget: 2e-4, floor: 0.01),
        // S-Log3 is defined on full-range code values, so the source is full range.
        EndToEnd(name: "S-Log3", chroma: .yuv422,
                 signal: VideoSignalDescription(primaries: .bt2020, transfer: .unspecified, matrix: .bt2020NonConstant,
                                                range: .full, chromaLocation: .left),
                 transfer: .log(.sLog3), budget: 1e-5, floor: 0.01),
        EndToEnd(name: "HLG", chroma: .yuv420,
                 signal: VideoSignalDescription(primaries: .bt2020, transfer: .hlg, matrix: .bt2020NonConstant,
                                                chromaLocation: .left),
                 transfer: .hlg, budget: 1e-5, floor: 0.01),
        // BT.2020 constant luminance: the signal stages return R′G′B′, decoded with the BT.2020 inverse OETF.
        EndToEnd(name: "BT.2020 CL", chroma: .yuv420,
                 signal: VideoSignalDescription(primaries: .bt2020, transfer: .bt2020TenBit, matrix: .bt2020Constant,
                                                chromaLocation: .center),
                 transfer: .bt2020TwelveBit, budget: 3e-5, floor: 0.01),
    ]
    for test in cases {
        let plan = try TransformPlan(inputs: 3, stages: (0..<3).map {
            .transfer(channel: $0, function: test.transfer, encoding: false)
        })
        // Legal codes from the engine's own range quantizer: Y′ from black to white, Cb and Cr over ±½.
        let range = try VideoRangeTransform(range: test.signal.range, packing: .native(bits: 10))
        let low = try range.quantize(SIMD3(0, -0.5, -0.5)), high = try range.quantize(SIMD3(1, 0.5, 0.5))
        var worst = 0.0, worstAbovePeak = 0.0
        for (legal, (width, height)) in [(true, (9, 7)), (true, (16, 8)), (false, (9, 7)), (false, (32, 16))] {
            let frame = try biPlanarFrame(
                bits: 10, chroma: test.chroma, width: width, height: height, signal: test.signal, device: device
            ) { plane, _ in
                guard legal else { return UInt16.random(in: 0...1023, using: &rng) }
                return UInt16(Int.random(in: plane == 0 ? low.x...high.x : low.y...high.y, using: &rng))
            }
            let kernel = try FusedVideoKernel(descriptor: frame.descriptor, plan: plan, alpha: .straight)
            let gpu = try runFused(kernel, frame: frame, pipeline: try compile(kernel, device: device), device: device)
            let fetch = try frame.fetch
            for y in 0..<height {
                for x in 0..<width {
                    let expected = try AlphaPolicy.straight.referenceEvaluate(plan, try fetch.fetchRGB(x: x, y: y))
                    let result = gpu[y * width + x]
                    let abovePeak = test.transfer == .pq && simd_reduce_max(SIMD3(expected.x, expected.y, expected.z)) > 10000
                    let error = linearError(result, expected, floor: test.floor)
                    if abovePeak { worstAbovePeak = max(worstAbovePeak, error) } else { worst = max(worst, error) }
                    #expect(error < (abovePeak ? 2e-2 : test.budget), "\(test.name) (\(x), \(y)): \(result) vs \(expected)")
                    #expect(result.w == 1)
                }
            }
        }
        print("Fused kernel maximum scene-linear error", test.name, worst, "above the PQ peak", worstAbovePeak)
    }
}

@Test func packed422FusedKernelMatchesReference() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let signal = VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709, chromaLocation: .center)
    let plan = try TransformPlan(
        inputs: 3, stages: (0..<3).map { .transfer(channel: $0, function: .bt709, encoding: false) })
    var rng = SeededGenerator(state: 0x216)
    let planar = try biPlanarFrame(bits: 10, chroma: .yuv422, width: 17, height: 13, signal: signal, device: device) {
        plane, _ in UInt16.random(in: plane == 0 ? 64...940 : 64...960, using: &rng)
    }
    let frame = try packed422Frame(from: planar, device: device)
    let kernel = try FusedVideoKernel(descriptor: frame.descriptor, plan: plan, alpha: .straight)
    let gpu = try runFused(kernel, frame: frame, pipeline: try compile(kernel, device: device), device: device)
    let rgb = try frame.fetch.fetchRGB()
    var worst = 0.0
    for (i, (result, encoded)) in zip(gpu, rgb).enumerated() {
        let expected = try AlphaPolicy.straight.referenceEvaluate(plan, encoded)
        let error = linearError(result, expected, floor: 0.01)
        worst = max(worst, error)
        #expect(error < 1e-5, "v216 pixel \(i): \(result) vs \(expected)")
        #expect(result.w == 1)
    }
    print("v216 fused kernel maximum scene-linear error", worst)
}

// MARK: - Alpha

/// Emissive pixels (RGB > 0, A = 0) survive both associated policies; straight alpha passes through.
@Test func emissivePixelsSurvive() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let pixels: [SIMD4<Float>] = [
        [0.5, 0.25, 0.125, 0], [2, 1, 0.5, 0], [0.3, 0.2, 0.1, 0.5], [0.04, 0.02, 0.01, 0.125],
        [0.9, 0.6, 0.3, 1], [0, 0, 0, 0], [0.25, 0.5, 0.75, 0.25], [8, 4, 2, 1],
    ]
    let frame = try rgbaFloatFrame(pixels, width: 4, height: 2, device: device)
    // Test matrices and curves, not a color standard: a matrix without offsets, and a nonlinear plan.
    let linear = try TransformPlan(inputs: 3, stages: [
        .matrix(SIMD4(0.6, 0.3, 0.1, 0), SIMD4(0.1, 0.8, 0.1, 0), SIMD4(0.05, 0.15, 0.8, 0)),
    ])
    let nonlinear = try TransformPlan(inputs: 3, stages: [
        .transfer(channel: 0, function: .sRGB, encoding: false),
        .transfer(channel: 1, function: .log(.sLog3), encoding: false),
        .transfer(channel: 2, function: .pq, encoding: true),
        .matrix(SIMD4(0.6, 0.3, 0.1, 0), SIMD4(0.1, 0.8, 0.1, 0), SIMD4(0.05, 0.15, 0.8, 0)),
    ])
    let cases: [(AlphaPolicy, TransformPlan)] = [
        (.straight, nonlinear), (.associatedLinear, linear), (.associatedEmissive(), nonlinear),
        (.associatedEmissive(threshold: 0.125), nonlinear),
    ]
    var worst = 0.0
    for (policy, plan) in cases {
        let kernel = try FusedVideoKernel(descriptor: frame.descriptor, plan: plan, alpha: policy)
        let gpu = try runFused(kernel, frame: frame, pipeline: try compile(kernel, device: device), device: device)
        for (pixel, result) in zip(pixels, gpu) {
            let expected = try policy.referenceEvaluate(plan, SIMD4<Double>(pixel))
            #expect(result.w == pixel.w, "Alpha changed under \(policy)")
            // Linear values relative above 1, absolute below (docs/video.md "Accuracy budgets"). The plan's Float sRGB, S-Log3 and PQ
            // round to a few ulps and unassociating alpha 0.125 scales values up to 32 before them.
            let error = linearError(result, expected, floor: 1)
            worst = max(worst, error)
            #expect(error < 1e-5, "\(policy) \(pixel): \(result) vs \(expected)")
            if pixel.w == 0, simd_reduce_max(SIMD3(pixel.x, pixel.y, pixel.z)) > 0 {
                #expect(simd_reduce_min(SIMD3(result.x, result.y, result.z)) > 0, "Emissive pixel lost under \(policy)")
            }
        }
    }
    print("Fused kernel alpha maximum linear error", worst)
    #expect(throws: ColorError.self) {
        try FusedVideoKernel(descriptor: frame.descriptor, plan: nonlinear, alpha: .associatedLinear)
    }
    let offset = try TransformPlan(inputs: 3, stages: [.matrix(SIMD4(1, 0, 0, 0.1), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0))])
    #expect(throws: ColorError.self) { try FusedVideoKernel(descriptor: frame.descriptor, plan: offset, alpha: .associatedLinear) }
    let wide = try TransformPlan(inputs: 4, stages: [])
    #expect(throws: ColorError.self) { try FusedVideoKernel(descriptor: frame.descriptor, plan: wide, alpha: .straight) }
    let narrow = try TransformPlan(inputs: 3, stages: [.channels([0, 1])])
    #expect(throws: ColorError.self) { try FusedVideoKernel(descriptor: frame.descriptor, plan: narrow, alpha: .straight) }
    #expect(throws: ColorError.self) {
        try FusedVideoKernel(descriptor: frame.descriptor, plan: linear, alpha: .associatedEmissive(threshold: 1))
    }
}

// MARK: - Source and pipeline

/// The source depends only on the plan and the signal stages; per-frame values go through the uniforms.
@Test func sourceDependsOnPlanAndSignalOnly() throws {
    let plan = try TransformPlan(inputs: 3, stages: [.transfer(channel: 0, function: .pq, encoding: false)])
    func descriptor(_ width: Int, _ chroma: VideoChromaSampling, _ location: ChromaLocation?,
                    _ range: VideoSignalRange) throws -> VideoSourceDescriptor {
        try VideoSourceDescriptor(
            pixelFormat: 0, width: width, height: 9, layout: .biPlanarYCbCr, chroma: chroma, packing: .msbPacked(bits: 10),
            signal: VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant, range: range,
                                           chromaLocation: location), hasAlpha: false)
    }
    func source(_ width: Int, _ chroma: VideoChromaSampling, _ location: ChromaLocation?, _ range: VideoSignalRange,
                _ alpha: AlphaPolicy) throws -> FusedVideoKernel {
        try FusedVideoKernel(descriptor: descriptor(width, chroma, location, range), plan: plan, alpha: alpha)
    }
    let base = try source(16, .yuv420, .left, .narrow, .straight)
    for other in [try source(3840, .yuv420, .left, .narrow, .straight), try source(16, .yuv422, .topLeft, .narrow, .straight),
                  try source(16, .yuv444, nil, .narrow, .associatedEmissive(threshold: 0.5))] {
        #expect(other.source == base.source)
    }
    #expect(try source(16, .yuv420, .left, .full, .straight).source != base.source)
    let otherPlan = try TransformPlan(inputs: 3, stages: [.transfer(channel: 0, function: .hlg, encoding: false)])
    let changed = try FusedVideoKernel(descriptor: descriptor(16, .yuv420, .left, .narrow), plan: otherPlan, alpha: .straight)
    #expect(changed.source != base.source)
    let uniforms = try source(16, .yuv422, .topLeft, .narrow, .associatedEmissive(threshold: 0.5)).uniforms
    #expect(uniforms.source.chroma == 1 && uniforms.source.size == SIMD2(16, 9) && uniforms.source.signalStageCount == 1)
    #expect(uniforms.alphaMode == 2 && uniforms.alphaThreshold == 0.5 && uniforms.outputs == 3 && uniforms.stageCount == 0)
}

/// The kernel compiled through `PipelineCache` gives the same bits as compiling its source directly, into
/// either output format.
@Test func cachedKernelMatchesDirectCompile() async throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    var rng = SeededGenerator(state: 0xCAC4E)
    let frame = try biPlanarFrame(
        bits: 10, chroma: .yuv420, width: 13, height: 7,
        signal: VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant, chromaLocation: .topLeft),
        device: device) { _, _ in UInt16.random(in: 64...940, using: &rng) }
    let plan = try TransformPlan(inputs: 3, stages: (0..<3).map { .transfer(channel: $0, function: .pq, encoding: false) })
    let kernel = try FusedVideoKernel(descriptor: frame.descriptor, plan: plan, alpha: .straight)
    let cache = try PipelineCache(device: device)
    let cached = try await cache.pipeline(try kernel.request(device: device))
    let direct = try compile(kernel, device: device)
    let a = try runFused(kernel, frame: frame, pipeline: cached, device: device)
    let b = try runFused(kernel, frame: frame, pipeline: direct, device: device)
    #expect(a.map { $0.x.bitPattern } == b.map { $0.x.bitPattern })
    #expect(zip(a, b).allSatisfy { $0.0 == $0.1 || ($0.0 .x.isNaN && $0.1.x.isNaN) })
    // A half-float output holds the same values rounded to Float16, within one half-precision ulp; Metal
    // saturates values beyond the largest finite half (65,504) to it rather than writing infinity.
    let half = try runFused(kernel, frame: frame, pipeline: cached, device: device, output: .rgba16Float)
    let largest = Float(Float16.greatestFiniteMagnitude)
    for (h, f) in zip(half, a) {
        for lane in 0..<4 {
            if abs(f[lane]) > largest {
                #expect(h[lane] == copysign(largest, f[lane]))
            } else {
                #expect(abs(h[lane] - f[lane]) <= Float(Float16(f[lane]).ulp))
            }
        }
    }
    #expect(a.contains { $0.x > largest || $0.y > largest || $0.z > largest })
}

// MARK: - Fixture

/// Frozen emitted source and output for one descriptor, plan and policy, so any change to the generated
/// code or its numbers shows up here.
@Test func frozenFusedKernelFixture() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    // A 4×2 10-bit narrow Rec.2020 PQ 4:2:0 frame (top-left siting) with fixed codes, decoded to cd/m².
    let luma: [UInt16] = [64, 300, 512, 700, 128, 600, 721, 800]
    let chroma: [UInt16] = [512, 512, 480, 560]
    let frame = try biPlanarFrame(
        bits: 10, chroma: .yuv420, width: 4, height: 2,
        signal: VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant, chromaLocation: .topLeft),
        device: device) { plane, index in plane == 0 ? luma[index] : chroma[index] }
    let plan = try TransformPlan(inputs: 3, stages: (0..<3).map { .transfer(channel: $0, function: .pq, encoding: false) })
    let kernel = try FusedVideoKernel(descriptor: frame.descriptor, plan: plan, alpha: .associatedEmissive())
    let digest = SHA256.hash(data: Data(kernel.source.utf8)).map { String(format: "%02x", $0) }.joined()
    // The shared fetch now includes layout 3 for v216. The existing layout 0 fixture still uses the same path.
    #expect(digest == "ecaf720872d1793dd06aff9a00f20821bacadf019017b8cfaf24450b45c260f6")
    #expect(try FusedVideoKernel(descriptor: frame.descriptor, plan: plan, alpha: .associatedEmissive(), behavior: .v1)
                .source == kernel.source)
    let gpu = try runFused(kernel, frame: frame, pipeline: try compile(kernel, device: device), device: device)
    // cd/m², within the PQ budget of `fusedKernelMatchesReference` (2e-4 relative above 0.01 cd/m²).
    let frozen: [SIMD3<Double>] = [
        [0, 0, 0], [11.227387, 5.6863446, 4.2061906], [222.7393, 80.67147, 52.1115],
        [1628.4421, 628.3263, 423.9838], [0.14648163, 0.14648163, 0.14648163], [395.50635, 242.85551, 198.36195],
        [2029.0138, 783.57733, 529.64325], [4667.8413, 1791.8328, 1214.1016],
    ]
    for (result, expected) in zip(gpu, frozen) {
        #expect(linearError(result, SIMD4(expected, 1), floor: 0.01) < 2e-4, "\(result) vs \(expected)")
        #expect(result.w == 1)
    }
}
