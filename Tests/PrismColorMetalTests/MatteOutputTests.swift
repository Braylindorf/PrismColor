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

/// One frame: its descriptor, the CPU planes and the matching Metal plane texture.
private struct Frame {
    let descriptor: VideoSourceDescriptor
    let planes: [VideoSourcePlane]
    let texture: any MTLTexture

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

/// Runs `kernel` on `frame` into an `rgba32Float` output and reads it back.
private func run(_ kernel: FusedVideoKernel, frame: Frame, device: any MTLDevice) throws -> [SIMD4<Float>] {
    let library = try device.makeLibrary(source: kernel.source, options: VideoUniforms.compileOptions())
    let pipeline = try device.makeComputePipelineState(
        function: try #require(library.makeFunction(name: FusedVideoKernel.functionName)))
    let (width, height) = (frame.descriptor.width, frame.descriptor.height)
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: width, height: height,
                                                     mipmapped: false)
    d.storageMode = .shared
    d.usage = .shaderWrite
    let output = try #require(device.makeTexture(descriptor: d))
    let tables = try MetalTables(kernel.program, device: device)
    var uniforms = kernel.uniforms
    let queue = try #require(device.makeCommandQueue())
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    encoder.setTexture(frame.texture, index: 0)
    encoder.setTexture(frame.texture, index: 1)
    tables.bind(to: encoder)
    encoder.setTexture(output, index: 3)
    withUnsafeBytes(of: &uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 1) }
    encoder.dispatchThreads(.init(width: width, height: height, depth: 1),
                            threadsPerThreadgroup: .init(width: 8, height: 8, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
    var texels = [SIMD4<Float>](repeating: .zero, count: width * height)
    texels.withUnsafeMutableBytes {
        output.getBytes($0.baseAddress!, bytesPerRow: width * 16, from: MTLRegionMake2D(0, 0, width, height),
                        mipmapLevel: 0)
    }
    return texels
}

/// Relative error above `floor`, absolute error divided by `floor` below it (docs/video.md "Accuracy budgets").
private func colorError(_ gpu: SIMD4<Float>, _ expected: SIMD3<Double>, floor: Double) -> Double {
    var worst = 0.0
    for lane in 0..<3 {
        let difference = abs(Double(gpu[lane]) - expected[lane])
        worst = max(worst, abs(expected[lane]) > floor ? difference / abs(expected[lane]) : difference / floor)
    }
    return worst
}

/// A source frame, the plans to run on it and the budgets for each.
private struct Case {
    let name: String
    let frame: Frame
    /// Keyer plus spill suppression, and a qualified grade that exports its matte, with the matte budget of each.
    let plans: [(name: String, plan: TransformPlan, matteBudget: Double)]
    /// The color budget for `colorError` with `floor`.
    let colorBudget: Double
    let floor: Double
}

@Suite struct MatteOutputTests {
    static let modes: [VideoMatteOutput] = [.replace, .multiply, .screen]
    static let policies: [AlphaPolicy] = [.straight, .associatedEmissive(), .associatedEmissive(threshold: 0.125)]

    /// A linear Rec.2020 `RGfA` frame: colors spread between a green screen and random colors, so the mattes
    /// span 0 to 1, with random alpha plus 0, 1, the 0.125 threshold, and alphas outside [0, 1] that the
    /// written-alpha clamp must bring back.
    fileprivate static func rgbaFrame(device: any MTLDevice) throws -> Frame {
        var rng = SeededGenerator(state: 0x3A77E)
        let (width, height) = (16, 12)
        let key = SIMD3<Float>(0.08, 0.55, 0.1)
        let fixedAlpha: [Float] = [0, 1, 0.125, 1.5, -0.25, 0.5]
        var values = [Float]()
        for index in 0..<width * height {
            let other = SIMD3<Float>(Float.random(in: 0...1.5, using: &rng), Float.random(in: 0...1.5, using: &rng),
                                     Float.random(in: 0...1.5, using: &rng))
            let t = Float.random(in: 0...1, using: &rng), scale = Float.random(in: 0.3...1.5, using: &rng)
            let rgb = (key + (other - key) * t) * scale
            let alpha = index < fixedAlpha.count * 4 ? fixedAlpha[index % fixedAlpha.count]
                : Float.random(in: 0...1, using: &rng)
            values += [rgb.x, rgb.y, rgb.z, alpha]
        }
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: fourCC("RGfA"), width: width, height: height, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .normalizedFloat,
            signal: VideoSignalDescription(primaries: .bt2020, transfer: .linear, matrix: .identity, range: .full),
            hasAlpha: true)
        return Frame(descriptor: descriptor,
                     planes: [try VideoSourcePlane(width: width, height: height, components: 4, float32: values)],
                     texture: try texture(values, format: .rgba32Float, width: width, height: height, texelBytes: 16,
                                          device: device))
    }

    /// A `y416` 4:4:4 A Y′CbCr frame, 16-bit narrow-range BT.709: R′G′B′ code values spread between a green
    /// screen and random colors, encoded with the engine's matrix and range quantizer, and random 16-bit alpha
    /// with codes 0 and 65535 included.
    fileprivate static func yCbCrFrame(device: any MTLDevice) throws -> Frame {
        var rng = SeededGenerator(state: 0x4144)
        let (width, height) = (16, 12)
        let key = SIMD3<Double>(0.15, 0.7, 0.2)
        let matrix = try YCbCr(matrix: .bt709)
        let range = try VideoRangeTransform(range: .narrow, packing: .native(bits: 16))
        var codes = [UInt16]()
        for index in 0..<width * height {
            let other = SIMD3<Double>(Double.random(in: 0...1, using: &rng), Double.random(in: 0...1, using: &rng),
                                      Double.random(in: 0...1, using: &rng))
            let t = Double.random(in: 0...1, using: &rng), scale = Double.random(in: 0.4...1.1, using: &rng)
            let signal = try range.quantize(matrix.encode((key + (other - key) * t) * scale))
            let alpha = index % 7 == 0 ? UInt16(0) : index % 7 == 1 ? UInt16.max : UInt16.random(in: 0...UInt16.max, using: &rng)
            codes += [alpha, UInt16(signal.x), UInt16(signal.y), UInt16(signal.z)]
        }
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: fourCC("y416"), width: width, height: height, layout: .interleavedAYCbCr, chroma: .yuv444,
            packing: .native(bits: 16), signal: VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709),
            hasAlpha: true)
        return Frame(descriptor: descriptor,
                     planes: [try VideoSourcePlane(width: width, height: height, components: 4, uInt16: codes)],
                     texture: try texture(codes, format: .rgba16Unorm, width: width, height: height, texelBytes: 8,
                                          device: device))
    }

    /// Matte budgets are the stages' own (docs/looks.md): the keyer's matte within 1e-5, the OKLCh qualifier's
    /// within 5e-5 and the HSL qualifier's within 1e-5. The combine and its clamps are 1-Lipschitz in the matte
    /// (|∂f/∂m| ≤ 1 for alpha in [0, 1]) and add one `Float` rounding. Measured written-alpha error: keyer 5.9e-7
    /// (RGfA) and 5.4e-7 (y416), OKLCh qualifier 7.2e-6, HSL qualifier 3.7e-6.
    ///
    /// Color budgets: linear light relative above 0.1 and absolute below it, 3e-5 (the OKLCh qualified grade's
    /// budget, which covers spill suppression's 3e-6); code values absolute 1e-5 (floor 1), the stages' 0.002
    /// of a 10-bit code (2e-6) plus the `Float` reads and signal matrix of the 16-bit source. Measured
    /// emissive color error: keyer and spill 2.0e-7 (RGfA) and 3.3e-7 (y416), OKLCh qualified grade 2.8e-6,
    /// HSL qualified grade 2.3e-6.
    fileprivate static func cases(device: any MTLDevice) throws -> [Case] {
        let linearKey = SIMD3<Double>(0.08, 0.55, 0.1)
        let linearKeyPlan = try TransformPlan(inputs: 3, stages: [
            .chromaKey(try ChromaKey(key: linearKey, clipBlack: 0.2, clipWhite: 0.8)),
            .spillSuppress(try SpillSuppression(key: linearKey, luminanceWeights: SIMD3(0.2627, 0.6780, 0.0593))),
        ])
        let primary = try PrimaryGrade(exposureStops: 0.4, saturation: 0.7)
        let oklch = try Qualifier(space: .oklch(.rec2020), hue: Qualifier.Window(center: 145, width: 40, softness: 40),
                                  saturation: Qualifier.Window(center: 0.15, width: 0.2, softness: 0.15))
        let oklchPlan = try TransformPlan(inputs: 3, stages: [
            .qualifiedGrade(try QualifiedGrade(qualifier: oklch, stages: [.primaryGrade(primary)], exportsMatte: true)),
        ])

        let codeKey = SIMD3<Double>(0.15, 0.7, 0.2)
        let codeKeyPlan = try TransformPlan(inputs: 3, stages: [
            .chromaKey(try ChromaKey(key: codeKey)),
            .spillSuppress(try SpillSuppression(key: codeKey, luminanceWeights: SIMD3(0.2126, 0.7152, 0.0722))),
        ])
        let hsl = try Qualifier(space: .hsl, hue: Qualifier.Window(center: 120, width: 40, softness: 40),
                                saturation: Qualifier.Window(center: 0.6, width: 0.5, softness: 0.3))
        let hslPlan = try TransformPlan(inputs: 3, stages: [
            .qualifiedGrade(try QualifiedGrade(qualifier: hsl, stages: [.primaryGrade(primary)], exportsMatte: true)),
        ])
        return [
            Case(name: "RGfA", frame: try rgbaFrame(device: device),
                 plans: [("chroma key", linearKeyPlan, 1e-5), ("OKLCh qualifier", oklchPlan, 5e-5)],
                 colorBudget: 3e-5, floor: 0.1),
            Case(name: "y416", frame: try yCbCrFrame(device: device),
                 plans: [("chroma key", codeKeyPlan, 1e-5), ("HSL qualifier", hslPlan, 1e-5)],
                 colorBudget: 1e-5, floor: 1),
        ]
    }

    /// Every mode's alpha against the CPU reference, under straight and associated-emissive alpha, on both
    /// sources and both plans. Straight color is the `.sourceAlpha` kernel's to the bit; emissive color is the
    /// plan's result on unassociated color reassociated by the written alpha, or as light where the source
    /// alpha is at or below the threshold.
    @Test func everyModeMatchesReference() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        for test in try Self.cases(device: device) {
            let fetch = try test.frame.fetch
            let width = test.frame.descriptor.width
            for (planName, plan, matteBudget) in test.plans {
                var worstAlpha = 0.0, worstColor = 0.0
                var partial = 0
                for policy in Self.policies {
                    let base = try FusedVideoKernel(descriptor: test.frame.descriptor, plan: plan, alpha: policy)
                    let baseOutput = try run(base, frame: test.frame, device: device)
                    for mode in Self.modes {
                        let kernel = try FusedVideoKernel(descriptor: test.frame.descriptor, plan: plan, alpha: policy,
                                                          matte: mode)
                        #expect(withUnsafeBytes(of: kernel.uniforms, Array.init) == withUnsafeBytes(of: base.uniforms, Array.init))
                        let output = try run(kernel, frame: test.frame, device: device)
                        for (index, (result, original)) in zip(output, baseOutput).enumerated() {
                            let sample = try fetch.fetchRGB(x: index % width, y: index / width)
                            let expected = try mode.referenceEvaluate(plan, alpha: policy, sample)
                            let label = "\(test.name) \(planName) \(policy) \(mode) texel \(index)"
                            let alphaError = abs(Double(result.w) - expected.w)
                            worstAlpha = max(worstAlpha, alphaError)
                            #expect(alphaError <= matteBudget, "\(label) alpha: \(result.w) vs \(expected.w)")
                            #expect((0...1).contains(result.w), "\(label) alpha outside [0, 1]")
                            let matte = try plan.referenceEvaluate(SIMD4(sample.x, sample.y, sample.z, 0)).w
                            if matte > 0.01, matte < 0.99 { partial += 1 }

                            // The kernel's `.sourceAlpha` output passes source alpha through exactly.
                            #expect(original.w == Float(sample.w))
                            if policy == .straight {
                                #expect(result.x.bitPattern == original.x.bitPattern
                                        && result.y.bitPattern == original.y.bitPattern
                                        && result.z.bitPattern == original.z.bitPattern,
                                        "\(label) color changed: \(result) vs \(original)")
                                continue
                            }
                            // Color against the reference's unassociated result times the GPU's own written
                            // alpha, which keeps the matte error (checked above) out of the color budget.
                            guard case .associatedEmissive(let threshold) = policy else { continue }
                            var color = SIMD3(sample.x, sample.y, sample.z)
                            let unassociated = Float(sample.w) > threshold
                            if unassociated { color /= sample.w }
                            let planned = try plan.referenceEvaluate(SIMD4(color, 0))
                            let reassociated = SIMD3(planned.x, planned.y, planned.z) * (unassociated ? Double(result.w) : 1)
                            let error = colorError(result, reassociated, floor: test.floor)
                            worstColor = max(worstColor, error)
                            #expect(error <= test.colorBudget, "\(label) color: \(result) vs \(reassociated)")
                            // And against the full reference, within the color budget plus the matte error
                            // carried by the reassociation.
                            let full = SIMD3(expected.x, expected.y, expected.z)
                            for lane in 0..<3 {
                                let slack = abs(planned[lane]) * (unassociated ? matteBudget : 0)
                                    + test.colorBudget * max(abs(full[lane]), test.floor)
                                #expect(abs(Double(result[lane]) - full[lane]) <= slack, "\(label) lane \(lane)")
                            }
                        }
                    }
                }
                // Enough texels on the soft edge that the matte budget is exercised, not only 0 and 1.
                #expect(partial > 50, "\(test.name) \(planName): \(partial) partial mattes")
                print("Matte output maximum error", test.name, planName, "alpha", worstAlpha, "emissive color", worstColor,
                      "partial mattes", partial)
            }
        }
    }

    /// The combine rules on chosen values, through the CPU reference: replace writes m, multiply a·m, screen
    /// a + m − a·m, with the matte and the result clamped to [0, 1] and NaN sent to 0.
    @Test func combineRules() {
        for (a, m) in [(0.25, 0.5), (1.0, 0.0), (0.0, 1.0), (0.6, 0.3)] {
            #expect(VideoMatteOutput.sourceAlpha.combine(sourceAlpha: a, matte: m) == a)
            #expect(VideoMatteOutput.replace.combine(sourceAlpha: a, matte: m) == m)
            #expect(VideoMatteOutput.multiply.combine(sourceAlpha: a, matte: m) == a * m)
            #expect(VideoMatteOutput.screen.combine(sourceAlpha: a, matte: m) == a + m - a * m)
        }
        #expect(VideoMatteOutput.replace.combine(sourceAlpha: 0.5, matte: 1.5) == 1)
        #expect(VideoMatteOutput.replace.combine(sourceAlpha: 0.5, matte: -0.5) == 0)
        #expect(VideoMatteOutput.replace.combine(sourceAlpha: 0.5, matte: .nan) == 0)
        #expect(VideoMatteOutput.multiply.combine(sourceAlpha: 1.5, matte: 1) == 1)
        #expect(VideoMatteOutput.multiply.combine(sourceAlpha: -0.25, matte: 1) == 0)
        #expect(VideoMatteOutput.screen.combine(sourceAlpha: 1.5, matte: 0.5) == 1)
        #expect(VideoMatteOutput.screen.combine(sourceAlpha: .nan, matte: 0.5) == 0)
        #expect(VideoMatteOutput.sourceAlpha.combine(sourceAlpha: 1.5, matte: 0.5) == 1.5)
    }

    /// Stages after the matte stage that keep lane 3 carry the matte to the output unchanged: a matrix with an
    /// offset, a curve on a color channel, a negative clamp and a second analytic stage after the keyer.
    @Test func stagesAfterTheMatteStageCarryIt() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let frame = try Self.rgbaFrame(device: device)
        let key = SIMD3<Double>(0.08, 0.55, 0.1)
        let keyer = TransformStage.chromaKey(try ChromaKey(key: key, clipBlack: 0.2, clipWhite: 0.8, edge: .linear))
        // A test matrix, not a color standard.
        let plan = try TransformPlan(inputs: 3, stages: [
            keyer,
            .matrix(SIMD4(0.9, 0.05, 0.05, 0.01), SIMD4(0.05, 0.9, 0.05, 0), SIMD4(0.05, 0.05, 0.9, -0.01)),
            .transfer(channel: 1, function: .sRGB, encoding: true),
            .clampNegative,
            .primaryGrade(try PrimaryGrade(saturation: 0.8)),
        ])
        let keyOnly = try TransformPlan(inputs: 3, stages: [keyer])
        let fetch = try frame.fetch
        for mode in Self.modes {
            let kernel = try FusedVideoKernel(descriptor: frame.descriptor, plan: plan, alpha: .straight, matte: mode)
            let keyKernel = try FusedVideoKernel(descriptor: frame.descriptor, plan: keyOnly, alpha: .straight, matte: mode)
            let output = try run(kernel, frame: frame, device: device)
            let keyOutput = try run(keyKernel, frame: frame, device: device)
            for (index, (result, keyResult)) in zip(output, keyOutput).enumerated() {
                let sample = try fetch.fetchRGB(x: index % frame.descriptor.width, y: index / frame.descriptor.width)
                let expected = try mode.referenceEvaluate(plan, alpha: .straight, sample)
                #expect(expected.w == (try mode.referenceEvaluate(keyOnly, alpha: .straight, sample)).w)
                #expect(abs(Double(result.w) - expected.w) <= 1e-5, "\(mode) texel \(index): \(result.w) vs \(expected.w)")
                #expect(result.w == keyResult.w, "\(mode) texel \(index): the stages after the keyer changed the matte")
            }
        }
    }

    /// Plans that write no matte, and associated-linear alpha (which admits no matte stage), throw for every
    /// non-default mode, in the kernel and the reference alike; `.sourceAlpha` accepts any plan.
    @Test func invalidCombinationsThrow() throws {
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: fourCC("RGfA"), width: 4, height: 4, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .normalizedFloat,
            signal: VideoSignalDescription(primaries: .bt2020, transfer: .linear, matrix: .identity, range: .full),
            hasAlpha: true)
        let key = SIMD3<Double>(0.08, 0.55, 0.1)
        let qualifier = try Qualifier(space: .hsl, hue: Qualifier.Window(center: 120, width: 40))
        let primary = try PrimaryGrade(saturation: 0.7)
        let noMatte: [TransformPlan] = [
            try TransformPlan(inputs: 3, stages: []),
            try TransformPlan(inputs: 3, stages: [.transfer(channel: 0, function: .pq, encoding: false)]),
            try TransformPlan(inputs: 3, stages: [
                .spillSuppress(try SpillSuppression(key: key, luminanceWeights: SIMD3(0.2627, 0.6780, 0.0593))),
            ]),
            try TransformPlan(inputs: 3, stages: [
                .qualifiedGrade(try QualifiedGrade(qualifier: qualifier, stages: [.primaryGrade(primary)])),
            ]),
        ]
        let keyed = try TransformPlan(inputs: 3, stages: [.chromaKey(try ChromaKey(key: key))])
        let linear = try TransformPlan(inputs: 3, stages: [
            .matrix(SIMD4(0.6, 0.3, 0.1, 0), SIMD4(0.1, 0.8, 0.1, 0), SIMD4(0.05, 0.15, 0.8, 0)),
        ])
        let sample = SIMD4<Double>(0.2, 0.5, 0.1, 0.5)
        for mode in Self.modes {
            for plan in noMatte {
                for policy in Self.policies {
                    #expect(throws: ColorError.self) {
                        try FusedVideoKernel(descriptor: descriptor, plan: plan, alpha: policy, matte: mode)
                    }
                    #expect(throws: ColorError.self) { try mode.referenceEvaluate(plan, alpha: policy, sample) }
                    _ = try FusedVideoKernel(descriptor: descriptor, plan: plan, alpha: policy)
                }
                #expect(throws: ColorError.self) { try mode.validate(plan) }
                try VideoMatteOutput.sourceAlpha.validate(plan)
            }
            for plan in [keyed, linear] {
                #expect(throws: ColorError.self) {
                    try FusedVideoKernel(descriptor: descriptor, plan: plan, alpha: .associatedLinear, matte: mode)
                }
                #expect(throws: ColorError.self) { try mode.referenceEvaluate(plan, alpha: .associatedLinear, sample) }
            }
            try mode.validate(keyed)
            // `.channels` after the matte stage rebuilds lane 3; before it, the matte stage overwrites lane 3.
            let reordered = try TransformPlan(inputs: 3, stages: [.chromaKey(try ChromaKey(key: key)), .channels([2, 1, 0])])
            #expect(throws: ColorError.self) {
                try FusedVideoKernel(descriptor: descriptor, plan: reordered, alpha: .straight, matte: mode)
            }
            #expect(throws: ColorError.self) { try mode.referenceEvaluate(reordered, alpha: .straight, sample) }
            _ = try FusedVideoKernel(descriptor: descriptor, plan: reordered, alpha: .straight)
            try mode.validate(try TransformPlan(inputs: 3, stages: [.channels([2, 1, 0]), .chromaKey(try ChromaKey(key: key))]))
        }
    }

    /// The mode is part of the source; key values are not, so edits share a pipeline. `.sourceAlpha` emits the
    /// default kernel's source.
    @Test func sourceDependsOnMode() throws {
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: fourCC("RGfA"), width: 4, height: 4, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .normalizedFloat,
            signal: VideoSignalDescription(primaries: .bt2020, transfer: .linear, matrix: .identity, range: .full),
            hasAlpha: true)
        func plan(_ key: SIMD3<Double>) throws -> TransformPlan {
            try TransformPlan(inputs: 3, stages: [.chromaKey(try ChromaKey(key: key))])
        }
        let green = try plan(SIMD3(0.1, 0.8, 0.1)), blue = try plan(SIMD3(0.1, 0.2, 0.9))
        let sources = try ([.sourceAlpha] + Self.modes).map {
            try FusedVideoKernel(descriptor: descriptor, plan: green, alpha: .straight, matte: $0).source
        }
        #expect(Set(sources).count == 4)
        #expect(sources[0] == (try FusedVideoKernel(descriptor: descriptor, plan: green, alpha: .straight).source))
        for mode in Self.modes {
            #expect(try FusedVideoKernel(descriptor: descriptor, plan: green, alpha: .straight, matte: mode).source
                        == (try FusedVideoKernel(descriptor: descriptor, plan: blue, alpha: .associatedEmissive(),
                                                 matte: mode).source))
        }
    }
}
