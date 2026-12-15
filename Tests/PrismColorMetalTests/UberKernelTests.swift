import Darwin
import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite(.serialized)
struct UberKernelTests {
    @Test func originalFunctionReferences() throws {
        let supports = UberKernel.supports(_:plan:alpha:matte:)
        let encode = UberKernel.encode(source:plan:alpha:matte:)
        let inferred = UberKernel.encode
        let source = try rgbaSource(width: 1)
        let plan = try TransformPlan(inputs: 3, stages: [.sampled(channel: 1, samples: [0, 1])])
        #expect(supports(source, plan, .straight, .sourceAlpha))
        #expect(VideoMath.v2.supportsUber(source, plan: plan))
        for method in [encode, inferred] {
            let encoded = try method(source, plan, .straight, .sourceAlpha)
            #expect(encoded.uniforms.stages[0].row0.x == 0)
        }
        let corrected = try VideoMath.v2.encodeUber(source: source, plan: plan)
        #expect(corrected.uniforms.stages[0].row0.x == 1)
        var emitter = VideoMath.v2.metalStageEmitter()
        let statements = try emitter.emit(plan.stages[0])
        #expect(statements.contains("isnan"))
        #expect(try VideoMath.v2.metalProgram(plan).statements == statements)
    }

    @Test func uniformIDsAndLimits() throws {
        let rgba = try rgbaSource(width: 1)
        let cl = try ycbcrSource(width: 1, height: 1, chroma: .yuv444, matrix: .bt2020Constant)
        let plan = try TransformPlan(inputs: 3, stages: [
            .transfer(channel: 2, function: .gamma(2), encoding: true),
            .hlgDisplay(peak: 1000, gamma: 1.25, inverse: false),
            .clampNegative, .clampUnit(channel: 2), .channels([2, 1, 0, 2]),
            .sampled(channel: 3, samples: [0, 0.5, 1]), .sampled(channel: 0, samples: [0.25, 0.75])
        ])
        let encoded = try UberKernel.encode(source: cl, plan: plan, alpha: .associatedEmissive(threshold: 0.125))
        let u = encoded.uniforms
        #expect(u.source.signalStageCount == 2 && u.stageCount == 9 && u.outputs == 4)
        #expect(u.alphaMode == 2 && u.alphaThreshold == 0.125)
        #expect((0..<Int(u.stageCount)).map { u.stages[$0].kind } == [1, 3, 2, 4, 5, 6, 7, 8, 8])
        #expect(u.stages[1].flags == 1)
        #expect(u.stages[2].channel == 2 && u.stages[2].function == 1 && u.stages[2].flags == 1)
        #expect(u.stages[2].row0.x == 0.5)
        #expect(u.stages[3].row0 == SIMD4(1000, 0.25, 0, 0))
        #expect(u.stages[5].channel == 2)
        #expect(u.stages[6].channel == 134 && u.stages[6].flags == 4)
        #expect(u.stages[7].channel == 3 && u.stages[7].function == 0 && u.stages[7].flags == 3)
        #expect(u.stages[8].channel == 0 && u.stages[8].function == 3 && u.stages[8].flags == 2)
        #expect(u.stages[9] == VideoUniformStage())
        #expect(encoded.coefficients == [0, 0.5, 1, 0.25, 0.75])

        for (id, function) in try transferCases() {
            let transform = try TransformPlan(inputs: 3, stages: [.transfer(channel: 0, function: function, encoding: false)])
            let stage = try UberKernel.encode(source: rgba, plan: transform).uniforms.stages[0]
            let flags: UInt32
            if case .parametric(let curve) = function {
                flags = [4, 8, 8, 0, 0][curve.type]
            } else {
                flags = 0
            }
            #expect(stage.kind == 2 && stage.function == id && stage.flags == flags, "\(function)")
        }

        let atLimit = try TransformPlan(inputs: 3, stages: Array(repeating: .clampNegative, count: VideoUniforms.maximumStages))
        let beyond = try TransformPlan(inputs: 3, stages: atLimit.stages + [.clampNegative])
        #expect(UberKernel.supports(atLimit) && UberKernel.supports(rgba, plan: atLimit))
        #expect(!UberKernel.supports(cl, plan: atLimit) && !UberKernel.supports(beyond))
        #expect(throws: ColorError.self) { try UberKernel.encode(source: cl, plan: atLimit) }
        #expect(throws: ColorError.self) { try UberKernel.encode(source: rgba, plan: beyond) }

        // TransformPlan bounds each curve to 65,536 samples. Check the last offset at both limits.
        let knots = [Float](repeating: 0.5, count: 65_536)
        let sampledLimit = try TransformPlan(inputs: 3, stages: Array(
            repeating: .sampled(channel: 0, samples: knots), count: VideoUniforms.maximumStages))
        let sampled = try UberKernel.encode(source: rgba, plan: sampledLimit)
        let last = sampled.uniforms.stages[VideoUniforms.maximumStages - 1]
        #expect(sampled.coefficients.count == knots.count * VideoUniforms.maximumStages)
        #expect(Int(last.function + last.flags) == sampled.coefficients.count)

        let lut = try LookupTable(grid: [2, 2, 2], outputs: 3, data: Data(count: 48))
        let unsupported: [[TransformStage]] = [
            [.xyzToLab], [.labToXYZ], [.lookup(lut)], [.preciseLookup(lut)],
            [.inverseCurve(channel: 0, curve: .identity)],
            [.channels([0, 0, 1, 1]), .zeroInk(channels: 3)], [.channels([0, 1, 2, 0, 0]), .channels([0, 1, 2])],
            [.transfer(channel: 0, function: .gamma(.infinity), encoding: false)],
            [.hlgDisplay(peak: Double.greatestFiniteMagnitude, gamma: 1, inverse: false)]
        ]
        for stages in unsupported {
            let transform = try TransformPlan(inputs: 3, stages: stages)
            #expect(!UberKernel.supports(transform))
            #expect(throws: ColorError.self) { try UberKernel.encode(source: rgba, plan: transform) }
        }
        let offset = try TransformPlan(inputs: 3, stages: [.matrix([1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0])])
        #expect(!UberKernel.supports(rgba, plan: plan, alpha: .associatedLinear))
        #expect(!UberKernel.supports(rgba, plan: offset, alpha: .associatedLinear))
        #expect(!UberKernel.supports(rgba, plan: plan, alpha: .associatedEmissive(threshold: .nan)))
        #expect(throws: ColorError.self) { try UberKernel.encode(source: rgba, plan: offset, alpha: .associatedLinear) }
    }

    @Test func everyTransferAndNoPlanCompiles() async throws {
        let gpu = try await GPU()
        async let first = UberKernel.load(device: gpu.device)
        async let second = UberKernel.load(device: gpu.device)
        _ = try await (first, second)
        #expect(UberKernel.compileCount(device: gpu.device) == 1)

        var encodedCodeError = 0.0
        var fixed = Agreement()
        var runtime = Agreement()
        var decode = Agreement()
        let functions = try transferCases()
        for (id, function) in functions {
            for encoding in [false, true] {
                let values = transferInputs(function, encoding: encoding)
                let samples = values.indices.map { i in
                    SIMD4(values[i], values[(i + 47) % values.count], values[(i + 173) % values.count], Float(i % 9) / 8)
                }
                let source = try rgbaSource(width: samples.count)
                let plan = try TransformPlan(inputs: 3, stages: (0..<3).map {
                    .transfer(channel: $0, function: function, encoding: encoding)
                })
                let texture = try gpu.texture(.rgba32Float, width: samples.count, height: 1, data: samples)
                let comparison = try gpu.compare(source: source, plan: plan, plane0: texture)
                let errors = try Agreement(comparison)
                if id >= 3 {
                    fixed.formMaximum(errors)
                    // Direction-selected precise expressions match exactly on this fixture. The budget
                    // leaves one Float ULP for specialization, where compilers can fold a constant.
                    #expect(errors.ulps <= 1, "\(function), encoding \(encoding)")
                } else {
                    runtime.formMaximum(errors)
                    // Runtime pow and piecewise arithmetic use the same rounded constants as the
                    // fused expressions. The floor of 1 uses absolute error around black.
                    #expect(errors.relative <= 5e-7 && errors.belowFloor <= 5e-7, "\(function), encoding \(encoding)")
                }
                if encoding {
                    // Full-range code excursions, sampled on a 10-bit grid (12-bit for BT.2020 Table 4).
                    let codes: Double = function == .bt2020TwelveBit ? 4095 : 1023
                    encodedCodeError = max(encodedCodeError, errors.absolute * codes)
                } else {
                    decode.formMaximum(errors)
                }
            }
        }
        #expect(encodedCodeError <= 0.002)
        #expect(decode.relative <= 5e-7 && decode.belowFloor <= 5e-7)
        print("Uber transfer agreement: fixed \(fixed.differences) differing comparisons max per plan, \(fixed.ulps) ULP; "
            + "runtime \(runtime.ulps) ULP; encoded \(encodedCodeError) code values; "
            + "decoded relative \(decode.relative) at |reference| ≥ 1, absolute \(decode.belowFloor) below")

        let source = try rgbaSource(width: 1)
        let input = try gpu.texture(.rgba32Float, width: 1, height: 1, data: [SIMD4<Float>(0.125, 0.25, 0.5, 1)])
        let output = try gpu.texture(.rgba32Float, width: 1, height: 1, usage: .shaderWrite)
        var changes = 0
        for sweep in 0..<6 {
            for (_, function) in functions {
                for encoding in [false, true] {
                    let plan = try TransformPlan(inputs: 3, stages: [
                        .transfer(channel: sweep % 3, function: function, encoding: encoding),
                        .matrix([1, 0, 0, Float(sweep) / 32], [0, 1, 0, 0], [0, 0, 1, 0])
                    ])
                    let bindings = try gpu.uber.makeBindings(UberKernel.encode(source: source, plan: plan))
                    _ = try gpu.run { try gpu.uber.dispatch(bindings, plane0: input, output: output, to: $0) }
                    changes += 1
                }
            }
        }
        #expect(changes >= 300)
        #expect(UberKernel.compileCount(device: gpu.device) == 1)
        print("Uber pipeline creations: 1 after \(changes) uniform changes")
    }

    @Test func packedRGBVersions() async throws {
        let gpu = try await GPU()
        let plan = try TransformPlan(inputs: 3, stages: [])
        for bits in [10, 12] {
            let maxCode = (1 << bits) - 1
            let peak = UInt16(maxCode << (16 - bits))
            let pixels: [SIMD4<UInt16>] = [
                [0, 0, 0, 32768], [32768, 32768, 32768, 32768], [peak, peak, peak, 32768],
                [peak, 0, 0, 32768], [0, peak, 0, 32768], [0, 0, peak, 32768]
            ]
            let source = try VideoSourceDescriptor(
                pixelFormat: 0, width: pixels.count, height: 1, layout: .interleavedRGBA, chroma: .yuv444,
                packing: .msbPacked(bits: bits),
                signal: .init(primaries: .bt709, transfer: .linear, matrix: .identity, range: .full), hasAlpha: true)
            let texture = try gpu.texture(.rgba16Unorm, width: pixels.count, height: 1, data: pixels)
            let words = pixels.flatMap { [$0.x, $0.y, $0.z, $0.w] }
            let plane = try VideoSourcePlane(width: pixels.count, height: 1, components: 4, uInt16: words)
            for version in [VideoMath.v1, .v2] {
                let fetch = try version.sourceFetch(descriptor: source, planes: [plane])
                #expect(fetch.math == version)
                let frame = try fetch.fetchRGB()
                let actual = try gpu.compareFused(source: source, plan: plan, plane0: texture, math: version)
                for (i, pixel) in pixels.enumerated() {
                    let offset = version == .v1 ? 32768.0 / Double(peak) : 0
                    let expected = SIMD4(Double(pixel.x) / Double(peak), Double(pixel.y) / Double(peak) - offset,
                                         Double(pixel.z) / Double(peak) - offset, Double(pixel.w) / 65535)
                    #expect(try fetch.fetchRGB(x: i, y: 0) == frame[i])
                    // UNORM read and Float matrix rounding, under 0.005 of a 12-bit code.
                    for result in [frame[i], SIMD4<Double>(actual.fused[i]), SIMD4<Double>(actual.uber[i])] {
                        #expect(abs(result - expected).max() < 1e-6)
                    }
                }
            }
        }
    }

    @Test func darkHSLMatteVersions() async throws {
        let gpu = try await GPU()
        let pixels: [SIMD4<Float>] = [[1, 0, 0, 1], [1e-4, 0, 0, 1], [1e-6, 0, 0, 1], [1e-8, 0, 0, 1]]
        let texture = try gpu.texture(.rgba32Float, width: pixels.count, height: 1, data: pixels)
        let source = try rgbaSource(width: pixels.count)
        for version in [VideoMath.v1, .v2] {
            let q = try version.qualifier(space: .hsl, saturation: .init(center: 1, width: 0.02))
            #expect(q.math == version)
            let grade = try QualifiedGrade(qualifier: q, stages: [], exportsMatte: true)
            let plan = try TransformPlan(inputs: 3, stages: [.qualifiedGrade(grade)])
            let actual = try gpu.compareFused(source: source, plan: plan, matte: .replace, plane0: texture, math: version)
            for (i, pixel) in pixels.enumerated() {
                let expected: Float = version == .v1 && i >= 2 ? 0 : 1
                #expect(q.matte([Double(pixel.x), 0, 0]) == 1)
                #expect(q.matteFloat([pixel.x, 0, 0]) == expected)
                #expect(actual.fused[i].w == expected && actual.uber[i].w == expected)
            }
        }
        let forward = VideoMath.v2.gradingConversion(.hsl)
        let inverse = VideoMath.v2.gradingConversion(.hsl, inverse: true)
        for x: Float in [0, 1e-8, 1e-6, 1, 1.5] {
            let red: SIMD3<Float> = [x, 0, 0]
            #expect(inverse.evaluateFloat(forward.evaluateFloat(red)) == red)
        }
        let dark: SIMD3<Double> = [0x1p-60, 0, 0]
        #expect(forward.evaluate(dark).y == 1)
        #expect(inverse.evaluate(forward.evaluate(dark)) == dark)
    }

    @Test func narrowCLFRangeVersions() async throws {
        let gpu = try await GPU()
        let lo = Float(bitPattern: 1048465859), hi = Float(bitPattern: 1048465862)
        let samples = [lo.nextDown, lo, lo.nextUp, hi.nextDown, hi, hi.nextUp]
        let pixels = samples.map { SIMD4<Float>($0, $0, $0, 0.25) }
        let texture = try gpu.texture(.rgba32Float, width: pixels.count, height: 1, data: pixels)
        let source = try rgbaSource(width: pixels.count)
        for common in [true, false] {
            let table = try FloatLookupTable(shaper: .init(samples: [.zero, .one],
                domainMin: common ? .init(repeating: lo) : [lo, 0, 0],
                domainMax: common ? .init(repeating: hi) : [hi, 1, 1]))
            let data = try CLFProcessList(lookupTable: table, id: "narrow").encodedData()
            let model = try CLFProcessList(data: data)
            let legacy = try model.transformPlan()
            #expect(try legacy.referenceEvaluate(SIMD4<Double>(pixels[1])).x == 0.33223918080329895)
            let plan = try VideoMath.v2.transformPlan(for: model)
            let actual = try gpu.compareFused(source: source, plan: plan, plane0: texture, math: .v2)
            for (i, x) in samples.enumerated() {
                let expected = SIMD4(table.apply(SIMD3<Double>(repeating: Double(x))), 0.25)
                let cpu = try plan.referenceEvaluate(SIMD4<Double>(pixels[i]))
                // One Float reciprocal and multiply on [0, 1], within two Float ulps at one.
                for result in [cpu, SIMD4<Double>(actual.fused[i]), SIMD4<Double>(actual.uber[i])] {
                    #expect(abs(result - expected).max() <= 2 * Double(Float.ulpOfOne))
                }
            }
        }
    }

    @Test func sampledCurveNonfiniteLanes() async throws {
        let gpu = try await GPU()
        let pixels: [SIMD4<Float>] = [
            [.nan, 0.5, 1, 0.25], [.infinity, .nan, -.infinity, 0.5], [-0.0, 0.0, .nan, 1]
        ]
        let source = try rgbaSource(width: pixels.count)
        let texture = try gpu.texture(.rgba32Float, width: pixels.count, height: 1, data: pixels)
        let plan = try TransformPlan(inputs: 3, stages: (0..<3).map {
            .sampled(channel: $0, samples: [0.25, 0.75])
        })
        for version in [VideoMath.v1, .v2] {
            let result = try gpu.compareFused(source: source, plan: plan, plane0: texture, math: version)
            for (i, pixel) in pixels.enumerated() {
                let reference = try plan.referenceEvaluate(SIMD4<Double>(pixel))
                for output in [result.fused[i], result.uber[i]] {
                    for lane in 0..<3 {
                        if reference[lane].isNaN {
                            #expect(version == .v1 ? output[lane] == 0.25 : output[lane].isNaN)
                        } else {
                            #expect(output[lane] == Float(reference[lane]))
                        }
                    }
                    #expect(output.w == pixel.w)
                }
            }
        }
    }

    @Test func stagesAlphaAndFrozenOutput() async throws {
        let gpu = try await GPU()
        let samples: [SIMD4<Float>] = [
            [0.5, 0.25, 0.125, 0], [0.25, 0.125, 0.0625, 0.5],
            [0.125, 0.5, 0.25, 0.125], [-0.125, 1.25, 0, 1], [0, 0, 0, 1]
        ]
        let source = try rgbaSource(width: samples.count)
        let texture = try gpu.texture(.rgba32Float, width: samples.count, height: 1, data: samples)

        let linear = try TransformPlan(inputs: 3, stages: [
            .matrix([1, 0.5, 0, 0], [0, 0, 2, 0], [0, 1, 0, 0]), .channels([1, 0, 2, 0])
        ])
        let associated = try gpu.compare(source: source, plan: linear, alpha: .associatedLinear, plane0: texture)
        #expect(try Agreement(associated).differences == 0)
        #expect(associated.uber[0] == SIMD4(0.25, 0.625, 0.25, 0))

        let nonlinear = try TransformPlan(inputs: 3, stages: [
            .channels([2, 0, 1, 0]),
            .transfer(channel: 3, function: .gamma(2), encoding: false),
            .clampNegative, .clampUnit(channel: 2), .channels([3, 2, 0]),
            .sampled(channel: 1, samples: [0, 0.25, 1]), .sampled(channel: 2, samples: [0, 0.5])
        ])
        for alpha in [AlphaPolicy.straight, .associatedEmissive(), .associatedEmissive(threshold: 0.125)] {
            let comparison = try gpu.compare(source: source, plan: nonlinear, alpha: alpha, plane0: texture)
            // The fused kernel folds the constant exponent 2 into a product; the uber kernel's runtime
            // exponent goes through fast `pow`, which measures within 2 ULP on this fixture.
            #expect(try Agreement(comparison).ulps <= 2)
            expectFrozen(comparison.uber[0], SIMD4(0.25, 0.125, 0.0625, 0))
            if alpha == .associatedEmissive(threshold: 0.125) {
                // Above the knee unassociate, square/interpolate, then reassociate.
                expectFrozen(comparison.uber[1], SIMD4(0.125, 0.0625, 0.03125, 0.5))
                expectFrozen(comparison.uber[2], SIMD4(0.015625, 0.25, 0.125, 0.125))
            }
        }
        let adjusted = try TransformPlan(inputs: 3, stages: [.sampled(channel: 0, samples: [0, 0.25])])
        let sampled = try gpu.compare(source: source, plan: adjusted, plane0: texture)
        #expect(try Agreement(sampled).differences == 0)
        #expect(sampled.uber[0] == SIMD4(0.125, 0.25, 0.125, 0))
        #expect(UberKernel.compileCount(device: gpu.device) == 1)

        for inverse in [false, true] {
            let plan = try TransformPlan(inputs: 3, stages: [.constantLuminance(inverse: inverse)])
            let agreement = try Agreement(gpu.compare(source: source, plan: plan, plane0: texture))
            #expect(agreement.ulps <= 1)
            print("Uber BT.2020 CL inverse=\(inverse): \(agreement.ulps) ULP, "
                + "\(agreement.absolute * 4095) full-range 12-bit code values")
            #expect(agreement.absolute * 4095 <= 0.002)
        }

        var hlg = Agreement()
        for peak in [400.0, 1000.0, 2000.0] {
            let systemGamma = try #require(HLGDisplay.systemGamma(peak: peak))
            for gamma in [1, systemGamma, 1.4] {
                for inverse in [false, true] {
                    let plan = try TransformPlan(inputs: 3, stages: [.hlgDisplay(peak: peak, gamma: gamma, inverse: inverse)])
                    let comparison = try gpu.compare(source: source, plan: plan, plane0: texture)
                    hlg.formMaximum(try Agreement(comparison))
                }
            }
        }
        #expect(hlg.relative <= 5e-7 && hlg.belowFloor <= 5e-7)
        print("Uber HLG OOTF: \(hlg.ulps) ULP, relative \(hlg.relative) at |reference| ≥ 1, absolute \(hlg.belowFloor) below")

        let reflect = try TransformPlan(inputs: 3, stages: [
            .parametric(channel: 0, curve: ParametricCurve(type: 4, parameters: [2, 1, 0, 0.25, 0.25, 0, 0]), signedReflection: true)
        ])
        let reflected = try gpu.compare(source: source, plan: reflect, plane0: texture)
        // Runtime-parameter `pow` against the fused kernel's constant exponent, as above: within 2 ULP.
        #expect(try Agreement(reflected).ulps <= 2)
        #expect(reflected.uber[3].x == -0.03125)
    }

    @Test func pqToGammaMatchesInterpreter() async throws {
        let gpu = try await GPU()
        let source = try rgbaSource(width: 4)
        let pixels: [SIMD4<Float>] = [[0, 0, 0, 0], [0.1, 0.2, 0.3, 0.5], [0.9, 0.1, 0, 1], [1, 1, 1, 1]]
        let input = try gpu.texture(.rgba32Float, width: 4, height: 1, data: pixels)
        var stages = try pqToRec709().0.stages
        stages[4] = .transfer(channel: 0, function: .gamma(2.2), encoding: true)
        stages[6] = .transfer(channel: 2, function: .gamma(2.6), encoding: true)
        let plan = try TransformPlan(inputs: 3, stages: stages)
        #expect(try UberKernel.encode(source: source, plan: plan).parameters.pqToGamma == 1)
        // Independent channel decodes commute. Swapping them forces the general interpreter.
        stages.swapAt(0, 1)
        let slow = try TransformPlan(inputs: 3, stages: stages)
        #expect(try UberKernel.encode(source: source, plan: slow).parameters.pqToGamma == 0)
        for version in [VideoMath.v1, .v2] {
            let a = try gpu.compareFused(source: source, plan: plan, plane0: input, math: version)
            let b = try gpu.compareFused(source: source, plan: slow, plane0: input, math: version)
            #expect(a.uber == b.uber)
            #expect(a.uber.map(\.w) == pixels.map(\.w))
        }
        for (index, replacement) in [(0, TransformStage.transfer(channel: 0, function: .pq, encoding: true)),
                                     (1, .transfer(channel: 1, function: .hlg, encoding: false)),
                                     (3, .clampNegative), (4, .transfer(channel: 0, function: .gamma(2), encoding: false)),
                                     (6, .transfer(channel: 1, function: .gamma(2), encoding: true))] {
            var other = plan.stages
            other[index] = replacement
            let changed = try TransformPlan(inputs: 3, stages: other)
            #expect(try UberKernel.encode(source: source, plan: changed).parameters.pqToGamma == 0)
        }
    }

    @Test func subsampledPQAndSignalBeforeAlpha() async throws {
        let gpu = try await GPU()
        let frame = try pqFrame(gpu, width: 17, height: 15)
        let (plan, display) = try pqToRec709()
        #expect(try UberKernel.encode(source: frame.source, plan: plan).parameters.pqToGamma == 1)
        let comparison = try gpu.compare(source: frame.source, plan: plan, plane0: frame.y, plane1: frame.cbcr)
        let errors = comparison.uber.indices.map { i in
            let a = comparison.uber[i], b = comparison.fused[i]
            func lab(_ rgb: SIMD4<Float>) -> Lab {
                let tf = display.tone.transfer
                let rgb = SIMD3(tf.decode(Double(rgb.x)), tf.decode(Double(rgb.y)), tf.decode(Double(rgb.z)))
                return Colorimetry.lab(display.toD50 * rgb)
            }
            return Colorimetry.deltaE2000(lab(a), lab(b))
        }.sorted()
        let maxError = try #require(errors.last)
        let p99 = errors[Int(ceil(Double(errors.count) * 0.99)) - 1]
        // The two paths agree bit for bit on this fixture. The ΔE00 budget allows small differences
        // from specialization of the Float matrix and precise powers on other Metal compilers.
        #expect(p99 <= 0.0001 && maxError <= 0.0001)
        #expect(try Agreement(comparison).relative <= 5e-7)
        print("Uber 4:2:0 PQ to Rec.709 SDR: ΔE00 p99 \(p99), max \(maxError)")

        // Interleaved CL exercises two signal stages before nonlinear emissive alpha.
        let source = try VideoSourceDescriptor(
            pixelFormat: 0, width: 3, height: 1, layout: .interleavedAYCbCr, chroma: .yuv444, packing: .normalizedFloat,
            signal: .init(primaries: .bt2020, transfer: .bt2020TwelveBit, matrix: .bt2020Constant, range: .full), hasAlpha: true)
        let pixels: [SIMD4<Float>] = [[0.5, 0.125, -0.02, 0.03], [0, 0.25, 0, 0], [0.125, 0.25, 0.01, -0.02]]
        let input = try gpu.texture(.rgba32Float, width: 3, height: 1, data: pixels)
        let color = try TransformPlan(inputs: 3, stages: [.transfer(channel: 0, function: .gamma(2), encoding: false)])
        let alpha = AlphaPolicy.associatedEmissive(threshold: 0.125)
        let result = try gpu.compare(source: source, plan: color, alpha: alpha, plane0: input)
        let agreement = try Agreement(result)
        #expect(agreement.relative <= 5e-7 && agreement.belowFloor <= 5e-7)
        expectFrozen(result.uber[1], SIMD4(0.0625, 0.25, 0.25, 0))

        let bindings = try gpu.uber.makeBindings(UberKernel.encode(source: frame.source, plan: plan))
        let output = try gpu.texture(.rgba32Float, width: frame.source.width, height: frame.source.height, usage: .shaderWrite)
        #expect(throws: ColorError.self) {
            try gpu.run { try gpu.uber.dispatch(bindings, plane0: frame.y, output: output, to: $0) }
        }
    }

    // MARK: Analytic stages

    /// Every analytic structure the kernel compiles has a pinned variant ID, encodes with the fused program's
    /// coefficient layout, and keeps its IDs when only values change. Unsupported structures throw before any
    /// GPU work (encoding allocates nothing on the GPU).
    @Test func analyticVariantsAndFusedLayout() throws {
        #expect(UberKernel.analyticVariantCount == 60 && UberKernel.laneFormCount == 27)
        let rgba = try rgbaSource(width: 1)
        func ids(_ stages: [TransformStage]) throws -> [UInt32] {
            let u = try UberKernel.encode(source: rgba, plan: TransformPlan(inputs: 3, stages: stages)).uniforms
            return (0..<Int(u.stageCount)).map { u.stages[$0].kind == 9 ? u.stages[$0].function : 1000 + u.stages[$0].kind }
        }
        let fixtures = try Fixtures()
        // The variant table in docs/video.md.
        #expect(try ids([.gamutCompress(.reference), .gamutCompress(.reference(inverse: true))]) == [0, 1])
        #expect(try ids([.aces2Output(fixtures.acesSDR), .bt2390ToneMap(fixtures.bt2390[0]), .filmicView(.sdr())]) == [2, 3, 4])
        #expect(try ids(fixtures.cdl.map { .cdl($0) }) == [5, 6, 7, 8])
        #expect(try ids([.primaryGrade(fixtures.primary), .primaryGrade(fixtures.codePrimary)]) == [9, 10])
        #expect(try ids([.liftGammaGain(fixtures.lgg), .liftGammaGain(fixtures.wheels)]) == [11, 12])
        #expect(try ids([.toneCurves(fixtures.allCurves)]) == [13, 14, 15, 16, 17])
        #expect(try ids([.chromaKey(fixtures.key), .spillSuppress(fixtures.spill), .broadcastLegalize(fixtures.legal[0])]) == [18, 19, 20])
        // Qualifiers: 21 + axes for OKLCh Rec.709, then OKLCh Rec.2020 and HSL from axes 1 (axes 0 shares ID 21).
        #expect(try ids([.qualifiedGrade(fixtures.qualified[0])]) == [24, 9, 14, 11, 43])
        #expect(try ids([.qualifiedGrade(fixtures.qualified[1])]) == [39, 7, 12, 44])
        #expect(try ids([.qualifiedGrade(fixtures.qualified[2])]) == [35, 13, 17, 43])

        let tone = try UberKernel.encode(source: rgba, plan: TransformPlan(inputs: 3, stages: [.toneCurves(fixtures.allCurves)]))
        // One stage per curve with its point count and the offset of its slice of the fused data.
        let counts = (0..<5).map { tone.uniforms.stages[$0].channel }
        let offsets = (0..<5).map { tone.uniforms.stages[$0].flags }
        #expect(counts == [3, 5, 3, 4, 4] && offsets == [0, 10, 26, 36, 49])
        #expect(tone.parameters.acesOffset == 0)
        let aces = try UberKernel.encode(source: rgba, plan: TransformPlan(inputs: 3, stages: [
            .gamutCompress(.reference), .aces2Output(fixtures.acesSDR)]))
        #expect(aces.parameters.acesOffset == 8 && aces.uniforms.stages[1].flags == 8)

        for (name, stages) in try fixtures.cases + fixtures.valueEdits {
            let plan = try TransformPlan(inputs: 3, stages: stages)
            let encoded = try UberKernel.encode(source: rgba, plan: plan)
            #expect(encoded.coefficients == (try MetalProgram(plan).coefficients), "\(name)")
            #expect(UberKernel.supports(plan) && UberKernel.supports(rgba, plan: plan), "\(name)")
        }
        for ((name, a), (_, b)) in zip(try fixtures.cases, try fixtures.valueEdits) {
            #expect(try ids(a) == ids(b), "\(name)")
        }

        // Float LUTs, CLF Log and Exponent, and hue curves read their sizes, constants and point counts at run time.
        let runtime = try RuntimeFixtures(), resized = try RuntimeFixtures(t: 0.6, resize: true)
        #expect(try ids([.floatLookup(runtime.shaper), .floatLookup(runtime.cubeTrilinear),
                         .floatLookup(runtime.cubeTetrahedral)]) == [45, 46, 47])
        #expect(try ids(runtime.cubeLook.stages + runtime.cubeLookTetrahedral.stages) == [48, 49])
        for (name, plan) in runtime.clf { #expect(try ids(plan.stages) == Array(repeating: 50, count: plan.stages.count), "\(name)") }
        #expect(try ids(runtime.hue.map { .hueCurves($0.1) }) == [51, 52, 52, 51, 52])
        #expect(try ids([.qualifiedGrade(runtime.qualifiedHue)]) == [29, 51, 43])
        for ((name, a), (_, b)) in zip(runtime.cases, resized.cases) {
            #expect(try ids(a) == ids(b), "\(name)")
            for stages in [a, b] {
                let plan = try TransformPlan(inputs: 3, stages: stages)
                #expect(UberKernel.supports(plan) && UberKernel.supports(rgba, plan: plan), "\(name)")
            }
        }
        // A LUT's data is its sizes and domains, then the fused kernel's samples.
        for (name, table) in runtime.lookups + [(".cube", try #require(runtime.cubeLook.stages.first?.floatLookupTable))] {
            let plan = try TransformPlan(inputs: 3, stages: [.floatLookup(table)])
            let encoded = try UberKernel.encode(source: rgba, plan: plan).coefficients
            let tables = (table.shaper == nil ? 0 : 1) + (table.cube == nil ? 0 : 1)
            #expect(Array(encoded.dropFirst(10 * tables)) == (try MetalProgram(plan).coefficients), "\(name)")
            #expect(encoded[0] == Float(table.shaper?.samples.count ?? table.cube?.gridSize ?? 0), "\(name)")
            if table.shaper != nil, let cube = table.cube { #expect(encoded[10] == Float(cube.gridSize), "\(name)") }
        }
        let scaled = try UberKernel.encode(source: rgba, plan: TransformPlan(inputs: 3, stages: [.floatLookup(runtime.shaper)]))
        let expectedDomain: [Float] = [-1.5e38, 0, -0.1, 1.5e38, 1e-31 * 0x1p24, 1.2, 0.5, 0x1p24, 1]
        #expect(Array(scaled.coefficients[1..<10]) == expectedDomain)
        // Hue curves keep the fused layout, with each curve's point count in 6 bits of `channel`.
        for (name, curves) in runtime.hue + resized.hue {
            let plan = try TransformPlan(inputs: 3, stages: [.hueCurves(curves)])
            let encoded = try UberKernel.encode(source: rgba, plan: plan)
            #expect(encoded.coefficients == (try MetalProgram(plan).coefficients), "\(name)")
            let counts = [curves.hueVsHue?.points.count, curves.hueVsSaturation?.points.count, curves.hueVsLuma?.points.count,
                          curves.lumaVsSaturation?.points.count, curves.saturationVsSaturation?.points.count]
            let packed = counts.enumerated().reduce(UInt32(0)) { $0 | UInt32($1.element ?? 0) << (6 * $1.offset) }
            #expect(encoded.uniforms.stages[0].channel == packed, "\(name)")
        }
        #expect(try UberKernel.encode(source: rgba, plan: TransformPlan(inputs: 3, stages: [.hueCurves(runtime.hue[0].1)]))
            .uniforms.stages[0].channel == 3 | 5 << 6 | 2 << 12 | 4 << 18 | 6 << 24)
        // CLF lanes: one form per lane in 8 bits of `channel` and each lane's parameters at a fixed stride. The camera
        // Log has a toe on red and green only, and the monCurve's blue exponent is 1.
        let camera = try UberKernel.encode(source: rgba, plan: runtime.clf[1].1)
        let forms = (0..<3).map { (camera.uniforms.stages[0].channel >> (8 * UInt32($0))) & 255 }
        #expect(forms[0] == forms[1] && forms[1] != forms[2])
        #expect(camera.coefficients.count == 2 * 3 * 10)
        let monCurve = try UberKernel.encode(source: rgba, plan: runtime.clf[0].1)
        let monCurveForms = (0..<3).map { (monCurve.uniforms.stages[1].channel >> (8 * UInt32($0))) & 255 }
        #expect(monCurveForms[0] == monCurveForms[1] && monCurveForms[1] != monCurveForms[2])

        let inverseACES = try ACESOutputTransform.preset(.rec709D65_100nit_in_Rec709D65_BT1886, inverse: true)
        let unsupported: [(String, [TransformStage])] = [
            ("inverse ACES", [.aces2Output(inverseACES)]),
            ("two ACES", [.aces2Output(fixtures.acesSDR), .aces2Output(fixtures.acesSDR)]),
            ("sub-stages beyond 32", Array(repeating: .clampNegative, count: 28) + [.toneCurves(fixtures.allCurves)])
        ]
        for (name, stages) in unsupported {
            let plan = try TransformPlan(inputs: 3, stages: stages)
            #expect(!UberKernel.supports(plan) && !UberKernel.supports(rgba, plan: plan), "\(name)")
            #expect(throws: ColorError.self, "\(name)") { try UberKernel.encode(source: rgba, plan: plan) }
        }
        #expect(runtime.clf[0].1.stages.contains { if case .clfLog = $0 { true } else { false } })
        #expect(runtime.clf[0].1.stages.contains { if case .clfExponent = $0 { true } else { false } })

        // A matte mode needs a stage that writes a matte, as in the fused kernel.
        let keyed = try TransformPlan(inputs: 3, stages: [.chromaKey(fixtures.key)])
        let color = try TransformPlan(inputs: 3, stages: [.cdl(fixtures.cdl[0])])
        #expect(try UberKernel.encode(source: rgba, plan: keyed, matte: .screen).parameters.matteMode == 3)
        #expect(!UberKernel.supports(rgba, plan: color, matte: .replace))
        #expect(throws: ColorError.self) { try UberKernel.encode(source: rgba, plan: color, matte: .multiply) }
    }

    /// The ACES and wide-gamut presets from a 10-bit 4:2:2 S-Log3 frame to each preset display: uber against the
    /// fused kernel and both against the CPU `Double` plan, within the fused kernel's preset budgets.
    @Test func presetsMatchFusedAndCPU() async throws {
        let gpu = try await GPU()
        let frame = try logFrame(gpu, width: 33, height: 17)
        let cpuInput = try VideoSourceFetch(descriptor: frame.source, planes: frame.planes).fetchRGB()
        let sLog3 = try RGBEncoding(
            red: .init(0.76600, 0.27500), green: .init(0.22500, 0.80000), blue: .init(0.08900, -0.08700),
            tone: GrayEncoding(transfer: .log(.sLog3), reference: .scene))
        let fixtures = try Fixtures()
        // The primary grade is built for each preset's grading space: ACEScct codes, or linear Rec.2020.
        func looks(_ primary: PrimaryGrade) throws -> ColorPipeline.Looks {
            ColorPipeline.Looks(cdl: .cdl(fixtures.cdl[2]), grade: .grade(try TransformPlan(inputs: 3, stages: [
                .primaryGrade(primary), .liftGammaGain(fixtures.lgg), .toneCurves(fixtures.masterCurve)])))
        }
        let source = ColorPipeline.Source.video(frame.source, encoding: sLog3)
        for preset in ["aces", "wideGamut"] {
            let looks = try looks(preset == "aces" ? fixtures.codePrimary : fixtures.primary)
            for display in ColorPipeline.PresetDisplay.allCases {
                for graded in [false, true] {
                    let pipeline = preset == "aces"
                        ? try ColorPipeline.aces(source: source, display: display, looks: graded ? looks : .init())
                        : try ColorPipeline.wideGamut(source: source, display: display, looks: graded ? looks : .init())
                    let label = "\(preset) \(display) graded \(graded)"
                    let plan = pipeline.plan
                    #expect(UberKernel.supports(frame.source, plan: plan), "\(label)")
                    let result = try gpu.compareFused(source: frame.source, plan: plan, plane0: frame.y, plane1: frame.cbcr)
                    let agreement = try Agreement(result)
                    #expect(agreement.differences == 0, "\(label): \(agreement.ulps) ULP")
                    let cpu = try cpuInput.map { try AlphaPolicy.straight.referenceEvaluate(plan, $0).xyz }
                    let error = presetError(result.uber.map { SIMD3<Double>($0.xyz) }, cpu, display)
                    #expect(presetWithinBudget(error, display), "\(label): \(error)")
                    print("Uber preset \(label): \(plan.stages.count) plan stages, uber vs fused \(agreement.differences) "
                        + "differing lanes, against CPU \(error)")
                }
            }
        }
    }

    /// Every supported grading and keying structure on an RGBA float frame: uber against the fused kernel and
    /// against the CPU `Double` reference.
    @Test func gradingAndKeyingStagesMatchFused() async throws {
        let gpu = try await GPU()
        let samples = gradingSamples()
        let source = try rgbaSource(width: samples.count)
        let texture = try gpu.texture(.rgba32Float, width: samples.count, height: 1, data: samples)
        let fixtures = try Fixtures()
        for (name, stages) in try fixtures.cases {
            let plan = try TransformPlan(inputs: 3, stages: stages)
            let result = try gpu.compareFused(source: source, plan: plan, plane0: texture)
            let agreement = try Agreement(result)
            #expect(agreement.differences == 0, "\(name): \(agreement.ulps) ULP")
            var cpu = CPUError()
            for (sample, gpuValue) in zip(samples, result.uber) {
                let reference = try plan.referenceEvaluate(SIMD4(SIMD3<Double>(sample.xyz), 0))
                cpu.add(SIMD3<Double>(gpuValue.xyz), reference.xyz)
            }
            print("Uber \(name): uber vs fused \(agreement.differences) differing lanes; against CPU \(cpu)")
        }
        #expect(UberKernel.compileCount(device: gpu.device) == 1)
    }

    /// Chroma key with spill suppression and a qualified grade that exports its matte, under every matte mode and
    /// straight and emissive alpha: uber against the fused kernel and against `VideoMatteOutput.referenceEvaluate`.
    @Test func matteModesMatchFused() async throws {
        let gpu = try await GPU()
        let samples = gradingSamples().enumerated().map { i, s in SIMD4(s.xyz, Float(i % 11) / 10) }
        let source = try rgbaSource(width: samples.count)
        let texture = try gpu.texture(.rgba32Float, width: samples.count, height: 1, data: samples)
        let fixtures = try Fixtures()
        let plans = [
            ("key and spill", try TransformPlan(inputs: 3, stages: [.chromaKey(fixtures.key), .spillSuppress(fixtures.spill)])),
            ("qualified matte", try TransformPlan(inputs: 3, stages: [.qualifiedGrade(fixtures.qualified[1]), .cdl(fixtures.cdl[0])]))
        ]
        for (name, plan) in plans {
            for matte in [VideoMatteOutput.sourceAlpha, .replace, .multiply, .screen] {
                for alpha in [AlphaPolicy.straight, .associatedEmissive(threshold: 0.125)] {
                    let result = try gpu.compareFused(source: source, plan: plan, alpha: alpha, matte: matte, plane0: texture)
                    let agreement = try Agreement(result)
                    #expect(agreement.differences == 0, "\(name) \(matte) \(alpha): \(agreement.ulps) ULP")
                    var alphaError = 0.0
                    var cpu = CPUError()
                    for (sample, value) in zip(samples, result.uber) {
                        let reference = try matte.referenceEvaluate(plan, alpha: alpha, SIMD4<Double>(sample))
                        alphaError = max(alphaError, abs(Double(value.w) - reference.w))
                        cpu.add(SIMD3<Double>(value.xyz), reference.xyz)
                    }
                    // The keyer's and the OKLCh qualifier's matte budgets (MatteOutputTests): 1e-5 and 5e-5.
                    #expect(alphaError <= 5e-5, "\(name) \(matte) \(alpha)")
                    print("Uber matte \(name) \(matte) \(alpha): alpha \(alphaError) from CPU, color \(cpu)")
                }
            }
        }
    }

    /// Changing every analytic stage's values between dispatches uses the one pipeline.
    @Test func analyticValueEditsNeverCompile() async throws {
        let gpu = try await GPU()
        let source = try rgbaSource(width: 4)
        let input = try gpu.texture(.rgba32Float, width: 4, height: 1, data: Array(gradingSamples().prefix(4)))
        let output = try gpu.texture(.rgba32Float, width: 4, height: 1, usage: .shaderWrite)
        var changes = 0
        for step in 0..<8 {
            let t = Double(step) / 8
            let fixtures = try Fixtures(t: t)
            for (_, stages) in try fixtures.cases {
                let bindings = try gpu.uber.makeBindings(UberKernel.encode(source: source, plan: TransformPlan(inputs: 3, stages: stages)))
                _ = try gpu.run { try gpu.uber.dispatch(bindings, plane0: input, output: output, to: $0) }
                changes += 1
            }
        }
        #expect(changes >= 150)
        #expect(UberKernel.compileCount(device: gpu.device) == 1)
        print("Uber pipeline creations: 1 after \(changes) analytic value changes")
    }

    /// Float LUTs, CLF Log and Exponent and hue curves, with sizes, constants and point counts read at run time, on
    /// an RGBA float frame at two sets of sizes: uber against the fused kernel and against the CPU `Double` reference.
    @Test func runtimeStructuresMatchFusedAndCPU() async throws {
        let gpu = try await GPU()
        // The grading samples, then values at and beyond the LUT domains.
        let samples = gradingSamples() + [-4, -0.2, 0.999, 1.2, 1.25, 1.3, 2, 40].map { SIMD4<Float>(SIMD3(repeating: $0), 1) }
        let source = try rgbaSource(width: samples.count)
        let texture = try gpu.texture(.rgba32Float, width: samples.count, height: 1, data: samples)
        // NaN, infinities, signed zeros and subnormals, compared bit for bit.
        let specials: [SIMD4<Float>] = [
            SIMD4(.nan, 0.5, 0.25, 1), SIMD4(0.5, .infinity, -.infinity, 1), SIMD4(-0.0, 0, .leastNonzeroMagnitude, 1),
            SIMD4(-.leastNonzeroMagnitude, 0x1p-130, -0x1p-127, 1), SIMD4(.greatestFiniteMagnitude, -1e30, 1e-31, 1),
            SIMD4(0x1p-149, 0.7e-31, 1e-31, 1)
        ]
        let specialSource = try rgbaSource(width: specials.count)
        let specialTexture = try gpu.texture(.rgba32Float, width: specials.count, height: 1, data: specials)
        for fixtures in [try RuntimeFixtures(), try RuntimeFixtures(t: 0.6, resize: true)] {
            for (name, stages) in fixtures.cases {
                let plan = try TransformPlan(inputs: 3, stages: stages)
                #expect(UberKernel.supports(source, plan: plan), "\(name)")
                let result = try gpu.compareFused(source: source, plan: plan, plane0: texture)
                let agreement = try Agreement(result)
                #expect(agreement.differences == 0, "\(name): \(agreement.ulps) ULP")
                var cpu = CPUError()
                for (sample, gpuValue) in zip(samples, result.uber) {
                    let reference = try plan.referenceEvaluate(SIMD4(SIMD3<Double>(sample.xyz), 0))
                    cpu.add(SIMD3<Double>(gpuValue.xyz), reference.xyz)
                }
                let special = try gpu.compareFused(source: specialSource, plan: plan, plane0: specialTexture)
                let specialBits = zip(special.uber, special.fused).allSatisfy { u, f in
                    (0..<4).allSatisfy { u[$0].bitPattern == f[$0].bitPattern || (u[$0].isNaN && f[$0].isNaN) }
                }
                #expect(specialBits, "\(name): special values \(special.uber) fused \(special.fused)")
                print("Uber \(name) (sizes \(fixtures.shaperCount), \(fixtures.gridSize)³): uber vs fused "
                    + "\(agreement.differences) differing lanes; against CPU \(cpu)")
            }
            // Adjacent inverse Log pairs: the fused kernel's compiler cancels each pair, the uber kernel runs every
            // stage, so they agree within the CLF Log budget (0.006 of a 10-bit code) rather than bit for bit.
            let pair = fixtures.clfInversePair
            let result = try gpu.compareFused(source: source, plan: pair, plane0: texture)
            let agreement = try Agreement(result)
            var cpu = CPUError()
            for (sample, gpuValue) in zip(samples, result.uber) {
                cpu.add(SIMD3<Double>(gpuValue.xyz), try pair.referenceEvaluate(SIMD4(SIMD3<Double>(sample.xyz), 0)).xyz)
            }
            // Below 1 the budget is absolute; above it, relative (the inputs reach 40).
            #expect(agreement.belowFloor < 0.006 / 1023 && agreement.relative < 1e-6, "\(agreement.belowFloor) \(agreement.relative)")
            #expect(cpu.absolute < 0.006 / 1023 && cpu.relative < 1e-6, "\(cpu)")
            print("Uber CLF inverse Log pairs: uber vs fused \(agreement.differences) differing lanes, \(agreement.belowFloor) "
                + "apart below 1 and \(agreement.relative) relative above; against CPU \(cpu)")
        }
        #expect(UberKernel.compileCount(device: gpu.device) == 1)
    }

    /// Both presets from a 10-bit 4:2:2 S-Log3 frame to each preset display with a `.cube` look, a CLF look and hue
    /// curves: uber against the fused kernel and both against the CPU `Double` plan, within the preset budgets.
    @Test func presetsWithRuntimeLooksMatchFusedAndCPU() async throws {
        let gpu = try await GPU()
        let frame = try logFrame(gpu, width: 33, height: 17)
        let cpuInput = try VideoSourceFetch(descriptor: frame.source, planes: frame.planes).fetchRGB()
        let sLog3 = try RGBEncoding(
            red: .init(0.76600, 0.27500), green: .init(0.22500, 0.80000), blue: .init(0.08900, -0.08700),
            tone: GrayEncoding(transfer: .log(.sLog3), reference: .scene))
        let runtime = try RuntimeFixtures()
        let looks: [(String, ColorPipeline.Looks)] = [
            (".cube", ColorPipeline.Looks(lut: .lut(runtime.cubeLook, in: ColorPipeline.acesCCT))),
            ("CLF", ColorPipeline.Looks(lut: .lut(runtime.clf[0].1, in: ColorPipeline.acesCCT))),
            ("hue curves", ColorPipeline.Looks(operations: [
                .init(stages: [.hueCurves(runtime.hue[1].1)], in: ColorPipeline.linearRec2020),
                .init(stages: [.hueCurves(runtime.hue[2].1)], in: ColorPipeline.linearRec2020)]))
        ]
        let source = ColorPipeline.Source.video(frame.source, encoding: sLog3)
        for preset in ["aces", "wideGamut"] {
            for display in ColorPipeline.PresetDisplay.allCases {
                for (lookName, look) in looks {
                    let pipeline = preset == "aces"
                        ? try ColorPipeline.aces(source: source, display: display, looks: look)
                        : try ColorPipeline.wideGamut(source: source, display: display, looks: look)
                    let label = "\(preset) \(display) \(lookName)"
                    let plan = pipeline.plan
                    #expect(UberKernel.supports(frame.source, plan: plan), "\(label)")
                    let result = try gpu.compareFused(source: frame.source, plan: plan, plane0: frame.y, plane1: frame.cbcr)
                    let agreement = try Agreement(result)
                    #expect(agreement.differences == 0, "\(label): \(agreement.ulps) ULP")
                    let cpu = try cpuInput.map { try AlphaPolicy.straight.referenceEvaluate(plan, $0).xyz }
                    let error = presetError(result.uber.map { SIMD3<Double>($0.xyz) }, cpu, display)
                    #expect(presetWithinBudget(error, display), "\(label): \(error)")
                    print("Uber preset \(label): \(plan.stages.count) plan stages, uber vs fused \(agreement.differences) "
                        + "differing lanes, against CPU \(error)")
                }
            }
        }
    }

    /// New LUT samples, sizes and domains, new CLF parameters, and new hue-curve knots with the same and other point
    /// counts all use the one pipeline.
    @Test func runtimeStructureEditsNeverCompile() async throws {
        let gpu = try await GPU()
        let source = try rgbaSource(width: 4)
        let input = try gpu.texture(.rgba32Float, width: 4, height: 1, data: Array(gradingSamples().suffix(4)))
        let output = try gpu.texture(.rgba32Float, width: 4, height: 1, usage: .shaderWrite)
        var changes = 0
        for step in 0..<6 {
            let fixtures = try RuntimeFixtures(t: Double(step) / 6, resize: step.isMultiple(of: 2))
            for (_, stages) in fixtures.cases {
                let bindings = try gpu.uber.makeBindings(UberKernel.encode(source: source, plan: TransformPlan(inputs: 3, stages: stages)))
                _ = try gpu.run { try gpu.uber.dispatch(bindings, plane0: input, output: output, to: $0) }
                changes += 1
            }
        }
        #expect(changes >= 60)
        #expect(UberKernel.compileCount(device: gpu.device) == 1)
        print("Uber pipeline creations: 1 after \(changes) LUT, CLF and hue-curve changes")
    }

    #if !DEBUG
    @Test func fourKTiming() async throws {
        let gpu = try await GPU()
        let frame = try pqFrame(gpu, width: 3840, height: 2160)
        let (plan, _) = try pqToRec709()
        let fused = try Fused(source: frame.source, plan: plan, device: gpu.device)
        let uber = try gpu.uber.makeBindings(UberKernel.encode(source: frame.source, plan: plan))
        let output = try gpu.texture(.rgba16Float, width: 3840, height: 2160, usage: .shaderWrite, storage: .private)
        func fusedFrame() throws -> Double {
            try gpu.run { fused.dispatch(plane0: frame.y, plane1: frame.cbcr, output: output, to: $0) }
        }
        func uberFrame() throws -> Double {
            try gpu.run { try gpu.uber.dispatch(uber, plane0: frame.y, plane1: frame.cbcr, output: output, to: $0) }
        }
        for _ in 0..<8 {
            _ = try fusedFrame()
            _ = try uberFrame()
        }
        var fusedTimes = [Double](), uberTimes = [Double]()
        // Alternate the order to share warm caches and changes in GPU frequency across both paths.
        for i in 0..<40 {
            if i.isMultiple(of: 2) {
                fusedTimes.append(try fusedFrame())
                uberTimes.append(try uberFrame())
            } else {
                uberTimes.append(try uberFrame())
                fusedTimes.append(try fusedFrame())
            }
        }
        let model = hardwareModel() ?? "model unavailable"
        let os = ProcessInfo.processInfo.operatingSystemVersionString
        print("4K PQ 10-bit 4:2:0 → Rec.709 RGBA16F | \(model) | \(gpu.device.name) | \(os)")
        for (name, times) in [("fused", fusedTimes), ("uber", uberTimes)] {
            let sorted = times.sorted()
            let mean = times.reduce(0, +) / Double(times.count)
            let p95 = sorted[Int(ceil(Double(times.count) * 0.95)) - 1]
            print("4K \(name): mean \(mean) ms, p95 \(p95) ms (8 warm-up, \(times.count) measured)")
            #expect(sorted[0] > 0)
            #expect(p95 < 16.6, "\(name) 4K p95 frame budget")
        }
    }

    /// The uber pipeline's uncached compile time, and a 3840×2160 10-bit 4:2:2 S-Log3 frame through the graded ACES
    /// preset to Rec.709, and through the ACES preset with a `.cube` look (1D shaper and 33³ cube), on both paths.
    @Test func analyticCompileAndFourKTiming() async throws {
        let gpu = try await GPU()
        var compiles = [Double]()
        var threads = 0
        for _ in 0..<3 {
            // A uniform-dependent nonce changes the compiled function, so Metal's caches cannot serve it.
            let nonce = UInt32.random(in: 1000...UInt32.max)
            let source = UberKernel.mslSource.replacingOccurrences(
                of: "if (any(position >= uniforms.source.size)) return;",
                with: "if (any(position >= uniforms.source.size) || uniforms.stageCount == \(nonce)u) return;")
            #expect(source != UberKernel.mslSource)
            let start = ContinuousClock.now
            let pipeline = try compile(source, function: "prismUberVideo", device: gpu.device)
            let elapsed = (ContinuousClock.now - start).components
            compiles.append(Double(elapsed.seconds) * 1000 + Double(elapsed.attoseconds) / 1e15)
            threads = pipeline.maxTotalThreadsPerThreadgroup
        }
        let model = hardwareModel() ?? "model unavailable"
        print("Uber pipeline uncached compile | \(model) | \(compiles.map { Int($0.rounded()) }) ms | "
            + "\(UberKernel.analyticVariantCount) analytic variants, \(UberKernel.mslSource.utf8.count) bytes of MSL, "
            + "\(threads) threads per threadgroup")
        #expect(compiles.min()! < 5000)

        let frame = try logFrame(gpu, width: 3840, height: 2160)
        let sLog3 = try RGBEncoding(
            red: .init(0.76600, 0.27500), green: .init(0.22500, 0.80000), blue: .init(0.08900, -0.08700),
            tone: GrayEncoding(transfer: .log(.sLog3), reference: .scene))
        let fixtures = try Fixtures()
        let looks = ColorPipeline.Looks(cdl: .cdl(fixtures.cdl[2]), grade: .grade(try TransformPlan(inputs: 3, stages: [
            .primaryGrade(fixtures.codePrimary), .liftGammaGain(fixtures.lgg), .toneCurves(fixtures.masterCurve)])))
        let output = try gpu.texture(.rgba16Float, width: 3840, height: 2160, usage: .shaderWrite, storage: .private)
        /// The fused and uber p95 frame times of `plan` on the frame, alternating paths.
        func time(_ label: String, _ plan: TransformPlan) throws -> [Double] {
            let kernel = try FusedVideoKernel(descriptor: frame.source, plan: plan, alpha: .straight)
            let fused = try compile(kernel.source, function: FusedVideoKernel.functionName, device: gpu.device)
            let tables = try MetalTables(kernel.program, device: gpu.device)
            let uber = try gpu.uber.makeBindings(UberKernel.encode(source: frame.source, plan: plan))
            func fusedFrame() throws -> Double {
                try gpu.run { encoder in
                    encoder.setComputePipelineState(fused)
                    encoder.setTexture(frame.y, index: 0)
                    encoder.setTexture(frame.cbcr, index: 1)
                    encoder.setTexture(output, index: 3)
                    tables.bind(to: encoder)
                    withUnsafePointer(to: kernel.uniforms) { encoder.setBytes($0, length: MemoryLayout<VideoUniforms>.size, index: 1) }
                    let width = fused.threadExecutionWidth
                    encoder.dispatchThreads(
                        .init(width: 3840, height: 2160, depth: 1),
                        threadsPerThreadgroup: .init(width: width, height: min(8, fused.maxTotalThreadsPerThreadgroup / width), depth: 1))
                }
            }
            func uberFrame() throws -> Double {
                try gpu.run { try gpu.uber.dispatch(uber, plane0: frame.y, plane1: frame.cbcr, output: output, to: $0) }
            }
            for _ in 0..<8 {
                _ = try fusedFrame()
                _ = try uberFrame()
            }
            var fusedTimes = [Double](), uberTimes = [Double]()
            for i in 0..<40 {
                if i.isMultiple(of: 2) {
                    fusedTimes.append(try fusedFrame())
                    uberTimes.append(try uberFrame())
                } else {
                    uberTimes.append(try uberFrame())
                    fusedTimes.append(try fusedFrame())
                }
            }
            print("4K S-Log3 10-bit 4:2:2 → \(label) Rec.709 RGBA16F, \(plan.stages.count) plan stages | \(model) | "
                + "\(gpu.device.name)")
            var p95s = [Double]()
            for (name, times) in [("fused", fusedTimes), ("uber", uberTimes)] {
                let sorted = times.sorted()
                let mean = times.reduce(0, +) / Double(times.count)
                let p95 = sorted[Int(ceil(Double(times.count) * 0.95)) - 1]
                p95s.append(p95)
                print("4K \(label) \(name): mean \(mean) ms, p95 \(p95) ms (8 warm-up, \(times.count) measured)")
            }
            return p95s
        }
        let source = ColorPipeline.Source.video(frame.source, encoding: sLog3)
        let graded = try time("graded ACES", ColorPipeline.aces(source: source, display: .rec709BT1886, looks: looks).plan)
        // The ACES 2.0 Output Transform dominates both paths. Measured 1.98 times the fused kernel on an M1 Pro; the
        // bound leaves headroom for other GPUs and still catches a per-thread ACES data regression (about 4 times).
        #expect(graded[1] < 2.5 * graded[0], "uber 4K ACES p95 within 2.5 times the fused kernel's")
        let cube = ColorPipeline.Looks(lut: .lut(try RuntimeFixtures().cubeLook, in: ColorPipeline.acesCCT))
        let cubeLook = try time("ACES with a .cube look", ColorPipeline.aces(source: source, display: .rec709BT1886, looks: cube).plan)
        // Measured 1.99 times the fused kernel on an M1 Pro.
        #expect(cubeLook[1] < 2.5 * cubeLook[0], "uber 4K .cube look p95 within 2.5 times the fused kernel's")
    }
    #endif
}

private func expectFrozen(_ sample: SIMD4<Float>, _ expected: SIMD4<Float>, sourceLocation: SourceLocation = #_sourceLocation) {
    // Absolute error below 1 in linear or starting-domain units. Metal's fast pow and the CL
    // round trip differ from these analytic fractions by at most 2.99e-8 on the fixture.
    let error = simd_reduce_max(simd_abs(sample - expected))
    #expect(error <= 6e-8, sourceLocation: sourceLocation)
    #expect(sample.w.bitPattern == expected.w.bitPattern, sourceLocation: sourceLocation)
}

private func transferCases() throws -> [(UInt32, TransferFunction)] {
    var cases: [(UInt32, TransferFunction)] = [
        (1, .gamma(2.4)), (3, .sRGB), (4, .bt709), (5, .bt2020TwelveBit), (6, .pq), (7, .hlg), (8, .vLog),
        (9, .log(.sLog3)), (10, .log(.logC4)), (11, .log(.acesCCT)), (12, .log(.davinciIntermediate)),
        (13, .log(.log3G10)), (14, .log(.canonLog2)), (15, .log(.canonLog3)), (16, .log(.blackmagicFilmGen5)),
        (17, .log(.fLog)), (18, .log(.fLog2)), (19, .log(.nLog)), (20, .log(.dLog))
    ]
    // All exposure indices in the ARRI LogC3 table in LogCurvesCinema.swift.
    for index in [160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280, 1600] {
        cases.append((10000 + UInt32(index), try .log(.logC3(#require(LogC3ExposureIndex(index))))))
    }
    // Synthetic ICC types 0–4, with formulas and parameter order from TransferFunction.evaluate.
    let parameters: [[Double]] = [
        [2.4], [2.2, 1.125, -0.125], [2, 1.125, -0.125, 0.0625],
        [2, 1, 0, 0.25, 0.25], [2, 1, 0, 0.25, 0.25, 0.0625, 0.0625]
    ]
    for (type, p) in parameters.enumerated() {
        cases.append((2, try .parametric(ParametricCurve(type: type, parameters: p))))
    }
    return cases
}

private func transferInputs(_ function: TransferFunction, encoding: Bool) -> [Float] {
    let codes = (0...1023).map { Float($0) / 1023 }
    if !encoding {
        if function == .pq { return codes }
        return codes + [-0.0625, -0.001, 1.125]
    }
    if function == .pq {
        // ST 2084's 0–10000 cd/m² range from TransferFunction.evaluate.
        return codes.map { $0 * 10_000 } + [0.001, 0.01, 0.1, 1, 10]
    }
    let toe: [Float] = [0.0001, 0.001, 0.002, 0.005, 0.0075, 0.01, 0.0125, 0.018, 0.025]
    let extended: [Float] = [1.125, 2, 4, 16]
    return codes + toe + extended + (function == .hlg ? [] : [-0.125, -0.01, -0.001])
}

private struct Agreement {
    var absolute = 0.0
    var belowFloor = 0.0
    var relative = 0.0
    var differences = 0
    var ulps: UInt32 = 0

    init() {}

    init(_ samples: (uber: [SIMD4<Float>], fused: [SIMD4<Float>])) throws {
        try #require(samples.uber.count == samples.fused.count)
        var alphaMatches = true
        var finite = true
        for (sample, reference) in zip(samples.uber, samples.fused) {
            alphaMatches = alphaMatches && (sample.w.bitPattern == reference.w.bitPattern)
            for lane in 0..<3 {
                let x = sample[lane], y = reference[lane]
                finite = finite && x.isFinite && y.isFinite
                let error = abs(Double(x) - Double(y))
                absolute = max(absolute, error)
                if abs(y) >= 1 { relative = max(relative, error / abs(Double(y))) }
                else { belowFloor = max(belowFloor, error) }
                let i = orderedBits(x), j = orderedBits(y)
                ulps = max(ulps, max(i, j) - min(i, j))
                if x.bitPattern != y.bitPattern { differences += 1 }
            }
        }
        try #require(finite)
        #expect(alphaMatches)
    }

    mutating func formMaximum(_ other: Self) {
        absolute = max(absolute, other.absolute)
        belowFloor = max(belowFloor, other.belowFloor)
        relative = max(relative, other.relative)
        ulps = max(ulps, other.ulps)
        differences = max(differences, other.differences)
    }

    private func orderedBits(_ value: Float) -> UInt32 {
        let bits = value.bitPattern
        return (bits & 0x8000_0000) != 0 ? ~bits : (bits | 0x8000_0000)
    }
}

private struct Fused {
    let pipeline: any MTLComputePipelineState
    let tables: MetalTables
    let uniforms: VideoUniforms

    init(source: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy = .straight, device: any MTLDevice) throws {
        try alpha.validate(plan)
        uniforms = VideoUniforms(source: VideoSourceUniforms(source), alpha: alpha)
        let signal = try MetalProgram(TransformPlan(inputs: 3, stages: source.signalStages()))
        let color = try MetalProgram(plan)
        tables = try MetalTables(color, device: device)
        let msl = "#include <metal_stdlib>\nusing namespace metal;\n"
            + VideoUniforms.mslSource + VideoSourceKernel.fetchSource + VideoSourceKernel.alphaSource
            + MetalProgram.helperSource + signal.function(named: "signalPlan") + color.function(named: "colorPlan") + """
            kernel void fusedVideo(texture2d<float, access::read> plane0 [[texture(0)]],
                                   texture2d<float, access::read> plane1 [[texture(1)]],
                                   texture3d<float> table [[texture(2)]],
                                   texture2d<float, access::write> output [[texture(3)]],
                                   device const float* curves [[buffer(0)]],
                                   constant PrismVideoUniforms& u [[buffer(1)]],
                                   uint2 p [[thread_position_in_grid]]) {
                if (any(p >= u.source.size)) return;
                float4 s = prismFetchSource(plane0, plane1, u.source, p);
                s.xyz = signalPlan(s, table, curves).xyz;
                float4 c = colorPlan(prismAlphaIn(s, u), table, curves);
                output.write(prismAlphaOut(c, s.w, u), p);
            }
            """
        let library = try device.makeLibrary(source: msl, options: VideoUniforms.compileOptions())
        let function = try #require(library.makeFunction(name: "fusedVideo"))
        pipeline = try device.makeComputePipelineState(function: function)
    }

    func dispatch(
        plane0: any MTLTexture, plane1: (any MTLTexture)?, output: any MTLTexture, to encoder: any MTLComputeCommandEncoder
    ) {
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(plane0, index: 0)
        encoder.setTexture(plane1 ?? plane0, index: 1)
        encoder.setTexture(output, index: 3)
        tables.bind(to: encoder)
        withUnsafePointer(to: uniforms) { encoder.setBytes($0, length: MemoryLayout<VideoUniforms>.size, index: 1) }
        let width = pipeline.threadExecutionWidth
        encoder.dispatchThreads(
            .init(width: output.width, height: output.height, depth: 1),
            threadsPerThreadgroup: .init(width: width, height: min(8, pipeline.maxTotalThreadsPerThreadgroup / width), depth: 1))
    }
}

private struct GPU {
    let device: any MTLDevice
    let queue: any MTLCommandQueue
    let uber: UberKernel

    init() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        self.device = device
        queue = try #require(device.makeCommandQueue())
        uber = try await UberKernel.load(device: device)
    }

    func run(_ encode: (any MTLComputeCommandEncoder) throws -> Void) throws -> Double {
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        do { try encode(encoder) }
        catch {
            encoder.endEncoding()
            throw error
        }
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        if let error = command.error { throw error }
        try #require(command.status == .completed)
        return (command.gpuEndTime - command.gpuStartTime) * 1000
    }

    func texture(
        _ format: MTLPixelFormat, width: Int, height: Int, usage: MTLTextureUsage = .shaderRead,
        storage: MTLStorageMode = .shared
    ) throws -> any MTLTexture {
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
        descriptor.usage = usage
        descriptor.storageMode = storage
        return try #require(device.makeTexture(descriptor: descriptor))
    }

    func texture<T>(_ format: MTLPixelFormat, width: Int, height: Int, data: [T]) throws -> any MTLTexture {
        let texture = try texture(format, width: width, height: height)
        try #require(data.count == width * height)
        try data.withUnsafeBytes {
            texture.replace(
                region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                withBytes: try #require($0.baseAddress), bytesPerRow: width * MemoryLayout<T>.stride)
        }
        return texture
    }

    func compare(
        source: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy = .straight,
        plane0: any MTLTexture, plane1: (any MTLTexture)? = nil
    ) throws -> (uber: [SIMD4<Float>], fused: [SIMD4<Float>]) {
        let output = try texture(.rgba32Float, width: source.width, height: source.height, usage: .shaderWrite)
        let bindings = try uber.makeBindings(UberKernel.encode(source: source, plan: plan, alpha: alpha))
        let fused = try Fused(source: source, plan: plan, alpha: alpha, device: device)
        func read() throws -> [SIMD4<Float>] {
            var pixels = [SIMD4<Float>](repeating: .zero, count: source.width * source.height)
            try pixels.withUnsafeMutableBytes {
                output.getBytes(
                    try #require($0.baseAddress), bytesPerRow: source.width * MemoryLayout<SIMD4<Float>>.stride,
                    from: MTLRegionMake2D(0, 0, source.width, source.height), mipmapLevel: 0)
            }
            return pixels
        }
        _ = try run { try uber.dispatch(bindings, plane0: plane0, plane1: plane1, output: output, to: $0) }
        let u = try read()
        _ = try run { fused.dispatch(plane0: plane0, plane1: plane1, output: output, to: $0) }
        return (u, try read())
    }
}

private extension GPU {
    /// The uber kernel against `FusedVideoKernel` for the same descriptor, plan, alpha policy and matte mode.
    func compareFused(
        source: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy = .straight,
        matte: VideoMatteOutput = .sourceAlpha, plane0: any MTLTexture, plane1: (any MTLTexture)? = nil,
        math: VideoMath = .v1
    ) throws -> (uber: [SIMD4<Float>], fused: [SIMD4<Float>]) {
        let output = try texture(.rgba32Float, width: source.width, height: source.height, usage: .shaderWrite)
        let bindings = try uber.makeBindings(math.encodeUber(source: source, plan: plan, alpha: alpha, matte: matte))
        let kernel = try math.fusedKernel(descriptor: source, plan: plan, alpha: alpha, matte: matte)
        let library = try device.makeLibrary(source: kernel.source, options: VideoUniforms.compileOptions())
        let pipeline = try device.makeComputePipelineState(
            function: try #require(library.makeFunction(name: FusedVideoKernel.functionName)))
        let tables = try MetalTables(kernel.program, device: device)
        func read() throws -> [SIMD4<Float>] {
            var pixels = [SIMD4<Float>](repeating: .zero, count: source.width * source.height)
            try pixels.withUnsafeMutableBytes {
                output.getBytes(
                    try #require($0.baseAddress), bytesPerRow: source.width * MemoryLayout<SIMD4<Float>>.stride,
                    from: MTLRegionMake2D(0, 0, source.width, source.height), mipmapLevel: 0)
            }
            return pixels
        }
        _ = try run { try uber.dispatch(bindings, plane0: plane0, plane1: plane1, output: output, to: $0) }
        let u = try read()
        _ = try run { encoder in
            encoder.setComputePipelineState(pipeline)
            encoder.setTexture(plane0, index: 0)
            encoder.setTexture(plane1 ?? plane0, index: 1)
            encoder.setTexture(output, index: 3)
            tables.bind(to: encoder)
            withUnsafePointer(to: kernel.uniforms) {
                encoder.setBytes($0, length: MemoryLayout<VideoUniforms>.size, index: 1)
            }
            let width = pipeline.threadExecutionWidth
            encoder.dispatchThreads(
                .init(width: source.width, height: source.height, depth: 1),
                threadsPerThreadgroup: .init(width: width, height: min(8, pipeline.maxTotalThreadsPerThreadgroup / width), depth: 1))
        }
        return (u, try read())
    }
}

/// One value set for every supported analytic structure; `t` moves every value for the edit tests.
private struct Fixtures {
    let acesSDR, acesPQ: ACESOutputTransform
    let bt2390: [BT2390ToneMap]
    let cdl: [CDLParameters]
    let primary, codePrimary: PrimaryGrade
    let lgg, wheels: LiftGammaGain
    let masterCurve, allCurves, lumaCurve: ToneCurves
    let key: ChromaKey
    let spill: SpillSuppression
    let legal: [BroadcastLegalizer]
    let qualified: [QualifiedGrade]
    let gamut: GamutCompression

    init(t: Double = 0) throws {
        acesSDR = try ACESOutputTransform.preset(.rec709D65_100nit_in_Rec709D65_BT1886)
        acesPQ = try ACESOutputTransform.preset(t > 0.5 ? .p3D65_4000nit_in_Rec2100D65_ST2084 : .p3D65_1000nit_in_Rec2100D65_ST2084)
        bt2390 = [try BT2390ToneMap(sourcePeak: 1000 + 1000 * t, targetPeak: 100),
                  try BT2390ToneMap(sourceBlack: 0.005, sourcePeak: 4000, targetBlack: 0.01, targetPeak: 600 + 200 * t)]
        cdl = try [(CDLParameters.Style.clamped, false), (.clamped, true), (.unclamped, false), (.unclamped, true)].map {
            try CDLParameters(slope: SIMD3(1.1 + t / 10, 0.9, 1), offset: SIMD3(0.02, -0.01, t / 50),
                              power: SIMD3(1.1, 1, 0.9 + t / 10), saturation: 1.2 - t / 4, style: $0.0, inverse: $0.1)
        }
        primary = try PrimaryGrade(exposureStops: 0.5 - t, contrast: 1.2 + t / 5, saturation: 1.1, temperatureKelvin: 5600 + 1000 * t,
                                   tint: 3, offset: SIMD3(0.01, 0, -0.01))
        codePrimary = try PrimaryGrade(encoding: ColorPipeline.acesCCT, contrast: 1.3 - t / 5, contrastMode: .codeValues,
                                       saturation: 0.9 + t / 5, masterOffset: 0.01 * t)
        lgg = try LiftGammaGain(lift: SIMD3(0.02, 0, -0.01 * t), gamma: SIMD3(1.1, 1, 0.9 + t / 10),
                                gain: SIMD3(1.05, 1, 0.95), offset: SIMD3(0, 0.01, 0))
        wheels = try LiftGammaGain(lift: SIMD3(0.01, 0, 0), gamma: SIMD3(1, 1.05, 1), masterLift: 0.01 * t, masterGamma: 1.1,
                                   masterGain: 0.95, mode: .luminancePreserving())
        func spline(_ points: [SIMD2<Double>]) throws -> MonotoneSpline {
            try MonotoneSpline(points: points.map { SIMD2($0.x, $0.y + ($0.x > 0 && $0.x < 1 ? t / 20 : 0)) })
        }
        let three = try spline([[0, 0], [0.5, 0.6], [1, 1]])
        let five = try spline([[0, 0.05], [0.25, 0.3], [0.5, 0.5], [0.75, 0.8], [1, 0.95]])
        let four = try spline([[0, 0], [0.2, 0.25], [0.6, 0.55], [1.2, 1.1]])
        masterCurve = try ToneCurves(master: three)
        allCurves = try ToneCurves(master: three, red: five, green: three, blue: four, luma: four)
        lumaCurve = try ToneCurves(luma: five, luminanceWeights: ZoneMasks.rec2020Luminance)
        key = try ChromaKey(key: SIMD3(0.1, 0.8 - t / 10, 0.15), clipBlack: 0.2 + t / 10, clipWhite: 0.85)
        spill = try SpillSuppression(key: SIMD3(0.1, 0.8, 0.15), luminanceWeights: ZoneMasks.rec709Luminance,
                                     limit: 0.5, strength: 0.8 - t / 4, luminanceRestore: 0.5)
        legal = [BroadcastLegalizer(try BroadcastLegal(bitDepth: 10, matrix: .bt709)),
                 BroadcastLegalizer(try BroadcastLegal(bitDepth: 8, matrix: .bt2020NonConstant))]
        let hue = Qualifier.Window(center: 140 + 40 * t, width: 60, softness: 20)
        let saturation = Qualifier.Window(center: 0.1, width: 0.12, softness: 0.05)
        let luma = Qualifier.Window(center: 0.5, width: 0.4, softness: 0.1 + t / 10)
        qualified = [
            try QualifiedGrade(qualifier: Qualifier(space: .oklch(.rec709), hue: hue, saturation: saturation),
                               stages: [.primaryGrade(primary), .toneCurves(try ToneCurves(red: five)), .liftGammaGain(lgg)]),
            try QualifiedGrade(qualifier: Qualifier(space: .hsl, luma: luma), stages: [.cdl(cdl[2]), .liftGammaGain(wheels)],
                               exportsMatte: true),
            try QualifiedGrade(qualifier: Qualifier(space: .oklch(.rec2020), hue: hue, saturation: saturation, luma: luma,
                                                    invert: true, gamma: 1.5),
                               stages: [.toneCurves(try ToneCurves(master: three, luma: four))])
        ]
        gamut = try GamutCompression(thresholds: SIMD3(0.7, 0.8, 0.75 + t / 10), limits: SIMD3(1.2, 1.3, 1.25), power: 1.4)
    }

    /// Named single-stage plans for every supported structure, then a graded chain.
    var cases: [(String, [TransformStage])] {
        get throws {
            var result: [(String, [TransformStage])] = [
                ("RGC", [.gamutCompress(.reference)]), ("inverse RGC", [.gamutCompress(.reference(inverse: true))]),
                ("gamut compression", [.gamutCompress(gamut)]),
                ("ACES SDR", [.aces2Output(acesSDR)]), ("ACES PQ", [.aces2Output(acesPQ)]),
                ("Prism Filmic SDR", [.filmicView(.sdr())]), ("Prism Filmic HDR", [.filmicView(try .hdr(peak: 1000))]),
                ("primary scene-linear", [.primaryGrade(primary)]), ("primary code values", [.primaryGrade(codePrimary)]),
                ("lift/gamma/gain", [.liftGammaGain(lgg)]), ("color wheels", [.liftGammaGain(wheels)]),
                ("master curve", [.toneCurves(masterCurve)]), ("all tone curves", [.toneCurves(allCurves)]),
                ("luma curve", [.toneCurves(lumaCurve)]),
                ("chroma key", [.chromaKey(key)]), ("spill suppression", [.spillSuppress(spill)])
            ]
            result += bt2390.enumerated().map { ("BT.2390 \($0.offset)", [.bt2390ToneMap($0.element)]) }
            result += cdl.enumerated().map { ("CDL \($0.offset)", [.cdl($0.element)]) }
            result += legal.enumerated().map { ("legalizer \($0.offset)", [.broadcastLegalize($0.element)]) }
            result += qualified.enumerated().map { ("qualified grade \($0.offset)", [.qualifiedGrade($0.element)]) }
            result.append(("graded chain", [
                .matrix([0.9, 0.1, 0, 0], [0.05, 0.9, 0.05, 0], [0, 0.1, 0.9, 0]), .cdl(cdl[2]), .primaryGrade(primary),
                .liftGammaGain(lgg), .toneCurves(allCurves), .qualifiedGrade(qualified[0]), .filmicView(.sdr()),
                .transfer(channel: 0, function: .gamma(2.4), encoding: true)
            ]))
            return result
        }
    }

    /// The same structures with other values.
    var valueEdits: [(String, [TransformStage])] { get throws { try Fixtures(t: 0.75).cases } }
}

/// Float LUT, CLF and hue-curve structures, whose sizes, constants and point counts the uber kernel reads at run
/// time. `t` moves every value; `resize` changes every LUT size and hue-curve point count.
private struct RuntimeFixtures {
    /// A `.cube` look read from text: a 1D shaper with per-channel domains, then a 33³ cube (17³ resized).
    let cubeLook, cubeLookTetrahedral: TransformPlan
    /// A shaper whose channel domains take each domain scale (0.5, 2^24 and 1).
    let shaper: FloatLookupTable
    let cubeTrilinear, cubeTetrahedral: FloatLookupTable
    let clf: [(String, TransformPlan)]
    /// log10 then antiLog10, log2 then antiLog2: inverse pairs in adjacent stages.
    let clfInversePair: TransformPlan
    let hue: [(String, HueCurves)]
    let qualifiedHue: QualifiedGrade
    let shaperCount, gridSize: Int

    init(t: Double = 0, resize: Bool = false) throws {
        let shaperCount = resize ? 257 : 1024, gridSize = resize ? 17 : 33
        self.shaperCount = shaperCount
        self.gridSize = gridSize
        let shaperMin = SIMD3<Float>(-0.1, -0.05, 0), shaperMax = SIMD3<Float>(1.2, 1.25, 1.3)
        let shaperSamples = (0..<shaperCount).map { i -> SIMD3<Float> in
            let u = Double(i) / Double(shaperCount - 1)
            return SIMD3<Float>((0..<3).map { (c: Int) -> Float in
                let gain: Double = 15 + Double(c) + t
                return Float(log2(1 + gain * u) / log2(16 + Double(c) + t))
            })
        }
        func lookCube(_ n: Int) -> [SIMD3<Float>] {
            var samples = [SIMD3<Float>]()
            samples.reserveCapacity(n * n * n)
            for b in 0..<n { for g in 0..<n { for r in 0..<n {
                let v = SIMD3<Double>(Double(r), Double(g), Double(b)) / Double(n - 1)
                let luma = (v * SIMD3(0.2126, 0.7152, 0.0722)).sum()
                let graded = luma + (1.15 + t / 10) * (v - luma) + 0.03 * v * SIMD3(v.z, v.x, v.y)
                samples.append(SIMD3<Float>(graded * (0.95 + 0.05 * SIMD3(v.y, v.z, v.x))))
            } } }
            return samples
        }
        let text = try CubeLUT(
            title: "uber look", shaper: CubeLUT.Table(samples: shaperSamples, domainMin: shaperMin, domainMax: shaperMax),
            cube: CubeLUT.Cube(gridSize: gridSize, table: CubeLUT.Table(samples: lookCube(gridSize)))).encodedText()
        let parsed = try CubeLUT(text: text)
        cubeLook = try parsed.transformPlan()
        cubeLookTetrahedral = try parsed.transformPlan(interpolation: .tetrahedral)
        shaper = try FloatLookupTable(shaper: FloatLookupTable.Shaper(
            samples: shaperSamples.map { $0 * 0.9 + 0.05 }, domainMin: SIMD3(-3e38, 0, -0.1), domainMax: SIMD3(3e38, 1e-31, 1.2)))
        let n = resize ? 9 : 17
        cubeTrilinear = try FloatLookupTable(cube: FloatLookupTable.Cube(gridSize: n, samples: lookCube(n)))
        cubeTetrahedral = try FloatLookupTable(cube: FloatLookupTable.Cube(
            gridSize: n, samples: lookCube(n), domainMin: SIMD3(repeating: -0.1), domainMax: SIMD3(repeating: 1.3),
            interpolation: .tetrahedral))

        func process(_ nodes: String) throws -> TransformPlan {
            try CLFProcessList(xml: """
                <?xml version="1.0" encoding="UTF-8"?>
                <ProcessList id="uber" compCLFversion="3.0">
                \(nodes)
                </ProcessList>
                """).transformPlan()
        }
        let io = #"inBitDepth="32f" outBitDepth="32f""#
        let camera = { (channel: String, brk: Double) in
            #"<LogParams channel="\#(channel)" base="10" logSideSlope="\#(0.25 + t / 20)" logSideOffset="0.6" linSideSlope="5" linSideOffset="0.05" linSideBreak="\#(brk)"/>"#
        }
        clf = [
            ("CLF Log and monCurve", try process("""
                <Log \(io) style="linToLog"><LogParams base="10" logSideSlope="\(0.4 + t / 10)" logSideOffset="0.6" linSideSlope="4" linSideOffset="0.1"/></Log>
                <Exponent \(io) style="monCurveRev"><ExponentParams channel="R" exponent="\(2.4 + t)" offset="0.055"/><ExponentParams channel="G" exponent="2.2" offset="0.099"/><ExponentParams channel="B" exponent="1" offset="0.1"/></Exponent>
                """)),
            ("CLF camera Log", try process("""
                <Log \(io) style="cameraLinToLog">\(camera("R", 0.01))\(camera("G", 0.02 + t / 100))</Log>
                <Log \(io) style="cameraLogToLin">\(camera("R", 0.01))\(camera("G", 0.02))</Log>
                """)),
            ("CLF Exponent styles", try process("""
                <Exponent \(io) style="basicMirrorFwd"><ExponentParams exponent="\(2.2 - t / 2)"/></Exponent>
                <Exponent \(io) style="basicPassThruRev"><ExponentParams channel="R" exponent="1.8"/><ExponentParams channel="G" exponent="1"/><ExponentParams channel="B" exponent="2.6"/></Exponent>
                <Exponent \(io) style="monCurveMirrorFwd"><ExponentParams exponent="2.4" offset="\(0.055 + t / 50)"/></Exponent>
                <Exponent \(io) style="basicFwd"><ExponentParams exponent="1.1"/></Exponent>
                """)),
            ("CLF Range and log styles", try process("""
                <Range \(io)><minInValue>\(0.001 + t / 1000)</minInValue><minOutValue>\(0.001 + t / 1000)</minOutValue></Range>
                <Log \(io) style="log10"/>
                <Range \(io)><maxInValue>\(1 - t / 10)</maxInValue><maxOutValue>\(1 - t / 10)</maxOutValue></Range>
                <Log \(io) style="antiLog2"/>
                <Log \(io) style="antiLog10"/>
                <Log \(io) style="log2"/>
                """))
        ]
        // The fused compiler folds an inverse pair in adjacent stages; the uber kernel evaluates both.
        clfInversePair = try process("""
            <Log \(io) style="log10"/>
            <Log \(io) style="antiLog10"/>
            <Log \(io) style="log2"/>
            <Log \(io) style="antiLog2"/>
            """)

        let extra = resize ? 1 : 0
        func periodic(_ count: Int, _ y: (Int) -> Double) throws -> PeriodicHueSpline {
            try PeriodicHueSpline(points: (0..<count).map { SIMD2(10 + Double($0) * 340 / Double(count), y($0)) })
        }
        func monotone(_ count: Int, _ y: (Int) -> Double) throws -> MonotoneSpline {
            try MonotoneSpline(points: (0..<count).map { SIMD2(Double($0) / Double(count - 1), y($0)) })
        }
        let shift = { (i: Int) in 8 * sin(Double(i) * 1.3) + 4 * t }
        let gain = { (i: Int) in 1 + 0.12 * sin(Double(i) * 1.7 + 0.4) + t / 20 }
        let offset = { (i: Int) in 0.01 * cos(Double(i) * 2.1) - t / 200 }
        hue = [
            ("hue curves all Rec.709", try HueCurves(
                primaries: .rec709, hueVsHue: periodic(3 + extra, shift), hueVsSaturation: periodic(5 + extra, gain),
                hueVsLuma: periodic(2 + extra, offset), lumaVsSaturation: monotone(4 + extra, gain),
                saturationVsSaturation: monotone(6 + extra, gain))),
            ("hue vs saturation Rec.2020", try HueCurves(primaries: .rec2020, hueVsSaturation: periodic(3 + extra, gain))),
            ("hue vs hue 32 points Rec.2020", try HueCurves(
                primaries: .rec2020, hueVsHue: periodic(32 - extra, shift), saturationVsSaturation: monotone(2 + extra, gain))),
            ("luma vs saturation Rec.709", try HueCurves(primaries: .rec709, lumaVsSaturation: monotone(3 + extra, gain))),
            ("hue vs luma Rec.2020", try HueCurves(primaries: .rec2020, hueVsLuma: periodic(7 + extra, offset)))
        ]
        let window = Qualifier.Window(center: 140 + 40 * t, width: 60, softness: 20)
        qualifiedHue = try QualifiedGrade(
            qualifier: Qualifier(space: .oklch(.rec2020), hue: window), stages: [.hueCurves(hue[0].1)], exportsMatte: false)
    }

    var lookups: [(String, FloatLookupTable)] {
        [("shaper with scaled domains", shaper), ("cube trilinear", cubeTrilinear), ("cube tetrahedral", cubeTetrahedral)]
    }

    /// Named plans for every structure.
    var cases: [(String, [TransformStage])] {
        var result: [(String, [TransformStage])] = [
            (".cube shaper and cube", cubeLook.stages), (".cube tetrahedral", cubeLookTetrahedral.stages)
        ]
        result += lookups.map { ($0.0, [.floatLookup($0.1)]) }
        result += clf.map { ($0.0, $0.1.stages) }
        result += hue.map { ($0.0, [.hueCurves($0.1)]) }
        result.append(("qualified hue curves", [.qualifiedGrade(qualifiedHue)]))
        return result
    }
}

/// Straight RGB the grading stages see: a neutral ramp with negative and super-white values, saturated colors at
/// several levels, and seeded random colors.
private func gradingSamples() -> [SIMD4<Float>] {
    var samples = (0...40).map { SIMD4<Float>(repeating: Float($0) / 32 - 0.0625) }
    let hues: [SIMD3<Float>] = [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [0.1, 0.8, 0.15]]
    for hue in hues {
        for level: Float in [0.05, 0.18, 0.5, 0.9, 1.5] {
            for mix: Float in [0.2, 0.6, 1] { samples.append(SIMD4(level * (mix * hue + (1 - mix) * 0.5), 1)) }
        }
    }
    var state: UInt64 = 0x5EED_0B0E
    for _ in 0..<256 {
        func next() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(state >> 40) / Float(1 << 24)
        }
        samples.append(SIMD4(next() * 1.3 - 0.1, next() * 1.3 - 0.1, next() * 1.3 - 0.1, 1))
    }
    return samples
}

private struct CPUError: CustomStringConvertible {
    var absolute = 0.0
    var relative = 0.0

    /// Absolute error where |reference| < 1, relative error at or above.
    mutating func add(_ value: SIMD3<Double>, _ reference: SIMD3<Double>) {
        for lane in 0..<3 {
            let error = abs(value[lane] - reference[lane])
            if abs(reference[lane]) >= 1 { relative = max(relative, error / abs(reference[lane])) }
            else { absolute = max(absolute, error) }
        }
    }

    var description: String { "absolute \(absolute) below 1, relative \(relative) at or above" }
}

private struct PresetError: CustomStringConvertible {
    var codes = 0.0
    var codesP99 = 0.0
    var relative = 0.0
    var absolute = 0.0
    var description: String {
        "12-bit codes max \(codes) p99 \(codesP99), EDR relative \(relative) above 1% of peak, absolute \(absolute) below"
    }
}

/// The preset budgets of the fused kernel in docs/rendering.md: 0.5 of a 12-bit code (p99 0.05) for BT.1886, 0.25
/// for PQ, and 4e-4 relative above 1% of the 1000 cd/m² peak for EDR.
private func presetError(_ gpu: [SIMD3<Double>], _ cpu: [SIMD3<Double>], _ display: ColorPipeline.PresetDisplay) -> PresetError {
    var e = PresetError()
    switch display {
    case .rec709BT1886, .rec2100PQ1000:
        let codes = zip(gpu, cpu).flatMap { g, c -> [Double] in (0..<3).map { (i: Int) -> Double in abs(g[i] - c[i]) * 4095 } }.sorted()
        e.codes = codes.last ?? 0
        e.codesP99 = codes.isEmpty ? 0 : codes[Int(ceil(Double(codes.count) * 0.99)) - 1]
    case .displayP3EDR:
        let floor = 0.01 * 1000 / ColorPipeline.edrSDRWhite()
        for (g, c) in zip(gpu, cpu) {
            for i in 0..<3 {
                let error = abs(g[i] - c[i])
                if abs(c[i]) >= floor { e.relative = max(e.relative, error / abs(c[i])) } else { e.absolute = max(e.absolute, error) }
            }
        }
    }
    return e
}

private func presetWithinBudget(_ e: PresetError, _ display: ColorPipeline.PresetDisplay) -> Bool {
    switch display {
    case .rec709BT1886: e.codes < 0.5 && e.codesP99 < 0.05
    case .rec2100PQ1000: e.codes < 0.25 && e.codesP99 < 0.05
    case .displayP3EDR: e.relative < 4e-4 && e.absolute < 2e-5
    }
}

/// A 10-bit 4:2:2 narrow-range BT.709-matrix frame of seeded codes (S-Log3 black and super-white included), with
/// the CPU planes for `VideoSourceFetch`.
private func logFrame(
    _ gpu: GPU, width: Int, height: Int
) throws -> (source: VideoSourceDescriptor, planes: [VideoSourcePlane], y: any MTLTexture, cbcr: any MTLTexture) {
    let signal = VideoSignalDescription(primaries: .unspecified, transfer: .unspecified, matrix: .bt709, range: .narrow,
                                        chromaLocation: .left)
    let source = try VideoSourceDescriptor(
        pixelFormat: 0, width: width, height: height, layout: .biPlanarYCbCr, chroma: .yuv422, packing: .msbPacked(bits: 10),
        signal: signal, hasAlpha: false)
    var state: UInt64 = 0xF00D
    func code(_ low: Int, _ high: Int) -> UInt16 {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt16(low + Int(state >> 33) % (high - low + 1)) << 6
    }
    let chroma = source.planes[1]
    let y = (0..<(width * height)).map { _ in code(64, 940) }
    let c = (0..<(chroma.width * chroma.height * 2)).map { _ in code(64, 960) }
    let planes = [try VideoSourcePlane(width: width, height: height, components: 1, uInt16: y),
                  try VideoSourcePlane(width: chroma.width, height: chroma.height, components: 2, uInt16: c)]
    let pairs = stride(from: 0, to: c.count, by: 2).map { SIMD2(c[$0], c[$0 + 1]) }
    return (source, planes, try gpu.texture(.r16Unorm, width: width, height: height, data: y),
            try gpu.texture(.rg16Unorm, width: chroma.width, height: chroma.height, data: pairs))
}

private extension SIMD4 {
    var xyz: SIMD3<Scalar> { SIMD3(x, y, z) }
}

private extension TransformStage {
    var floatLookupTable: FloatLookupTable? { if case .floatLookup(let table) = self { table } else { nil } }
}

private func rgbaSource(width: Int) throws -> VideoSourceDescriptor {
    try VideoSourceDescriptor(
        pixelFormat: 0, width: width, height: 1, layout: .interleavedRGBA, chroma: .yuv444, packing: .normalizedFloat,
        signal: .init(primaries: .bt709, transfer: .linear, matrix: .identity, range: .full), hasAlpha: true)
}

private func ycbcrSource(
    width: Int, height: Int, chroma: VideoChromaSampling = .yuv420, matrix: CICPMatrixCoefficients = .bt2020NonConstant
) throws -> VideoSourceDescriptor {
    try VideoSourceDescriptor(
        pixelFormat: 0, width: width, height: height, layout: .biPlanarYCbCr, chroma: chroma, packing: .msbPacked(bits: 10),
        signal: .init(primaries: .bt2020, transfer: .pq, matrix: matrix, range: .narrow, chromaLocation: .center), hasAlpha: false)
}

private func pqFrame(
    _ gpu: GPU, width: Int, height: Int
) throws -> (source: VideoSourceDescriptor, y: any MTLTexture, cbcr: any MTLTexture) {
    let source = try ycbcrSource(width: width, height: height)
    let chroma = source.planes[1]
    // Synthetic varying luma and chroma in 10-bit narrow-range signal, left-justified as in SamplePacking.
    let lumaWords = (0..<(width * height)).map { UInt16(320 + (($0 % width) + ($0 / width) * 3) % 128) << 6 }
    let chromaWords: [SIMD2<UInt16>] = (0..<(chroma.width * chroma.height)).map {
        SIMD2(UInt16(500 + $0 % 23) << 6, UInt16(500 + ($0 / chroma.width + $0) % 17) << 6)
    }
    return (source, try gpu.texture(.r16Unorm, width: width, height: height, data: lumaWords),
            try gpu.texture(.rg16Unorm, width: chroma.width, height: chroma.height, data: chromaWords))
}

private func pqToRec709() throws -> (TransformPlan, RGBEncoding) {
    // Primaries from WorkingSpaces.swift (ITU-R BT.2020 and BT.709); zero-black BT.1886 as in docs/video.md.
    // Choose 100 cd/m² for the synthetic SDR display. This fixture applies no tone mapping.
    let source = try RGBEncoding(
        red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046),
        tone: GrayEncoding(transfer: .pq, referenceWhite: .candelasPerSquareMetre(100)))
    let display = try RGBEncoding(
        red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06),
        tone: GrayEncoding(transfer: .gamma(2.4), referenceWhite: .candelasPerSquareMetre(100)))
    return (try EncodingConversion(from: source, to: display).transformPlan(), display)
}

#if !DEBUG
/// Compiles synchronously with the video compile options.
private func compile(_ source: String, function: String, device: any MTLDevice) throws -> any MTLComputePipelineState {
    let library = try device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
    return try device.makeComputePipelineState(function: try #require(library.makeFunction(name: function)))
}

private func hardwareModel() -> String? {
    var size = 0
    guard sysctlbyname("hw.model", nil, &size, nil, 0) == 0, size > 0 else { return nil }
    var buffer = [CChar](repeating: 0, count: size)
    guard sysctlbyname("hw.model", &buffer, &size, nil, 0) == 0, size <= buffer.count else { return nil }
    return String(decoding: buffer.prefix { $0 != 0 }.map(UInt8.init(bitPattern:)), as: UTF8.self)
}
#endif
