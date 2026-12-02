import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite struct HueCurvesTests {
    @Test func flatCurvesAndAlphaAreBitExact() throws {
        let zero = try constantHue(0), one = try constantHue(1)
        let gain = try MonotoneSpline(points: [SIMD2(0, 1), SIMD2(1, 1)])
        let stages = [
            try HueCurves(),
            try HueCurves(hueVsHue: zero, hueVsSaturation: one, hueVsLuma: zero,
                         lumaVsSaturation: gain, saturationVsSaturation: gain)
        ]
        let inputs: [SIMD4<Float>] = [
            SIMD4(-0.0, 0, 0.25, -0.0), SIMD4(-5, 0.31, 16, 0.375),
            SIMD4(Float.leastNonzeroMagnitude, -Float.leastNonzeroMagnitude, Float.greatestFiniteMagnitude, 1)
        ]
        for stage in stages {
            let plan = try TransformPlan(inputs: 3, stages: [.hueCurves(stage)])
            for (input, output) in zip(inputs, try render(plan, input: inputs)) {
                let double = try plan.referenceEvaluate(SIMD4<Double>(input))
                for lane in 0..<4 {
                    #expect(double[lane].bitPattern == Double(input[lane]).bitPattern)
                    #expect(output[lane].bitPattern == input[lane].bitPattern)
                }
            }
        }
    }

    @Test func periodicValueAndSlopeAcrossSeams() throws {
        // Put the seam on a knot in the first case and inside an interval in the second.
        let shape = [SIMD2(0.0, 0.0), SIMD2(25, 2), SIMD2(91, 21), SIMD2(145, 9),
                     SIMD2(228, -14), SIMD2(301, -10), SIMD2(350, -6)]
        var maxSlopeGap = 0.0, maxValueGap = 0.0
        for offset in [0.0, 7] {
            let points = shape.map { $0 + SIMD2(offset, 0) }
            let spline = try PeriodicHueSpline(points: points)
            for knot in points {
                #expect(spline.evaluate(knot.x) == knot.y)
                #expect(spline.evaluate(knot.x - 1080) == knot.y)
                #expect(spline.evaluate(knot.x + 1440) == knot.y)
            }
            let step = 1e-5
            for seam in [0, 360, points[0].x, points[1].x, points[3].x, points[4].x] {
                let left = spline.evaluate(seam - step), center = spline.evaluate(seam)
                let right = spline.evaluate(seam + step)
                maxValueGap = max(maxValueGap, abs(right - left))
                maxSlopeGap = max(maxSlopeGap, abs((right - center) / step - (center - left) / step))
            }
            #expect(spline.evaluate(0) == spline.evaluate(360))
        }
        print("Hue spline seam value gap: \(maxValueGap) degrees, slope gap: \(maxSlopeGap) degrees per degree")
        // At a 1e-5-degree step, the measured value gap is 1.4e-5 degrees and slope gap is 1.22e-6.
        #expect(maxValueGap < 2e-5)
        #expect(maxSlopeGap < 5e-6)
    }

    @Test func hueShiftAndChromaGainsInOrder() throws {
        let hue = try PeriodicHueSpline(points: [SIMD2(0, -10), SIMD2(75, 30), SIMD2(155, 18), SIMD2(289, -20)])
        let hueGain = try PeriodicHueSpline(points: [SIMD2(75, 1.1), SIMD2(105, 1.25), SIMD2(190, 1)])
        let hueLightness = try PeriodicHueSpline(points: [SIMD2(75, 0.04), SIMD2(105, 0.08), SIMD2(187, -0.02)])
        let lightnessGain = try MonotoneSpline(points: [SIMD2(0, 0.9), SIMD2(0.7, 1.2), SIMD2(1, 1.4)])
        let chromaGain = try MonotoneSpline(points: [SIMD2(0, 1.3), SIMD2(0.6, 0.8), SIMD2(1, 0.6)])
        var maxHueError = 0.0, maxLightnessError = 0.0, maxChromaError = 0.0
        for primaries: OKLabPrimaries in [.rec709, .rec2020] {
            let stage = try HueCurves(primaries: primaries, hueVsHue: hue, hueVsSaturation: hueGain,
                                      hueVsLuma: hueLightness, lumaVsSaturation: lightnessGain,
                                      saturationVsSaturation: chromaGain)
            let inverse = GradingSpaceConversion(.oklch(primaries), inverse: true)
            let forward = GradingSpaceConversion(.oklch(primaries))
            let input = inverse.evaluate(SIMD3(0.62, 0.16, 75))
            let adjusted = forward.evaluate(stage.evaluate(input))
            // At 105°, L rises to 0.7 and C to 0.2. L's gain makes C = 0.24,
            // so the final gain reads 0.24 / 0.4 = 0.6 and yields C = 0.192.
            maxLightnessError = max(maxLightnessError, abs(adjusted.x - 0.7))
            maxChromaError = max(maxChromaError, abs(adjusted.y - 0.192))
            maxHueError = max(maxHueError, abs(adjusted.z - 105))

            let shiftOnly = try HueCurves(primaries: primaries, hueVsHue: hue)
            for degrees in [0.25, 20, 75, 124, 180, 297, 359.75] {
                let sample = inverse.evaluate(SIMD3(0.62, 0.16, degrees))
                let result = forward.evaluate(shiftOnly.evaluate(sample))
                let difference = (result.z - (degrees + hue.evaluate(degrees))).remainder(dividingBy: 360)
                maxHueError = max(maxHueError, abs(difference))
                maxChromaError = max(maxChromaError, abs(result.y - 0.16))
            }
        }
        print("Hue curve polar errors: \(maxHueError) degrees, \(maxLightnessError) L, \(maxChromaError) C")
        // The Double RGB round trips contribute less than 1e-12 degrees and 1e-15 L and C.
        #expect(maxHueError < 1e-11)
        #expect(maxLightnessError < 1e-14)
        #expect(maxChromaError < 1e-14)
    }

    @Test func neutralBypassAndFade() throws {
        let stages = try [OKLabPrimaries.rec709, .rec2020].map {
            try HueCurves(primaries: $0, hueVsHue: constantHue(70), hueVsSaturation: constantHue(2),
                          hueVsLuma: constantHue(0.25))
        }
        let neutrals = [-8.0, -0.18, -0.0, 0, Double(Float.leastNormalMagnitude), 0.0001, 0.18, 1, 16]
        var maxThresholdStep = 0.0, maxBlackAdjustment = 0.0
        for stage in stages {
            let plan = try TransformPlan(inputs: 3, stages: [.hueCurves(stage)])
            let samples = neutrals.map { SIMD4(Float($0), Float($0), Float($0), 0.375) }
            let inverse = GradingSpaceConversion(.oklch(stage.primaries), inverse: true)
            let nearBlack = inverse.evaluate(SIMD3(0, 1e-9, 230))
            let darkSample = SIMD4(SIMD3<Float>(nearBlack), 0.375)
            let outputs = try render(plan, input: samples + [darkSample])
            for (input, output) in zip(samples, outputs) {
                for lane in 0..<4 { #expect(input[lane].bitPattern == output[lane].bitPattern) }
            }
            for neutral in neutrals {
                let rgb = SIMD3(repeating: neutral)
                let result = stage.evaluate(rgb)
                for lane in 0..<3 { #expect(result[lane].bitPattern == rgb[lane].bitPattern) }
            }

            let darkResult = try #require(outputs.last)
            let cpuAdjustment = simd_reduce_max(abs(stage.evaluate(nearBlack) - nearBlack))
            let gpuAdjustment = simd_reduce_max(abs(SIMD4<Double>(darkResult) - SIMD4<Double>(darkSample)))
            maxBlackAdjustment = max(maxBlackAdjustment, cpuAdjustment, gpuAdjustment)

            let forward = GradingSpaceConversion(.oklab(stage.primaries))
            let lightness = 0.5
            let threshold = lightness * GradingSpace.oklchNeutralChroma
            let below = inverse.evaluate(SIMD3(lightness, 0.999 * threshold, 230))
            let above = inverse.evaluate(SIMD3(lightness, 1.001 * threshold, 230))
            #expect(stage.evaluate(below) == below)
            let step = (stage.evaluate(above) - above) - (stage.evaluate(below) - below)
            maxThresholdStep = max(maxThresholdStep, simd_reduce_max(abs(step)))

            // Halfway through the fade, smoothstep is 0.5 and the lightness offset is 0.125.
            let midpoint = (threshold + lightness * 0.001) * 0.5
            let rgb = inverse.evaluate(SIMD3(lightness, midpoint, 230))
            let output = forward.evaluate(stage.evaluate(rgb))
            #expect(abs(output.x - 0.625) < 1e-12)
            let high = inverse.evaluate(SIMD3(lightness, lightness * 0.0011, 230))
            #expect(abs(forward.evaluate(stage.evaluate(high)).x - 0.75) < 1e-12)
        }
        print("Hue curve net adjustment step across the neutral threshold: \(maxThresholdStep) linear RGB")
        // The induced step across ±0.1% of the threshold measures 5.64e-13 in linear RGB.
        #expect(maxThresholdStep < 1e-11)
        print("Hue curve signed near-black adjustment: \(maxBlackAdjustment) linear RGB")
        #expect(maxBlackAdjustment < 1e-26)
    }

    @Test func editsKeepSourceAndUpdateCoefficients() throws {
        let a = try PeriodicHueSpline(points: [SIMD2(0, 0), SIMD2(58, 0), SIMD2(182, 0)])
        let b = try PeriodicHueSpline(points: [SIMD2(12, 1), SIMD2(99, 80), SIMD2(341, -40)])
        func program(_ stage: HueCurves) throws -> MetalProgram {
            let prefix = TransformStage.sampled(channel: 0, samples: [0, 1])
            return try MetalProgram(TransformPlan(inputs: 3, stages: [prefix, .hueCurves(stage)]))
        }
        let gain = try constantGain(1)
        let movedGain = try MonotoneSpline(points: [SIMD2(-0.2, 1.5), SIMD2(0.8, 0.7)])
        let flat = try program(HueCurves(hueVsHue: a, lumaVsSaturation: gain))
        let edited = try program(HueCurves(hueVsHue: b, lumaVsSaturation: movedGain))
        #expect(flat.source == edited.source)
        #expect(flat.coefficients.count == edited.coefficients.count)
        #expect(flat.coefficients != edited.coefficients)
        #expect(Array(flat.coefficients.prefix(3)) == [0, 1, 1])
        #expect(Array(edited.coefficients.prefix(3)) == [0, 1, 0])
        #expect(try program(HueCurves(hueVsHue: constantHue(1), lumaVsSaturation: movedGain)).source != edited.source)
        #expect(try program(HueCurves(hueVsLuma: b, lumaVsSaturation: movedGain)).source != edited.source)
        #expect(throws: ColorError.self) {
            try HueCurves(hueVsHue: a).metalStatements(base: MetalStageEmitter.maximumCoefficients)
        }
    }

    @Test func rejectsInvalidPointsAndGains() throws {
        let badPoints: [[SIMD2<Double>]] = [
            [], [SIMD2(0, 0)], [SIMD2(-1, 0), SIMD2(100, 1)], [SIMD2(0, 0), SIMD2(360, 1)],
            [SIMD2(0, 0), SIMD2(Double(360).nextDown, 1)], [SIMD2(0, 0), SIMD2(0, 1)],
            [SIMD2(180, 0), SIMD2(100, 1)], [SIMD2(0, 0), SIMD2(100, .infinity)],
            [SIMD2(0, 0), SIMD2(100, .nan)], [SIMD2(0, 0), SIMD2(0.000001, 1)],
            (0...GradingCurveLimits.maximumControlPoints).map { SIMD2(Double($0), 0) }
        ]
        for points in badPoints {
            #expect(throws: ColorError.self) { try PeriodicHueSpline(points: points) }
        }
        let negativeHue = try constantHue(-1)
        let negative = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(1, -1)])
        #expect(throws: ColorError.self) { try HueCurves(hueVsSaturation: negativeHue) }
        #expect(throws: ColorError.self) { try HueCurves(lumaVsSaturation: negative) }
        #expect(throws: ColorError.self) { try HueCurves(saturationVsSaturation: negative) }
    }

    @Test func activeCurvesKeepExtremeFiniteValuesFinite() throws {
        let maxOrdinate = Double(Float.greatestFiniteMagnitude)
        let curves = try HueCurves(primaries: .rec2020, hueVsHue: constantHue(maxOrdinate),
                                   hueVsLuma: constantHue(maxOrdinate), lumaVsSaturation: constantGain(maxOrdinate),
                                   saturationVsSaturation: constantGain(maxOrdinate))
        let plan = try TransformPlan(inputs: 3, stages: [.hueCurves(curves)])
        let limit = Float.greatestFiniteMagnitude
        let samples: [SIMD4<Float>] = [
            SIMD4(-limit, limit, -limit, 0.5), SIMD4(limit, 0, -1, 0.5),
            SIMD4(-0.2, 0.1, 0.5, 0.375), SIMD4(-0.0, 0, 0, 0.5)
        ]
        for (input, output) in zip(samples, try render(plan, input: samples)) {
            let rgb = SIMD3(Double(input.x), Double(input.y), Double(input.z))
            #expect((0..<4).allSatisfy { output[$0].isFinite })
            let result = curves.evaluate(rgb)
            #expect((0..<3).allSatisfy { result[$0].isFinite })
            #expect(output.w == input.w)
        }
        let extremes = [SIMD3(-Double.greatestFiniteMagnitude, 0, Double.greatestFiniteMagnitude),
                        SIMD3(-Double.leastNonzeroMagnitude, Double.leastNonzeroMagnitude, 0)]
        for rgb in extremes {
            let output = curves.evaluate(rgb)
            #expect((0..<3).allSatisfy { output[$0].isFinite })
        }
    }

    @Test func metalMatchesDoubleInLinearLight() throws {
        var maxRelative = 0.0, maxAbsolute = 0.0
        for primaries: OKLabPrimaries in [.rec709, .rec2020] {
            let stage = try sweptCurves(primaries: primaries)
            let plan = try TransformPlan(inputs: 3, stages: [.hueCurves(stage)])
            let levels: [Float] = [-0.5, -0.1, 0, 0.0001, 0.01, 0.18, 0.5, 1, 2, 4]
            var samples = levels.flatMap { r in levels.flatMap { g in levels.map { b in SIMD4(r, g, b, 0.375) } } }
            let inverse = GradingSpaceConversion(.oklch(primaries), inverse: true)
            for hue in stride(from: -0.25, through: 360.0, by: 0.5) {
                for chroma in [0.0, 0.5e-6, 0.5e-5, 0.5e-4, 0.25e-3, 0.5e-3, 0.24] {
                    let rgb = inverse.evaluate(SIMD3(0.5, chroma, hue))
                    samples.append(SIMD4(SIMD3<Float>(rgb), 0.5))
                }
            }
            for (input, output) in zip(samples, try render(plan, input: samples)) {
                let expected = try plan.referenceEvaluate(SIMD4<Double>(input))
                for lane in 0..<3 {
                    let error = abs(expected[lane] - Double(output[lane]))
                    #expect(error.isFinite)
                    if abs(expected[lane]) >= 0.1 {
                        maxRelative = max(maxRelative, error / abs(expected[lane]))
                    } else {
                        maxAbsolute = max(maxAbsolute, error)
                    }
                }
                #expect(input.w.bitPattern == output.w.bitPattern)
            }
        }
        print("Hue curves Metal error: \(maxRelative) relative above 0.1, \(maxAbsolute) absolute below")
        // The near-neutral sweep measures 1.69e-4 relative above the 0.1 floor. The maximum
        // below the floor is 1.54e-6 absolute. Float32 opponent-coordinate cancellation near
        // neutral changes the hue and weight of the hue-indexed adjustments.
        #expect(maxRelative < 4e-4)
        #expect(maxAbsolute < 5e-6)
    }

    @Test func frozenV1PipelineOperation() throws {
        let stage = try sweptCurves(primaries: .rec2020, behavior: .v1)
        let encoding = ColorPipeline.linearRec2020
        let pipeline = try ColorPipeline(source: .scene(encoding), workingSpace: encoding,
                                         looks: .init(operations: [.init(stages: [.hueCurves(stage)], in: encoding)]),
                                         view: .bypass, display: .export(encoding))
        let inputs: [SIMD4<Float>] = [SIMD4(0.25, 0.5, 0.75, 0.375), SIMD4(-0.125, 1.25, 2, 0.5)]
        let fixtures: [SIMD4<Double>] = [
            SIMD4(0.22560329629906256, 0.5163381464181711, 0.8012316773043627, 0.375),
            SIMD4(-0.18837697459772562, 1.2733442062854703, 2.4823360240270658, 0.5)
        ]
        let outputs = try render(pipeline.plan, input: inputs)
        var maxRelative = 0.0
        for ((input, expected), gpu) in zip(zip(inputs, fixtures), outputs) {
            let cpu = try pipeline.plan.referenceEvaluate(SIMD4<Double>(input))
            #expect(simd_reduce_max(abs(cpu - expected)) < 2e-13)
            #expect(stage.evaluate(SIMD3(Double(input.x), Double(input.y), Double(input.z)))
                    == SIMD3(cpu.x, cpu.y, cpu.z))
            #expect(gpu.w.bitPattern == input.w.bitPattern)
            for lane in 0..<3 {
                maxRelative = max(maxRelative, abs(Double(gpu[lane]) - expected[lane]) / abs(expected[lane]))
            }
        }
        print("Hue curve pipeline fixture maximum relative Metal error: \(maxRelative)")
        // Fixture components have magnitude above 0.1 and show at most 1.2e-6 relative error.
        #expect(maxRelative < 4e-6)
    }

    private func constantHue(_ value: Double) throws -> PeriodicHueSpline {
        try PeriodicHueSpline(points: [SIMD2(0, value), SIMD2(180, value)])
    }

    private func constantGain(_ value: Double) throws -> MonotoneSpline {
        try MonotoneSpline(points: [SIMD2(0, value), SIMD2(1, value)])
    }

    private func sweptCurves(primaries: OKLabPrimaries, behavior: VideoBehaviorVersion = .v1) throws -> HueCurves {
        let count = GradingCurveLimits.maximumControlPoints
        let hue = try PeriodicHueSpline(points: (0..<count).map { i in
            let x = Double(i) * 360 / Double(count)
            return SIMD2(x, 9 + 14 * sin(x * .pi / 180) - 2 * cos(x * .pi / 60))
        }, behavior: behavior)
        let hueGain = try PeriodicHueSpline(points: [SIMD2(11, 0.89), SIMD2(65, 1.05), SIMD2(215, 1.11),
                                                    SIMD2(297, 0.95)], behavior: behavior)
        let lightness = try PeriodicHueSpline(points: [SIMD2(0, 0.021), SIMD2(60, -0.031), SIMD2(150, 0.028),
                                                      SIMD2(270, -0.012)], behavior: behavior)
        let lightnessGain = try MonotoneSpline(points: [SIMD2(-0.8, 0.92), SIMD2(0.2, 1.02), SIMD2(1.2, 1.07)],
                                               behavior: behavior)
        let chromaGain = try MonotoneSpline(points: [SIMD2(0, 1.01), SIMD2(0.5, 0.98), SIMD2(1.5, 0.93)],
                                            behavior: behavior)
        return try HueCurves(primaries: primaries, hueVsHue: hue, hueVsSaturation: hueGain, hueVsLuma: lightness,
                             lumaVsSaturation: lightnessGain, saturationVsSaturation: chromaGain, behavior: behavior)
    }

    private func render(_ plan: TransformPlan, input: [SIMD4<Float>]) throws -> [SIMD4<Float>] {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
        let length = input.count * MemoryLayout<SIMD4<Float>>.stride
        let source = try #require(device.makeBuffer(bytes: input, length: length))
        let output = try #require(device.makeBuffer(length: length))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        resources.bindTables(to: encoder)
        encoder.setBuffer(source, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1),
                                threadsPerThreadgroup: .init(width: resources.samples.threadExecutionWidth,
                                                             height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed, "\(String(describing: command.error))")
        let results = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return Array(UnsafeBufferPointer(start: results, count: input.count))
    }
}
