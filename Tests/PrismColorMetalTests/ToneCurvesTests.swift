import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite struct ToneCurvesTests {
    @Test func knotsAndSegmentMonotonicity() throws {
        let sets: [[SIMD2<Double>]] = [
            [SIMD2(-2, -1), SIMD2(-0.2, 0), SIMD2(0.01, 0.001), SIMD2(0.25, 0.001),
             SIMD2(0.5, 0.002), SIMD2(1, 4)],
            [SIMD2(0, 0), SIMD2(1, 8), SIMD2(2, 9), SIMD2(2.25, 9), SIMD2(3, -2), SIMD2(4, 4)],
            [SIMD2(-1, 4), SIMD2(0, 3.999), SIMD2(0.1, 0), SIMD2(1, -2)]
        ]
        for points in sets {
            let spline = try MonotoneSpline(points: points)
            for point in points {
                #expect(spline.evaluate(point.x).bitPattern == point.y.bitPattern)
            }
            for (a, b) in zip(points, points.dropFirst()) {
                var previous = a.y
                for i in 1..<1024 {
                    let x = a.x + (b.x - a.x) * (Double(i) / 1024)
                    let y = spline.evaluate(x)
                    #expect((min(a.y, b.y)...max(a.y, b.y)).contains(y))
                    #expect(a.y <= b.y ? previous <= y : previous >= y)
                    previous = y
                }
            }
        }
    }

    @Test func extrapolationAndKnotSlopesAreContinuous() throws {
        let points = [SIMD2(-0.5, -0.25), SIMD2(0, 0), SIMD2(0.5, 0.25), SIMD2(1, 2)]
        let spline = try MonotoneSpline(points: points)
        let step = 0x1p-22
        for (i, point) in points.enumerated() {
            let below = spline.evaluate(point.x - step), above = spline.evaluate(point.x + step)
            let left = (point.y - below) / step, right = (above - point.y) / step
            // Difference quotients approach the common tangent within O(step).
            #expect(abs(left - spline.tangents[i]) < 3e-6)
            #expect(abs(right - spline.tangents[i]) < 3e-6)
        }
        #expect(spline.evaluate(-2) == -1)
        #expect(spline.evaluate(3) == 9)
        let plateau = try MonotoneSpline(points: [SIMD2(0, 2), SIMD2(1, 2), SIMD2(2, 3)])
        #expect(plateau.evaluate(-Double.greatestFiniteMagnitude) == 2)
    }

    @Test func identityAndAlphaAreBitExact() throws {
        let identity = try MonotoneSpline(points: [SIMD2(-1, -1), SIMD2(0.31, 0.31), SIMD2(1, 1)])
        let stage = try ToneCurves(master: identity, red: identity, green: identity, blue: identity, luma: identity)
        let plan = try TransformPlan(inputs: 3, stages: [.toneCurves(stage)])
        let inputs: [SIMD4<Float>] = [
            SIMD4(-0.0, 0.0, 0.25, -0.0), SIMD4(-5, 0.31, 16, 0.375),
            SIMD4(Float.leastNonzeroMagnitude, -Float.leastNonzeroMagnitude, Float.greatestFiniteMagnitude, 1)
        ]
        let results = try render(plan, input: inputs)
        for (input, result) in zip(inputs, results) {
            let rgb = stage.evaluateFloat(SIMD3(input.x, input.y, input.z))
            let double = try plan.referenceEvaluate(SIMD4<Double>(input))
            for lane in 0..<3 {
                #expect(rgb[lane].bitPattern == input[lane].bitPattern)
                #expect(double[lane].bitPattern == Double(input[lane]).bitPattern)
            }
            for lane in 0..<4 { #expect(result[lane].bitPattern == input[lane].bitPattern) }
        }
        let empty = try ToneCurves()
        let input = SIMD3(-0.0, 1.0, -Double.greatestFiniteMagnitude)
        #expect(empty.evaluate(input).x.bitPattern == input.x.bitPattern)
    }

    @Test func lumaPreservesChromaticityAndBypassesNonpositiveLuminance() throws {
        let curve = try MonotoneSpline(points: [SIMD2(0, 0.125), SIMD2(0.5, 0.75), SIMD2(1, 1)])
        let stage = try ToneCurves(luma: curve)
        let rgb = SIMD3(0.125, 0.25, 0.75)
        let adjusted = stage.evaluate(rgb)
        #expect(adjusted != rgb)
        #expect(abs(simd_dot(adjusted, stage.luminanceWeights) - curve.evaluate(simd_dot(rgb, stage.luminanceWeights))) < 1e-15)
        func xy(_ rgb: SIMD3<Double>) -> SIMD2<Double> {
            // Linear Rec.709 RGB → XYZ D65. Chromaticity divides by X + Y + Z.
            let x = simd_dot(rgb, SIMD3(0.4124, 0.3576, 0.1805))
            let y = simd_dot(rgb, ZoneMasks.rec709Luminance)
            let z = simd_dot(rgb, SIMD3(0.0193, 0.1192, 0.9505))
            return SIMD2(x, y) / (x + y + z)
        }
        #expect(simd_reduce_max(abs(xy(rgb) - xy(adjusted))) < 1e-15)

        let custom = try ToneCurves(luma: curve, luminanceWeights: SIMD3(0.5, 0.5, 0))
        let plan = try TransformPlan(inputs: 3, stages: [.toneCurves(custom)])
        let samples: [SIMD4<Float>] = [
            SIMD4(-0.0, 0, 0.5, 1), SIMD4(-1, 1, 0.75, 1), SIMD4(-1, 0.5, 2, 1)
        ]
        let results = try render(plan, input: samples)
        for (input, result) in zip(samples, results) {
            let expected = try plan.referenceEvaluate(SIMD4<Double>(input))
            for lane in 0..<4 {
                #expect(expected[lane].bitPattern == Double(input[lane]).bitPattern)
                #expect(result[lane].bitPattern == input[lane].bitPattern)
            }
        }
        let positive = SIMD3(0.25, 0.5, 0.75)
        let y = 0.375
        #expect(custom.evaluate(positive) == positive * (curve.evaluate(y) / y))
    }

    @Test func finiteExtremes() throws {
        let curve = try MonotoneSpline(points: [SIMD2(0, 0.5), SIMD2(1, 2.5)])
        let stage = try ToneCurves(luma: curve, luminanceWeights: SIMD3(1, 0, 0))
        let limit = Double.greatestFiniteMagnitude
        #expect(curve.evaluate(limit) == limit)
        #expect(curve.evaluate(-limit) == -limit)
        #expect(stage.evaluate(SIMD3(limit, -limit, 0)) == SIMD3(limit, -limit, 0))
        let limited = stage.evaluate(SIMD3(1, limit, 0))
        #expect(abs(limited.x - 1) <= Double.ulpOfOne)
        #expect(limited.y == limit && limited.z == 0)
        #expect(stage.evaluate(SIMD3(Double.leastNonzeroMagnitude, 0, 0)) == SIMD3(0.5, 0, 0))

        let floatLimit = Float.greatestFiniteMagnitude
        let plan = try TransformPlan(inputs: 3, stages: [.toneCurves(stage)])
        let inputs = [SIMD4<Float>(1, floatLimit, 0, 1),
                      SIMD4<Float>(Float.leastNormalMagnitude, 0, 0, 1),
                      SIMD4<Float>(floatLimit, -floatLimit, 0, 1)]
        let results = try render(plan, input: inputs)
        for (input, result) in zip(inputs, results) {
            #expect((0..<4).allSatisfy { result[$0].isFinite })
            #expect(result.z == 0)
            #expect(result.w == input.w)
        }
        #expect(results[1].x == 0.5)
    }

    @Test func editsKeepSourceAndUpdateCoefficients() throws {
        let identity = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(0.25, 0.25), SIMD2(1, 1)])
        let edited = try MonotoneSpline(points: [SIMD2(-0.25, 0), SIMD2(0.5, 0.65), SIMD2(1.25, 1)])
        func program(_ curves: ToneCurves) throws -> MetalProgram {
            let prefix = TransformStage.sampled(channel: 0, samples: [0, 1])
            return try MetalProgram(TransformPlan(inputs: 3, stages: [prefix, .toneCurves(curves)]))
        }
        let a = try program(ToneCurves(master: identity, luma: edited))
        let b = try program(ToneCurves(master: edited, luma: identity, luminanceWeights: ZoneMasks.rec2020Luminance))
        #expect(a.source == b.source)
        #expect(a.coefficients != b.coefficients)
        #expect(a.coefficients == [0, 1] + identity.metalCoefficients
                + [0.2126, 0.7152, 0.0722] + edited.metalCoefficients)
        let short = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(1, 1)])
        #expect(try program(ToneCurves(master: short, luma: edited)).source != a.source)
        #expect(try program(ToneCurves(red: identity, luma: edited)).source != a.source)
        #expect(throws: ColorError.self) {
            try ToneCurves(master: identity).metalStatements(base: MetalStageEmitter.maximumCoefficients)
        }
    }

    @Test func rejectsInvalidPointsAndWeights() {
        let badPoints: [[SIMD2<Double>]] = [
            [], [SIMD2(0, 0)], [SIMD2(1, 1), SIMD2(0, 0)], [SIMD2(1, 0), SIMD2(1, 1)],
            [SIMD2(0, 0), SIMD2(.infinity, 1)], [SIMD2(0, .nan), SIMD2(1, 1)],
            [SIMD2(1, 0), SIMD2(Double(1).nextUp, 1)],
            [SIMD2(0, 0), SIMD2(Double(Float.leastNormalMagnitude), 10)],
            (0...GradingCurveLimits.maximumControlPoints).map { SIMD2(Double($0), Double($0)) }
        ]
        for points in badPoints {
            #expect(throws: ColorError.self) { try MonotoneSpline(points: points) }
        }
        for weights: SIMD3<Double> in [.zero, SIMD3(.nan, 0, 1), SIMD3(1, -0.1, 0), SIMD3(2, 0, 0)] {
            #expect(throws: ColorError.self) { try ToneCurves(luminanceWeights: weights) }
        }
    }

    @Test func metalMatchesDoubleInEncodedUnits() throws {
        let count = GradingCurveLimits.maximumControlPoints
        let master = try MonotoneSpline(points: (0..<count).map { i in
            let x = Double(i) / Double(count - 1)
            return SIMD2(x, x * (0.82 + 0.18 * x))
        })
        let red = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(0.19, 0.25), SIMD2(0.75, 0.71), SIMD2(1, 1)])
        let green = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(0.18, 0.15), SIMD2(1, 0.96)])
        let blue = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(0.08, 0.09), SIMD2(0.47, 0.44), SIMD2(1, 1)])
        let luma = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(0.125, 0.1), SIMD2(0.6, 0.65), SIMD2(1, 1)])
        let stage = try ToneCurves(master: master, red: red, green: green, blue: blue, luma: luma)
        let plan = try TransformPlan(inputs: 3, stages: [.toneCurves(stage)])
        let levels: [Float] = [-0.125, -0.05, 0, 0.0001, 0.008, 0.05, 0.125, 0.18, 0.25, 0.5, 0.75, 1, 1.125]
        let patches = levels.flatMap { r in
            levels.flatMap { g in levels.map { b in SIMD4(r, g, b, 0.375) } }
        }
        let ramp = (0...4096).map { i -> SIMD4<Float> in
            let x = Float(i) / 4096
            return SIMD4(x, x, x, 0.5)
        }
        let samples = patches + ramp
        let results = try render(plan, input: samples)
        var maxCodes = 0.0
        for (input, result) in zip(samples, results) {
            let expected = try plan.referenceEvaluate(SIMD4<Double>(input))
            let error = simd_reduce_max(abs(SIMD4<Double>(result) - expected))
            #expect(error.isFinite)
            #expect(result.w.bitPattern == input.w.bitPattern)
            maxCodes = max(maxCodes, error * 4095)
        }
        print("Tone curves Metal maximum error in 12-bit code values: \(maxCodes)")
        // The sweep measures 0.00149 of a 12-bit code. Allow headroom for Float32 knot rounding
        // and its accumulation through the master, channel and luma curves.
        #expect(maxCodes <= 0.01)
    }

    @Test func frozenV1AndOrderedPipelineOperations() throws {
        // The radius-three projection limits the first segment's (1, 5) tangent pair.
        // At the midpoint, Hermite adds one eighth of the tangent difference to the mean ordinate.
        let limited = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(1, 1), SIMD2(2, 10)], behavior: .v1)
        #expect(abs(limited.evaluate(0.5) - 0.20582579729272393) <= 2e-16)
        #expect(abs(limited.evaluate(1.5) - 4.742717753384095) <= 1e-15)

        func line(_ y0: Double, _ y1: Double) throws -> MonotoneSpline {
            try MonotoneSpline(points: [SIMD2(0, y0), SIMD2(1, y1)])
        }
        let curves = try ToneCurves(master: line(0, 2), red: line(0.125, 1.125), green: line(0, 0.5),
                                    blue: line(-0.25, 0.75), luma: line(0, 1.25), behavior: .v1)
        let trim = try ToneCurves(master: line(0, 0.5))
        let rgb = SIMD3(0.25, 0.5, 0.75)
        let expected = SIMD3(0.78125, 0.625, 1.5625)
        #expect(simd_reduce_max(abs(curves.evaluate(rgb) - expected)) < 4e-16)
        let encoding = ColorPipeline.acesCG
        let pipeline = try ColorPipeline(source: .scene(encoding), workingSpace: encoding,
                                         looks: .init(operations: [
                                             .init(stages: [.toneCurves(curves)], in: encoding),
                                             .init(stages: [.toneCurves(trim)], in: nil)
                                         ]), view: .bypass, display: .export(encoding))
        let input = SIMD4(rgb, 0.375)
        let fixture = SIMD4(expected * 0.5, 0.375)
        let cpu = try pipeline.plan.referenceEvaluate(input)
        let gpu = try #require(render(pipeline.plan, input: [SIMD4<Float>(input)]).first)
        #expect(simd_reduce_max(abs(cpu - fixture)) < 4e-16)
        #expect(simd_reduce_max(abs(SIMD4<Double>(gpu) - fixture)) <= 1e-7)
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
