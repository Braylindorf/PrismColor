import Metal
import PrismColorCore
import PrismColorMetal
import simd
import Testing

struct PrimaryGradeTests {
    @Test(arguments: [PrimaryGrade.ContrastMode.sceneLinear, .codeValues])
    func exactIdentity(mode: PrimaryGrade.ContrastMode) throws {
        let grade = try PrimaryGrade(contrastMode: mode, temperatureKelvin: 6504, behavior: .v1)
        let plan = try TransformPlan(inputs: 3, stages: [.primaryGrade(grade)])
        let input: [SIMD4<Float>] = [
            [-0.0, 0.0, 0.18, -0.0],
            [-8, 0.27, 16, 0.375],
            [.greatestFiniteMagnitude, -.greatestFiniteMagnitude, .leastNonzeroMagnitude, 1],
            [-.leastNonzeroMagnitude, .leastNormalMagnitude, -.leastNormalMagnitude, 0.5],
        ]
        let metal = try Self.render(plan, input: input)
        for (sample, output) in zip(input, metal) {
            let rgb = SIMD3(sample.x, sample.y, sample.z)
            let double = grade.evaluate(SIMD3<Double>(rgb))
            let float = grade.evaluateFloat(rgb)
            for lane in 0..<3 {
                #expect(double[lane].bitPattern == Double(rgb[lane]).bitPattern)
                #expect(float[lane].bitPattern == rgb[lane].bitPattern)
            }
            for lane in 0..<4 { #expect(output[lane].bitPattern == sample[lane].bitPattern) }
        }
        let edge = SIMD3<Double>(.greatestFiniteMagnitude, -.leastNonzeroMagnitude, -0.0)
        let result = grade.evaluate(edge)
        for lane in 0..<3 { #expect(result[lane].bitPattern == edge[lane].bitPattern) }
    }

    @Test func exposureIsPowerOfTwo() throws {
        let input = SIMD3<Double>(-0.125, -0.0, 0.183)
        for (stops, scale) in [(-3.0, 0.125), (0, 1), (4, 16)] {
            let grade = try PrimaryGrade(exposureStops: stops)
            let doubles = grade.evaluate(input)
            let floats = grade.evaluateFloat(SIMD3<Float>(input))
            let plan = try TransformPlan(inputs: 3, stages: [.primaryGrade(grade)])
            let metal = try #require(Self.render(plan, input: [SIMD4(SIMD3<Float>(input), 0.375)]).first)
            for lane in 0..<3 {
                #expect(doubles[lane].bitPattern == (input[lane] * scale).bitPattern)
                #expect(floats[lane].bitPattern == (Float(input[lane]) * Float(scale)).bitPattern)
                #expect(metal[lane].bitPattern == floats[lane].bitPattern)
            }
        }
    }

    @Test(arguments: [PrimaryGrade.ContrastMode.sceneLinear, .codeValues])
    func contrastFixesPivotAndKeepsNeutrals(mode: PrimaryGrade.ContrastMode) throws {
        let encoding = mode == .sceneLinear ? ColorPipeline.acesCG : ColorPipeline.acesCCT
        let pivot = 0.1875
        let grade = try PrimaryGrade(encoding: encoding, contrast: 1.45, contrastMode: mode,
                                     pivot: pivot, saturation: 2.2)
        let inputs = [-16.0, -0.18, -0.0, 0.0, 0.01, pivot, 1, 48].map { SIMD3<Double>(repeating: $0) }
        let plan = try TransformPlan(inputs: 3, stages: [.primaryGrade(grade)])
        let metal = try Self.render(plan, input: inputs.map { SIMD4(SIMD3<Float>($0), 1) })
        for (rgb, output) in zip(inputs, metal) {
            let double = grade.evaluate(rgb)
            let float = grade.evaluateFloat(SIMD3<Float>(rgb))
            #expect(double.x == double.y && double.x == double.z)
            #expect(float.x == float.y && float.x == float.z)
            #expect(output.x == output.y && output.x == output.z)
            if rgb.x == pivot || (mode == .sceneLinear && rgb.x == 0) {
                #expect(double.x.bitPattern == rgb.x.bitPattern)
                #expect(float.x.bitPattern == Float(rgb.x).bitPattern)
                #expect(output.x.bitPattern == Float(rgb.x).bitPattern)
            }
        }
        let defaults = try PrimaryGrade(encoding: encoding, contrastMode: mode)
        #expect(defaults.pivot == (mode == .sceneLinear ? 0.18 : 0.4135884024924423))
    }

    @Test func saturationPreservesLuminance() throws {
        let input = SIMD3(-0.5, 0.25, 2.0)
        let weights = SIMD3(0.2126, 0.7152, 0.0722)
        let expected = 0.2169
        for saturation in [0.0, 0.4, 1, 2.2] {
            let grade = try PrimaryGrade(saturation: saturation, luminanceWeights: weights * 2)
            #expect(grade.luminanceWeights == weights)
            let double = grade.evaluate(input)
            #expect(abs(simd_dot(weights, double) - expected) <= 2e-15)
            if saturation == 0 {
                #expect(double.x == double.y && double.x == double.z)
            }
        }
        let acesCG = try PrimaryGrade(encoding: ColorPipeline.acesCG)
        // Native AP1 luminance calculated from the Academy ACEScg specification's Table 1.
        let ap1 = SIMD3(0.2722287168, 0.6740817658, 0.0536895174)
        #expect(simd_length(acesCG.luminanceWeights - ap1) <= 1e-10)
    }

    @Test func whiteBalanceMapsNativeWhiteToDaylight() throws {
        let samples: [(Double, Chromaticity)] = [
            (4000, .init(0.382343625, 0.38376626101557815)),
            (7000, .init(0.3053574314868805, 0.32164634547455223)),
            (9000, .init(0.2852645267489712, 0.2995816411056038)),
            (25000, .init(0.2498536704, 0.2547994642109445)),
        ]
        var worst = [0.0, 0.0]
        for encoding in [ColorPipeline.linearRec2020, ColorPipeline.acesCG] {
            let basis = Self.nativeXYZ(encoding)
            let identity = try PrimaryGrade(encoding: encoding)
            let sameWhite = try PrimaryGrade(encoding: encoding, temperatureKelvin: identity.sourceTemperatureKelvin)
            let input = SIMD3(-0.1, -0.0, 2)
            let result = sameWhite.evaluate(input)
            for lane in 0..<3 { #expect(result[lane].bitPattern == input[lane].bitPattern) }

            for (kelvin, expected) in samples {
                let grade = try PrimaryGrade(encoding: encoding, temperatureKelvin: kelvin)
                let xyz = basis * grade.evaluate(SIMD3(repeating: 1))
                #expect(abs(xyz.y - 1) <= 2e-15)
                let plan = try TransformPlan(inputs: 3, stages: [.primaryGrade(grade)])
                let metal = try #require(Self.render(plan, input: [[1, 1, 1, 0.375]]).first)
                let metalXYZ = basis * SIMD3<Double>(Double(metal.x), Double(metal.y), Double(metal.z))
                let targetUV = Self.uv(expected.xyz(), vFactor: 9)
                for (backend, result) in [xyz, metalXYZ].enumerated() {
                    worst[backend] = max(worst[backend], simd_length(Self.uv(result, vFactor: 9) - targetUV))
                }
            }
        }
        print("Primary grade white-balance (Double, Metal) max Δu′v′: \(worst)")
        // CIE 1976 chromaticity distance. Independent basis and daylight fixtures differ by a few Double ulps.
        #expect(worst[0] <= 1e-14)
        #expect(worst[1] <= 1e-7)
    }

    @Test func tintFollowsNormalInCIE1960() throws {
        let encoding = ColorPipeline.acesCG
        let basis = Self.nativeXYZ(encoding)
        let before = Chromaticity(0.2852718832001166, 0.29959016275071176)
        let after = Chromaticity(0.28525717230822667, 0.29957312146475457)
        let tangent = simd_normalize(Self.uv(after.xyz(), vFactor: 6) - Self.uv(before.xyz(), vFactor: 6))
        let white = SIMD3<Double>(repeating: 1)
        let base = try PrimaryGrade(encoding: encoding, temperatureKelvin: 9000)
        let uv = Self.uv(basis * base.evaluate(white), vFactor: 6)
        for tint in [-3.0, 3] {
            let grade = try PrimaryGrade(encoding: encoding, temperatureKelvin: 9000, tint: tint)
            let shift = Self.uv(basis * grade.evaluate(white), vFactor: 6) - uv
            // Estimate the normal independently using daylight samples ±1 K from the target.
            #expect(abs(simd_dot(shift, tangent)) <= 1e-10)
            #expect(abs(simd_length(shift) - 0.003) <= 2e-15)
            #expect((shift.y > 0) == (tint > 0))
        }
    }

    @Test func frozenV1Fixtures() throws {
        let input = SIMD3(-0.125, 0.2, 1.5)
        let offsets = SIMD3(0.015, -0.025, 0.035)
        // Evaluate the signed power about the pivot and the weighted luma blend in decimal
        // with 60 digits before rounding the results to Double.
        let linear = try PrimaryGrade(exposureStops: 0.75, contrast: 1.3, saturation: 0.65,
                                      luminanceWeights: [0.2126, 0.7152, 0.0722],
                                      offset: offsets, masterOffset: -0.01, behavior: .v1)
        let encoded = try PrimaryGrade(encoding: ColorPipeline.acesCCT, contrast: 0.7, contrastMode: .codeValues,
                                       pivot: 0.4, saturation: 1.45, luminanceWeights: [0.25, 0.5, 0.25],
                                       offset: offsets, masterOffset: -0.01, behavior: .v1)
        let linearExpected = SIMD3(0.08776989457517624, 0.4546682619784954, 3.871311720262595)
        let codeExpected = SIMD3(-0.14165625, 0.14821875, 1.52771875)
        // Apply the CAT02 adaptation in XYZ before the other four controls, using the
        // published ACEScg primaries and CIE D-series chromaticity at 8300 K.
        let balanced = try PrimaryGrade(encoding: ColorPipeline.acesCG, exposureStops: 0.75, contrast: 1.3,
                                        saturation: 0.65, luminanceWeights: [0.2126, 0.7152, 0.0722],
                                        temperatureKelvin: 8300, offset: offsets, masterOffset: -0.01)
        let balancedExpected = SIMD3(0.18037009883356267, 0.529668395644089, 5.410205792448669)
        for lane in 0..<3 {
            #expect(abs(linear.evaluate(input)[lane] - linearExpected[lane]) <= 3e-15)
            #expect(abs(encoded.evaluate(input)[lane] - codeExpected[lane]) * 1023 <= 5e-13)
            #expect(abs(balanced.evaluate(input)[lane] - balancedExpected[lane]) <= 7e-15)
        }
    }

    @Test func parametersDoNotChangeMetalSource() throws {
        let defaultLinear = try PrimaryGrade()
        let defaultCode = try PrimaryGrade(encoding: ColorPipeline.acesCCT, contrastMode: .codeValues)
        var sources = [String]()
        for (mode, baseline) in [(PrimaryGrade.ContrastMode.sceneLinear, defaultLinear), (.codeValues, defaultCode)] {
            let edited = try PrimaryGrade(encoding: ColorPipeline.acesCG, exposureStops: 1, contrast: 1.23,
                                          contrastMode: mode, pivot: 0.5, saturation: 0.8,
                                          luminanceWeights: [0.25, 0.5, 0.25], temperatureKelvin: 8300,
                                          sourceTemperatureKelvin: 5900, tint: -2,
                                          offset: [0.01, 0.02, -0.03], masterOffset: 0.03)
            let first = try baseline.metalStatements(base: 7)
            let second = try edited.metalStatements(base: 7)
            #expect(first.source.utf8.elementsEqual(second.source.utf8))
            #expect(first.coefficients.count == second.coefficients.count)
            #expect(first.coefficients != second.coefficients)
            sources.append(first.source)
        }
        #expect(sources[0] != sources[1])
    }

    @Test func validatesParametersAndKeepsExtremeInputsFinite() throws {
        for temperature in [3999.0, 25001, .infinity, .nan] {
            #expect(throws: ColorError.self) { try PrimaryGrade(temperatureKelvin: temperature) }
            #expect(throws: ColorError.self) { try PrimaryGrade(sourceTemperatureKelvin: temperature) }
        }
        for contrast in [0.0, -1, .infinity, .nan, Double.leastNonzeroMagnitude] {
            #expect(throws: ColorError.self) { try PrimaryGrade(contrast: contrast) }
        }
        #expect(throws: ColorError.self) { try PrimaryGrade(exposureStops: 130) }
        #expect(throws: ColorError.self) { try PrimaryGrade(pivot: 0) }
        #expect(throws: ColorError.self) { try PrimaryGrade(saturation: -1) }
        #expect(throws: ColorError.self) { try PrimaryGrade(luminanceWeights: .zero) }
        #expect(throws: ColorError.self) { try PrimaryGrade(tint: .nan) }
        #expect(throws: ColorError.self) { try PrimaryGrade(tint: 1000) }
        #expect(throws: ColorError.self) { try PrimaryGrade(offset: [0, .infinity, 0]) }
        let maxFloat = Double(Float.greatestFiniteMagnitude)
        #expect(throws: ColorError.self) { try PrimaryGrade(offset: [maxFloat, 0, 0], masterOffset: maxFloat) }
        #expect(throws: ColorError.self) {
            try PrimaryGrade(encoding: ColorPipeline.acesCCT, exposureStops: 1, contrastMode: .codeValues)
        }
        #expect(throws: ColorError.self) {
            try PrimaryGrade(encoding: ColorPipeline.acesCCT, contrastMode: .codeValues, temperatureKelvin: 9000)
        }

        let maxDouble = Double.greatestFiniteMagnitude
        let floatEdge = SIMD3<Float>(.greatestFiniteMagnitude, -.greatestFiniteMagnitude, .greatestFiniteMagnitude)
        for mode in [PrimaryGrade.ContrastMode.sceneLinear, .codeValues] {
            let grade = try PrimaryGrade(exposureStops: 4, contrast: maxFloat, contrastMode: mode,
                                         saturation: maxFloat, luminanceWeights: [10, -12, 3],
                                         temperatureKelvin: 4000, offset: [maxFloat, -maxFloat, maxFloat])
            let double = grade.evaluate(SIMD3(maxDouble, -maxDouble, maxDouble))
            let float = grade.evaluateFloat(floatEdge)
            let plan = try TransformPlan(inputs: 3, stages: [.primaryGrade(grade)])
            let metal = try #require(Self.render(plan, input: [SIMD4(floatEdge, 1)]).first)
            for lane in 0..<3 {
                #expect(double[lane].isFinite && float[lane].isFinite && metal[lane].isFinite)
            }
        }
        let midpoint = try PrimaryGrade(contrast: 0.5, contrastMode: .codeValues, pivot: maxFloat)
        let opposite = SIMD4<Float>(repeating: -.greatestFiniteMagnitude)
        let midpointPlan = try TransformPlan(inputs: 3, stages: [.primaryGrade(midpoint)])
        #expect(midpoint.evaluateFloat(SIMD3(repeating: -.greatestFiniteMagnitude)) == .zero)
        #expect(try Self.render(midpointPlan, input: [opposite]) == [[0, 0, 0, opposite.w]])
    }

    @Test(arguments: [PrimaryGrade.ContrastMode.sceneLinear, .codeValues])
    func packedFloat4OnMetal(mode: PrimaryGrade.ContrastMode) throws {
        let linear = mode == .sceneLinear
        let grade = try PrimaryGrade(
            encoding: linear ? ColorPipeline.acesCG : ColorPipeline.acesCCT,
            exposureStops: linear ? 0.63 : 0, contrast: 1.28, contrastMode: mode,
            saturation: 1.23, temperatureKelvin: linear ? 8300 : nil, tint: linear ? -2.75 : 0,
            offset: [0.03, -0.08, 0.02], masterOffset: 0.015)
        let levels: [Float] = linear
            ? [-8, -1, -0.18, -0.001, 0, 0.00001, 0.01, 0.05, 0.18, 0.5, 1, 2, 8, 16]
            : [-0.25, -0.1, 0, 0.001, 0.05, 0.18, 0.4135884, 0.5, 0.75, 1, 1.25]
        let input = levels.flatMap { r in levels.flatMap { g in levels.map { b in SIMD4(r, g, b, 0.375) } } }
        let plan = try TransformPlan(inputs: 3, stages: [.primaryGrade(grade)])
        let metal = try Self.render(plan, input: input)
        var absolute = [0.0, 0.0], relative = [0.0, 0.0]
        for (sample, output) in zip(input, metal) {
            #expect(output.w.bitPattern == sample.w.bitPattern)
            let reference = try plan.referenceEvaluate(SIMD4<Double>(sample))
            let float = grade.evaluateFloat(SIMD3(sample.x, sample.y, sample.z))
            for lane in 0..<3 {
                for (backend, actual) in [float[lane], output[lane]].enumerated() {
                    let error = abs(Double(actual) - reference[lane])
                    #expect(error.isFinite)
                    if linear && abs(reference[lane]) >= 0.1 {
                        relative[backend] = max(relative[backend], error / abs(reference[lane]))
                    } else {
                        absolute[backend] = max(absolute[backend], error)
                    }
                }
            }
        }
        if linear {
            print("Primary grade scene-linear (Float, Metal) max relative ≥ 0.1: \(relative), absolute < 0.1: \(absolute)")
            // Observed up to 2.41e-5 relative and 3.22e-6 absolute with video compile options.
            // The near-zero outputs include cancellation in white balance and saturation.
            #expect(relative.allSatisfy { $0 <= 4e-5 })
            #expect(absolute.allSatisfy { $0 <= 5e-6 })
        } else {
            let codes = absolute.map { $0 * 1023 }
            print("Primary grade encoded (Float, Metal) max absolute 10-bit code error: \(codes)")
            // Observed up to 0.00023 of a 10-bit code with video compile options.
            #expect(codes.allSatisfy { $0 <= 0.001 })
        }
    }

    @Test func primaryOperationInColorPipeline() throws {
        let acesCG = ColorPipeline.acesCG
        let grade = try PrimaryGrade(encoding: acesCG, exposureStops: 1, offset: [0.125, 0, -0.125])
        let pipeline = try ColorPipeline(
            source: .scene(acesCG), workingSpace: acesCG, gradingSpace: ColorPipeline.acesCCT,
            looks: .init(operations: [.init(stages: [.primaryGrade(grade)], in: ColorPipeline.acesCG)]),
            view: .bypass, display: .export(acesCG))
        let input = SIMD4<Float>(0.25, 0.5, -0.125, 0.375)
        let expected = SIMD4<Float>(0.625, 1, -0.375, 0.375)
        #expect(try pipeline.plan.referenceEvaluate(SIMD4<Double>(input)) == SIMD4<Double>(expected))
        #expect(try Self.render(pipeline.plan, input: [input]) == [expected])
    }

    private static func nativeXYZ(_ encoding: RGBEncoding) -> simd_double3x3 {
        let primaries = simd_double3x3(columns: (encoding.red.xyz(), encoding.green.xyz(), encoding.blue.xyz()))
        return primaries * simd_double3x3(diagonal: primaries.inverse * encoding.tone.white.xyz())
    }

    private static func uv(_ xyz: XYZ, vFactor: Double) -> SIMD2<Double> {
        SIMD2(4 * xyz.x, vFactor * xyz.y) / (xyz.x + 15 * xyz.y + 3 * xyz.z)
    }

    private static func render(_ plan: TransformPlan, input: [SIMD4<Float>]) throws -> [SIMD4<Float>] {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
        let length = input.count * MemoryLayout<SIMD4<Float>>.stride
        let source = try #require(device.makeBuffer(bytes: input, length: length))
        let output = try #require(device.makeBuffer(length: length))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        encoder.setBuffer(source, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        resources.bindTables(to: encoder)
        encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1),
                                threadsPerThreadgroup: .init(width: resources.samples.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed, "\(String(describing: command.error))")
        let results = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return Array(UnsafeBufferPointer(start: results, count: input.count))
    }
}
