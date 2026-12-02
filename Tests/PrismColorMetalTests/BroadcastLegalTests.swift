import Metal
import PrismColorCore
import PrismColorMetal
import Testing

@Suite struct BroadcastLegalTests {
    private struct Fixture {
        let depth: Int
        let nominal, preferred, permitted, chroma: ClosedRange<Int>
        let softenedHighlight: UInt64

        var scale: Int { 1 << (depth - 8) }
        var rgbExcursion: Double { Double(nominal.upperBound - nominal.lowerBound) }
        var maximumCode: Int { (1 << depth) - 1 }
    }

    // EBU R 103 v3.0, Annex 1 Table 1, Annex 2 SDI code reservations. Nominal chroma is the engine's
    // BT.709/BT.2020 narrow-range definition. The highlight bits freeze the v1 rational shoulder.
    private static let fixtures = [
        Fixture(depth: 8, nominal: 16...235, preferred: 5...246, permitted: 1...254, chroma: 16...240,
                softenedHighlight: 0x3ff1581f0a4fdf6d),
        Fixture(depth: 10, nominal: 64...940, preferred: 20...984, permitted: 4...1019, chroma: 64...960,
                softenedHighlight: 0x3ff1640957380a9e),
        Fixture(depth: 12, nominal: 256...3760, preferred: 80...3936, permitted: 16...4079, chroma: 256...3840,
                softenedHighlight: 0x3ff166fd42f644ad),
    ]
    private static let matrices: [CICPMatrixCoefficients] = [.bt709, .bt2020NonConstant]
    private typealias Classification = BroadcastLegal.Classification

    @Test(arguments: [8, 10, 12], matrices)
    func limitsAndDoubleClassification(depth: Int, matrix: CICPMatrixCoefficients) throws {
        let fixture = try #require(Self.fixtures.first { $0.depth == depth })
        let check = try BroadcastLegal(bitDepth: depth, matrix: matrix)
        #expect(check.behavior == .v1 && check.bitDepth == depth && check.matrix == matrix)
        #expect(check.rgbAndLumaCodes.nominal == fixture.nominal)
        #expect(check.rgbAndLumaCodes.preferred == fixture.preferred)
        #expect(check.rgbAndLumaCodes.permitted == fixture.permitted)
        #expect(check.chromaCodes.nominal == fixture.chroma)
        #expect(check.chromaCodes.preferred == nil)
        #expect(check.chromaCodes.permitted == fixture.permitted)

        let storage = try VideoRangeTransform(range: .narrow, packing: .native(bits: depth), behavior: .v1)
        func decoded(_ codes: ClosedRange<Int>, lane: Int) -> ClosedRange<Double> {
            let low = storage.decode(SIMD3(repeating: Double(codes.lowerBound) / Double(fixture.maximumCode)))
            let high = storage.decode(SIMD3(repeating: Double(codes.upperBound) / Double(fixture.maximumCode)))
            return low[lane]...high[lane]
        }
        let preferred = try #require(check.rgbAndLumaSignal.preferred)
        let permitted = check.rgbAndLumaSignal.permitted
        #expect(check.rgbAndLumaSignal.nominal == 0...1)
        #expect(preferred == decoded(fixture.preferred, lane: 0))
        #expect(preferred == (-11.0 / 219.0)...(230.0 / 219.0))
        #expect(permitted == decoded(fixture.permitted, lane: 0))
        #expect(permitted == (-15.0 / 219.0)...(Double(fixture.permitted.upperBound - fixture.nominal.lowerBound)
                                             / fixture.rgbExcursion))
        #expect(check.chromaSignal.nominal == -0.5...0.5)
        #expect(check.chromaSignal.preferred == nil)
        #expect(check.chromaSignal.permitted == decoded(fixture.permitted, lane: 1))
        let chromaExcursion = Double(fixture.chroma.upperBound - fixture.chroma.lowerBound)
        #expect(check.chromaSignal.permitted == (-127.0 / 224.0)...(
            Double(fixture.permitted.upperBound - 128 * fixture.scale) / chromaExcursion))

        let cases = Self.boundaryCases(preferred: preferred, permitted: permitted)
        for (value, expected) in cases {
            let direct = check.classifyRGB(SIMD3(repeating: value))
            #expect([direct.x, direct.y, direct.z] == Array(repeating: expected, count: 3))
            #expect(check.classifyYCbCr(SIMD3(value, 0, 0)).x == expected)
            #expect(check.classifyGamut(SIMD3(value, 0, 0)) == direct)
            #expect(direct.hasExcursion == (expected != .legal))
        }
        for (value, expected) in Self.boundaryCases(preferred: nil, permitted: check.chromaSignal.permitted) {
            let classified = check.classifyYCbCr(SIMD3(0.5, value, value))
            #expect(classified.x == .legal && classified.y == expected && classified.z == expected)
        }

        let chromatic = SIMD3(0.5, 0.0, 0.36)
        #expect(!check.classifyYCbCr(chromatic).hasExcursion)
        let gamut = check.classifyGamut(chromatic)
        #expect(gamut.x == (matrix == .bt709 ? .outOfPreferred : .legal))
        #expect(gamut.y == .legal && gamut.z == .legal)
        let outside = SIMD3(0.5, 0.5, 0.5)
        #expect(!check.classifyYCbCr(outside).hasExcursion)
        let outsideGamut = check.classifyGamut(outside)
        #expect(outsideGamut.x == .outOfPermitted && outsideGamut.y == .legal && outsideGamut.z == .outOfPermitted)
    }

    @Test func invalidConfiguration() {
        #expect(throws: ColorError.self) { try BroadcastLegal(bitDepth: 16, matrix: .bt709) }
        #expect(throws: ColorError.self) { try BroadcastLegal(bitDepth: 10, matrix: .bt2020Constant) }
    }

    @Test(arguments: [8, 10, 12], matrices)
    func softLegalizerDouble(depth: Int, matrix: CICPMatrixCoefficients) throws {
        let fixture = try #require(Self.fixtures.first { $0.depth == depth })
        let check = try BroadcastLegal(bitDepth: depth, matrix: matrix)
        let legalizer = BroadcastLegalizer(check)
        try legalizer.validate()
        #expect(legalizer.behavior == .v1)
        #expect(legalizer.knee == check.rgbAndLumaSignal.preferred)
        #expect(legalizer.permitted == check.rgbAndLumaSignal.permitted)

        let identity = SIMD3(-0.0, legalizer.knee.lowerBound, legalizer.knee.upperBound)
        let unchanged = legalizer.evaluate(identity)
        #expect((0..<3).allSatisfy { identity[$0].bitPattern == unchanged[$0].bitPattern })
        let reference = legalizer.evaluate(SIMD3(-0.25, 0.18, 1.5))
        #expect(reference.x.bitPattern == 0xbfb1247e96dca1b2)
        #expect(reference.y.bitPattern == 0x3fc70a3d70a3d70a)
        #expect(reference.z.bitPattern == fixture.softenedHighlight)
        let nonfinite = legalizer.evaluate(SIMD3(-.infinity, .nan, .infinity))
        #expect(nonfinite.x == legalizer.permitted.lowerBound && nonfinite.y.isNaN
                && nonfinite.z == legalizer.permitted.upperBound)
        let sweep = [-Double.greatestFiniteMagnitude] + stride(from: -2.0, through: 3.0, by: 0.001).map { $0 }
            + [Double.greatestFiniteMagnitude]
        var previous = legalizer.permitted.lowerBound
        for x in sweep {
            let y = legalizer.evaluate(SIMD3(x, 0, 0)).x
            #expect(legalizer.permitted.contains(y) && y >= previous)
            if legalizer.knee.contains(x) { #expect(y.bitPattern == x.bitPattern) }
            previous = y
        }
        for knee in [legalizer.knee.lowerBound, legalizer.knee.upperBound] {
            let endpoints = legalizer.evaluate(SIMD3(knee.nextDown, knee, knee.nextUp))
            #expect(endpoints.x <= endpoints.y && endpoints.y <= endpoints.z)
            let delta = 1e-7
            let aroundKnee = legalizer.evaluate(SIMD3(knee - delta, knee, knee + delta))
            #expect(abs((aroundKnee.z - aroundKnee.x) / (2 * delta) - 1) < 1e-5)
        }
    }

    @Test(arguments: [8, 10, 12], matrices)
    func metalClassificationAndSoftLegalizer(depth: Int, matrix: CICPMatrixCoefficients) throws {
        let fixture = try #require(Self.fixtures.first { $0.depth == depth })
        let check = try BroadcastLegal(bitDepth: depth, matrix: matrix, behavior: .v1)
        let legalizer = BroadcastLegalizer(check)
        let rgbEdges = Self.boundaryCases(
            preferred: Float(legalizer.knee.lowerBound)...Float(legalizer.knee.upperBound),
            permitted: Float(legalizer.permitted.lowerBound)...Float(legalizer.permitted.upperBound))
        let chroma = check.chromaSignal.permitted
        let chromaEdges = Self.boundaryCases(
            preferred: nil, permitted: Float(chroma.lowerBound)...Float(chroma.upperBound))
        let codes = (0...fixture.maximumCode).map { code in
            SIMD4(Float(code), Float(fixture.maximumCode - code), Float((code + 7) & fixture.maximumCode), 0.625)
        }
        let rgbSamples = rgbEdges.map { SIMD4($0.0, 0, 0, 0.625) }
        let chromaSamples = chromaEdges.map { SIMD4<Float>(0.5, $0.0, $0.0, 0.625) }
        let matrixSamples: [SIMD4<Float>] = (0...16).flatMap { y in
            (-8...8).flatMap { cb in
                (-8...8).map { (cr: Int) -> SIMD4<Float> in SIMD4<Float>(Float(y) / 16, Float(cb) / 16, Float(cr) / 16, 0.625) }
            }
        }
        let identityRange = Float(legalizer.knee.lowerBound)...Float(legalizer.knee.upperBound)
        let kneeSamples = [identityRange.lowerBound, identityRange.upperBound].flatMap { [$0.nextDown, $0, $0.nextUp] }
        let sweep: [Float] = ([-.infinity, -.greatestFiniteMagnitude] + stride(from: -2.0, through: 3.0, by: 0.001)
            .map(Float.init) + kneeSamples + [.greatestFiniteMagnitude, .infinity]).sorted()
        let legalizerSamples = sweep.map { SIMD4($0, -0.0, 1 - $0, 0.625) }
        let all = codes + rgbSamples + chromaSamples + matrixSamples + legalizerSamples
        let results = try Self.runMetal(all, check: check, legalizer: legalizer)
        var cursor = 0
        var classificationMismatches = 0
        for code in codes {
            let input = SIMD3(Int(code.x), Int(code.y), Int(code.z))
            let result = results[cursor]
            if result.rgbCodes != Self.raw(check.classifyRGBCodes(input)) { classificationMismatches += 1 }
            if result.yCbCrCodes != Self.raw(check.classifyYCbCrCodes(input)) { classificationMismatches += 1 }
            cursor += 1
        }
        for (value, expected) in rgbEdges {
            let result = results[cursor]
            let raw = expected.rawValue
            if result.rgbSignal != SIMD3(raw, 0, 0) || result.yCbCrSignal != SIMD3(raw, 0, 0)
                || result.gamut != SIMD3(repeating: raw) { classificationMismatches += 1 }
            if value.isNaN { #expect(result.legalized.x.isNaN) }
            cursor += 1
        }
        for (_, expected) in chromaEdges {
            if results[cursor].yCbCrSignal != SIMD3(0, expected.rawValue, expected.rawValue) {
                classificationMismatches += 1
            }
            cursor += 1
        }
        for sample in matrixSamples {
            let input = SIMD3(Double(sample.x), Double(sample.y), Double(sample.z))
            if results[cursor].gamut != Self.raw(check.classifyGamut(input)) { classificationMismatches += 1 }
            cursor += 1
        }
        #expect(classificationMismatches == 0)

        var previous = legalizer.permitted.lowerBound
        var maximumError = 0.0
        for (index, sample) in legalizerSamples.enumerated() {
            let result = results[cursor + index].legalized
            let input = SIMD3(Double(sample.x), Double(sample.y), Double(sample.z))
            let expected = legalizer.evaluate(input)
            #expect(legalizer.permitted.contains(Double(result.x)) && Double(result.x) >= previous)
            #expect(result.w.bitPattern == sample.w.bitPattern)
            for lane in 0..<3 {
                let actual = Double(result[lane])
                #expect(legalizer.permitted.contains(actual))
                if identityRange.contains(sample[lane]) { #expect(result[lane].bitPattern == sample[lane].bitPattern) }
                maximumError = max(maximumError, abs(actual - expected[lane]) * fixture.rgbExcursion)
            }
            previous = Double(result.x)
        }
        print("BroadcastLegal \(depth)-bit matrix \(matrix.rawValue): \(classificationMismatches) flag mismatches, "
              + "maximum legalizer error \(maximumError) codes")
        // The Float result stays within 0.00057 of a code at 12 bits, including the inward-rounded edges.
        #expect(maximumError < 0.001)
    }

    private static func boundaryCases<T: BinaryFloatingPoint>(
        preferred: ClosedRange<T>?, permitted: ClosedRange<T>
    ) -> [(T, Classification)] {
        var cases: [(T, Classification)] = []
        func append(_ edge: T, below: Classification, at: Classification, above: Classification) {
            cases += [(edge.nextDown, below), (edge, at), (edge.nextUp, above)]
        }
        let inside: Classification = preferred == nil ? .legal : .outOfPreferred
        append(permitted.lowerBound, below: .outOfPermitted, at: inside, above: inside)
        append(permitted.upperBound, below: inside, at: inside, above: .outOfPermitted)
        if let preferred {
            append(preferred.lowerBound, below: .outOfPreferred, at: .legal, above: .legal)
            append(preferred.upperBound, below: .legal, at: .legal, above: .outOfPreferred)
        }
        cases += [(-.infinity, .outOfPermitted), (.infinity, .outOfPermitted), (.nan, .outOfPermitted)]
        return cases
    }

    private static func raw(_ components: BroadcastLegal.Components) -> SIMD3<UInt32> {
        SIMD3(components.x.rawValue, components.y.rawValue, components.z.rawValue)
    }

    private struct MetalResult {
        var rgbCodes, yCbCrCodes, rgbSignal, yCbCrSignal, gamut: SIMD3<UInt32>
        var legalized: SIMD4<Float>
    }

    private static func runMetal(
        _ samples: [SIMD4<Float>], check: BroadcastLegal, legalizer: BroadcastLegalizer
    ) throws -> [MetalResult] {
        var coefficients: [Float] = [42] // Exercise a nonzero `curves` offset.
        func classify(_ output: String, _ layout: BroadcastLegal.Layout, _ units: BroadcastLegal.Units) -> String {
            let part = check.metalClassification(
                base: coefficients.count, input: "v.xyz", output: "results[i].\(output)", layout: layout, units: units)
            coefficients += part.coefficients
            return part.source
        }
        let rgbCodes = classify("rgbCodes", .rgb, .codes)
        let yCbCrCodes = classify("yCbCrCodes", .yCbCr, .codes)
        let rgbSignal = classify("rgbSignal", .rgb, .signal)
        let yCbCrSignal = classify("yCbCrSignal", .yCbCr, .signal)
        let gamut = classify("gamut", .rgb, .signal)
        let stage = try legalizer.metalStatements(base: coefficients.count)
        coefficients += stage.coefficients
        var emitter = MetalStageEmitter()
        let matrix = try emitter.emit(check.gamutDecodeStage)
        let source = """
            #include <metal_stdlib>
            using namespace metal;
            struct Result {
                uint3 rgbCodes, yCbCrCodes, rgbSignal, yCbCrSignal, gamut;
                float4 legalized;
            };
            kernel void broadcastCheck(device const float4* input [[buffer(0)]],
                                       device Result* results [[buffer(1)]],
                                       device const float* curves [[buffer(2)]],
                                       uint i [[thread_position_in_grid]]) {
                float4 v = input[i];
                \(rgbCodes)\(yCbCrCodes)\(rgbSignal)\(yCbCrSignal)
                if (v.y == 0.f && v.z == 0.f) v.xyz = float3(v.x);
                else { \(matrix) }
                \(gamut)
                v = input[i];
                \(stage.source)
                results[i].legalized = v;
            }
            """
        let device = try #require(MTLCreateSystemDefaultDevice())
        let library = try device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
        let function = try #require(library.makeFunction(name: "broadcastCheck"))
        let pipeline = try device.makeComputePipelineState(function: function)
        let queue = try #require(device.makeCommandQueue())
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        let input = try #require(device.makeBuffer(bytes: samples, length: samples.count * MemoryLayout<SIMD4<Float>>.stride))
        let output = try #require(device.makeBuffer(length: samples.count * MemoryLayout<MetalResult>.stride))
        let curves = try #require(device.makeBuffer(bytes: coefficients, length: coefficients.count * MemoryLayout<Float>.stride))
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.setBuffer(curves, offset: 0, index: 2)
        encoder.dispatchThreads(.init(width: samples.count, height: 1, depth: 1),
                                threadsPerThreadgroup: .init(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed, "\(String(describing: command.error))")
        return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: MetalResult.self),
                                         count: samples.count))
    }
}

/// The legalizer runs as a plan stage: the CPU plan equals `evaluate` exactly and the fused Metal stage stays within
/// a thousandth of a 10-bit code of it.
@Test func broadcastLegalizerRunsAsPlanStage() throws {
    let legalizer = BroadcastLegalizer(try BroadcastLegal(bitDepth: 10, matrix: .bt709))
    let plan = try TransformPlan(inputs: 3, stages: [.broadcastLegalize(legalizer)])
    let samples: [SIMD3<Double>] = [[0.5, 0.25, 0.75], [-0.2, 1.3, 0.04], [1.08, -0.06, 1.02], [2, -1, 0.5], [0, 0, 0]]
    for sample in samples {
        let out = try plan.referenceEvaluate(SIMD4(sample, 1))
        #expect(SIMD3(out.x, out.y, out.z) == legalizer.evaluate(sample) && out.w == 1)
    }
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
    let input = samples.map { SIMD4<Float>(SIMD3<Float>($0), 1) }
    let buffer = try #require(device.makeBuffer(bytes: input, length: input.count * 16))
    let output = try #require(device.makeBuffer(length: input.count * 16))
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(resources.samples)
    encoder.setBuffer(buffer, offset: 0, index: 1)
    encoder.setBuffer(output, offset: 0, index: 2)
    resources.bindTables(to: encoder)
    encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 8, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    let gpu = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)
    for (sample, result) in zip(input, gpu) {
        let expected = legalizer.evaluate(SIMD3<Double>(SIMD3<Float>(sample.x, sample.y, sample.z)))
        for c in 0..<3 { #expect(abs(Double(result[c]) - expected[c]) * 876 < 0.001) }
    }
}
