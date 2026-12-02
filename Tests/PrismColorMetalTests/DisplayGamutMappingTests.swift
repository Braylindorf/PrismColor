import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

private let p3LimitsV1 = SIMD3(1.3265536987865096, 1.061822243056535, 1.0182178050485304)

func displayP3CompressionFixture() throws -> GamutCompression {
    try GamutCompression(thresholds: SIMD3(repeating: 0.5), limits: p3LimitsV1, power: 1.2, behavior: .v1)
}

@Suite struct DisplayGamutMappingTests {
    private static let primaries: [SIMD3<Double>] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    private static let boundary = primaries + [[0, 1, 1], [1, 0, 1], [1, 1, 0]]

    private func wide(
        _ display: ColorPipeline.PresetDisplay, _ mapping: ColorPipeline.DisplayGamutMapping = .automatic
    ) throws -> ColorPipeline {
        try .wideGamut(source: .scene(ColorPipeline.linearRec2020), display: display, displayGamutMapping: mapping)
    }

    private func compression(_ pipeline: ColorPipeline) throws -> GamutCompression {
        let mappings = pipeline.plan.stages.compactMap { stage -> GamutCompression? in
            if case .gamutCompress(let mapping) = stage { mapping } else { nil }
        }
        try #require(mappings.count == 1)
        return try #require(mappings.first)
    }

    private func linearSlice(_ pipeline: ColorPipeline) throws -> (before: TransformPlan, after: TransformPlan) {
        let stages = pipeline.plan.stages
        let index = try #require(stages.firstIndex { if case .gamutCompress = $0 { true } else { false } })
        // These fixtures feed BT.2020 directly, so the view, matrix and compression are the first three stages.
        try #require(index == 2)
        return (try TransformPlan(inputs: 3, stages: Array(stages[1..<index])),
                try TransformPlan(inputs: 3, stages: Array(stages[1...index])))
    }

    @Test(arguments: [ColorPipeline.PresetDisplay.rec709BT1886, .displayP3EDR])
    func protectsInteriorAndNeutrals(_ output: ColorPipeline.PresetDisplay) throws {
        let automatic = try wide(output)
        let off = try wide(output, .off)
        let rgc = try compression(automatic)
        for level in [0.0, 0.001, 1, 100, 1000] {
            for r in [0.5, 0.75, 1.0] {
                for g in [0.5, 0.75, 1.0] {
                    for b in [0.5, 0.75, 1.0] {
                        let rgb = SIMD3(r, g, b) * level
                        let out = rgc.evaluate(rgb)
                        #expect((0..<3).allSatisfy { out[$0].bitPattern == rgb[$0].bitPattern })
                    }
                }
            }
            let neutral = SIMD4(level, level, level, 0.375)
            #expect(try automatic.plan.referenceEvaluate(neutral) == off.plan.referenceEvaluate(neutral))
        }
        #expect(rgc.evaluate(SIMD3(repeating: -1)) == SIMD3(repeating: -1))
        #expect(rgc.evaluate(SIMD3(0, -1, -2)) == .zero)
        let allNegative = rgc.evaluate(SIMD3(-1, -2, -3))
        #expect(allNegative.max() == -1 && allNegative.min() > -3)
        // Mixed signs, negative target luminance in both Rec.709 and P3, and positive achromatic.
        let negativeY = rgc.evaluate(SIMD3(1, -2, -3))
        #expect(negativeY.x == 1 && negativeY.y > -2 && negativeY.z > -3)
        #expect(negativeY == rgc.evaluate(SIMD3(1, -2, -3) * 16) / 16)
    }

    @Test(arguments: [ColorPipeline.PresetDisplay.rec709BT1886, .displayP3EDR])
    func containsBT2020Boundary(_ output: ColorPipeline.PresetDisplay) throws {
        let slice = try linearSlice(wide(output))
        // Matrix coefficients round to Float32. The tolerance is in normalized display-linear units.
        let epsilon = 2e-7
        for level in [0.01, 1, 18, 100] {
            for color in Self.boundary {
                let sample = SIMD4(color * level, 0.25)
                let before = try slice.before.referenceEvaluate(sample)
                let after = try slice.after.referenceEvaluate(sample)
                #expect(after.xyz.min() >= -epsilon)
                #expect(after.xyz.max() == before.xyz.max())
                #expect(after.w == sample.w)
            }
        }
        // Sweep the three source edges, plus the ramps from neutral to each source primary.
        for (a, b) in [(0, 1), (0, 2), (1, 2)] {
            for step in 0...512 {
                let t = Double(step) / 512
                let rgb = (1 - t) * Self.primaries[a] + t * Self.primaries[b]
                let mapped = try slice.after.referenceEvaluate(SIMD4(rgb * 100, 0)).xyz
                #expect(mapped.min() >= -epsilon)
            }
        }
        for primary in Self.primaries {
            var previous = SIMD3<Double>.zero
            for step in 0...1024 {
                let t = Double(step) / 1024
                let rgb = SIMD3<Double>(repeating: 1 - t) + t * primary
                let mapped = try slice.after.referenceEvaluate(SIMD4(rgb * 100, 0)).xyz
                let distance = 1 - mapped / mapped.max()
                let difference = distance - previous
                #expect(difference.min() >= -1e-7 && difference.max() < 0.002)
                previous = distance
            }
        }
    }

    @Test func routingAndKernelIdentity() throws {
        let source = ColorPipeline.Source.scene(ColorPipeline.linearRec2020)
        func filmic(_ display: ColorPipeline.Display, _ mapping: ColorPipeline.DisplayGamutMapping = .automatic)
            throws -> ColorPipeline {
            try ColorPipeline(source: source, workingSpace: ColorPipeline.linearRec2020, view: .prismFilmic(.sdr()),
                              display: display, displayGamutMapping: mapping)
        }
        func program(_ pipeline: ColorPipeline) throws -> MetalProgram { try MetalProgram(pipeline.plan) }
        let automatic = try filmic(.displayP3())
        #expect(try compression(automatic) == compression(wide(.displayP3EDR)))
        // Hold the target matrix and transfer fixed while swapping the two derived coefficient sets.
        let p3 = try compression(automatic)
        let rec709 = try compression(wide(.rec709BT1886))
        let first = try program(automatic)
        let repeated = try program(filmic(.displayP3()))
        let edited = try program(filmic(.displayP3(), .custom(rec709)))
        #expect(first.source.utf8.elementsEqual(repeated.source.utf8))
        #expect(first.source.utf8.elementsEqual(edited.source.utf8))
        #expect(first.coefficients != edited.coefficients)
        #expect(try first.source != program(filmic(.displayP3(), .off)).source)
        for display: ColorPipeline.Display in [.rec2100PQ(peak: 1000), .rec2100HLG, .extendedLinearRec2020(sdrWhite: 203)] {
            #expect(try program(filmic(display)).source == program(filmic(display, .off)).source)
        }

        let display = try linearBT2020()
        func bypass(_ mapping: ColorPipeline.DisplayGamutMapping) throws -> ColorPipeline {
            try ColorPipeline(source: .scene(display), workingSpace: display, view: .bypass,
                              display: .export(display), displayGamutMapping: mapping)
        }
        #expect(try bypass(.automatic).plan.stages.isEmpty)
        #expect(try compression(bypass(.custom(p3))) == p3)
        #expect(throws: ColorPipelineError.incompatibleEncodings(.displayGamutMapping)) {
            try ColorPipeline(source: source, workingSpace: ColorPipeline.linearRec2020, view: .bypass,
                              display: .export(ColorPipeline.linearRec2020), displayGamutMapping: .custom(p3))
        }
        #expect(throws: ColorPipelineError.invalidStage(.displayGamutMapping, "The ACES view includes its own display gamut mapping.")) {
            try ColorPipeline(source: source, workingSpace: ColorPipeline.linearRec2020,
                              view: .aces(.rec709D65_100nit_in_Rec709D65_BT1886), display: .rec709BT1886(),
                              displayGamutMapping: .custom(p3))
        }
        #expect(throws: ColorPipelineError.invalidStage(.displayGamutMapping, "Display gamut mapping requires forward compression.")) {
            try filmic(.displayP3(), .custom(.reference(inverse: true)))
        }
    }

    @Test func frozenV1() throws {
        let fixtures: [(ColorPipeline.PresetDisplay, SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)] = [
            (.rec709BT1886, [1.5938696053364667, 1.0874998046365745, 1.1165758152176237],
             [0.8594205023808126, 0.2648113767289584, 0.27482818741790227],
             [0.8594205023808126, -0.09633099431203222, -0.16035771995344333]),
            (.displayP3EDR, p3LimitsV1,
             [0.5521832938410915, 0.05500639734047959, 0.009366982533555137],
             [0.5521832938410915, 0.0347183773183513, 5.818033425467571e-05]),
        ]
        // This fixture budget covers Double evaluation at the last few significant digits.
        for (output, limits, mappedRGB, directRGB) in fixtures {
            let mapped = try wide(output)
            let legacy = try wide(output, .off)
            let rgc = try compression(mapped)
            let sample = SIMD4<Double>(0.5, 0.1, 0.02, 0.75)
            #expect(rgc.behavior == .v1)
            #expect(rgc.thresholds == SIMD3(repeating: 0.5) && rgc.power == 1.2)
            #expect(abs(rgc.limits - limits).max() < 1e-12)
            let a = try mapped.plan.referenceEvaluate(sample)
            let b = try legacy.plan.referenceEvaluate(sample)
            #expect(abs(a.xyz - mappedRGB).max() < 1e-12 && a.w == sample.w)
            #expect(abs(b.xyz - directRGB).max() < 1e-12 && b.w == sample.w)
        }
        let sample = SIMD4<Double>(90, 5, 1, 0.75)
        let a = try bt2390Rec709().plan.referenceEvaluate(sample)
        let b = try bt2390Rec709(.off).plan.referenceEvaluate(sample)
        #expect(abs(a.xyz - SIMD3(1.030514467023185, 0.25596327451261885, 0.3447782439999604)).max() < 1e-12)
        #expect(abs(b.xyz - SIMD3(1.030514467023185, -0.2635949056445008, -0.12998260911336643)).max() < 1e-12)
        #expect(a.w == sample.w && b.w == sample.w)
    }

    private func linearBT2020() throws -> RGBEncoding {
        let primaries = ColorPipeline.linearRec2020
        return try RGBEncoding(red: primaries.red, green: primaries.green, blue: primaries.blue,
                               tone: GrayEncoding(transfer: .gamma(1), reference: .display,
                                                  referenceWhite: .candelasPerSquareMetre(1)))
    }

    private func bt2390Rec709(_ mapping: ColorPipeline.DisplayGamutMapping = .automatic) throws -> ColorPipeline {
        let display = try linearBT2020()
        return try ColorPipeline(source: .scene(display), workingSpace: display,
                                 view: .bt2390(BT2390ToneMap(sourcePeak: 1000, targetPeak: 100)),
                                 display: .rec709BT1886(), displayGamutMapping: mapping)
    }

    private func exposureSamples(_ levels: [Double]) -> [SIMD4<Double>] {
        let swatches: [SIMD3<Double>] = [.zero, SIMD3(repeating: 1), SIMD3(1, -0.25, -0.5)]
            + Self.boundary.flatMap { edge in
                (1...32).map { i in
                    let t = Double(i) / 32
                    return SIMD3<Double>(repeating: 1 - t) + t * edge
                }
            }
        return levels.flatMap { level in swatches.map { SIMD4($0 * level, 0.25) } }
    }

    @Test func cpuMatchesMetalSDR() throws {
        let rec709 = try RGBEncoding(red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06),
                                     tone: GrayEncoding(transfer: .gamma(1), reference: .display))
        let gamma = TransferFunction.gamma(2.4)
        func lab(_ x: SIMD3<Double>) -> Lab {
            Colorimetry.lab(rec709.toD50 * SIMD3(gamma.decode(x.x), gamma.decode(x.y), gamma.decode(x.z)))
        }
        let cases: [(String, ColorPipeline, [Double], codes: SIMD2<Double>, deltaE: SIMD2<Double>)] = [
            // Measured 0.0471/0.0021 codes (max/p99) and 1.00e-4/6.42e-5 ΔE00.
            ("Filmic Rec.709", try wide(.rec709BT1886), [0.001, 0.018, 0.18, 1.8, 18], [0.10, 0.005], [2e-4, 1e-4]),
            // Measured 0.0631/0.0620 codes and 8.24e-4/8.18e-4 ΔE00.
            ("BT.2390 Rec.709", try bt2390Rec709(), [0.01, 1, 18, 100, 400, 1000], [0.15, 0.10], [1.5e-3, 1.2e-3]),
        ]
        for (name, pipeline, levels, codeBudget, deltaEBudget) in cases {
            let samples = exposureSamples(levels)
            let cpu = try samples.map { try pipeline.plan.referenceEvaluate($0).xyz }
            let gpu = try onDevice(pipeline.plan, samples)
            let codes = zip(cpu, gpu).map { abs($0 - $1).max() * 4095 }.sorted()
            let deltaE = zip(cpu, gpu).map { Colorimetry.deltaE2000(lab($0), lab($1)) }.sorted()
            let p99 = Int(Double(codes.count) * 0.99)
            let codesMax = try #require(codes.last), deltaEMax = try #require(deltaE.last)
            #expect(codesMax < codeBudget.x && codes[p99] < codeBudget.y, "\(name): \(codesMax) max, \(codes[p99]) p99 codes")
            #expect(deltaEMax < deltaEBudget.x && deltaE[p99] < deltaEBudget.y,
                    "\(name): \(deltaEMax) max, \(deltaE[p99]) p99 ΔE00")
        }
    }

    @Test func cpuMatchesMetalEDR() throws {
        let plan = try wide(.displayP3EDR).plan
        let samples = exposureSamples([0.001, 0.018, 0.18, 1.8, 18])
        let cpu = try samples.map { try plan.referenceEvaluate($0).xyz }
        let gpu = try onDevice(plan, samples)
        let floor = 10 / ColorPipeline.edrSDRWhite()
        var relative = 0.0, absolute = 0.0
        for (c, g) in zip(cpu, gpu) {
            for i in 0..<3 {
                let error = abs(c[i] - g[i])
                if abs(c[i]) >= floor { relative = max(relative, error / abs(c[i])) }
                else { absolute = max(absolute, error) }
            }
        }
        // Measured 9.68e-6 relative above 1% of peak and 4.50e-7 absolute below it.
        #expect(relative < 3e-5 && absolute < 2e-6, "\(relative) relative, \(absolute) absolute")
    }

    private func onDevice(_ plan: TransformPlan, _ samples: [SIMD4<Double>]) throws -> [SIMD3<Double>] {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
        let input = samples.map { SIMD4<Float>($0) }
        let length = input.count * MemoryLayout<SIMD4<Float>>.stride
        let buffer = try #require(device.makeBuffer(bytes: input, length: length))
        let output = try #require(device.makeBuffer(length: length))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        encoder.setBuffer(buffer, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        resources.bindTables(to: encoder)
        encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1),
                                threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed)
        let values = output.contents().bindMemory(to: SIMD4<Float>.self, capacity: input.count)
        return (0..<input.count).map { SIMD4<Double>(values[$0]).xyz }
    }
}

private extension SIMD4<Double> {
    var xyz: SIMD3<Double> { SIMD3(x, y, z) }
}
