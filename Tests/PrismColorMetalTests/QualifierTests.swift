import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite struct QualifierTests {
    typealias Window = Qualifier.Window

    // MARK: Identities

    @Test func selectAllEqualsInnerGradeExactly() throws {
        let all = try Qualifier(space: .oklch(.rec2020))
        let inner = try Self.innerStages()
        let grade = try QualifiedGrade(qualifier: all, stages: inner)
        let qualified = try TransformPlan(inputs: 3, stages: [.qualifiedGrade(grade)])
        let direct = try TransformPlan(inputs: 3, stages: inner)
        let samples = Self.linearSamples
        let gpuQualified = try Self.render(qualified, input: samples)
        let gpuDirect = try Self.render(direct, input: samples)
        for (index, sample) in samples.enumerated() {
            let rgb = SIMD3<Double>(SIMD3(sample.x, sample.y, sample.z))
            #expect(all.matte(rgb) == 1)
            #expect(all.matteFloat(SIMD3(sample.x, sample.y, sample.z)) == 1)
            let expected = try direct.referenceEvaluate(SIMD4<Double>(sample))
            let result = try qualified.referenceEvaluate(SIMD4<Double>(sample))
            for lane in 0..<4 { #expect(result[lane].bitPattern == expected[lane].bitPattern) }
            for lane in 0..<4 {
                #expect(gpuQualified[index][lane].bitPattern == gpuDirect[index][lane].bitPattern)
            }
        }
    }

    @Test func selectNothingReturnsInputExactly() throws {
        let none = try Qualifier(space: .hsl, invert: true)
        let outside = try Qualifier(space: .oklch(.rec709), luma: Window(center: 40, width: 1, softness: 2))
        for qualifier in [none, outside] {
            let grade = try QualifiedGrade(qualifier: qualifier, stages: Self.innerStages(), exportsMatte: true)
            let plan = try TransformPlan(inputs: 3, stages: [.qualifiedGrade(grade)])
            let samples = Self.linearSamples + Self.extremeSamples
            let gpu = try Self.render(plan, input: samples)
            for (sample, output) in zip(samples, gpu) {
                let input = SIMD4<Double>(sample)
                let result = try plan.referenceEvaluate(input)
                for lane in 0..<3 {
                    #expect(result[lane].bitPattern == input[lane].bitPattern)
                    #expect(output[lane].bitPattern == sample[lane].bitPattern)
                }
                #expect(result.w == 0)
                #expect(output.w == 0)
            }
        }
    }

    // MARK: Windows

    @Test func windowFormulaAndHardEdges() throws {
        // Grays have HSL lightness equal to their channels, so the luma distance is exact.
        func matte(_ window: Window, _ value: Double, invert: Bool = false, gamma: Double = 1) throws -> Double {
            try Qualifier(space: .hsl, luma: window, invert: invert, gamma: gamma).matte(SIMD3(repeating: value))
        }
        let soft = Window(center: 0.5, width: 0.25, softness: 0.25)
        #expect(try matte(soft, 0.625) == 1)
        #expect(try matte(soft, 0.375) == 1)
        // d = 0.1875, t = 0.25: 1 − (3t² − 2t³) = 0.84375.
        #expect(try matte(soft, 0.6875) == 0.84375)
        #expect(try matte(soft, 0.3125) == 0.84375)
        #expect(try matte(soft, 0.75) == 0.5)
        #expect(try matte(soft, 0.875) == 0)
        #expect(try matte(soft, 0.125) == 0)

        let hard = Window(center: 0.5, width: 0.25)
        #expect(try matte(hard, 0.625) == 1)
        #expect(try matte(hard, 0.625.nextUp) == 0)
        #expect(try matte(hard, 0.375) == 1)
        #expect(try matte(hard, 0.375.nextDown) == 0)

        // Softness > 0 is continuous: the smoothstep's steepest slope is 1.5 / softness.
        let step = 1.0 / 8192
        var previous = try matte(soft, 0.5)
        for i in 1...4096 {
            let value = try matte(soft, 0.5 + Double(i) * step)
            #expect(value <= previous)
            #expect(previous - value <= 1.5 / 0.25 * step * (1 + 1e-12))
            previous = value
        }

        // Invert and gamma.
        #expect(try matte(soft, 0.6875, invert: true) == 0.15625)
        #expect(abs(try matte(soft, 0.6875, gamma: 2) - 0.84375.squareRoot()) <= 1e-16)
        #expect(abs(try matte(soft, 0.6875, invert: true, gamma: 0.5) - 0.15625 * 0.15625) <= 1e-17)
        for gamma in [0.25, 2.0, 7.5] {
            #expect(try matte(soft, 0.5, gamma: gamma) == 1)
            #expect(try matte(soft, 0.9, gamma: gamma) == 0)
            #expect(try matte(soft, 0.9, invert: true, gamma: gamma) == 1)
        }
    }

    @Test func hueWindowsWrapAcrossZero() throws {
        let toRGB = GradingSpaceConversion(.oklch(.rec709), inverse: true)
        func oklch(_ hue: Double) -> SIMD3<Double> { toRGB.evaluate(SIMD3(0.6, 0.1, hue)) }
        let centers = [350.0, -10, 710, -370]
        let qualifiers = try centers.map {
            try Qualifier(space: .oklch(.rec709), hue: Window(center: $0, width: 40))
        }
        for (hue, expected) in [(5.0, 1.0), (8, 1), (345, 1), (331, 1), (15, 0), (25, 0), (329, 0), (180, 0), (90, 0)] {
            for qualifier in qualifiers { #expect(qualifier.matte(oklch(hue)) == expected) }
        }
        let first = Self.coefficients(qualifiers[0])
        for qualifier in qualifiers.dropFirst() { #expect(Self.coefficients(qualifier) == first) }

        // A soft window centered on 0° is symmetric across the wrap.
        let soft = try Qualifier(space: .oklch(.rec709), hue: Window(center: 0, width: 20, softness: 10))
        for offset in [2.0, 11, 12.5, 15, 18, 21] {
            #expect(abs(soft.matte(oklch(offset)) - soft.matte(oklch(360 - offset))) <= 1e-9)
        }
        #expect(abs(soft.matte(oklch(15)) - 0.5) <= 1e-9)

        // HSL wraps the same way.
        let hsl = try Qualifier(space: .hsl, hue: Window(center: 355, width: 20, softness: 0))
        let fromHSL = GradingSpaceConversion(.hsl, inverse: true)
        for (hue, expected) in [(350.0, 1.0), (2, 1), (4, 1), (6, 0), (343, 0)] {
            #expect(hsl.matte(fromHSL.evaluate(SIMD3(hue, 0.8, 0.5))) == expected)
        }
    }

    @Test func neutralsTakeTheNeutralHueWeight() throws {
        let toRGB = GradingSpaceConversion(.oklch(.rec2020), inverse: true)
        let window = Window(center: 30, width: 20, softness: 10)
        let excluded = try Qualifier(space: .oklch(.rec2020), hue: window)
        let included = try Qualifier(space: .oklch(.rec2020), hue: window, neutralHueWeight: 1)
        let half = try Qualifier(space: .oklch(.rec2020), hue: window, neutralHueWeight: 0.25)
        #expect(excluded.neutralSaturation == 0.02)
        let grays = [0.0, 1e-6, 0.18, 1, 37].map { SIMD3<Double>(repeating: $0) }
            // A residual tint below `GradingSpace.oklchNeutralChroma` is a neutral.
            + [SIMD3(0.5, 0.5, 0.5 * (1 + 1e-9))]
        for gray in grays {
            #expect(excluded.matte(gray) == 0)
            #expect(included.matte(gray) == 1)
            #expect(half.matte(gray) == 0.25)
            #expect(excluded.matteFloat(SIMD3<Float>(gray)) == 0)
            #expect(included.matteFloat(SIMD3<Float>(gray)) == 1)
        }
        // In the window (w = 1): n + (3u² − 2u³)(1 − n), u = C / 0.02.
        for (chroma, smooth) in [(0.005, 0.15625), (0.01, 0.5), (0.015, 0.84375)] {
            let rgb = toRGB.evaluate(SIMD3(0.7, chroma, 30))
            #expect(abs(excluded.matte(rgb) - smooth) <= 1e-7)
            #expect(abs(half.matte(rgb) - (0.25 + 0.75 * smooth)) <= 1e-7)
        }
        // From the neutral saturation on, the hue weight is the window weight.
        for chroma in [0.02, 0.021, 0.3] {
            #expect(excluded.matte(toRGB.evaluate(SIMD3(0.7, chroma, 30))) == 1)
            #expect(excluded.matte(toRGB.evaluate(SIMD3(0.7, chroma, 90))) == 0)
        }
        // Out of the window (w = 0) the blend falls from n to 0 continuously.
        var previous = included.matte(toRGB.evaluate(SIMD3(0.7, 0, 120)))
        for i in 1...400 {
            let value = included.matte(toRGB.evaluate(SIMD3(0.7, Double(i) * 0.0001, 120)))
            #expect(value <= previous + 1e-9)
            #expect(previous - value <= 1.5 / 0.02 * 0.0001 + 1e-9)
            previous = value
        }
        #expect(previous == 0)
        // HSL neutrals have S = 0.
        let hsl = try Qualifier(space: .hsl, hue: window, neutralHueWeight: 0.75)
        #expect(hsl.neutralSaturation == 0.05)
        #expect(hsl.matte(SIMD3(repeating: 0.4)) == 0.75)
    }

    @Test func noNaNForFiniteInput() throws {
        let qualifiers = try [
            Qualifier(space: .oklch(.rec2020), hue: Window(center: 30, width: 20, softness: 10),
                      saturation: Window(center: 0.1, width: 0.1, softness: 0.05),
                      luma: Window(center: 0.5, width: 0.5, softness: 0.25), gamma: 1.7),
            Qualifier(space: .hsl, hue: Window(center: 200, width: 30, softness: 0),
                      saturation: Window(center: 0.5, width: 0.4, softness: 1e-30),
                      luma: Window(center: 0.5, width: 0.5, softness: 0.25), invert: true, gamma: 0.6)
        ]
        let primary = try PrimaryGrade(encoding: ColorPipeline.linearRec2020, exposureStops: 0.5, saturation: 1.2)
        for qualifier in qualifiers {
            let grade = try QualifiedGrade(qualifier: qualifier, stages: [.primaryGrade(primary)], exportsMatte: true)
            let plan = try TransformPlan(inputs: 3, stages: [.qualifiedGrade(grade)])
            let samples = Self.extremeSamples + Self.linearSamples
            let gpu = try Self.render(plan, input: samples)
            for (sample, output) in zip(samples, gpu) {
                let rgb = SIMD3(sample.x, sample.y, sample.z)
                let matte = qualifier.matte(SIMD3<Double>(rgb)), matteFloat = qualifier.matteFloat(rgb)
                #expect((0...1).contains(matte))
                #expect((0...1).contains(matteFloat))
                #expect((0...1).contains(output.w))
                let graded = grade.evaluate(SIMD3<Double>(rgb))
                for lane in 0..<3 { #expect(!output[lane].isNaN && !graded[lane].isNaN) }
            }
        }
    }

    // MARK: Stage

    @Test func exportsMatteWritesLaneThreeOnlyWhenSet() throws {
        let qualifier = try Self.oklchQualifier()
        let inner = try Self.innerStages()
        let exporting = try QualifiedGrade(qualifier: qualifier, stages: inner, exportsMatte: true)
        let passing = try QualifiedGrade(qualifier: qualifier, stages: inner)
        let samples = Self.linearSamples
        let exportingPlan = try TransformPlan(inputs: 3, stages: [.qualifiedGrade(exporting)])
        let passingPlan = try TransformPlan(inputs: 3, stages: [.qualifiedGrade(passing)])
        let gpuExporting = try Self.render(exportingPlan, input: samples)
        let gpuPassing = try Self.render(passingPlan, input: samples)
        var selected = 0
        for (index, sample) in samples.enumerated() {
            let input = SIMD4<Double>(sample)
            let rgb = SIMD3(input.x, input.y, input.z)
            let matte = qualifier.matte(rgb)
            if matte > 0 && matte < 1 { selected += 1 }
            let exported = try exportingPlan.referenceEvaluate(input)
            let passed = try passingPlan.referenceEvaluate(input)
            #expect(exported.w == matte)
            #expect(exporting.matte(rgb) == matte)
            #expect(passing.matte(rgb) == nil)
            #expect(passed.w.bitPattern == input.w.bitPattern)
            #expect(gpuPassing[index].w.bitPattern == sample.w.bitPattern)
            #expect(abs(Double(gpuExporting[index].w) - matte) <= 5e-5)
            for lane in 0..<3 {
                #expect(exported[lane].bitPattern == passed[lane].bitPattern)
                #expect(gpuExporting[index][lane].bitPattern == gpuPassing[index][lane].bitPattern)
            }
        }
        #expect(selected > 50)
    }

    @Test func innerStagesReadTheirOwnCoefficients() throws {
        let prefix = TransformStage.sampled(channel: 0, samples: [0, 1])
        let inner = try Self.innerStages()
        let qualifier = try Self.oklchQualifier()
        let grade = try QualifiedGrade(qualifier: qualifier, stages: inner)
        let program = try MetalProgram(TransformPlan(inputs: 3, stages: [prefix, .qualifiedGrade(grade)]))
        let primary = try #require(inner[0].primaryGrade).metalStatements(base: 0).coefficients
        let lgg = try #require(inner[1].liftGammaGain).metalStatements(base: 0).coefficients
        #expect(primary.count == 23 && lgg.count == 12)
        #expect(program.coefficients == [0, 1] + Self.coefficients(qualifier) + primary + lgg)
        #expect(program.source.contains("curves + 2;"))
        #expect(program.source.contains("curves + \(2 + Qualifier.coefficientCount);"))
        #expect(program.source.contains("curves + \(2 + Qualifier.coefficientCount + 23);"))

        // Where the matte is 1, the qualified grade equals the two stages run directly, on the CPU and the GPU.
        let all = try QualifiedGrade(qualifier: Qualifier(space: .hsl), stages: inner)
        let qualified = try TransformPlan(inputs: 3, stages: [prefix, .qualifiedGrade(all)])
        let direct = try TransformPlan(inputs: 3, stages: [prefix] + inner)
        let samples = Self.linearSamples.filter { (0...1).contains($0.x) }
        let a = try Self.render(qualified, input: samples), b = try Self.render(direct, input: samples)
        for (index, sample) in samples.enumerated() {
            let expected = try direct.referenceEvaluate(SIMD4<Double>(sample))
            #expect(try qualified.referenceEvaluate(SIMD4<Double>(sample)) == expected)
            #expect(a[index] == b[index])
        }
    }

    @Test func valueEditsKeepTheSource() throws {
        func program(_ qualifier: Qualifier, _ stages: [TransformStage], exports: Bool = false) throws -> MetalProgram {
            let grade = try QualifiedGrade(qualifier: qualifier, stages: stages, exportsMatte: exports)
            return try MetalProgram(TransformPlan(inputs: 3, stages: [.qualifiedGrade(grade)]))
        }
        let encoding = ColorPipeline.linearRec2020
        let innerA: [TransformStage] = try [
            .primaryGrade(PrimaryGrade(encoding: encoding, exposureStops: 0.5, saturation: 1.3)),
            .liftGammaGain(LiftGammaGain(gain: SIMD3(1.1, 1, 0.9)))
        ]
        let innerB: [TransformStage] = try [
            .primaryGrade(PrimaryGrade(encoding: encoding, exposureStops: -1, contrast: 1.4, saturation: 0.5,
                                       temperatureKelvin: 5200, tint: 3, offset: SIMD3(0.01, 0, 0))),
            .liftGammaGain(LiftGammaGain(lift: SIMD3(0.05, 0, 0), gamma: SIMD3(1.2, 1, 1)))
        ]
        let a = try program(Qualifier(space: .oklch(.rec2020), hue: Window(center: 30, width: 20, softness: 10),
                                      luma: Window(center: 0.5, width: 0.2, softness: 0)), innerA)
        let b = try program(Qualifier(space: .oklch(.rec2020), hue: Window(center: 250, width: 90),
                                      luma: Window(center: 0.1, width: 0.6, softness: 0.3),
                                      neutralSaturation: 0.05, neutralHueWeight: 1, invert: true, gamma: 2.2),
                            innerB)
        #expect(a.source == b.source)
        #expect(a.coefficients != b.coefficients)

        let base = try Qualifier(space: .oklch(.rec2020), hue: Window(center: 30, width: 20),
                                 luma: Window(center: 0.5, width: 0.2))
        let variants = try [
            program(Qualifier(space: .oklch(.rec709), hue: Window(center: 30, width: 20),
                              luma: Window(center: 0.5, width: 0.2)), innerA),
            program(Qualifier(space: .hsl, hue: Window(center: 30, width: 20), luma: Window(center: 0.5, width: 0.2)),
                    innerA),
            program(Qualifier(space: .oklch(.rec2020), hue: Window(center: 30, width: 20)), innerA),
            program(Qualifier(space: .oklch(.rec2020), hue: Window(center: 30, width: 20),
                              saturation: Window(center: 0.1, width: 0.1), luma: Window(center: 0.5, width: 0.2)),
                    innerA),
            program(base, innerA, exports: true),
            program(base, Array(innerA.prefix(1))),
        ]
        for variant in variants { #expect(variant.source != a.source) }
    }

    @Test func rejectsInvalidParametersAndStages() throws {
        let valid = try Qualifier(space: .hsl)
        let bad: [() throws -> Qualifier] = [
            { try Qualifier(space: .hsl, hue: Window(center: .nan, width: 10)) },
            { try Qualifier(space: .hsl, saturation: Window(center: 0, width: -1)) },
            { try Qualifier(space: .hsl, luma: Window(center: 0, width: 1, softness: -0.1)) },
            { try Qualifier(space: .hsl, luma: Window(center: 1e39, width: 1)) },
            { try Qualifier(space: .hsl, luma: Window(center: 0, width: .infinity)) },
            { try Qualifier(space: .hsl, neutralSaturation: 0) },
            { try Qualifier(space: .hsl, neutralSaturation: 1e-40) },
            { try Qualifier(space: .hsl, neutralHueWeight: 1.5) },
            { try Qualifier(space: .hsl, gamma: 0) },
            { try Qualifier(space: .hsl, gamma: 1e-40) },
            { try Qualifier(space: .hsl, gamma: .infinity) },
        ]
        for make in bad { #expect(throws: ColorError.self) { try make() } }

        let inner = try Self.innerStages()
        let nested = try QualifiedGrade(qualifier: valid, stages: inner)
        let badStages: [[TransformStage]] = [
            [.qualifiedGrade(nested)],
            [.clampNegative],
            [.matrix(SIMD4(1, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0))],
            [.gamutCompress(GamutCompression.reference)],
            Array(repeating: inner[0], count: QualifiedGrade.maximumStages + 1),
        ]
        for stages in badStages {
            #expect(throws: ColorError.self) { try QualifiedGrade(qualifier: valid, stages: stages) }
        }
        _ = try QualifiedGrade(qualifier: valid, stages: Array(repeating: inner[0], count: QualifiedGrade.maximumStages))
        _ = try QualifiedGrade(qualifier: valid, stages: [])
        let cdl = try CDLParameters(slope: SIMD3(1.1, 1, 0.9), offset: .zero, power: .one, saturation: 1.2,
                                    style: .unclamped)
        _ = try QualifiedGrade(qualifier: valid, stages: [.cdl(cdl), .toneCurves(ToneCurves())])
        #expect(throws: ColorError.self) {
            try nested.metalStatements(base: 16_777_216 - Qualifier.coefficientCount + 1)
        }
    }

    // MARK: Accuracy

    @Test func metalMatchesDoubleInOKLCh() throws {
        let qualifier = try Self.oklchQualifier()
        let grade = try QualifiedGrade(qualifier: qualifier, stages: Self.innerStages(), exportsMatte: true)
        let plan = try TransformPlan(inputs: 3, stages: [.qualifiedGrade(grade)])
        let toRGB = GradingSpaceConversion(.oklch(.rec2020), inverse: true)
        let ring = stride(from: 0.0, to: 360, by: 0.5).flatMap { hue in
            [(0.45, 0.06), (0.6, 0.12), (0.75, 0.2), (0.6, 0.015)].map { l, c in
                SIMD4(SIMD3<Float>(toRGB.evaluate(SIMD3(l, c, hue))), 0.5)
            }
        }
        let samples = Self.linearSamples + ring
        let gpu = try Self.render(plan, input: samples)
        var relative = 0.0, absolute = 0.0, matteError = 0.0, matteFloat = 0.0, partial = 0
        for (sample, output) in zip(samples, gpu) {
            let expected = try plan.referenceEvaluate(SIMD4<Double>(sample))
            for lane in 0..<3 {
                let error = abs(Double(output[lane]) - expected[lane])
                if abs(expected[lane]) >= 0.1 { relative = max(relative, error / abs(expected[lane])) }
                else { absolute = max(absolute, error) }
            }
            if expected.w > 0 && expected.w < 1 { partial += 1 }
            matteError = max(matteError, abs(Double(output.w) - expected.w))
            let rgb = SIMD3(sample.x, sample.y, sample.z)
            matteFloat = max(matteFloat, abs(Double(qualifier.matteFloat(rgb)) - expected.w))
        }
        print("Qualified grade OKLCh Metal: relative \(relative) above 0.1, absolute \(absolute) below, "
              + "matte \(matteError) (Float CPU \(matteFloat)), \(partial) partial mattes of \(samples.count)")
        #expect(partial > 300)
        // Measured: 9.1e-6 relative, 4.1e-7 absolute, matte 1.8e-5 (Float CPU 1.6e-5). The worst mattes sit at
        // chroma 0.015 inside the neutral fade, whose slope 1.5 / 0.02 = 75 per unit chroma is the qualifier's
        // steepest and scales the conversion's Float chroma error of about 2e-7; the RGB error adds the matte
        // error times the grade's size.
        #expect(relative <= 3e-5)
        #expect(absolute <= 2e-6)
        #expect(matteError <= 5e-5)
        #expect(matteFloat <= 5e-5)
    }

    @Test func metalMatchesDoubleInHSL() throws {
        let qualifier = try Self.hslQualifier()
        let spline = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(0.25, 0.2), SIMD2(0.75, 0.8), SIMD2(1, 1)])
        let grade = try QualifiedGrade(qualifier: qualifier, stages: [
            .liftGammaGain(LiftGammaGain(lift: SIMD3(0.02, 0, -0.01), gamma: SIMD3(1.1, 1, 0.95),
                                         gain: SIMD3(1.05, 1, 0.97))),
            .toneCurves(ToneCurves(master: spline))
        ], exportsMatte: true)
        let plan = try TransformPlan(inputs: 3, stages: [.qualifiedGrade(grade)])
        let fromHSL = GradingSpaceConversion(.hsl, inverse: true)
        let ring = stride(from: 0.0, to: 360, by: 0.5).flatMap { hue in
            [(0.3, 0.4), (0.6, 0.5), (0.9, 0.6), (0.6, 0.02)].map { s, l in
                SIMD4(SIMD3<Float>(fromHSL.evaluate(SIMD3(hue, s, l))), 0.5)
            }
        }
        let levels: [Float] = [-0.05, 0, 0.02, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 1, 1.1]
        let grid = levels.flatMap { r in levels.flatMap { g in levels.map { b in SIMD4(r, g, b, 0.25) } } }
        let samples = grid + ring
        let gpu = try Self.render(plan, input: samples)
        var codes = 0.0, matteError = 0.0, matteFloat = 0.0, partial = 0
        for (sample, output) in zip(samples, gpu) {
            let expected = try plan.referenceEvaluate(SIMD4<Double>(sample))
            for lane in 0..<3 { codes = max(codes, abs(Double(output[lane]) - expected[lane]) * 1023) }
            if expected.w > 0 && expected.w < 1 { partial += 1 }
            matteError = max(matteError, abs(Double(output.w) - expected.w))
            let rgb = SIMD3(sample.x, sample.y, sample.z)
            matteFloat = max(matteFloat, abs(Double(qualifier.matteFloat(rgb)) - expected.w))
        }
        print("Qualified grade HSL Metal: \(codes) 10-bit codes, matte \(matteError) (Float CPU \(matteFloat)), "
              + "\(partial) partial mattes of \(samples.count)")
        #expect(partial > 300)
        // Measured: 0.0002 of a 10-bit code, matte 1.4e-6 (Float CPU 1.4e-6).
        #expect(codes <= 0.002)
        #expect(matteError <= 1e-5)
        #expect(matteFloat <= 1e-5)
    }

    // MARK: Pipeline and fixtures

    @Test func frozenV1FixturesAndPipelineOperation() throws {
        let oklch = try Self.oklchQualifier()
        let hsl = try Self.hslQualifier()
        let fixtures: [(Qualifier, SIMD3<Double>, Double)] = [
            (oklch, SIMD3(0.75, 0.43, 0.08), 0.8080936872636408),
            (oklch, SIMD3(0.18, 0.1, 0.075), 1),
            (hsl, SIMD3(0.0125, 0.21, 0.4875), 0.038644063705513265),
            // H = 240°, S = 0.4, L = 0.7: the hue weight is 1 − smoothstep(1/3) = 20/27 and the other axes are
            // 1, so the inverted matte is 7/27 and gamma 0.8 gives (7/27)^1.25.
            (hsl, SIMD3(0.58, 0.58, 0.82), 0.1849983456851421),
        ]
        #expect(abs(hsl.matte(SIMD3(0.58, 0.58, 0.82)) - pow(7.0 / 27, 1.25)) <= 1e-15)
        for (qualifier, rgb, expected) in fixtures {
            #expect(abs(qualifier.matte(rgb) - expected) <= 1e-15)
        }

        let encoding = ColorPipeline.linearRec2020
        let grade = try QualifiedGrade(qualifier: oklch, stages: Self.innerStages(), exportsMatte: true)
        let pipeline = try ColorPipeline(source: .scene(encoding), workingSpace: encoding,
                                         looks: .init(operations: [.init(stages: [.qualifiedGrade(grade)], in: encoding)]),
                                         view: .bypass, display: .export(encoding))
        let input = SIMD4(0.75, 0.43, 0.08, 0.375)
        let fixture = SIMD4(1.3134348885582334, 0.5970187373278508, -0.07159114119010827, 0.8080936872636408)
        let cpu = try pipeline.plan.referenceEvaluate(input)
        let gpu = try #require(Self.render(pipeline.plan, input: [SIMD4<Float>(input)]).first)
        #expect(simd_reduce_max(abs(cpu - fixture)) <= 1e-15)
        #expect(simd_reduce_max(abs(SIMD4<Double>(gpu) - fixture)) <= 2e-5)
    }

    // MARK: Helpers

    /// Skin-tone-like selection on linear Rec.2020.
    static func oklchQualifier() throws -> Qualifier {
        try Qualifier(space: .oklch(.rec2020), hue: Window(center: 45, width: 40, softness: 25),
                      saturation: Window(center: 0.1, width: 0.08, softness: 0.08),
                      luma: Window(center: 0.6, width: 0.3, softness: 0.3), gamma: 1.4)
    }

    static func hslQualifier() throws -> Qualifier {
        try Qualifier(space: .hsl, hue: Window(center: 200, width: 60, softness: 30),
                      saturation: Window(center: 0.6, width: 0.6, softness: 0.3),
                      luma: Window(center: 0.5, width: 0.6, softness: 0.3), invert: true, gamma: 0.8)
    }

    static func innerStages() throws -> [TransformStage] {
        try [
            .primaryGrade(PrimaryGrade(encoding: ColorPipeline.linearRec2020, exposureStops: 0.4, contrast: 1.15,
                                       saturation: 1.3)),
            .liftGammaGain(LiftGammaGain(lift: SIMD3(0.01, 0, -0.01), gamma: SIMD3(1.05, 1, 0.95),
                                         gain: SIMD3(1.04, 1, 0.97)))
        ]
    }

    static let linearSamples: [SIMD4<Float>] = {
        let levels: [Float] = [-0.05, 0, 0.002, 0.01, 0.05, 0.18, 0.4, 0.7, 1, 2.5, 8]
        return levels.flatMap { r in levels.flatMap { g in levels.map { b in SIMD4(r, g, b, 0.375) } } }
    }()

    static let extremeSamples: [SIMD4<Float>] = [
        SIMD4(.greatestFiniteMagnitude, -.greatestFiniteMagnitude, 0, 1),
        SIMD4(.greatestFiniteMagnitude, .greatestFiniteMagnitude, .greatestFiniteMagnitude, 0.5),
        SIMD4(-.greatestFiniteMagnitude, 0, .leastNonzeroMagnitude, 0.25),
        SIMD4(.leastNonzeroMagnitude, -.leastNonzeroMagnitude, .leastNormalMagnitude, 0),
        SIMD4(1e30, 1e-30, -1e20, 1),
        SIMD4(-0.0, 0.0, -0.0, 1),
    ]

    static func coefficients(_ qualifier: Qualifier) -> [Float] {
        qualifier.metalStatements(rgb: "v.xyz", matte: "m", base: 0).coefficients
    }

    static func render(_ plan: TransformPlan, input: [SIMD4<Float>]) throws -> [SIMD4<Float>] {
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

private extension TransformStage {
    var primaryGrade: PrimaryGrade? {
        if case .primaryGrade(let s) = self { return s }
        return nil
    }
    var liftGammaGain: LiftGammaGain? {
        if case .liftGammaGain(let s) = self { return s }
        return nil
    }
}
