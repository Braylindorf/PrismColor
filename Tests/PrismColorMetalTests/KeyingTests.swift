import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite struct KeyingTests {
    /// Code-value green and blue screens, a non-primary teal key and a scene-linear green.
    static let keys: [SIMD3<Double>] = [
        SIMD3(0.15, 0.75, 0.2), SIMD3(0.1, 0.2, 0.8), SIMD3(0.1, 0.6, 0.5), SIMD3(0.02, 0.5, 0.04),
    ]
    static let rec709Weights = SIMD3(0.2126, 0.7152, 0.0722)

    // MARK: Keyer

    @Test func keyColorGivesMatteZeroExactly() throws {
        for key in Self.keys {
            let keyer = try ChromaKey(key: key)
            #expect(abs(keyer.keyStrength(key) - 1) <= 1e-15)
            // The key and the screen lit to 70% of it, where r = 0.3 reaches the default clip black.
            let screens = [key, key * 0.9, key * 0.71, key * 1.5]
            for screen in screens {
                #expect(keyer.keyMatte(screen) == 0)
                #expect(keyer.keyMatteFloat(SIMD3<Float>(screen)) == 0)
            }
            let plan = try TransformPlan(inputs: 3, stages: [.chromaKey(keyer)])
            let gpu = try Self.render(plan, input: screens.map { SIMD4(SIMD3<Float>($0), 0.5) })
            for output in gpu { #expect(output.w == 0) }
        }
    }

    @Test func neutralsAndSkinTonesGiveMatteOneExactly() throws {
        let neutrals = [0.0, 1e-6, 0.18, 0.5, 1, 37, 1e30, -0.05].map { SIMD3<Double>(repeating: $0) }
        let skin: [SIMD3<Double>] = [
            SIMD3(0.8, 0.55, 0.4), SIMD3(0.6, 0.4, 0.3), SIMD3(0.95, 0.75, 0.6), SIMD3(0.35, 0.22, 0.15),
            SIMD3(0.45, 0.3, 0.25), SIMD3(0.7, 0.5, 0.42),
        ]
        let others: [SIMD3<Double>] = [SIMD3(0.9, 0.1, 0.1), SIMD3(0.8, 0.2, 0.7)]
        let foreground = neutrals + skin + others
        for key in Self.keys {
            for edge in [ChromaKey.Edge.smooth, .linear] {
                let keyer = try ChromaKey(key: key, edge: edge)
                for color in foreground {
                    #expect(keyer.keyMatte(color) == 1, "\(key) \(color)")
                    #expect(keyer.keyMatteFloat(SIMD3<Float>(color)) == 1)
                }
                for gray in neutrals { #expect(keyer.keyStrength(gray) == 0) }
                let plan = try TransformPlan(inputs: 3, stages: [.chromaKey(keyer)])
                let gpu = try Self.render(plan, input: foreground.map { SIMD4(SIMD3<Float>($0), 0.25) })
                for output in gpu { #expect(output.w == 1) }
            }
        }
    }

    @Test func greenKeyIsTheGreenMinusMaximumDifference() throws {
        // For a key with equal red and blue, S = (G − max(R, B)) / (k_G − k_R).
        let keyer = try ChromaKey(key: SIMD3(0, 1, 0))
        let linear = try ChromaKey(key: SIMD3(0.2, 0.8, 0.2), edge: .linear)
        for color in [SIMD3(0.2, 0.6, 0.3), SIMD3(0.9, 0.4, 0.1), SIMD3(0.3, 0.9, 0.1), SIMD3(1.0, 1.0, 0.0)] {
            let difference = color.y - max(color.x, color.z)
            #expect(abs(keyer.keyStrength(color) - difference) <= 1e-15)
            #expect(abs(linear.keyStrength(color) - difference / 0.6) <= 1e-15)
        }
        // S = 0.3, r = 0.7, t = (0.7 − 0.3) / 0.6 = 2/3: smooth 3t² − 2t³ = 20/27.
        #expect(abs(keyer.keyMatte(SIMD3(0.2, 0.6, 0.3)) - 20.0 / 27) <= 1e-15)
        // S = 0.5, r = 0.5, t = 1/3 on the linear edge.
        #expect(abs(linear.keyMatte(SIMD3(0.2, 0.6, 0.3)) - 1.0 / 3) <= 1e-15)
        // Yellow and cyan sit on the 60° edge, S = 0, and stay foreground.
        #expect(keyer.keyMatte(SIMD3(1, 1, 0)) == 1)
        #expect(keyer.keyMatte(SIMD3(0, 1, 1)) == 1)
        // Gamma 2 takes the square root of the partial matte; clips stay exact.
        let gamma = try ChromaKey(key: SIMD3(0, 1, 0), gamma: 2)
        #expect(abs(gamma.keyMatte(SIMD3(0.2, 0.6, 0.3)) - (20.0 / 27).squareRoot()) <= 1e-15)
        #expect(gamma.keyMatte(SIMD3(0, 1, 0)) == 0)
        #expect(gamma.keyMatte(SIMD3(repeating: 0.4)) == 1)
    }

    @Test func edgeRampIsContinuousAndMonotoneInKeyStrength() throws {
        for key in Self.keys {
            let chroma = key - SIMD3(repeating: (key.x + key.y + key.z) / 3)
            // Gray plus s times the key's chroma has key strength s.
            func color(_ s: Double) -> SIMD3<Double> { SIMD3(repeating: 0.45) + s * chroma }
            for (edge, slope) in [(ChromaKey.Edge.smooth, 1.5), (.linear, 1.0)] {
                for (clipBlack, clipWhite) in [(0.3, 0.9), (0.05, 0.2), (-0.2, 1.4)] {
                    let keyer = try ChromaKey(key: key, clipBlack: clipBlack, clipWhite: clipWhite, edge: edge)
                    let step = 1.0 / 4096
                    var previousStrength = keyer.keyStrength(color(-0.5))
                    var previous = keyer.keyMatte(color(-0.5))
                    #expect(previous == 1)
                    for i in 1...(2 * 4096) {
                        let s = -0.5 + Double(i) * step
                        let strength = keyer.keyStrength(color(s))
                        let matte = keyer.keyMatte(color(s))
                        #expect(abs(strength - s) <= 1e-12)
                        #expect(strength > previousStrength)
                        #expect(matte <= previous)
                        #expect(previous - matte <= slope / (clipWhite - clipBlack) * (strength - previousStrength)
                                * (1 + 1e-9) + 1e-15)
                        previous = matte
                        previousStrength = strength
                    }
                    #expect(previous == 0)
                }
            }
            // Gamma keeps the ramp monotone and its ends exact.
            let gamma = try ChromaKey(key: key, gamma: 2.2)
            var previous = 1.0
            for i in 0...400 {
                let matte = gamma.keyMatte(color(Double(i) / 400))
                #expect(matte <= previous)
                previous = matte
            }
            #expect(previous == 0)
        }
    }

    @Test func keyerPassesRGBAndWritesLaneThree() throws {
        let keyer = try ChromaKey(key: Self.keys[0], clipBlack: 0.2, clipWhite: 0.7, gamma: 1.3)
        let plan = try TransformPlan(inputs: 3, stages: [.chromaKey(keyer)])
        let samples = Self.codeSamples
        let gpu = try Self.render(plan, input: samples)
        var partial = 0
        for (sample, output) in zip(samples, gpu) {
            let input = SIMD4<Double>(sample)
            let rgb = SIMD3(input.x, input.y, input.z)
            let result = try plan.referenceEvaluate(input)
            #expect(result.w == keyer.keyMatte(rgb))
            #expect(keyer.matte(rgb) == keyer.keyMatte(rgb))
            if result.w > 0 && result.w < 1 { partial += 1 }
            for lane in 0..<3 {
                #expect(result[lane].bitPattern == input[lane].bitPattern)
                #expect(output[lane].bitPattern == sample[lane].bitPattern)
            }
        }
        #expect(partial > 50)
    }

    // MARK: Spill

    @Test func spillLeavesNonSpillColorsExactlyUnchanged() throws {
        let colors: [SIMD3<Double>] = [
            SIMD3(repeating: 0), SIMD3(repeating: 0.18), SIMD3(repeating: 1), SIMD3(repeating: 37),
            SIMD3(0.8, 0.55, 0.4), SIMD3(0.6, 0.4, 0.3), SIMD3(0.9, 0.1, 0.1), SIMD3(0.9, 0.45, 0.1),
            SIMD3(-0.0, 0.0, -0.0),
        ]
        for key in Self.keys {
            for limit in [0.0, 0.5, 1] {
                let spill = try SpillSuppression(key: key, luminanceWeights: Self.rec709Weights, limit: limit)
                let plan = try TransformPlan(inputs: 3, stages: [.spillSuppress(spill)])
                let samples = colors.map { SIMD4(SIMD3<Float>($0), 0.5) }
                let gpu = try Self.render(plan, input: samples)
                for (color, output) in zip(colors, gpu) {
                    #expect(spill.excess(color) <= 0)
                    let result = spill.evaluate(color)
                    let float = spill.evaluateFloat(SIMD3<Float>(color))
                    for lane in 0..<3 {
                        #expect(result[lane].bitPattern == color[lane].bitPattern)
                        #expect(float[lane].bitPattern == Float(color[lane]).bitPattern)
                        #expect(output[lane].bitPattern == Float(color[lane]).bitPattern)
                    }
                    #expect(output.w == 0.5)
                }
            }
        }
    }

    @Test func spillReturnsKeyTintedNeutralsToNeutralAtTheirLuminance() throws {
        for key in Self.keys {
            let chroma = key - SIMD3(repeating: (key.x + key.y + key.z) / 3)
            for limit in [0.0, 1] {
                let spill = try SpillSuppression(key: key, luminanceWeights: Self.rec709Weights, limit: limit)
                let half = try SpillSuppression(key: key, luminanceWeights: Self.rec709Weights, limit: limit,
                                                strength: 0.5)
                let noRestore = try SpillSuppression(key: key, luminanceWeights: Self.rec709Weights, limit: limit,
                                                     luminanceRestore: 0)
                for (gray, amount) in [(0.5, 0.1), (0.18, 0.05), (2.0, 0.4), (0.02, 0.01)] {
                    let tinted = SIMD3(repeating: gray) + amount * chroma
                    let y = simd_dot(Self.rec709Weights, tinted)
                    let result = spill.evaluate(tinted)
                    // Exact up to Double rounding: the spread and luminance error stay at a few ulps.
                    #expect(simd_reduce_max(result) - simd_reduce_min(result) <= 1e-15 * max(1, gray))
                    #expect(abs(simd_dot(Self.rec709Weights, result) - y) <= 1e-15 * max(1, y))
                    #expect(abs(spill.excess(result)) <= 1e-15)
                    // Half strength halves the excess.
                    #expect(abs(half.excess(half.evaluate(tinted)) - spill.excess(tinted) / 2) <= 1e-15)
                    // Without luminance restore the channel mean is kept instead.
                    let kept = noRestore.evaluate(tinted)
                    #expect(abs((kept.x + kept.y + kept.z) - (tinted.x + tinted.y + tinted.z)) <= 1e-15 * max(1, 3 * gray))
                }
            }
        }
        // The worked green case: (0.5, 0.6, 0.5) has Rec.709 luminance 0.57152 and becomes that gray.
        let green = try SpillSuppression(key: SIMD3(0, 1, 0), luminanceWeights: Self.rec709Weights)
        let result = green.evaluate(SIMD3(0.5, 0.6, 0.5))
        #expect(simd_reduce_max(abs(result - SIMD3(repeating: 0.57152))) <= 1e-15)
    }

    @Test func spillRestoresLuminanceAndRemovesTheExcess() throws {
        // Every spilled color keeps its weighted luminance to Double rounding and loses its whole excess at σ = 1.
        let levels: [Double] = [0, 0.01, 0.05, 0.18, 0.4, 0.7, 1, 2.5]
        let colors = levels.flatMap { r in levels.flatMap { g in levels.map { b in SIMD3(r, g, b) } } }
        var worstLuminance = 0.0, worstExcess = 0.0
        for key in Self.keys {
            for limit in [0.0, 0.5, 1] {
                let weights = SIMD3(0.2627, 0.678, 0.0593)
                let spill = try SpillSuppression(key: key, luminanceWeights: weights * 3, limit: limit)
                var spilled = 0, luminance = 0.0, excess = 0.0
                for color in colors where spill.excess(color) > 0 {
                    spilled += 1
                    let result = spill.evaluate(color)
                    let y = simd_dot(weights, color)
                    luminance = max(luminance, abs(simd_dot(weights, result) - y) / max(y, 0.01))
                    excess = max(excess, abs(spill.excess(result)))
                }
                #expect(spilled > 40)
                worstLuminance = max(worstLuminance, luminance)
                worstExcess = max(worstExcess, excess)
            }
        }
        print("Spill suppression Double: luminance \(worstLuminance) of max(Y, 0.01), excess left \(worstExcess)")
        // Measured: luminance 5.0e-16, excess left 6.9e-16: Double rounding of the removal and restore.
        #expect(worstLuminance <= 2e-15)
        #expect(worstExcess <= 2e-15)
    }

    // MARK: Accuracy

    @Test func keyerMetalMatchesDouble() throws {
        let keyers = try [
            ChromaKey(key: Self.keys[0]),
            ChromaKey(key: Self.keys[1], clipBlack: 0.1, clipWhite: 0.5, edge: .linear),
            ChromaKey(key: Self.keys[2], clipBlack: 0.25, clipWhite: 0.8, gamma: 1.6),
        ]
        var worst = 0.0, worstFloat = 0.0
        for keyer in keyers {
            let plan = try TransformPlan(inputs: 3, stages: [.chromaKey(keyer)])
            let samples = Self.codeSamples
            let gpu = try Self.render(plan, input: samples)
            var partial = 0
            for (sample, output) in zip(samples, gpu) {
                let expected = try plan.referenceEvaluate(SIMD4<Double>(sample))
                if expected.w > 0 && expected.w < 1 { partial += 1 }
                for lane in 0..<3 { #expect(output[lane].bitPattern == sample[lane].bitPattern) }
                worst = max(worst, abs(Double(output.w) - expected.w))
                let float = keyer.keyMatteFloat(SIMD3(sample.x, sample.y, sample.z))
                worstFloat = max(worstFloat, abs(Double(float) - expected.w))
            }
            #expect(partial > 50)
        }
        print("Chroma key Metal: matte \(worst) (Float CPU \(worstFloat)); RGB bit-exact")
        // Measured: matte 6.6e-7 (Float CPU 6.2e-7). The steepest edge, smooth over clip range 0.55, has slope
        // 1.5 / 0.55 ≈ 2.7 per unit key strength, against a Float key strength error of about 2e-7.
        #expect(worst <= 1e-5)
        #expect(worstFloat <= 1e-5)
    }

    @Test func spillMetalMatchesDouble() throws {
        let stages = try [
            SpillSuppression(key: Self.keys[3], luminanceWeights: SIMD3(0.2627, 0.678, 0.0593)),
            SpillSuppression(key: Self.keys[1], luminanceWeights: Self.rec709Weights, limit: 0, strength: 0.7),
            SpillSuppression(key: Self.keys[2], luminanceWeights: Self.rec709Weights, limit: 0.5,
                             luminanceRestore: 0.5),
        ]
        var relative = 0.0, absolute = 0.0, relativeFloat = 0.0, codes = 0.0
        for spill in stages {
            let plan = try TransformPlan(inputs: 3, stages: [.spillSuppress(spill)])
            // Linear light, the stage's intended domain.
            let gpu = try Self.render(plan, input: Self.linearSamples)
            var spilled = 0
            for (sample, output) in zip(Self.linearSamples, gpu) {
                let expected = try plan.referenceEvaluate(SIMD4<Double>(sample))
                if spill.excess(SIMD3(expected.x, expected.y, expected.z)) != 0 { spilled += 1 }
                let float = spill.evaluateFloat(SIMD3(sample.x, sample.y, sample.z))
                for lane in 0..<3 {
                    let error = abs(Double(output[lane]) - expected[lane])
                    let floatError = abs(Double(float[lane]) - expected[lane])
                    if abs(expected[lane]) >= 0.1 {
                        relative = max(relative, error / abs(expected[lane]))
                        relativeFloat = max(relativeFloat, floatError / abs(expected[lane]))
                    } else {
                        absolute = max(absolute, error)
                    }
                }
                #expect(output.w == sample.w)
            }
            #expect(spilled > 300)
            // Code values in [−0.05, 1.1].
            let codeOutput = try Self.render(plan, input: Self.codeSamples)
            for (sample, output) in zip(Self.codeSamples, codeOutput) {
                let expected = try plan.referenceEvaluate(SIMD4<Double>(sample))
                for lane in 0..<3 { codes = max(codes, abs(Double(output[lane]) - expected[lane]) * 1023) }
            }
        }
        print("Spill suppression Metal: relative \(relative) above 0.1 (Float CPU \(relativeFloat)), "
              + "absolute \(absolute) below, \(codes) 10-bit codes")
        // Measured: relative 8.8e-7 (Float CPU 8.0e-7), absolute 8.6e-8, 9.6e-5 of a 10-bit code: Float rounding
        // of the channel differences and of the excess times the direction, which cancels against the channel.
        #expect(relative <= 3e-6)
        #expect(relativeFloat <= 3e-6)
        #expect(absolute <= 3e-7)
        #expect(codes <= 0.002)
    }

    @Test func noNaNForFiniteInput() throws {
        let keyer = try ChromaKey(key: Self.keys[2], clipBlack: 0.1, clipWhite: 0.1 + 1e-6, gamma: 3)
        let spill = try SpillSuppression(key: SIMD3(0, 2e-3, 0), luminanceWeights: Self.rec709Weights, limit: 0.3)
        let plan = try TransformPlan(inputs: 3, stages: [.chromaKey(keyer), .spillSuppress(spill)])
        let samples = Self.extremeSamples + Self.linearSamples
        let gpu = try Self.render(plan, input: samples)
        for (sample, output) in zip(samples, gpu) {
            let input = SIMD4<Double>(sample)
            let rgb = SIMD3(input.x, input.y, input.z)
            let cpu = try plan.referenceEvaluate(input)
            #expect((0...1).contains(keyer.keyMatte(rgb)))
            #expect((0...1).contains(keyer.keyMatteFloat(SIMD3(sample.x, sample.y, sample.z))))
            #expect((0...1).contains(output.w))
            for lane in 0..<4 {
                #expect(cpu[lane].isFinite)
                #expect(output[lane].isFinite, "\(sample) → \(output)")
            }
            for lane in 0..<3 { #expect(spill.evaluateFloat(SIMD3(sample.x, sample.y, sample.z))[lane].isFinite) }
        }
    }

    // MARK: Source and validation

    @Test func valueEditsKeepTheSource() throws {
        func program(_ stages: [TransformStage]) throws -> MetalProgram {
            try MetalProgram(TransformPlan(inputs: 3, stages: stages))
        }
        let a = try program([
            .chromaKey(ChromaKey(key: Self.keys[0])),
            .spillSuppress(SpillSuppression(key: Self.keys[0], luminanceWeights: Self.rec709Weights)),
        ])
        let b = try program([
            .chromaKey(ChromaKey(key: Self.keys[2], clipBlack: -0.1, clipWhite: 0.4, edge: .linear, gamma: 2.2)),
            .spillSuppress(SpillSuppression(key: Self.keys[1], luminanceWeights: SIMD3(1, 1, 1), limit: 0,
                                            strength: 0.3, luminanceRestore: 0)),
        ])
        #expect(a.source == b.source)
        #expect(a.coefficients != b.coefficients)
        #expect(a.coefficients.count == ChromaKey.coefficientCount + SpillSuppression.coefficientCount)
        #expect(a.source.contains("curves + 0;"))
        #expect(a.source.contains("curves + \(ChromaKey.coefficientCount);"))
        let reordered = try program([
            .spillSuppress(SpillSuppression(key: Self.keys[0], luminanceWeights: Self.rec709Weights)),
            .chromaKey(ChromaKey(key: Self.keys[0])),
        ])
        #expect(reordered.source != a.source)
    }

    @Test func rejectsInvalidParameters() throws {
        let green = SIMD3(0.1, 0.8, 0.2)
        let badKeys: [SIMD3<Double>] = [
            SIMD3(repeating: 0.5), SIMD3(0.5, 0.5, 0.5005), SIMD3(.nan, 1, 0), SIMD3(0, .infinity, 0),
            SIMD3(0, 2e6, 0),
        ]
        for key in badKeys {
            #expect(throws: ColorError.self) { try ChromaKey(key: key) }
            #expect(throws: ColorError.self) { try SpillSuppression(key: key, luminanceWeights: Self.rec709Weights) }
        }
        let badKeyers: [() throws -> ChromaKey] = [
            { try ChromaKey(key: green, clipBlack: 0.5, clipWhite: 0.5) },
            { try ChromaKey(key: green, clipBlack: 0.6, clipWhite: 0.5) },
            { try ChromaKey(key: green, clipBlack: .nan) },
            { try ChromaKey(key: green, clipWhite: 1e39) },
            { try ChromaKey(key: green, clipBlack: 0.5, clipWhite: 0.5 + 1e-45) },
            { try ChromaKey(key: green, gamma: 0) },
            { try ChromaKey(key: green, gamma: 1e-40) },
            { try ChromaKey(key: green, gamma: .infinity) },
        ]
        for make in badKeyers { #expect(throws: ColorError.self) { try make() } }
        let badSpills: [() throws -> SpillSuppression] = [
            { try SpillSuppression(key: green, luminanceWeights: SIMD3(0, 0, 0)) },
            { try SpillSuppression(key: green, luminanceWeights: SIMD3(-0.1, 1, 0.1)) },
            { try SpillSuppression(key: green, luminanceWeights: SIMD3(.nan, 1, 0)) },
            { try SpillSuppression(key: green, luminanceWeights: SIMD3(1e-50, 0, 0)) },
            { try SpillSuppression(key: green, luminanceWeights: Self.rec709Weights, limit: 1.5) },
            { try SpillSuppression(key: green, luminanceWeights: Self.rec709Weights, strength: -0.1) },
            { try SpillSuppression(key: green, luminanceWeights: Self.rec709Weights, luminanceRestore: .nan) },
        ]
        for make in badSpills { #expect(throws: ColorError.self) { try make() } }
        _ = try ChromaKey(key: SIMD3(0, 2e-3, 0))
        _ = try ChromaKey(key: green, clipBlack: -3, clipWhite: 4)
        _ = try SpillSuppression(key: green, luminanceWeights: SIMD3(0, 1, 0), limit: 0, strength: 0,
                                 luminanceRestore: 0)
        let keyer = try ChromaKey(key: green)
        let plan = try TransformPlan(inputs: 3, stages: [.chromaKey(keyer)])
        _ = try MetalProgram(plan)
        #expect(throws: ColorError.self) {
            try TransformPlan(inputs: 3, stages: [.channels([0, 1]), .chromaKey(keyer)])
        }
    }

    // MARK: Fixtures

    @Test func frozenV1Fixtures() throws {
        let keyer = try ChromaKey(key: Self.keys[0], clipBlack: 0.2, clipWhite: 0.7, gamma: 1.3)
        let teal = try ChromaKey(key: Self.keys[2], edge: .linear)
        let keyFixtures: [(ChromaKey, SIMD3<Double>, Double)] = [
            (keyer, SIMD3(0.3, 0.6, 0.35), 0.8112143528914535),
            (keyer, SIMD3(0.35, 0.55, 0.3), 0.9951374486980206),
            (teal, SIMD3(0.3, 0.55, 0.5), 0.33333333333333276),
            (teal, SIMD3(0.3, 0.5, 0.48), 0.5158730158730156),
        ]
        for (keyer, rgb, expected) in keyFixtures {
            #expect(abs(keyer.keyMatte(rgb) - expected) <= 1e-15)
        }
        let spill = try SpillSuppression(key: Self.keys[0], luminanceWeights: Self.rec709Weights, limit: 0.5,
                                         strength: 0.8)
        let spillFixtures: [(SIMD3<Double>, SIMD3<Double>)] = [
            (SIMD3(0.6, 0.75, 0.5), SIMD3(0.6982589924812029, 0.7120183909774436, 0.5869056090225564)),
            (SIMD3(0.3, 0.9, 0.2), SIMD3(0.6618013233082707, 0.7601471879699249, 0.5199968120300752)),
        ]
        for (rgb, expected) in spillFixtures {
            #expect(simd_reduce_max(abs(spill.evaluate(rgb) - expected)) <= 1e-15)
        }

        // Key, then suppress the spill, in a pipeline look.
        let encoding = ColorPipeline.linearRec2020
        let stages: [TransformStage] = [.chromaKey(keyer), .spillSuppress(spill)]
        let pipeline = try ColorPipeline(source: .scene(encoding), workingSpace: encoding,
                                         looks: .init(operations: [.init(stages: stages, in: encoding)]),
                                         view: .bypass, display: .export(encoding))
        let input = SIMD4(0.3, 0.6, 0.35, 1)
        let fixture = SIMD4(0.4626804511278195, 0.5371165413533835, 0.49388345864661654, 0.8112143528914535)
        let cpu = try pipeline.plan.referenceEvaluate(input)
        let gpu = try #require(Self.render(pipeline.plan, input: [SIMD4<Float>(input)]).first)
        #expect(simd_reduce_max(abs(cpu - fixture)) <= 1e-15)
        #expect(simd_reduce_max(abs(SIMD4<Double>(gpu) - fixture)) <= 1e-5)
    }

    // MARK: Helpers

    static let codeSamples: [SIMD4<Float>] = {
        let levels: [Float] = [-0.05, 0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1]
        return levels.flatMap { r in levels.flatMap { g in levels.map { b in SIMD4(r, g, b, 0.375) } } }
    }()

    static let linearSamples: [SIMD4<Float>] = {
        let levels: [Float] = [-0.05, 0, 0.002, 0.01, 0.05, 0.18, 0.4, 0.7, 1, 2.5, 8]
        return levels.flatMap { r in levels.flatMap { g in levels.map { b in SIMD4(r, g, b, 0.375) } } }
    }()

    static let extremeSamples: [SIMD4<Float>] = [
        SIMD4(.greatestFiniteMagnitude, -.greatestFiniteMagnitude, 0, 1),
        SIMD4(-.greatestFiniteMagnitude, .greatestFiniteMagnitude, -.greatestFiniteMagnitude, 1),
        SIMD4(.greatestFiniteMagnitude, .greatestFiniteMagnitude, .greatestFiniteMagnitude, 0.5),
        SIMD4(-.greatestFiniteMagnitude, 0, .leastNonzeroMagnitude, 0.25),
        SIMD4(0, .greatestFiniteMagnitude, 0, 0.25),
        SIMD4(.leastNonzeroMagnitude, -.leastNonzeroMagnitude, .leastNormalMagnitude, 0),
        SIMD4(1e30, 1e-30, -1e20, 1),
        SIMD4(-0.0, 0.0, -0.0, 1),
    ]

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
