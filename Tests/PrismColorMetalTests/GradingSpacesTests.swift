import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite struct GradingSpacesTests {
    private static let spaces: [GradingSpace] = [.oklab(.rec709), .oklab(.rec2020), .oklch(.rec709), .oklch(.rec2020),
                                                 .hsl, .hsv]

    // MARK: OKLab against the publication

    /// Ottosson, "A perceptual color space for image processing", `linear_srgb_to_oklab` and
    /// `oklab_to_linear_srgb`, coefficients as printed, evaluated in `Double`.
    private static func publishedForward(_ c: SIMD3<Double>) -> SIMD3<Double> {
        let l = 0.4122214708 * c.x + 0.5363325363 * c.y + 0.0514459929 * c.z
        let m = 0.2119034982 * c.x + 0.6806995451 * c.y + 0.1073969566 * c.z
        let s = 0.0883024619 * c.x + 0.2817188376 * c.y + 0.6299787005 * c.z
        let l_ = cbrt(l), m_ = cbrt(m), s_ = cbrt(s)
        return SIMD3(0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
                     1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
                     0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_)
    }

    private static func publishedInverse(_ c: SIMD3<Double>) -> SIMD3<Double> {
        let l_ = c.x + 0.3963377774 * c.y + 0.2158037573 * c.z
        let m_ = c.x - 0.1055613458 * c.y - 0.0638541728 * c.z
        let s_ = c.x - 0.0894841775 * c.y - 1.2914855480 * c.z
        let l = l_ * l_ * l_, m = m_ * m_ * m_, s = s_ * s_ * s_
        return SIMD3(4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s,
                     -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s,
                     -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s)
    }

    @Test func matchesPublishedCode() {
        let forward = GradingSpaceConversion(.oklab(.rec709))
        let inverse = GradingSpaceConversion(.oklab(.rec709), inverse: true)
        var forwardError = 0.0, inverseError = 0.0, publishedRoundTrip = 0.0
        // White, black, primaries and secondaries, then the positive sweep `cbrt` accepts in the published code.
        let corners = (0..<8).map { (i: Int) -> SIMD3<Double> in
            let r = i & 1, g = (i >> 1) & 1, b = (i >> 2) & 1
            return SIMD3<Double>(Double(r), Double(g), Double(b))
        }
        for rgb in corners + Self.patches(count: 512, low: 0, high: 4) {
            forwardError = max(forwardError, simd_reduce_max(abs(forward.evaluate(rgb) - Self.publishedForward(rgb))))
            let lab = Self.publishedForward(rgb)
            inverseError = max(inverseError, simd_reduce_max(abs(inverse.evaluate(lab) - Self.publishedInverse(lab))))
            publishedRoundTrip = max(publishedRoundTrip, simd_reduce_max(abs(Self.publishedInverse(lab) - rgb)))
        }
        print("OKLab vs published code: forward", forwardError, "inverse", inverseError,
              "published round trip", publishedRoundTrip)
        // The forward matrices are the published ones; `pow(x, 1/3)` and `cbrt` differ by a few ULPs
        // (measured 8.9e-16). The engine inverts the printed forward matrices exactly. The printed inverses
        // are not exact inverses of the printed forward matrices: the published code's own round trip is
        // off by as much as the engine's inverse differs from it (both measured 9.6e-7 in linear RGB up to 4).
        #expect(forwardError <= 2e-15)
        #expect(inverseError <= 2e-6)
        #expect(publishedRoundTrip <= 2e-6)
    }

    @Test func publishedXYZTable() throws {
        // Ottosson, "Table of example XYZ and Oklab pairs", rounded by the publication to three decimals.
        let table: [(xyz: SIMD3<Double>, lab: SIMD3<Double>)] = [
            (SIMD3(0.950, 1.000, 1.089), SIMD3(1.000, 0.000, 0.000)),
            (SIMD3(1.000, 0.000, 0.000), SIMD3(0.450, 1.236, -0.019)),
            (SIMD3(0.000, 1.000, 0.000), SIMD3(0.922, -0.671, 0.263)),
            (SIMD3(0.000, 0.000, 1.000), SIMD3(0.153, -1.415, -0.449)),
        ]
        // XYZ → linear sRGB from the BT.709-6 primaries and D65 white, the publication's RGB entry point.
        let p = [SIMD2(0.64, 0.33), SIMD2(0.30, 0.60), SIMD2(0.15, 0.06)]
        func xyz(_ c: SIMD2<Double>) -> SIMD3<Double> { SIMD3(c.x / c.y, 1, (1 - c.x - c.y) / c.y) }
        let primaries = simd_double3x3(columns: (xyz(p[0]), xyz(p[1]), xyz(p[2])))
        let npm = primaries * simd_double3x3(diagonal: primaries.inverse * xyz(SIMD2(0.3127, 0.3290)))
        let forward = GradingSpaceConversion(.oklab(.rec709))
        var worst = 0.0
        for row in table {
            let lab = forward.evaluate(npm.inverse * row.xyz)
            worst = max(worst, simd_reduce_max(abs(lab - row.lab)))
        }
        print("OKLab vs published XYZ table", worst)
        // Half a printed digit, plus the gap between this sRGB matrix and the higher-precision one the
        // publication's combined matrix came from (measured 4.0e-4).
        #expect(worst <= 1e-3)
    }

    // MARK: Frozen fixtures

    private static let fixtureInputs: [SIMD3<Double>] = [
        SIMD3(1, 1, 1), SIMD3(0, 0, 0), SIMD3(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1), SIMD3(0.18, 0.18, 0.18),
        SIMD3(-0.05, 0.4, 2.5), SIMD3(4, -0.2, 0.3),
    ]

    /// `VideoBehaviorVersion.v1` outputs for `fixtureInputs`, in `spaces` order.
    private static let fixtureOutputs: [[SIMD3<Double>]] = [
        [SIMD3(0.9999999934735462, 8.095285553011422e-11, 3.727390762708893e-08), SIMD3(0, 0, 0),
         SIMD3(0.6279553606145516, 0.22486306106597398, 0.1258462985307351),
         SIMD3(0.8664396115356694, -0.23388757418790818, 0.17949847989672985),
         SIMD3(0.4520137183853429, -0.03245698416876397, -0.3115281476783751),
         SIMD3(0.5646216136436402, 4.570765987921277e-11, 2.1045653997298075e-08),
         SIMD3(0.7818045831206245, -0.0731003837571057, -0.3106478889367069),
         SIMD3(0.9597479941431595, 0.4465064589384604, 0.10348240695603905)],
        [SIMD3(0.9999999934735462, 8.095285553011422e-11, 3.727390762708893e-08), SIMD3(0, 0, 0),
         SIMD3(0.6870890389267055, 0.3327304176413114, 0.1494382532233718),
         SIMD3(0.8297772119895541, -0.41577436740512763, 0.21556252739679138),
         SIMD3(0.4234482579574111, -0.16137844088910802, -0.3471324511215633),
         SIMD3(0.56462161364364, 4.570810396842262e-11, 2.1045653886275772e-08),
         SIMD3(0.7369025968117388, -0.2655017901249096, -0.35578632870973115),
         SIMD3(1.0621973673678795, 0.6239083603798941, 0.13782323944635655)],
        [SIMD3(0.9999999934735462, 0, 0), SIMD3(0, 0, 0),
         SIMD3(0.6279553606145516, 0.2576833077361567, 29.233885192342633),
         SIMD3(0.8664396115356694, 0.2948272403370167, 142.49533888780996),
         SIMD3(0.4520137183853429, 0.31321437166460114, 264.052020638055),
         SIMD3(0.5646216136436402, 0, 0),
         SIMD3(0.7818045831206245, 0.31913285165627925, 256.7582981904955),
         SIMD3(0.9597479941431595, 0.45834116815226006, 13.048510266353498)],
        [SIMD3(0.9999999934735462, 0, 0), SIMD3(0, 0, 0),
         SIMD3(0.6870890389267055, 0.36474829999633185, 24.186141290210898),
         SIMD3(0.8297772119895541, 0.46833271059026665, 152.5950508757404),
         SIMD3(0.4234482579574111, 0.38281057953701314, 245.06674976646107),
         SIMD3(0.56462161364364, 0, 0),
         SIMD3(0.7369025968117388, 0.4439314274257686, 233.26824860802418),
         SIMD3(1.0621973673678795, 0.6389498317422233, 12.45675969109608)],
        [SIMD3(0, 0, 1), SIMD3(0, 0, 0), SIMD3(0, 1, 0.5), SIMD3(120, 1, 0.5), SIMD3(240, 1, 0.5), SIMD3(0, 0, 0.18),
         SIMD3(229.41176470588238, 5.666666666666664, 1.225), SIMD3(352.85714285714283, 2.3333333333333335, 1.9)],
        [SIMD3(0, 0, 1), SIMD3(0, 0, 0), SIMD3(0, 1, 1), SIMD3(120, 1, 1), SIMD3(240, 1, 1), SIMD3(0, 0, 0.18),
         SIMD3(229.41176470588238, 1.02, 2.5), SIMD3(352.85714285714283, 1.05, 4)],
    ]

    private static let gradeFixture: LiftGammaGain = {
        do {
            return try LiftGammaGain(lift: SIMD3(0.02, -0.01, 0), gamma: SIMD3(1.1, 1, 0.9),
                                     gain: SIMD3(1.05, 1, 0.95), offset: SIMD3(0, 0.01, -0.01), masterLift: 0.01,
                                     masterGamma: 1.2, masterGain: 1.1, masterOffset: 0.005)
        } catch { preconditionFailure("The fixture grade is valid.") }
    }()

    private static let gradeOutputs: [SIMD3<Double>] = [
        SIMD3(1.1203485168667688, 1.0976645188807435, 1.0365983156443077),
        SIMD3(0.08329149298650679, 0.015, 0.00965036406284649),
        SIMD3(1.1203485168667688, 0.015, 0.00965036406284649),
        SIMD3(0.08329149298650679, 1.0976645188807435, 0.00965036406284649),
        SIMD3(0.08329149298650679, 0.015, 1.0365983156443077),
        SIMD3(0.3402504768457182, 0.27435083976241076, 0.2168460845537217),
        SIMD3(-0.04928275778915364, 0.5195186563161721, 2.4145980480438114),
        SIMD3(3.138497479598795, -0.2681515221894716, 0.3440023846294694),
    ]

    /// Gray luminance → (exposure in stops, weights) for `ZoneMasks.standard`.
    private static let zoneFixtures: [(gray: Double, exposure: Double, weights: SIMD4<Double>)] = [
        (-1, -32, SIMD4(1, 0, 0, 0)), (0, -32, SIMD4(1, 0, 0, 0)),
        (0.001, -7.491853096329675, SIMD4(1, 0, 0, 0)), (0.01, -4.169925001442312, SIMD4(1, 0, 0, 0)),
        (0.0225, -3, SIMD4(0.7407407407407407, 0.25925925925925924, 0, 0)),
        (0.05, -1.84799690655495, SIMD4(0.19452969424979438, 0.8054703057502056, 0, 0)),
        (0.18, 0, SIMD4(0, 1, 0, 0)),
        (0.5, 1.4739311883324122, SIMD4(0, 0.8581544339799277, 0.14184556602007223, 0)),
        (1, 2.473931188332412, SIMD4(0, 0.1711641211862479, 0.8288358788137521, 0)),
        (2, 3.473931188332412, SIMD4(0, 0, 1, 0)),
        (5, 4.795859283219775, SIMD4(0, 0, 0.050523246356899754, 0.9494767536431002)),
        (20, 6.795859283219775, SIMD4(0, 0, 0, 1)),
    ]

    @Test func frozenFixturesV1() {
        // Printed shortest round-trip decimals: each value reproduces to within 2 ULPs of its magnitude.
        func close(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 2 * max(abs(b), 1e-300).ulp }
        for (space, outputs) in zip(Self.spaces, Self.fixtureOutputs) {
            let conversion = GradingSpaceConversion(space, behavior: .v1)
            for (input, expected) in zip(Self.fixtureInputs, outputs) {
                let actual = conversion.evaluate(input)
                #expect((0..<3).allSatisfy { close(actual[$0], expected[$0]) }, "\(space) \(input) → \(actual)")
            }
        }
        for (input, expected) in zip(Self.fixtureInputs, Self.gradeOutputs) {
            let actual = Self.gradeFixture.evaluate(input)
            #expect((0..<3).allSatisfy { close(actual[$0], expected[$0]) }, "grade \(input) → \(actual)")
        }
        let zones = ZoneMasks.standard(behavior: .v1)
        #expect(zones.luminanceWeights == ZoneMasks.rec709Luminance && zones.midGray == 0.18)
        #expect(zones.shadowsToMidtones == -4 ... -1 && zones.midtonesToHighlights == 1...3
                && zones.highlightsToSpecular == 3.5...5)
        for fixture in Self.zoneFixtures {
            let rgb = SIMD3(repeating: fixture.gray)
            #expect(close(zones.exposure(rgb), fixture.exposure))
            let weights = zones.weights(rgb)
            #expect((0..<4).allSatisfy { close(weights[$0], fixture.weights[$0]) }, "\(fixture.gray) → \(weights)")
        }
    }

    // MARK: Neutrals, round trips and range

    @Test func neutralsHaveZeroChromaAndHue() {
        let grays = [-16.0, -1, -0.18, -0.0, 0, 1e-6, 0.18, 1, 100, 1e6]
        for gray in grays {
            let rgb = SIMD3(repeating: gray)
            for primaries in [OKLabPrimaries.rec709, .rec2020] {
                let lab = GradingSpaceConversion(.oklab(primaries)).evaluate(rgb)
                // The publication's ten-decimal coefficients leave b ≈ 3.73e-8 · L on the neutral axis.
                #expect(abs(lab.y) <= 1e-9 * abs(lab.x) && abs(lab.z) <= 4e-8 * abs(lab.x))
                #expect((lab.x < 0) == (gray < 0) || gray == 0)
                let lch = GradingSpaceConversion(.oklch(primaries)).evaluate(rgb)
                let lchFloat = GradingSpaceConversion(.oklch(primaries)).evaluateFloat(SIMD3<Float>(rgb))
                #expect(lch.y == 0 && lch.z == 0 && lchFloat.y == 0 && lchFloat.z == 0)
                #expect(lch.x == lab.x)
            }
            for space in [GradingSpace.hsl, .hsv] {
                let value = GradingSpaceConversion(space).evaluate(rgb)
                #expect(value == SIMD3(0, 0, gray))
                let back = GradingSpaceConversion(space, inverse: true).evaluate(value)
                #expect(back == rgb)
            }
        }
    }

    @Test func hexconeDefinitions() {
        let hsv = GradingSpaceConversion(.hsv), hsl = GradingSpaceConversion(.hsl)
        // Smith 1978 sectors: secondaries at 60° steps, ties resolved in R, G, B order.
        let secondaries: [(SIMD3<Double>, Double)] = [(SIMD3(1, 1, 0), 60), (SIMD3(0, 1, 1), 180), (SIMD3(1, 0, 1), 300)]
        for (rgb, hue) in secondaries {
            #expect(hsv.evaluate(rgb) == SIMD3(hue, 1, 1))
            #expect(hsl.evaluate(rgb) == SIMD3(hue, 1, 0.5))
        }
        // Extended range: S = C/|V| and C/|1 − |2L − 1||; above 1 means a channel left [0, 1].
        #expect(hsv.evaluate(SIMD3(2, 1, 1)) == SIMD3(0, 0.5, 2))
        #expect(hsl.evaluate(SIMD3(2, 1, 1)) == SIMD3(0, 1, 1.5))
        #expect(hsv.evaluate(SIMD3(-1, -2, -2)) == SIMD3(0, 1, -1))
        #expect(hsl.evaluate(SIMD3(-1, -2, -2)) == SIMD3(0, 1 / 3.0, -1.5))
        #expect(hsv.evaluate(SIMD3(1, -1, -1)) == SIMD3(0, 2, 1))
        // Zero denominators with positive chroma give the saturation limit.
        #expect(hsv.evaluate(SIMD3(0, -1, -1)) == SIMD3(0, GradingSpace.saturationLimit, 0))
        #expect(hsl.evaluate(SIMD3(1, -1, -1)) == SIMD3(0, GradingSpace.saturationLimit, 0))
        #expect(hsl.evaluate(SIMD3(1.5, 0.5, 0.5)) == SIMD3(0, GradingSpace.saturationLimit, 1))
        // The inverse wraps any finite hue.
        let inverse = GradingSpaceConversion(.hsv, inverse: true)
        for hue in [-360.0, 0, 360, 720] {
            let rgb = inverse.evaluate(SIMD3(hue + 120, 1, 1))
            #expect(simd_reduce_max(abs(rgb - SIMD3(0, 1, 0))) <= 1e-15)
        }
        #expect(inverse.evaluate(SIMD3(-60, 1, 1)) == SIMD3(1, 0, 1))
    }

    @Test(arguments: spaces) func roundTripsInStartingDomain(space: GradingSpace) {
        let forward = GradingSpaceConversion(space), inverse = GradingSpaceConversion(space, inverse: true)
        var errors = ErrorMaxima(), floatErrors = ErrorMaxima()
        for rgb in Self.patches(count: 4096, low: -1, high: 16) + Self.patches(count: 512, low: -0.1, high: 0.1) {
            errors.include(inverse.evaluate(forward.evaluate(rgb)), expected: rgb)
            let float = SIMD3<Float>(rgb)
            floatErrors.include(SIMD3<Double>(inverse.evaluateFloat(forward.evaluateFloat(float))),
                                expected: SIMD3<Double>(float))
        }
        print("\(space) round trip over [-1, 16]: Double", errors, "Float", floatErrors)
        // Linear RGB, relative to the largest channel above 0.1. OKLab's cube triples the cube root's
        // rounding; hexcone hue and saturation reconstruct to a few ULPs of the largest channel.
        // Measured maxima: OKLab 7.7e-15 relative and 6.5e-16 below the floor in Double, 3.4e-6 and 3.8e-7
        // in Float; hexcone 1.7e-15 and 2.3e-16 in Double, 8.1e-7 and 1.2e-7 in Float.
        switch space {
        case .oklab, .oklch:
            #expect(errors.relative <= 4e-14 && errors.belowFloor <= 4e-15)
            #expect(floatErrors.relative <= 2e-5 && floatErrors.belowFloor <= 2e-6)
        case .hsl, .hsv:
            #expect(errors.relative <= 1e-14 && errors.belowFloor <= 1e-15)
            #expect(floatErrors.relative <= 4e-6 && floatErrors.belowFloor <= 4e-7)
        }
    }

    @Test func extendedRangeIsFinite() {
        let extremes: [Double] = [-1e30, -65504, -1, -1e-30, 0, 1e-30, 1, 65504, 1e30]
        for space in Self.spaces {
            let forward = GradingSpaceConversion(space), inverse = GradingSpaceConversion(space, inverse: true)
            for r in extremes { for g in extremes { for b in extremes {
                let rgb = SIMD3(r, g, b)
                let value = forward.evaluate(rgb), float = forward.evaluateFloat(SIMD3<Float>(rgb))
                let back = inverse.evaluate(value), backFloat = inverse.evaluateFloat(float)
                #expect((0..<3).allSatisfy { value[$0].isFinite && float[$0].isFinite }, "\(space) \(rgb)")
                #expect((0..<3).allSatisfy { back[$0].isFinite && backFloat[$0].isFinite }, "\(space) \(rgb)")
            } } }
        }
        // The OKLab inverse cubes LMS′, so it is finite for |L|, |a|, |b| up to 1e12 in Float.
        for space in [GradingSpace.oklab(.rec709), .oklab(.rec2020), .oklch(.rec709), .oklch(.rec2020)] {
            let inverse = GradingSpaceConversion(space, inverse: true)
            for value in [SIMD3(1e12, 1e12, -1e12), SIMD3(-1e12, -1e12, 1e12), SIMD3(1e12, 1e12, 359)] {
                let float = inverse.evaluateFloat(SIMD3<Float>(value))
                #expect((0..<3).allSatisfy { float[$0].isFinite && inverse.evaluate(value)[$0].isFinite })
            }
        }
        // Negative linear values stay negative through the odd cube root.
        let lab = GradingSpaceConversion(.oklab(.rec709)).evaluate(SIMD3(-1, -1, -1))
        #expect(abs(lab.x + 0.9999999934735462) <= 2e-16)
    }

    // MARK: Lift, gamma, gain and offset

    @Test func liftGammaGainDefinition() throws {
        let identity = LiftGammaGain.identity
        #expect(try LiftGammaGain() == identity)
        for rgb in Self.patches(count: 256, low: -4, high: 16) + [SIMD3(0, -0.0, 1)] {
            #expect(identity.evaluate(rgb) == rgb + 0)
            #expect(identity.evaluateFloat(SIMD3<Float>(rgb)) == SIMD3<Float>(rgb) + 0)
        }
        // Lift moves black and keeps 1, gain scales about 0, gamma bends between, offset adds after.
        let lift = try LiftGammaGain(lift: SIMD3(0.1, 0, 0), masterLift: 0.1)
        #expect(lift.evaluate(SIMD3(0, 0, 0)) == SIMD3(0.2, 0.1, 0.1))
        #expect(lift.evaluate(SIMD3(1, 1, 1)) == SIMD3(1, 1, 1))
        let gain = try LiftGammaGain(gain: SIMD3(2, 1, 1), masterGain: 0.5)
        #expect(gain.evaluate(SIMD3(0.5, 0.5, 0)) == SIMD3(0.5, 0.25, 0))
        let gamma = try LiftGammaGain(gamma: SIMD3(2, 1, 0.5))
        #expect(gamma.evaluate(SIMD3(0.25, 0.25, 0.25)) == SIMD3(0.5, 0.25, 0.0625))
        #expect(gamma.evaluate(SIMD3(-0.25, -0.25, -0.25)) == SIMD3(-0.5, -0.25, -0.0625))
        let offset = try LiftGammaGain(offset: SIMD3(0.1, 0, -0.1), masterOffset: 0.05)
        #expect(simd_reduce_max(abs(offset.evaluate(SIMD3(0.5, 0.5, 0.5)) - SIMD3(0.65, 0.55, 0.45))) <= 1e-16)

        for rgb in Self.patches(count: 256, low: -8, high: 16) {
            let graded = Self.gradeFixture.evaluate(rgb), float = Self.gradeFixture.evaluateFloat(SIMD3<Float>(rgb))
            #expect((0..<3).allSatisfy { graded[$0].isFinite && float[$0].isFinite })
        }
        for invalid in [0.0, -1, .infinity, .nan, 1e-300] {
            #expect(throws: ColorError.self) { try LiftGammaGain(gamma: SIMD3(1, invalid, 1)) }
        }
        #expect(throws: ColorError.self) { try LiftGammaGain(masterGamma: 0) }
        #expect(throws: ColorError.self) { try LiftGammaGain(lift: SIMD3(.nan, 0, 0)) }
        #expect(throws: ColorError.self) { try LiftGammaGain(masterGain: 1e300) }
        #expect(throws: ColorError.self) { try LiftGammaGain(offset: SIMD3(0, 0, .infinity)) }
    }

    // MARK: Lift, gamma, gain and offset as a stage, and color wheels

    private static func grade(_ lift: SIMD3<Double> = .zero, _ gamma: SIMD3<Double> = .one,
                              _ gain: SIMD3<Double> = .one, _ offset: SIMD3<Double> = .zero,
                              master: SIMD4<Double> = SIMD4(0, 1, 1, 0),
                              mode: LiftGammaGain.Mode = .perChannel) -> LiftGammaGain {
        do {
            return try LiftGammaGain(lift: lift, gamma: gamma, gain: gain, offset: offset, masterLift: master.x,
                                     masterGamma: master.y, masterGain: master.z, masterOffset: master.w, mode: mode)
        } catch { preconditionFailure("The test grade is valid.") }
    }

    /// The test grades: the fixture's values per channel and in color wheels with Rec.709 and AP1 weights.
    private static let ap1Weights = LiftGammaGain.luminanceWeights(ColorPipeline.acesCCT)
    private static let wheelsFixture = grade(SIMD3(0.02, -0.01, 0), SIMD3(1.1, 1, 0.9), SIMD3(1.05, 1, 0.95),
                                             SIMD3(0, 0.01, -0.01), master: SIMD4(0.01, 1.2, 1.1, 0.005),
                                             mode: .luminancePreserving())
    private static let ap1WheelsFixture = grade(SIMD3(0.02, -0.01, 0), SIMD3(1.1, 1, 0.9), SIMD3(1.05, 1, 0.95),
                                                SIMD3(0, 0.01, -0.01), master: SIMD4(0.01, 1.2, 1.1, 0.005),
                                                mode: .luminancePreserving(weights: ap1Weights))

    /// `VideoBehaviorVersion.v1` outputs for `fixtureInputs`: `wheelsFixture`, then `ap1WheelsFixture`.
    private static let wheelsOutputs: [[SIMD3<Double>]] = [
        [SIMD3(1.1099348787686105, 1.0872508807825851, 1.0261846775461494),
         SIMD3(0.08248426526367146, 0.014192772277164667, 0.008843136340011158),
         SIMD3(1.1242784838071092, 0.018929966940340243, 0.013580331003186735),
         SIMD3(0.06580201072410219, 1.080175036618339, -0.007839118199558105),
         SIMD3(0.08482291476474213, 0.016531421778235342, 1.038129737422543),
         SIMD3(0.3302010526529521, 0.26430141556964465, 0.20679666036095562),
         SIMD3(-0.06303681546973412, 0.5057645986355916, 2.400843990363231),
         SIMD3(3.206271326578938, -0.2003776752093282, 0.4117762316096128)],
        [SIMD3(1.1074518961852715, 1.0847678981992461, 1.0237016949628104),
         SIMD3(0.07831310682694467, 0.010021613840437886, 0.004671977903284377),
         SIMD3(1.1214359840670265, 0.01608746720025766, 0.010737831263104151),
         SIMD3(0.06258994743412602, 1.0769629733283628, -0.011051181489534271),
         SIMD3(0.08005217833800835, 0.01176068535150156, 1.0333590009958094),
         SIMD3(0.3252071010870952, 0.2593074640037878, 0.20180270879509873),
         SIMD3(-0.062205431594497256, 0.5065959825108285, 2.4016753742384678),
         SIMD3(3.221712029015679, -0.18493697277258764, 0.42721693404635336)],
    ]

    /// Wheel moves on the chroma plane at every 15°: lift, gamma, gain and offset alone, then all four with
    /// master values.
    private static let wheelMoves: [LiftGammaGain] = {
        let u = SIMD3<Double>(2, -1, -1) / 6.0.squareRoot(), v = SIMD3<Double>(0, 1, -1) / 2.0.squareRoot()
        return stride(from: 0.0, to: 360, by: 15).flatMap { degrees -> [LiftGammaGain] in
            let angle = degrees * .pi / 180
            let d = cos(angle) * u + sin(angle) * v
            let wheels = LiftGammaGain.Mode.luminancePreserving()
            return [grade(0.1 * d, mode: wheels), grade(.zero, 1 + 0.2 * d, mode: wheels),
                    grade(.zero, .one, 1 + 0.2 * d, mode: wheels), grade(.zero, .one, .one, 0.05 * d, mode: wheels),
                    grade(0.05 * d, 1 - 0.1 * d, 1 + 0.15 * d, -0.02 * d, master: SIMD4(-0.03, 1.15, 0.9, 0.02),
                          mode: .luminancePreserving(weights: ap1Weights))]
        }
    }()

    /// The grade's master values alone, in the per-channel mode.
    private static func masterOnly(_ grade: LiftGammaGain) -> LiftGammaGain {
        Self.grade(master: SIMD4(grade.masterLift, grade.masterGamma, grade.masterGain, grade.masterOffset))
    }

    private static func normalizedWeights(_ grade: LiftGammaGain) -> SIMD3<Double> {
        guard case .luminancePreserving(let w) = grade.mode else { return .zero }
        return w / w.sum()
    }

    @Test func liftGammaGainStageEqualsDefinition() throws {
        // The documented equations, transcribed per channel in Double.
        func reference(_ g: LiftGammaGain, _ rgb: SIMD3<Double>) -> SIMD3<Double> {
            var out = SIMD3<Double>()
            for c in 0..<3 {
                let lift = g.lift[c] + g.masterLift, gain = g.gain[c] * g.masterGain
                let gamma = g.gamma[c] * g.masterGamma, offset = g.offset[c] + g.masterOffset
                let t = gain * (rgb[c] + lift * (1 - rgb[c]))
                out[c] = copysign(pow(abs(t), 1 / gamma), t) + offset
            }
            return out
        }
        let grades = [Self.gradeFixture, LiftGammaGain.identity, try LiftGammaGain(gamma: SIMD3(2, 1, 0.5)),
                      try LiftGammaGain(lift: SIMD3(-0.2, 0.3, 0), gain: SIMD3(0.4, 3, 1), masterGamma: 0.7)]
        let inputs = Self.patches(count: 512, low: -8, high: 16) + Self.fixtureInputs
        for g in grades {
            let plan = try TransformPlan(inputs: 3, stages: [.liftGammaGain(g)])
            for rgb in inputs {
                let value = g.evaluate(rgb)
                // The stage keeps the per-channel equations bit for bit, and the plan reference is `evaluate`.
                #expect(value == reference(g, rgb), "\(g) \(rgb)")
                let planned = try plan.referenceEvaluate(SIMD4(rgb, 0.375))
                #expect(SIMD3(planned.x, planned.y, planned.z) == value && planned.w == 0.375)
            }
        }
        for g in Self.wheelMoves + [Self.wheelsFixture, Self.ap1WheelsFixture] {
            let plan = try TransformPlan(inputs: 3, stages: [.liftGammaGain(g)])
            for rgb in inputs {
                let planned = try plan.referenceEvaluate(SIMD4(rgb, 0.375))
                #expect(SIMD3(planned.x, planned.y, planned.z) == g.evaluate(rgb))
            }
        }

        // With per-channel values at identity, the wheels equal the master grade exactly.
        let masters = Self.grade(master: SIMD4(0.03, 1.3, 0.8, -0.02))
        let masterWheels = Self.grade(master: SIMD4(0.03, 1.3, 0.8, -0.02), mode: .luminancePreserving())
        let wheelIdentity = try LiftGammaGain(mode: .luminancePreserving(weights: Self.ap1Weights))
        for rgb in inputs + [SIMD3(0, -0.0, 1)] {
            #expect(masterWheels.evaluate(rgb) == masters.evaluate(rgb))
            #expect(masterWheels.evaluateFloat(SIMD3<Float>(rgb)) == masters.evaluateFloat(SIMD3<Float>(rgb)))
            #expect(wheelIdentity.evaluate(rgb) == rgb + 0)
            #expect(wheelIdentity.evaluateFloat(SIMD3<Float>(rgb)) == SIMD3<Float>(rgb) + 0)
        }
        #expect(try LiftGammaGain(mode: .luminancePreserving()) != LiftGammaGain.identity)

        // Weights: RP 177 luminance rows of the encodings' primaries and white.
        let rec709 = LiftGammaGain.luminanceWeights(
            try RGBEncoding(red: Chromaticity(0.64, 0.33), green: Chromaticity(0.30, 0.60),
                            blue: Chromaticity(0.15, 0.06), tone: GrayEncoding(transfer: .gamma(1))))
        print("Rec.709 luminance weights", rec709, "AP1", Self.ap1Weights)
        // BT.709-6 Part 1 item 3.2 prints the derived weights to four decimals.
        #expect(simd_reduce_max(abs(rec709 - ZoneMasks.rec709Luminance)) <= 5e-5)
        #expect(abs(rec709.sum() - 1) <= 4e-16 && abs(Self.ap1Weights.sum() - 1) <= 4e-16)

        // Validation.
        for weights in [SIMD3(-0.1, 1, 0.1), SIMD3(.nan, 1, 0), SIMD3(0, 0, 0), SIMD3(1e308, 1e308, 1e308),
                        SIMD3(0.2, .infinity, 0.1)] {
            #expect(throws: ColorError.self) { try LiftGammaGain(mode: .luminancePreserving(weights: weights)) }
        }
        // Negative per-channel and master gamma combine to a valid per-channel grade, but the master grade
        // the wheels keep needs its own positive gamma.
        _ = try LiftGammaGain(gamma: SIMD3(-1, -1, -1), masterGamma: -1)
        #expect(throws: ColorError.self) {
            try LiftGammaGain(gamma: SIMD3(-1, -1, -1), masterGamma: -1, mode: .luminancePreserving())
        }
        #expect(throws: ColorError.self) { try LiftGammaGain(masterGamma: 0, mode: .luminancePreserving()) }
        #expect(throws: ColorError.self) {
            try LiftGammaGain(gain: SIMD3(1e-39, 1e-39, 1e-39), masterGain: 1e39, mode: .luminancePreserving())
        }
        _ = try LiftGammaGain(gain: SIMD3(1e-39, 1e-39, 1e-39), masterGain: 1e39)
    }

    @Test func colorWheelsKeepLuma() {
        let inputs = Self.patches(count: 512, low: -0.25, high: 1.25) + Self.fixtureInputs
            // Negative and zero luma, and a zero-luma chromatic sample.
            + [SIMD3(-0.5, -0.2, -1), SIMD3(-0.0, 0, 0), SIMD3(1, -0.2126 / 0.7152, 0), SIMD3(-2, 0.3, 0.1)]
        var luma = ErrorMaxima(), lumaFloat = ErrorMaxima(), differences = ErrorMaxima()
        for g in Self.wheelMoves {
            let master = Self.masterOnly(g), w = Self.normalizedWeights(g)
            for rgb in inputs {
                let out = g.evaluate(rgb), kept = master.evaluate(rgb)
                let float = SIMD3<Double>(g.evaluateFloat(SIMD3<Float>(rgb)))
                let keptFloat = SIMD3<Double>(master.evaluateFloat(SIMD3<Float>(rgb)))
                // Luma error in the signal's units, relative to the larger of the graded and kept samples.
                luma.include(SIMD3(repeating: dot(w, out)), expected: SIMD3(repeating: dot(w, kept)),
                             scale: max(simd_reduce_max(abs(out)), simd_reduce_max(abs(kept))))
                lumaFloat.include(SIMD3(repeating: dot(w, float)), expected: SIMD3(repeating: dot(w, keptFloat)),
                                  scale: max(simd_reduce_max(abs(float)), simd_reduce_max(abs(keptFloat))))
                // The wheels keep the per-channel grade's channel differences.
                let full = Self.grade(g.lift, g.gamma, g.gain, g.offset,
                                      master: SIMD4(g.masterLift, g.masterGamma, g.masterGain, g.masterOffset))
                    .evaluate(rgb)
                differences.include(out - out.x, expected: full - full.x,
                                    scale: max(simd_reduce_max(abs(out)), simd_reduce_max(abs(full))))
            }
        }
        print("Wheels luma error: Double", luma, "Float", lumaFloat, "channel differences", differences)
        // ErrorMaxima units: the signal's own, relative to the larger of the two samples' largest channels above
        // 0.1 and absolute below. Luma matches to the rounding of the shift: measured 3.9e-16 relative and
        // 1.4e-17 below the floor in Double, 5.5e-8 and 4.0e-9 in Float; channel differences 4.1e-16 and 2.8e-17.
        #expect(luma.relative <= 1e-15 && luma.belowFloor <= 1e-16)
        #expect(lumaFloat.relative <= 2e-7 && lumaFloat.belowFloor <= 2e-8)
        #expect(differences.relative <= 1e-15 && differences.belowFloor <= 1e-16)

        // Finite input never gives NaN, even where a channel overflows the precision.
        let big = Self.grade(.zero, .one, SIMD3(4, 0.5, 1), mode: .luminancePreserving())
        for edge in [Double.greatestFiniteMagnitude, Double(Float.greatestFiniteMagnitude), 1e30] {
            for rgb in [SIMD3(edge, -edge, edge), SIMD3(edge, edge, edge), SIMD3(-edge, 0, edge)] {
                #expect((0..<3).allSatisfy { !big.evaluate(rgb)[$0].isNaN }, "\(rgb)")
                guard Float(edge).isFinite else { continue }
                #expect((0..<3).allSatisfy { !big.evaluateFloat(SIMD3<Float>(rgb))[$0].isNaN }, "\(rgb)")
            }
        }
    }

    @Test func frozenWheelsFixturesV1() {
        // Printed shortest round-trip decimals: each value reproduces to within 2 ULPs of its magnitude.
        func close(_ a: Double, _ b: Double) -> Bool { abs(a - b) <= 2 * max(abs(b), 1e-300).ulp }
        #expect(Self.wheelsFixture.behavior == .v1 && Self.wheelsFixture.mode == .luminancePreserving()
                && Self.wheelsFixture.mode == .luminancePreserving(weights: ZoneMasks.rec709Luminance))
        let ap1 = SIMD3(0.27222871678091454, 0.6740817658111482, 0.05368951740793704)
        #expect((0..<3).allSatisfy { close(Self.ap1Weights[$0], ap1[$0]) }, "\(Self.ap1Weights)")
        for (grade, outputs) in zip([Self.wheelsFixture, Self.ap1WheelsFixture], Self.wheelsOutputs) {
            for (input, expected) in zip(Self.fixtureInputs, outputs) {
                let actual = grade.evaluate(input)
                #expect((0..<3).allSatisfy { close(actual[$0], expected[$0]) }, "wheels \(input) → \(actual)")
            }
        }
    }

    @Test func zoneMasksPartitionUnity() throws {
        let zones = ZoneMasks.standard
        var previous = SIMD4<Double>(1, 0, 0, 0)
        var zPrevious = -Double.infinity
        for step in 0...2000 {
            let stops = -12 + Double(step) * 0.01
            let gray = 0.18 * exp2(stops)
            let rgb = SIMD3(repeating: gray)
            let w = zones.weights(rgb), f = zones.weightsFloat(SIMD3<Float>(rgb))
            #expect(abs(w.sum() - 1) <= 4e-16 && abs(f.sum() - 1) <= 2e-7)
            #expect((0..<4).allSatisfy { w[$0] >= 0 && w[$0] <= 1 && f[$0] >= 0 && f[$0] <= 1 })
            // Weight moves monotonically from shadows to specular as exposure rises.
            #expect(w.x <= previous.x && w.w >= previous.w)
            #expect(zones.exposure(rgb) > zPrevious)
            previous = w
            zPrevious = zones.exposure(rgb)
        }
        // Plateaus are exact outside the transitions.
        #expect(zones.weights(SIMD3(repeating: 0.18 * exp2(-4))) == SIMD4(1, 0, 0, 0))
        #expect(zones.weights(SIMD3(repeating: 0.18 * 2)) == SIMD4(0, 1, 0, 0))
        #expect(zones.weights(SIMD3(repeating: 0.18 * 8)) == SIMD4(0, 0, 1, 0))
        #expect(zones.weights(SIMD3(repeating: 0.18 * 32)) == SIMD4(0, 0, 0, 1))
        // Negative and tiny luminance hits the 2^-32 floor and is all shadow.
        #expect(zones.exposure(SIMD3(-3, 0.1, 0.1)) == -32)
        #expect(zones.weights(SIMD3(-1e30, 0, 0)) == SIMD4(1, 0, 0, 0))
        #expect(zones.weightsFloat(SIMD3(-1e30, 0, 0)) == SIMD4(1, 0, 0, 0))

        let rec2020 = ZoneMasks.standard(luminanceWeights: ZoneMasks.rec2020Luminance)
        #expect(abs(rec2020.exposure(SIMD3(0, 0.18 / 0.6780, 0))) <= 1e-15)
        _ = try ZoneMasks(shadowsToMidtones: -2 ... -1, midtonesToHighlights: -1...0, highlightsToSpecular: 0...1)
        #expect(throws: ColorError.self) {
            try ZoneMasks(shadowsToMidtones: -2...0, midtonesToHighlights: -1...1, highlightsToSpecular: 2...3)
        }
        #expect(throws: ColorError.self) {
            try ZoneMasks(shadowsToMidtones: 1...1, midtonesToHighlights: 2...3, highlightsToSpecular: 4...5)
        }
        #expect(throws: ColorError.self) {
            try ZoneMasks(midGray: 0, shadowsToMidtones: -2 ... -1, midtonesToHighlights: 1...2,
                          highlightsToSpecular: 3...4)
        }
        #expect(throws: ColorError.self) {
            try ZoneMasks(luminanceWeights: SIMD3(.nan, 0, 1), shadowsToMidtones: -2 ... -1,
                          midtonesToHighlights: 1...2, highlightsToSpecular: 3...4)
        }
    }

    // MARK: Metal

    @Test(arguments: [false, true]) func gradingSpacesOnMetal(inverse: Bool) throws {
        let patches = Self.patches(count: 2048, low: -1, high: 16) + Self.patches(count: 512, low: -0.1, high: 0.1)
            + Self.fixtureInputs
        for space in Self.spaces {
            let forward = GradingSpaceConversion(space)
            let conversion = GradingSpaceConversion(space, inverse: inverse)
            let inputs = inverse ? patches.map { SIMD3<Float>(forward.evaluate($0)) } : patches.map { SIMD3<Float>($0) }
            let results = try Self.runKernel(conversion.metalStatements("v.xyz"), inputs)
            var values = ErrorMaxima(), floats = ErrorMaxima(), hue = 0.0
            for (input, result) in zip(inputs, results) {
                let expected = conversion.evaluate(SIMD3<Double>(input))
                let actual = SIMD3<Double>(SIMD3(result.x, result.y, result.z))
                let float = SIMD3<Double>(conversion.evaluateFloat(input))
                #expect(result.w == 0.5)
                if !inverse, space.hasHue, input.x == input.y, input.y == input.z {
                    // Neutrals keep zero chroma or saturation and hue 0 on the device.
                    #expect(space.isOKLCh ? result.y == 0 && result.z == 0 : result.x == 0 && result.y == 0)
                }
                // Hexcone saturation divides by |V| or |1 − |2L − 1||; below 0.05 a Float rounding of the
                // denominator dominates, so saturation (and the inverse's chroma) is compared above it.
                let hexcone = inverse ? SIMD3<Double>(input) : expected
                let conditioned = Self.saturationDenominator(space, hexcone) >= 0.05
                if inverse {
                    if conditioned {
                        values.include(actual, expected: expected)
                        floats.include(float, expected: expected)
                    }
                    continue
                }
                var lanes = SIMD3<Double>(1, 1, 1)
                if space.hasHue {
                    // Hue is in degrees; compare it circularly where chroma makes it well conditioned.
                    if Self.chroma(space, expected) >= 0.01 && conditioned {
                        for value in [actual.x, float.x] {
                            let difference = abs(value - expected.x).truncatingRemainder(dividingBy: 360)
                            hue = max(hue, min(difference, 360 - difference))
                        }
                    }
                    lanes = space.isOKLCh ? SIMD3(1, 1, 0) : SIMD3(0, conditioned ? 1 : 0, 1)
                }
                values.include(actual * lanes, expected: expected * lanes)
                floats.include(float * lanes, expected: expected * lanes)
            }
            print("\(space) \(inverse ? "inverse" : "forward") Metal vs Double", values, "Float vs Double", floats,
                  "hue °", hue)
            // ErrorMaxima units: the output's own (linear RGB for inverses), relative to the largest channel
            // above 0.1. Measured maxima over all spaces: 2.5e-6 relative, 4.8e-7 below the floor, hue 3.0e-5°.
            for errors in [values, floats] {
                #expect(errors.relative <= 1e-5)
                #expect(errors.belowFloor <= 2e-6)
            }
            #expect(hue <= 2e-4)
        }
    }

    @Test func liftGammaGainAndZonesOnMetal() throws {
        let patches = (Self.patches(count: 2048, low: -1, high: 16) + Self.patches(count: 512, low: -0.1, high: 0.1)
            + Self.fixtureInputs).map { SIMD3<Float>($0) }
        let graded = try Self.runKernel(Self.gradeFixture.metalStatements("v.xyz"), patches)
        var grade = ErrorMaxima(), gradeFloat = ErrorMaxima()
        for (input, result) in zip(patches, graded) {
            let expected = Self.gradeFixture.evaluate(SIMD3<Double>(input))
            grade.include(SIMD3<Double>(SIMD3(result.x, result.y, result.z)), expected: expected)
            gradeFloat.include(SIMD3<Double>(Self.gradeFixture.evaluateFloat(input)), expected: expected)
        }
        let identity = try Self.runKernel(LiftGammaGain.identity.metalStatements("v.xyz"), patches)
        for (input, result) in zip(patches, identity) {
            #expect(SIMD3(result.x, result.y, result.z) == input)
        }

        let zones = ZoneMasks.standard
        let grays = (0...1600).map { SIMD3<Float>(repeating: Float(0.18 * exp2(-10 + Double($0) * 0.01))) }
        let zoneInputs = grays + patches
        let weights = try Self.runKernel(zones.metalStatements(rgb: "v.xyz", weights: "v"), zoneInputs)
        var zoneError = 0.0, zoneFloat = 0.0, sumError = 0.0
        for (input, result) in zip(zoneInputs, weights) {
            let expected = zones.weights(SIMD3<Double>(input))
            zoneError = max(zoneError, simd_reduce_max(abs(SIMD4<Double>(result) - expected)))
            zoneFloat = max(zoneFloat, simd_reduce_max(abs(SIMD4<Double>(zones.weightsFloat(input)) - expected)))
            sumError = max(sumError, abs(Double(result.sum()) - 1))
        }
        print("Grade Metal vs Double", grade, "Float vs Double", gradeFloat,
              "zones Metal", zoneError, "Float", zoneFloat, "sum", sumError)
        // Grade: the signal's own units, relative to the largest channel above 0.1; measured 4.4e-7 relative
        // and 3.1e-8 below the floor. Zone weights are unitless in [0, 1]: absolute error, measured 6.5e-7,
        // from Float log2 through the smoothstep slope. Identity is exact and the weights sum to 1 within
        // two Float ULPs (measured 0).
        for errors in [grade, gradeFloat] {
            #expect(errors.relative <= 2e-6)
            #expect(errors.belowFloor <= 2e-7)
        }
        #expect(zoneError <= 4e-6 && zoneFloat <= 4e-6)
        #expect(sumError <= 2.4e-7)
    }

    @Test(arguments: [false, true]) func liftGammaGainStageOnMetal(wheels: Bool) throws {
        let inputs = Self.patches(count: 2048, low: -1, high: 16) + Self.patches(count: 512, low: -0.1, high: 0.1)
            + Self.patches(count: 512, low: -0.25, high: 1.25) + Self.fixtureInputs
            + [SIMD3(-0.5, -0.2, -1), SIMD3(-0.0, 0, 0), SIMD3(1, -0.2126 / 0.7152, 0)]
        let samples = inputs.map { SIMD4<Float>(SIMD3<Float>($0), 0.375) }
        let grades = wheels ? [Self.wheelsFixture, Self.ap1WheelsFixture] + Self.wheelMoves.prefix(20)
            : [Self.gradeFixture, try LiftGammaGain(gamma: SIMD3(2, 1, 0.5), masterGain: 1.3)]
        var values = ErrorMaxima(), floats = ErrorMaxima(), luma = ErrorMaxima()
        for g in grades {
            let plan = try TransformPlan(inputs: 3, stages: [.liftGammaGain(g)])
            let results = try Self.render(plan, samples)
            let master = Self.masterOnly(g), w = Self.normalizedWeights(g)
            for (sample, result) in zip(samples, results) {
                let input = SIMD3<Float>(sample.x, sample.y, sample.z)
                let expected = try plan.referenceEvaluate(SIMD4<Double>(sample))
                let actual = SIMD3<Double>(SIMD3(result.x, result.y, result.z))
                #expect(result.w.bitPattern == sample.w.bitPattern)
                values.include(actual, expected: SIMD3(expected.x, expected.y, expected.z))
                floats.include(SIMD3<Double>(g.evaluateFloat(input)), expected: SIMD3(expected.x, expected.y, expected.z))
                if wheels {
                    let kept = master.evaluate(SIMD3<Double>(input))
                    luma.include(SIMD3(repeating: dot(w, actual)), expected: SIMD3(repeating: dot(w, kept)),
                                 scale: max(simd_reduce_max(abs(actual)), simd_reduce_max(abs(kept))))
                }
            }
        }
        print("Lift/gamma/gain stage \(wheels ? "wheels" : "per channel") Metal vs Double", values,
              "Float vs Double", floats, "Metal luma", luma)
        // ErrorMaxima units: the signal's own, relative to the largest channel above 0.1 and absolute below; luma
        // relative to the larger of the two samples' largest channels. Measured per channel: Metal 9.2e-7
        // relative and 2.7e-8 below the floor, Float 2.3e-7 and 3.1e-8. Wheels: Metal 5.1e-7 and 4.1e-8, Float
        // 3.1e-7 and 3.0e-8, Metal luma against the Double master grade 3.6e-7 and 2.3e-8.
        for errors in [values, floats] {
            #expect(errors.relative <= 2e-6)
            #expect(errors.belowFloor <= 2e-7)
        }
        #expect(luma.relative <= 1e-6 && luma.belowFloor <= 1e-7)

        // Identity is exact on the device in both modes, and extremes stay free of NaN.
        let identity = wheels ? try LiftGammaGain(mode: .luminancePreserving()) : LiftGammaGain.identity
        let identityPlan = try TransformPlan(inputs: 3, stages: [.liftGammaGain(identity)])
        let edge = Float.greatestFiniteMagnitude
        let probes = samples + [SIMD4(-0.0, -8, 16, 0.375), SIMD4(edge, -edge, edge / 2, 0.375)]
        for (probe, result) in zip(probes, try Self.render(identityPlan, probes)) {
            #expect(SIMD3(result.x, result.y, result.z) == SIMD3(probe.x, probe.y, probe.z) && result.w == probe.w)
        }
        let big = Self.grade(.zero, .one, SIMD3(4, 0.5, 1), mode: wheels ? .luminancePreserving() : .perChannel)
        let extremes = [SIMD4(edge, -edge, edge, 0.375), SIMD4(edge, edge, edge, 0.375), SIMD4(-edge, 0, edge, 0.375)]
        for result in try Self.render(TransformPlan(inputs: 3, stages: [.liftGammaGain(big)]), extremes) {
            #expect((0..<3).allSatisfy { !result[$0].isNaN }, "\(result)")
        }
    }

    @Test func liftGammaGainSourceIsStructural() throws {
        for mode in [LiftGammaGain.Mode.perChannel, .luminancePreserving(), .luminancePreserving(weights: Self.ap1Weights)] {
            let first = Self.grade(mode: mode)
            let second = Self.grade(SIMD3(0.02, -0.01, 0.3), SIMD3(1.1, 1, 0.9), SIMD3(1.05, 1, 0.95),
                                    SIMD3(0, 0.01, -0.01), master: SIMD4(0.01, 1.2, 1.1, 0.005), mode: mode)
            let a = try first.metalStatements(base: 7), b = try second.metalStatements(base: 7)
            #expect(a.source == b.source)
            #expect(a.coefficients.count == (mode == .perChannel ? 12 : 19) && a.coefficients.count == b.coefficients.count)
            #expect(a.coefficients != b.coefficients)
            let programs = try [first, second].map { try MetalProgram(TransformPlan(inputs: 3, stages: [.liftGammaGain($0)])) }
            #expect(programs[0].source == programs[1].source && programs[0].coefficients != programs[1].coefficients)
            // No parameter value appears in the source.
            #expect(!b.source.contains("1.05") && !b.source.contains("0.95"))
        }
        let perChannel = try Self.grade(mode: .perChannel).metalStatements(base: 0).source
        let wheels = try Self.grade(mode: .luminancePreserving()).metalStatements(base: 0).source
        #expect(perChannel != wheels)
        // The layout: lift, gain, reciprocal gamma and offset per channel, then the master values and weights.
        let layout = try Self.wheelsFixture.metalStatements(base: 0).coefficients
        let w = Self.normalizedWeights(Self.wheelsFixture)
        let expected: [Double] = [0.03, 0, 0.01, 1.155, 1.1, 1.045, 1 / 1.32, 1 / 1.2, 1 / 1.08, 0.005, 0.015, -0.005,
                                  0.01, 1.1, 1 / 1.2, 0.005, w.x, w.y, w.z]
        let combined = Self.wheelsFixture
        var exact: [Double] = (0..<3).map { combined.lift[$0] + combined.masterLift }
        exact += (0..<3).map { combined.gain[$0] * combined.masterGain }
        exact += (0..<3).map { 1 / (combined.gamma[$0] * combined.masterGamma) }
        exact += (0..<3).map { combined.offset[$0] + combined.masterOffset }
        exact += [0.01, 1.1, 1 / 1.2, 0.005, w.x, w.y, w.z]
        #expect(layout == exact.map(Float.init))
        #expect(zip(layout, expected).allSatisfy { abs(Double($0) - $1) <= 1e-6 })
    }

    @Test(arguments: [false, true]) func colorPipelineRunsLiftGammaGain(wheels: Bool) throws {
        let grade = wheels ? Self.ap1WheelsFixture : Self.gradeFixture
        let looks = ColorPipeline.Looks(operations: [.init(stages: [.liftGammaGain(grade)], in: ColorPipeline.acesCCT)])
        let pipeline = try ColorPipeline.aces(source: .scene(ColorPipeline.acesCG), display: .rec709BT1886,
                                              looks: looks)
        let plain = try ColorPipeline.aces(source: .scene(ColorPipeline.acesCG), display: .rec709BT1886)
        #expect(pipeline.plan.stages.filter { if case .liftGammaGain = $0 { true } else { false } }.count == 1)
        let samples = Self.patches(count: 1024, low: 0, high: 4).map { SIMD4<Float>(SIMD3<Float>($0), 1) }
            + [SIMD4(0.18, 0.18, 0.18, 1), SIMD4(0, 0, 0, 1)]
        let results = try Self.render(pipeline.plan, samples)
        var code = 0.0, changed = 0.0
        for (sample, result) in zip(samples, results) {
            let expected = try pipeline.plan.referenceEvaluate(SIMD4<Double>(sample))
            let ungraded = try plain.plan.referenceEvaluate(SIMD4<Double>(sample))
            for lane in 0..<3 {
                #expect(expected[lane].isFinite)
                code = max(code, abs(Double(result[lane]) - expected[lane]) * 4095)
                changed = max(changed, abs(expected[lane] - ungraded[lane]))
            }
        }
        print("ColorPipeline with lift/gamma/gain (\(wheels ? "wheels" : "per channel")): Metal vs Double",
              code, "12-bit codes; largest change from the ungraded pipeline", changed)
        // The ColorPipelineTests BT.1886 budget, 0.5 of a 12-bit code; measured 0.011 per channel and 0.023 wheels.
        #expect(code <= 0.5)
        #expect(changed > 0.01)
    }

    // MARK: Helpers

    private static func saturationDenominator(_ space: GradingSpace, _ value: SIMD3<Double>) -> Double {
        switch space {
        case .hsv: abs(value.z)
        case .hsl: abs(1 - abs(2 * value.z - 1))
        case .oklab, .oklch: .infinity
        }
    }

    private static func chroma(_ space: GradingSpace, _ value: SIMD3<Double>) -> Double {
        switch space {
        case .oklch: value.y
        // Hexcone chroma relative to the largest channel magnitude.
        case .hsv: value.y
        case .hsl: value.y * abs(1 - abs(2 * value.z - 1)) / max(abs(value.z), 1)
        case .oklab: 0
        }
    }

    /// Run `statements` on `v.xyz` (and, for zone masks, `v`) for each input, with `v.w` set to 0.5.
    private static func runKernel(_ statements: String, _ inputs: [SIMD3<Float>]) throws -> [SIMD4<Float>] {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let source = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void grade(device const float4 *input [[buffer(0)]], device float4 *output [[buffer(1)]],
                              uint id [[thread_position_in_grid]]) {
                float4 v = input[id];
                \(statements)
                output[id] = v;
            }
            """
        let library = try device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
        let function = try #require(library.makeFunction(name: "grade"))
        let pipeline = try device.makeComputePipelineState(function: function)
        let packed = inputs.map { SIMD4<Float>($0, 0.5) }
        let length = packed.count * MemoryLayout<SIMD4<Float>>.stride
        let input = try #require(device.makeBuffer(bytes: packed, length: length))
        let output = try #require(device.makeBuffer(length: length))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.dispatchThreads(.init(width: packed.count, height: 1, depth: 1),
                                threadsPerThreadgroup: .init(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed, "\(String(describing: command.error))")
        return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self),
                                         count: packed.count))
    }

    /// Run `plan` on packed float4 samples through the plan's `samples` pipeline with the video compile options.
    private static func render(_ plan: TransformPlan, _ input: [SIMD4<Float>]) throws -> [SIMD4<Float>] {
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
        return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self),
                                         count: input.count))
    }

    /// Reproducible RGB in [low, high] from a 64-bit linear congruential generator (Knuth's MMIX constants).
    private static func patches(count: Int, low: Double, high: Double) -> [SIMD3<Double>] {
        var state: UInt64 = 0x9E37_79B9_7F4A_7C15
        func next() -> Double {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return low + (high - low) * Double(state >> 11) / Double(1 << 53)
        }
        return (0..<count).map { _ in SIMD3(next(), next(), next()) }
    }

    /// Error relative to the expected sample's largest channel magnitude when that is at least 0.1, and
    /// absolute below it. Inverses subtract terms as large as the largest channel, so a small channel's
    /// error follows that channel rather than its own magnitude.
    private struct ErrorMaxima: CustomStringConvertible {
        var relative = 0.0, belowFloor = 0.0

        mutating func include(_ actual: SIMD3<Double>, expected: SIMD3<Double>) {
            include(actual, expected: expected, scale: simd_reduce_max(abs(expected)))
        }

        /// The same with the scale stated, for a quantity derived from samples larger than itself.
        mutating func include(_ actual: SIMD3<Double>, expected: SIMD3<Double>, scale: Double) {
            let error = simd_reduce_max(abs(actual - expected))
            #expect(error.isFinite)
            if scale >= 0.1 {
                relative = max(relative, error / scale)
            } else {
                belowFloor = max(belowFloor, error)
            }
        }

        var description: String { "relative \(relative), below floor \(belowFloor)" }
    }
}

private extension GradingSpace {
    var hasHue: Bool {
        if case .oklab = self { return false }
        return true
    }

    var isOKLCh: Bool {
        if case .oklch = self { return true }
        return false
    }
}
