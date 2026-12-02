// Derived from the Academy Color Encoding System (ACES) 2.0 transforms in `aces-aswf/aces-core` and
// `aces-aswf/aces-output`, rewritten in Swift and Metal for PrismColor. See NOTICE.
// Copyright Contributors to the ACES Project.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Testing
@testable import PrismColorCore

// Accuracy budgets follow docs/video.md "Accuracy budgets". Display luminance from the tone scale is absolute
// luminance compared at the documentation table's printed precision; scene-linear values are relative error
// above a stated floor and absolute below it; round trips are measured in their starting domain. Each budget
// states the value measured on this implementation.

/// ITU-R BT.709 primaries with D65, a limiting space of the Output Transform.
private var rec709: ACESPrimaries {
    get throws {
        try ACESPrimaries(
            red: Chromaticity(0.64, 0.33), green: Chromaticity(0.30, 0.60), blue: Chromaticity(0.15, 0.06),
            white: .d65)
    }
}

/// Relative error above `floor`, absolute error (scaled to the floor) below it, on the largest channel.
private func relativeError(_ actual: SIMD3<Double>, _ expected: SIMD3<Double>, floor: Double) -> Double {
    let d = actual - expected
    let scale = max(abs(expected.x), abs(expected.y), abs(expected.z), floor)
    return max(abs(d.x), abs(d.y), abs(d.z)) / scale
}

private func hueDistance(_ a: Double, _ b: Double) -> Double {
    let d = abs(a - b).truncatingRemainder(dividingBy: 360)
    return min(d, 360 - d)
}

@Test func referenceCommitIsPinned() {
    #expect(ACES2.referenceCommit == "069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80")
}

// MARK: - Tone scale against the documentation

/// ACES 2.0 documentation, Output Transforms → Technical details → Tone mapping, "Values" table: display
/// luminance in cd/m² for ACES 0, 0.18, 1.0 and 2.0 at each listed peak.
private let documentedToneScale: [(peak: Double, values: [(scene: Double, luminance: Double)])] = [
    (100, [(0, 0.000), (0.18, 10.000), (1.0, 45.757), (2.0, 63.988)]),
    (500, [(0, 0.000), (0.18, 13.193), (1.0, 89.098), (2.0, 158.949)]),
    (1000, [(0, 0.000), (0.18, 14.512), (1.0, 106.564), (2.0, 205.783)]),
    (2000, [(0, 0.000), (0.18, 15.747), (1.0, 121.664), (2.0, 248.779)]),
    (4000, [(0, 0.000), (0.18, 16.824), (1.0, 133.883), (2.0, 284.433)]),
]

@Test func toneScaleMatchesDocumentationTable() throws {
    // The table prints three decimals, so the budget is half its last digit, 0.0005 cd/m², and the computed
    // value must round to the printed one. Measured worst case: 0.00045 cd/m² (1000 cd/m², ACES 0.18).
    for (peak, values) in documentedToneScale {
        let tone = try ACESToneScale(peakLuminance: peak)
        for (scene, luminance) in values {
            let y = tone.luminance(scene: scene)
            #expect(abs(y - luminance) <= 0.0005, "\(peak) cd/m² at \(scene): \(y)")
            #expect((y * 1000).rounded() / 1000 == luminance, "\(peak) cd/m² at \(scene): \(y)")
        }
    }
}

@Test func midGrayPlacementPerPeak() throws {
    // The documentation's 0.18 column places mid gray at 10.000, 13.193, 14.512, 15.747 and 16.824 cd/m²
    // (checked to the table's precision above). Mid gray rises with the peak, and the gray target the gamut
    // mapper uses is 10.013 cd/m² at 100 cd/m², raised by 0.14 of itself per doubling of the peak.
    var previous = 0.0
    for (peak, values) in documentedToneScale {
        let tone = try ACESToneScale(peakLuminance: peak)
        let gray = tone.luminance(scene: 0.18)
        let documented = try #require(values.first { $0.scene == 0.18 }).luminance
        #expect(abs(gray - documented) <= 0.0005)
        #expect(gray > previous)
        previous = gray
        let target = ACESToneScale.displayGray / 100 * (1 + log2(peak / 100) * ACESToneScale.grayGain)
        #expect(abs(tone.grayTarget - target) <= 1e-15)
    }
    // The CTL's target, 10.013 cd/m², sits 0.0131 cd/m² above where the curve places mid gray at 100 cd/m²,
    // because the target is set on the curve's first, unit-shift stage.
    let sdr = try ACESToneScale(peakLuminance: 100)
    #expect(abs(sdr.grayTarget * 100 - 10.013) <= 1e-12)
    #expect(abs(sdr.luminance(scene: 0.18) - 9.999932511260242) <= 1e-12)
}

@Test func toneScaleReachesPeakAtRoofHit() throws {
    // By construction the curve reaches the display peak at the roof-hit scene value, which moves from 128 at
    // 100 cd/m² to 896 at 10000 cd/m². Budget 1e-12 relative; measured worst case 1.9e-16.
    for peak in [48.0, 100, 108, 300, 500, 1000, 2000, 4000, 10000] {
        let tone = try ACESToneScale(peakLuminance: peak)
        #expect(abs(tone.luminance(scene: tone.roofHit) - peak) <= 1e-12 * peak, "\(peak)")
    }
    #expect(try ACESToneScale(peakLuminance: 100).roofHit == 128)
    #expect(try ACESToneScale(peakLuminance: 10000).roofHit == 896)
}

// MARK: - Tone scale round trip, monotonicity and bounds

@Test func toneScaleRoundTrip() throws {
    // Scene → display → scene from 0 through the Output Transform's forward limit, 1/64-stop steps from 2⁻¹²
    // up. Budget 1e-11 relative above 1e-4 (absolute below); measured worst case 3.5e-13 (500 cd/m²).
    for peak in [48.0, 100, 500, 1000, 2000, 4000, 10000] {
        let tone = try ACESToneScale(peakLuminance: peak)
        var scenes: [Double] = [0, 1e-6, 1e-5, 1e-4, 1e-3]
        scenes += stride(from: -12.0, through: log2(tone.forwardLimit), by: 1.0 / 64).map { exp2($0) }
        for x in scenes {
            let back = tone.scene(luminance: tone.luminance(scene: x))
            #expect(abs(back - x) / max(x, 1e-4) <= 1e-11, "\(peak) cd/m² at \(x): \(back)")
        }
        // Display → scene → display over the whole inverse domain, budget 1e-11 relative above 1e-4 cd/m².
        for y in stride(from: 0.0, through: tone.inverseLimit, by: tone.inverseLimit / 997) {
            let back = tone.luminance(scene: tone.scene(luminance: y))
            #expect(abs(back - y) / max(y, 1e-4) <= 1e-11, "\(peak) cd/m² at \(y) cd/m²: \(back)")
        }
    }
}

@Test func toneScaleIsMonotonicAndBounded() throws {
    for peak in [48.0, 100, 1000, 10000] {
        let tone = try ACESToneScale(peakLuminance: peak)
        let scenes = stride(from: -20.0, through: 40, by: 1.0 / 32).map { exp2($0) }
        let outputs = scenes.map(tone.luminance(scene:))
        #expect(zip(outputs, outputs.dropFirst()).allSatisfy { $0 < $1 }, "\(peak) forward")
        // The forward limit maps inside the inverse domain.
        #expect(outputs.allSatisfy { $0 >= 0 && $0.isFinite })
        #expect(tone.luminance(scene: tone.forwardLimit) < tone.inverseLimit)
        let displays = stride(from: 0.0, through: tone.inverseLimit, by: tone.inverseLimit / 512).map { $0 }
        let scenesBack = displays.map(tone.scene(luminance:))
        #expect(zip(scenesBack, scenesBack.dropFirst()).allSatisfy { $0 < $1 }, "\(peak) inverse")

        // Zero and negative scene values give 0, including −shift, where the bare ratio is 0 / 0.
        for x in [0.0, -0.0, -1e-12, -tone.shift, -1, -1e300, -Double.greatestFiniteMagnitude] {
            #expect(tone.luminance(scene: x) == 0, "\(peak) at \(x)")
        }
        // Very large finite scene values approach the asymptote without overflow.
        for x in [1e12, 1e300, Double.greatestFiniteMagnitude] {
            let y = tone.luminance(scene: x)
            #expect(y.isFinite && y > peak, "\(peak) at \(x)")
        }
        // The inverse clamps to [0, inverseLimit].
        #expect(tone.scene(luminance: 0) == 0)
        for y in [-1e-12, -1, -Double.greatestFiniteMagnitude] { #expect(tone.scene(luminance: y) == 0) }
        let top = tone.scene(luminance: tone.inverseLimit)
        for y in [tone.inverseLimit * 2, 1e300, Double.greatestFiniteMagnitude] {
            #expect(tone.scene(luminance: y) == top)
        }
        #expect(top.isFinite && top > tone.forwardLimit)
    }
}

@Test func toneScaleRejectsInvalidPeaks() {
    #expect(throws: ACESParameterError.nonFinite(.peakLuminance, value: .infinity)) {
        try ACESToneScale(peakLuminance: .infinity)
    }
    #expect(throws: ACESParameterError.self) { try ACESToneScale(peakLuminance: .nan) }
    for peak in [0.0, -100, 47.99, 10_000.01, 1e9] {
        #expect(throws: ACESParameterError.outOfRange(.peakLuminance, value: peak, range: ACESToneScale.peakRange)) {
            try ACESToneScale(peakLuminance: peak)
        }
    }
    #expect((try? ACESToneScale(peakLuminance: 48)) != nil)
    #expect((try? ACESToneScale(peakLuminance: 10_000)) != nil)
}

// MARK: - Appearance model

@Test func modelAnchorsWhiteAndGray() throws {
    // The reference white has J = 100 and no colorfulness in every space; a neutral's J equals the achromatic
    // shortcut's J for its luminance. Budgets 1e-12 relative for J and luminance, 1e-10 for M; measured 3.1e-16,
    // 5.5e-16 and 6.9e-13.
    for model in [ACESAppearanceModel.outputTransformInput, try ACESAppearanceModel(primaries: .ap1),
                  try ACESAppearanceModel(primaries: rec709)] {
        let white = model.jmh(fromRGB: [1, 1, 1])
        #expect(abs(white.x - 100) <= 1e-12 && white.y <= 1e-10)
        for y in [0.01, 0.18, 1, 18, 100, 1000, 10000] {
            let neutral = model.jmh(fromRGB: SIMD3(repeating: y / 100))
            let j = model.lightness(luminance: y)
            #expect(abs(neutral.x - j) <= 1e-12 * max(1, j) && neutral.y <= 1e-10, "\(y) cd/m²")
            #expect(abs(model.luminance(lightness: j) - y) <= 1e-12 * max(1, y), "\(y) cd/m²")
        }
    }
    let model = ACESAppearanceModel.outputTransformInput
    #expect(model.lightness(luminance: 100) == 100)
    #expect(model.lightness(luminance: -18) == -model.lightness(luminance: 18))
    #expect(model.luminance(lightness: -50) == -model.luminance(lightness: 50))
    // CAM16 F_L for L_A = 100 cd/m², and c · z for c = 0.59 and Y_b / Y_w = 0.2.
    #expect(abs(model.luminanceAdaptation - 0.7937005275461673) <= 1e-15)
    #expect(abs(model.lightnessExponent - 0.59 * (1.48 + 0.2.squareRoot())) <= 1e-15)
}

/// RGB grid from below zero to the Output Transform's 100 cd/m² forward limit (7168 is its 10000 cd/m² limit).
private let gridValues: [Double] = [-0.05, -0.001, 0, 1e-5, 1e-4, 0.001, 0.01, 0.05, 0.18, 0.5, 1, 2, 4, 16, 100, 1000, 7168]

@Test func modelRoundTripFromRGB() throws {
    // RGB → JMh → RGB wherever A > 0, which covers dark, saturated (negative channels) and above-white input.
    // Budget 1e-12 relative to the largest channel above 1e-4 (absolute below); measured worst case 1.0e-14.
    for model in [ACESAppearanceModel.outputTransformInput, try ACESAppearanceModel(primaries: .ap1),
                  try ACESAppearanceModel(primaries: rec709)] {
        var checked = 0
        for r in gridValues {
            for g in gridValues {
                for b in gridValues {
                    let rgb = SIMD3(r, g, b)
                    let jmh = model.jmh(fromRGB: rgb)
                    guard jmh.x > 0 else { continue }
                    checked += 1
                    let back = model.rgb(fromJMh: jmh)
                    #expect(relativeError(back, rgb, floor: 1e-4) <= 1e-12, "\(model.primaries) \(rgb): \(back)")
                }
            }
        }
        #expect(checked > 4000)
    }
}

@Test func modelRoundTripFromJMh() {
    // JMh → RGB → JMh for J up to 250, M up to 150 and every 7.5°. Budgets: J 1e-10, M 1e-9 and h 1e-9
    // degrees absolute; measured worst cases 6.7e-12, 1.2e-10 and 2.8e-11.
    let model = ACESAppearanceModel.outputTransformInput
    for j in [0.5, 1, 10, 25, 50, 75, 100, 150, 250] {
        for m in [0.0, 1, 10, 25, 50, 100, 150] {
            for h in stride(from: 0.0, to: 360, by: 7.5) {
                let back = model.jmh(fromRGB: model.rgb(fromJMh: [j, m, h]))
                #expect(abs(back.x - j) <= 1e-10 && abs(back.y - m) <= 1e-9, "\([j, m, h]): \(back)")
                if m > 0 { #expect(hueDistance(back.z, h) <= 1e-9, "\([j, m, h]): \(back)") }
            }
        }
    }
}

@Test func modelBounds() throws {
    let model = ACESAppearanceModel.outputTransformInput
    // Black and anything with a non-positive achromatic response give (0, 0, 0).
    for rgb: SIMD3<Double> in [[0, 0, 0], [-0.0, -0.0, -0.0], [-1, -1, -1], [-0.18, 0.01, -0.18], [-1e30, 0, 0]] {
        #expect(model.jmh(fromRGB: rgb) == [0, 0, 0], "\(rgb)")
    }
    #expect(model.rgb(fromJMh: [0, 0, 0]) == [0, 0, 0])
    let huge = Double.greatestFiniteMagnitude
    let extremes: [SIMD3<Double>] = [
        [huge, huge, huge], [huge, -huge, huge], [-huge, huge, -huge], [1e300, 0, 0], [0, 0, 1e300], [1e-300, 0, 0],
        [Double.leastNonzeroMagnitude, 0, 0],
    ]
    for rgb in extremes {
        let jmh = model.jmh(fromRGB: rgb)
        #expect(jmh.x.isFinite && jmh.y.isFinite && jmh.z.isFinite, "\(rgb): \(jmh)")
        #expect(jmh.z >= 0 && jmh.z <= 360)
    }
    // Hue lies in [0, 360] for chromatic input all the way round.
    for h in stride(from: 0.0, to: 360, by: 1) {
        let back = model.jmh(fromRGB: model.rgb(fromJMh: [50, 30, h]))
        #expect(back.z >= 0 && back.z <= 360)
    }
    // The inverse accepts any finite JMh, including negative J and M and very large values.
    for jmh: SIMD3<Double> in [[huge, huge, huge], [-huge, huge, -huge], [-50, 20, 30], [50, -20, 30], [1e30, 0, 0],
                                [1e3, 1e6, 45], [50, 20, 1e300]] {
        let rgb = model.rgb(fromJMh: jmh)
        #expect(rgb.x.isFinite && rgb.y.isFinite && rgb.z.isFinite, "\(jmh): \(rgb)")
    }
    // Negative J mirrors positive J in the inverse and in the achromatic shortcut.
    #expect(model.rgb(fromJMh: [-40, 0, 0]) == -model.rgb(fromJMh: [40, 0, 0]))
    for x in [huge, -huge, 1e300] {
        #expect(model.lightness(luminance: x).isFinite && model.luminance(lightness: x).isFinite)
    }
}

@Test func modelRejectsInvalidParameters() throws {
    #expect(throws: ACESParameterError.nonFinite(.chromaticity, value: .infinity)) {
        try ACESPrimaries(red: Chromaticity(.infinity, 0.3), green: Chromaticity(0.3, 0.6),
                          blue: Chromaticity(0.15, 0.06), white: .d65)
    }
    #expect(throws: ACESParameterError.self) {
        try ACESPrimaries(red: Chromaticity(0.64, 0.33), green: Chromaticity(0.3, 0.6),
                          blue: Chromaticity(0.15, 0.06), white: Chromaticity(0.3, 0))
    }
    #expect(throws: ACESParameterError.singularPrimaries) {
        try ACESPrimaries(red: Chromaticity(0.64, 0.33), green: Chromaticity(0.64, 0.33),
                          blue: Chromaticity(0.15, 0.06), white: .d65)
    }
    #expect(throws: ACESParameterError.singularPrimaries) {
        try ACESPrimaries(red: Chromaticity(0.64, 0), green: Chromaticity(0.3, 0.6),
                          blue: Chromaticity(0.15, 0.06), white: .d65)
    }
    // A white far outside the spectrum locus has a negative response in the model's cone space.
    let unadaptable = try ACESPrimaries(red: Chromaticity(0.64, 0.33), green: Chromaticity(0.3, 0.6),
                                        blue: Chromaticity(0.15, 0.06), white: Chromaticity(0.9, 0.05))
    #expect(throws: ACESParameterError.unadaptableWhite) { try ACESAppearanceModel(primaries: unadaptable) }

    let dim = ACESSurround.dim
    #expect(throws: ACESParameterError.nonFinite(.referenceLuminance, value: .infinity)) {
        try ACESViewingConditions(referenceLuminance: .infinity, adaptingLuminance: 100, backgroundLuminance: 20,
                                  surround: dim)
    }
    #expect(throws: ACESParameterError.self) {
        try ACESViewingConditions(referenceLuminance: 100, adaptingLuminance: .nan, backgroundLuminance: 20,
                                  surround: dim)
    }
    for bad in [0.0, -1, 10_001] {
        #expect(throws: ACESParameterError.outOfRange(.referenceLuminance, value: bad, range: ACESViewingConditions.luminanceRange)) {
            try ACESViewingConditions(referenceLuminance: bad, adaptingLuminance: 100, backgroundLuminance: 0,
                                      surround: dim)
        }
        #expect(throws: ACESParameterError.outOfRange(.adaptingLuminance, value: bad, range: ACESViewingConditions.luminanceRange)) {
            try ACESViewingConditions(referenceLuminance: 100, adaptingLuminance: bad, backgroundLuminance: 20,
                                      surround: dim)
        }
    }
    for bad in [-1.0, 100.5] {
        #expect(throws: ACESParameterError.outOfRange(.backgroundLuminance, value: bad, range: 0...100)) {
            try ACESViewingConditions(referenceLuminance: 100, adaptingLuminance: 100, backgroundLuminance: bad,
                                      surround: dim)
        }
    }
    #expect(throws: ACESParameterError.outOfRange(.surroundExponent, value: 0.5, range: ACESSurround.exponentRange)) {
        try ACESSurround(exponent: 0.5, chromaticInduction: 0.9)
    }
    #expect(throws: ACESParameterError.outOfRange(.chromaticInduction, value: 1.1, range: ACESSurround.chromaticInductionRange)) {
        try ACESSurround(exponent: 0.59, chromaticInduction: 1.1)
    }
    #expect(throws: ACESParameterError.nonFinite(.surroundExponent, value: -.infinity)) {
        try ACESSurround(exponent: -.infinity, chromaticInduction: 0.9)
    }

    // The validated initializers reproduce the presets, and the presets agree with their CTL values.
    let surround = try ACESSurround(exponent: 0.59, chromaticInduction: 0.9)
    #expect(surround == .dim)
    let viewing = try ACESViewingConditions(referenceLuminance: 100, adaptingLuminance: 100,
                                            backgroundLuminance: 20, surround: surround)
    #expect(viewing == .outputTransform)
    let ap0 = try ACESPrimaries(red: Chromaticity(0.7347, 0.2653), green: Chromaticity(0, 1),
                                blue: Chromaticity(0.0001, -0.077), white: .acesWhite)
    #expect(ap0 == .ap0)
    let model = try ACESAppearanceModel(primaries: ap0, viewing: viewing)
    #expect(model == .outputTransformInput && model.hashValue == ACESAppearanceModel.outputTransformInput.hashValue)
    #expect(model.rgbToCone == ACESAppearanceModel.outputTransformInput.rgbToCone)
}

@Test func otherViewingConditionsStayValid() throws {
    // A dark surround, a dim adapting field and an average surround all build and round-trip.
    for (surround, la, yb) in [(try ACESSurround(exponent: 0.525, chromaticInduction: 0.8), 5.0, 0.0),
                               (try ACESSurround(exponent: 0.69, chromaticInduction: 1.0), 1000.0, 100.0)] {
        let viewing = try ACESViewingConditions(referenceLuminance: 203, adaptingLuminance: la,
                                                backgroundLuminance: yb, surround: surround)
        let model = try ACESAppearanceModel(viewing: viewing)
        let rgb = SIMD3(0.4, 0.2, 0.05)
        #expect(relativeError(model.rgb(fromJMh: model.jmh(fromRGB: rgb)), rgb, floor: 1e-4) <= 1e-12)
        #expect(abs(model.jmh(fromRGB: [1, 1, 1]).x - 100) <= 1e-12)
        #expect(abs(model.lightness(luminance: 203) - 100) <= 1e-12)
    }
}

// MARK: - Frozen fixtures

/// Literal inputs and outputs of `.v1`, recorded from this implementation. A change to any of these numbers
/// is a behavior change and needs a new `VideoBehaviorVersion` (docs/development.md rule 4). Budget 1e-13 relative
/// (absolute below 1) for J, M, RGB and luminance, and 1e-11 degrees for hue, which leaves room only for libm
/// last-bit differences. Neutral fixtures freeze J alone, since their hue is rounding noise.
private let frozenJMh: [(space: String, rgb: SIMD3<Double>, jmh: SIMD3<Double>)] = [
    ("ap0", [0.18, 0.18, 0.18], [44.93860783377986, 0, 0]),
    ("ap0", [1.0, 0.0, 0.0], [63.82222839224057, 157.18240045076402, 18.72902295813291]),
    ("ap0", [0.0, 1.0, 0.0], [74.13099897012972, 137.08245020167462, 153.14266406774374]),
    ("ap0", [0.0, 0.0, 1.0], [5.92340430506288, 196.21565672350712, 208.61431541498314]),
    ("ap0", [0.5, 0.25, 0.1], [60.98820247605558, 44.114234346553985, 35.69948177338479]),
    ("ap0", [10.0, 5.0, 1.0], [239.4695739719934, 155.608450119452, 46.9415919790526]),
    ("ap0", [0.01, 0.02, 0.005], [13.949288852706495, 12.465218373930277, 145.42103021685122]),
    ("ap0", [-0.01, 0.1, 0.05], [24.58933125027239, 48.73478753943232, 178.24062614218468]),
    ("ap0", [0.002, 0.0005, 0.004], [4.239754074481605, 7.331222399267878, 323.0859742925311]),
    ("ap0", [400.0, 20.0, 60.0], [897.466017651411, 1117.215306207891, 9.08633034840527]),
    ("ap1", [0.18, 0.18, 0.18], [44.93860783377986, 0, 0]),
    ("ap1", [1.0, 0.0, 0.0], [56.4589933391878, 118.9205378223534, 24.752144067819593]),
    ("ap1", [0.0, 1.0, 0.0], [73.41916239107, 110.89122468941665, 147.313404708994]),
    ("ap1", [0.0, 0.0, 1.0], [41.426743083286276, 58.17770736440633, 268.7669532999953]),
    ("ap1", [0.5, 0.25, 0.1], [57.36804025742239, 32.314469021688296, 45.23867873959913]),
    ("ap1", [10.0, 5.0, 1.0], [223.8776580832616, 122.49796541442727, 58.18770143342014]),
    ("ap1", [0.01, 0.02, 0.005], [13.616368769881907, 10.468400587741863, 140.83948214958545]),
    ("ap1", [-0.01, 0.1, 0.05], [26.036854249136997, 32.03766303572316, 175.62451107129806]),
    ("ap1", [0.002, 0.0005, 0.004], [4.662510036541422, 5.662653915775421, 318.41470323724064]),
    ("ap1", [400.0, 20.0, 60.0], [838.5022965691942, 828.2754412035486, 10.48203939173748]),
    ("rec709", [0.18, 0.18, 0.18], [44.93860783377987, 0, 0]),
    ("rec709", [1.0, 0.0, 0.0], [49.46928480375352, 74.84962054245007, 26.25098801102658]),
    ("rec709", [0.0, 1.0, 0.0], [78.6883235534724, 67.26430529016487, 140.30081822045886]),
    ("rec709", [0.0, 0.0, 1.0], [43.00126872493662, 51.217398535781555, 276.26070113646927]),
    ("rec709", [0.5, 0.25, 0.1], [55.39301008857724, 20.836539361481186, 57.64154860332494]),
    ("rec709", [10.0, 5.0, 1.0], [216.29890833530578, 83.54152425339277, 69.1278089275764]),
    ("rec709", [0.01, 0.02, 0.005], [13.938579051417275, 7.393612157130657, 132.39622307467855]),
    ("rec709", [-0.01, 0.1, 0.05], [28.020322060853047, 17.135255763224038, 169.2545277092143]),
    ("rec709", [0.002, 0.0005, 0.004], [4.5314377116788185, 4.396539200946516, 309.1373486783081]),
    ("rec709", [400.0, 20.0, 60.0], [770.738957153896, 515.0691279410273, 11.407593894273345]),
]

private func close(_ actual: Double, _ expected: Double) -> Bool {
    abs(actual - expected) <= 1e-13 * max(1, abs(expected))
}

@Test func frozenAppearanceFixtures() throws {
    let models = [
        "ap0": ACESAppearanceModel.outputTransformInput, "ap1": try ACESAppearanceModel(primaries: .ap1),
        "rec709": try ACESAppearanceModel(primaries: rec709),
    ]
    for (space, rgb, expected) in frozenJMh {
        let model = try #require(models[space])
        let jmh = model.jmh(fromRGB: rgb)
        #expect(close(jmh.x, expected.x), "\(space) \(rgb) J \(jmh.x)")
        if expected.y == 0 {
            #expect(jmh.y <= 1e-12, "\(space) \(rgb) M \(jmh.y)")
        } else {
            #expect(close(jmh.y, expected.y), "\(space) \(rgb) M \(jmh.y)")
            #expect(abs(jmh.z - expected.z) <= 1e-11, "\(space) \(rgb) h \(jmh.z)")
        }
    }
    let inverse: [(jmh: SIMD3<Double>, rgb: SIMD3<Double>)] = [
        ([30, 20, 45], [0.1028379826921751, 0.06086368603704251, 0.021808306615875003]),
        ([60, 80, 200], [0.0445102366396794, 0.5428407685189608, 0.8070214796771124]),
        ([90, 10, 300], [0.8191483199898868, 0.7663639068499307, 0.9795501097714984]),
        ([5, 40, 120], [-0.0019614214983525525, 0.0065619807323348735, -0.030927539810571014]),
    ]
    let model = ACESAppearanceModel.outputTransformInput
    for (jmh, expected) in inverse {
        let rgb = model.rgb(fromJMh: jmh)
        #expect(close(rgb.x, expected.x) && close(rgb.y, expected.y) && close(rgb.z, expected.z), "\(jmh): \(rgb)")
    }
    let lightness: [(Double, Double)] = [
        (0.01, 1.2754081102282748), (1.0, 11.448255905417783), (18.0, 44.93860783377986), (100.0, 100.0),
        (1000.0, 283.24989942243343),
    ]
    for (y, j) in lightness {
        #expect(close(model.lightness(luminance: y), j), "\(y) cd/m²")
        #expect(close(model.luminance(lightness: j), y), "J \(j)")
    }
}

@Test func frozenToneScaleFixtures() throws {
    // Derived parameters: roofHit, grayTarget, scale, shift, roofPower, forwardLimit, inverseLimit.
    let parameters: [(Double, [Double])] = [
        (48.0, [5.5966351522255025, 0.08528621648810926, 0.5756646859792817, 0.5469783853901943, 0.8983148381445651, 44.77308121780402, 53.43338210815059]),
        (100.0, [128.0, 0.10013, 1.047103762443455, 0.9198582541782887, 0.9917990154958799, 1024.0, 100.82687967783671]),
        (1000.0, [512.0, 0.14669745241975002, 10.172911378692248, 5.895926885072699, 0.9869191712778201, 4096.0, 1013.2542047037584]),
        (4000.0, [743.1910366699375, 0.17473385241975, 41.16871998393798, 18.185269160497874, 0.9725820986278463, 5945.5282933595, 4112.763339612506]),
        (10000.0, [896.0, 0.19326490483950004, 105.14565983229207, 39.63410050409568, 0.9514418776043782, 7168.0, 10510.363518136133]),
    ]
    let forward: [(Double, [(Double, Double)])] = [
        (48.0, [(0.001, 0.0004118287181606359), (0.18, 8.588909368998191), (1.0, 31.266598343921064), (16.0, 51.65301969203239), (44.77308121780402, 53.031489337470376)]),
        (100.0, [(0.001, 0.0004129177457890208), (0.18, 9.999932511260242), (1.0, 45.756579000767786), (16.0, 94.34752185111077), (1024.0, 100.74963669970222)]),
        (1000.0, [(0.001, 0.0005436610607563881), (0.18, 14.511552007246372), (1.0, 106.56389194964984), (16.0, 705.2170126636768), (4096.0, 1011.6254585226926)]),
        (4000.0, [(0.001, 0.0006668939680372697), (0.18, 16.8242077747542), (1.0, 133.88273990396533), (16.0, 1715.462999279125), (5945.5282933595, 4098.442491582905)]),
        (10000.0, [(0.001, 0.0007245921321623929), (0.18, 17.78627381324042), (1.0, 144.55047803618191), (16.0, 2504.3503862148764), (7168.0, 10444.103580814075)]),
    ]
    let inverse: [(Double, [(Double, Double)])] = [
        (48.0, [(0.01, 0.0040951280318028424), (1.0, 0.03914024584195755), (10.0, 0.20782793905127947), (24.0, 0.6067334877889248), (48.0, 5.596635152225511)]),
        (100.0, [(0.01, 0.004081039843802202), (1.0, 0.038020517328099926), (10.0, 0.1800010231895507), (50.0, 1.169412866269213), (100.0, 127.99999999999916)]),
        (1000.0, [(0.01, 0.0036081799751522567), (1.0, 0.032583374256877025), (10.0, 0.13670605804490155), (500.0, 7.003552381087505), (1000.0, 511.99999999999653)]),
        (4000.0, [(0.01, 0.0032986530964930973), (1.0, 0.029685633089410246), (10.0, 0.12302588512135679), (2000.0, 20.897793957795024), (4000.0, 743.1910366699344)]),
        (10000.0, [(0.01, 0.003180784057023574), (1.0, 0.028601756367928832), (10.0, 0.11819606139735031), (5000.0, 43.68495230508989), (10000.0, 896.0000000000006)]),
    ]
    for (peak, expected) in parameters {
        let t = try ACESToneScale(peakLuminance: peak)
        let actual = [t.roofHit, t.grayTarget, t.scale, t.shift, t.roofPower, t.forwardLimit, t.inverseLimit]
        for (a, e) in zip(actual, expected) { #expect(close(a, e), "\(peak) cd/m² parameter \(a) vs \(e)") }
        #expect(abs(t.logPeak - log10(peak / 100)) <= 1e-15)
    }
    for (peak, pairs) in forward {
        let t = try ACESToneScale(peakLuminance: peak)
        for (x, y) in pairs { #expect(close(t.luminance(scene: x), y), "\(peak) cd/m² at \(x)") }
    }
    for (peak, pairs) in inverse {
        let t = try ACESToneScale(peakLuminance: peak)
        for (y, x) in pairs { #expect(close(t.scene(luminance: y), x), "\(peak) cd/m² at \(y) cd/m²") }
    }
}

// MARK: - Generic kernels

@Test func kernelsInstantiateForFloatAndMetal() throws {
    // The Float and MSL ports rebuild the kernels from their coefficient lists. Float against Double here,
    // as a check that one source serves both (GPU budgets belong to the Metal stage): J within 1e-6 relative
    // (measured 1.4e-7); M within 1e-4 absolute below 1 and relative above (measured 5.8e-5 on neutrals, where
    // it is cancellation noise, and 8.5e-7 relative on chromatic colors); h within 1e-3 degrees where M > 1
    // (measured 3.5e-5). Tone scale forward within 1e-6 relative above 1e-3 (measured 2.1e-7) and inverse
    // within 5e-5 (measured 8.5e-6 at scene 1000, where the shoulder amplifies Float rounding).
    let model = ACESAppearanceModel.outputTransformInput
    let floatModel = ACESAppearanceKernel<Float>(coefficients: model.kernel.coefficients.map { Float($0) })
    for rgb: SIMD3<Double> in [[0.18, 0.18, 0.18], [1, 1, 1], [1, 0, 0], [0.5, 0.25, 0.1], [10, 5, 1],
                               [-0.01, 0.1, 0.05]] {
        let expected = model.jmh(fromRGB: rgb)
        let f = floatModel.jmh(fromRGB: (Float(rgb.x), Float(rgb.y), Float(rgb.z)))
        #expect(abs(Double(f.0) - expected.x) <= 1e-6 * expected.x, "\(rgb)")
        #expect(abs(Double(f.1) - expected.y) <= 1e-4 * max(1, expected.y), "\(rgb)")
        if expected.y > 1 { #expect(hueDistance(Double(f.2), expected.z) <= 1e-3, "\(rgb)") }
    }
    let tone = try ACESToneScale(peakLuminance: 1000)
    let floatTone = ACESToneKernel<Float>(coefficients: tone.kernel.coefficients.map { Float($0) })
    for x in [0.001, 0.18, 1, 16, 1000] {
        let expected = tone.luminance(scene: x) / 100
        #expect(abs(Double(floatTone.forward(Float(x))) - expected) <= 1e-6 * max(1e-3, expected), "\(x)")
        #expect(abs(Double(floatTone.inverse(Float(expected))) - x) <= 5e-5 * max(1e-3, x), "\(x)")
    }
    #expect(model.kernel.coefficients.count == ACESAppearanceKernel<Double>.coefficientCount)
    #expect(tone.kernel.coefficients.count == ACESToneKernel<Double>.coefficientCount)

    let names = (0..<ACESToneKernel<ShaderScalar>.coefficientCount).map { ShaderScalar("c[\($0)]") }
    let shaderTone = ACESToneKernel<ShaderScalar>(coefficients: names)
    #expect(shaderTone.forward(ShaderScalar("x")).source.contains("pow("))
    #expect(shaderTone.inverse(ShaderScalar("y")).source.contains("sqrt("))
    let shaderModel = ACESAppearanceKernel<ShaderScalar>(
        coefficients: (0..<ACESAppearanceKernel<ShaderScalar>.coefficientCount).map { ShaderScalar("c[\($0)]") })
    #expect(shaderModel.hue(ShaderScalar("a"), ShaderScalar("b")).source.contains("atan2(b, a)"))
    #expect(ACESAppearanceKernel<ShaderScalar>.compress(ShaderScalar("v")).source == "(pow(v, 0.42f) / (27.13f + pow(v, 0.42f)))")
}
