// Derived from the Academy Color Encoding System (ACES) 2.0 transforms in `aces-aswf/aces-core` and
// `aces-aswf/aces-output`, rewritten in Swift and Metal for PrismColor. See NOTICE.
// Copyright Contributors to the ACES Project.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import Testing
import simd
@testable import PrismColorCore

// Accuracy budgets follow docs/video.md "Accuracy budgets". Display-referred linear output is stated as a
// fraction of the target's peak; round trips are measured in their starting domain; JMh values are relative
// error above 1 and absolute below it. Each budget states the value measured on this implementation.

private func displayPrimaries(_ r: (Double, Double), _ g: (Double, Double), _ b: (Double, Double)) throws
    -> ACESPrimaries
{
    try ACESPrimaries(
        red: Chromaticity(r.0, r.1), green: Chromaticity(g.0, g.1), blue: Chromaticity(b.0, b.1), white: .d65)
}

/// ITU-R BT.709, SMPTE EG 432-1 P3 and ITU-R BT.2020 primaries, each with D65.
private var rec709: ACESPrimaries { get throws { try displayPrimaries((0.64, 0.33), (0.30, 0.60), (0.15, 0.06)) } }
private var p3: ACESPrimaries { get throws { try displayPrimaries((0.680, 0.320), (0.265, 0.690), (0.150, 0.060)) } }
private var rec2020: ACESPrimaries {
    get throws { try displayPrimaries((0.708, 0.292), (0.170, 0.797), (0.131, 0.046)) }
}

/// The rendering targets of the Output Transform presets: SDR 100 cd/m² on Rec.709 and P3, and PQ 500,
/// 1000, 2000 and 4000 cd/m² on P3-D65 and Rec.2020. HLG 1000 cd/m² renders with the 1000 cd/m² targets.
private var presetTargets: [(name: String, target: ACESRenderingTarget)] {
    get throws {
        var out = [
            ("Rec.709 100", try ACESRenderingTarget(peakLuminance: 100, limitingPrimaries: rec709)),
            ("P3 100", try ACESRenderingTarget(peakLuminance: 100, limitingPrimaries: p3)),
        ]
        for peak in [500.0, 1000, 2000, 4000] {
            out.append(("P3 \(Int(peak))", try ACESRenderingTarget(peakLuminance: peak, limitingPrimaries: p3)))
            out.append(
                ("Rec.2020 \(Int(peak))", try ACESRenderingTarget(peakLuminance: peak, limitingPrimaries: rec2020)))
        }
        return out
    }
}

private let ap0ToAP1 = ACESPrimaries.ap1.rgbToXYZ.inverse * ACESPrimaries.ap0.rgbToXYZ
private let ap1ToAP0 = ap0ToAP1.inverse

/// The Output Transform's rendering up to white limiting: AP0 clamped through AP1 to [0, forward limit], JMh,
/// tone scale and chroma compression, gamut compression, then linear RGB in the limiting primaries (1 at
/// 100 cd/m²).
private func render(_ aces: SIMD3<Double>, _ t: ACESRenderingTarget) -> SIMD3<Double> {
    t.limitingModel.rgb(fromJMh: t.compressGamut(t.toneMapAndCompressChroma(inputJMh(aces, t))))
}

private func inputJMh(_ aces: SIMD3<Double>, _ t: ACESRenderingTarget) -> SIMD3<Double> {
    let ap1 = simd_clamp(ap0ToAP1 * aces, SIMD3(repeating: 0), SIMD3(repeating: t.toneScale.forwardLimit))
    return t.inputModel.jmh(fromRGB: ap1ToAP0 * ap1)
}

/// The inverse of `render`, from linear limiting RGB to AP0.
private func unrender(_ rgb: SIMD3<Double>, _ t: ACESRenderingTarget) -> SIMD3<Double> {
    let jmh = t.limitingModel.jmh(fromRGB: rgb)
    return t.inputModel.rgb(fromJMh: t.decompressChromaAndInvertToneMap(t.decompressGamut(jmh)))
}

private struct Generator {
    var state: UInt64
    mutating func next() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(state >> 11) / Double(1 << 53)
    }
}

/// Scene colors over 22 stops: random AP0 values with channels in [−0.2, 1.2] (many outside AP1), AP1 hue
/// sweeps at full and partial saturation, the AP0 primaries (far outside AP1) and neutrals.
private let sceneColors: [SIMD3<Double>] = {
    var g = Generator(state: 7)
    var out: [SIMD3<Double>] = []
    for _ in 0..<4000 {
        let v = SIMD3(g.next() * 1.4 - 0.2, g.next() * 1.4 - 0.2, g.next() * 1.4 - 0.2)
        out.append(v * pow(2, g.next() * 22 - 10))
    }
    let corners: [SIMD3<Double>] = [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 0, 0]]
    for exposure in stride(from: -8.0, through: 12, by: 2) {
        for step in 0..<72 {
            let position = Double(step) / 12
            let sector = Int(position)
            let edge = corners[sector] + (position - Double(sector)) * (corners[sector + 1] - corners[sector])
            for saturation in [1.0, 0.6] {
                let ap1 = (edge * saturation + SIMD3(repeating: 1 - saturation)) * pow(2, exposure) * 0.18
                out.append(ap1ToAP0 * ap1)
            }
        }
        out.append(SIMD3(repeating: pow(2, exposure) * 0.18))
        for primary: SIMD3<Double> in [[1, 0, 0], [0, 1, 0], [0, 0, 1]] { out.append(primary * pow(2, exposure)) }
    }
    return out
}()

// MARK: - Construction and validation

@Test func targetValidation() throws {
    let sdr = try rec709
    #expect(throws: ACESRenderingTargetError.parameter(.outOfRange(.peakLuminance, value: 40, range: 48...10_000))) {
        try ACESRenderingTarget(peakLuminance: 40, limitingPrimaries: sdr)
    }
    #expect(throws: ACESRenderingTargetError.parameter(.nonFinite(.peakLuminance, value: .infinity))) {
        try ACESRenderingTarget(peakLuminance: .infinity, limitingPrimaries: sdr)
    }
    // Red and blue exchanged reverse the corners' hue order, so the cusp path is not a function of hue.
    let swapped = try ACESPrimaries(
        red: Chromaticity(0.15, 0.06), green: Chromaticity(0.30, 0.60), blue: Chromaticity(0.64, 0.33), white: .d65)
    #expect(throws: ACESRenderingTargetError.limitingGamutHueOrder) {
        try ACESRenderingTarget(peakLuminance: 100, limitingPrimaries: swapped)
    }
    let a = try ACESRenderingTarget(peakLuminance: 1000, limitingPrimaries: p3)
    let b = try ACESRenderingTarget(peakLuminance: 1000, limitingPrimaries: p3, behavior: .v1)
    let c = try ACESRenderingTarget(peakLuminance: 1000, limitingPrimaries: rec2020)
    #expect(a == b && a.hashValue == b.hashValue && a != c)
    // The lowest and highest peaks the tone scale accepts build.
    for peak in [48.0, 10_000] {
        let t = try ACESRenderingTarget(peakLuminance: peak, limitingPrimaries: p3)
        #expect(t.hues.count == ACESRenderingTarget.tableEntryCount)
    }
}

@Test func tablesHaveBoundedSizesAndMonotonicHues() throws {
    let n = ACESRenderingTarget.tableSize
    #expect(n == 360 && ACESRenderingTarget.tableEntryCount == 362)
    #expect(ACESGamutTableKernel<Double>.coefficientCount == 5 * 362 + 2)
    for (name, t) in try presetTargets {
        for table in [t.hues, t.cuspLightness, t.cuspColorfulness, t.upperHullInverseGamma, t.reachColorfulness] {
            #expect(table.count == ACESRenderingTarget.tableEntryCount, "\(name)")
        }
        // Hue coordinates: strictly increasing, nominal entries in [0, 360) starting at 0, wrapped ends.
        for i in 1..<t.hues.count { #expect(t.hues[i - 1] < t.hues[i], "\(name) hue \(i)") }
        #expect(t.hues[1] == 0 && t.hues[n] < 360, "\(name)")
        #expect(t.hues[0] == t.hues[n] - 360 && t.hues[n + 1] == t.hues[1] + 360, "\(name)")
        // Close to one entry per degree: spacing in (0.09°, 1.5°) (measured 0.0999° at Rec.2020 4000, where a
        // reach corner and a limiting corner fall close together, to 1.4695°).
        for i in 1..<t.hues.count {
            let spacing = t.hues[i] - t.hues[i - 1]
            #expect(spacing > 0.09 && spacing < 1.5, "\(name) spacing \(i): \(spacing)")
        }
        for table in [t.cuspLightness, t.cuspColorfulness, t.upperHullInverseGamma, t.reachColorfulness] {
            #expect(table[0] == table[n] && table[n + 1] == table[1], "\(name)")
        }
        // The narrowed search starts a few entries from the nominal index (measured −1…3).
        #expect(t.hueSearchRange.lowerBound <= 0 && t.hueSearchRange.upperBound >= 1, "\(name)")
        #expect(t.hueSearchRange.lowerBound >= -3 && t.hueSearchRange.upperBound <= 4, "\(name)")
        // Every gamma was found below the search maximum of 5, so each reciprocal is above 0.2 (measured
        // reciprocals 1.0087 to 1.1692).
        for g in t.upperHullInverseGamma { #expect(g > 0.2 && g < 2, "\(name) gamma \(g)") }
        let logPeak = log10(t.peakLuminance / 100)
        #expect(abs(t.saturation - max(0.2, 1.3 - 1.3 * 0.69 * logPeak)) <= 1e-15)
        #expect(abs(t.compression - (2.4 + 2.4 * 3.3 * logPeak)) <= 1e-14)
        #expect(abs(t.focusDistance - (1.35 + 1.35 * 1.75 * logPeak)) <= 1e-14)
        #expect(abs(t.lowerHullGamma - (1.14 + 0.07 * logPeak)) <= 1e-15)
        #expect(abs(t.limitLightness - t.inputModel.lightness(luminance: t.peakLuminance)) <= 1e-12)
        #expect(t.midLightness > 0 && t.midLightness < t.limitLightness)
    }
}

@Test func cuspTableFollowsTheLimitingCube() throws {
    // Each cusp, with the 1 + 0.27 · 0.12 expansion removed, converts back to limiting RGB on an edge of the
    // cube scaled to the peak: largest channel at the peak and smallest at 0. The edge bisection stops at
    // 1e-7 in its parameter; budget 1e-6 of peak (measured 4.7e-8, Rec.2020 4000).
    let expansion = 1 + 0.27 * 0.12
    let corners: [SIMD3<Double>] = [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]]
    for (name, t) in try presetTargets {
        let peak = t.peakLuminance / 100
        var worst = 0.0
        for i in 1...ACESRenderingTarget.tableSize {
            let rgb = t.limitingModel.rgb(
                fromJMh: SIMD3(t.cuspLightness[i], t.cuspColorfulness[i] / expansion, t.hues[i]))
            worst = max(worst, abs(rgb.max() - peak) / peak, abs(rgb.min()) / peak)
        }
        #expect(worst <= 1e-6, "\(name): \(worst)")
        // The six corners are table entries, with their exact JMh.
        for corner in corners {
            let jmh = t.limitingModel.jmh(fromRGB: corner * peak)
            let i = try #require(t.hues.firstIndex(of: jmh.z), "\(name) corner \(corner)")
            #expect(t.cuspLightness[i] == jmh.x && t.cuspColorfulness[i] == jmh.y * expansion, "\(name) \(corner)")
        }
        for i in t.hues.indices {
            #expect(t.cuspLightness[i] > 0 && t.cuspLightness[i] < t.limitLightness, "\(name) \(i)")
            #expect(t.cuspColorfulness[i] > 0, "\(name) \(i)")
        }
    }
}

@Test func reachTableFollowsTheAP1Boundary() throws {
    // At J_max and each whole degree, the stored M has an AP1 channel below 0 and M − 0.01 (the bisection's
    // tolerance) has none.
    for (name, t) in try presetTargets {
        for k in 0..<ACESRenderingTarget.tableSize {
            let m = t.reachColorfulness[k + 1]
            let at = t.reachModel.rgb(fromJMh: SIMD3(t.limitLightness, m, Double(k)))
            let inside = t.reachModel.rgb(fromJMh: SIMD3(t.limitLightness, m - 0.01, Double(k)))
            #expect(at.min() < 0 && inside.min() >= 0, "\(name) hue \(k)")
            #expect(t.reachColorfulness(hue: Double(k)) == m, "\(name) hue \(k)")
        }
    }
}

// MARK: - Forward rendering

@Test func forwardOutputStaysInsideEachTarget() throws {
    // Gamut compression maps onto an approximation of the limiting boundary that is moved out to enclose the
    // gamut, with the upper hull fitted at five lightnesses per hue, so ACES 2.0 output lands on or slightly
    // beyond the cube and white limiting then clamps it to [0, peak]. Measured as a fraction of the peak over
    // the scene colors, largest overshoot above the peak and undershoot below 0: Rec.709 100 0.171 / 0.020,
    // P3 100 0.158 / 0.017, P3 500–4000 ≤ 0.155 / 0.035, Rec.2020 500–2000 ≤ 0.173 / 0.025 and Rec.2020
    // 4000 0.344 / 0.031 (a deep blue at J 253, M 256). Budgets: overshoot 0.36, undershoot 0.05; p99 of the
    // excess 0.13 (measured ≤ 0.115, Rec.709 100); median 1e-4 (measured ≤ 2.2e-5).
    for (name, t) in try presetTargets {
        let peak = t.peakLuminance / 100
        var excess: [Double] = []
        var over = 0.0
        var under = 0.0
        for c in sceneColors {
            let rgb = render(c, t)
            #expect(rgb.x.isFinite && rgb.y.isFinite && rgb.z.isFinite)
            over = max(over, (rgb.max() - peak) / peak)
            under = max(under, -rgb.min() / peak)
            excess.append(max(rgb.max() - peak, -rgb.min(), 0) / peak)
        }
        excess.sort()
        let p99 = excess[excess.count * 99 / 100]
        let median = excess[excess.count / 2]
        #expect(over <= 0.36, "\(name) overshoot \(over)")
        #expect(under <= 0.05, "\(name) undershoot \(under)")
        #expect(p99 <= 0.13, "\(name) p99 \(p99)")
        #expect(median <= 1e-4, "\(name) median \(median)")
    }
}

@Test func neutralsStayNeutralAndBlackStaysBlack() throws {
    // An ACES neutral has no colorfulness in the input model, keeps none through chroma and gamut
    // compression, and reaches the limiting space as its white at the tone scale's luminance: equal channels,
    // each the tone-mapped luminance of the clamped scene value. Budget 1e-12 relative (measured 6.4e-15).
    for (name, t) in try presetTargets {
        var worst = 0.0
        for stop in stride(from: -10.0, through: 16, by: 1) {
            let x = 0.18 * pow(2, stop)
            let rgb = render(SIMD3(repeating: x), t)
            let expected = t.toneScale.luminance(scene: min(x, t.toneScale.forwardLimit)) / 100
            worst = max(worst, simd_reduce_max(simd_abs(rgb - SIMD3(repeating: expected))) / expected)
        }
        #expect(worst <= 1e-12, "\(name): \(worst)")
        #expect(render(SIMD3(0, 0, 0), t) == SIMD3(0, 0, 0), "\(name)")
    }
}

// MARK: - Hue continuity

@Test func tableLookupsAreContinuousInHue() throws {
    // A continuous lookup changes ten times less over 1e-4° than over 1e-3°; a jump does not shrink. The cusp
    // and reach lookups scale by exactly ten, including across 0°/360°. The upper hull gamma, as ACES 2.0 CTL,
    // aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, lookup_hue_interval and interpolation_weight
    // define it, searches a range that can miss the bracketing interval and weights by the hue difference in
    // degrees, so it steps at interval edges: measured largest change over 1e-3° 0.0076 (Rec.709 100), 0.0142
    // (P3 1000), 0.0276 (Rec.2020 4000) in reciprocal gamma; budget 0.03. The cusp and reach ratios measure
    // 0.0995 to 0.1000.
    for (name, t) in try presetTargets {
        var cusp3 = 0.0, cusp4 = 0.0, reach3 = 0.0, reach4 = 0.0, gamma = 0.0
        for k in 0..<36_000 {
            let h = Double(k) * 0.01
            let c = t.cusp(hue: h), c3 = t.cusp(hue: h + 1e-3), c4 = t.cusp(hue: h + 1e-4)
            cusp3 = max(cusp3, abs(c3.lightness - c.lightness), abs(c3.colorfulness - c.colorfulness))
            cusp4 = max(cusp4, abs(c4.lightness - c.lightness), abs(c4.colorfulness - c.colorfulness))
            let r = t.reachColorfulness(hue: h)
            reach3 = max(reach3, abs(t.reachColorfulness(hue: h + 1e-3) - r))
            reach4 = max(reach4, abs(t.reachColorfulness(hue: h + 1e-4) - r))
        }
        var previous = t.upperHullInverseGamma(hue: 0)
        for k in 1...360_000 {
            let g = t.upperHullInverseGamma(hue: Double(k) * 1e-3)
            gamma = max(gamma, abs(g - previous))
            previous = g
        }
        #expect(cusp4 <= 0.11 * cusp3, "\(name) cusp \(cusp3) \(cusp4)")
        #expect(reach4 <= 0.11 * reach3, "\(name) reach \(reach3) \(reach4)")
        #expect(gamma <= 0.03, "\(name) gamma step \(gamma)")
        // Across the wrap: 359.9999° and 0° agree to the lookup's local slope, and 360° is 0°.
        let a = t.cusp(hue: 359.9999), b = t.cusp(hue: 0), c = t.cusp(hue: 360)
        #expect(abs(a.lightness - b.lightness) <= 1e-3 && abs(a.colorfulness - b.colorfulness) <= 1e-3, "\(name)")
        #expect(b == c, "\(name)")
        #expect(t.reachColorfulness(hue: 360) == t.reachColorfulness(hue: 0))
        #expect(t.upperHullInverseGamma(hue: -360) == t.upperHullInverseGamma(hue: 0))
    }
}

@Test func renderingIsSmoothAlongHueSweeps() throws {
    // Scene colors at constant input J and M swept around hue in 0.05° steps (the AP1 clamp bends sweeps
    // that leave AP1). The largest change between neighbors, as a fraction of peak, is bounded by the
    // rendering's own discontinuities: where the limiting boundary passes the reach boundary along a
    // compression line, reach-mode compression changes from a Reinhard curve to the identity (its threshold
    // max(0.75, boundary / reach) reaches 1), and the upper hull gamma steps as described above. Measured
    // 0.0211 P3 1000 (hue 274.9°, J 60, M 80), 0.0209 Rec.2020 500, 0.0170 P3 2000, 0.0096 P3 4000, ≤ 0.0034
    // elsewhere; budget 0.03. Chroma and gamut compression keep h exactly.
    for (name, t) in try presetTargets {
        let peak = t.peakLuminance / 100
        var step = 0.0
        for j in [20.0, 60.0, 140.0] {
            for m in [10.0, 40.0, 80.0] {
                var previous = render(t.inputModel.rgb(fromJMh: SIMD3(j, m, 0)), t)
                for k in 1...7200 {
                    let aces = t.inputModel.rgb(fromJMh: SIMD3(j, m, Double(k) * 0.05))
                    let rgb = render(aces, t)
                    step = max(step, simd_reduce_max(simd_abs(rgb - previous)) / peak)
                    previous = rgb
                    if k % 97 == 0 {
                        let jmh = inputJMh(aces, t)
                        #expect(t.compressGamut(t.toneMapAndCompressChroma(jmh)).z == jmh.z)
                    }
                }
            }
        }
        #expect(step <= 0.03, "\(name) step \(step)")
    }
}

// MARK: - Inverse

@Test func chromaCompressionRoundTrips() throws {
    // Chroma compression is analytically invertible: scene (J, M, h) → compressed → back, for J up to the
    // lightness of the forward limit and M up to the reach colorfulness at J_max. Budget 5e-9 relative above
    // 1, absolute below (measured 7.2e-10, P3 2000).
    var g = Generator(state: 11)
    for (name, t) in try presetTargets {
        var worst = 0.0
        let jScene = t.inputModel.lightness(luminance: t.toneScale.forwardLimit * 100)
        for _ in 0..<3000 {
            let h = g.next() * 360
            let jmh = SIMD3(g.next() * jScene, g.next() * t.reachColorfulness(hue: h), h)
            let back = t.decompressChromaAndInvertToneMap(t.toneMapAndCompressChroma(jmh))
            worst = max(worst, abs(back.x - jmh.x) / max(1, jmh.x), abs(back.y - jmh.y) / max(1, jmh.y))
            #expect(back.z == jmh.z)
        }
        #expect(worst <= 5e-9, "\(name): \(worst)")
    }
}

@Test func gamutCompressionRoundTrips() throws {
    // In-gamut colors (limiting RGB in [0, peak]³ as JMh) → decompressed → compressed. Where the color and
    // its decompressed J both lie at or below the analytical threshold, the compression line does not depend
    // on the uncompressed J and the round trip is exact to rounding; budget 1e-11 relative above 1 (measured
    // 1.1e-13). Above it, the two-pass inverse the documentation describes is approximate; budget 1e-3
    // (measured 2.2e-4, P3 100).
    var g = Generator(state: 13)
    for (name, t) in try presetTargets {
        let peak = t.peakLuminance / 100
        var analytic = 0.0
        var iterative = 0.0
        for _ in 0..<4000 {
            let jmh = t.limitingModel.jmh(fromRGB: SIMD3(g.next(), g.next(), g.next()) * peak)
            let decompressed = t.decompressGamut(jmh)
            let back = t.compressGamut(decompressed)
            let e = max(abs(back.x - jmh.x), abs(back.y - jmh.y)) / max(1, jmh.y)
            let cusp = t.cusp(hue: jmh.z)
            let threshold = cusp.lightness + 0.3 * (t.limitLightness - cusp.lightness)
            if max(jmh.x, decompressed.x) <= threshold { analytic = max(analytic, e) } else {
                iterative = max(iterative, e)
            }
        }
        #expect(analytic <= 1e-11, "\(name) analytic \(analytic)")
        #expect(iterative <= 1e-3, "\(name) iterative \(iterative)")
    }
}

@Test func displayColorsRoundTripThroughTheInverse() throws {
    // In-gamut display colors, linear limiting RGB on a 9³ grid over [0, peak]: inverse rendering, then
    // forward rendering, compared as a fraction of peak. Without the forward AP1 clamp, only the two-pass
    // gamut inverse above the analytical threshold and colors whose J exceeds J_max (rendered achromatic)
    // contribute; budget 3e-3 (measured 1.77e-3 P3 100, 2.9e-4 Rec.709 100, ≤ 3.6e-4 HDR). With the clamp,
    // display colors whose inverse lands just outside AP1 (cyans and yellows on the cube's faces, because
    // reach mode maps the AP1 boundary onto the limiting one only approximately) are pulled back by it;
    // budget 0.025 (measured 0.0177, Rec.2020 4000).
    for (name, t) in try presetTargets {
        let peak = t.peakLuminance / 100
        var unclamped = 0.0
        var clamped = 0.0
        for r in 0...8 {
            for g in 0...8 {
                for b in 0...8 {
                    let rgb = SIMD3(Double(r), Double(g), Double(b)) / 8 * peak
                    let scene = t.decompressChromaAndInvertToneMap(t.decompressGamut(t.limitingModel.jmh(fromRGB: rgb)))
                    let direct = t.limitingModel.rgb(fromJMh: t.compressGamut(t.toneMapAndCompressChroma(scene)))
                    unclamped = max(unclamped, simd_reduce_max(simd_abs(direct - rgb)) / peak)
                    let back = render(unrender(rgb, t), t)
                    clamped = max(clamped, simd_reduce_max(simd_abs(back - rgb)) / peak)
                }
            }
        }
        #expect(unclamped <= 3e-3, "\(name) unclamped \(unclamped)")
        #expect(clamped <= 0.025, "\(name) clamped \(clamped)")
    }
}

// MARK: - Guards

@Test func guardsAndBounds() throws {
    let t = try ACESRenderingTarget(peakLuminance: 1000, limitingPrimaries: p3)
    // Gamut compression: J ≤ 0 is black; M < 0 or J above J_max is achromatic.
    #expect(t.compressGamut(SIMD3(0, 50, 120)) == SIMD3(0, 0, 120))
    #expect(t.compressGamut(SIMD3(-5, 50, 120)) == SIMD3(0, 0, 120))
    #expect(t.compressGamut(SIMD3(40, -1, 120)) == SIMD3(40, 0, 120))
    #expect(t.compressGamut(SIMD3(t.limitLightness + 1, 50, 120)) == SIMD3(t.limitLightness + 1, 0, 120))
    #expect(t.decompressGamut(SIMD3(t.limitLightness + 1, 50, 120)) == SIMD3(t.limitLightness + 1, 0, 120))
    #expect(t.compressGamut(SIMD3(40, 0, 120)) == SIMD3(40, 0, 120))
    // Chroma compression: no lightness or colorfulness gives none.
    #expect(t.compressChroma(SIMD3(0, 30, 200), toneMappedLightness: 10).y == 0)
    #expect(t.compressChroma(SIMD3(30, 0, 200), toneMappedLightness: 10).y == 0)
    #expect(t.toneMapAndCompressChroma(SIMD3(0, 0, 0)) == SIMD3(0, 0, 0))
    #expect(t.toneMappedLightness(-3) == 0)
    // Hue is returned as given and wrapped for the lookups.
    let a = t.compressGamut(SIMD3(80, 120, 30))
    let b = t.compressGamut(SIMD3(80, 120, 390))
    #expect(b.z == 390 && abs(a.x - b.x) <= 1e-9 && abs(a.y - b.y) <= 1e-9)
    // Finite input gives finite output, at the extremes too.
    let extremes: [SIMD3<Double>] = [
        [1e30, 1e30, 10], [1e300, -1e300, 1e10], [1e-300, 1e300, -720], [100, 1e15, 359.99999999999994],
        [t.limitLightness, 1e6, 0], [1e-12, 1e4, 250], [1e-6, 300, 90],
    ]
    for v in extremes {
        for out in [
            t.compressGamut(v), t.decompressGamut(v), t.toneMapAndCompressChroma(v),
            t.decompressChromaAndInvertToneMap(v), t.compressChroma(v, toneMappedLightness: v.x),
            t.decompressChroma(v, lightness: v.x),
        ] {
            #expect(out.x.isFinite && out.y.isFinite && out.z.isFinite, "\(v): \(out)")
        }
    }
    // Non-finite input does not trap.
    _ = t.compressGamut(SIMD3(.nan, .nan, .nan))
    _ = t.decompressGamut(SIMD3(50, 50, .infinity))
    _ = t.toneMapAndCompressChroma(SIMD3(.nan, 10, .nan))
    _ = t.cusp(hue: .nan)
    _ = t.upperHullInverseGamma(hue: .infinity)
    _ = t.reachColorfulness(hue: -.infinity)
}

// MARK: - Generic kernels

@Test func gamutMappingKernelsInstantiateForFloatAndMetal() throws {
    // The Float port rebuilds every kernel and the tables from their coefficient lists. Float against Double
    // over the scene colors, through tone scale, chroma compression and gamut compression: J within 5e-4
    // absolute (measured 2.2e-4, Rec.2020 2000) and M within 1e-3 relative above 1 (measured 3.2e-4, Rec.2020
    // 4000). Float rounding of a hue can select a neighboring table interval, which moves the upper hull
    // gamma by its step (see tableLookupsAreContinuousInHue). GPU budgets belong to the Metal stage.
    for (name, t) in try presetTargets {
        let appearance = ACESAppearanceKernel<Float>(coefficients: t.inputModel.kernel.coefficients.map { Float($0) })
        let tone = ACESToneKernel<Float>(coefficients: t.toneScale.kernel.coefficients.map { Float($0) })
        let chroma = ACESChromaCompressionKernel<Float>(coefficients: t.chroma.coefficients.map { Float($0) })
        let gamut = ACESGamutCompressionKernel<Float>(coefficients: t.gamut.coefficients.map { Float($0) })
        let tables = ACESGamutTableKernel<Float>(coefficients: t.tables.coefficients.map { Float($0) })
        #expect(tables.searchLower == t.hueSearchRange.lowerBound && tables.searchUpper == t.hueSearchRange.upperBound)
        var worstJ = 0.0
        var worstM = 0.0
        for c in sceneColors {
            let jmh = inputJMh(c, t)
            let expected = t.compressGamut(t.toneMapAndCompressChroma(jmh))
            let j = Float(jmh.x), m = Float(jmh.y), h = Float(jmh.z)
            let jt = ACESChromaCompressionKernel<Float>.toneMappedLightness(j, appearance: appearance, tone: tone)
            let reach = tables.reach(hue: h)
            let mc = chroma.compress(lightness: j, colorfulness: m, hue: h, toneMappedLightness: jt, reach: reach)
            let cusp = tables.cusp(hue: h)
            let out = gamut.forward(
                lightness: jt, colorfulness: mc, cuspLightness: cusp.0, cuspColorfulness: cusp.1,
                upperHullInverseGamma: tables.upperHullInverseGamma(hue: h), reach: reach)
            worstJ = max(worstJ, abs(Double(out.0) - expected.x))
            worstM = max(worstM, abs(Double(out.1) - expected.y) / max(1, expected.y))
        }
        #expect(worstJ <= 5e-4 && worstM <= 1e-3, "\(name) J \(worstJ) M \(worstM)")
    }
    #expect(ACESChromaCompressionKernel<Double>.coefficientCount == 6)
    #expect(ACESGamutCompressionKernel<Double>.coefficientCount == 5)

    // The Metal emitter instantiates the per-sample steps with buffer reads and binds each to a temporary.
    let names = (0..<ACESGamutCompressionKernel<ShaderScalar>.coefficientCount).map { ShaderScalar("g[\($0)]") }
    let shaderGamut = ACESGamutCompressionKernel<ShaderScalar>(coefficients: names)
    let intersection = shaderGamut.axisIntersection(
        lightness: ShaderScalar("j"), colorfulness: ShaderScalar("m"), focus: ShaderScalar("f"),
        gain: ShaderScalar("k"))
    #expect(intersection.source.contains("sqrt(") && intersection.source.contains("g[0]"))
    let remap = ACESGamutCompressionKernel<ShaderScalar>.remap(
        ShaderScalar("m"), gamut: ShaderScalar("b"), reach: ShaderScalar("r"), inverse: true)
    #expect(remap.source.contains("0.75f"))
    let chromaNames = (0..<ACESChromaCompressionKernel<ShaderScalar>.coefficientCount).map { ShaderScalar("c[\($0)]") }
    let shaderChroma = ACESChromaCompressionKernel<ShaderScalar>(coefficients: chromaNames)
    #expect(shaderChroma.normalization(hue: ShaderScalar("h")).source.contains("cos("))
    let toe = ACESChromaCompressionKernel<ShaderScalar>.toe(
        ShaderScalar("x"), limit: ShaderScalar("l"), ShaderScalar("a"), ShaderScalar("b"), inverse: false)
    #expect(toe.source.hasPrefix("(l < x ? x : "))
}

// MARK: - Frozen fixtures


// Inputs and outputs of `VideoBehaviorVersion.v1`, frozen. Every value also agrees within 1e-14 relative with
// an independent float64 evaluation of ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl.
private struct GamutMappingFixture: Sendable {
    let name: String
    let peak: Double
    let primaries: @Sendable () throws -> ACESPrimaries
    /// limitLightness, midLightness, saturation, saturationThreshold, compression, chromaNormalizationScale,
    /// focusDistance, lowerHullGamma.
    let scalars: [Double]
    let searchRange: ClosedRange<Int>
    /// Table index → hue, cusp J, cusp M, upper hull reciprocal gamma, reach M.
    let rows: [(Int, [Double])]
    /// Scene JMh → toneMapAndCompressChroma.
    let chroma: [(SIMD3<Double>, SIMD3<Double>)]
    /// JMh → compressGamut, decompressGamut.
    let gamut: [(SIMD3<Double>, SIMD3<Double>, SIMD3<Double>)]
    /// AP0 → linear limiting RGB through `render`.
    let render: [(SIMD3<Double>, SIMD3<Double>)]
}

private let gamutMappingFixtures: [GamutMappingFixture] = [
    GamutMappingFixture(
        name: "Rec.709 100 cd/m²", peak: 100, primaries: { try rec709 },
        scalars: [100.0, 34.09653482038493, 1.3, 0.005, 2.4, 1.0000530626195414, 1.35, 1.14],
        searchRange: 0...2,
        rows: [
            (0, [-1.0185896146873574, 54.54076636420536, 70.64426436655428, 1.1244638138704919, 165.07568359375]),
            (1, [0.0, 54.250704707128705, 70.83348578747454, 1.125591684471589, 166.790771484375]),
            (2, [0.9994357412165261, 53.973823743151264, 71.02529192324481, 1.12668307912363, 168.4814453125]),
            (45, [44.21451928355071, 59.43397452321132, 54.87048691904805, 1.1033442428650315, 116.34521484375]),
            (90, [89.12334746486104, 79.52883335471691, 47.13022285227268, 1.0499871827736478, 79.79736328125]),
            (180, [179.22124406527482, 85.89488444711805, 36.5864920670394, 1.0252495228559808, 84.228515625]),
            (270, [269.27075262601073, 49.539197292363326, 45.741270573386394, 1.0287903048569902, 120.93505859375]),
            (359, [357.9628207706253, 54.83875187024568, 70.46179473846946, 1.1233150959178355, 163.34228515625]),
            (360, [358.98141038531264, 54.54076636420536, 70.64426436655428, 1.1244638138704919, 165.07568359375]),
            (361, [360.0, 54.250704707128705, 70.83348578747454, 1.125591684471589, 166.790771484375]),
        ],
        chroma: [
            ([10.0, 20.0, 30.0], [2.4290189908214663, 5.935043883234074, 30.0]),
            ([50.0, 60.0, 140.0], [38.52825468562428, 48.63411375651114, 140.0]),
            ([90.0, 40.0, 250.0], [65.0525692672783, 21.297278746133202, 250.0]),
            ([150.0, 200.0, 330.0], [83.92010822357018, 119.62239334047185, 330.0]),
            ([30.0, 5.0, 0.5], [19.735522783672817, 5.1419723171873075, 0.5]),
            ([250.0, 150.0, 100.0], [94.2022705882479, 43.53680384908232, 100.0]),
        ],
        gamut: [
            ([40.0, 80.0, 25.0], [39.66781049731927, 61.28553697914343, 25.0], [39.86503827978026, 72.3967009736874, 25.0]),
            ([70.0, 60.0, 110.0], [69.91062482977242, 43.66519236397309, 110.0], [69.94907231825036, 50.692114122850015, 110.0]),
            ([20.0, 90.0, 260.0], [24.676663317750233, 20.43922097802886, 260.0], [24.63916961297298, 20.996903055082893, 260.0]),
            ([95.0, 30.0, 300.0], [94.01544730420527, 5.853742054973453, 300.0], [93.92750266970681, 6.029351386319483, 300.0]),
            ([60.0, 120.0, 200.0], [61.21889619663053, 25.6429472843308, 200.0], [61.21175909658244, 26.195443655504, 200.0]),
            ([98.0, 20.0, 180.0], [97.91299330514714, 5.091674155654022, 180.0], [97.91202098652684, 5.194474100369369, 180.0]),
        ],
        render: [
            ([0.18, 0.18, 0.18], [0.09999932511260248, 0.0999993251126024, 0.09999932511260246]),
            ([0.5, 0.1, 0.02], [0.6309975111796351, 0.009538655611932186, 0.004467927109125951]),
            ([0.02, 0.3, 0.05], [-0.001762925486477683, 0.18349556165271416, 0.058323745003050265]),
            ([0.05, 0.02, 0.8], [-0.0010187687003396124, 0.02778429094401852, 0.2849950615775941]),
            ([4.0, 2.0, 0.5], [1.0592442933598303, 0.6105585513832057, 0.43183831353098356]),
            ([12.0, 0.1, 0.1], [1.164719316698804, 0.3257006945212514, 0.28960624287058906]),
            ([0.0, 0.0, 1.0], [-0.0015094498430092678, 0.03638912901804042, 0.37483055273248356]),
        ]),
    GamutMappingFixture(
        name: "P3-D65 1000 cd/m²", peak: 1000, primaries: { try p3 },
        scalars: [283.24989942243343, 40.81688343908736, 0.40300000000000014, 0.0005, 10.319999999999999, 2.4845958086163513, 3.7125000000000004, 1.21],
        searchRange: -1...3,
        rows: [
            (0, [-1.0041315883284483, 165.5955403451221, 210.20626566030415, 1.118545017613807, 394.512939453125]),
            (1, [0.0, 164.6174341531218, 211.09881113481984, 1.1198217471242369, 398.651123046875]),
            (2, [0.9969285479842726, 163.67596197488066, 211.98748815820366, 1.121078381059906, 402.716064453125]),
            (45, [43.89747559817145, 171.70298327208107, 175.41600575152646, 1.1120915520682026, 287.53662109375]),
            (90, [89.2019740073498, 225.32873301659677, 146.13211292268412, 1.065931063198574, 196.514892578125]),
            (180, [178.97761600648954, 239.74445718224655, 114.18656131539696, 1.027744845279989, 199.420166015625]),
            (270, [268.8839664529624, 144.41790036596836, 120.11805527344511, 1.0214463840399004, 269.891357421875]),
            (359, [357.9917368233431, 166.60319436478957, 209.3186078199643, 1.1172483395387531, 390.3076171875]),
            (360, [358.99586841167155, 165.5955403451221, 210.20626566030415, 1.118545017613807, 394.512939453125]),
            (361, [360.0, 164.6174341531218, 211.09881113481984, 1.1198217471242369, 398.651123046875]),
        ],
        chroma: [
            ([10.0, 20.0, 30.0], [2.7704592619725013, 6.670262356513456, 30.0]),
            ([50.0, 60.0, 140.0], [46.64188030322181, 57.534856701776825, 140.0]),
            ([90.0, 40.0, 250.0], [92.32319488968359, 34.311292648727054, 250.0]),
            ([150.0, 200.0, 330.0], [150.02247188602334, 197.886896179189, 330.0]),
            ([30.0, 5.0, 0.5], [22.739530491314202, 5.631371816408746, 0.5]),
            ([250.0, 150.0, 100.0], [211.82301561285945, 94.85337340747516, 100.0]),
        ],
        gamut: [
            ([40.0, 80.0, 25.0], [40.08714081342654, 74.05906383550271, 25.0], [38.490291463828584, 182.92630614415543, 25.0]),
            ([150.0, 250.0, 25.0], [146.3024292463928, 220.54118748950077, 25.0], [215.5220942492693, 772.0192440946512, 25.0]),
            ([200.0, 180.0, 110.0], [199.486677394183, 142.6570044423089, 110.0], [199.5929733335672, 150.38978057030786, 110.0]),
            ([60.0, 300.0, 260.0], [61.9122546021864, 55.9390465314544, 260.0], [61.900571769138814, 57.43012589376792, 260.0]),
            ([250.0, 120.0, 300.0], [242.4733145202323, 39.453686586729816, 300.0], [242.04795345664076, 41.10088629328423, 300.0]),
            ([277.5849014339848, 20.0, 180.0], [277.56444022268806, 13.236134337496864, 180.0], [277.56745862304433, 14.241301947010406, 180.0]),
        ],
        render: [
            ([0.18, 0.18, 0.18], [0.14511552007246403, 0.14511552007246387, 0.14511552007246392]),
            ([0.5, 0.1, 0.02], [0.8694176611411958, 0.024513352726628992, 0.014074069613878694]),
            ([0.02, 0.3, 0.05], [-0.012020586792715674, 0.2645406489350327, 0.06194228327291895]),
            ([0.05, 0.02, 0.8], [-0.006073345096017771, 0.02529701602596285, 0.3999247695601509]),
            ([4.0, 2.0, 0.5], [5.322858593497106, 2.103004445035743, 0.9244891680470109]),
            ([12.0, 0.1, 0.1], [10.97707671861952, 0.7189164400836281, 0.6842505218061117]),
            ([0.0, 0.0, 1.0], [-0.007575250481855318, 0.03516237913293935, 0.5419691512847948]),
        ]),
    GamutMappingFixture(
        name: "Rec.2020 1000 cd/m²", peak: 1000, primaries: { try rec2020 },
        scalars: [283.24989942243343, 40.81688343908736, 0.40300000000000014, 0.0005, 10.319999999999999, 2.4845958086163513, 3.7125000000000004, 1.21],
        searchRange: -1...3,
        rows: [
            (0, [-1.0041315883284483, 176.5398950319201, 271.6741052146819, 1.1066606326283865, 394.512939453125]),
            (1, [0.0, 175.4134777193527, 273.3663279542878, 1.1080377371250802, 398.651123046875]),
            (2, [0.9791703159205412, 174.35197937673604, 274.9900210820877, 1.1093581783342024, 402.716064453125]),
            (45, [44.14511698806943, 191.18442116660714, 194.2611145331477, 1.091473529235422, 287.53662109375]),
            (90, [89.7075538392653, 237.87995932540844, 159.97757924153856, 1.0601580142743443, 196.514892578125]),
            (180, [179.68865065865032, 231.30027601302388, 164.5148307731413, 1.0294108407315954, 199.420166015625]),
            (270, [268.9612792094896, 124.38590868763939, 140.72867783797994, 1.0227471347599193, 269.891357421875]),
            (359, [357.9917368233431, 177.7033448820004, 269.9608213346535, 1.1052720342699092, 390.3076171875]),
            (360, [358.99586841167155, 176.5398950319201, 271.6741052146819, 1.1066606326283865, 394.512939453125]),
            (361, [360.0, 175.4134777193527, 273.3663279542878, 1.1080377371250802, 398.651123046875]),
        ],
        chroma: [
            ([10.0, 20.0, 30.0], [2.7704592619725013, 6.670262356513456, 30.0]),
            ([50.0, 60.0, 140.0], [46.64188030322181, 57.534856701776825, 140.0]),
            ([90.0, 40.0, 250.0], [92.32319488968359, 34.311292648727054, 250.0]),
            ([150.0, 200.0, 330.0], [150.02247188602334, 197.886896179189, 330.0]),
            ([30.0, 5.0, 0.5], [22.739530491314202, 5.631371816408746, 0.5]),
            ([250.0, 150.0, 100.0], [211.82301561285945, 94.85337340747516, 100.0]),
        ],
        gamut: [
            ([40.0, 80.0, 25.0], [40.0, 80.0, 25.0], [40.0, 80.0, 25.0]),
            ([150.0, 250.0, 25.0], [149.99999999999994, 250.0, 25.0], [149.99999999999994, 250.0, 25.0]),
            ([200.0, 180.0, 110.0], [199.6094531173777, 149.4994367820625, 110.0], [199.6465726133485, 152.39836027588916, 110.0]),
            ([60.0, 300.0, 260.0], [59.99999999999999, 300.0, 260.0], [59.99999999999999, 300.0, 260.0]),
            ([250.0, 120.0, 300.0], [242.1535443176925, 40.4697760372439, 300.0], [241.68360333208602, 42.25543141651307, 300.0]),
            ([277.5849014339848, 20.0, 180.0], [277.56970565716523, 15.353579076707392, 180.0], [277.57490364881227, 16.94528165676633, 180.0]),
        ],
        render: [
            ([0.18, 0.18, 0.18], [0.14511552007246376, 0.14511552007246387, 0.1451155200724639]),
            ([0.5, 0.1, 0.02], [0.6609335387977563, 0.06303225670494465, 0.01322256205825115]),
            ([0.02, 0.3, 0.05], [-0.003073526738841517, 0.2824687188043787, 0.036848398538206505]),
            ([0.05, 0.02, 0.8], [0.0006587524519980834, 0.004435964687931504, 0.5070839637481895]),
            ([4.0, 2.0, 0.5], [4.474175371676151, 2.235586355806708, 0.9399095367778799]),
            ([12.0, 0.1, 0.1], [10.86491664317397, 0.8303871247393559, 0.4290335014298255]),
            ([0.0, 0.0, 1.0], [-3.388866907721999e-05, 0.004757128476570227, 0.6973803038280378]),
        ]),
]

private func fixtureClose(_ actual: Double, _ expected: Double) -> Bool {
    abs(actual - expected) <= 1e-12 * max(1, abs(expected))
}

private func fixtureClose(_ actual: SIMD3<Double>, _ expected: SIMD3<Double>) -> Bool {
    fixtureClose(actual.x, expected.x) && fixtureClose(actual.y, expected.y) && fixtureClose(actual.z, expected.z)
}

@Test func frozenGamutMappingFixtures() throws {
    // Tables come from bisections with fixed tolerances and the per-sample math is closed form, so a target's
    // numbers are deterministic; budget 1e-12 relative above 1, absolute below.
    for fixture in gamutMappingFixtures {
        let t = try ACESRenderingTarget(peakLuminance: fixture.peak, limitingPrimaries: fixture.primaries())
        let scalars = [
            t.limitLightness, t.midLightness, t.saturation, t.saturationThreshold, t.compression,
            t.chromaNormalizationScale, t.focusDistance, t.lowerHullGamma,
        ]
        for (a, e) in zip(scalars, fixture.scalars) {
            #expect(fixtureClose(a, e), "\(fixture.name) scalar \(a) vs \(e)")
        }
        #expect(t.hueSearchRange == fixture.searchRange, "\(fixture.name)")
        for (i, expected) in fixture.rows {
            let row = [
                t.hues[i], t.cuspLightness[i], t.cuspColorfulness[i], t.upperHullInverseGamma[i], t.reachColorfulness[i],
            ]
            for (a, e) in zip(row, expected) { #expect(fixtureClose(a, e), "\(fixture.name) row \(i): \(a) vs \(e)") }
        }
        for (input, expected) in fixture.chroma {
            let out = t.toneMapAndCompressChroma(input)
            #expect(fixtureClose(out, expected), "\(fixture.name) chroma \(input): \(out)")
        }
        for (input, forward, inverse) in fixture.gamut {
            let out = t.compressGamut(input)
            #expect(fixtureClose(out, forward), "\(fixture.name) gamut \(input): \(out)")
            let back = t.decompressGamut(input)
            #expect(fixtureClose(back, inverse), "\(fixture.name) inverse gamut \(input): \(back)")
        }
        for (aces, expected) in fixture.render {
            let rgb = render(aces, t)
            #expect(fixtureClose(rgb, expected), "\(fixture.name) render \(aces): \(rgb)")
        }
    }
}
