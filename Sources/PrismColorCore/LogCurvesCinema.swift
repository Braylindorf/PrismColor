import Foundation

/// An exposure index whose LogC3 parameters ARRI's specification tabulates.
public struct LogC3ExposureIndex: Hashable, Sendable {
    public let value: Int

    /// Nil for an index the specification does not tabulate.
    public init?(_ value: Int) {
        guard Self.exposureValue[value] != nil else { return nil }
        self.value = value
    }

    /// The `(x > cut) ? c * log10(a * x + b) + d : e * x + f` parameters of one exposure index.
    struct Parameters {
        let cut, a, b, c, d, e, f: Double
    }

    var parameters: Parameters { Self.exposureValue[value]! }

    /// ARRI, "ALEXA Log C Curve – Usage in VFX" (Harald Brendel, revision 09-Mar-17), Appendix, "ALEXA (SUP 3.x)
    /// Log C Curve": the table "for conversion between Log C values and exposure values". Exposure value is
    /// relative scene exposure with a perfect white card at 1.0, so 18% gray is 0.18. The specification
    /// tabulates EI 160 to 1600 and states that EI above 1600 cannot be expressed in this formula.
    static let exposureValue: [Int: Parameters] = [
        160: Parameters(cut: 0.005561, a: 5.555556, b: 0.080216, c: 0.269036, d: 0.381991, e: 5.842037, f: 0.092778),
        200: Parameters(cut: 0.006208, a: 5.555556, b: 0.076621, c: 0.266007, d: 0.382478, e: 5.776265, f: 0.092782),
        250: Parameters(cut: 0.006871, a: 5.555556, b: 0.072941, c: 0.262978, d: 0.382966, e: 5.710494, f: 0.092786),
        320: Parameters(cut: 0.007622, a: 5.555556, b: 0.068768, c: 0.259627, d: 0.383508, e: 5.637732, f: 0.092791),
        400: Parameters(cut: 0.008318, a: 5.555556, b: 0.064901, c: 0.256598, d: 0.383999, e: 5.571960, f: 0.092795),
        500: Parameters(cut: 0.009031, a: 5.555556, b: 0.060939, c: 0.253569, d: 0.384493, e: 5.506188, f: 0.092800),
        640: Parameters(cut: 0.009840, a: 5.555556, b: 0.056443, c: 0.250219, d: 0.385040, e: 5.433426, f: 0.092805),
        800: Parameters(cut: 0.010591, a: 5.555556, b: 0.052272, c: 0.247190, d: 0.385537, e: 5.367655, f: 0.092809),
        1000: Parameters(cut: 0.011361, a: 5.555556, b: 0.047996, c: 0.244161, d: 0.386036, e: 5.301883, f: 0.092814),
        1280: Parameters(cut: 0.012235, a: 5.555556, b: 0.043137, c: 0.240810, d: 0.386590, e: 5.229121, f: 0.092819),
        1600: Parameters(cut: 0.013047, a: 5.555556, b: 0.038625, c: 0.237781, d: 0.387093, e: 5.163350, f: 0.092824),
    ]
}

extension LogCurve {
    /// S-Log3, LogC3, LogC4, ACEScct and DaVinci Intermediate.
    ///
    /// Where a document states which side of a breakpoint the breakpoint itself belongs to, the comparison keeps
    /// it: `S.below(S(cut), x, …)` is `cut < x`, and `S.below(x, S(cut), …)` is `x < cut`.
    func evaluateCinema<S: CurveScalar>(_ x: S, inverse: Bool, behavior: VideoBehaviorVersion) -> S {
        switch behavior {
        case .v1, .v2: break
        }
        switch self {
        case .sLog3:
            // Sony, "Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3" (PDF of 2014-02-15),
            // Appendix "S-Log3 Formula". Linear is scene linear reflection (18% gray 0.18, 90% white 0.9).
            // Encode: in >= 0.01125000 is logarithmic. Decode: in >= 171.2102946929 / 1023.0 is logarithmic.
            let toe = 171.2102946929, black = 95.0, linearCut = 0.01125000
            let grey = 420.0, slope = 261.5, offset = 0.01, max = 1023.0
            return inverse
                ? S.below(
                    x, S(linearCut),
                    { (x * S((toe - black) / linearCut) + S(black)) / S(max) },
                    { (S(grey) + S.logTen((x + S(offset)) / S(0.18 + offset)) * S(slope)) / S(max) })
                : S.below(
                    x, S(toe / max),
                    { (x * S(max) - S(black)) * S(linearCut / (toe - black)) },
                    { S.power(S(10), (x * S(max) - S(grey)) / S(slope)) * S(0.18 + offset) - S(offset) })

        case .logC3(let index):
            // ARRI, "ALEXA Log C Curve – Usage in VFX", "Formula": lin2log is
            // (x > cut) ? c * log10(a * x + b) + d : e * x + f, and log2lin is
            // (t > e * cut + f) ? (pow(10, (t - d) / c) - b) / a : (t - f) / e.
            let p = index.parameters
            return inverse
                ? S.below(S(p.cut), x, { S(p.c) * S.logTen(S(p.a) * x + S(p.b)) + S(p.d) }, { S(p.e) * x + S(p.f) })
                : S.below(
                    S(p.e * p.cut + p.f), x,
                    { (S.power(S(10), (x - S(p.d)) / S(p.c)) - S(p.b)) / S(p.a) },
                    { (x - S(p.f)) / S(p.e) })

        case .logC4:
            // ARRI, "ARRI LogC4 Logarithmic Color Space Specification" (23 January 2025), section 4.1:
            // a (Eq. 2a, with Eq. 4's 117.45), b (Eq. 1b), c (Eq. 1c), s (Eq. 2b), t (Eq. 2c).
            // Encode (Eq. 2): Escene >= t is logarithmic. Decode (Eq. 3): E' >= 0 is logarithmic.
            let a = (pow(2.0, 18) - 16) / 117.45
            let b = (1023.0 - 95) / 1023
            let c = 95.0 / 1023
            let s = 7 * log(2.0) * pow(2.0, 7 - 14 * c / b) / (a * b)
            let t = (pow(2.0, 14 * (-c / b) + 6) - 64) / a
            return inverse
                ? S.below(x, S(t), { (x - S(t)) / S(s) }, { (S.logTwo(S(a) * x + S(64)) - S(6)) / S(14) * S(b) + S(c) })
                : S.below(
                    x, S(0), { x * S(s) + S(t) }, { (S.expTwo(S(14) * (x - S(c)) / S(b) + S(6)) - S(64)) / S(a) })

        case .acesCCT:
            // Academy, "ACEScct – A Quasi-Logarithmic Encoding of ACES Data for use within Color Grading Systems"
            // (S-2016-001, docs.acescentral.com). Equation 1 (lin_AP1 <= X_break is linear) and Equation 3
            // (ACEScct <= Y_break is linear). Linear is linear AP1; the AP0 matrix is not part of the curve.
            let xBreak = 0.0078125, yBreak = 0.155251141552511
            let a = 10.5402377416545, b = 0.0729055341958355
            return inverse
                ? S.below(S(xBreak), x, { (S.logTwo(x) + S(9.72)) / S(17.52) }, { S(a) * x + S(b) })
                : S.below(S(yBreak), x, { S.expTwo(x * S(17.52) - S(9.72)) }, { (x - S(b)) / S(a) })

        case .davinciIntermediate:
            // Blackmagic Design, "DaVinci Resolve 17 Wide Gamut Intermediate" (version 1.1, August 2021),
            // "DaVinci Intermediate (OETF)": Parameters table, Forward OETF (L <= DI_LIN_CUT is linear) and
            // Inverse OETF (V <= DI_LOG_CUT is linear).
            let diA = 0.0075, diB = 7.0, diC = 0.07329248, diM = 10.44426855
            let linCut = 0.00262409, logCut = 0.02740668
            return inverse
                ? S.below(S(linCut), x, { (S.logTwo(x + S(diA)) + S(diB)) * S(diC) }, { x * S(diM) })
                : S.below(S(logCut), x, { S.expTwo(x / S(diC) - S(diB)) - S(diA) }, { x / S(diM) })

        case .log3G10, .canonLog2, .canonLog3, .blackmagicFilmGen5, .fLog, .fLog2, .nLog, .dLog:
            preconditionFailure("\(self) is evaluated by evaluateBroadcast.")
        }
    }
}
