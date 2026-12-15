import Foundation

/// ICC.1:2022 Table 68. The forward ICC function decodes device codes to linear light.
public struct ParametricCurve: Equatable, Sendable {
    public let type: Int
    public let parameters: [Double]

    public init(type: Int, parameters p: [Double]) throws {
        let counts = [1, 3, 4, 5, 7]
        guard counts.indices.contains(type), p.count == counts[type], p.allSatisfy(\.isFinite),
            p[0] > 0, type == 0 || p[1] > 0
        else { throw ColorError("Invalid ICC parametric curve of type \(type).", reason: .invalidICC) }
        self.type = type
        parameters = p
    }
}

/// PQ linear values are absolute cd/m². HLG values are relative scene light.
/// The HLG scene-to-display step works on all three linear channels together.
public enum TransferFunction: Equatable, Sendable {
    case gamma(Double)
    case sRGB
    case parametric(ParametricCurve)
    case bt709, bt2020TwelveBit, pq, hlg, vLog
    /// A published camera or grading log curve, evaluated with `VideoBehaviorVersion.v1`. Linear values are
    /// scene light as `docs/video.md` defines it for the curve.
    case log(LogCurve)

    /// Camera and grading logs use relative scene light and may need a video code-range mapping.
    var isLog: Bool {
        switch self {
        case .log, .vLog: true
        default: false
        }
    }

    public func decode(_ x: Double) -> Double { evaluate(x, inverse: false) }
    public func encode(_ x: Double) -> Double { evaluate(x, inverse: true) }
    public func decode(_ values: [Float]) -> [Float] { values.map { evaluate($0, inverse: false) } }
    public func encode(_ values: [Float]) -> [Float] { values.map { evaluate($0, inverse: true) } }

    /// An expression over a caller-supplied scalar Metal float, from the same equations as CPU evaluation.
    public func metalExpression(input: String, encoding: Bool) -> String {
        evaluate(ShaderScalar(input), inverse: encoding).source
    }

    func evaluate<S: CurveScalar>(_ x: S, inverse: Bool) -> S {
        func power(_ value: S, _ exponent: Double) -> S { S.power(value, S(exponent)) }
        func piece(_ breakpoint: Double, _ lower: @autoclosure () -> S, _ upper: @autoclosure () -> S) -> S {
            S.below(x, S(breakpoint), lower, upper)
        }
        func piecewisePower(g: Double, a: Double, b: Double, c: Double, d: Double, e: Double, f: Double) -> S {
            if inverse {
                return piece(
                    pow(max(0, a * d + b), g) + e,
                    c == 0 ? S(d) : (x - S(f)) / S(c),
                    (power(S.maximum(x - S(e), S(0)), 1 / g) - S(b)) / S(a))
            }
            return piece(d, S(c) * x + S(f), power(S.maximum(S(a) * x + S(b), S(0)), g) + S(e))
        }
        switch self {
        case .gamma(let g):  // ICC.1 curveType, one entry
            return S.signed(power(S.magnitude(x), inverse ? 1 / g : g), x)
        case .sRGB:  // IEC 61966-2-1, sign reflection for extended-range samples
            let v = S.magnitude(x)
            let y =
                inverse
                ? S.below(S(0.0031308), v, { S(1.055) * power(v, 1 / 2.4) - S(0.055) }, { S(12.92) * v })
                : S.below(S(0.04045), v, { power((v + S(0.055)) / S(1.055), 2.4) }, { v / S(12.92) })
            return S.signed(y, x)
        case .parametric(let curve):
            let p = curve.parameters
            if curve.type == 0 { return power(S.maximum(S(0), x), inverse ? 1 / p[0] : p[0]) }
            switch curve.type {
            case 1, 2:
                let offset = curve.type == 2 ? p[3] : 0
                return piecewisePower(g: p[0], a: p[1], b: p[2], c: 0, d: -p[2] / p[1], e: offset, f: offset)
            default:
                return piecewisePower(
                    g: p[0], a: p[1], b: p[2], c: p[3], d: p[4],
                    e: curve.type == 4 ? p[5] : 0, f: curve.type == 4 ? p[6] : 0)
            }
        case .bt709, .bt2020TwelveBit:  // ITU-R BT.709-6, BT.2020-2 Table 4
            let a = self == .bt709 ? 1.099 : 1.0993
            let b = self == .bt709 ? 0.018 : 0.0181
            return inverse
                ? piece(b, S(4.5) * x, S(a) * power(x, 0.45) - S(a - 1))
                : piece(4.5 * b, x / S(4.5), power((x + S(a - 1)) / S(a), 1 / 0.45))
        case .pq:  // SMPTE ST 2084, also BT.2100 Table 4
            let m1 = 2610.0 / 16384
            let m2 = 2523.0 / 32
            let c1 = S(3424.0 / 4096)
            let c2 = S(2413.0 / 128)
            let c3 = S(2392.0 / 128)
            if inverse {
                let v = power(S.maximum(S(0), x) / S(10000), m1)
                return power((c1 + c2 * v) / (S(1) + c3 * v), m2)
            }
            let v = power(S.maximum(S(0), x), 1 / m2)
            return S(10000) * power(S.maximum(v - c1, S(0)) / (c2 - c3 * v), 1 / m1)
        case .hlg:  // ITU-R BT.2100 Table 5 OETF and inverse
            let a = 0.17883277
            let b = 1 - 4 * a
            let c = 0.5 - a * Foundation.log(4 * a)
            return inverse
                ? piece(1.0 / 12, power(S(3) * x, 0.5), S(a) * S.naturalLog(S(12) * x - S(b)) + S(c))
                : piece(0.5, x * x / S(3), (S.exponential((x - S(c)) / S(a)) + S(b)) / S(12))
        case .vLog:  // Panasonic V-Log/V-Gamut Reference Manual, V-Log transfer equations
            return inverse
                ? piece(0.01, S(5.6) * x + S(0.125), S(0.241514) * S.logTen(x + S(0.00873)) + S(0.598206))
                : piece(0.181, (x - S(0.125)) / S(5.6), S.power(S(10), (x - S(0.598206)) / S(0.241514)) - S(0.00873))
        case .log(let curve):
            return curve.evaluate(x, inverse: inverse, behavior: .v1)
        }
    }
}

/// Zero-black BT.2100 HLG OOTF for BT.2020 primaries. The caller supplies display peak and system gamma.
public enum HLGDisplay {
    /// Nominal HLG system gamma for a display's nominal peak luminance in cd/m², in the reference viewing
    /// environment. Nil unless the peak is positive and finite.
    ///
    /// ITU-R BT.2100-3 (02/2025), Table 5, Note 5f (also Report ITU-R BT.2390-11, §6.2): from 400 through
    /// 2 000 cd/m² γ = 1.2 + 0.42 log10(Lw / 1 000); outside that range the extended formula
    /// γ = 1.2 × κ^log2(Lw / 1 000), κ = 1.111. The result is not rounded, and no surround adjustment
    /// (Note 5g) is applied.
    public static func systemGamma(peak: Double, behavior: VideoBehaviorVersion = .v1) -> Double? {
        guard peak.isFinite, peak > 0 else { return nil }
        let ratio = peak / 1000
        if (400...2000).contains(peak) { return 1.2 + 0.42 * log10(ratio) }
        return 1.2 * pow(1.111, log2(ratio))
    }

    private static func luminance<S: CurveScalar>(_ r: S, _ g: S, _ b: S) -> S {
        r * S(0.2627) + g * S(0.6780) + b * S(0.0593)
    }
    public static func luminance(_ rgb: SIMD3<Double>) -> Double { luminance(rgb.x, rgb.y, rgb.z) }
    public static func display(_ scene: SIMD3<Double>, peak: Double, gamma: Double) -> SIMD3<Double> {
        scene * factor(luminance(scene), peak: peak, gamma: gamma, inverse: false)
    }
    public static func scene(_ display: SIMD3<Double>, peak: Double, gamma: Double) -> SIMD3<Double> {
        display * factor(luminance(display), peak: peak, gamma: gamma, inverse: true)
    }

    private static func factor<S: CurveScalar>(_ y: S, peak: Double, gamma: Double, inverse: Bool) -> S {
        S.below(
            S(0), y,
            {
                inverse ? S.power(y / S(peak), S(1 / gamma - 1)) / S(peak) : S(peak) * S.power(y, S(gamma - 1))
            }, { S(0) })
    }

    public static func metalFactor(rgb: String, peak: Double, gamma: Double, inverse: Bool) -> String {
        let y = luminance(
            ShaderScalar("(" + rgb + ").r"), ShaderScalar("(" + rgb + ").g"), ShaderScalar("(" + rgb + ").b"))
        return factor(y, peak: peak, gamma: gamma, inverse: inverse).source
    }
}
