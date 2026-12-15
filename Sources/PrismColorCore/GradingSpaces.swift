import Foundation
import simd

/// The scalar operations the grading spaces need beyond `ACESScalar`.
protocol GradingScalar: ACESScalar {
    static func roundDown(_ x: Self) -> Self
    /// A quarter of the precision's largest finite value.
    static var correctionLimit: Self { get }
}

extension Double: GradingScalar {
    static func roundDown(_ x: Self) -> Self { x.rounded(.down) }
    static var correctionLimit: Self { greatestFiniteMagnitude / 4 }
}

extension Float: GradingScalar {
    static func roundDown(_ x: Self) -> Self { x.rounded(.down) }
    static var correctionLimit: Self { greatestFiniteMagnitude / 4 }
}

extension ShaderScalar: GradingScalar {
    static func roundDown(_ x: Self) -> Self { Self("floor(\(x.source))") }
    static var correctionLimit: Self { Self(Double(Float.greatestFiniteMagnitude / 4)) }
}

/// One step of a three-channel conversion. The CPU applies the steps in order; Metal assigns each step's
/// result to a `float3` temporary, so a later step reads earlier results without repeating their expressions.
private enum GradingStep {
    case matrix([Double])
    case cubeRoot, cube
    case labToLCh, lchToLab
    case rgbToHSV, hsvToRGB, rgbToHSL(VideoMath), hslToRGB(VideoMath)
}

private func metalSteps(_ steps: [GradingStep], _ value: String) -> String {
    let c = (ShaderScalar("gsC.x"), ShaderScalar("gsC.y"), ShaderScalar("gsC.z"))
    var source = "{ float3 gsC = \(value); "
    for step in steps {
        let (x, y, z) = GradingSpaceConversion.apply(step, c)
        source += "gsC = float3(\(x.source), \(y.source), \(z.source)); "
    }
    return source + "\(value) = gsC; }\n"
}

/// A row-major 3×3 matrix applied to a column vector.
private func multiply<S: CurveScalar>(_ m: [Double], _ v: (S, S, S)) -> (S, S, S) {
    (S(m[0]) * v.0 + S(m[1]) * v.1 + S(m[2]) * v.2,
     S(m[3]) * v.0 + S(m[4]) * v.1 + S(m[5]) * v.2,
     S(m[6]) * v.0 + S(m[7]) * v.1 + S(m[8]) * v.2)
}

private func rowMajor(_ m: simd_double3x3) -> [Double] {
    (0..<3).flatMap { r in (0..<3).map { c in m[c][r] } }
}

private func matrix(rows: [Double]) -> simd_double3x3 {
    simd_double3x3(rows: [SIMD3(rows[0], rows[1], rows[2]), SIMD3(rows[3], rows[4], rows[5]),
                          SIMD3(rows[6], rows[7], rows[8])])
}

/// Wrap a finite hue in degrees to [0, 360).
private func wrapDegrees<S: GradingScalar>(_ h: S) -> S {
    let wrapped = h - S(360) * S.roundDown(h / S(360))
    // Rounding can land a value just below a multiple of 360 on 360 itself.
    return S.below(wrapped, S(360), { wrapped }, { wrapped - S(360) })
}

/// Hexcone hue in degrees, [0, 360), of RGB with `maximum` its largest channel and `chroma` its range.
/// The first maximal channel in R, G, B order picks the sector. Zero chroma gives hue 0.
private func hexconeHue<S: GradingScalar>(_ rgb: (S, S, S), maximum: S, chroma: S) -> S {
    let (r, g, b) = rgb
    let sector = S.below(r, maximum, {
        S.below(g, maximum, { (r - g) / chroma + S(4) }, { (b - r) / chroma + S(2) })
    }, { (g - b) / chroma })
    return S.below(S(0), chroma, { wrapDegrees(S(60) * sector) }, { S(0) })
}

/// RGB from hexcone hue in degrees (any finite value), chroma and largest channel.
private func hexconeRGB<S: GradingScalar>(hue: S, chroma: S, maximum: S) -> (S, S, S) {
    let h = hue / S(60)
    func channel(_ n: Double) -> S {
        let x = S(n) + h
        let k = x - S(6) * S.roundDown(x / S(6))
        let weight = S.clamp(S.minimum(k, S(4) - k), S(0), S(1))
        return maximum - chroma * weight
    }
    return (channel(5), channel(3), channel(1))
}

/// Chroma divided by a non-negative denominator, limited to `GradingSpace.saturationLimit`. Zero chroma
/// gives zero; positive chroma over a zero denominator gives the limit.
private func saturation<S: GradingScalar>(chroma: S, denominator: S) -> S {
    S.below(S(0), chroma, { S.minimum(chroma / denominator, S(GradingSpace.saturationLimit)) }, { S(0) })
}

/// The linear RGB primaries an OKLab conversion starts from.
public enum OKLabPrimaries: Hashable, Sendable {
    /// Linear sRGB / Rec.709 with a D65 white, as Ottosson defines OKLab's RGB entry point.
    case rec709
    /// Linear Rec.2020 with a D65 white, converted to linear Rec.709 first.
    case rec2020
}

/// A color space for grading, qualifiers and keying, reached from linear or normalized RGB.
public enum GradingSpace: Hashable, Sendable {
    /// OKLab (L, a, b) from linear RGB in the given primaries.
    case oklab(OKLabPrimaries)
    /// OKLCh (L, C, h) from linear RGB in the given primaries, with h in degrees.
    case oklch(OKLabPrimaries)
    /// Extended-range hexcone HSL (H in degrees, S, L).
    case hsl
    /// Extended-range hexcone HSV (H in degrees, S, V).
    case hsv

    /// The largest HSL or HSV saturation, 2^40. Saturation that would exceed it is limited to it.
    public static let saturationLimit = 1_099_511_627_776.0

    /// OKLCh reports chroma 0 and hue 0 when chroma is at most this fraction of |L|. It covers the residual
    /// chroma of neutrals that the publication's ten-decimal coefficients leave (3.73e-8 · L in `Double`).
    public static let oklchNeutralChroma = 1e-6
}

/// Converts between RGB and a `GradingSpace`, forward (RGB to the space) or inverse.
///
/// OKLab follows Björn Ottosson, "A perceptual color space for image processing" (bottosson.github.io,
/// 2020): linear sRGB to LMS, a cube root, and LMS′ to Lab, with the publication's combined RGB matrix and
/// M2. The inverse matrices are the exact `Double` inverses of those two. The cube root is odd,
/// `sign(x)·|x|^(1/3)`, so negative LMS gives finite results. OKLCh is the publication's polar form,
/// C = √(a² + b²), h = atan2(b, a) in degrees wrapped to [0, 360).
///
/// HSL and HSV are the hexcone models (A. R. Smith, "Color Gamut Transform Pairs", SIGGRAPH 1978; G. H.
/// Joblove and D. Greenberg, "Color Spaces for Computer Graphics", SIGGRAPH 1978) extended past [0, 1]:
/// V = max, L = (max + min) / 2, C = max − min, HSV S = C / |V| and HSL S = C / |1 − |2L − 1||, each limited to
/// `GradingSpace.saturationLimit`. Inside [0, 1] they are the standard definitions.
public struct GradingSpaceConversion: Hashable, Sendable {
    public let space: GradingSpace
    public let inverse: Bool
    public let behavior: VideoBehaviorVersion

    public let math: VideoMath

    public init(_ space: GradingSpace, inverse: Bool = false, behavior: VideoBehaviorVersion = .v1) {
        self.init(space, inverse: inverse, math: behavior.math)
    }

    init(_ space: GradingSpace, inverse: Bool, math: VideoMath) {
        self.math = math
        self.space = space
        self.inverse = inverse
        self.behavior = math.base
    }

    /// Evaluate finite `Double` values.
    public func evaluate(_ value: SIMD3<Double>) -> SIMD3<Double> {
        let (x, y, z) = steps.reduce((value.x, value.y, value.z)) { Self.apply($1, $0) }
        return SIMD3(x, y, z)
    }

    /// Evaluate the same equations on finite `Float` values.
    public func evaluateFloat(_ value: SIMD3<Float>) -> SIMD3<Float> {
        let (x, y, z) = steps.reduce((value.x, value.y, value.z)) { Self.apply($1, $0) }
        return SIMD3(x, y, z)
    }

    /// MSL statements that replace `value` (an lvalue `float3` expression) by its conversion.
    package func metalStatements(_ value: String) -> String {
        metalSteps(steps, value)
    }

    private var steps: [GradingStep] {
        switch (behavior, space) {
        case (.v1, .oklab(let primaries)):
            let m = OKLabMatrices.v1(primaries)
            return inverse ? [.matrix(m.labToLMS), .cube, .matrix(m.lmsToRGB)]
                : [.matrix(m.rgbToLMS), .cubeRoot, .matrix(m.lmsToLab)]
        case (.v1, .oklch(let primaries)):
            let m = OKLabMatrices.v1(primaries)
            return inverse ? [.lchToLab, .matrix(m.labToLMS), .cube, .matrix(m.lmsToRGB)]
                : [.matrix(m.rgbToLMS), .cubeRoot, .matrix(m.lmsToLab), .labToLCh]
        case (.v1, .hsv):
            return [inverse ? .hsvToRGB : .rgbToHSV]
        case (.v1, .hsl):
            return [inverse ? .hslToRGB(math) : .rgbToHSL(math)]
        }
    }

    fileprivate static func apply<S: GradingScalar>(_ step: GradingStep, _ v: (S, S, S)) -> (S, S, S) {
        switch step {
        case .matrix(let m): multiply(m, v)
        case .cubeRoot: (cubeRoot(v.0), cubeRoot(v.1), cubeRoot(v.2))
        case .cube: (v.0 * v.0 * v.0, v.1 * v.1 * v.1, v.2 * v.2 * v.2)
        case .labToLCh: labToLCh(v)
        case .lchToLab: lchToLab(v)
        case .rgbToHSV: rgbToHSV(v)
        case .hsvToRGB: hsvToRGB(v)
        case .rgbToHSL(let version): rgbToHSL(v, version)
        case .hslToRGB(let version): hslToRGB(v, version)
        }
    }

    private static func cubeRoot<S: GradingScalar>(_ x: S) -> S { S.signed(S.power(S.magnitude(x), S(1.0 / 3)), x) }

    private static func labToLCh<S: GradingScalar>(_ lab: (S, S, S)) -> (S, S, S) {
        let (l, a, b) = lab
        let chroma = S.squareRoot(a * a + b * b)
        let degrees = S.arcTangent(b, a) * S(180 / Double.pi)
        let positive = S.below(degrees, S(0), { degrees + S(360) }, { degrees })
        let hue = S.below(positive, S(360), { positive }, { S(0) })
        let neutral = S(GradingSpace.oklchNeutralChroma) * S.magnitude(l)
        return (l, S.below(neutral, chroma, { chroma }, { S(0) }), S.below(neutral, chroma, { hue }, { S(0) }))
    }
    private static func lchToLab<S: GradingScalar>(_ lch: (S, S, S)) -> (S, S, S) {
        let radians = lch.2 * S(Double.pi / 180)
        return (lch.0, lch.1 * S.cosine(radians), lch.1 * S.sine(radians))
    }

    private static func rgbToHSV<S: GradingScalar>(_ rgb: (S, S, S)) -> (S, S, S) {
        let high = S.maximum(S.maximum(rgb.0, rgb.1), rgb.2)
        let chroma = high - S.minimum(S.minimum(rgb.0, rgb.1), rgb.2)
        return (hexconeHue(rgb, maximum: high, chroma: chroma),
                saturation(chroma: chroma, denominator: S.magnitude(high)), high)
    }

    private static func hsvToRGB<S: GradingScalar>(_ hsv: (S, S, S)) -> (S, S, S) {
        hexconeRGB(hue: hsv.0, chroma: hsv.1 * S.magnitude(hsv.2), maximum: hsv.2)
    }

    private static func hslDenominator<S: GradingScalar>(_ lightness: S, _ version: VideoMath) -> S {
        switch version.revision {
        case .v1:
            S.magnitude(S(1) - S.magnitude(S(2) * lightness - S(1)))
        case .v2:
            // Expand the inner absolute value first so a small 2L never gets subtracted from one.
            S(2) * S.magnitude(S.below(lightness, S(0.5), { lightness }, { S(1) - lightness }))
        }
    }

    private static func rgbToHSL<S: GradingScalar>(_ rgb: (S, S, S), _ version: VideoMath) -> (S, S, S) {
        let high = S.maximum(S.maximum(rgb.0, rgb.1), rgb.2)
        let low = S.minimum(S.minimum(rgb.0, rgb.1), rgb.2)
        let chroma = high - low
        let lightness = (high + low) / S(2)
        return (hexconeHue(rgb, maximum: high, chroma: chroma),
                saturation(chroma: chroma, denominator: hslDenominator(lightness, version)), lightness)
    }

    private static func hslToRGB<S: GradingScalar>(_ hsl: (S, S, S), _ version: VideoMath) -> (S, S, S) {
        let chroma = hsl.1 * hslDenominator(hsl.2, version)
        return hexconeRGB(hue: hsl.0, chroma: chroma, maximum: hsl.2 + chroma / S(2))
    }
}

/// OKLab's matrices for one RGB entry point, row-major.
private struct OKLabMatrices {
    let rgbToLMS, lmsToLab, labToLMS, lmsToRGB: [Double]

    // Ottosson, "A perceptual color space for image processing", "Converting from linear sRGB to Oklab":
    // the combined linear sRGB → LMS matrix of `linear_srgb_to_oklab`.
    private static let rec709ToLMS = matrix(rows: [
        0.4122214708, 0.5363325363, 0.0514459929,
        0.2119034982, 0.6806995451, 0.1073969566,
        0.0883024619, 0.2817188376, 0.6299787005,
    ])

    // Ottosson, "Converting from XYZ to Oklab": M2, LMS′ → Lab.
    private static let lmsToLab = matrix(rows: [
        0.2104542553, 0.7936177850, -0.0040720468,
        1.9779984951, -2.4285922050, 0.4505937099,
        0.0259040371, 0.7827717662, -0.8086757660,
    ])

    /// Linear Rec.2020 → linear Rec.709 through the engine's D65 RGB encodings and their D50 matrices.
    /// Primaries: ITU-R BT.709-6 Part 2 item 1.3 and ITU-R BT.2020-2 Table 3, both with D65 white.
    private static let rec2020ToRec709: simd_double3x3 = {
        do {
            let tone = try GrayEncoding(white: .d65, transfer: .gamma(1), reference: .scene)
            let rec709 = try RGBEncoding(red: Chromaticity(0.64, 0.33), green: Chromaticity(0.30, 0.60),
                                         blue: Chromaticity(0.15, 0.06), tone: tone)
            let rec2020 = try RGBEncoding(red: Chromaticity(0.708, 0.292), green: Chromaticity(0.170, 0.797),
                                          blue: Chromaticity(0.131, 0.046), tone: tone)
            return rec709.fromD50 * rec2020.toD50
        } catch { preconditionFailure("The Rec.709 and Rec.2020 encodings are valid.") }
    }()

    private static let rec709 = make(rec709ToLMS)
    private static let rec2020 = make(rec709ToLMS * rec2020ToRec709)

    static func v1(_ primaries: OKLabPrimaries) -> Self {
        switch primaries {
        case .rec709: rec709
        case .rec2020: rec2020
        }
    }

    private static func make(_ toLMS: simd_double3x3) -> Self {
        Self(rgbToLMS: rowMajor(toLMS), lmsToLab: rowMajor(lmsToLab),
             labToLMS: rowMajor(lmsToLab.inverse), lmsToRGB: rowMajor(toLMS.inverse))
    }
}

/// Lift, gamma, gain and offset on a normalized signal where 0 is black and 1 is reference white, such as
/// a log encoding or display-referred code values. Per channel c with the master value m:
/// lift `L = lift_c + m`, gain `G = gain_c · m`, gamma `Γ = gamma_c · m`, offset `O = offset_c + m`, and
/// `y = sign(t)·|t|^(1/Γ) + O` with `t = G·(x + L·(1 − x))`. Lift moves black and keeps 1 fixed, gain scales
/// about 0, gamma above 1 raises values between 0 and 1, and offset adds after the curve. The odd power keeps
/// negative input finite. `Mode.luminancePreserving` turns the per-channel values into color wheels that keep
/// the master grade's luma. Identity parameters return finite input exactly in `Double`, `Float` and Metal.
public struct LiftGammaGain: Hashable, Sendable {
    /// How the per-channel values reach the output.
    public enum Mode: Hashable, Sendable {
        /// Each channel takes its own combined values.
        case perChannel
        /// Color wheels on the signal's own code values. With F the per-channel grade, M the grade with the
        /// master values alone, and ŵ = w / Σw the normalized weights, every channel of F moves by the same
        /// amount d = ŵ·(M − F), so the output keeps F's channel differences and has luma ŵ·output = ŵ·M.
        /// Inside d each channel of M and F is limited to ±¼ of the precision's largest finite value, so d is
        /// finite, and nothing divides by luma, so negative and zero luma stay finite. Weights must be finite
        /// and nonnegative with a positive sum; the default is ITU-R BT.709-6 Part 1 item 3.2.
        case luminancePreserving(weights: SIMD3<Double> = ZoneMasks.rec709Luminance)
    }

    public let lift, gamma, gain, offset: SIMD3<Double>
    public let masterLift, masterGamma, masterGain, masterOffset: Double
    public let mode: Mode
    public let behavior: VideoBehaviorVersion
    /// The values the equations read, in `coefficients` order.
    private let parameters: [Double]

    public static let identity = Self(validLift: .zero, gamma: .one, gain: .one, offset: .zero, masterLift: 0,
                                      masterGamma: 1, masterGain: 1, masterOffset: 0, mode: .perChannel,
                                      behavior: .v1)

    /// Every parameter must be finite, and every combined gamma positive with a finite reciprocal in
    /// `Double` and `Float`. The luminance-preserving mode also needs the master values alone to meet those
    /// conditions, and valid weights.
    public init(
        lift: SIMD3<Double> = .zero, gamma: SIMD3<Double> = .one, gain: SIMD3<Double> = .one,
        offset: SIMD3<Double> = .zero, masterLift: Double = 0, masterGamma: Double = 1, masterGain: Double = 1,
        masterOffset: Double = 0, mode: Mode = .perChannel, behavior: VideoBehaviorVersion = .v1
    ) throws {
        self.init(validLift: lift, gamma: gamma, gain: gain, offset: offset, masterLift: masterLift,
                  masterGamma: masterGamma, masterGain: masterGain, masterOffset: masterOffset, mode: mode,
                  behavior: behavior)
        try validate()
    }

    private init(validLift lift: SIMD3<Double>, gamma: SIMD3<Double>, gain: SIMD3<Double>, offset: SIMD3<Double>,
                 masterLift: Double, masterGamma: Double, masterGain: Double, masterOffset: Double, mode: Mode,
                 behavior: VideoBehaviorVersion) {
        self.lift = lift
        self.gamma = gamma
        self.gain = gain
        self.offset = offset
        self.masterLift = masterLift
        self.masterGamma = masterGamma
        self.masterGain = masterGain
        self.masterOffset = masterOffset
        self.mode = mode
        self.behavior = behavior
        let combinedLift = lift + masterLift, combinedGain = gain * masterGain
        let combinedGamma = gamma * masterGamma, combinedOffset = offset + masterOffset
        var parameters = [Double]()
        for values in [combinedLift, combinedGain, 1 / combinedGamma, combinedOffset] {
            parameters += [values.x, values.y, values.z]
        }
        if case .luminancePreserving(let weights) = mode {
            let normalized = weights / weights.sum()
            parameters += [masterLift, masterGain, 1 / masterGamma, masterOffset,
                           normalized.x, normalized.y, normalized.z]
        }
        self.parameters = parameters
    }

    private var combinedLift: SIMD3<Double> { lift + masterLift }
    private var combinedGamma: SIMD3<Double> { gamma * masterGamma }
    private var combinedGain: SIMD3<Double> { gain * masterGain }
    private var combinedOffset: SIMD3<Double> { offset + masterOffset }

    /// The luma weights of `encoding`: the luminance row of its normalized primary matrix, RGB to XYZ in its
    /// own white, as SMPTE RP 177 derives it from the primaries and white chromaticities.
    public static func luminanceWeights(_ encoding: RGBEncoding) -> SIMD3<Double> {
        let primaries = simd_double3x3(columns: (encoding.red.xyz(), encoding.green.xyz(), encoding.blue.xyz()))
        // Each primary column has Y = 1, so the luminance row is the white's scale per primary.
        return primaries.inverse * encoding.tone.white.xyz()
    }

    /// Evaluate finite `Double` RGB.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let (x, y, z) = evaluateRGB((rgb.x, rgb.y, rgb.z))
        return SIMD3(x, y, z)
    }

    /// Evaluate the same equations on finite `Float` RGB.
    public func evaluateFloat(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let (x, y, z) = evaluateRGB((rgb.x, rgb.y, rgb.z))
        return SIMD3(x, y, z)
    }

    /// MSL statements that replace `rgb` (an lvalue `float3` expression) by the graded value, with the
    /// parameter values written into the source.
    package func metalStatements(_ rgb: String) -> String {
        metalSource(rgb: rgb, header: "", value: { ShaderScalar(parameters[$0]) })
    }

    private func evaluateRGB<S: GradingScalar>(_ rgb: (S, S, S)) -> (S, S, S) {
        switch behavior {
        case .v1:
            let p = { (index: Int) in S(parameters[index]) }
            let full = Self.curves(Self.stretch(rgb, p, Layout.perChannel), p, Layout.perChannel)
            guard isWheels else { return full }
            let master = Self.curves(Self.stretch(rgb, p, Layout.master), p, Layout.master)
            return Self.shift(full, by: Self.correction(full: full, master: master, p))
        }
    }

    private var isWheels: Bool {
        if case .luminancePreserving = mode { return true }
        return false
    }

    /// `coefficients` indices: lift, gain, reciprocal gamma and offset for each channel.
    private enum Layout {
        /// The combined values, three per quantity in R, G, B order.
        static let perChannel = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]
        /// The master values alone, shared by the three channels.
        static let master = [[12, 12, 12], [13, 13, 13], [14, 14, 14], [15, 15, 15]]
        /// The normalized luma weights.
        static let weights = [16, 17, 18]
    }

    /// t = G·(x + L·(1 − x)) per channel.
    private static func stretch<S: GradingScalar>(_ x: (S, S, S), _ p: (Int) -> S, _ layout: [[Int]]) -> (S, S, S) {
        func lane(_ x: S, _ c: Int) -> S { p(layout[1][c]) * (x + p(layout[0][c]) * (S(1) - x)) }
        return (lane(x.0, 0), lane(x.1, 1), lane(x.2, 2))
    }

    /// y = sign(t)·|t|^(1/Γ) + O per channel.
    private static func curves<S: GradingScalar>(_ t: (S, S, S), _ p: (Int) -> S, _ layout: [[Int]]) -> (S, S, S) {
        func lane(_ t: S, _ c: Int) -> S { S.signed(unitPower(S.magnitude(t), p(layout[2][c])), t) + p(layout[3][c]) }
        return (lane(t.0, 0), lane(t.1, 1), lane(t.2, 2))
    }

    /// `x^e` for non-negative `x`, and `x` itself when `e` is 1, so identity gamma is exact on every backend.
    private static func unitPower<S: GradingScalar>(_ x: S, _ e: S) -> S {
        S.below(e, S(1), { S.power(x, e) }, { S.below(S(1), e, { S.power(x, e) }, { x }) })
    }

    /// d = ŵ·(M − F), with each channel limited to ±¼ of the precision's largest finite value.
    private static func correction<S: GradingScalar>(full: (S, S, S), master: (S, S, S), _ p: (Int) -> S) -> S {
        let limit = S.correctionLimit
        func difference(_ m: S, _ f: S) -> S { S.clamp(m, S(0) - limit, limit) - S.clamp(f, S(0) - limit, limit) }
        let w = Layout.weights.map(p)
        return w[0] * difference(master.0, full.0) + w[1] * difference(master.1, full.1)
            + w[2] * difference(master.2, full.2)
    }

    private static func shift<S: GradingScalar>(_ rgb: (S, S, S), by d: S) -> (S, S, S) {
        (rgb.0 + d, rgb.1 + d, rgb.2 + d)
    }

    /// The statements for `rgb`, with `value(i)` the expression for parameter `i` after `header`.
    private func metalSource(rgb: String, header: String, value: (Int) -> ShaderScalar) -> String {
        typealias S = ShaderScalar
        func vector(_ v: (S, S, S)) -> String { "float3(\(v.0.source), \(v.1.source), \(v.2.source))" }
        func lanes(_ name: String) -> (S, S, S) { (S("\(name).x"), S("\(name).y"), S("\(name).z")) }
        var source = "{ \(header)float3 lggX = \(rgb);\n"
            + "  float3 lggT = \(vector(Self.stretch(lanes("lggX"), value, Layout.perChannel)));\n"
            + "  float3 lggF = \(vector(Self.curves(lanes("lggT"), value, Layout.perChannel)));\n"
        if isWheels {
            let correction = Self.correction(full: lanes("lggF"), master: lanes("lggM"), value)
            source += "  float3 lggU = \(vector(Self.stretch(lanes("lggX"), value, Layout.master)));\n"
                + "  float3 lggM = \(vector(Self.curves(lanes("lggU"), value, Layout.master)));\n"
                + "  float lggD = \(correction.source);\n"
                + "  lggF = \(vector(Self.shift(lanes("lggF"), by: S("lggD"))));\n"
        }
        return source + "  \(rgb) = lggF; }\n"
    }
}

extension LiftGammaGain: AnalyticStage {
    package func validate() throws {
        for lane in 0..<3 {
            let values = [combinedLift[lane], combinedGamma[lane], combinedGain[lane], combinedOffset[lane]]
            guard values.allSatisfy({ $0.isFinite && Float($0).isFinite }) else {
                throw ColorError("Lift, gamma, gain and offset need finite values in Double and Float.")
            }
            let g = combinedGamma[lane]
            guard g > 0, Float(g) > 0, (1 / g).isFinite, Float(1 / g).isFinite, Float(1 / g) > 0 else {
                throw ColorError("Gamma must be positive with a finite reciprocal in Double and Float.")
            }
        }
        guard case .luminancePreserving(let weights) = mode else { return }
        guard (0..<3).allSatisfy({ weights[$0].isFinite && weights[$0] >= 0 }), weights.sum() > 0,
              weights.sum().isFinite else {
            throw ColorError("Color wheels need finite, nonnegative luma weights with a positive sum.")
        }
        let master = [masterLift, masterGamma, masterGain, masterOffset]
        guard master.allSatisfy({ $0.isFinite && Float($0).isFinite }) else {
            throw ColorError("Color wheels need finite master values in Double and Float.")
        }
        let g = masterGamma
        guard g > 0, Float(g) > 0, (1 / g).isFinite, Float(1 / g).isFinite, Float(1 / g) > 0 else {
            throw ColorError("Color wheels need a positive master gamma with a finite reciprocal in Double and Float.")
        }
    }

    /// Reads lift, gain, reciprocal gamma and offset per channel (twelve floats), then for color wheels the
    /// master lift, gain, reciprocal gamma and offset and the three normalized weights, from `curves`. The mode
    /// selects the statements, so parameter edits keep the source.
    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        let source = metalSource(rgb: "v.xyz", header: "device const float* lggP = curves + \(base);\n  ",
                                 value: { ShaderScalar("lggP[\($0)]") })
        return (source, parameters.map(Float.init))
    }
}

/// Smooth shadow, midtone, highlight and specular weights of straight, relative scene-linear RGB.
///
/// The measure is exposure in stops from mid gray, `z = log2(max(Y / midGray, 2^-32))`, with luminance
/// `Y = w · RGB` for the luminance weights `w`. Each of the three transitions rises from 0 at its lower bound
/// to 1 at its upper bound along the smoothstep `s = 3t² − 2t³`, `t = clamp((z − lower)/(upper − lower), 0, 1)`.
/// With s1, s2 and s3 the transitions in order, the weights are (1 − s1, s1 − s2, s2 − s3, s3): each in
/// [0, 1], summing to 1. Luminance at or below `midGray · 2^-32`, including negative luminance, is all shadow.
public struct ZoneMasks: Hashable, Sendable {
    /// ITU-R BT.709-6 Part 1 item 3.2 luminance weights.
    public static let rec709Luminance = SIMD3(0.2126, 0.7152, 0.0722)
    /// ITU-R BT.2020-2 Table 4 luminance weights.
    public static let rec2020Luminance = SIMD3(0.2627, 0.6780, 0.0593)

    public let luminanceWeights: SIMD3<Double>
    public let midGray: Double
    /// Transitions in stops from mid gray.
    public let shadowsToMidtones, midtonesToHighlights, highlightsToSpecular: ClosedRange<Double>
    public let behavior: VideoBehaviorVersion

    /// Rec.709 luminance, mid gray 0.18, and transitions over −4…−1, +1…+3 and +3.5…+5 stops.
    public static let standard = standard()

    public static func standard(luminanceWeights: SIMD3<Double> = rec709Luminance,
                                behavior: VideoBehaviorVersion = .v1) -> Self {
        switch behavior {
        case .v1:
            Self(validWeights: luminanceWeights, midGray: 0.18, shadowsToMidtones: -4 ... -1,
                 midtonesToHighlights: 1...3, highlightsToSpecular: 3.5...5, behavior: behavior)
        }
    }

    /// Weights must be finite with a positive sum, mid gray finite and positive, and each transition finite,
    /// non-empty and at or above the previous one's upper bound.
    public init(luminanceWeights: SIMD3<Double> = rec709Luminance, midGray: Double = 0.18,
                shadowsToMidtones: ClosedRange<Double>, midtonesToHighlights: ClosedRange<Double>,
                highlightsToSpecular: ClosedRange<Double>, behavior: VideoBehaviorVersion = .v1) throws {
        let transitions = [shadowsToMidtones, midtonesToHighlights, highlightsToSpecular]
        guard (0..<3).allSatisfy({ luminanceWeights[$0].isFinite }), luminanceWeights.sum() > 0,
              midGray.isFinite, midGray > 0, Float(midGray) > 0, Float(midGray).isFinite else {
            throw ColorError("Zone masks need finite luminance weights with a positive sum and a positive mid gray.")
        }
        guard transitions.allSatisfy({ $0.lowerBound.isFinite && $0.upperBound.isFinite
                && Float($0.lowerBound) < Float($0.upperBound) }),
              shadowsToMidtones.upperBound <= midtonesToHighlights.lowerBound,
              midtonesToHighlights.upperBound <= highlightsToSpecular.lowerBound else {
            throw ColorError("Zone transitions must be finite, non-empty and in increasing order.")
        }
        self.init(validWeights: luminanceWeights, midGray: midGray, shadowsToMidtones: shadowsToMidtones,
                  midtonesToHighlights: midtonesToHighlights, highlightsToSpecular: highlightsToSpecular,
                  behavior: behavior)
    }

    private init(validWeights: SIMD3<Double>, midGray: Double, shadowsToMidtones: ClosedRange<Double>,
                 midtonesToHighlights: ClosedRange<Double>, highlightsToSpecular: ClosedRange<Double>,
                 behavior: VideoBehaviorVersion) {
        luminanceWeights = validWeights
        self.midGray = midGray
        self.shadowsToMidtones = shadowsToMidtones
        self.midtonesToHighlights = midtonesToHighlights
        self.highlightsToSpecular = highlightsToSpecular
        self.behavior = behavior
    }

    /// The exposure floor, 2^-32 of mid gray.
    public static let exposureFloor = 0x1p-32

    /// (shadows, midtones, highlights, specular) for finite `Double` RGB.
    public func weights(_ rgb: SIMD3<Double>) -> SIMD4<Double> {
        let w = combine(transitions(exposure((rgb.x, rgb.y, rgb.z))))
        return SIMD4(w.0, w.1, w.2, w.3)
    }

    /// The same equations on finite `Float` RGB.
    public func weightsFloat(_ rgb: SIMD3<Float>) -> SIMD4<Float> {
        let w = combine(transitions(exposure((rgb.x, rgb.y, rgb.z))))
        return SIMD4(w.0, w.1, w.2, w.3)
    }

    /// Stops from mid gray for finite `Double` RGB, before the transitions.
    public func exposure(_ rgb: SIMD3<Double>) -> Double { exposure((rgb.x, rgb.y, rgb.z)) }

    /// MSL statements that read `rgb` (a `float3` expression) and assign the weights to `weights`
    /// (an lvalue `float4` expression).
    package func metalStatements(rgb: String, weights: String) -> String {
        let c = (ShaderScalar("gsRGB.x"), ShaderScalar("gsRGB.y"), ShaderScalar("gsRGB.z"))
        let s = transitions(ShaderScalar("gsZ"))
        let w = combine((ShaderScalar("gsS.x"), ShaderScalar("gsS.y"), ShaderScalar("gsS.z")))
        return "{ float3 gsRGB = \(rgb); float gsZ = \(exposure(c).source); "
            + "float3 gsS = float3(\(s.0.source), \(s.1.source), \(s.2.source)); "
            + "\(weights) = float4(\(w.0.source), \(w.1.source), \(w.2.source), \(w.3.source)); }\n"
    }

    private func exposure<S: GradingScalar>(_ rgb: (S, S, S)) -> S {
        switch behavior {
        case .v1:
            let w = luminanceWeights
            let y = S(w.x) * rgb.0 + S(w.y) * rgb.1 + S(w.z) * rgb.2
            return S.logTwo(S.maximum(y / S(midGray), S(Self.exposureFloor)))
        }
    }

    private func transitions<S: GradingScalar>(_ z: S) -> (S, S, S) {
        func step(_ range: ClosedRange<Double>) -> S {
            let t = S.clamp((z - S(range.lowerBound)) / S(range.upperBound - range.lowerBound), S(0), S(1))
            return t * t * (S(3) - S(2) * t)
        }
        return (step(shadowsToMidtones), step(midtonesToHighlights), step(highlightsToSpecular))
    }

    private func combine<S: GradingScalar>(_ s: (S, S, S)) -> (S, S, S, S) {
        (S(1) - s.0, s.0 - s.1, s.1 - s.2, s.2)
    }
}
