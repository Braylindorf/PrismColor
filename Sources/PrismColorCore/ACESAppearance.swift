// Derived from the Academy Color Encoding System (ACES) 2.0 transforms in `aces-aswf/aces-core` and
// `aces-aswf/aces-output`, rewritten in Swift and Metal for PrismColor. See NOTICE.
// Copyright Contributors to the ACES Project.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// The ACES 2.0 JMh appearance model and tone scale.
//
// The Academy's ACES 2.0 Output Transform documentation (docs.acescentral.com, Output Transforms) names the
// model, a simplified Hellwig 2022 appearance model, and tabulates the tone scale, but states their equations
// only in prose. For everything it leaves out, the Academy's Apache-2.0 CTL in `aces-aswf/aces-core` at
// `ACES2.referenceCommit` is the defining document of `VideoBehaviorVersion.v1`. The equations below are
// derived from it in this engine's own structure; a comment of the form
// "ACES 2.0 CTL, aces-core 069b0bc, lib/<file>, <function>" marks each value that only the CTL states.

/// ACES 2.0 constants shared by the appearance model, tone scale and Output Transform.
public enum ACES2 {
    /// The `aces-aswf/aces-core` commit whose CTL defines ACES 2.0 where its documentation is silent. It
    /// defines `VideoBehaviorVersion.v1` for every ACES 2.0 operation; a later Academy release is a new
    /// behavior version.
    public static let referenceCommit = "069b0bc3e1f6c62820f19fdae2fecec3f4fc0f80"
}

/// A parameter of an ACES 2.0 appearance model or tone scale.
public enum ACESParameter: String, Hashable, Sendable {
    case chromaticity, referenceLuminance, adaptingLuminance, backgroundLuminance
    case surroundExponent, chromaticInduction, peakLuminance
}

/// An ACES 2.0 parameter that cannot run.
public enum ACESParameterError: Error, Hashable, Sendable {
    /// The value is NaN or infinite.
    case nonFinite(ACESParameter, value: Double)
    /// The value lies outside the range the model accepts.
    case outOfRange(ACESParameter, value: Double, range: ClosedRange<Double>)
    /// The primaries and white give no invertible RGB → XYZ matrix.
    case singularPrimaries
    /// The white has a non-positive response in the model's cone space, so the model cannot adapt to it.
    case unadaptableWhite
}

// MARK: - Model inputs

/// The linear RGB space an `ACESAppearanceModel` reads and writes: the CIE 1931 chromaticities of its
/// primaries and of its white, which the model treats as fully adapted (achromatic).
///
/// ACES 2.0 as defined by `ACES2.referenceCommit`.
public struct ACESPrimaries: Hashable, Sendable {
    public let red, green, blue, white: Chromaticity

    /// The white's y lies in (0, 1].
    public static let whiteYRange = Double.leastNormalMagnitude...1

    /// Throws when a coordinate is not finite, the white's y is outside `whiteYRange`, or the primaries are
    /// singular.
    public init(red: Chromaticity, green: Chromaticity, blue: Chromaticity, white: Chromaticity)
        throws(ACESParameterError)
    {
        for c in [red, green, blue, white] {
            for v in [c.x, c.y] where !v.isFinite { throw .nonFinite(.chromaticity, value: v) }
        }
        guard Self.whiteYRange.contains(white.y) else {
            throw .outOfRange(.chromaticity, value: white.y, range: Self.whiteYRange)
        }
        guard Self.matrix(red, green, blue, white) != nil else { throw .singularPrimaries }
        self.init(validated: red, green, blue, white)
    }

    private init(validated red: Chromaticity, _ green: Chromaticity, _ blue: Chromaticity, _ white: Chromaticity) {
        self.red = red
        self.green = green
        self.blue = blue
        self.white = white
    }

    /// ACES2065-1 (AP0) with the ACES white: SMPTE ST 2065-1:2021, the Output Transform's input space.
    public static let ap0 = Self(
        validated: Chromaticity(0.73470, 0.26530), Chromaticity(0.00000, 1.00000), Chromaticity(0.00010, -0.07700),
        .acesWhite)
    /// AP1 with the ACES white: the Academy ACEScg specification, and the Output Transform's reach primaries.
    public static let ap1 = Self(
        validated: Chromaticity(0.713, 0.293), Chromaticity(0.165, 0.830), Chromaticity(0.128, 0.044), .acesWhite)

    /// Linear RGB (white = 1) → CIE XYZ (white Y = 1).
    public var rgbToXYZ: simd_double3x3 {
        // Construction validated the matrix, and the static presets are fixed nonsingular constants.
        Self.matrix(red, green, blue, white) ?? simd_double3x3(1)
    }

    /// The RGB → XYZ matrix whose columns are the primaries scaled so that RGB (1, 1, 1) is the white at Y = 1.
    static func matrix(_ r: Chromaticity, _ g: Chromaticity, _ b: Chromaticity, _ w: Chromaticity) -> simd_double3x3? {
        guard r.y != 0, g.y != 0, b.y != 0 else { return nil }
        let primaries = simd_double3x3(columns: (r.xyz(), g.xyz(), b.xyz()))
        let determinant = primaries.determinant
        guard determinant.isFinite, abs(determinant) > 1e-12 else { return nil }
        let scale = primaries.inverse * w.xyz()
        let matrix = primaries * simd_double3x3(diagonal: scale)
        let check = matrix.determinant
        guard check.isFinite, abs(check) > 1e-12 else { return nil }
        return matrix
    }
}

/// The surround of an ACES 2.0 viewing condition: CAM16's exponent `c` and chromatic induction factor `N_c`.
/// The model adapts fully to its white, so CAM16's degree-of-adaptation factor `F` plays no part.
///
/// ACES 2.0 as defined by `ACES2.referenceCommit`.
public struct ACESSurround: Hashable, Sendable {
    /// CAM16 `c`, which sets the lightness exponent.
    public let exponent: Double
    /// CAM16 `N_c`, which scales colorfulness.
    public let chromaticInduction: Double

    /// CAM16 accepts surrounds between its dark and average conditions (CIE 159:2004, surround parameters:
    /// dark c = 0.525, N_c = 0.8; average c = 0.69, N_c = 1.0).
    public static let exponentRange = 0.525...0.69
    public static let chromaticInductionRange = 0.8...1.0

    public init(exponent: Double, chromaticInduction: Double) throws(ACESParameterError) {
        guard exponent.isFinite else { throw .nonFinite(.surroundExponent, value: exponent) }
        guard chromaticInduction.isFinite else { throw .nonFinite(.chromaticInduction, value: chromaticInduction) }
        guard Self.exponentRange.contains(exponent) else {
            throw .outOfRange(.surroundExponent, value: exponent, range: Self.exponentRange)
        }
        guard Self.chromaticInductionRange.contains(chromaticInduction) else {
            throw .outOfRange(.chromaticInduction, value: chromaticInduction, range: Self.chromaticInductionRange)
        }
        self.init(validatedExponent: exponent, chromaticInduction: chromaticInduction)
    }

    private init(validatedExponent: Double, chromaticInduction: Double) {
        exponent = validatedExponent
        self.chromaticInduction = chromaticInduction
    }

    /// Dim surround, c = 0.59 and N_c = 0.9: ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl,
    /// the CAM parameter `surround`.
    public static let dim = Self(validatedExponent: 0.59, chromaticInduction: 0.9)
}

/// The viewing condition an `ACESAppearanceModel` describes. Luminances are in cd/m².
///
/// ACES 2.0 as defined by `ACES2.referenceCommit`.
public struct ACESViewingConditions: Hashable, Sendable {
    /// The luminance of the model's white, RGB (1, 1, 1).
    public let referenceLuminance: Double
    /// CAM16 `L_A`, the luminance of the adapting field.
    public let adaptingLuminance: Double
    /// CAM16 `Y_b` in the units of `referenceLuminance`: the background luminance factor is their ratio.
    public let backgroundLuminance: Double
    public let surround: ACESSurround

    /// Reference and adapting luminance lie in (0, 10000] cd/m², the PQ range. Background luminance lies in
    /// [0, `referenceLuminance`].
    public static let luminanceRange = Double.leastNormalMagnitude...10_000

    public init(
        referenceLuminance: Double, adaptingLuminance: Double, backgroundLuminance: Double, surround: ACESSurround
    ) throws(ACESParameterError) {
        for (parameter, value) in [
            (ACESParameter.referenceLuminance, referenceLuminance), (.adaptingLuminance, adaptingLuminance),
            (.backgroundLuminance, backgroundLuminance),
        ] where !value.isFinite {
            throw .nonFinite(parameter, value: value)
        }
        guard Self.luminanceRange.contains(referenceLuminance) else {
            throw .outOfRange(.referenceLuminance, value: referenceLuminance, range: Self.luminanceRange)
        }
        guard Self.luminanceRange.contains(adaptingLuminance) else {
            throw .outOfRange(.adaptingLuminance, value: adaptingLuminance, range: Self.luminanceRange)
        }
        guard (0...referenceLuminance).contains(backgroundLuminance) else {
            throw .outOfRange(.backgroundLuminance, value: backgroundLuminance, range: 0...referenceLuminance)
        }
        self.init(validated: referenceLuminance, adaptingLuminance, backgroundLuminance, surround)
    }

    private init(validated reference: Double, _ adapting: Double, _ background: Double, _ surround: ACESSurround) {
        referenceLuminance = reference
        adaptingLuminance = adapting
        backgroundLuminance = background
        self.surround = surround
    }

    /// The Output Transform's viewing condition: white 100 cd/m², `L_A` = 100 cd/m², `Y_b` = 20 and a dim
    /// surround. ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, the CAM parameters
    /// `ref_luminance`, `L_A`, `Y_b` and `surround`.
    public static let outputTransform = Self(validated: 100, 100, 20, .dim)
}

// MARK: - Appearance model

/// The ACES 2.0 JMh appearance model: the simplified Hellwig 2022 model that the Output Transform renders in.
///
/// `jmh(fromRGB:)` takes linear RGB in `primaries`, scaled so that (1, 1, 1) is the white at
/// `viewing.referenceLuminance`, and returns J (lightness, 100 at the white), M (colorfulness) and h (hue
/// in degrees, in [0, 360]). `rgb(fromJMh:)` is its inverse. The Output Transform reads AP0 (`.ap0`, the
/// default) and also evaluates the model in AP1 and in the display's limiting primaries.
///
/// ACES 2.0 as defined by `ACES2.referenceCommit` (`VideoBehaviorVersion.v1`).
public struct ACESAppearanceModel: Hashable, Sendable {
    public let primaries: ACESPrimaries
    public let viewing: ACESViewingConditions
    public let behavior: VideoBehaviorVersion
    /// CAM16 `F_L`, the luminance-level adaptation factor for `viewing.adaptingLuminance`.
    public let luminanceAdaptation: Double
    /// The lightness exponent `c · z`, with `z = 1.48 + √(Y_b / referenceLuminance)`.
    public let lightnessExponent: Double
    /// Linear RGB → adapted cone responses, with `F_L` and full adaptation to the white folded in.
    public let rgbToCone: simd_double3x3
    /// Compressed cone responses → (A, a, b), with A normalized to 1 at the white and a, b scaled to M.
    public let coneToAab: simd_double3x3
    let kernel: ACESAppearanceKernel<Double>

    /// Inputs and outputs beyond ±`magnitudeLimit` (relative RGB, J or M) are clamped to it, so finite input
    /// never overflows; no realistic value reaches it.
    public static let magnitudeLimit = 1e30

    /// The model for AP0 in the Output Transform's viewing condition.
    public static let outputTransformInput = Self(validated: .ap0, .outputTransform, .v1)

    public init(
        primaries: ACESPrimaries = .ap0, viewing: ACESViewingConditions = .outputTransform,
        behavior: VideoBehaviorVersion = .v1
    ) throws(ACESParameterError) {
        guard Self.whiteConeResponse(primaries).min() > 0 else { throw .unadaptableWhite }
        self.init(validated: primaries, viewing, behavior)
    }

    private init(
        validated primaries: ACESPrimaries, _ viewing: ACESViewingConditions, _ behavior: VideoBehaviorVersion
    ) {
        self.primaries = primaries
        self.viewing = viewing
        self.behavior = behavior
        switch behavior {
        case .v1, .v2:
            let fl = Self.adaptationFactor(adaptingLuminance: viewing.adaptingLuminance)
            luminanceAdaptation = fl
            lightnessExponent =
                viewing.surround.exponent
                * (1.48 + (viewing.backgroundLuminance / viewing.referenceLuminance).squareRoot())
            let white = Self.whiteConeResponse(primaries)
            rgbToCone = simd_double3x3(diagonal: SIMD3(repeating: fl) / white) * Self.cam16 * primaries.rgbToXYZ
            let whiteResponse = ACESAppearanceKernel<Double>.compress(fl)
            // Hellwig and Fairchild 2022 opponent weights without CAM16's achromatic offset; ACES 2.0 CTL,
            // aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, init_JMhParams (`base_cone_response_to_Aab`,
            // the scale `cam_nl_scale` = 400 and 43 · N_c), with A divided by the white's A.
            let colorfulness = 400 * 43 * viewing.surround.chromaticInduction
            coneToAab = simd_double3x3(rows: [
                SIMD3(2, 1, 1.0 / 20) / ((2 + 1 + 1.0 / 20) * whiteResponse),
                SIMD3(1, -12.0 / 11, 1.0 / 11) * colorfulness,
                SIMD3(1.0 / 9, 1.0 / 9, -2.0 / 9) * colorfulness,
            ])
            kernel = ACESAppearanceKernel(
                rgbToCone: ACESMatrix(rgbToCone), coneToRGB: ACESMatrix(rgbToCone.inverse),
                coneToAab: ACESMatrix(coneToAab), aabToCone: ACESMatrix(coneToAab.inverse),
                exponent: lightnessExponent, inverseExponent: 1 / lightnessExponent,
                whiteResponse: whiteResponse, luminanceScale: fl / viewing.referenceLuminance,
                limit: Self.magnitudeLimit)
        }
    }

    /// Linear RGB in `primaries` (white = 1) → (J, M, h). Input whose achromatic response A is zero or
    /// negative (black and everything darker) returns (0, 0, 0). Finite input gives finite output.
    public func jmh(fromRGB rgb: SIMD3<Double>) -> SIMD3<Double> {
        let v = kernel.jmh(fromRGB: (rgb.x, rgb.y, rgb.z))
        return SIMD3(v.0, v.1, v.2)
    }

    /// (J, M, h) → linear RGB in `primaries`, the inverse of `jmh(fromRGB:)` wherever A > 0. Negative J
    /// mirrors positive J; h is in degrees and any finite value is accepted. Each compressed cone response
    /// saturates at 0.99 of its range, which bounds the output. Finite input gives finite output.
    public func rgb(fromJMh jmh: SIMD3<Double>) -> SIMD3<Double> {
        let v = kernel.rgb(fromJMh: (jmh.x, jmh.y, jmh.z))
        return SIMD3(v.0, v.1, v.2)
    }

    /// The J of an achromatic color with luminance `luminance` in cd/m²; odd in its argument.
    public func lightness(luminance: Double) -> Double { kernel.lightness(luminance: luminance) }

    /// The luminance in cd/m² of an achromatic color with lightness J, the inverse of
    /// `lightness(luminance:)`; odd in its argument and saturating with the cone response.
    public func luminance(lightness: Double) -> Double { kernel.luminance(lightness: lightness) }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.primaries == rhs.primaries && lhs.viewing == rhs.viewing && lhs.behavior == rhs.behavior
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(primaries)
        hasher.combine(viewing)
        hasher.combine(behavior)
    }

    /// CIE XYZ → the model's sharpened cone space: the matrix whose primaries are the chromaticities ACES 2.0
    /// CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, init_JMhParams (`CAM16_PRI`) gives,
    /// red (0.8336, 0.1735), green (2.3854, −1.4659), blue (0.087, −0.125), white (0.333, 0.333).
    static let cam16: simd_double3x3 = {
        let toXYZ = ACESPrimaries.matrix(
            Chromaticity(0.8336, 0.1735), Chromaticity(2.3854, -1.4659), Chromaticity(0.087, -0.125),
            Chromaticity(0.333, 0.333))
        return (toXYZ ?? simd_double3x3(1)).inverse
    }()

    static func whiteConeResponse(_ primaries: ACESPrimaries) -> SIMD3<Double> {
        cam16 * (primaries.rgbToXYZ * SIMD3(repeating: 1))
    }

    /// CAM16 `F_L` (Li et al. 2017, after CIECAM02): k = 1 / (5 L_A + 1),
    /// F_L = 0.2 k⁴ (5 L_A) + 0.1 (1 − k⁴)² ∛(5 L_A).
    static func adaptationFactor(adaptingLuminance la: Double) -> Double {
        let k = 1 / (5 * la + 1)
        let k4 = k * k * k * k
        return 0.2 * k4 * (5 * la) + 0.1 * (1 - k4) * (1 - k4) * cbrt(5 * la)
    }
}

// MARK: - Tone scale

/// The ACES 2.0 tone scale for one display peak: a Michaelis–Menten curve followed by a flare term, with
/// every control value derived from the peak.
///
/// `luminance(scene:)` takes relative scene luminance (linear ACES, 0.18 at mid gray; in the Output
/// Transform the achromatic luminance of the input divided by its 100 cd/m² reference) and returns display
/// luminance in cd/m². `scene(luminance:)` is its inverse.
///
/// ACES 2.0 as defined by `ACES2.referenceCommit` (`VideoBehaviorVersion.v1`).
public struct ACESToneScale: Hashable, Sendable {
    /// Display peak in cd/m².
    public let peakLuminance: Double
    public let behavior: VideoBehaviorVersion
    /// The scene value the curve maps to `peakLuminance` ("hits the roof").
    public let roofHit: Double
    /// The mid-gray target as relative display luminance (cd/m² / 100), from which the Output Transform takes
    /// the gamut mapper's mid lightness.
    public let grayTarget: Double
    /// Curve parameters: `f(x) = scale · (x / (x + shift))^contrast`, then `f² / (f + flare)`.
    public let scale: Double
    public let shift: Double
    /// The roof term `u_2`, which places the roof at `roofHit`.
    public let roofPower: Double
    /// `log10(peakLuminance / 100)`, which the chroma and gamut compression scale with.
    public let logPeak: Double
    /// The Output Transform clamps AP1 scene values to [0, `forwardLimit`] before the model.
    public let forwardLimit: Double
    /// `scene(luminance:)` clamps its input to [0, `inverseLimit`] cd/m².
    public let inverseLimit: Double
    let kernel: ACESToneKernel<Double>

    /// The relative display value 1 is 100 cd/m². ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.Tonescale.ctl,
    /// init_TSParams (`n_r`), like each constant below unless stated.
    public static let normalizedWhite = 100.0
    /// The curve's exponent (`g`).
    public static let contrast = 1.15
    /// The flare (toe) term (`t_1`).
    public static let flare = 0.04
    /// Scene mid gray (`c`).
    public static let sceneGray = 0.18
    /// Display luminance of mid gray at 100 cd/m² peak, in cd/m² (`c_d`).
    public static let displayGray = 10.013
    /// Mid-gray gain per doubling of the peak (`w_g`).
    public static let grayGain = 0.14
    /// The roof-hit scene value at 100 and at 10000 cd/m² (`r_hit_min`, `r_hit_max`).
    public static let roofHitRange = 128.0...896.0

    /// Peaks from the CTL's smallest preset, 48 cd/m² cinema, to the PQ limit, 10000 cd/m², at which the
    /// curve's roof constants are anchored. Below about 46.4 cd/m² the roof-hit value is no longer positive.
    public static let peakRange = 48.0...10_000

    public init(peakLuminance: Double, behavior: VideoBehaviorVersion = .v1) throws(ACESParameterError) {
        guard peakLuminance.isFinite else { throw .nonFinite(.peakLuminance, value: peakLuminance) }
        guard Self.peakRange.contains(peakLuminance) else {
            throw .outOfRange(.peakLuminance, value: peakLuminance, range: Self.peakRange)
        }
        self.peakLuminance = peakLuminance
        self.behavior = behavior
        switch behavior {
        case .v1, .v2:
            let n = peakLuminance, white = Self.normalizedWhite, g = Self.contrast, t1 = Self.flare
            // ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.Tonescale.ctl, init_TSParams: the roof-hit value
            // moves from 128 to 896 linearly in log peak between 100 and 10000 cd/m².
            let roofs = Self.roofHitRange
            let roof = roofs.lowerBound + (roofs.upperBound - roofs.lowerBound) * (log(n / white) / log(10_000.0 / 100))
            // The peak without the flare term, and the gray target with mid gray raised by `grayGain` per stop
            // of peak above 100 cd/m², also without the flare term.
            let peak = Self.removeFlare(n / white)
            let gray = Self.displayGray / white * (1 + log2(n / 100) * Self.grayGain)
            let grayBeforeFlare = Self.removeFlare(gray)
            // A first curve with unit shift that reaches `peak` at the roof; then the shift that places scene
            // gray at the gray target on it, and the scale that keeps the roof with that shift.
            let firstScale = peak / pow(roof / peak / (roof / peak + 1), g)
            let grayRatio = pow(grayBeforeFlare / firstScale, 1 / g)
            let grayInput = -peak * grayRatio / (grayRatio - 1)
            let shiftRatio = Self.sceneGray / grayInput
            let u2 = pow(roof / peak / (roof / peak + shiftRatio), g)
            roofHit = roof
            grayTarget = gray
            shift = shiftRatio * peak
            roofPower = u2
            scale = peak / u2
            logPeak = log10(n / white)
            forwardLimit = 8 * roof
            inverseLimit = n / u2
            kernel = ACESToneKernel(
                scale: scale, shift: shift, contrast: g, flare: t1, scaleRoot: pow(scale, 1 / g),
                inverseContrast: 1 / g, relativeLimit: inverseLimit / white)
        }
    }

    /// The pre-flare value whose flare-adjusted value `v² / (v + flare)` is `y`, for y ≥ 0.
    static func removeFlare(_ y: Double) -> Double { 0.5 * (y + (y * (y + 4 * flare)).squareRoot()) }

    /// Relative scene luminance → display luminance in cd/m². Zero and negative input give 0; the output
    /// rises monotonically toward an asymptote above `peakLuminance`. Finite input gives finite output.
    public func luminance(scene x: Double) -> Double { kernel.forward(x) * Self.normalizedWhite }

    /// Display luminance in cd/m² → relative scene luminance, the inverse of `luminance(scene:)`. Input is
    /// clamped to [0, `inverseLimit`], so negative input gives 0 and the output is finite for finite input.
    public func scene(luminance y: Double) -> Double { kernel.inverse(y / Self.normalizedWhite) }

    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.peakLuminance == rhs.peakLuminance && lhs.behavior == rhs.behavior
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(peakLuminance)
        hasher.combine(behavior)
    }
}

// MARK: - Scalar kernels

/// Scalar operations beyond `CurveScalar` that the ACES 2.0 kernels need, so `Double`, `Float` and MSL share
/// one source.
protocol ACESScalar: CurveScalar {
    static func squareRoot(_ x: Self) -> Self
    static func minimum(_ x: Self, _ y: Self) -> Self
    static func arcTangent(_ y: Self, _ x: Self) -> Self
    static func cosine(_ x: Self) -> Self
    static func sine(_ x: Self) -> Self
}

extension Double: ACESScalar {
    static func squareRoot(_ x: Self) -> Self { x.squareRoot() }
    static func minimum(_ x: Self, _ y: Self) -> Self { min(x, y) }
    static func arcTangent(_ y: Self, _ x: Self) -> Self { atan2(y, x) }
    static func cosine(_ x: Self) -> Self { cos(x) }
    static func sine(_ x: Self) -> Self { sin(x) }
}

extension Float: ACESScalar {
    static func squareRoot(_ x: Self) -> Self { x.squareRoot() }
    static func minimum(_ x: Self, _ y: Self) -> Self { min(x, y) }
    static func arcTangent(_ y: Self, _ x: Self) -> Self { atan2(y, x) }
    static func cosine(_ x: Self) -> Self { cos(x) }
    static func sine(_ x: Self) -> Self { sin(x) }
}

extension ShaderScalar: ACESScalar {
    static func squareRoot(_ x: Self) -> Self { Self("sqrt(\(x.source))") }
    static func minimum(_ x: Self, _ y: Self) -> Self { Self("min(\(x.source), \(y.source))") }
    static func arcTangent(_ y: Self, _ x: Self) -> Self { Self("precise::atan2(\(y.source), \(x.source))") }
    static func cosine(_ x: Self) -> Self { Self("cos(\(x.source))") }
    static func sine(_ x: Self) -> Self { Self("sin(\(x.source))") }
}

/// A 3×3 matrix of scalars in row-major order, applied to column vectors.
struct ACESMatrix<S: ACESScalar> {
    let entries: [S]

    init(entries: [S]) {
        precondition(entries.count == 9)
        self.entries = entries
    }

    init(_ m: simd_double3x3) where S == Double {
        entries = (0..<3).flatMap { r in (0..<3).map { c in m[c][r] } }
    }

    func apply(_ v: (S, S, S)) -> (S, S, S) {
        let e = entries
        return (
            e[0] * v.0 + e[1] * v.1 + e[2] * v.2,
            e[3] * v.0 + e[4] * v.1 + e[5] * v.2,
            e[6] * v.0 + e[7] * v.1 + e[8] * v.2
        )
    }
}

/// The per-sample JMh math, generic so the Float and Metal ports instantiate the same equations.
struct ACESAppearanceKernel<S: ACESScalar> {
    let rgbToCone, coneToRGB, coneToAab, aabToCone: ACESMatrix<S>
    /// `c · z` and its reciprocal.
    let exponent, inverseExponent: S
    /// The compressed response of the white's cones, `compress(F_L)`.
    let whiteResponse: S
    /// `F_L / referenceLuminance`: cd/m² → the cone response scale.
    let luminanceScale: S
    let limit: S

    init(
        rgbToCone: ACESMatrix<S>, coneToRGB: ACESMatrix<S>, coneToAab: ACESMatrix<S>, aabToCone: ACESMatrix<S>,
        exponent: S, inverseExponent: S, whiteResponse: S, luminanceScale: S, limit: S
    ) {
        self.rgbToCone = rgbToCone
        self.coneToRGB = coneToRGB
        self.coneToAab = coneToAab
        self.aabToCone = aabToCone
        self.exponent = exponent
        self.inverseExponent = inverseExponent
        self.whiteResponse = whiteResponse
        self.luminanceScale = luminanceScale
        self.limit = limit
    }

    /// The Hellwig 2022 post-adaptation compression `x^0.42 / (27.13 + x^0.42)` of a non-negative cone
    /// response. Its exponent 0.42 and offset 0.2713 · 100 are those of ACES 2.0 CTL, aces-core 069b0bc,
    /// lib/Lib.Academy.OutputTransform.ctl, `_post_adaptation_cone_response_compression_fwd` (`cam_nl_offset`).
    static func compress(_ x: S) -> S {
        let p = S.power(x, S(0.42))
        return p / (S(0.2713 * 100) + p)
    }

    /// The inverse of `compress`, with its input limited to [0, 0.99] (ACES 2.0 CTL, aces-core 069b0bc,
    /// lib/Lib.Academy.OutputTransform.ctl, `_post_adaptation_cone_response_compression_inv`).
    static func expand(_ r: S) -> S {
        let limited = S.clamp(r, S(0), S(0.99))
        return S.power(S(0.2713 * 100) * limited / (S(1) - limited), S(1 / 0.42))
    }

    func bounded(_ x: S) -> S { S.clamp(x, S(0) - limit, limit) }

    func jmh(fromRGB rgb: (S, S, S)) -> (S, S, S) {
        let cone = rgbToCone.apply((bounded(rgb.0), bounded(rgb.1), bounded(rgb.2)))
        func signedCompress(_ v: S) -> S { S.signed(Self.compress(S.magnitude(v)), v) }
        let aab = coneToAab.apply((signedCompress(cone.0), signedCompress(cone.1), signedCompress(cone.2)))
        // Black and anything with a non-positive achromatic response has no lightness, colorfulness or hue.
        return (
            S.below(S(0), aab.0, { S(100) * S.power(aab.0, exponent) }, { S(0) }),
            S.below(S(0), aab.0, { S.squareRoot(aab.1 * aab.1 + aab.2 * aab.2) }, { S(0) }),
            S.below(S(0), aab.0, { hue(aab.1, aab.2) }, { S(0) })
        )
    }

    /// Hue in degrees, in [0, 360].
    func hue(_ a: S, _ b: S) -> S {
        let degrees = S.arcTangent(b, a) * S(180 / Double.pi)
        return S.below(degrees, S(0), { degrees + S(360) }, { degrees })
    }

    func rgb(fromJMh jmh: (S, S, S)) -> (S, S, S) {
        let j = bounded(jmh.0), m = bounded(jmh.1)
        let radians = jmh.2 * S(Double.pi / 180)
        let a = S.signed(S.power(S.magnitude(j) / S(100), inverseExponent), j)
        let cone = aabToCone.apply((a, m * S.cosine(radians), m * S.sine(radians)))
        func signedExpand(_ v: S) -> S { S.signed(Self.expand(S.magnitude(v)), v) }
        return coneToRGB.apply((signedExpand(cone.0), signedExpand(cone.1), signedExpand(cone.2)))
    }

    /// Achromatic shortcut: luminance in cd/m² → J, the same value `jmh` gives for a neutral of that luminance.
    func lightness(luminance y: S) -> S {
        let response = Self.compress(S.magnitude(bounded(y)) * luminanceScale)
        return S.signed(S(100) * S.power(response / whiteResponse, exponent), y)
    }

    /// Achromatic shortcut: J → luminance in cd/m².
    func luminance(lightness j: S) -> S {
        let response = S.power(S.magnitude(bounded(j)) / S(100), inverseExponent) * whiteResponse
        return S.signed(Self.expand(response) / luminanceScale, j)
    }
}

/// The per-sample tone scale on relative display values (cd/m² / 100).
struct ACESToneKernel<S: ACESScalar> {
    let scale, shift, contrast, flare: S
    /// `scale^(1 / contrast)` and `1 / contrast`, for the inverse.
    let scaleRoot, inverseContrast: S
    /// The largest relative display value the inverse accepts.
    let relativeLimit: S

    init(scale: S, shift: S, contrast: S, flare: S, scaleRoot: S, inverseContrast: S, relativeLimit: S) {
        self.scale = scale
        self.shift = shift
        self.contrast = contrast
        self.flare = flare
        self.scaleRoot = scaleRoot
        self.inverseContrast = inverseContrast
        self.relativeLimit = relativeLimit
    }

    func forward(_ x: S) -> S {
        let positive = S.maximum(x, S(0))
        let f = scale * S.power(positive / (positive + shift), contrast)
        return f * f / (f + flare)
    }

    func inverse(_ y: S) -> S {
        let z = S.clamp(y, S(0), relativeLimit)
        // Undo the flare term, then solve the Michaelis–Menten curve for x in the form that is 0 at z = 0.
        let f = (z + S.squareRoot(z * (S(4) * flare + z))) / S(2)
        let root = S.power(f, inverseContrast)
        return shift * root / (scaleRoot - root)
    }
}

extension ACESMatrix: Sendable where S: Sendable {}
extension ACESAppearanceKernel: Sendable where S: Sendable {}
extension ACESToneKernel: Sendable where S: Sendable {}

extension ACESMatrix {
    func map<T: ACESScalar>(_ transform: (S) -> T) -> ACESMatrix<T> { ACESMatrix<T>(entries: entries.map(transform)) }
}

extension ACESAppearanceKernel {
    /// The number of scalars in `coefficients`.
    static var coefficientCount: Int { 4 * 9 + 5 }

    /// Every scalar in a fixed order: `rgbToCone`, `coneToRGB`, `coneToAab` and `aabToCone` row-major, then
    /// `exponent`, `inverseExponent`, `whiteResponse`, `luminanceScale` and `limit`. A GPU port uploads these
    /// and rebuilds the kernel from buffer reads with `init(coefficients:)`.
    var coefficients: [S] {
        rgbToCone.entries + coneToRGB.entries + coneToAab.entries + aabToCone.entries
            + [exponent, inverseExponent, whiteResponse, luminanceScale, limit]
    }

    init(coefficients c: [S]) {
        precondition(c.count == Self.coefficientCount)
        func matrix(_ i: Int) -> ACESMatrix<S> { ACESMatrix(entries: Array(c[(9 * i)..<(9 * i + 9)])) }
        self.init(
            rgbToCone: matrix(0), coneToRGB: matrix(1), coneToAab: matrix(2), aabToCone: matrix(3),
            exponent: c[36], inverseExponent: c[37], whiteResponse: c[38], luminanceScale: c[39], limit: c[40])
    }
}

extension ACESToneKernel {
    /// The number of scalars in `coefficients`.
    static var coefficientCount: Int { 7 }

    /// `scale`, `shift`, `contrast`, `flare`, `scaleRoot`, `inverseContrast`, `relativeLimit`.
    var coefficients: [S] { [scale, shift, contrast, flare, scaleRoot, inverseContrast, relativeLimit] }

    init(coefficients c: [S]) {
        precondition(c.count == Self.coefficientCount)
        self.init(
            scale: c[0], shift: c[1], contrast: c[2], flare: c[3], scaleRoot: c[4], inverseContrast: c[5],
            relativeLimit: c[6])
    }
}
