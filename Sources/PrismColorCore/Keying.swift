import Foundation
import simd

/// The key axis both keying stages measure along, built from a key color in the operation's encoding.
///
/// With the key k and its chroma k_c = k − mean(k)·(1, 1, 1), the key axis is the unit vector u = k_c / |k_c| and
/// the cross axis the unit vector w = n × u with n = (1, 1, 1)/√3; u and w span the plane perpendicular to the
/// neutral axis. A color c has the key coordinate a = c·u and the cross coordinate b = c·w. Because u and w sum
/// to zero, both are evaluated from the channel differences d₁ = R − G and d₂ = G − B as
/// v·c = v₀·d₁ + (v₀ + v₁)·d₂, so a neutral gives exactly a = b = 0 at any level. Each difference is first limited
/// to ±`differenceLimit`, which keeps every product finite in `Float`.
struct KeyAxis: Hashable, Sendable {
    /// The key axis u in difference form (u₀, u₀ + u₁).
    let axis: SIMD2<Double>
    /// The cross axis w in difference form (w₀, w₀ + w₁).
    let cross: SIMD2<Double>
    /// The unit key axis u.
    let unit: SIMD3<Double>
    /// |k_c|, the key's own key coordinate.
    let chroma: Double

    /// The largest key component magnitude.
    static let maximumComponent = 1e6
    /// The smallest key chroma |k_c|.
    static let minimumChroma = 1e-3
    /// The bound on each channel difference.
    static let differenceLimit = 1e30

    init(key: SIMD3<Double>, stage: String) throws {
        guard (0..<3).allSatisfy({ key[$0].isFinite && abs(key[$0]) <= Self.maximumComponent }) else {
            throw ColorError("A \(stage) key color needs finite components of magnitude at most 1e6.")
        }
        let chromaVector = key - SIMD3(repeating: (key.x + key.y + key.z) / 3)
        let chroma = simd_length(chromaVector)
        guard chroma >= Self.minimumChroma else {
            throw ColorError("A \(stage) key color needs a chroma length |k − mean(k)| of at least 0.001.")
        }
        let u = chromaVector / chroma
        let w = simd_cross(SIMD3(repeating: 1 / 3.0.squareRoot()), u)
        axis = SIMD2(u.x, u.x + u.y)
        cross = SIMD2(w.x, w.x + w.y)
        unit = u
        self.chroma = chroma
    }

    /// The limited channel differences (d₁, d₂).
    static func differences<S: GradingScalar>(_ rgb: (S, S, S), bind: (String, S) -> S, prefix: String) -> (S, S) {
        let limit = S(differenceLimit)
        return (bind("\(prefix)D1", S.clamp(rgb.0 - rgb.1, S(0) - limit, limit)),
                bind("\(prefix)D2", S.clamp(rgb.1 - rgb.2, S(0) - limit, limit)))
    }
}

/// A color-difference keyer around a key color, producing a matte in lane 3 and passing RGB through.
///
/// The key color is RGB in the operation's encoding and may be any color with a chroma length |k − mean(k)| of at
/// least 0.001: a green or blue screen, or any other saturated color. With the key and cross coordinates a and b of
/// `KeyAxis`, the key strength is
///
///     S = (a − |b|/√3) / |k_c|
///
/// which is 1 at the key color (up to rounding), exactly 0 at every neutral, positive for colors within 60° of the
/// key's hue in the plane perpendicular to the neutral axis, and negative beyond. For a green key with equal red
/// and blue, such as (0, 1, 0) or (0.2, 0.8, 0.2), it is S = (G − max(R, B)) / (k_G − k_R): the classic
/// green-minus-maximum color difference divided by the key's own, whose zero at 60° falls on yellow and cyan.
/// Any other key direction gets the same rule rotated to its hue.
///
/// The raw matte is r = 1 − S (0 at the key, 1 at neutrals). With clip black c_b < clip white c_w, the matte is
/// exactly 0 for r ≤ c_b, exactly 1 for r ≥ c_w and otherwise the edge function of
/// t = clamp((r − c_b)·(c_w − c_b)⁻¹, 0, 1): t for `.linear`, 3t² − 2t³ for `.smooth`. It is then raised to 1/γ
/// for m strictly between 0 and 1, so 0 and 1 stay exact and γ > 1 lifts the partial edge toward the foreground. Matte 1 is foreground (opaque) and 0 is the key color.
///
/// S is piecewise linear and scales with RGB, so it runs on code values or linear light alike; the defaults (clip black 0.3,
/// clip white 0.9, smooth edge, gamma 1) are tuned for code values, where a screen lit to 70% of the key reads
/// r = 0.3 and still keys fully. RGB passes through unchanged; spill is the separate `SpillSuppression` stage.
/// Finite input never gives NaN.
public struct ChromaKey: Hashable, Sendable {
    /// The shape of the soft edge between clip black and clip white.
    public enum Edge: Hashable, Sendable {
        /// The matte rises linearly with t.
        case linear
        /// The matte follows 3t² − 2t³.
        case smooth
    }

    /// The key color, RGB in the operation's encoding.
    public let key: SIMD3<Double>
    /// The raw matte at and below which the matte is 0.
    public let clipBlack: Double
    /// The raw matte at and above which the matte is 1.
    public let clipWhite: Double
    public let edge: Edge
    public let gamma: Double
    public let behavior: VideoBehaviorVersion

    /// The values the equations read, in `curves` order (`Slot`).
    private let coefficients: [Double]

    /// The number of floats the keyer's Metal statements read from `curves`.
    public static let coefficientCount = 9

    /// The key needs finite components of magnitude at most 1e6 and a chroma length |k − mean(k)| of at least
    /// 0.001. Clip black and clip white must be finite in `Float` with clip black below clip white and a finite
    /// `Float` reciprocal of their difference; gamma must be positive with a positive, finite `Float` reciprocal.
    public init(key: SIMD3<Double>, clipBlack: Double = 0.3, clipWhite: Double = 0.9, edge: Edge = .smooth,
                gamma: Double = 1, behavior: VideoBehaviorVersion = .v1) throws {
        let axis = try KeyAxis(key: key, stage: "chroma key")
        let range = clipWhite - clipBlack
        guard [clipBlack, clipWhite].allSatisfy({ $0.isFinite && Float($0).isFinite }), range > 0, Float(range) > 0,
              (1 / range).isFinite, Float(1 / range).isFinite else {
            throw ColorError("Chroma key clip black and clip white need finite Float values with clip black below clip white.")
        }
        guard gamma.isFinite, gamma > 0, Float(gamma) > 0, (1 / gamma).isFinite, Float(1 / gamma).isFinite,
              Float(1 / gamma) > 0 else {
            throw ColorError("Chroma key gamma must be positive with a finite reciprocal in Double and Float.")
        }
        self.key = key
        self.clipBlack = clipBlack
        self.clipWhite = clipWhite
        self.edge = edge
        self.gamma = gamma
        self.behavior = behavior

        switch behavior {
        case .v1, .v2:
            let scale = 1 / axis.chroma, crossScale = 1 / (3.0.squareRoot() * axis.chroma)
            coefficients = [axis.axis.x * scale, axis.axis.y * scale, axis.cross.x * crossScale,
                            axis.cross.y * crossScale, clipBlack, clipWhite, 1 / range, edge == .smooth ? 1 : 0,
                            1 / gamma]
        }
    }

    /// The key strength S of finite `Double` RGB.
    public func keyStrength(_ rgb: SIMD3<Double>) -> Double {
        strength((rgb.x, rgb.y, rgb.z), { coefficients[$0.rawValue] }, bind: { _, value in value })
    }

    /// The matte of finite `Double` RGB.
    public func keyMatte(_ rgb: SIMD3<Double>) -> Double {
        matteValue((rgb.x, rgb.y, rgb.z), { coefficients[$0.rawValue] }, bind: { _, value in value })
    }

    /// The same equations on finite `Float` RGB.
    public func keyMatteFloat(_ rgb: SIMD3<Float>) -> Float {
        matteValue((rgb.x, rgb.y, rgb.z), { Float(coefficients[$0.rawValue]) }, bind: { _, value in value })
    }

    private enum Slot: Int {
        case axis1, axis2, cross1, cross2, clipBlack, clipWhite, inverseRange, smooth, reciprocalGamma
    }

    private func strength<S: GradingScalar>(_ rgb: (S, S, S), _ p: (Slot) -> S, bind: (String, S) -> S) -> S {
        switch behavior {
        case .v1, .v2:
            let (d1, d2) = KeyAxis.differences(rgb, bind: bind, prefix: "ck")
            let a = p(.axis1) * d1 + p(.axis2) * d2
            let b = p(.cross1) * d1 + p(.cross2) * d2
            return bind("ckStrength", a - S.magnitude(b))
        }
    }

    private func matteValue<S: GradingScalar>(_ rgb: (S, S, S), _ p: (Slot) -> S, bind: (String, S) -> S) -> S {
        switch behavior {
        case .v1, .v2:
            let zero = S(0), one = S(1)
            let raw = bind("ckRaw", one - strength(rgb, p, bind: bind))
            let t = bind("ckT", S.clamp((raw - p(.clipBlack)) * p(.inverseRange), zero, one))
            let shaped = S.below(p(.smooth), S(0.5), { t }, { t * t * (S(3) - S(2) * t) })
            let ramp = bind("ckRamp", S.below(p(.clipBlack), raw, {
                S.below(raw, p(.clipWhite), { shaped }, { one })
            }, { zero }))
            let exponent = p(.reciprocalGamma)
            return S.below(zero, ramp, {
                S.below(ramp, one, {
                    S.below(exponent, one, { S.power(ramp, exponent) }, {
                        S.below(one, exponent, { S.power(ramp, exponent) }, { ramp })
                    })
                }, { ramp })
            }, { ramp })
        }
    }
}

extension ChromaKey: MatteStage {
    package func validate() throws {
        _ = try ChromaKey(key: key, clipBlack: clipBlack, clipWhite: clipWhite, edge: edge, gamma: gamma,
                          behavior: behavior)
    }

    package func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> { rgb }

    package func matte(_ rgb: SIMD3<Double>) -> Double? { keyMatte(rgb) }

    /// Reads `coefficientCount` values at `base` and writes the matte to `v.w`; `v.xyz` is untouched. Every
    /// parameter, the edge shape included, is a value, so the source is the same for every keyer.
    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try validate()
        guard base >= 0, base <= 16_777_216 - Self.coefficientCount else {
            throw ColorError("Stage data exceeds the coefficient buffer.")
        }
        typealias S = ShaderScalar
        var source = "{ device const float* ckP = curves + \(base);\n"
        let value = matteValue((S("v.x"), S("v.y"), S("v.z")), { S("ckP[\($0.rawValue)]") }, bind: { name, value in
            source += "  float \(name) = \(value.source);\n"
            return S(name)
        })
        source += "  v.w = \(value.source); }\n"
        return (source, coefficients.map(Float.init))
    }
}

/// Spill suppression: limits the key color's component relative to the other two and restores luminance.
///
/// With the key and cross coordinates a and b of `KeyAxis` (unit axes, so in the samples' own units) and the limit
/// mix λ ∈ [0, 1], the spill excess is
///
///     e = a − λ·|b|/√3
///
/// λ = 0 limits the key direction to the average of the others (for green, G to (R + B)/2) and λ = 1 to their
/// maximum (G to max(R, B)), which leaves the hues 60° from the key, yellow and cyan for green, untouched. A color
/// with e ≤ 0 is returned exactly unchanged. Otherwise, with strength σ ∈ [0, 1], luminance restore ρ ∈ [0, 1] and
/// the luminance weights normalized to sum to 1 as ŵ, the result is
///
///     c′ = c − σ·e·(u − ρ·(ŵ·u)·(1, 1, 1))
///
/// limited to the precision's finite range. Removing σ·e along the key axis u lowers e by σ·e and keeps b and the
/// channel mean; adding ρ·σ·e·(ŵ·u) to every channel restores the fraction ρ of the weighted luminance ŵ·c the
/// removal took, without changing chroma. With σ = ρ = 1, a key-tinted neutral returns to an exact neutral of the
/// same luminance.
///
/// The excess is piecewise linear and scales with RGB. The stage is intended for linear light, where the weights are the encoding's luminance
/// row and the restored quantity is luminance; on code values it restores the weighted luma Y′ instead. Each
/// channel difference is limited to ±1e30, so suppression is partial for differences beyond that. Finite input
/// never gives NaN.
public struct SpillSuppression: Hashable, Sendable {
    /// The key color, RGB in the operation's encoding.
    public let key: SIMD3<Double>
    /// The limit mix λ: 0 limits to the average of the other directions, 1 to their maximum.
    public let limit: Double
    /// The fraction σ of the excess removed.
    public let strength: Double
    /// The luminance weights, as given.
    public let luminanceWeights: SIMD3<Double>
    /// The fraction ρ of the removed luminance restored.
    public let luminanceRestore: Double
    public let behavior: VideoBehaviorVersion

    /// The values the equations read, in `curves` order (`Slot`).
    private let coefficients: [Double]

    /// The number of floats the stage's Metal statements read from `curves`.
    public static let coefficientCount = 7

    /// The key follows `ChromaKey`'s rule. `limit`, `strength` and `luminanceRestore` must lie in [0, 1]; the
    /// luminance weights must be finite and nonnegative with a sum that is positive and normal in `Float`.
    public init(key: SIMD3<Double>, luminanceWeights: SIMD3<Double>, limit: Double = 1, strength: Double = 1,
                luminanceRestore: Double = 1, behavior: VideoBehaviorVersion = .v1) throws {
        let axis = try KeyAxis(key: key, stage: "spill suppression")
        guard [limit, strength, luminanceRestore].allSatisfy({ (0...1).contains($0) }) else {
            throw ColorError("Spill suppression limit, strength and luminance restore must lie in [0, 1].")
        }
        let sum = luminanceWeights.x + luminanceWeights.y + luminanceWeights.z
        guard (0..<3).allSatisfy({ luminanceWeights[$0].isFinite && luminanceWeights[$0] >= 0 }), sum.isFinite,
              Float(sum).isNormal else {
            throw ColorError("Spill suppression luminance weights must be finite and nonnegative with a positive sum.")
        }
        self.key = key
        self.limit = limit
        self.strength = strength
        self.luminanceWeights = luminanceWeights
        self.luminanceRestore = luminanceRestore
        self.behavior = behavior

        switch behavior {
        case .v1, .v2:
            let crossScale = limit / 3.0.squareRoot()
            let weighted = simd_dot(luminanceWeights / sum, axis.unit)
            let direction = strength * (axis.unit - SIMD3(repeating: luminanceRestore * weighted))
            coefficients = [axis.axis.x, axis.axis.y, axis.cross.x * crossScale, axis.cross.y * crossScale,
                            direction.x, direction.y, direction.z]
        }
    }

    /// The spill excess e of finite `Double` RGB.
    public func excess(_ rgb: SIMD3<Double>) -> Double {
        excessValue((rgb.x, rgb.y, rgb.z), { coefficients[$0.rawValue] }, bind: { _, value in value })
    }

    /// Evaluate finite `Double` RGB.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let c = suppress((rgb.x, rgb.y, rgb.z), { coefficients[$0.rawValue] }, bind: { _, value in value },
                         limit: Double.greatestFiniteMagnitude)
        return SIMD3(c.0, c.1, c.2)
    }

    /// The same equations on finite `Float` RGB.
    public func evaluateFloat(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let c = suppress((rgb.x, rgb.y, rgb.z), { Float(coefficients[$0.rawValue]) }, bind: { _, value in value },
                         limit: Float.greatestFiniteMagnitude)
        return SIMD3(c.0, c.1, c.2)
    }

    private enum Slot: Int {
        case axis1, axis2, cross1, cross2, directionR, directionG, directionB
    }

    private func excessValue<S: GradingScalar>(_ rgb: (S, S, S), _ p: (Slot) -> S, bind: (String, S) -> S) -> S {
        switch behavior {
        case .v1, .v2:
            let (d1, d2) = KeyAxis.differences(rgb, bind: bind, prefix: "ss")
            let a = p(.axis1) * d1 + p(.axis2) * d2
            let b = p(.cross1) * d1 + p(.cross2) * d2
            return bind("ssExcess", a - S.magnitude(b))
        }
    }

    private func suppress<S: GradingScalar>(
        _ rgb: (S, S, S), _ p: (Slot) -> S, bind: (String, S) -> S, limit: S
    ) -> (S, S, S) {
        switch behavior {
        case .v1, .v2:
            let e = excessValue(rgb, p, bind: bind)
            func channel(_ x: S, _ slot: Slot) -> S {
                S.below(S(0), e, { S.clamp(x - e * p(slot), S(0) - limit, limit) }, { x })
            }
            return (channel(rgb.0, .directionR), channel(rgb.1, .directionG), channel(rgb.2, .directionB))
        }
    }
}

extension SpillSuppression: AnalyticStage {
    package func validate() throws {
        _ = try SpillSuppression(key: key, luminanceWeights: luminanceWeights, limit: limit, strength: strength,
                                 luminanceRestore: luminanceRestore, behavior: behavior)
    }

    /// Reads `coefficientCount` values at `base`. Every parameter is a value, so the source is the same for every
    /// spill suppression stage.
    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try validate()
        guard base >= 0, base <= 16_777_216 - Self.coefficientCount else {
            throw ColorError("Stage data exceeds the coefficient buffer.")
        }
        typealias S = ShaderScalar
        var source = "{ device const float* ssP = curves + \(base);\n"
        let c = suppress((S("v.x"), S("v.y"), S("v.z")), { S("ssP[\($0.rawValue)]") }, bind: { name, value in
            source += "  float \(name) = \(value.source);\n"
            return S(name)
        }, limit: S(Double(Float.greatestFiniteMagnitude)))
        source += "  v.xyz = float3(\(c.0.source), \(c.1.source), \(c.2.source)); }\n"
        return (source, coefficients.map(Float.init))
    }
}
