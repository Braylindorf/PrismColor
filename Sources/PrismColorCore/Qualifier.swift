import Foundation

/// A per-pixel matte in [0, 1] from hue, saturation and luma windows in one grading space.
///
/// The space is part of the qualifier's structure. `.oklch` takes linear RGB in the given primaries and reads
/// hue h in degrees, chroma C as saturation and L as luma (`GradingSpaceConversion(.oklch(_:))`); `.hsl` takes
/// code values and reads extended-range hexcone H, S and L (`GradingSpaceConversion(.hsl)`).
///
/// Each enabled axis weighs its coordinate x with a window of center c, width w and softness s ≥ 0. With the
/// distance d = |x − c| (on the hue axis the circular distance min(|h − c|, 360 − |h − c|), so windows wrap
/// across 0°/360°) and the half-width k = w/2, the weight is 1 for d ≤ k, 0 for d ≥ k + s, and otherwise
/// 1 − (3t² − 2t³) with t = (d − k)/s. Softness 0 is a hard edge that keeps d = k inside.
///
/// Hue is undefined at neutrals. The hue weight therefore blends toward `neutralHueWeight` as the saturation
/// coordinate σ (OKLCh C or HSL S) falls below `neutralSaturation` (σₙ > 0): for σ < σₙ the hue weight is
/// n + (3u² − 2u³)·(w_h − n) with u = σ/σₙ, so a neutral (σ = 0, which includes OKLCh colors below
/// `GradingSpace.oklchNeutralChroma`) gets exactly n, and from σₙ on it is the window weight w_h.
///
/// The matte is the product of the enabled axes' weights, clamped to [0, 1] (1 when no axis is enabled), then
/// inverted to 1 − m when `invert` is set, then raised to 1/γ for m strictly between 0 and 1. Gamma above 1
/// widens the partial selection; 0 and 1 stay exact. A qualifier with every axis disabled, no invert and gamma 1
/// returns exactly 1, and finite input never gives NaN: a coordinate that is NaN passes its axis with weight 1.
public struct Qualifier: Hashable, Sendable {
    /// The grading space the windows are measured in.
    public enum Space: Hashable, Sendable {
        /// OKLCh from linear RGB in the given primaries: hue in degrees, chroma C, lightness L.
        case oklch(OKLabPrimaries)
        /// Extended-range hexcone HSL from code values: hue in degrees, saturation S, lightness L.
        case hsl
    }

    /// One axis window, in the axis' own units (degrees for hue).
    public struct Window: Hashable, Sendable {
        /// The window's center. A hue center may be any finite angle and wraps to [0, 360).
        public var center: Double
        /// The full width of the region with weight 1. A hue width of 360 or more covers every hue.
        public var width: Double
        /// The distance past each edge over which the weight falls from 1 to 0; 0 is a hard edge.
        public var softness: Double

        public init(center: Double, width: Double, softness: Double = 0) {
            self.center = center
            self.width = width
            self.softness = softness
        }
    }

    public let space: Space
    /// The hue window, or nil to disable the axis.
    public let hue: Window?
    /// The OKLCh chroma or HSL saturation window, or nil to disable the axis.
    public let saturation: Window?
    /// The OKLCh or HSL lightness window, or nil to disable the axis.
    public let luma: Window?
    /// The saturation coordinate below which the hue weight blends toward `neutralHueWeight`.
    public let neutralSaturation: Double
    /// The hue weight of a neutral, in [0, 1].
    public let neutralHueWeight: Double
    public let invert: Bool
    public let gamma: Double
    public let behavior: VideoBehaviorVersion
    public let math: VideoMath

    /// The values the equations read, in `curves` order (`Slot`).
    private let coefficients: [Double]

    /// The number of floats the qualifier's Metal statements read from `curves`.
    public static let coefficientCount = 13

    /// The default `neutralSaturation` for a space: OKLCh chroma 0.02, or HSL saturation 0.05.
    public static func defaultNeutralSaturation(_ space: Space) -> Double {
        switch space {
        case .oklch: 0.02
        case .hsl: 0.05
        }
    }

    /// Window centers, widths and softnesses must be finite in `Double` and `Float`, with nonnegative width and
    /// softness. `neutralSaturation` (default `defaultNeutralSaturation(space)`) must be positive and normal in
    /// `Float`, `neutralHueWeight` in [0, 1], and gamma positive with a positive, finite `Float` reciprocal.
    public init(space: Space, hue: Window? = nil, saturation: Window? = nil, luma: Window? = nil,
                neutralSaturation: Double? = nil, neutralHueWeight: Double = 0, invert: Bool = false,
                gamma: Double = 1, behavior: VideoBehaviorVersion = .v1) throws {
        try self.init(space: space, hue: hue, saturation: saturation, luma: luma, neutralSaturation: neutralSaturation,
                      neutralHueWeight: neutralHueWeight, invert: invert, gamma: gamma, math: behavior.math)
    }

    init(space: Space, hue: Window?, saturation: Window?, luma: Window?, neutralSaturation: Double?,
         neutralHueWeight: Double, invert: Bool, gamma: Double, math: VideoMath) throws {
        let behavior = math.base
        self.math = math
        let neutralSaturation = neutralSaturation ?? Self.defaultNeutralSaturation(space)
        for window in [hue, saturation, luma].compactMap({ $0 }) {
            let values = [window.center, window.width, window.softness, window.width / 2 + window.softness]
            guard values.allSatisfy({ $0.isFinite && Float($0).isFinite }), window.width >= 0,
                  window.softness >= 0 else {
                throw ColorError("Qualifier windows need finite Float values with nonnegative width and softness.")
            }
        }
        guard neutralSaturation.isFinite, Float(neutralSaturation).isNormal, neutralSaturation > 0,
              (0...1).contains(neutralHueWeight) else {
            throw ColorError("Qualifier neutral saturation must be positive and normal in Float, and the neutral hue weight in [0, 1].")
        }
        guard gamma.isFinite, gamma > 0, Float(gamma) > 0, (1 / gamma).isFinite, Float(1 / gamma).isFinite,
              Float(1 / gamma) > 0 else {
            throw ColorError("Qualifier gamma must be positive with a finite reciprocal in Double and Float.")
        }
        self.space = space
        self.hue = hue
        self.saturation = saturation
        self.luma = luma
        self.neutralSaturation = neutralSaturation
        self.neutralHueWeight = neutralHueWeight
        self.invert = invert
        self.gamma = gamma
        self.behavior = behavior

        switch behavior {
        case .v1:
            func window(_ w: Window?, wraps: Bool) -> [Double] {
                guard let w else { return [0, 0, 0] }
                var center = w.center
                if wraps {
                    center -= 360 * (center / 360).rounded(.down)
                    if center >= 360 { center -= 360 }
                }
                return [center, w.width / 2, w.softness]
            }
            coefficients = window(hue, wraps: true) + [neutralSaturation, neutralHueWeight]
                + window(saturation, wraps: false) + window(luma, wraps: false)
                + [invert ? 1 : 0, 1 / gamma]
        }
    }

    /// The matte of finite `Double` RGB.
    public func matte(_ rgb: SIMD3<Double>) -> Double {
        let c = hasAxes ? conversion.evaluate(rgb) : .zero
        return matteValue(coordinates(c.x, c.y, c.z), { coefficients[$0.rawValue] }, bind: { _, value in value })
    }

    /// The same equations on finite `Float` RGB.
    public func matteFloat(_ rgb: SIMD3<Float>) -> Float {
        let c = hasAxes ? conversion.evaluateFloat(rgb) : .zero
        return matteValue(coordinates(c.x, c.y, c.z), { Float(coefficients[$0.rawValue]) },
                          bind: { _, value in value })
    }

    /// MSL statements that read `rgb` (a `float3` expression) and assign its matte to `matte` (an lvalue
    /// `float`), reading the qualifier's `coefficientCount` values from `curves` at `base`. The space and the
    /// enabled axes select the statements; every value comes from `curves`.
    package func metalStatements(rgb: String, matte: String, base: Int) -> (source: String, coefficients: [Float]) {
        typealias S = ShaderScalar
        var source = "{ device const float* qfP = curves + \(base);\n"
        var c = (S("0.f"), S("0.f"), S("0.f"))
        if hasAxes {
            source += "  float3 qfC = \(rgb);\n  " + conversion.metalStatements("qfC")
            c = (S("qfC.x"), S("qfC.y"), S("qfC.z"))
        }
        let value = matteValue(coordinates(c.0, c.1, c.2), { S("qfP[\($0.rawValue)]") }, bind: { name, value in
            source += "  float \(name) = \(value.source);\n"
            return S(name)
        })
        source += "  \(matte) = \(value.source); }\n"
        return (source, coefficients.map(Float.init))
    }

    private enum Slot: Int {
        case hueCenter, hueHalfWidth, hueSoftness, neutralSaturation, neutralHueWeight
        case saturationCenter, saturationHalfWidth, saturationSoftness
        case lumaCenter, lumaHalfWidth, lumaSoftness
        case invert, reciprocalGamma
    }

    private var hasAxes: Bool { hue != nil || saturation != nil || luma != nil }

    private var conversion: GradingSpaceConversion {
        switch space {
        case .oklch(let primaries): GradingSpaceConversion(.oklch(primaries), behavior: behavior)
        case .hsl: math.gradingConversion(.hsl)
        }
    }

    /// (hue, saturation, luma) from the space's coordinates: OKLCh (L, C, h) or HSL (H, S, L).
    private func coordinates<S>(_ x: S, _ y: S, _ z: S) -> (hue: S, saturation: S, luma: S) {
        switch space {
        case .oklch: (z, y, x)
        case .hsl: (x, y, z)
        }
    }

    private func matteValue<S: GradingScalar>(
        _ c: (hue: S, saturation: S, luma: S), _ p: (Slot) -> S, bind: (String, S) -> S
    ) -> S {
        switch behavior {
        case .v1:
            let zero = S(0), one = S(1)
            func smooth(_ t: S) -> S { t * t * (S(3) - S(2) * t) }
            /// 1 inside the half-width, 0 past the soft edge, and the falling smoothstep between.
            func weight(_ d: S, half: S, soft: S) -> S {
                S.below(half, d, {
                    S.below(d, half + soft, { one - smooth(S.clamp((d - half) / soft, zero, one)) }, { zero })
                }, { one })
            }
            var weights = [S]()
            if hue != nil {
                let delta = bind("qfHueDelta", S.magnitude(c.hue - p(.hueCenter)))
                let distance = S.minimum(delta, S(360) - delta)
                let window = bind("qfHueWindow", weight(distance, half: p(.hueHalfWidth), soft: p(.hueSoftness)))
                let neutral = p(.neutralHueWeight), fade = p(.neutralSaturation)
                weights.append(bind("qfHue", S.below(c.saturation, fade, {
                    neutral + smooth(S.clamp(c.saturation / fade, zero, one)) * (window - neutral)
                }, { window })))
            }
            if saturation != nil {
                let distance = S.magnitude(c.saturation - p(.saturationCenter))
                weights.append(bind("qfSaturation", weight(distance, half: p(.saturationHalfWidth),
                                                           soft: p(.saturationSoftness))))
            }
            if luma != nil {
                let distance = S.magnitude(c.luma - p(.lumaCenter))
                weights.append(bind("qfLuma", weight(distance, half: p(.lumaHalfWidth), soft: p(.lumaSoftness))))
            }
            let combined: S
            if let first = weights.first {
                combined = bind("qfProduct", S.clamp(weights.dropFirst().reduce(first, *), zero, one))
            } else {
                combined = one
            }
            let selected = bind("qfSelected", S.below(p(.invert), S(0.5), { combined }, { one - combined }))
            let exponent = p(.reciprocalGamma)
            return S.below(zero, selected, {
                S.below(selected, one, {
                    S.below(exponent, one, { S.power(selected, exponent) }, {
                        S.below(one, exponent, { S.power(selected, exponent) }, { selected })
                    })
                }, { selected })
            }, { selected })
        }
    }
}

/// Analytic grade stages limited to a qualifier's matte. With m the qualifier's matte of the input x and
/// g(x) the inner stages applied in order, each channel is x for m ≤ 0, g(x) for m ≥ 1, and otherwise
/// x + m·(g(x) − x), limited to the precision's finite range. When `exportsMatte` is set the stage also writes
/// m to lane 3.
public struct QualifiedGrade: Sendable {
    public let qualifier: Qualifier
    /// The inner stages: `.primaryGrade`, `.liftGammaGain`, `.toneCurves`, `.cdl` and `.hueCurves`.
    public let stages: [TransformStage]
    /// Write the matte to lane 3 (`MatteStage`); otherwise lane 3 passes through.
    public let exportsMatte: Bool

    /// The largest number of inner stages.
    public static let maximumStages = 8

    private let inner: [any AnalyticStage]

    /// Throws when `stages` holds more than `maximumStages` stages, a stage other than the inner kinds (so no
    /// nested qualified grade), a stage that fails its own validation, or a stage whose behavior version
    /// differs from the qualifier's.
    public init(qualifier: Qualifier, stages: [TransformStage], exportsMatte: Bool = false) throws {
        guard stages.count <= Self.maximumStages else {
            throw ColorError("A qualified grade holds at most \(Self.maximumStages) inner stages.")
        }
        var inner = [any AnalyticStage]()
        for stage in stages {
            let version: VideoBehaviorVersion
            switch stage {
            case .primaryGrade(let s): version = s.behavior
            case .liftGammaGain(let s): version = s.behavior
            case .toneCurves(let s): version = s.behavior
            case .cdl(let s): version = s.behavior
            case .hueCurves(let s): version = s.behavior
            default:
                throw ColorError("A qualified grade's inner stages are primary grades, lift/gamma/gain, tone curves, CDLs and hue curves.")
            }
            guard version == qualifier.behavior else {
                throw ColorError("A qualified grade's inner stages must use the qualifier's behavior version.")
            }
            guard let analytic = stage.analytic else { throw ColorError("Missing analytic stage.") }
            try analytic.validate()
            inner.append(analytic)
        }
        self.qualifier = qualifier
        self.stages = stages
        self.exportsMatte = exportsMatte
        self.inner = inner
    }

    /// Evaluate finite `Double` RGB.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let m = qualifier.matte(rgb)
        let graded = inner.reduce(rgb) { $1.evaluate($0) }
        let limit = Double.greatestFiniteMagnitude
        return SIMD3((0..<3).map { Self.blend(rgb[$0], graded[$0], m, limit: limit) })
    }

    private static func blend<S: GradingScalar>(_ x: S, _ y: S, _ m: S, limit: S) -> S {
        S.below(S(0), m, {
            S.below(m, S(1), { S.clamp(x + m * (y - x), S(0) - limit, limit) }, { y })
        }, { x })
    }
}

extension QualifiedGrade: MatteStage {
    package func validate() throws {
        guard inner.count <= Self.maximumStages else {
            throw ColorError("A qualified grade holds at most \(Self.maximumStages) inner stages.")
        }
        for stage in inner { try stage.validate() }
    }

    package func matte(_ rgb: SIMD3<Double>) -> Double? {
        exportsMatte ? qualifier.matte(rgb) : nil
    }

    /// Reads the qualifier's `Qualifier.coefficientCount` values at `base`, then each inner stage's values in
    /// order, each starting where the previous one ends. The qualifier's space and axes, the inner
    /// stages' own structure and `exportsMatte` select the statements; value edits keep the source.
    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try validate()
        guard base >= 0, base <= 16_777_216 - Qualifier.coefficientCount else {
            throw ColorError("Stage data exceeds the coefficient buffer.")
        }
        let qualifierStatements = qualifier.metalStatements(rgb: "v.xyz", matte: "qgMatte", base: base)
        var source = "{ float3 qgIn = v.xyz;\nfloat qgMatte;\n" + qualifierStatements.source
        var coefficients = qualifierStatements.coefficients
        for stage in inner {
            let statements = try stage.metalStatements(base: base + coefficients.count)
            guard statements.coefficients.count <= 16_777_216 - base - coefficients.count else {
                throw ColorError("Stage data exceeds the coefficient buffer.")
            }
            source += "{\n" + statements.source + "}\n"
            coefficients += statements.coefficients
        }
        return (source + Self.metalBlend(exportsMatte: exportsMatte) + "}\n", coefficients)
    }

    /// The statements after the inner stages: blend `v.xyz` (the graded `qgOut`) with the input `qgIn` by the
    /// matte `qgMatte`, then write the matte to `v.w` when `exportsMatte` is set. The uber kernel runs them as
    /// their own stage after the inner stages.
    package static func metalBlend(exportsMatte: Bool) -> String {
        typealias S = ShaderScalar
        let limit = S(Double(Float.greatestFiniteMagnitude))
        let lanes = ["x", "y", "z"].map {
            Self.blend(S("qgIn.\($0)"), S("qgOut.\($0)"), S("qgMatte"), limit: limit).source
        }
        var source = "float3 qgOut = v.xyz;\nv.xyz = float3(\(lanes.joined(separator: ", ")));\n"
        if exportsMatte { source += "v.w = qgMatte;\n" }
        return source
    }
}
