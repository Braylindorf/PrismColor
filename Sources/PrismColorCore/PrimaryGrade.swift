import Foundation
import simd

/// White balance, exposure, contrast, saturation and offset, in that order, on straight RGB.
/// Samples use the declared encoding's units, with extended values allowed. Alpha travels separately.
public struct PrimaryGrade: Sendable {
    public enum ContrastMode: Equatable, Sendable {
        /// Contrast in log2 light about positive middle gray (default 0.18). Reflect the curve
        /// about zero for negative light and leave zero unchanged.
        case sceneLinear
        /// An affine contrast about a code value, including negative values. The default pivot
        /// is ACEScct's code for 0.18 scene light (Academy S-2016-001, Equation 1).
        case codeValues
    }

    public let encoding: RGBEncoding
    public let exposureStops: Double
    public let contrast: Double
    public let contrastMode: ContrastMode
    public let pivot: Double
    public let saturation: Double
    /// Weights normalized to sum to one. The default is the encoding's native XYZ Y row.
    /// On code values these weights define a luma axis, rather than physical luminance.
    public let luminanceWeights: SIMD3<Double>
    /// Target CIE daylight temperature in 4000…25000 K. Nil or the source temperature
    /// selects the exact encoding white before tint.
    public let temperatureKelvin: Double?
    /// The neutral temperature setting, if known. Defaults to 6504 K for D65 and 6000 K for ACES white.
    public let sourceTemperatureKelvin: Double?
    /// Signed distance from the selected white, in units of 0.001 along the daylight normal
    /// in CIE 1960 (u, v). Positive tint increases v.
    public let tint: Double
    public let offset: SIMD3<Double>
    public let masterOffset: Double
    public let behavior: VideoBehaviorVersion

    private let coefficients: [Double]

    /// Contrast is positive and saturation is nonnegative. Exposure and white balance
    /// operate on zero-origin linear light. Scene-linear contrast
    /// also requires a scene-referred encoding. To grade a log signal, use code-value contrast
    /// and put exposure or white balance in a separate linear operation.
    public init(
        encoding: RGBEncoding = ColorPipeline.linearRec2020,
        exposureStops: Double = 0, contrast: Double = 1, contrastMode: ContrastMode = .sceneLinear,
        pivot: Double? = nil, saturation: Double = 1, luminanceWeights: SIMD3<Double>? = nil,
        temperatureKelvin: Double? = nil, sourceTemperatureKelvin: Double? = nil, tint: Double = 0,
        offset: SIMD3<Double> = .zero, masterOffset: Double = 0, behavior: VideoBehaviorVersion = .v1
    ) throws {
        let white = encoding.tone.white
        let sourceTemperature = sourceTemperatureKelvin ?? Self.nominalTemperature(for: white)
        let pivot = pivot ?? (contrastMode == .sceneLinear ? 0.18 : 0.4135884024924423)
        guard exposureStops.isFinite, contrast > 0, Float(contrast) > 0, Float(contrast).isFinite,
              Float(pivot).isFinite, contrastMode == .codeValues || Float(pivot) > 0,
              saturation >= 0, Float(saturation).isFinite, tint.isFinite, Float(masterOffset).isFinite,
              (0..<3).allSatisfy({ Float(offset[$0]).isFinite }),
              [temperatureKelvin, sourceTemperature].compactMap({ $0 }).allSatisfy((4000...25000).contains)
        else { throw ColorError("Invalid primary correction parameters.") }

        let exposure = exp2(exposureStops)
        let offsets = offset + masterOffset
        guard Float(exposure).isNormal, (0..<3).allSatisfy({ Float(offsets[$0]).isFinite }) else {
            throw ColorError("Primary correction needs a normal Float exposure scale and finite combined offsets.")
        }
        let target = try Self.targetWhite(
            from: white, kelvin: temperatureKelvin, sourceKelvin: sourceTemperature, tint: tint)
        let hasBalance = target != white
        if contrastMode == .sceneLinear || exposureStops != 0 || hasBalance {
            guard encoding.tone.transfer == .gamma(1), encoding.tone.range.lowerBound == 0,
                  contrastMode != .sceneLinear || encoding.tone.reference == .scene
            else { throw ColorError("Primary correction needs zero-origin linear light for these controls.") }
        }

        self.encoding = encoding
        self.exposureStops = exposureStops
        self.contrast = contrast
        self.contrastMode = contrastMode
        self.pivot = pivot
        self.saturation = saturation
        self.temperatureKelvin = temperatureKelvin
        self.sourceTemperatureKelvin = sourceTemperature
        self.tint = tint
        self.offset = offset
        self.masterOffset = masterOffset
        self.behavior = behavior

        switch behavior {
        case .v1, .v2:
            // Remove the encoding's ICC PCS adaptation to recover its native RGB-to-XYZ basis.
            let rgbToXYZ = Colorimetry.bradford(from: white.xyz(), to: Colorimetry.d50).inverse * encoding.toD50
            let rawWeights = luminanceWeights ?? SIMD3(rgbToXYZ[0, 1], rgbToXYZ[1, 1], rgbToXYZ[2, 1])
            let sum = rawWeights.sum()
            guard sum.isFinite, sum > 0 else {
                throw ColorError("Primary correction luminance weights need a finite positive sum.")
            }
            let weights = rawWeights / sum
            self.luminanceWeights = weights

            let matrix: simd_double3x3
            if hasBalance {
                let adapt: (XYZ, XYZ) -> simd_double3x3
                switch encoding.adaptation {
                case .bradford: adapt = Colorimetry.bradford(from:to:)
                case .cat02: adapt = Colorimetry.cat02(from:to:)
                case .cat16: adapt = Colorimetry.cat16(from:to:)
                }
                matrix = rgbToXYZ.inverse * adapt(white.xyz(), target.xyz()) * rgbToXYZ
            } else {
                matrix = matrix_identity_double3x3
            }
            let rows = (0..<3).flatMap { row in (0..<3).map { col in matrix[col, row] } }
            let weightsArray = [weights.x, weights.y, weights.z]
            coefficients = [hasBalance ? 1 : 0, Self.headroom(for: rows)] + rows
                + [exposure, contrast, pivot, contrastMode == .sceneLinear ? log2(pivot) : 0]
                + [saturation, Self.headroom(for: weightsArray)] + weightsArray
                + [offsets.x, offsets.y, offsets.z]
        }
        try validate()
    }

    /// Evaluate finite Double RGB. Arithmetic overflow saturates at Double's finite limits.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let result = evaluateRGB((rgb.x, rgb.y, rgb.z), limit: Double.greatestFiniteMagnitude,
                                 coefficient: { coefficients[$0] }, bind: { _, value in value })
        return SIMD3(result.r, result.g, result.b)
    }

    /// Evaluate finite Float RGB with the same equations as Metal.
    public func evaluateFloat(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let result = evaluateRGB((rgb.x, rgb.y, rgb.z), limit: Float.greatestFiniteMagnitude,
                                 coefficient: { Float(coefficients[$0]) }, bind: { _, value in value })
        return SIMD3(result.r, result.g, result.b)
    }

    private static func nominalTemperature(for white: Chromaticity) -> Double? {
        switch white {
        case .d65: 6504
        case .acesWhite: 6000
        default: nil
        }
    }

    private static func targetWhite(from source: Chromaticity, kelvin: Double?, sourceKelvin: Double?,
                                    tint: Double) throws -> Chromaticity {
        let atSource = kelvin == nil || kelvin == sourceKelvin
        if atSource && tint == 0 { return source }
        guard let temperature = kelvin ?? sourceKelvin else {
            throw ColorError("Primary correction tint needs a daylight temperature for the selected white.")
        }

        // CIE 015:2018, Eqs. (4.7)–(4.9), the CIE D-series chromaticity as a function of CCT.
        let t = 1000 / temperature
        let x = temperature <= 7000
            ? ((-4.6070 * t + 2.9678) * t + 0.09911) * t + 0.244063
            : ((-2.0064 * t + 1.9018) * t + 0.24748) * t + 0.237040
        let y = (2.870 - 3 * x) * x - 0.275
        let daylight = Chromaticity(x, y)
        let base = atSource ? source : daylight
        if tint == 0 { return base }

        func uv(_ xy: Chromaticity) -> SIMD2<Double> {
            SIMD2(4 * xy.x, 6 * xy.y) / (3 - 2 * xy.x + 12 * xy.y)
        }
        // Differentiate (u, v) along the daylight locus with respect to x. The common
        // denominator cancels when normalizing the perpendicular vector.
        let slope = 2.870 - 6 * x
        let tangent = SIMD2(4, 6 * slope) - uv(daylight) * (12 * slope - 2)
        let normal = SIMD2(-tangent.y, tangent.x) / simd_length(tangent)
        let target = uv(base) + (0.001 * tint) * normal
        let divisor = 4 + 2 * target.x - 8 * target.y
        let xy = SIMD2(3 * target.x, 2 * target.y) / divisor
        guard divisor > 0, xy.x > 0, xy.y > 0, xy.sum() < 1 else {
            throw ColorError("Primary correction tint puts the target white outside positive XYZ.")
        }
        return Chromaticity(xy.x, xy.y)
    }

    private typealias RGB<S> = (r: S, g: S, b: S)

    private enum Coefficient: Int {
        case balanceEnabled = 0, balanceHeadroom = 1, balanceRows = 2
        case exposure = 11, contrast = 12, pivot = 13, logPivot = 14
        case saturation = 15, saturationHeadroom = 16, weights = 17, offsets = 20
    }

    private static func headroom(for coefficients: [Double]) -> Double {
        8 * max(1, coefficients.map(abs).max() ?? 1)
    }

    private func evaluateRGB<S: CurveScalar>(
        _ input: RGB<S>, limit: S, coefficient: (Int) -> S, bind: (String, S) -> S
    ) -> RGB<S> {
        let zero = S(0), one = S(1), low = zero - limit

        func map(_ name: String, _ rgb: RGB<S>, _ body: (S, Int) -> S) -> RGB<S> {
            (bind(name + "R", body(rgb.r, 0)), bind(name + "G", body(rgb.g, 1)), bind(name + "B", body(rgb.b, 2)))
        }
        func p(_ slot: Coefficient, _ offset: Int = 0) -> S {
            coefficient(slot.rawValue + offset)
        }
        func normalized(_ name: String, _ rgb: RGB<S>, headroom: S) -> (rgb: RGB<S>, scale: S) {
            let peak = S.maximum(S.magnitude(rgb.r), S.maximum(S.magnitude(rgb.g), S.magnitude(rgb.b)))
            // Leave room for a weighted sum and the subsequent subtraction from a channel.
            let scale = bind(name + "Scale", S.below(limit / headroom, peak, { headroom }, { one }))
            return (map(name, rgb) { sample, _ in sample / scale }, scale)
        }
        func dot(_ rgb: RGB<S>, at slot: Coefficient, offset: Int = 0) -> S {
            rgb.r * p(slot, offset) + rgb.g * p(slot, offset + 1) + rgb.b * p(slot, offset + 2)
        }

        let balance = normalized("balance", input, headroom: p(.balanceHeadroom))
        let balanced = map("balanced", input) { sample, lane in
            S.below(zero, p(.balanceEnabled), {
                S.clamp(dot(balance.rgb, at: .balanceRows, offset: 3 * lane) * balance.scale, low, limit)
            }, { sample })
        }
        let exposed = map("exposed", balanced) { sample, _ in
            S.below(zero, S.magnitude(p(.exposure) - one), {
                S.clamp(sample * p(.exposure), low, limit)
            }, { sample })
        }
        let contrasted = map("contrasted", exposed) { sample, _ in
            let pivot = p(.pivot), contrast = p(.contrast)
            return S.below(zero, S.magnitude(contrast - one), {
                switch contrastMode {
                case .sceneLinear:
                    let magnitude = S.magnitude(sample)
                    return S.below(zero, magnitude, {
                        S.below(zero, S.magnitude(magnitude - pivot), {
                            let logPivot = p(.logPivot)
                            let stops = contrast * (S.logTwo(magnitude) - logPivot)
                            return S.clamp(S.signed(S.expTwo(logPivot + stops), sample), low, limit)
                        }, { sample })
                    }, { sample })
                case .codeValues:
                    let four = S(4)
                    let peak = S.maximum(S.magnitude(sample), S.magnitude(pivot))
                    return S.below(limit / four, peak, {
                        // A positive and negative extreme can differ by more than the finite limit.
                        S.clamp((pivot / four + contrast * (sample / four - pivot / four)) * four, low, limit)
                    }, {
                        S.clamp(pivot + contrast * (sample - pivot), low, limit)
                    })
                }
            }, { sample })
        }

        let sat = normalized("sat", contrasted, headroom: p(.saturationHeadroom))
        let gray = bind("gray", dot(sat.rgb, at: .weights))
        let chroma = bind("chroma", S.maximum(S.magnitude(contrasted.r - contrasted.g),
                                              S.magnitude(contrasted.g - contrasted.b)))
        let saturation = p(.saturation)
        let saturated = map("saturated", contrasted) { sample, _ in
            S.below(zero, S.magnitude(saturation - one), {
                S.below(zero, chroma, {
                    let value = gray + saturation * (sample / sat.scale - gray)
                    return S.clamp(value * sat.scale, low, limit)
                }, { sample })
            }, { sample })
        }
        return map("offset", saturated) { sample, lane in
            let offset = p(.offsets, lane)
            return S.below(zero, S.magnitude(offset), { S.clamp(sample + offset, low, limit) }, { sample })
        }
    }
}

extension PrimaryGrade: AnalyticStage {
    package func validate() throws {
        guard coefficients.allSatisfy({ Float($0).isFinite }) else {
            throw ColorError("Primary correction needs finite Float coefficients.")
        }
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try validate()
        typealias S = ShaderScalar
        var source = "{ device const float* params = curves + \(base);\n"
        let result = evaluateRGB((S("v.x"), S("v.y"), S("v.z")), limit: S(Double(Float.greatestFiniteMagnitude)),
                                 coefficient: { S("params[\($0)]") }, bind: { name, value in
                                     source += "float \(name) = \(value.source);\n"
                                     return S(name)
                                 })
        source += "v.xyz = float3(\(result.r.source), \(result.g.source), \(result.b.source)); }\n"
        return (source, coefficients.map { Float($0) })
    }
}
