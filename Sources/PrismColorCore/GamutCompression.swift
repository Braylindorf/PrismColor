import Foundation
import simd

/// The AP1 portion of ACES 1.3 Reference Gamut Compression (Specification, Equations 2–5 and 4b).
/// Input and output are straight, relative scene-linear ACEScg RGB, with no nominal range clamp.
/// Those are the units of the reference preset. Other parameter sets can use straight linear RGB in other
/// primaries and luminance units.
public struct GamutCompression: Hashable, Sendable {
    /// Normalized distances below which the corresponding R, G and B channels are protected.
    public let thresholds: SIMD3<Double>
    /// Uncompressed distances that map to a distance of one, in R, G and B order.
    public let limits: SIMD3<Double>
    public let power: Double
    public let inverse: Bool
    public let behavior: VideoBehaviorVersion
    private let scales: SIMD3<Double>

    /// Forward compression with the ACES 1.3 parameters.
    public static let reference = reference()

    /// The ACES 1.3 parameters, in R, G and B order (Specification, Equation 4).
    public static func reference(inverse: Bool = false, behavior: VideoBehaviorVersion = .v1) -> Self {
        switch behavior {
        case .v1, .v2:
            Self(validThresholds: SIMD3(0.815, 0.803, 0.880), limits: SIMD3(1.147, 1.264, 1.312),
                 power: 1.2, inverse: inverse, behavior: behavior)
        }
    }

    /// Derives forward compression from two unit-matched, linear display RGB encodings. The source's
    /// nonnegative RGB cone is represented by its cross-section R + G + B = 1.
    static func displayMapping(from source: RGBEncoding, to target: RGBEncoding,
                               behavior: VideoBehaviorVersion) throws -> Self {
        switch behavior {
        case .v1, .v2:
            let conversion = try EncodingConversion(from: source, to: target)
            let vertices = [SIMD3<Double>(1, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1)].map(conversion.convert)
            var limits = SIMD3<Double>.zero
            func include(_ rgb: SIMD3<Double>) {
                limits = simd_max(limits, 1 - rgb / rgb.max())
            }
            for vertex in vertices { include(vertex) }

            // Within a region of fixed maximum channel, each distance is linear-fractional and its
            // maximum is at a vertex. The interior intersection of all three regions is neutral (d = 0).
            // The remaining vertices lie on source edges where two target channels exchange order.
            for (a, b) in [(vertices[0], vertices[1]), (vertices[0], vertices[2]), (vertices[1], vertices[2])] {
                for (i, j) in [(0, 1), (0, 2), (1, 2)] {
                    let start = a[i] - a[j], end = b[i] - b[j]
                    if (start < 0 && end > 0) || (start > 0 && end < 0) {
                        let t = start / (start - end)
                        include(a + t * (b - a))
                    }
                }
            }
            // Protect channels within one stop of the maximum and keep the ACES reference curve power.
            return try Self(thresholds: SIMD3(repeating: 0.5), limits: limits, power: 1.2, behavior: behavior)
        }
    }

    /// Thresholds must be in [0, 1), limits above 1, and power positive. The curve and its inverse
    /// must have representable coefficients and upper distance bounds in Double and Float.
    public init(thresholds: SIMD3<Double>, limits: SIMD3<Double>, power: Double, inverse: Bool = false,
                behavior: VideoBehaviorVersion = .v1) throws {
        try Self.validateParameters(thresholds: thresholds, limits: limits, power: power)
        self.init(validThresholds: thresholds, limits: limits, power: power, inverse: inverse, behavior: behavior)
        try validate()
    }

    private init(validThresholds thresholds: SIMD3<Double>, limits: SIMD3<Double>, power: Double, inverse: Bool,
                 behavior: VideoBehaviorVersion) {
        self.thresholds = thresholds
        self.limits = limits
        self.power = power
        self.inverse = inverse
        self.behavior = behavior
        switch behavior {
        case .v1, .v2:
            func scale(threshold: Double, limit: Double) -> Double {
                // Equation 4, rearranged to avoid subtracting nearly equal powers when l is near 1.
                let toBoundary = 1 - threshold
                let logRatio = log1p((limit - 1) / toBoundary)
                return toBoundary / pow(-expm1(-power * logRatio), 1 / power)
            }
            scales = SIMD3(scale(threshold: thresholds.x, limit: limits.x),
                           scale(threshold: thresholds.y, limit: limits.y),
                           scale(threshold: thresholds.z, limit: limits.z))
        }
    }

    /// Evaluate finite Double RGB. When the maximum channel is zero, Equation 3 maps RGB to zero.
    /// Decompression passes a channel through at or above its asymptote, where the inverse is undefined.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let (r, g, b) = evaluateRGB((rgb.x, rgb.y, rgb.z))
        return SIMD3(r, g, b)
    }

    /// Evaluate the same equations on finite Float RGB.
    public func evaluateFloat(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let (r, g, b) = evaluateRGB((rgb.x, rgb.y, rgb.z))
        return SIMD3(r, g, b)
    }

    private static func validateParameters(thresholds: SIMD3<Double>, limits: SIMD3<Double>, power: Double) throws {
        let floatPower = Float(power), floatReciprocal = Float(1 / power)
        guard power.isFinite, power > 0, floatPower.isFinite, floatPower > 0,
              floatReciprocal.isFinite, floatReciprocal > 0 else {
            throw ColorError("Gamut compression needs finite positive power and reciprocal in Float.")
        }
        for lane in 0..<3 {
            // Nonnegative t preserves distance zero. Finite positive s requires l - t > 1 - t > 0.
            guard thresholds[lane] >= 0, Float(thresholds[lane]) < 1,
                  limits[lane].isFinite, limits[lane] > 1 else {
                throw ColorError("Gamut compression needs thresholds in [0, 1) in both precisions and finite limits above 1.")
            }
        }
    }

    private func evaluateRGB<S: CurveScalar>(_ rgb: (S, S, S)) -> (S, S, S) {
        let achromatic = Self.achromatic(rgb)
        return (evaluateChannel(rgb.0, achromatic: achromatic, lane: 0),
                evaluateChannel(rgb.1, achromatic: achromatic, lane: 1),
                evaluateChannel(rgb.2, achromatic: achromatic, lane: 2))
    }

    private static func achromatic<S: CurveScalar>(_ rgb: (S, S, S)) -> S {
        S.maximum(S.maximum(rgb.0, rgb.1), rgb.2)
    }

    private func evaluateChannel<S: CurveScalar>(_ channel: S, achromatic: S, lane: Int) -> S {
        let threshold = S(thresholds[lane]), scale = S(scales[lane])
        let p = S(power), reciprocal = S(1 / power)
        return Self.evaluateChannel(channel, achromatic: achromatic, threshold: threshold, scale: scale,
                                    power: p, reciprocal: reciprocal, inverseBound: inverse ? threshold + scale : nil)
    }

    private static func evaluateChannel<S: CurveScalar>(
        _ channel: S, achromatic: S, threshold: S, scale: S, power p: S, reciprocal: S, inverseBound: S?
    ) -> S {
        let zero = S(0), one = S(1), magnitude = S.magnitude(achromatic)
        // Divide before subtracting to avoid overflow when A and the channel have opposite signs.
        return S.below(zero, magnitude, {
            let sign = S.signed(one, achromatic)
            let distance = sign - channel / magnitude
            let excess = distance - threshold
            return S.below(zero, excess, {
                if let inverseBound {
                    return S.below(distance, inverseBound, {
                        let powered = S.power(excess / scale, p)
                        // The denominator can also round to zero just inside the distance bound.
                        return S.below(powered, one, {
                            let expanded = excess / S.power(one - powered, reciprocal)
                            return (sign - (threshold + expanded)) * magnitude
                        }, { channel })
                    }, { channel })
                }
                // Factor the larger of excess and s out of the quotient in Equation 4. The power
                // base stays at most one, even when the normalized input distance overflows.
                let compressed = S.below(excess, scale, {
                    excess / S.power(one + S.power(excess / scale, p), reciprocal)
                }, {
                    scale / S.power(one + S.power(scale / excess, p), reciprocal)
                })
                return (sign - (threshold + compressed)) * magnitude
            }, { channel })
        }, { S.below(channel, zero, { zero }, { channel }) })
    }
}

extension GamutCompression: AnalyticStage {
    package func validate() throws {
        // Construction checks the input parameters before computing scales. The derived asymptote
        // must be finite and above one so the inverse includes the output at the configured limit.
        for lane in 0..<3 {
            let scale = Float(scales[lane])
            let upper = Float(thresholds[lane]) + scale
            guard scales[lane].isFinite, thresholds[lane] + scales[lane] > 1,
                  scale > 0, upper.isFinite, upper > 1 else {
                throw ColorError("Gamut compression does not have a representable inverse distance bound.")
            }
        }
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        typealias S = ShaderScalar
        let coefficients = (0..<3).map { Float(thresholds[$0]) } + (0..<3).map { Float(scales[$0]) }
            + [Float(power), Float(1 / power)]
        // The inverse bound is the sum of the two Float coefficients.
        let inverseBounds = inverse ? (0..<3).map { coefficients[$0] + coefficients[3 + $0] } : []
        let rgb = (S("v.x"), S("v.y"), S("v.z"))
        let channels = (0..<3).map { lane in
            Self.evaluateChannel(S("v[\(lane)]"), achromatic: S("rgcAchromatic"),
                                 threshold: S("params[\(lane)]"), scale: S("params[\(3 + lane)]"),
                                 power: S("params[6]"), reciprocal: S("params[7]"),
                                 inverseBound: inverse ? S("params[\(8 + lane)]") : nil).source
        }
        let source = """
            { device const float* params = curves + \(base);
              float rgcAchromatic = \(Self.achromatic(rgb).source);
              v.xyz = float3(\(channels.joined(separator: ", "))); }

            """
        return (source, coefficients + inverseBounds)
    }
}
