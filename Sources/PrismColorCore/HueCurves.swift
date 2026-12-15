import Foundation

/// A periodic grading spline with 2 to 32 points in increasing hue order in [0, 360).
/// Its two overlapping monotone spline windows join through smoothstep blends on shared intervals.
public struct PeriodicHueSpline: Hashable, Sendable {
    public let points: [SIMD2<Double>]
    public let behavior: VideoBehaviorVersion
    private let first, second: MonotoneSpline

    /// Shifted copies of the points also need strictly increasing, normal Float32 spacing.
    public init(points: [SIMD2<Double>], behavior: VideoBehaviorVersion = .v1) throws {
        guard (2...GradingCurveLimits.maximumControlPoints).contains(points.count),
              points.allSatisfy({ $0.x >= 0 && $0.x < 360 && Float($0.x) < 360 }) else {
            throw ColorError("A hue spline needs 2 to \(GradingCurveLimits.maximumControlPoints) points in [0, 360).")
        }
        // Validate the original order and precision before constructing the two windows.
        _ = try MonotoneSpline(points: points, behavior: behavior)
        let middle = points.count / 2
        func window(_ indices: ClosedRange<Int>) throws -> MonotoneSpline {
            let n = points.count
            let knots = indices.map { i -> SIMD2<Double> in
                if i < 0 { return points[i + n] - SIMD2(360, 0) }
                return points[i % n] + SIMD2(360 * Double(i / n), 0)
            }
            return try MonotoneSpline(points: knots, behavior: behavior)
        }
        self.points = points
        self.behavior = behavior
        // Each window includes the two blend intervals bounding its arc, plus one ghost knot
        // on each end. Two windows keep every spline within the point limit even for 32 user knots.
        first = try window(-1...(middle + 2))
        second = try window((middle - 1)...(points.count + 2))
    }

    /// Evaluate a finite hue in degrees, wrapping at every full turn.
    public func evaluate(_ hue: Double) -> Double {
        let x = hueAxis(wrapHue(Double.hueRemainder(hue)), start: points[0].x)
        let w = firstWeight(x, start: points[0].x, next: points[1].x,
                            middle: points[points.count / 2].x, afterMiddle: first.points[first.points.count - 2].x)
        let y = secondAxis(x, next: points[1].x)
        if w == 0 { return second.evaluate(y) }
        if w == 1 { return first.evaluate(x) }
        return hueBlend(first.evaluate(x), second.evaluate(y), weight: w)
    }

    fileprivate var coefficientCount: Int { first.coefficientCount + second.coefficientCount }
    fileprivate var metalCoefficients: [Float] { first.metalCoefficients + second.metalCoefficients }

    /// The `uint` MSL expression for `coefficientCount` given the point count `n`: two windows of n / 2 + 4 and
    /// n - n / 2 + 4 knots, each an identity flag and three scalars per knot.
    fileprivate static func metalCoefficientCount(_ n: String) -> String { "3u * \(n) + 26u" }

    /// `pointCount`, a `uint` MSL expression, replaces the point count for a kernel that reads it at run time (the
    /// uber kernel): the windows' sizes, the second window's offset and the knots the blend reads follow from it.
    fileprivate func metalStatements(base: Int, input: String, output: String, pointCount: String? = nil) -> String {
        let middle = points.count / 2
        func x(_ index: Int) -> ShaderScalar { ShaderScalar("curves[\(base + 1 + 3 * index)]") }
        let start = x(1), next = x(2)
        let axis = ShaderScalar("hueAxis"), weight = ShaderScalar("hueWeight")
        let a = ShaderScalar("firstHueValue"), b = ShaderScalar("secondHueValue")
        var middleKnot = x(middle + 1), afterMiddleKnot = x(middle + 2)
        var firstStatements = first.metalStatements(base: base, input: "hueAxis", output: "firstHueValue")
        var secondStatements = second.metalStatements(base: base + first.coefficientCount, input: "secondHueAxis",
                                                      output: "secondHueValue")
        if let n = pointCount.map({ "(\($0))" }) {
            // The first window's knots start at `base + 1`; the second window follows the first.
            func knot(_ index: String) -> ShaderScalar { ShaderScalar("curves[\(base + 1)u + 3u * (\(index))]") }
            middleKnot = knot("\(n) / 2u + 1u")
            afterMiddleKnot = knot("\(n) / 2u + 2u")
            firstStatements = first.metalStatements(base: base, input: "hueAxis", output: "firstHueValue",
                                                    pointCount: "\(n) / 2u + 4u")
            secondStatements = "device const float* hueSecondCurves = curves + \(base + 1)u + 3u * (\(n) / 2u + 4u);\n"
                + "{ device const float* curves = hueSecondCurves;\n"
                + second.metalStatements(base: 0, input: "secondHueAxis", output: "secondHueValue",
                                         pointCount: "\(n) - \(n) / 2u + 4u")
                + "}\n"
        }
        let w = firstWeight(axis, start: start, next: next, middle: middleKnot, afterMiddle: afterMiddleKnot)
        return """
            {
              float hue = \(input);
              float hueAxis = \(hueAxis(ShaderScalar("hue"), start: start).source);
              float hueWeight = \(w.source);
              float secondHueAxis = \(secondAxis(axis, next: next).source);
              float firstHueValue = 0.f, secondHueValue = 0.f;
              if (hueWeight > 0.f) {
            \(firstStatements)
              }
              if (hueWeight < 1.f) {
            \(secondStatements)
              }
              \(output) = hueWeight == 0.f ? secondHueValue : hueWeight == 1.f ? firstHueValue
                  : \(hueBlend(a, b, weight: weight).source);
            }

            """
    }

    private func hueAxis<S: HueScalar>(_ hue: S, start: S) -> S {
        S.below(hue, start, { hue + S(360) }, { hue })
    }

    private func secondAxis<S: HueScalar>(_ x: S, next: S) -> S {
        S.below(x, next, { x + S(360) }, { x })
    }

    private func firstWeight<S: HueScalar>(_ x: S, start: S, next: S, middle: S, afterMiddle: S) -> S {
        hueSmoothstep((x - start) / (next - start)) - hueSmoothstep((x - middle) / (afterMiddle - middle))
    }
}

private protocol HueScalar: ACESScalar {
    static func hueRemainder(_ degrees: Self) -> Self
}

extension Double: HueScalar {
    fileprivate static func hueRemainder(_ degrees: Double) -> Double {
        degrees.truncatingRemainder(dividingBy: 360)
    }
}

extension ShaderScalar: HueScalar {
    fileprivate static func hueRemainder(_ degrees: Self) -> Self { Self("fmod(\(degrees.source), 360.f)") }
}

/// Wraps an angle already within one turn of [0, 360).
private func wrapHue<S: HueScalar>(_ degrees: S) -> S {
    let positive = S.below(degrees, S(0), { degrees + S(360) }, { degrees })
    return S.below(positive, S(360), { positive }, { positive - S(360) })
}

private func hueSmoothstep<S: HueScalar>(_ value: S) -> S {
    let t = S.clamp(value, S(0), S(1))
    return t * t * (S(3) - S(2) * t)
}

private func hueBlend<S: HueScalar>(_ a: S, _ b: S, weight: S) -> S {
    S.clamp(b + weight * (a - b), S.minimum(a, b), S.maximum(a, b))
}

/// Five optional grading curves for straight, relative linear Rec.709 or Rec.2020 RGB.
/// Alpha travels separately. Hue curves use degrees, luma means OKLab lightness L, and
/// saturation means OKLCh chroma C normalized by 0.4.
public struct HueCurves: Hashable, Sendable {
    public let primaries: OKLabPrimaries
    public let hueVsHue, hueVsSaturation, hueVsLuma: PeriodicHueSpline?
    public let lumaVsSaturation, saturationVsSaturation: MonotoneSpline?
    public let behavior: VideoBehaviorVersion
    private let isIdentity: Bool

    public init(primaries: OKLabPrimaries = .rec709, hueVsHue: PeriodicHueSpline? = nil,
                hueVsSaturation: PeriodicHueSpline? = nil, hueVsLuma: PeriodicHueSpline? = nil,
                lumaVsSaturation: MonotoneSpline? = nil, saturationVsSaturation: MonotoneSpline? = nil,
                behavior: VideoBehaviorVersion = .v1) throws {
        self.primaries = primaries
        self.hueVsHue = hueVsHue
        self.hueVsSaturation = hueVsSaturation
        self.hueVsLuma = hueVsLuma
        self.lumaVsSaturation = lumaVsSaturation
        self.saturationVsSaturation = saturationVsSaturation
        self.behavior = behavior
        isIdentity = (hueVsHue?.points.allSatisfy { $0.y == 0 } ?? true)
                  && (hueVsSaturation?.points.allSatisfy { $0.y == 1 } ?? true)
                  && (hueVsLuma?.points.allSatisfy { $0.y == 0 } ?? true)
                  && (lumaVsSaturation?.points.allSatisfy { $0.y == 1 } ?? true)
                  && (saturationVsSaturation?.points.allSatisfy { $0.y == 1 } ?? true)
        try validate()
    }

    /// Evaluate the same linear RGB encoding in and out. The three hue-indexed effects
    /// fade in smoothly above the OKLCh neutral threshold.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        switch behavior {
        case .v1, .v2:
            guard !isIdentity else { return rgb }

            let lab = conversion().evaluate(rgb)
            guard (0..<3).allSatisfy({ lab[$0].isFinite }) else { return rgb }
            let originalChroma = Self.chroma(lab.y, lab.z)
            let weight = Self.neutralWeight(originalChroma, lightness: lab.x)
            var color = PolarGrade(lightness: lab.x, chroma: originalChroma, hue: 0.0, shift: 0.0)
            if weight > 0 && hasHueCurves {
                color.hue = Self.hue(lab.y, lab.z)
                for (kind, curve) in hueCurves {
                    guard let curve else { continue }
                    color.apply(curve.evaluate(color.index(kind)), to: kind, weight: weight)
                }
            }
            for (kind, curve) in otherCurves {
                guard let curve else { continue }
                color.apply(curve.evaluate(color.index(kind)), to: kind, weight: 1)
            }

            guard color.lightness != lab.x || color.chroma != originalChroma || color.shift != 0 else { return rgb }
            let (a, b) = color.opponent(a: lab.y, b: lab.z, originalChroma: originalChroma)
            let result = conversion(inverse: true).evaluate(SIMD3(color.lightness, a, b))
            return (0..<3).allSatisfy({ result[$0].isFinite }) ? result : rgb
        }
    }

    private var hueCurves: [(HueCurveKind, PeriodicHueSpline?)] {
        [(.hueVsHue, hueVsHue), (.hueVsSaturation, hueVsSaturation), (.hueVsLuma, hueVsLuma)]
    }

    private var otherCurves: [(HueCurveKind, MonotoneSpline?)] {
        [(.lumaVsSaturation, lumaVsSaturation), (.saturationVsSaturation, saturationVsSaturation)]
    }

    private var hasHueCurves: Bool { hueVsHue != nil || hueVsSaturation != nil || hueVsLuma != nil }

    private func conversion(inverse: Bool = false) -> GradingSpaceConversion {
        // Keep the original opponent coordinates even when OKLCh would report C = h = 0.
        GradingSpaceConversion(.oklab(primaries), inverse: inverse, behavior: behavior)
    }

    private static func chroma<S: HueScalar>(_ a: S, _ b: S) -> S { S.squareRoot(a * a + b * b) }

    private static func hue<S: HueScalar>(_ a: S, _ b: S) -> S {
        wrapHue(S.arcTangent(b, a) * S(180 / Double.pi))
    }

    private static func neutralWeight<S: HueScalar>(_ chroma: S, lightness: S) -> S {
        let magnitude = S.magnitude(lightness)
        let low = S(GradingSpace.oklchNeutralChroma) * magnitude
        // An absolute shoulder also fades the effect when signed RGB has L near zero.
        let high = S.maximum(S(0.0001), S(0.001) * magnitude)
        return S.below(low, chroma, {
            S.below(chroma, high, { hueSmoothstep((chroma - low) / (high - low)) }, { S(1) })
        }, { S(0) })
    }
}

private enum HueCurveKind {
    case hueVsHue, hueVsSaturation, hueVsLuma, lumaVsSaturation, saturationVsSaturation
}

private struct PolarGrade<S: HueScalar> {
    var lightness, chroma, hue, shift: S

    func index(_ kind: HueCurveKind) -> S {
        switch kind {
        case .hueVsHue, .hueVsSaturation, .hueVsLuma: wrapHue(hue + shift)
        case .lumaVsSaturation: lightness
        case .saturationVsSaturation: chroma / S(0.4)
        }
    }

    mutating func apply(_ value: S, to kind: HueCurveKind, weight: S) {
        switch kind {
        case .hueVsHue:
            shift = S.hueRemainder(value * weight)
        case .hueVsLuma:
            lightness = lightness + value * weight
        case .hueVsSaturation:
            let gain = S.below(weight, S(1), { S(1) + (value - S(1)) * weight }, { value })
            chroma = chroma * S.maximum(S(0), gain)
        case .lumaVsSaturation, .saturationVsSaturation:
            chroma = chroma * S.maximum(S(0), value)
        }
    }

    func opponent(a: S, b: S, originalChroma: S) -> (S, S) {
        let angle = shift * S(Double.pi / 180)
        let cosine = S.cosine(angle), sine = S.sine(angle)
        func scale(_ component: S) -> S {
            S.below(S(0), originalChroma, { component / originalChroma * chroma }, { component })
        }
        let x = scale(a), y = scale(b)
        return (x * cosine - y * sine, x * sine + y * cosine)
    }
}

extension HueCurves: AnalyticStage {
    package func validate() throws {
        guard hueCurves.allSatisfy({ ($0.1?.behavior ?? behavior) == behavior }),
              otherCurves.allSatisfy({ ($0.1?.behavior ?? behavior) == behavior }) else {
            throw ColorError("Hue curve splines must use the stage's behavior version.")
        }
        guard hueVsSaturation?.points.allSatisfy({ $0.y >= 0 }) ?? true,
              lumaVsSaturation?.points.allSatisfy({ $0.y >= 0 }) ?? true,
              saturationVsSaturation?.points.allSatisfy({ $0.y >= 0 }) ?? true else {
            throw ColorError("Hue curve chroma gains must be nonnegative at every control point.")
        }
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try metalStatements(base: base, pointCounts: nil)
    }

    /// Each curve's point count in 6 bits, 0 for an absent curve, in the order hue vs hue, hue vs saturation, hue vs
    /// luma, luma vs saturation, saturation vs saturation from the low bits: the value `pointCounts` reads.
    package var metalPointCounts: UInt32 {
        let counts = hueCurves.map { $0.1?.points.count ?? 0 } + otherCurves.map { $0.1?.points.count ?? 0 }
        return counts.enumerated().reduce(0) { $0 | UInt32($1.element) << (6 * $1.offset) }
    }

    /// With `pointCounts`, a `uint` MSL expression holding `metalPointCounts`, the statements evaluate every curve
    /// whose count is nonzero, with point counts and offsets computed at run time, so the source depends only on
    /// the primaries, for a kernel that compiles one variant per structure (the uber kernel). Each curve's
    /// arithmetic is the same and `coefficients` are unchanged; nil writes the present curves, their point counts
    /// and offsets into the source, as `metalStatements(base:)` does.
    package func metalStatements(base: Int, pointCounts: String?) throws -> (source: String, coefficients: [Float]) {
        try validate()
        let count = 1 + hueCurves.reduce(0) { $0 + ($1.1?.coefficientCount ?? 0) }
                      + otherCurves.reduce(0) { $0 + ($1.1?.coefficientCount ?? 0) }
        guard base >= 0, base <= 16_777_216 - count else {
            throw ColorError("Stage data exceeds the coefficient buffer.")
        }

        var coefficients: [Float] = [isIdentity ? 1 : 0]
        coefficients.reserveCapacity(count)
        let lab = "hcLab"
        let a = ShaderScalar("hcLab.y"), b = ShaderScalar("hcLab.z")
        let originalChroma = ShaderScalar("hcOriginalChroma")
        let value = ShaderScalar("hcValue"), weight = ShaderScalar("hcWeight")
        let color = PolarGrade(lightness: ShaderScalar("hcL"), chroma: ShaderScalar("hcC"),
                               hue: ShaderScalar("hcH"), shift: ShaderScalar("hcShift"))
        var source = """
            {
            #pragma METAL fp math_mode(safe)
              if (curves[\(base)] == 0.f) {
                float3 \(lab) = v.xyz;
            \(conversion().metalStatements(lab))
                if (all(isfinite(\(lab)))) {
                  float hcL = \(lab).x, hcOriginalChroma = \(Self.chroma(a, b).source);
                  float hcC = hcOriginalChroma, hcShift = 0.f;

            """
        // Run time: each curve's count and the offset of its data in `hcCurves`, the stage's `curves`.
        let presence = hueCurves.map { $0.1 != nil } + otherCurves.map { $0.1 != nil }
        if let pointCounts {
            source += "uint hcCounts = \(pointCounts);\n"
            source += "device const float* hcCurves = curves;\n"
            source += "uint hcBase0 = \(base + 1)u;\n"
            for index in presence.indices {
                source += "uint hcCount\(index) = (hcCounts >> \(6 * index)u) & 63u;\n"
                guard index < presence.count - 1 else { continue }
                // MonotoneSpline.coefficientCount: an identity flag and three scalars per knot.
                let size = index < hueCurves.count ? PeriodicHueSpline.metalCoefficientCount("hcCount\(index)")
                    : "3u * hcCount\(index) + 1u"
                source += "uint hcBase\(index + 1) = hcBase\(index) + (hcCount\(index) == 0u ? 0u : \(size));\n"
            }
        }
        func present(_ index: Int) -> Bool { pointCounts != nil || presence[index] }
        func open(_ index: Int) -> String {
            pointCounts == nil ? ""
                : "if (hcCount\(index) != 0u) { device const float* curves = hcCurves + hcBase\(index);\n"
        }
        func close() -> String { pointCounts == nil ? "" : "}\n" }
        func update(_ kind: HueCurveKind, weight: ShaderScalar) -> String {
            var graded = color
            graded.apply(value, to: kind, weight: weight)
            return switch kind {
            case .hueVsHue: "hcShift = \(graded.shift.source);\n"
            case .hueVsLuma: "hcL = \(graded.lightness.source);\n"
            case .hueVsSaturation, .lumaVsSaturation, .saturationVsSaturation: "hcC = \(graded.chroma.source);\n"
            }
        }

        if hasHueCurves || pointCounts != nil {
            if pointCounts != nil { source += "if ((hcCounts & 0x3ffffu) != 0u) {\n" }
            source += """
                  float hcWeight = \(Self.neutralWeight(originalChroma, lightness: color.lightness).source);
                  if (hcWeight > 0.f) {
                    float hcH = \(Self.hue(a, b).source), hcValue;

            """
            for (index, (kind, curve)) in hueCurves.enumerated() where present(index) {
                let input = color.index(kind).source
                source += open(index)
                if pointCounts != nil {
                    // The run-time statements do not depend on the spline's points, so any spline serves.
                    let spline = try curve ?? PeriodicHueSpline(points: [[0, 0], [180, 0]], behavior: behavior)
                    source += spline.metalStatements(base: 0, input: input, output: value.source,
                                                     pointCount: "hcCount\(index)")
                } else if let curve {
                    source += curve.metalStatements(base: base + coefficients.count, input: input, output: value.source)
                }
                source += update(kind, weight: weight)
                source += close()
                coefficients += curve?.metalCoefficients ?? []
            }
            source += "}\n"
            if pointCounts != nil { source += "}\n" }
        }
        for (offset, (kind, curve)) in otherCurves.enumerated() where present(hueCurves.count + offset) {
            let index = hueCurves.count + offset
            let input = color.index(kind).source
            source += open(index)
            source += "{ float hcValue;\n"
            if pointCounts != nil {
                let spline = try curve ?? MonotoneSpline(points: [[0, 1], [1, 1]], behavior: behavior)
                source += spline.metalStatements(base: 0, input: input, output: value.source,
                                                 pointCount: "hcCount\(index)")
            } else if let curve {
                source += curve.metalStatements(base: base + coefficients.count, input: input, output: value.source)
            }
            source += update(kind, weight: ShaderScalar(1))
            source += "}\n"
            source += close()
            coefficients += curve?.metalCoefficients ?? []
        }
        let (x, y) = color.opponent(a: a, b: b, originalChroma: originalChroma)
        source += """
                if (hcL != \(lab).x || hcC != hcOriginalChroma || hcShift != 0.f) {
                  \(lab) = float3(hcL, \(x.source), \(y.source));
            \(conversion(inverse: true).metalStatements(lab))
                  if (all(isfinite(\(lab)))) { v.xyz = \(lab); }
                }
              }
            }
            }

            """
        return (source, coefficients)
    }
}
