import Foundation

/// Limits every grading curve (`ToneCurves`, `HueCurves`) shares: control points are validated against them
/// before any storage is built.
public enum GradingCurveLimits {
    /// The most control points one curve takes.
    public static let maximumControlPoints = 32
}

/// A shape-preserving cubic Hermite spline through strictly increasing abscissas. Every interval is
/// monotone in the direction of its secant, including flat intervals between equal ordinates.
/// Outside the control points, the spline extends linearly with the nearest endpoint tangent.
public struct MonotoneSpline: Hashable, Sendable {
    public let points: [SIMD2<Double>]
    public let behavior: VideoBehaviorVersion
    package let tangents: [Double]
    package let isIdentity: Bool

    /// Takes 2 to 32 finite (x, y) points. Coordinates and tangents must fit in Float32 for Metal.
    /// Consecutive x coordinates must also have a positive normal Float32 difference, and consecutive
    /// y coordinates must have a finite Float32 difference.
    public init(points: [SIMD2<Double>], behavior: VideoBehaviorVersion = .v1) throws {
        guard (2...GradingCurveLimits.maximumControlPoints).contains(points.count) else {
            throw ColorError("A grading spline needs 2 to \(GradingCurveLimits.maximumControlPoints) points.")
        }
        for point in points {
            guard Float(point.x).isFinite, Float(point.y).isFinite else {
                throw ColorError("Grading spline coordinates must be finite in Float32.")
            }
        }
        for (left, right) in zip(points, points.dropFirst()) {
            let width = Float(right.x) - Float(left.x)
            guard left.x < right.x, width > 0, width.isNormal else {
                throw ColorError("Grading spline x coordinates must increase with normal Float32 spacing.")
            }
            guard (Float(right.y) - Float(left.y)).isFinite else {
                throw ColorError("Grading spline y differences must be finite in Float32.")
            }
        }
        let tangents = Self.tangents(for: points, behavior: behavior)
        guard tangents.allSatisfy({ Float($0).isFinite }) else {
            throw ColorError("Grading spline tangents must be finite in Float32.")
        }
        self.points = points
        self.behavior = behavior
        self.tangents = tangents
        isIdentity = points.allSatisfy { $0.x == $0.y }
    }

    private static func tangents(for points: [SIMD2<Double>], behavior: VideoBehaviorVersion) -> [Double] {
        switch behavior {
        case .v1, .v2:
            // Fritsch and Carlson, “Monotone Piecewise Cubic Interpolation”, §4, region 𝒮₂.
            // https://doi.org/10.1137/0717021
            let widths = zip(points, points.dropFirst()).map { $1.x - $0.x }
            let secants = widths.indices.map { (points[$0 + 1].y - points[$0].y) / widths[$0] }
            let last = points.count - 1
            var slopes = [Double](repeating: 0, count: points.count)
            slopes[0] = secants[0]
            slopes[last] = secants[last - 1]
            for i in 1..<last {
                let left = secants[i - 1], right = secants[i]
                // A flat interval or a change of direction needs a horizontal tangent.
                guard left != 0, right != 0, left.sign == right.sign else { continue }
                let totalWidth = widths[i - 1] + widths[i]
                slopes[i] = left * (widths[i] / totalWidth) + right * (widths[i - 1] / totalWidth)
            }
            for i in secants.indices where secants[i] != 0 {
                // Project (mᵢ/Δᵢ, mᵢ₊₁/Δᵢ) into the first-quadrant radius-three disk.
                // Later reductions of a shared tangent keep this interval inside the disk.
                let radius = hypot(slopes[i], slopes[i + 1])
                let limit = 3 * abs(secants[i])
                if radius > limit {
                    slopes[i] = (slopes[i] / radius) * limit
                    slopes[i + 1] = (slopes[i + 1] / radius) * limit
                }
            }
            return slopes
        }
    }

    /// Evaluate in Double. Knots return their ordinates exactly and identity returns x bit for bit.
    /// Extrapolation overflow saturates at the finite limit.
    public func evaluate(_ x: Double) -> Double {
        guard !isIdentity, !x.isNaN else { return x }
        var lo = 0, hi = points.count - 1
        if x <= points[lo].x { return extended(x, from: lo) }
        if x >= points[hi].x { return extended(x, from: hi) }
        while hi - lo > 1 {
            let mid = (lo + hi) / 2
            if x < points[mid].x { hi = mid } else { lo = mid }
        }
        let a = points[lo], b = points[hi]
        if x == a.x { return a.y }

        // Evaluate the Hermite segment in Bézier form. Bound the controls and blends against
        // rounding at the segment limits.
        let width = b.x - a.x
        let t = (x - a.x) / width
        let lower = min(a.y, b.y), upper = max(a.y, b.y)
        func bounded(_ y: Double) -> Double { min(max(y, lower), upper) }
        func blend(_ a: Double, _ b: Double) -> Double { bounded(a.addingProduct(t, b - a)) }
        let first = bounded(a.y.addingProduct(width, tangents[lo] / 3))
        let second = bounded(b.y.addingProduct(-width, tangents[hi] / 3))
        let left = blend(a.y, first), middle = blend(first, second), right = blend(second, b.y)
        return blend(blend(left, middle), blend(middle, right))
    }

    private func extended(_ x: Double, from index: Int) -> Double {
        let point = points[index], tangent = tangents[index]
        if x == point.x || tangent == 0 { return point.y }
        let limit = Double.greatestFiniteMagnitude
        return min(max(point.y.addingProduct(x - point.x, tangent), -limit), limit)
    }

    /// Float32 coefficient layout: an identity flag (0 or 1), then one (x, y, dy/dx) triple per knot.
    /// The point count is structural and is supplied separately to the shader.
    package var coefficientCount: Int { 1 + 3 * points.count }

    package var metalCoefficients: [Float] {
        var data: [Float] = [isIdentity ? 1 : 0]
        data.reserveCapacity(coefficientCount)
        for (point, tangent) in zip(points, tangents) {
            data += [Float(point.x), Float(point.y), Float(tangent)]
        }
        return data
    }

    /// Evaluates a Float32 expression at `input` and assigns it to `output`. The surrounding shader
    /// supplies `device const float* curves`; `base` indexes the spline's identity flag in that buffer.
    /// `pointCount`, a `uint` MSL expression, replaces the point count literal for a kernel that reads the
    /// count at run time (the uber kernel); nil writes the count into the source.
    package func metalStatements(base: Int, input: String, output: String, pointCount: String? = nil) -> String {
        let countExpression = pointCount.map { "(\($0))" } ?? "\(points.count)u"
        let lastIndex = pointCount.map { "(\($0)) - 1u" } ?? "\(points.count - 1)u"
        return """
        {
        #pragma METAL fp math_mode(safe)
          device const float* spline = curves + \(base);
          float x = \(input), result = x;
          if (spline[0] == 0.f && !isnan(x)) {
            device const packed_float3* knots = reinterpret_cast<device const packed_float3*>(spline + 1);
            uint lo = 0, hi = \(lastIndex);
            float3 first = float3(knots[lo]), last = float3(knots[hi]);
            if (x <= first.x || x >= last.x) {
              float3 end = x <= first.x ? first : last;
              result = end.y;
              if (x != end.x && end.z != 0.f) {
                float dx = x - end.x;
                float y = isinf(dx)
                    ? 2.f * fma(x * 0.5f - end.x * 0.5f, end.z, end.y * 0.5f)
                    : fma(dx, end.z, end.y);
                result = clamp(y, -0x1.fffffep127f, 0x1.fffffep127f);
              }
            } else {
              for (uint step = 0; step < \(countExpression) && hi - lo > 1u; ++step) {
                uint mid = (lo + hi) / 2u;
                if (x < knots[mid].x) hi = mid; else lo = mid;
              }
              float3 a = float3(knots[lo]), b = float3(knots[hi]);
              result = a.y;
              if (x != a.x) {
                float width = b.x - a.x;
                float t = clamp(precise::divide(x - a.x, width), 0.f, 1.f);
                float lower = min(a.y, b.y), upper = max(a.y, b.y);
                float4 p = float4(a.y,
                    clamp(fma(width, a.z / 3.f, a.y), lower, upper),
                    clamp(fma(-width, b.z / 3.f, b.y), lower, upper), b.y);
                float3 q = clamp(fma(float3(t), p.yzw - p.xyz, p.xyz), lower, upper);
                float2 r = clamp(fma(float2(t), q.yz - q.xy, q.xy), lower, upper);
                result = clamp(fma(t, r.y - r.x, r.x), lower, upper);
              }
            }
          }
          \(output) = result;
        }

        """
    }
}

/// Applies optional master, red, green, blue, and luma curves in that order. Master and channel
/// curves act independently on straight RGB in the operation's encoding. Alpha travels separately.
public struct ToneCurves: Hashable, Sendable {
    public let master, red, green, blue, luma: MonotoneSpline?
    /// The weights for Y = w·RGB. Defaults to BT.709 (0.2126, 0.7152, 0.0722).
    public let luminanceWeights: SIMD3<Double>
    public let behavior: VideoBehaviorVersion

    public init(master: MonotoneSpline? = nil, red: MonotoneSpline? = nil,
                green: MonotoneSpline? = nil, blue: MonotoneSpline? = nil, luma: MonotoneSpline? = nil,
                luminanceWeights: SIMD3<Double> = ZoneMasks.rec709Luminance,
                behavior: VideoBehaviorVersion = .v1) throws {
        self.master = master
        self.red = red
        self.green = green
        self.blue = blue
        self.luma = luma
        self.luminanceWeights = luminanceWeights
        self.behavior = behavior
        try validate()
    }

    /// Evaluate straight RGB in Double. The luma curve scales all channels by f(Y)/Y when Y > 0.
    /// At Y ≤ 0 the luma step passes RGB through. Luma scaling limits extreme gains uniformly
    /// when needed to keep the resulting channels finite.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        switch behavior {
        case .v1, .v2:
            var color = rgb
            if let master {
                color = SIMD3(master.evaluate(color.x), master.evaluate(color.y), master.evaluate(color.z))
            }
            if let red { color.x = red.evaluate(color.x) }
            if let green { color.y = green.evaluate(color.y) }
            if let blue { color.z = blue.evaluate(color.z) }
            guard let luma, !luma.isIdentity else { return color }

            let limit = Double.greatestFiniteMagnitude
            let weighted = color * luminanceWeights
            let rg = weighted.x + weighted.y
            // If the first sum overflows, add blue before green so it can cancel red.
            let sum = rg.isInfinite ? (weighted.x + weighted.z) + weighted.y : rg + weighted.z
            let y = min(sum, limit)
            guard y > 0 else { return color }
            let mapped = luma.evaluate(y)
            if mapped == y { return color }
            let gain = mapped / y
            if gain.isFinite, gain != 0 || mapped == 0 {
                let result = color * gain
                if max(abs(result.x), abs(result.y), abs(result.z)).isFinite { return result }
            }
            // A common peak avoids both zero times infinity and independent channel clipping.
            let peak = max(abs(color.x), abs(color.y), abs(color.z))
            let targetPeak = min(max(mapped / (y / peak), -limit), limit)
            return (color / peak) * targetPeak
        }
    }

    /// Evaluate Float32 samples in Double and round to finite Float32. Identity is bit-exact for finite inputs.
    public func evaluateFloat(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let color = evaluate(SIMD3<Double>(rgb))
        let limit = Double(Float.greatestFiniteMagnitude)
        return SIMD3<Float>(color.clamped(lowerBound: SIMD3(repeating: -limit), upperBound: SIMD3(repeating: limit)))
    }

    private var curves: [MonotoneSpline?] { [master, red, green, blue, luma] }
}

extension ToneCurves: AnalyticStage {
    package func validate() throws {
        guard (0..<3).allSatisfy({ (0...1).contains(luminanceWeights[$0]) }),
              SIMD3<Float>(luminanceWeights).sum() > 0 else {
            throw ColorError("Tone curve luminance weights must be in [0, 1] with a positive Float32 sum.")
        }
        guard curves.compactMap({ $0 }).allSatisfy({ $0.behavior == behavior }) else {
            throw ColorError("Tone curve splines must use the stage's behavior version.")
        }
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try metalStatements(base: base, pointCount: nil)
    }

    /// The statements with every spline's point count read from the `uint` MSL expression `pointCount`, for a
    /// kernel that runs one curve per stage and reads its count at run time (the uber kernel); nil writes each
    /// count into the source, as `metalStatements(base:)` does.
    package func metalStatements(base: Int, pointCount: String?) throws -> (source: String, coefficients: [Float]) {
        try validate()
        let count = curves.compactMap { $0 }.reduce(luma == nil ? 0 : 3) { $0 + $1.coefficientCount }
        guard base >= 0, base <= 16_777_216 - count else {
            throw ColorError("Stage data exceeds the coefficient buffer.")
        }
        var coefficients: [Float] = []
        coefficients.reserveCapacity(count)
        var source = ""
        func emit(_ spline: MonotoneSpline, input: String, output: String) -> String {
            let statements = spline.metalStatements(base: base + coefficients.count, input: input, output: output,
                                                    pointCount: pointCount)
            coefficients += spline.metalCoefficients
            return statements
        }
        if let master {
            source += "for (uint lane = 0; lane < 3u; ++lane) {\n"
            source += emit(master, input: "v[lane]", output: "v[lane]")
            source += "}\n"
        }
        for (lane, spline) in [red, green, blue].enumerated() {
            if let spline { source += emit(spline, input: "v[\(lane)]", output: "v[\(lane)]") }
        }
        if let luma {
            let weights = base + coefficients.count
            coefficients += [Float(luminanceWeights.x), Float(luminanceWeights.y), Float(luminanceWeights.z)]
            let splineBase = base + coefficients.count
            source += """
                {
                #pragma METAL fp math_mode(safe)
                  if (curves[\(splineBase)] == 0.f) {
                    constexpr float limit = 0x1.fffffep127f;
                    float3 w = float3(curves[\(weights)], curves[\(weights + 1)], curves[\(weights + 2)]);
                    float3 weighted = v.xyz * w;
                    float rg = weighted.x + weighted.y;
                    float y = min(isinf(rg) ? (weighted.x + weighted.z) + weighted.y : rg + weighted.z, limit);
                    if (y > 0.f) {
                      float mapped;
                \(emit(luma, input: "y", output: "mapped"))
                      if (mapped != y) {
                        float gain = precise::divide(mapped, y);
                        float3 result = isfinite(gain) ? v.xyz * gain : v.xyz;
                        if (!isfinite(gain) || !all(isfinite(result)) || (gain == 0.f && mapped != 0.f)) {
                          float peak = max(max(abs(v.x), abs(v.y)), abs(v.z));
                          float targetPeak = clamp(precise::divide(mapped, precise::divide(y, peak)), -limit, limit);
                          result = precise::divide(v.xyz, float3(peak)) * targetPeak;
                        }
                        v.xyz = result;
                      }
                    }
                  }
                }

                """
        }
        return (source, coefficients)
    }
}
