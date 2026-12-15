import Foundation
import simd

// MARK: - BT.2390 EETF

/// The PQ display-mapping EETF of Report ITU-R BT.2390, whose steps Report ITU-R BT.2408-9 (03/2026), Annex 5
/// "Displaying PQ – calculating the EETF", defines (Report ITU-R BT.2390-12 §5.4 refers display mapping
/// there). It maps content mastered between `sourceBlack` and `sourcePeak` to a display between
/// `targetBlack` and `targetPeak`, HDR to SDR or HDR to a lower-peak HDR display.
///
/// Input and output are display-linear RGB in absolute cd/m² (the PQ EOTF's output), on BT.2020 primaries.
/// The EETF runs on maxRGB (Annex 5 option 5): M1 = max(R, G, B) of the input with negative channels set to
/// zero, M2 = EOTF_PQ(EETF(EOTF_PQ⁻¹(M1))), and the output is (R, G, B) × M2 / M1, so chromaticity is kept
/// and the result stays in the target color volume (Table A5-1). A sample with no positive channel maps to
/// the neutral target black. With a black lift (b = minLum > 0) the source peak maps to the Step 3 value
/// maxLum + b(1 − maxLum)⁴, slightly above the target peak. Evaluated with `behavior`.
public struct BT2390ToneMap: Hashable, Sendable {
    /// Mastering display black LB and peak LW, in cd/m².
    public let sourceBlack, sourcePeak: Double
    /// Target display black Lmin (including ambient) and peak Lmax, in cd/m².
    public let targetBlack, targetPeak: Double
    public let behavior: VideoBehaviorVersion
    /// Annex 5 constants in the mastering-normalized PQ domain.
    private let sourceBlackSignal, signalRange, minLum, maxLum, kneeStart: Double

    /// Throws unless 0 ≤ LB < LW ≤ 10 000, 0 ≤ Lmin < Lmax ≤ 10 000, the knee start KS = 1.5 maxLum − 0.5 is
    /// at least 0 (so the 1:1 region exists) and the black lift b = minLum is below 0.25 (so the lifted
    /// curve E2 + b(1 − E2)⁴ stays increasing). A target peak at or above the source peak gives no knee.
    public init(
        sourceBlack: Double = 0, sourcePeak: Double, targetBlack: Double = 0, targetPeak: Double,
        behavior: VideoBehaviorVersion = .v1
    ) throws {
        guard [sourceBlack, sourcePeak, targetBlack, targetPeak].allSatisfy(\.isFinite),
            sourceBlack >= 0, sourceBlack < sourcePeak, sourcePeak <= 10000,
            targetBlack >= 0, targetBlack < targetPeak, targetPeak <= 10000
        else { throw ColorError("Invalid BT.2390 EETF luminances.", reason: .unsupportedConversion) }
        let pq = TransferFunction.pq
        switch behavior {
        case .v1, .v2:
            // BT.2408-9 Annex 5, Step 1 normalization and the minLum and maxLum definitions, then Step 2.
            sourceBlackSignal = pq.encode(sourceBlack)
            signalRange = pq.encode(sourcePeak) - sourceBlackSignal
            minLum = (pq.encode(targetBlack) - sourceBlackSignal) / signalRange
            maxLum = (pq.encode(targetPeak) - sourceBlackSignal) / signalRange
            kneeStart = 1.5 * maxLum - 0.5
        }
        self.sourceBlack = sourceBlack
        self.sourcePeak = sourcePeak
        self.targetBlack = targetBlack
        self.targetPeak = targetPeak
        self.behavior = behavior
        try check()
    }

    private func check() throws {
        guard signalRange > 0, kneeStart >= 0, minLum < 0.25, minLum.isFinite, maxLum.isFinite else {
            throw ColorError(
                "The BT.2390 EETF needs KS ≥ 0 and a black lift below 0.25 in normalized PQ.",
                reason: .unsupportedConversion)
        }
    }

    /// The CPU `Double` reference on display-linear RGB in cd/m².
    public func apply(_ rgb: SIMD3<Double>) -> SIMD3<Double> { evaluate(rgb) }

    /// The EETF on one luminance in cd/m² (M1 → M2).
    public func luminance(_ value: Double) -> Double {
        let e1 = normalized(value)
        return pqLuminance(lifted(knee(e1, parameter: kneeParameter(e1))))
    }

    /// Step 1: E1, clamped to [0, 1]. Annex 5 defines the curve on that interval; below the source black the
    /// stage holds the target black and above the source peak it holds the curve's end point.
    func normalized<S: CurveScalar>(_ m: S) -> S {
        Self.normalized(m, black: S(sourceBlackSignal), range: S(signalRange))
    }

    private static func normalized<S: CurveScalar>(_ m: S, black: S, range: S) -> S {
        let signal = TransferFunction.pq.evaluate(m, inverse: true)
        return S.clamp((signal - black) / range, S(0), S(1))
    }

    /// T[E1] = (E1 − KS) / (1 − KS) for the Step 4 Hermite spline. Unused without a knee.
    func kneeParameter<S: CurveScalar>(_ e1: S) -> S {
        kneeStart < 1 ? (e1 - S(kneeStart)) / S(1 - kneeStart) : S(0)
    }

    /// Steps 3 and 4: E2 = E1 below KS and P[E1] from KS to 1.
    func knee<S: CurveScalar>(_ e1: S, parameter t: S) -> S {
        guard kneeStart < 1 else { return e1 }
        return Self.knee(e1, parameter: t, start: S(kneeStart), span: S(1 - kneeStart), peak: S(maxLum))
    }

    private static func knee<S: CurveScalar>(_ e1: S, parameter t: S, start: S, span: S, peak: S) -> S {
        let t2 = t * t
        let t3 = t2 * t
        let spline =
            (S(2) * t3 - S(3) * t2 + S(1)) * start + (t3 - S(2) * t2 + t) * span
            + (S(-2) * t3 + S(3) * t2) * peak
        return S.below(e1, start, { e1 }, { spline })
    }

    /// Step 3 black lift E3 = E2 + b(1 − E2)⁴ with b = minLum, then Step 5 denormalization to E4.
    func lifted<S: CurveScalar>(_ e2: S) -> S {
        Self.lifted(e2, lift: S(minLum), range: S(signalRange), black: S(sourceBlackSignal))
    }

    private static func lifted<S: CurveScalar>(_ e2: S, lift: S, range: S, black: S) -> S {
        let q = S(1) - e2
        let e3 = e2 + lift * ((q * q) * (q * q))
        return e3 * range + black
    }

    /// The PQ EOTF of E4, in cd/m².
    func pqLuminance<S: CurveScalar>(_ e4: S) -> S { TransferFunction.pq.evaluate(e4, inverse: false) }

    /// maxRGB: M1 of the nonnegative channels.
    func maxRGB<S: CurveScalar>(_ c: (S, S, S)) -> S { S.maximum(S.maximum(c.0, c.1), c.2) }

    /// One output channel: C × M2 / M1, or M2 when M1 is not positive.
    func scaled<S: CurveScalar>(_ c: S, max m: S, mapped m2: S) -> S {
        S.below(S(0), m, { c / m * m2 }, { m2 })
    }
}

extension BT2390ToneMap: AnalyticStage {
    package func validate() throws { try check() }

    package func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let c = simd_max(rgb, .zero)
        let m = maxRGB((c.x, c.y, c.z))
        let m2 = luminance(m)
        return SIMD3(scaled(c.x, max: m, mapped: m2), scaled(c.y, max: m, mapped: m2), scaled(c.z, max: m, mapped: m2))
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try check()
        typealias S = ShaderScalar
        let c = (S("c.x"), S("c.y"), S("c.z"))
        let m = S("m"), e1 = S("e1"), e2 = S("e2"), e4 = S("e4"), m2 = S("m2")
        let black = S("params[0]"), range = S("params[1]"), lift = S("params[2]")
        let peak = S("params[3]"), start = S("params[4]"), span = S("params[5]")
        let knee = Self.knee(e1, parameter: S("t"), start: start, span: span, peak: peak)
        let source = """
            { device const float* params = curves + \(base);
              float3 c = max(v.xyz, 0.f);
              float m = \(maxRGB(c).source);
              float e1 = \(Self.normalized(m, black: black, range: range).source);
              float e2 = e1;
              if (\(span.source) > 0.f) {
                  float t = \(((e1 - start) / span).source);
                  e2 = \(knee.source);
              }
              float e4 = \(Self.lifted(e2, lift: lift, range: range, black: black).source);
              float m2 = \(pqLuminance(e4).source);
              v.xyz = float3(\(scaled(c.0, max: m, mapped: m2).source), \(scaled(c.1, max: m, mapped: m2).source), \
            \(scaled(c.2, max: m, mapped: m2).source)); }

            """
        return (source, [sourceBlackSignal, signalRange, minLum, maxLum, kneeStart, 1 - kneeStart].map(Float.init))
    }
}

// MARK: - BT.2408 graphics white

/// Report ITU-R BT.2408-9 (03/2026) levels for placing SDR graphics and content on HDR timelines.
public enum BT2408 {
    /// HDR Reference White and Graphics White, in cd/m² on a PQ reference display or a 1 000 cd/m² HLG
    /// display: §2.1 and Table 1 (203 cd/m², 58 %PQ, 75 %HLG).
    public static func graphicsWhite(behavior: VideoBehaviorVersion = .v1) -> Double {
        switch behavior {
        case .v1, .v2: 203
        }
    }

    /// The nominal HLG signal of Graphics White, Table 1 (75 %HLG).
    public static func graphicsWhiteHLGSignal(behavior: VideoBehaviorVersion = .v1) -> Double {
        switch behavior {
        case .v1, .v2: 0.75
        }
    }

    /// SDR display light relative to SDR white (1.0 = SDR peak white, the BT.1886 EOTF's normalized output)
    /// as PQ display light in cd/m²: the §5.1.2 display-referred direct mapping with linear scaling, which
    /// puts SDR white at Graphics White (scaling 2.03 for a 100 cd/m² SDR display), without OOTF adjustment.
    public static func pqDisplayLight(fromSDR rgb: SIMD3<Double>, behavior: VideoBehaviorVersion = .v1)
        -> SIMD3<Double>
    {
        rgb * graphicsWhite(behavior: behavior)
    }

    /// SDR display light relative to SDR white as relative HLG scene light: §5.1.3.1 display-referred mapping
    /// without OOTF adjustment. The light is scaled to Graphics White on a 1 000 cd/m² HLG display (gain 0.203
    /// of its peak, §5.1.3.3) and passed through the inverse BT.2100 HLG OOTF for that display (system gamma
    /// 1.2), so SDR white reaches 75 %HLG after the HLG OETF.
    public static func hlgSceneLight(fromSDRDisplay rgb: SIMD3<Double>, behavior: VideoBehaviorVersion = .v1)
        -> SIMD3<Double>
    {
        let peak = 1000.0
        let gamma = HLGDisplay.systemGamma(peak: peak, behavior: behavior) ?? 1.2
        return HLGDisplay.scene(pqDisplayLight(fromSDR: rgb, behavior: behavior), peak: peak, gamma: gamma)
    }

    /// SDR scene light relative to SDR white (E = E′², the approximate inverse SDR OETF of §5.1.4) as relative
    /// HLG scene light: §5.1.4.1 scene-referred mapping with Gain = OETF_HLG⁻¹(0.75) / OETF_SDR⁻¹(1.0), which
    /// the Report rounds to 0.265.
    public static func hlgSceneLight(fromSDRScene rgb: SIMD3<Double>, behavior: VideoBehaviorVersion = .v1)
        -> SIMD3<Double>
    {
        rgb * TransferFunction.hlg.decode(graphicsWhiteHLGSignal(behavior: behavior))
    }
}

// MARK: - Prism Filmic

/// Prism Filmic, PrismColor's own filmic view transform, defined in `docs/rendering.md` ("Prism Filmic").
///
/// Input is scene-linear BT.2020 RGB (D65) with 0.18 at mid gray and 1.0 at diffuse white. Output is
/// display-linear BT.2020 RGB in cd/m², each channel in [0, `peak`]. The transform is an inset matrix, a log2
/// shaper over [`blackExposure`, `peakExposure`] stops around 0.18, a sigmoid per channel, an outset matrix
/// and a clip to [0, `peak`]. It reaches `peak` exactly at `peakExposure` and display black exactly at
/// `blackExposure`.
public struct PrismFilmic: Hashable, Sendable {
    /// Display peak P in cd/m².
    public let peak: Double
    /// Display luminance of scene mid gray 0.18, in cd/m².
    public let midGray: Double
    /// The power γ of the mid-tone power law Y = midGray · (x / 0.18)^γ before the toe offset.
    public let contrast: Double
    /// Toe: stops below mid gray where display black is reached.
    public let blackExposure: Double
    /// Shoulder: stops above mid gray where the roll-off starts.
    public let shoulderExposure: Double
    /// Stops above mid gray where the display peak is reached.
    public let peakExposure: Double
    /// Fraction of the way each BT.2020 primary moves toward D65 in CIE 1931 xy for the inset and outset
    /// primaries.
    public let inset, outset: Double
    public let behavior: VideoBehaviorVersion

    private let insetRows, outsetRows: [SIMD3<Double>]
    private let blackLog2, inverseRange, shoulderPosition, toeScale, toeRate, shoulderStops, shoulderPower: Double

    /// Throws unless every value is finite, 0 < midGray < peak ≤ 10 000, 0 < contrast ≤ 4,
    /// blackExposure < 0 ≤ shoulderExposure < peakExposure, the shoulder starts below the peak, the shoulder
    /// power is above 1 (the roll-off compresses and meets the peak with zero slope), contrast ×
    /// (peakExposure − blackExposure) ≤ 64, 0 ≤ inset, outset ≤ 0.9, and peak and mid gray are normal `Float`
    /// values.
    public init(
        peak: Double, midGray: Double, contrast: Double, blackExposure: Double, shoulderExposure: Double,
        peakExposure: Double, inset: Double, outset: Double, behavior: VideoBehaviorVersion = .v1
    ) throws {
        let values = [peak, midGray, contrast, blackExposure, shoulderExposure, peakExposure, inset, outset]
        guard values.allSatisfy(\.isFinite), peak <= 10000, midGray > 0, midGray < peak, contrast > 0,
            contrast <= 4, blackExposure < 0, shoulderExposure >= 0, shoulderExposure < peakExposure,
            contrast * (peakExposure - blackExposure) <= 64, (0...0.9).contains(inset), (0...0.9).contains(outset),
            // The Metal stage carries peak and mid gray as Float coefficients.
            Float(peak).isNormal, Float(midGray).isNormal
        else { throw ColorError("Invalid Prism Filmic parameters.", reason: .unsupportedConversion) }
        self.peak = peak
        self.midGray = midGray
        self.contrast = contrast
        self.blackExposure = blackExposure
        self.shoulderExposure = shoulderExposure
        self.peakExposure = peakExposure
        self.inset = inset
        self.outset = outset
        self.behavior = behavior
        switch behavior {
        case .v1, .v2:
            let range = peakExposure - blackExposure
            blackLog2 = log2(0.18) + blackExposure
            inverseRange = 1 / range
            shoulderPosition = (shoulderExposure - blackExposure) / range
            // Toe and mid-tones: S(u) = toeScale · (2^(toeRate · u) − 1), so S(0) = 0 and S(u_g) = midGray / P.
            toeRate = contrast * range
            toeScale = midGray / peak / (exp2(-contrast * blackExposure) - 1)
            let shoulderStart = toeScale * (exp2(toeRate * shoulderPosition) - 1)
            // Shoulder: S(u) = 2^(−Δ · w^s) with w = (1 − u) / (1 − u_s); s matches the log-log slope at u_s.
            shoulderStops = -log2(shoulderStart)
            let slope = contrast / (1 - exp2(contrast * (blackExposure - shoulderExposure)))
            shoulderPower = slope * (peakExposure - shoulderExposure) / shoulderStops
            let inward = Self.insetMatrix(inset)
            let outward = Self.insetMatrix(outset).inverse
            insetRows = (0..<3).map { inward.transpose[$0] }
            outsetRows = (0..<3).map { outward.transpose[$0] }
        }
        try check()
    }

    private func check() throws {
        guard shoulderStops > 0, shoulderPower > 1, shoulderPower.isFinite, toeScale.isFinite, toeScale > 0,
            (insetRows + outsetRows).allSatisfy({ simd_reduce_max(simd_abs($0)).isFinite })
        else {
            throw ColorError(
                "Prism Filmic needs a shoulder that starts below the peak and compresses toward it.",
                reason: .unsupportedConversion)
        }
    }

    /// The SDR preset for a 100 cd/m² display, evaluated with `behavior`. Mid gray and contrast are the
    /// level and log-log slope of the reference SDR chain at 0.18: the BT.709-6 OETF followed by the BT.1886
    /// zero-black EOTF (exponent 2.4) on a 100 cd/m² display.
    public static func sdr(behavior: VideoBehaviorVersion = .v1) -> PrismFilmic {
        switch behavior {
        case .v1, .v2:
            // ITU-R BT.709-6 Table 1 item 1.2: V = 1.099 L^0.45 − 0.099. BT.1886: L = V^2.4.
            let encoded = 1.099 * pow(0.18, 0.45) - 0.099
            let slope = 2.4 * 0.45 * 1.099 * pow(0.18, 0.45) / encoded
            return preset(
                peak: 100, midGray: 100 * pow(encoded, 2.4), contrast: slope, blackExposure: -12,
                shoulderExposure: 1, peakExposure: 6.5, behavior: behavior)
        }
    }

    /// The HDR preset for a display of `peak` cd/m² (PQ or HLG), evaluated with `behavior`: contrast 1.2,
    /// the BT.2100 HLG system gamma at 1 000 cd/m², diffuse white 1.0 at BT.2408 Graphics White (203 cd/m²)
    /// and mid gray at 203 × 0.18^1.2 cd/m², so grey card and reference white land on BT.2408-9 Table 1's
    /// levels. The shoulder starts at diffuse white and reaches the peak 7 stops above it. Throws unless the
    /// peak is finite and from 400 through 10 000 cd/m².
    public static func hdr(peak: Double = 1000, behavior: VideoBehaviorVersion = .v1) throws -> PrismFilmic {
        guard peak.isFinite, (400...10000).contains(peak) else {
            throw ColorError("The Prism Filmic HDR preset needs a peak from 400 through 10 000 cd/m².")
        }
        switch behavior {
        case .v1, .v2:
            let contrast = 1.2
            let white = -log2(0.18)
            return try PrismFilmic(
                peak: peak, midGray: BT2408.graphicsWhite(behavior: behavior) * pow(0.18, contrast),
                contrast: contrast, blackExposure: -12, shoulderExposure: white, peakExposure: white + 7,
                inset: 0.3, outset: 0.3, behavior: behavior)
        }
    }

    private static func preset(
        peak: Double, midGray: Double, contrast: Double, blackExposure: Double, shoulderExposure: Double,
        peakExposure: Double, behavior: VideoBehaviorVersion
    ) -> PrismFilmic {
        // The SDR preset's values satisfy every check; a failure here is a programming error caught by tests.
        do {
            return try PrismFilmic(
                peak: peak, midGray: midGray, contrast: contrast, blackExposure: blackExposure,
                shoulderExposure: shoulderExposure, peakExposure: peakExposure, inset: 0.3, outset: 0.3,
                behavior: behavior)
        } catch { preconditionFailure("Prism Filmic preset parameters are invalid.") }
    }

    /// RGB on the inset primaries to BT.2020 RGB: each primary moves `amount` of the way toward D65 in CIE
    /// 1931 xy. Applied to BT.2020 values it pulls them toward white and keeps white at (1, 1, 1).
    static func insetMatrix(_ amount: Double) -> simd_double3x3 {
        // ITU-R BT.2100-3 Table 2 primaries and D65 white.
        let white = Chromaticity(0.3127, 0.3290)
        let primaries = [Chromaticity(0.708, 0.292), Chromaticity(0.170, 0.797), Chromaticity(0.131, 0.046)]
        func npm(_ p: [Chromaticity]) -> simd_double3x3 {
            let m = simd_double3x3(columns: (p[0].xyz(), p[1].xyz(), p[2].xyz()))
            return m * simd_double3x3(diagonal: m.inverse * white.xyz())
        }
        let moved = primaries.map {
            Chromaticity(white.x + (1 - amount) * ($0.x - white.x), white.y + (1 - amount) * ($0.y - white.y))
        }
        return npm(primaries).inverse * npm(moved)
    }

    /// The CPU `Double` reference on scene-linear BT.2020 RGB, returning display-linear cd/m².
    public func apply(_ rgb: SIMD3<Double>) -> SIMD3<Double> { evaluate(rgb) }

    /// The neutral tone curve: display luminance in cd/m² for scene-linear `value` on all three channels.
    public func toneCurve(_ value: Double) -> Double { peak * sigmoid(shaper(value)) }

    func matrix<S: CurveScalar>(_ rows: [SIMD3<Double>], _ v: (S, S, S)) -> (S, S, S) {
        func row(_ r: SIMD3<Double>) -> S { Self.matrixRow((S(r.x), S(r.y), S(r.z)), v) }
        return (row(rows[0]), row(rows[1]), row(rows[2]))
    }

    private static func matrixRow<S: CurveScalar>(_ row: (S, S, S), _ v: (S, S, S)) -> S {
        row.0 * v.0 + row.1 * v.1 + row.2 * v.2
    }

    /// The log2 shaper u = clamp((log2(x / 0.18) − blackExposure) / (peakExposure − blackExposure), 0, 1).
    func shaper<S: CurveScalar>(_ x: S) -> S {
        Self.shaper(x, floor: S(exp2(blackLog2)), blackLog2: S(blackLog2), inverseRange: S(inverseRange))
    }

    private static func shaper<S: CurveScalar>(_ x: S, floor: S, blackLog2: S, inverseRange: S) -> S {
        S.clamp((S.logTwo(S.maximum(x, floor)) - blackLog2) * inverseRange, S(0), S(1))
    }

    /// The sigmoid S(u) in [0, 1], display-linear relative to the peak.
    func sigmoid<S: CurveScalar>(_ u: S) -> S {
        Self.sigmoid(u, position: S(shoulderPosition), span: S(1 - shoulderPosition),
                     toeScale: S(toeScale), toeRate: S(toeRate), negativeStops: S(-shoulderStops), power: S(shoulderPower))
    }

    private static func sigmoid<S: CurveScalar>(
        _ u: S, position: S, span: S, toeScale: S, toeRate: S, negativeStops: S, power: S
    ) -> S {
        S.below(
            u, position, { toeScale * (S.expTwo(toeRate * u) - S(1)) },
            {
                let w = (S(1) - u) / span
                return S.expTwo(negativeStops * S.power(w, power))
            })
    }

    /// The outset matrix and the clip, scaled to cd/m².
    func output<S: CurveScalar>(_ v: (S, S, S)) -> (S, S, S) {
        let o = matrix(outsetRows, v)
        return (Self.clip(o.0, peak: S(peak)), Self.clip(o.1, peak: S(peak)), Self.clip(o.2, peak: S(peak)))
    }

    private static func clip<S: CurveScalar>(_ x: S, peak: S) -> S {
        S.clamp(x, S(0), S(1)) * peak
    }
}

extension PrismFilmic: AnalyticStage {
    package func validate() throws { try check() }

    package func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let p = matrix(insetRows, (rgb.x, rgb.y, rgb.z))
        let o = output((sigmoid(shaper(p.0)), sigmoid(shaper(p.1)), sigmoid(shaper(p.2))))
        return SIMD3(o.0, o.1, o.2)
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try check()
        typealias S = ShaderScalar
        func coefficient(_ index: Int) -> S { S("params[\(index)]") }
        func row(_ index: Int, _ v: String) -> S {
            Self.matrixRow((coefficient(index), coefficient(index + 1), coefficient(index + 2)),
                           (S("\(v).x"), S("\(v).y"), S("\(v).z")))
        }
        let inset = stride(from: 0, to: 9, by: 3).map { row($0, "v").source }
        let shaper = ["p.x", "p.y", "p.z"].map {
            Self.shaper(S($0), floor: coefficient(18), blackLog2: coefficient(19), inverseRange: coefficient(20)).source
        }
        let sigmoid = ["u.x", "u.y", "u.z"].map {
            Self.sigmoid(S($0), position: coefficient(21), span: coefficient(22),
                         toeScale: coefficient(23), toeRate: coefficient(24),
                         negativeStops: coefficient(25), power: coefficient(26)).source
        }
        let output = stride(from: 9, to: 18, by: 3).map { Self.clip(row($0, "s"), peak: coefficient(27)).source }
        let source = """
            { device const float* params = curves + \(base);
              float3 p = float3(\(inset.joined(separator: ", ")));
              float3 u = float3(\(shaper.joined(separator: ", ")));
              float3 s = float3(\(sigmoid.joined(separator: ", ")));
              v.xyz = float3(\(output.joined(separator: ", "))); }

            """
        let matrices = (insetRows + outsetRows).flatMap { [$0.x, $0.y, $0.z] }
        let curve = [exp2(blackLog2), blackLog2, inverseRange, shoulderPosition, 1 - shoulderPosition,
                     toeScale, toeRate, -shoulderStops, shoulderPower, peak]
        return (source, (matrices + curve).map(Float.init))
    }
}
