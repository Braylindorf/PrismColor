/// Per-pixel limits for straight, narrow-range BT.709 and BT.2020 non-constant-luminance signals.
/// EBU R 103 v3.0, Annex 1 (Video Signal Tolerance, Table 1 and Signal Issues) and Annex 2 (SDI range).
public struct BroadcastLegal: Sendable {
    public struct Limits<Value: Comparable & Sendable>: Sendable {
        public let nominal: ClosedRange<Value>
        /// The recommendation gives a preferred range for R′G′B′ and Y′.
        public let preferred: ClosedRange<Value>?
        public let permitted: ClosedRange<Value>

        fileprivate func classify(_ value: Value) -> Classification {
            guard permitted.contains(value) else { return .outOfPermitted }
            return preferred?.contains(value) == false ? .outOfPreferred : .legal
        }

        fileprivate func map<T: Comparable & Sendable>(_ convert: (Value) -> T) -> Limits<T> {
            func range(_ bounds: ClosedRange<Value>) -> ClosedRange<T> {
                convert(bounds.lowerBound)...convert(bounds.upperBound)
            }
            return Limits<T>(nominal: range(nominal), preferred: preferred.map(range), permitted: range(permitted))
        }
    }

    public enum Classification: UInt32, Sendable {
        case legal = 0
        case outOfPreferred = 1
        case outOfPermitted = 2
    }

    /// Results in input order, R′G′B′ or Y′CbCr as indicated by the classifier.
    public struct Components: Equatable, Sendable {
        public let x, y, z: Classification

        /// A pixel exceeds the R 103 tolerance if any measured component exceeds its preferred bounds.
        /// For Cb and Cr the total SDI bounds apply.
        public var hasExcursion: Bool { x != .legal || y != .legal || z != .legal }
    }

    public let bitDepth: Int
    public let matrix: CICPMatrixCoefficients
    public let behavior: VideoBehaviorVersion
    public let rgbAndLumaCodes, chromaCodes: Limits<Int>
    public let rgbAndLumaSignal, chromaSignal: Limits<Double>
    private let yCbCr: YCbCr

    public init(bitDepth: Int, matrix: CICPMatrixCoefficients, behavior: VideoBehaviorVersion = .v1) throws {
        let preferred, permitted: ClosedRange<Int>
        switch (behavior, bitDepth) {
        case (.v1, 8), (.v2, 8): (preferred, permitted) = (5...246, 1...254)
        case (.v1, 10), (.v2, 10): (preferred, permitted) = (20...984, 4...1019)
        case (.v1, 12), (.v2, 12): (preferred, permitted) = (80...3936, 16...4079)
        case (.v1, _), (.v2, _): throw ColorError("Broadcast legal checks require 8-, 10- or 12-bit video.")
        }
        guard matrix == .bt709 || matrix == .bt2020NonConstant else {
            throw ColorError("Broadcast legal checks require a BT.709 or BT.2020 non-constant-luminance matrix.")
        }
        let range = try VideoRangeTransform(range: .narrow, packing: .native(bits: bitDepth), behavior: behavior)
        let nominalLow = try range.quantize(SIMD3(0, -0.5, -0.5))
        let nominalHigh = try range.quantize(SIMD3(1, 0.5, 0.5))
        let maximum = Double((1 << bitDepth) - 1)
        self.bitDepth = bitDepth
        self.matrix = matrix
        self.behavior = behavior
        yCbCr = try YCbCr(matrix: matrix, behavior: behavior)
        rgbAndLumaCodes = Limits(nominal: nominalLow.x...nominalHigh.x, preferred: preferred, permitted: permitted)
        // Annex 2's SDI reservation applies to all components. Table 1 gives Cb and Cr no preferred bounds.
        chromaCodes = Limits(nominal: nominalLow.y...nominalHigh.y, preferred: nil, permitted: permitted)
        rgbAndLumaSignal = rgbAndLumaCodes.map { range.decode(SIMD3(repeating: Double($0) / maximum)).x }
        chromaSignal = chromaCodes.map { range.decode(SIMD3(repeating: Double($0) / maximum)).y }
    }

    /// Classify straight, range-decoded R′G′B′ in Double. Bounds are inclusive, and nonfinite values exceed them.
    public func classifyRGB(_ rgb: SIMD3<Double>) -> Components {
        Components(x: rgbAndLumaSignal.classify(rgb.x), y: rgbAndLumaSignal.classify(rgb.y),
                   z: rgbAndLumaSignal.classify(rgb.z))
    }

    /// Classify the range-decoded Y′, Cb and Cr amplitudes in Double.
    public func classifyYCbCr(_ signal: SIMD3<Double>) -> Components {
        Components(x: rgbAndLumaSignal.classify(signal.x), y: chromaSignal.classify(signal.y),
                   z: chromaSignal.classify(signal.z))
    }

    /// De-matrix range-decoded Y′CbCr and classify the resulting R′G′B′. `hasExcursion` flags a gamut error.
    /// R 103's recommended spatial filtering, active-picture mask and greater-than-1% reporting rule
    /// apply at the image level.
    public func classifyGamut(_ signal: SIMD3<Double>) -> Components {
        // Neutral chroma yields Y′ on every RGB component, including at an exact threshold.
        let rgb = signal.y == 0 && signal.z == 0 ? SIMD3(repeating: signal.x) : yCbCr.decode(signal)
        return classifyRGB(rgb)
    }

    /// Classify unpacked integer R′G′B′ codes directly.
    public func classifyRGBCodes(_ codes: SIMD3<Int>) -> Components {
        Components(x: rgbAndLumaCodes.classify(codes.x), y: rgbAndLumaCodes.classify(codes.y),
                   z: rgbAndLumaCodes.classify(codes.z))
    }

    /// Classify unpacked integer Y′CbCr codes directly.
    public func classifyYCbCrCodes(_ codes: SIMD3<Int>) -> Components {
        Components(x: rgbAndLumaCodes.classify(codes.x), y: chromaCodes.classify(codes.y),
                   z: chromaCodes.classify(codes.z))
    }

    package enum Layout: Sendable { case rgb, yCbCr }
    package enum Units: Sendable { case signal, codes }

    /// The matrix stage for a gamut check on decoded Y′CbCr. Replicate Y′ on neutral input to preserve
    /// its value exactly. Use the RGB classifier on the resulting samples.
    package var gamutDecodeStage: TransformStage { yCbCr.decodeStage() }

    /// Classify a `float3` into a `uint3` lvalue. Unpacked codes through 12 bits are exact in Float.
    /// In signal units an endpoint is represented by its nearest Float; both Float endpoints are inclusive.
    package func metalClassification(
        base: Int, input: String, output: String, layout: Layout, units: Units
    ) -> (source: String, coefficients: [Float]) {
        let rgb, chroma: Limits<Float>
        switch units {
        case .signal:
            (rgb, chroma) = (rgbAndLumaSignal.map(Float.init), chromaSignal.map(Float.init))
        case .codes:
            (rgb, chroma) = (rgbAndLumaCodes.map(Float.init), chromaCodes.map(Float.init))
        }
        let difference = layout == .rgb ? rgb : chroma
        let coefficients = [rgb, difference, difference].flatMap { limits -> [Float] in
            let preferred = limits.preferred ?? limits.permitted
            return [limits.permitted.lowerBound, limits.permitted.upperBound,
                    preferred.lowerBound, preferred.upperBound]
        }
        let source = """
            { float3 legalSample = \(input);
              for (uint lane = 0u; lane < 3u; ++lane) {
                  device const float* bounds = curves + \(base) + 4u * lane;
                  float x = legalSample[lane];
                  \(output)[lane] = !(x >= bounds[0] && x <= bounds[1]) ? \(Classification.outOfPermitted.rawValue)u
                      : !(x >= bounds[2] && x <= bounds[3]) ? \(Classification.outOfPreferred.rawValue)u
                      : \(Classification.legal.rawValue)u;
              }
            }

            """
        return (source, coefficients)
    }
}

/// An optional per-component soft legalizer for straight, range-decoded R′G′B′. The two knees are
/// the preferred bounds, inclusive, so the entire preferred interval passes through bit for bit.
/// Outside a knee, the distance from the permitted edge is `w / (1 + d / w)`, where `w` is the
/// distance from that edge to its knee and `d` is the distance of the input past the knee.
public struct BroadcastLegalizer: Sendable {
    public let behavior: VideoBehaviorVersion
    public let knee, permitted: ClosedRange<Double>

    public init(_ limits: BroadcastLegal) {
        behavior = limits.behavior
        knee = limits.rgbAndLumaSignal.preferred ?? limits.rgbAndLumaSignal.nominal
        permitted = limits.rgbAndLumaSignal.permitted
    }

    /// NaN passes through. Infinite excursions map to the corresponding permitted endpoint.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        func channel(_ x: Double) -> Double {
            soften(x, lowKnee: knee.lowerBound, highKnee: knee.upperBound,
                   lowEdge: permitted.lowerBound, highEdge: permitted.upperBound)
        }
        return SIMD3(channel(rgb.x), channel(rgb.y), channel(rgb.z))
    }

    private func soften<S: CurveScalar>(_ x: S, lowKnee: S, highKnee: S, lowEdge: S, highEdge: S) -> S {
        switch behavior {
        case .v1, .v2:
            let lowWidth = lowKnee - lowEdge, highWidth = highEdge - highKnee
            return S.below(x, lowKnee, {
                lowEdge + lowWidth / (S(1) + (lowKnee - x) / lowWidth)
            }, {
                S.below(highKnee, x, {
                    highEdge - highWidth / (S(1) + (x - highKnee) / highWidth)
                }, { x })
            })
        }
    }
}

extension BroadcastLegalizer: AnalyticStage {
    package func validate() throws {} // The validated broadcast limits always give positive shoulders.

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        let result = soften(ShaderScalar("v[lane]"), lowKnee: ShaderScalar("bounds[0]"),
                            highKnee: ShaderScalar("bounds[1]"), lowEdge: ShaderScalar("bounds[2]"),
                            highEdge: ShaderScalar("bounds[3]"))
        // The nearest Float to a permitted edge can round outward. Round inward so the legalizer's
        // result is within the Double interval even when the shoulder saturates at that Float.
        let lower = Float(permitted.lowerBound), upper = Float(permitted.upperBound)
        let lowEdge = Double(lower) < permitted.lowerBound ? lower.nextUp : lower
        let highEdge = Double(upper) > permitted.upperBound ? upper.nextDown : upper
        return ("""
            { device const float* bounds = curves + \(base);
              for (uint lane = 0u; lane < 3u; ++lane) v[lane] = \(result.source);
            }

            """, [Float(knee.lowerBound), Float(knee.upperBound), lowEdge, highEdge])
    }
}
