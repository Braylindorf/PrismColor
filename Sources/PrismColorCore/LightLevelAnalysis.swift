/// CPU reference for HDR light levels over the active image area (CTA-861-H Annex P.1 and P.2).
public enum LightLevelAnalysis {
    public enum Input: Hashable, Sendable {
        /// Display-linear BT.2020 RGB in cd/m².
        case displayLinear
        /// Range-decoded BT.2020 R′G′B′ in nominal [0, 1] PQ code values.
        case pq
    }

    public struct FrameStatistics: Hashable, Sendable {
        /// Maximum of the per-pixel channel maxima, in cd/m².
        public let maxLightLevel: Double
        /// Mean of the per-pixel channel maxima, in cd/m².
        public let averageLightLevel: Double
        /// BT.2020 luminance counts, in 1,024 equal-width bins spanning 0...10,000 cd/m².
        public let luminanceHistogram: [Int]

        fileprivate init(maxLightLevel: Double, averageLightLevel: Double, luminanceHistogram: [Int]) {
            self.maxLightLevel = maxLightLevel
            self.averageLightLevel = averageLightLevel
            self.luminanceHistogram = luminanceHistogram
        }
    }

    public static let histogramBinCount = 1_024
    public static let histogramPeakLuminance = 10_000.0

    /// Reads tightly packed, straight Float or Double RGB pixels from left to right, top to bottom.
    /// Supply only the active image area, excluding any letterbox or pillarbox padding. Active black pixels count.
    /// Dimensions must be positive and their product must equal the sample count.
    public static func analyzeFrame<Scalar: BinaryFloatingPoint & SIMDScalar>(
        _ pixels: [SIMD3<Scalar>], width: Int, height: Int, input: Input = .displayLinear,
        behavior: VideoBehaviorVersion = .v1
    ) throws -> FrameStatistics {
        let (pixelCount, overflow) = width.multipliedReportingOverflow(by: height)
        guard width > 0, height > 0, !overflow, pixelCount == pixels.count else {
            throw ColorError("The active image dimensions must match the number of RGB pixels.")
        }

        switch behavior {
        case .v1, .v2:
            let raster = try VideoScopes.Raster(width: histogramBinCount, height: 1)
            let weights = ZoneMasks.rec2020Luminance
            var histogram = [Int](repeating: 0, count: histogramBinCount)
            var peak = 0.0
            var sum = 0.0
            for pixel in pixels {
                let red = linearChannel(Double(pixel.x), input: input)
                let green = linearChannel(Double(pixel.y), input: input)
                let blue = linearChannel(Double(pixel.z), input: input)
                let maxRGB = max(max(red, green), blue)
                peak = max(peak, maxRGB)
                sum += maxRGB

                let luminance = (weights.x * red + weights.y * green) + weights.z * blue
                if let bin = raster.bin(at: SIMD2(luminance / histogramPeakLuminance, 0), behavior: behavior) {
                    histogram[bin.x] += 1
                }
            }

            let count = Double(pixelCount)
            let average: Double
            if sum.isFinite {
                average = sum / count
            } else {
                // Finish in the same order with each maximum scaled by the peak if the direct sum overflows.
                var scaledSum = 0.0
                for pixel in pixels {
                    let red = linearChannel(Double(pixel.x), input: input)
                    let green = linearChannel(Double(pixel.y), input: input)
                    let blue = linearChannel(Double(pixel.z), input: input)
                    scaledSum += max(max(red, green), blue) / peak
                }
                average = min(scaledSum / count, 1) * peak
            }
            return FrameStatistics(maxLightLevel: peak, averageLightLevel: average, luminanceHistogram: histogram)
        }
    }

    private static func linearChannel(_ sample: Double, input: Input) -> Double {
        // Zero unphysical or undefined channels so valid channels and the active-area denominator survive.
        let nonnegative = sample.isFinite && sample > 0 ? sample : 0
        switch input {
        case .displayLinear: return nonnegative
        case .pq: return TransferFunction.pq.decode(min(nonnegative, 1))
        }
    }

    /// Accumulates frame maxima and frame averages independently, starting at zero.
    public struct ClipAccumulator: Sendable {
        public private(set) var maxLightLevel = 0.0
        public private(set) var maxFrameAverageLightLevel = 0.0

        public init() {}

        public mutating func append(_ frame: FrameStatistics) {
            maxLightLevel = max(maxLightLevel, frame.maxLightLevel)
            maxFrameAverageLightLevel = max(maxFrameAverageLightLevel, frame.averageLightLevel)
        }

        /// CTA-861-H §6.9.1 defines unsigned 16-bit fields in 1 cd/m² steps.
        /// Round toward +∞ to preserve the SEI upper-bound semantics (ITU-T H.274 §8.10).
        /// Saturate at 65,535. A zero field signals no bound.
        public var contentLightLevel: ContentLightLevel {
            ContentLightLevel(
                maxContentLightLevel: Self.code(maxLightLevel),
                maxFrameAverageLightLevel: Self.code(maxFrameAverageLightLevel))
        }

        private static func code(_ value: Double) -> UInt16 {
            UInt16(min(value.rounded(.up), Double(UInt16.max)))
        }
    }
}
