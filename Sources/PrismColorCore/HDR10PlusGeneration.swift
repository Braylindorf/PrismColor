/// Generates a single full-picture, ApplicationVersion 1 statistics set from one frame.
public enum HDR10PlusGeneration {
    /// Supply tightly packed, straight BT.2020 RGB in row-major order, covering the active image area.
    /// A display-linear sample is in cd/m². A PQ sample is a range-decoded code value.
    /// The target display maximum is an integer number of cd/m², as in CTA-861-H Table 170.
    public static func frame<Scalar: BinaryFloatingPoint & SIMDScalar>(
        _ pixels: [SIMD3<Scalar>], width: Int, height: Int, input: LightLevelAnalysis.Input = .displayLinear,
        targetedDisplayMaximumLuminance: UInt32
    ) throws -> HDR10Plus {
        let (count, overflow) = width.multipliedReportingOverflow(by: height)
        guard !overflow, count == pixels.count else {
            throw ColorError("HDR10+ active image dimensions must match the number of RGB pixels.")
        }
        return try frame(width: width, height: height, input: input,
                         targetedDisplayMaximumLuminance: targetedDisplayMaximumLuminance) { x, y in
            pixels[y * width + x]
        }
    }

    // Shares the operation and fold order with the staged Metal texture path.
    package static func frame<Scalar: BinaryFloatingPoint & SIMDScalar>(
        width: Int, height: Int, input: LightLevelAnalysis.Input, targetedDisplayMaximumLuminance: UInt32,
        pixel: (Int, Int) -> SIMD3<Scalar>
    ) throws -> HDR10Plus {
        let (count, overflow) = width.multipliedReportingOverflow(by: height)
        guard width > 0, height > 0, !overflow, targetedDisplayMaximumLuminance <= 10_000 else {
            throw ColorError("Invalid HDR10+ active image dimensions or target display luminance.")
        }

        // A monotone rounding operation commutes with selecting an order statistic.
        // Binning at the wire precision preserves the percentile code without storing the pixels.
        var histogram = [Int](repeating: 0, count: 100_001)
        var peak = SIMD3<Double>.zero
        var maxRGBSum = 0.0
        for y in 0..<height {
            for x in 0..<width {
                let sample = pixel(x, y)
                let red = channel(Double(sample.x), input: input)
                let green = channel(Double(sample.y), input: input)
                let blue = channel(Double(sample.z), input: input)
                let maxRGB = max(red, green, blue)
                peak = SIMD3(max(peak.x, red), max(peak.y, green), max(peak.z, blue))
                maxRGBSum += maxRGB
                histogram[Int(code(maxRGB))] += 1
            }
        }

        var bin = 0
        var cumulative = histogram[0]
        var distribution: [HDR10Plus.DistributionPoint] = []
        for index in HDR10Plus.distributionIndices {
            let value: UInt32
            switch index {
            // ST 2094-40 §8.5.4 gives these two indices marker values.
            case 5: value = 0
            case 10: value = 255
            default:
                let numerator = index == 99 ? 9_998 : Int(index) * 100
                let denominator = 10_000
                // Exact ceil(count * numerator / denominator) without overflowing Int.
                let rank = count / denominator * numerator
                    + (count % denominator * numerator + denominator - 1) / denominator
                while cumulative < rank {
                    bin += 1
                    cumulative += histogram[bin]
                }
                value = UInt32(bin)
            }
            distribution.append(.init(percentage: index, value: value))
        }

        let window = HDR10Plus.Window(maxSCL: SIMD3(code(peak.x), code(peak.y), code(peak.z)),
                                      averageMaxRGB: code(maxRGBSum / Double(count)), distribution: distribution)
        return try HDR10Plus(targetedDisplayMaximumLuminanceCode: targetedDisplayMaximumLuminance,
                             windows: [window])
    }

    private static func channel(_ sample: Double, input: LightLevelAnalysis.Input) -> Double {
        // Match LightLevelAnalysis's treatment of negative and nonfinite inputs.
        let nonnegative = sample.isFinite && sample > 0 ? sample : 0
        switch input {
        case .displayLinear: return min(nonnegative, 10_000)
        case .pq: return min(TransferFunction.pq.decode(min(nonnegative, 1)), 10_000)
        }
    }

    private static func code(_ candelasPerSquareMetre: Double) -> UInt32 {
        UInt32((candelasPerSquareMetre * 10).rounded(.toNearestOrAwayFromZero))
    }
}
