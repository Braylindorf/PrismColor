import Foundation

/// A Float32 look on straight RGB, with an optional 1D shaper followed by an optional 3D cube.
/// Each table clamps input coordinates to its own domain. Output samples can be any finite Float32.
public struct FloatLookupTable: Hashable, Sendable {
    public enum Interpolation: Hashable, Sendable, CaseIterable {
        case trilinear
        case tetrahedral
    }

    /// Three independent, equally spaced linear curves with a shared sample count.
    public struct Shaper: Hashable, Sendable {
        public let domainMin: SIMD3<Float>
        public let domainMax: SIMD3<Float>
        /// Entry i contains the red, green and blue outputs at the i-th knot of each channel's domain.
        public let samples: [SIMD3<Float>]

        public init(samples: [SIMD3<Float>], domainMin: SIMD3<Float> = .zero,
                    domainMax: SIMD3<Float> = SIMD3(repeating: 1)) throws {
            try Self.validate(samples: samples, domainMin: domainMin, domainMax: domainMax)
            self.samples = samples
            self.domainMin = domainMin
            self.domainMax = domainMax
        }

        fileprivate func validate() throws {
            try Self.validate(samples: samples, domainMin: domainMin, domainMax: domainMax)
        }

        private static func validate(samples: [SIMD3<Float>], domainMin: SIMD3<Float>,
                                     domainMax: SIMD3<Float>) throws {
            guard (2...65_536).contains(samples.count) else {
                throw ColorError("A float LUT shaper requires 2 through 65,536 samples per channel.")
            }
            try FloatLookupTable.validate(domainMin: domainMin, domainMax: domainMax, samples: samples)
        }

        fileprivate func applyV1(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
            var result = rgb
            for channel in 0..<3 where !rgb[channel].isNaN {
                let (i, t) = FloatLookupTable.cell(
                    rgb[channel], min: domainMin[channel], max: domainMax[channel], count: samples.count)
                result[channel] = (1 - t) * Double(samples[i][channel]) + t * Double(samples[i + 1][channel])
            }
            return result
        }
    }

    /// An equally spaced RGB cube. The grid size is the same on all three axes.
    public struct Cube: Hashable, Sendable {
        public let gridSize: Int
        public let domainMin: SIMD3<Float>
        public let domainMax: SIMD3<Float>
        public let interpolation: Interpolation
        /// RGB output tuples in red-fastest order: (r, g, b) is at r + N * (g + N * b).
        /// See Cube LUT Specification 1.0, §7.2.
        public let samples: [SIMD3<Float>]

        public init(gridSize: Int, samples: [SIMD3<Float>], domainMin: SIMD3<Float> = .zero,
                    domainMax: SIMD3<Float> = SIMD3(repeating: 1),
                    interpolation: Interpolation = .trilinear) throws {
            try Self.validate(gridSize: gridSize, samples: samples, domainMin: domainMin, domainMax: domainMax)
            self.gridSize = gridSize
            self.samples = samples
            self.domainMin = domainMin
            self.domainMax = domainMax
            self.interpolation = interpolation
        }

        fileprivate func validate() throws {
            try Self.validate(gridSize: gridSize, samples: samples, domainMin: domainMin, domainMax: domainMax)
        }

        private static func validate(gridSize: Int, samples: [SIMD3<Float>], domainMin: SIMD3<Float>,
                                     domainMax: SIMD3<Float>) throws {
            // Bound the grid before cubing it so arbitrary Int inputs cannot overflow.
            guard (2...129).contains(gridSize) else {
                throw ColorError("A float LUT cube requires 2 through 129 samples per axis.")
            }
            guard samples.count == gridSize * gridSize * gridSize else {
                throw ColorError("Float LUT sample count disagrees with its cube size.")
            }
            try FloatLookupTable.validate(domainMin: domainMin, domainMax: domainMax, samples: samples)
        }

        fileprivate func applyV1(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
            guard !rgb.x.isNaN, !rgb.y.isNaN, !rgb.z.isNaN else { return SIMD3(repeating: .nan) }

            let (r, fr) = FloatLookupTable.cell(rgb.x, min: domainMin.x, max: domainMax.x, count: gridSize)
            let (g, fg) = FloatLookupTable.cell(rgb.y, min: domainMin.y, max: domainMax.y, count: gridSize)
            let (b, fb) = FloatLookupTable.cell(rgb.z, min: domainMin.z, max: domainMax.z, count: gridSize)
            let green = gridSize
            let blue = gridSize * gridSize
            let base = r + green * g + blue * b

            func vertex(_ offset: Int) -> SIMD3<Double> {
                SIMD3<Double>(samples[base + offset])
            }

            // CLF v3, Appendix A, defines successive linear blends and the six-tetrahedron diagonal split.
            switch interpolation {
            case .trilinear:
                func blend(_ a: SIMD3<Double>, _ b: SIMD3<Double>, _ t: Double) -> SIMD3<Double> {
                    (1 - t) * a + t * b
                }

                let b0g0 = blend(vertex(0), vertex(1), fr)
                let b0g1 = blend(vertex(green), vertex(green + 1), fr)
                let b1g0 = blend(vertex(blue), vertex(blue + 1), fr)
                let b1g1 = blend(vertex(blue + green), vertex(blue + green + 1), fr)
                return blend(blend(b0g0, b0g1, fg), blend(b1g0, b1g1, fg), fb)

            case .tetrahedral:
                // Visit axes in descending fraction order, breaking ties by R, G, B.
                let first: (step: Int, fraction: Double)
                let second: (step: Int, fraction: Double)
                let third: Double
                if fr >= fg {
                    if fg >= fb { (first, second, third) = ((1, fr), (green, fg), fb) }
                    else if fr >= fb { (first, second, third) = ((1, fr), (blue, fb), fg) }
                    else { (first, second, third) = ((blue, fb), (1, fr), fg) }
                } else {
                    if fr >= fb { (first, second, third) = ((green, fg), (1, fr), fb) }
                    else if fg >= fb { (first, second, third) = ((green, fg), (blue, fb), fr) }
                    else { (first, second, third) = ((blue, fb), (green, fg), fr) }
                }

                let origin = (1 - first.fraction) * vertex(0)
                let edge = (first.fraction - second.fraction) * vertex(first.step)
                let face = (second.fraction - third) * vertex(first.step + second.step)
                let diagonal = third * vertex(1 + green + blue)
                return ((origin + edge) + face) + diagonal
            }
        }
    }

    public let shaper: Shaper?
    public let cube: Cube?

    /// At least one table is required. A cube receives the shaper's output when both are present.
    public init(shaper: Shaper? = nil, cube: Cube? = nil) throws {
        try Self.validateSampleCount(shaper: shaper, cube: cube)
        self.shaper = shaper
        self.cube = cube
    }

    /// Evaluates straight RGB with Double coordinates, weights and blends.
    /// Infinite inputs clamp to the corresponding edge. A NaN propagates in its shaper lane and
    /// makes all three cube outputs NaN.
    public func apply(_ rgb: SIMD3<Double>, behavior: VideoBehaviorVersion = .v1) -> SIMD3<Double> {
        switch behavior {
        case .v1, .v2:
            let shaped = shaper?.applyV1(rgb) ?? rgb
            return cube?.applyV1(shaped) ?? shaped
        }
    }

    /// Evaluates each straight Float32 RGB triplet in order using the Double reference and rounds the result to Float32.
    public func apply(_ samples: [SIMD3<Float>], behavior: VideoBehaviorVersion = .v1) -> [SIMD3<Float>] {
        samples.map { SIMD3<Float>(apply(SIMD3<Double>($0), behavior: behavior)) }
    }

    private static func validateSampleCount(shaper: Shaper?, cube: Cube?) throws {
        guard shaper != nil || cube != nil else {
            throw ColorError("A float LUT requires a shaper or a cube.")
        }
        // Match PrismColorMetal/MetalStageEmitter.swift's maximumCoefficients.
        // Count RGB scalar coefficients, excluding SIMD storage padding.
        let scalarCount = 3 * ((shaper?.samples.count ?? 0) + (cube?.samples.count ?? 0))
        guard scalarCount <= 16_777_216 else {
            throw ColorError("Float LUT samples exceed the coefficient buffer.")
        }
    }

    private static func validate(domainMin: SIMD3<Float>, domainMax: SIMD3<Float>,
                                 samples: [SIMD3<Float>]) throws {
        guard (0..<3).allSatisfy({
            domainMin[$0].isFinite && domainMax[$0].isFinite && domainMin[$0] < domainMax[$0]
        }) else {
            throw ColorError("Float LUT domain bounds must be finite and strictly increasing on each channel.")
        }
        guard samples.allSatisfy({ $0.x.isFinite && $0.y.isFinite && $0.z.isFinite }) else {
            throw ColorError("Float LUT samples must be finite.")
        }
    }

    /// Returns the lower knot and fraction. The upper domain edge uses the last cell with fraction one.
    /// The caller handles NaN before indexing.
    private static func cell(_ value: Double, min lower: Float, max upper: Float,
                             count: Int) -> (index: Int, fraction: Double) {
        let lo = Double(lower)
        let hi = Double(upper)
        let clamped = min(max(value, lo), hi)
        let coordinate = ((clamped - lo) / (hi - lo)) * Double(count - 1)
        let index = min(Int(coordinate), count - 2)
        return (index, coordinate - Double(index))
    }
}

extension FloatLookupTable: AnalyticStage {
    package func validate() throws {
        try Self.validateSampleCount(shaper: shaper, cube: cube)
        try shaper?.validate()
        try cube?.validate()
    }

    package func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        apply(rgb, behavior: .v1)
    }
}
