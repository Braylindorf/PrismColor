import Foundation
import simd

public enum VideoScopes {
    /// A scope raster with its origin at the top left. Each dimension is in 1...4096.
    public struct Raster: Sendable {
        public let width, height: Int

        public init(width: Int, height: Int) throws {
            guard (1...4096).contains(width), (1...4096).contains(height) else {
                throw ColorError("Scope dimensions must be in 1...4096.")
            }
            self.width = width
            self.height = height
        }

        /// Unit-square coordinates, x right and y down. Each axis uses floor(t * count),
        /// with the inclusive endpoint 1 assigned to the last bin. Outside samples are discarded.
        public func bin(
            at point: SIMD2<Double>, behavior: VideoBehaviorVersion = .v1
        ) -> SIMD2<Int>? {
            switch behavior {
            case .v1, .v2:
                guard (0...1).contains(point.x), (0...1).contains(point.y) else { return nil }
                return SIMD2(
                    Self.binIndex(point.x, count: width), Self.binIndex(point.y, count: height))
            }
        }

        fileprivate static func binIndex(_ unit: Double, count: Int) -> Int {
            min(Int(unit * Double(count)), count - 1)
        }
    }

    /// Straight Double samples, after range decoding and before transfer decoding.
    public enum Signal: Sendable {
        case rgb(SIMD3<Double>)
        case yCbCr(SIMD3<Double>)
    }

    public struct Waveform: Sendable {
        public enum Layout: Sendable {
            case luma, rgbParade, yCbCrParade
        }

        public enum Scale: Sendable {
            /// 100 times nominal signal. Neutral chroma is 0%, with nominal excursions ±50%.
            case ire
            /// Linear cd/m². Luma uses a weighted sum of display-linear PQ channels.
            case pq
        }

        public let raster: Raster
        public let layout: Layout
        public let scale: Scale
        /// Inclusive vertical limits, in the selected scale's units.
        public let limits: ClosedRange<Double>
        public let laneCount, laneWidth: Int

        private let transform: YCbCr
        private let behavior: VideoBehaviorVersion

        public init(
            raster: Raster, layout: Layout, scale: Scale = .ire, limits: ClosedRange<Double>? = nil,
            matrix: CICPMatrixCoefficients, behavior: VideoBehaviorVersion = .v1
        ) throws {
            let lanes = layout == .luma ? 1 : 3
            guard raster.width % lanes == 0 else {
                throw ColorError("Waveform width must divide into equal lanes.")
            }
            let bounds: ClosedRange<Double>
            switch (behavior, scale) {
            case (.v1, .ire), (.v2, .ire):
                // Scope viewport margins include narrow-range footroom and headroom.
                bounds = limits ?? (layout == .yCbCrParade ? -60...110 : -10...110)
            case (.v1, .pq), (.v2, .pq):
                guard layout != .yCbCrParade else {
                    throw ColorError("PQ luminance is undefined for a Y’CbCr parade.")
                }
                bounds = limits ?? 0...TransferFunction.pq.decode(1)
            }
            let span = bounds.upperBound - bounds.lowerBound
            guard span.isFinite, span > 0 else { throw ColorError("Invalid waveform limits.") }
            self.raster = raster
            self.layout = layout
            self.scale = scale
            self.limits = bounds
            laneCount = lanes
            laneWidth = raster.width / lanes
            transform = try YCbCr(matrix: matrix, behavior: behavior)
            self.behavior = behavior
        }

        /// Lane values in order from left to right. Luma occupies the first lane.
        /// PQ holds each input channel at the EOTF endpoints outside 0...1.
        public func values(for sample: Signal) -> SIMD3<Double>? {
            let encoded: SIMD3<Double>
            switch (sample, layout, scale) {
            case (.rgb(let rgb), .luma, .ire), (.rgb(let rgb), .yCbCrParade, _):
                guard VideoScopes.isFinite(rgb) else { return nil }
                encoded = rgb.x == rgb.y && rgb.y == rgb.z ? SIMD3(rgb.x, 0, 0) : transform.encode(rgb)
            case (.yCbCr(let signal), .rgbParade, _), (.yCbCr(let signal), .luma, .pq):
                guard VideoScopes.isFinite(signal) else { return nil }
                encoded = signal.y == 0 && signal.z == 0 ? SIMD3(repeating: signal.x) : transform.decode(signal)
            case (.rgb(let values), _, _), (.yCbCr(let values), _, _):
                encoded = values
            }
            guard VideoScopes.isFinite(encoded) else { return nil }
            switch (behavior, scale) {
            case (.v1, .ire), (.v2, .ire):
                let result = (layout == .luma ? SIMD3(encoded.x, 0, 0) : encoded) * 100
                return VideoScopes.isFinite(result) ? result : nil
            case (.v1, .pq), (.v2, .pq):
                let rgb = simd_clamp(encoded, .zero, SIMD3(repeating: 1))
                let pq = TransferFunction.pq
                let light = SIMD3(pq.decode(rgb.x), pq.decode(rgb.y), pq.decode(rgb.z))
                if layout == .rgbParade { return light }
                // Preserve exact endpoints for neutral signals, including at a peak viewport limit.
                let y = rgb.x == rgb.y && rgb.y == rgb.z ? light.x : simd_dot(transform.lumaCoefficients, light)
                return SIMD3(y, 0, 0)
            }
        }

        /// Source columns map by pixel centers. The row is binned from the upper limit down.
        public func bin(column: Int, sourceWidth: Int, lane: Int, value: Double) -> SIMD2<Int>? {
            guard column >= 0, column < sourceWidth, (0..<laneCount).contains(lane), limits.contains(value) else {
                return nil
            }
            switch behavior {
            case .v1, .v2:
                let x = (Double(column) + 0.5) / Double(sourceWidth)
                let y = (limits.upperBound - value) / (limits.upperBound - limits.lowerBound)
                let local = Raster.binIndex(x, count: laneWidth)
                return SIMD2(lane * laneWidth + local, Raster.binIndex(y, count: raster.height))
            }
        }
    }

    public enum ColorBar: CaseIterable, Hashable, Sendable {
        case white, yellow, cyan, green, magenta, red, blue, black

        /// Straight nominal R′G′B′ levels. ITU-R BT.2111-3 Annex 1 Table 2 defines the
        /// 75% and 100% component combinations in narrow range, with the low component at black.
        public func rgb(level: BarLevel, behavior: VideoBehaviorVersion = .v1) -> SIMD3<Double> {
            let mask: SIMD3<Double>
            switch self {
            case .white: mask = [1, 1, 1]
            case .yellow: mask = [1, 1, 0]
            case .cyan: mask = [0, 1, 1]
            case .green: mask = [0, 1, 0]
            case .magenta: mask = [1, 0, 1]
            case .red: mask = [1, 0, 0]
            case .blue: mask = [0, 0, 1]
            case .black: mask = .zero
            }
            switch (behavior, level) {
            case (.v1, .percent75), (.v2, .percent75): return mask * 0.75
            case (.v1, .percent100), (.v2, .percent100): return mask
            }
        }
    }

    public enum BarLevel: CaseIterable, Hashable, Sendable {
        case percent75, percent100
    }

    public struct Vectorscope: Sendable {
        public struct Target: Sendable {
            public let bar: ColorBar
            /// Center and half-size in signed (Cb, Cr) signal units.
            public let center: SIMD2<Double>
            public let halfSize: Double
        }

        public let raster: Raster
        public let gain: Double
        private let transform: YCbCr
        private let behavior: VideoBehaviorVersion

        public init(
            size: Int, matrix: CICPMatrixCoefficients, gain: Double = 1,
            behavior: VideoBehaviorVersion = .v1
        ) throws {
            guard matrix == .bt709 || matrix == .bt2020NonConstant else {
                throw ColorError("Vectorscope requires a BT.709 or BT.2020 NCL matrix.")
            }
            guard gain.isFinite, gain > 0 else { throw ColorError("Vectorscope gain must be positive and finite.") }
            raster = try Raster(width: size, height: size)
            transform = try YCbCr(matrix: matrix, behavior: behavior)
            self.gain = gain
            self.behavior = behavior
        }

        /// Returns signed (Cb, Cr), with neutral at the origin.
        public func chroma(for sample: Signal) -> SIMD2<Double>? {
            let signal: SIMD3<Double>
            switch sample {
            case .rgb(let rgb):
                guard VideoScopes.isFinite(rgb) else { return nil }
                signal = rgb.x == rgb.y && rgb.y == rgb.z ? SIMD3(rgb.x, 0, 0) : transform.encode(rgb)
            case .yCbCr(let yCbCr):
                signal = yCbCr
            }
            guard VideoScopes.isFinite(signal) else { return nil }
            return SIMD2(signal.y, signal.z)
        }

        /// Continuous plot coordinate, including finite points outside the viewport.
        public func point(for chroma: SIMD2<Double>) -> SIMD2<Double>? {
            switch behavior {
            case .v1, .v2:
                let point = SIMD2(0.5 + gain * chroma.x, 0.5 - gain * chroma.y)
                return point.x.isFinite && point.y.isFinite ? point : nil
            }
        }

        public func bin(for chroma: SIMD2<Double>) -> SIMD2<Int>? {
            guard let point = point(for: chroma) else { return nil }
            return raster.bin(at: point, behavior: behavior)
        }

        public func targets(level: BarLevel) -> [Target] {
            switch behavior {
            case .v1, .v2:
                // PrismColor sets each box half-size to 1.5% of the nominal peak-to-peak excursion.
                let bars: [ColorBar] = [.yellow, .cyan, .green, .magenta, .red, .blue]
                return bars.map { bar in
                    let signal = transform.encode(bar.rgb(level: level, behavior: behavior))
                    return Target(bar: bar, center: SIMD2(signal.y, signal.z), halfSize: 0.015)
                }
            }
        }

        /// PrismColor skin-tone guide ray. Bisect the red and yellow bar directions in
        /// the signed chroma plane. Returns a unit direction from neutral toward warm hues.
        public func skinToneDirection() -> SIMD2<Double> {
            switch behavior {
            case .v1, .v2:
                let red = transform.encode(ColorBar.red.rgb(level: .percent100, behavior: behavior))
                let yellow = transform.encode(ColorBar.yellow.rgb(level: .percent100, behavior: behavior))
                return simd_normalize(simd_normalize(SIMD2(red.y, red.z)) + simd_normalize(SIMD2(yellow.y, yellow.z)))
            }
        }
    }

    public struct ChromaticityChart: Sendable {
        public enum Diagram: CaseIterable, Sendable {
            case xy, uvPrime
        }

        public struct Triangle: Sendable {
            public let red, green, blue, white: SIMD2<Double>
        }

        public let raster: Raster
        public let diagram: Diagram
        /// Native-white linear RGB to XYZ.
        public let rgbToXYZ: simd_double3x3
        private let encoding: RGBEncoding
        private let behavior: VideoBehaviorVersion

        public init(
            raster: Raster, diagram: Diagram, encoding: RGBEncoding,
            behavior: VideoBehaviorVersion = .v1
        ) {
            self.raster = raster
            self.diagram = diagram
            self.encoding = encoding
            self.behavior = behavior
            switch behavior {
            case .v1, .v2:
                // Undo the Bradford adaptation in the encoding's existing matrix.
                rgbToXYZ = Colorimetry.bradford(from: encoding.tone.white.xyz(), to: Colorimetry.d50).inverse
                    * encoding.toD50
            }
        }

        /// Relative straight linear RGB in the encoding's primaries, with no transfer or range scaling.
        /// Signed RGB is allowed. Black, non-finite results and non-positive denominators have no point.
        public func coordinates(for rgb: SIMD3<Double>) -> SIMD2<Double>? {
            guard VideoScopes.isFinite(rgb) else { return nil }
            let magnitude = max(abs(rgb.x), abs(rgb.y), abs(rgb.z))
            guard magnitude > 0 else { return nil }
            let xyz = rgbToXYZ * (rgb / magnitude)
            switch behavior {
            case .v1, .v2:
                let denominator: Double
                let numerator: SIMD2<Double>
                switch diagram {
                case .xy: // CIE S 017:2020, e-ILV entry 17-23-053.
                    denominator = xyz.x + xyz.y + xyz.z
                    numerator = SIMD2(xyz.x, xyz.y)
                case .uvPrime: // ISO/CIE 11664-5:2024, CIE e-ILV entry 162.
                    denominator = xyz.x + 15 * xyz.y + 3 * xyz.z
                    numerator = SIMD2(4 * xyz.x, 9 * xyz.y)
                }
                return Self.divide(numerator, by: denominator)
            }
        }

        /// Projects published primaries and white directly, preserving exact xy vertices.
        public func gamutTriangle() -> Triangle? {
            guard let red = project(encoding.red), let green = project(encoding.green),
                let blue = project(encoding.blue), let white = project(encoding.tone.white)
            else { return nil }
            return Triangle(red: red, green: green, blue: blue, white: white)
        }

        /// Plot 0...1 on both axes, increasing to the right and upward.
        public func bin(for coordinates: SIMD2<Double>) -> SIMD2<Int>? {
            guard (0...1).contains(coordinates.y) else { return nil }
            return raster.bin(at: SIMD2(coordinates.x, 1 - coordinates.y), behavior: behavior)
        }

        private func project(_ xy: Chromaticity) -> SIMD2<Double>? {
            switch (behavior, diagram) {
            case (.v1, .xy), (.v2, .xy): return SIMD2(xy.x, xy.y)
            case (.v1, .uvPrime), (.v2, .uvPrime):
                return Self.divide(SIMD2(4 * xy.x, 9 * xy.y), by: -2 * xy.x + 12 * xy.y + 3)
            }
        }

        private static func divide(_ numerator: SIMD2<Double>, by denominator: Double) -> SIMD2<Double>? {
            guard denominator.isFinite, denominator > 0 else { return nil }
            let point = numerator / denominator
            return point.x.isFinite && point.y.isFinite ? point : nil
        }
    }

    public enum FalseColor: Sendable {
        public enum Region: CaseIterable, Hashable, Sendable {
            case blackClip, deepShadow, shadow, lowMidtone, middleGray, upperMidtone, highlight, whiteClip
        }

        public struct Band: Sendable {
            public let region: Region
            /// Encoded sRGB, normalized to 0...1.
            public let sRGB: SIMD3<Double>
            /// Upper-exclusive limit for the positive exposure bands. Black clip includes zero.
            public let upperLimit: Double?
        }

        /// PrismColor exposure overlay for relative scene-linear luminance. Scene gray is 0.18.
        /// The input scale places the clip points at 0 and 1. Interior cuts are at −4, −2,
        /// −0.5, +0.5 and +2 stops from gray. Each cut belongs to the brighter band.
        public static func bands(behavior: VideoBehaviorVersion = .v1) -> [Band] {
            switch behavior {
            case .v1, .v2: return v1Bands
            }
        }

        public static func band(for signal: Double, behavior: VideoBehaviorVersion = .v1) -> Band? {
            guard signal.isFinite else { return nil }
            let bands = bands(behavior: behavior)
            if signal <= 0 { return bands.first }
            return bands.first { band in band.upperLimit.map { signal < $0 } ?? true }
        }

        private static let v1Bands: [Band] = [
            Band(region: .blackClip, sRGB: [0.4, 0, 0.65], upperLimit: 0),
            Band(region: .deepShadow, sRGB: [0, 0.25, 0.75], upperLimit: 0.18 / 16),
            Band(region: .shadow, sRGB: [0, 0.65, 0.85], upperLimit: 0.18 / 4),
            Band(region: .lowMidtone, sRGB: [0.25, 0.3, 0.4], upperLimit: 0.18 / sqrt(2)),
            Band(region: .middleGray, sRGB: [0.15, 0.75, 0.35], upperLimit: 0.18 * sqrt(2)),
            Band(region: .upperMidtone, sRGB: [0.75, 0.7, 0.55], upperLimit: 0.18 * 4),
            Band(region: .highlight, sRGB: [1, 0.65, 0], upperLimit: 1),
            Band(region: .whiteClip, sRGB: [1, 0.2, 0.15], upperLimit: nil),
        ]
    }

    private static func isFinite(_ sample: SIMD3<Double>) -> Bool {
        sample.x.isFinite && sample.y.isFinite && sample.z.isFinite
    }
}
