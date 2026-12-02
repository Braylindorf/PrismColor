import Foundation

/// Application 4 metadata in the integer units of ANSI/CTA-861-H Annex S.
/// Mode 0 supports the full Table 167 syntax. Mode 1 uses the HDR10+ limits of S.4
/// and the ApplicationVersion 1 constraints of SMPTE ST 2094-40:2020.
public struct HDR10Plus: Hashable, Sendable {
    public enum Mode: UInt8, Hashable, Sendable {
        case legacy = 0
        case hdr10Plus = 1
    }

    public enum OverlapProcess: UInt8, Hashable, Sendable {
        case weightedAverage = 0
        case layering = 1
    }

    /// Pixel coordinates are inclusive with the origin at the picture's upper left.
    public struct EllipticalWindow: Hashable, Sendable {
        public let upperLeft: SIMD2<UInt16>
        public let lowerRight: SIMD2<UInt16>
        public let center: SIMD2<UInt16>
        public let rotationDegrees: UInt8
        public let internalSemiMajor: UInt16
        public let externalSemiMajor: UInt16
        public let externalSemiMinor: UInt16
        public let overlapProcess: OverlapProcess

        public init(upperLeft: SIMD2<UInt16>, lowerRight: SIMD2<UInt16>, center: SIMD2<UInt16>, rotationDegrees: UInt8,
                    internalSemiMajor: UInt16, externalSemiMajor: UInt16, externalSemiMinor: UInt16,
                    overlapProcess: OverlapProcess) {
            self.upperLeft = upperLeft
            self.lowerRight = lowerRight
            self.center = center
            self.rotationDegrees = rotationDegrees
            self.internalSemiMajor = internalSemiMajor
            self.externalSemiMajor = externalSemiMajor
            self.externalSemiMinor = externalSemiMinor
            self.overlapProcess = overlapProcess
        }
    }

    /// Row-major normalized peak luminance. Each entry is a multiple of 1/15 of the nominal peak.
    public struct PeakLuminanceGrid: Hashable, Sendable {
        public let rows: Int
        public let columns: Int
        public let values: [UInt8]

        public init(rows: Int, columns: Int, values: [UInt8]) {
            self.rows = rows
            self.columns = columns
            self.values = values
        }
    }

    public struct DistributionPoint: Hashable, Sendable {
        public let percentage: UInt8
        /// Linearized maxRGB in multiples of 1/100,000 of 10,000 cd/m², or a version 1 marker.
        public let value: UInt32

        public init(percentage: UInt8, value: UInt32) {
            self.percentage = percentage
            self.value = value
        }
    }

    public struct ToneMapping: Hashable, Sendable {
        /// Input and output knee coordinates, each in multiples of 1/4,095.
        public let knee: SIMD2<UInt16>
        /// Intermediate Bézier anchor ordinates, in multiples of 1/1,023.
        public let anchors: [UInt16]

        public init(knee: SIMD2<UInt16>, anchors: [UInt16]) {
            self.knee = knee
            self.anchors = anchors
        }
    }

    public struct Window: Hashable, Sendable {
        /// The first window has an implicit full-picture extent.
        public let ellipse: EllipticalWindow?
        /// R, G and B scene component maxima, in 0.1 cd/m² units.
        public let maxSCL: SIMD3<UInt32>
        /// Mean of the linearized maxRGB of the scene's pixels, in 0.1 cd/m² units.
        public let averageMaxRGB: UInt32
        public let distribution: [DistributionPoint]
        /// Units of 1/1,000. CTA-861-H S.3 reserves this field at zero.
        public let fractionBrightPixels: UInt16
        public let toneMapping: ToneMapping?
        /// Saturation gain adjustment in units of 1/8, with an implicit default of 1.
        public let colorSaturationWeight: UInt8?

        public init(ellipse: EllipticalWindow? = nil, maxSCL: SIMD3<UInt32>, averageMaxRGB: UInt32,
                    distribution: [DistributionPoint], fractionBrightPixels: UInt16 = 0,
                    toneMapping: ToneMapping? = nil, colorSaturationWeight: UInt8? = nil) {
            self.ellipse = ellipse
            self.maxSCL = maxSCL
            self.averageMaxRGB = averageMaxRGB
            self.distribution = distribution
            self.fractionBrightPixels = fractionBrightPixels
            self.toneMapping = toneMapping
            self.colorSaturationWeight = colorSaturationWeight
        }
    }

    public let mode: Mode
    /// The original 27-bit code, including the finer scale used by earlier mode 0 writers.
    public let targetedDisplayMaximumLuminanceCode: UInt32
    public let targetedDisplayActualPeakLuminance: PeakLuminanceGrid?
    public let windows: [Window]
    public let masteringDisplayActualPeakLuminance: PeakLuminanceGrid?

    public var targetedDisplayMaximumLuminance: Double {
        let code = Double(targetedDisplayMaximumLuminanceCode)
        return targetedDisplayMaximumLuminanceCode <= 10_000 ? code : code / 10_000
    }

    static let distributionIndices: [UInt8] = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    private static let registration: [UInt8] = [0xb5, 0x00, 0x3c, 0x00, 0x01, 4]
    private static let ellipseBits = 153
    private static let distributionPointBits = 24
    private static let gridDimensionRange = 2...25
    private static let maxCode: UInt32 = 100_000
    // Table 167 maximum: two explicit windows, two maximum grids, three statistics and transform blocks.
    private static let maximumPayloadBytes = (
        56 + 2 + 2 * ellipseBits + 27 + 1 + (10 + 25 * 25 * 4)
        + 3 * (3 * 17 + 17 + 4 + 15 * distributionPointBits + 10)
        + 1 + (10 + 25 * 25 * 4) + 3 * (1 + 24 + 4 + 15 * 10 + 1 + 6) + 7
    ) / 8

    public init(mode: Mode = .hdr10Plus, targetedDisplayMaximumLuminanceCode: UInt32,
                targetedDisplayActualPeakLuminance: PeakLuminanceGrid? = nil, windows: [Window],
                masteringDisplayActualPeakLuminance: PeakLuminanceGrid? = nil) throws {
        try self.init(mode: mode, targetedDisplayMaximumLuminanceCode: targetedDisplayMaximumLuminanceCode,
                      targetedDisplayActualPeakLuminance: targetedDisplayActualPeakLuminance, windows: windows,
                      masteringDisplayActualPeakLuminance: masteringDisplayActualPeakLuminance,
                      allowNonstandardDistributionMarkers: false)
    }

    private init(mode: Mode, targetedDisplayMaximumLuminanceCode: UInt32,
                 targetedDisplayActualPeakLuminance: PeakLuminanceGrid?, windows: [Window],
                 masteringDisplayActualPeakLuminance: PeakLuminanceGrid?,
                 allowNonstandardDistributionMarkers: Bool) throws {
        try Self.validateWindowCount(windows.count, mode: mode)
        try Self.validateTargetCode(targetedDisplayMaximumLuminanceCode, mode: mode)
        try Self.validateGrid(targetedDisplayActualPeakLuminance, mode: mode)
        try Self.validateGrid(masteringDisplayActualPeakLuminance, mode: mode)

        for (index, window) in windows.enumerated() {
            guard (window.ellipse == nil) == (index == 0) else { throw Self.invalid("processing window geometry") }
            if let ellipse = window.ellipse { try Self.validateEllipse(ellipse) }
            guard max(window.maxSCL.x, window.maxSCL.y, window.maxSCL.z, window.averageMaxRGB) <= Self.maxCode else {
                throw Self.invalid("MaxSCL or AverageMaxRGB")
            }
            try Self.validateDistribution(window.distribution, mode: mode,
                                          allowNonstandardMarkers: allowNonstandardDistributionMarkers)
            guard window.fractionBrightPixels == 0 else { throw Self.invalid("fraction_bright_pixels") }
            if let tone = window.toneMapping {
                try Self.validateAnchorCount(tone.anchors.count, mode: mode)
                guard max(tone.knee.x, tone.knee.y) <= 4_095, tone.anchors.allSatisfy({ $0 <= 1_023 }) else {
                    throw Self.invalid("knee point or Bézier anchor")
                }
                let controls = [0] + tone.anchors.map(Double.init) + [1_023]
                let differences = zip(controls, controls.dropFirst()).map { $1 - $0 }
                guard Self.nonnegativeBernsteinPolynomial(differences) else {
                    throw Self.invalid("nonmonotonic Bézier curve")
                }
            }
            if let weight = window.colorSaturationWeight {
                guard mode == .legacy, weight <= 63 else { throw Self.invalid("color saturation mapping") }
            }
        }
        self.mode = mode
        self.targetedDisplayMaximumLuminanceCode = targetedDisplayMaximumLuminanceCode
        self.targetedDisplayActualPeakLuminance = targetedDisplayActualPeakLuminance
        self.windows = windows
        self.masteringDisplayActualPeakLuminance = masteringDisplayActualPeakLuminance
    }

    /// Checks the picture-relative coordinate bounds of legacy windows. The first window is implicit.
    public func validatePictureDimensions(width: Int, height: Int) throws {
        guard width > 0, height > 0 else { throw Self.invalid("picture dimensions") }
        for case let ellipse? in windows.map(\.ellipse) {
            guard Int(ellipse.lowerRight.x) < width, Int(ellipse.lowerRight.y) < height,
                  Int(ellipse.center.x) < width, Int(ellipse.center.y) < height else {
                throw Self.invalid("processing window coordinates outside the picture")
            }
        }
    }

    /// Reads exactly one registered T.35 payload, beginning at the country code.
    /// Bits are read most significant first. The last byte may contain zero fill.
    /// By default the two reserved mode 1 distribution slots (5% and 10%) accept any in-range value and keep it,
    /// as existing streams such as AOM's Sparks AV1 conformance sample carry; pass false to require the
    /// ST 2094-40 marker values. Values built in code or by `HDR10PlusGeneration` always carry the markers.
    public init(t35Payload: Data, allowNonstandardDistributionMarkers: Bool = true) throws {
        guard t35Payload.count <= Self.maximumPayloadBytes else { throw Self.invalid("payload size") }
        self = try t35Payload.withUnsafeBytes { bytes in
            var bits = BitReader(bytes: bytes)
            for byte in Self.registration {
                guard try bits.read(8) == byte else { throw Self.invalid("registration") }
            }
            guard let mode = Mode(rawValue: UInt8(try bits.read(8))) else { throw Self.invalid("application mode") }
            let count = Int(try bits.read(2))
            try Self.validateWindowCount(count, mode: mode)
            try bits.require((count - 1) * Self.ellipseBits)
            var ellipses: [EllipticalWindow?] = [nil]
            for _ in 1..<count { ellipses.append(try Self.readEllipse(&bits)) }
            let targetCode = try bits.read(27)
            try Self.validateTargetCode(targetCode, mode: mode)
            let targetGrid = try Self.readGrid(&bits, mode: mode)
            var statistics: [(maxSCL: SIMD3<UInt32>, average: UInt32, distribution: [DistributionPoint])] = []
            for _ in 0..<count {
                let maxSCL = SIMD3(try bits.read(17), try bits.read(17), try bits.read(17))
                let average = try bits.read(17)
                guard max(maxSCL.x, maxSCL.y, maxSCL.z, average) <= Self.maxCode else {
                    throw Self.invalid("MaxSCL or AverageMaxRGB")
                }
                let entries = Int(try bits.read(4))
                try Self.validateDistributionCount(entries, mode: mode)
                try bits.require(entries * Self.distributionPointBits + 10)
                var distribution: [DistributionPoint] = []
                for _ in 0..<entries {
                    let percentage = UInt8(try bits.read(7))
                    let value = try bits.read(17)
                    guard percentage <= 99, value <= Self.maxCode else { throw Self.invalid("distribution point") }
                    distribution.append(.init(percentage: percentage, value: value))
                }
                guard try bits.read(10) == 0 else { throw Self.invalid("fraction_bright_pixels") }
                statistics.append((maxSCL, average, distribution))
            }
            let masteringGrid = try Self.readGrid(&bits, mode: mode)
            var windows: [Window] = []
            for (ellipse, stats) in zip(ellipses, statistics) {
                let tone = try Self.readToneMapping(&bits, mode: mode)
                var weight: UInt8?
                if try bits.read(1) == 1 {
                    guard mode == .legacy else { throw Self.invalid("color saturation mapping") }
                    weight = UInt8(try bits.read(6))
                }
                windows.append(.init(ellipse: ellipse, maxSCL: stats.maxSCL, averageMaxRGB: stats.average,
                                     distribution: stats.distribution, toneMapping: tone, colorSaturationWeight: weight))
            }
            guard bits.remaining < 8, try bits.read(bits.remaining) == 0 else { throw Self.invalid("payload padding") }
            return try Self.init(mode: mode, targetedDisplayMaximumLuminanceCode: targetCode,
                                 targetedDisplayActualPeakLuminance: targetGrid,
                                 windows: windows, masteringDisplayActualPeakLuminance: masteringGrid,
                                 allowNonstandardDistributionMarkers: allowNonstandardDistributionMarkers)
        }
    }

    /// Encodes one registered T.35 payload in CTA-861-H Table 167 order.
    public func t35Payload() -> Data {
        var bits = BitWriter(bytes: Self.registration + [mode.rawValue])
        bits.write(windows.count, 2)
        for window in windows.dropFirst() {
            if let ellipse = window.ellipse {
                for point in [ellipse.upperLeft, ellipse.lowerRight, ellipse.center] {
                    bits.write(point.x, 16)
                    bits.write(point.y, 16)
                }
                bits.write(ellipse.rotationDegrees, 8)
                bits.write(ellipse.internalSemiMajor, 16)
                bits.write(ellipse.externalSemiMajor, 16)
                bits.write(ellipse.externalSemiMinor, 16)
                bits.write(ellipse.overlapProcess.rawValue, 1)
            }
        }
        bits.write(targetedDisplayMaximumLuminanceCode, 27)
        bits.writeGrid(targetedDisplayActualPeakLuminance)
        for window in windows {
            bits.write(window.maxSCL.x, 17)
            bits.write(window.maxSCL.y, 17)
            bits.write(window.maxSCL.z, 17)
            bits.write(window.averageMaxRGB, 17)
            bits.write(window.distribution.count, 4)
            for point in window.distribution {
                bits.write(point.percentage, 7)
                bits.write(point.value, 17)
            }
            bits.write(window.fractionBrightPixels, 10)
        }
        bits.writeGrid(masteringDisplayActualPeakLuminance)
        for window in windows {
            bits.writeFlag(window.toneMapping != nil)
            if let tone = window.toneMapping {
                bits.write(tone.knee.x, 12)
                bits.write(tone.knee.y, 12)
                bits.write(tone.anchors.count, 4)
                for anchor in tone.anchors { bits.write(anchor, 10) }
            }
            bits.writeFlag(window.colorSaturationWeight != nil)
            if let weight = window.colorSaturationWeight { bits.write(weight, 6) }
        }
        return Data(bits.bytes)
    }

    private static func readEllipse(_ bits: inout BitReader) throws -> EllipticalWindow {
        let upperLeft = try bits.point(16)
        let lowerRight = try bits.point(16)
        let center = try bits.point(16)
        let rotation = UInt8(try bits.read(8))
        let internalMajor = UInt16(try bits.read(16))
        let externalMajor = UInt16(try bits.read(16))
        let externalMinor = UInt16(try bits.read(16))
        let overlap: OverlapProcess = try bits.read(1) == 0 ? .weightedAverage : .layering
        let ellipse = EllipticalWindow(upperLeft: upperLeft, lowerRight: lowerRight, center: center,
                                       rotationDegrees: rotation, internalSemiMajor: internalMajor,
                                       externalSemiMajor: externalMajor, externalSemiMinor: externalMinor,
                                       overlapProcess: overlap)
        try validateEllipse(ellipse)
        return ellipse
    }

    private static func readGrid(_ bits: inout BitReader, mode: Mode) throws -> PeakLuminanceGrid? {
        guard try bits.read(1) == 1 else { return nil }
        guard mode == .legacy else { throw invalid("peak luminance grid flag") }
        let rows = Int(try bits.read(5))
        let columns = Int(try bits.read(5))
        guard gridDimensionRange.contains(rows), gridDimensionRange.contains(columns) else {
            throw invalid("peak luminance grid dimensions")
        }
        let count = rows * columns
        try bits.require(count * 4)
        var values: [UInt8] = []
        values.reserveCapacity(count)
        for _ in 0..<count { values.append(UInt8(try bits.read(4))) }
        return PeakLuminanceGrid(rows: rows, columns: columns, values: values)
    }

    private static func readToneMapping(_ bits: inout BitReader, mode: Mode) throws -> ToneMapping? {
        guard try bits.read(1) == 1 else { return nil }
        let knee = try bits.point(12)
        let count = Int(try bits.read(4))
        try validateAnchorCount(count, mode: mode)
        try bits.require(count * 10)
        var anchors: [UInt16] = []
        anchors.reserveCapacity(count)
        for _ in 0..<count { anchors.append(UInt16(try bits.read(10))) }
        return ToneMapping(knee: knee, anchors: anchors)
    }

    private static func validateWindowCount(_ count: Int, mode: Mode) throws {
        guard (1...(mode == .legacy ? 3 : 1)).contains(count) else { throw invalid("processing window count") }
    }

    private static func validateTargetCode(_ code: UInt32, mode: Mode) throws {
        guard code <= (mode == .legacy ? 100_000_000 : 10_000) else { throw invalid("target display luminance") }
    }

    private static func validateGrid(_ grid: PeakLuminanceGrid?, mode: Mode) throws {
        guard let grid else { return }
        guard mode == .legacy, gridDimensionRange.contains(grid.rows), gridDimensionRange.contains(grid.columns),
              grid.values.count == grid.rows * grid.columns, grid.values.allSatisfy({ $0 <= 15 }) else {
            throw invalid("peak luminance grid")
        }
    }

    private static func validateEllipse(_ ellipse: EllipticalWindow) throws {
        guard ellipse.upperLeft.x <= ellipse.lowerRight.x, ellipse.upperLeft.y <= ellipse.lowerRight.y,
              ellipse.rotationDegrees <= 180, ellipse.internalSemiMajor >= 1,
              ellipse.externalSemiMajor >= ellipse.internalSemiMajor,
              ellipse.externalSemiMinor >= 1, ellipse.externalSemiMinor <= ellipse.externalSemiMajor else {
            throw invalid("elliptical window geometry")
        }
    }

    private static func validateDistributionCount(_ count: Int, mode: Mode) throws {
        let valid = mode == .legacy ? (0...15).contains(count) : count == distributionIndices.count
        guard valid else { throw invalid("distribution count") }
    }

    private static func validateDistribution(
        _ points: [DistributionPoint], mode: Mode, allowNonstandardMarkers: Bool
    ) throws {
        try validateDistributionCount(points.count, mode: mode)
        if mode == .hdr10Plus {
            guard points.map(\.percentage) == distributionIndices else {
                throw invalid("application mode 1 distribution indices")
            }
            guard allowNonstandardMarkers || (points[1].value == 0 && points[2].value == 255) else {
                throw invalid("application mode 1 reserved distribution values")
            }
        }
        var previousPercentage: UInt8 = 0
        var previousValue: UInt32 = 0
        for (index, point) in points.enumerated() {
            if mode == .hdr10Plus && (index == 1 || index == 2) { continue }
            guard point.percentage >= previousPercentage, point.percentage <= 99,
                  point.value >= previousValue, point.value <= maxCode else {
                throw invalid("distribution range or ordering")
            }
            previousPercentage = point.percentage
            previousValue = point.value
        }
    }

    private static func validateAnchorCount(_ count: Int, mode: Mode) throws {
        guard count <= (mode == .legacy ? 15 : 9) else { throw invalid("Bézier anchor count") }
    }

    /// ST 2094-40 §8.7.4 bounds the derivative of the curve, not the ordering of its anchors.
    /// Subdivide the derivative's Bernstein coefficients until their convex hull proves the sign.
    private static func nonnegativeBernsteinPolynomial(_ coefficients: [Double], depth: Int = 0) -> Bool {
        let tolerance = 1e-10 // In anchor code units, before the positive scale factor of the derivative.
        if coefficients.allSatisfy({ $0 >= -tolerance }) { return true }
        guard coefficients[0] >= -tolerance, coefficients[coefficients.count - 1] >= -tolerance, depth < 32 else {
            return false
        }
        var row = coefficients
        var left = [row[0]]
        var right = [row[row.count - 1]]
        while row.count > 1 {
            for index in 0..<(row.count - 1) { row[index] = (row[index] + row[index + 1]) / 2 }
            row.removeLast()
            left.append(row[0])
            right.append(row[row.count - 1])
        }
        return nonnegativeBernsteinPolynomial(left, depth: depth + 1)
            && nonnegativeBernsteinPolynomial(right.reversed(), depth: depth + 1)
    }

    private static func invalid(_ field: String) -> ColorError { ColorError("Invalid HDR10+ \(field).") }

    private struct BitReader {
        let bytes: UnsafeRawBufferPointer
        private var offset = 0
        var remaining: Int { bytes.count * 8 - offset }

        init(bytes: UnsafeRawBufferPointer) { self.bytes = bytes }

        func require(_ count: Int) throws {
            guard count <= remaining else { throw ColorError("Truncated HDR10+ T.35 payload.") }
        }

        mutating func read(_ count: Int) throws -> UInt32 {
            try require(count)
            var value: UInt32 = 0
            for _ in 0..<count {
                let bit = (bytes[offset / 8] >> (7 - offset % 8)) & 1
                value = (value << 1) | UInt32(bit)
                offset += 1
            }
            return value
        }

        mutating func point(_ count: Int) throws -> SIMD2<UInt16> {
            SIMD2(UInt16(try read(count)), UInt16(try read(count)))
        }
    }

    private struct BitWriter {
        var bytes: [UInt8]
        private var used = 0

        init(bytes: [UInt8]) { self.bytes = bytes }

        mutating func write<T: BinaryInteger>(_ value: T, _ count: Int) {
            for shift in stride(from: count - 1, through: 0, by: -1) {
                if used == 0 { bytes.append(0) }
                bytes[bytes.count - 1] |= UInt8((value >> shift) & 1) << (7 - used)
                used = (used + 1) % 8
            }
        }

        mutating func writeFlag(_ flag: Bool) { write(flag ? 1 : 0, 1) }

        mutating func writeGrid(_ grid: PeakLuminanceGrid?) {
            writeFlag(grid != nil)
            if let grid {
                write(grid.rows, 5)
                write(grid.columns, 5)
                for value in grid.values { write(value, 4) }
            }
        }
    }
}
