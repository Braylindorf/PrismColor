import Foundation
import simd

public enum LightReference: Sendable { case scene, display }
public enum ReferenceWhite: Equatable, Sendable {
    case relative(Double)
    case candelasPerSquareMetre(Double)
    var value: Double {
        switch self {
        case .relative(let v), .candelasPerSquareMetre(let v): v
        }
    }
    var absolute: Bool {
        if case .candelasPerSquareMetre = self { return true }
        return false
    }
}

public struct GrayEncoding: Sendable {
    public let white: Chromaticity
    public let transfer: TransferFunction
    public let range: ClosedRange<Double>
    public let reference: LightReference
    public let referenceWhite: ReferenceWhite

    public init(
        white: Chromaticity = .d65, transfer: TransferFunction, range: ClosedRange<Double> = 0...1,
        reference: LightReference = .display, referenceWhite: ReferenceWhite = .relative(1)
    ) throws {
        guard range.lowerBound.isFinite, range.upperBound.isFinite, range.upperBound > range.lowerBound,
            white.y > 0, white.xyz().x.isFinite, white.xyz().z.isFinite,
            referenceWhite.value.isFinite, referenceWhite.value > 0
        else { throw ColorError("Invalid encoding range or white point.") }
        if case .gamma(let g) = transfer, !g.isFinite || g <= 0 {
            throw ColorError("Gamma must be positive and finite.")
        }
        if transfer == .pq, !referenceWhite.absolute || reference != .display {
            throw ColorError("PQ requires absolute display luminance.")
        }
        if transfer == .hlg, reference != .scene { throw ColorError("Apply the HLG OOTF explicitly to scene light.") }
        if case .log = transfer, reference != .scene || referenceWhite.absolute {
            throw ColorError("Log encodings carry relative scene light.")
        }
        self.white = white
        self.transfer = transfer
        self.range = range
        self.reference = reference
        self.referenceWhite = referenceWhite
    }

    var width: Double { range.upperBound - range.lowerBound }
    var scale: Double { transfer == .pq ? 1 : referenceWhite.value }
    public func toD50(_ code: Double) -> XYZ {
        Colorimetry.d50 * (transfer.decode((code - range.lowerBound) / width) * scale)
    }
    public func fromD50(_ xyz: XYZ) -> Double { range.lowerBound + width * transfer.encode(xyz.y / scale) }
}

public struct RGBEncoding: Sendable {
    public let red, green, blue: Chromaticity
    /// Per-channel transfer, white, range, reference and units.
    public let tone: GrayEncoding
    /// Chromatic adaptation requested for analytic conversion.
    public let adaptation: ChromaticAdaptation
    /// Bradford-adapted ICC D50 matrices.
    public let toD50, fromD50: simd_double3x3
    fileprivate let toNativeXYZ: simd_double3x3

    public init(red: Chromaticity, green: Chromaticity, blue: Chromaticity, tone: GrayEncoding) throws {
        try self.init(red: red, green: green, blue: blue, tone: tone, adaptation: .bradford)
    }

    public init(
        red: Chromaticity, green: Chromaticity, blue: Chromaticity, tone: GrayEncoding, adaptation: ChromaticAdaptation
    ) throws {
        let primaries = simd_double3x3(columns: (red.xyz(), green.xyz(), blue.xyz()))
        guard primaries.determinant.isFinite, primaries.determinant != 0 else {
            throw ColorError("Singular RGB primaries.")
        }
        let native = primaries * simd_double3x3(diagonal: primaries.inverse * tone.white.xyz())
        let matrix = Colorimetry.bradford(from: tone.white.xyz(), to: Colorimetry.d50) * native
        guard matrix.determinant.isFinite, matrix.determinant != 0 else {
            throw ColorError("Singular RGB white point.")
        }
        self.red = red
        self.green = green
        self.blue = blue
        self.tone = tone
        self.adaptation = adaptation
        self.toNativeXYZ = native
        self.toD50 = matrix
        self.fromD50 = matrix.inverse
    }
}

public enum ColorEncoding: Sendable {
    case rgb(RGBEncoding)
    case gray(GrayEncoding)
    public var channels: Int {
        if case .rgb = self { return 3 }
        return 1
    }
    public var tone: GrayEncoding {
        switch self {
        case .rgb(let e): e.tone
        case .gray(let e): e
        }
    }
    fileprivate var toD50: simd_double3x3 {
        switch self {
        case .rgb(let e): e.toD50
        case .gray: simd_double3x3(columns: (Colorimetry.d50, .zero, .zero))
        }
    }
    fileprivate var fromD50: simd_double3x3 {
        switch self {
        case .rgb(let e): e.fromD50
        case .gray: simd_double3x3(rows: [[0, 1, 0], [0, 1, 0], [0, 1, 0]])
        }
    }
    fileprivate var adaptation: ChromaticAdaptation {
        if case .rgb(let encoding) = self { return encoding.adaptation }
        return .bradford
    }
    fileprivate var adaptationWhite: XYZ {
        if case .rgb(let encoding) = self { return encoding.tone.white.xyz() }
        return Colorimetry.d50
    }
    fileprivate var toNativeXYZ: simd_double3x3 {
        if case .rgb(let encoding) = self { return encoding.toNativeXYZ }
        return toD50
    }
    fileprivate var fromNativeXYZ: simd_double3x3 {
        if case .rgb(let encoding) = self { return encoding.toNativeXYZ.inverse }
        return fromD50
    }
}

public struct EncodingConversion: Sendable {
    public let source, destination: ColorEncoding
    private let matrix: simd_double3x3
    private let floatMatrix: simd_float3x3

    public init(from source: RGBEncoding, to destination: RGBEncoding) throws {
        try self.init(from: .rgb(source), to: .rgb(destination))
    }
    public init(from source: ColorEncoding, to destination: ColorEncoding) throws {
        guard source.tone.reference == destination.tone.reference,
            source.tone.referenceWhite.absolute == destination.tone.referenceWhite.absolute
        else {
            throw ColorError("Resolve scene/display reference and luminance units explicitly before conversion.")
        }
        self.source = source
        self.destination = destination
        matrix = Self.linearMatrix(from: source, to: destination) * (source.tone.scale / destination.tone.scale)
        floatMatrix = simd_float3x3(
            columns: (SIMD3(matrix.columns.0), SIMD3(matrix.columns.1), SIMD3(matrix.columns.2)))
    }

    private static func linearMatrix(from source: ColorEncoding, to destination: ColorEncoding) -> simd_double3x3 {
        // Use the same CAT in both directions. An opt-in CAT takes precedence over Bradford.
        let adapt: (XYZ, XYZ) -> simd_double3x3
        switch (source.adaptation, destination.adaptation) {
        case (.cat16, _), (_, .cat16): adapt = Colorimetry.cat16(from:to:)
        case (.cat02, _), (_, .cat02): adapt = Colorimetry.cat02(from:to:)
        case (.bradford, .bradford): return destination.fromD50 * source.toD50
        }
        let sourceWhite = source.adaptationWhite
        let destinationWhite = destination.adaptationWhite
        if sourceWhite == destinationWhite {
            return destination.fromNativeXYZ * source.toNativeXYZ
        }
        return destination.fromNativeXYZ * adapt(sourceWhite, destinationWhite) * source.toNativeXYZ
    }

    /// RGB occupies three lanes. For gray the first lane carries the sample.
    public func convert(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let s = source.tone
        let d = destination.tone
        let color = source.channels == 1 ? SIMD3(repeating: rgb.x) : rgb
        let v = (color - s.range.lowerBound) / s.width
        let linear = matrix * SIMD3(s.transfer.decode(v.x), s.transfer.decode(v.y), s.transfer.decode(v.z))
        return SIMD3(d.transfer.encode(linear.x), d.transfer.encode(linear.y), d.transfer.encode(linear.z)) * d.width
            + d.range.lowerBound
    }

    public func convert(_ colors: [SIMD3<Float>]) -> [SIMD3<Float>] { colors.map(convertFloat) }

    /// Packed straight samples, one or three channels per color as declared by each encoding.
    public func convert(_ samples: [Float]) throws -> [Float] {
        let n = source.channels
        let m = destination.channels
        guard samples.count.isMultiple(of: n) else { throw ColorError("Incomplete encoded sample.") }
        var output = [Float]()
        output.reserveCapacity(samples.count / n * m)
        for i in stride(from: 0, to: samples.count, by: n) {
            let v = n == 1 ? SIMD3(repeating: samples[i]) : SIMD3(samples[i], samples[i + 1], samples[i + 2])
            let result = convertFloat(v)
            output.append(result.x)
            if m == 3 {
                output.append(result.y)
                output.append(result.z)
            }
        }
        return output
    }

    private func convertFloat(_ value: SIMD3<Float>) -> SIMD3<Float> {
        let s = source.tone
        let d = destination.tone
        func decode(_ x: Float) -> Float { s.transfer.evaluate(x, inverse: false) }
        func encode(_ x: Float) -> Float { d.transfer.evaluate(x, inverse: true) }
        let color = source.channels == 1 ? SIMD3(repeating: value.x) : value
        let v = (color - Float(s.range.lowerBound)) / Float(s.width)
        let linear = floatMatrix * SIMD3(decode(v.x), decode(v.y), decode(v.z))
        return SIMD3(encode(linear.x), encode(linear.y), encode(linear.z)) * Float(d.width) + Float(d.range.lowerBound)
    }
}

extension EncodingConversion {
    /// GPU stages share the channel equations and the Float matrix used by the CPU batch path.
    public func transformPlan() throws -> TransformPlan {
        let s = source.tone
        let d = destination.tone
        func rangeMatrix(scale: Float, offset: Float) -> TransformStage {
            .matrix([scale, 0, 0, offset], [0, scale, 0, offset], [0, 0, scale, offset])
        }
        var stages = [TransformStage]()
        if source.channels == 1 { stages.append(.channels([0, 0, 0])) }
        if s.range != 0...1 {
            stages.append(rangeMatrix(scale: Float(1 / s.width), offset: Float(-s.range.lowerBound / s.width)))
        }
        stages += (0..<3).map { .transfer(channel: $0, function: s.transfer, encoding: false) }
        let m = floatMatrix.transpose
        stages.append(.matrix(SIMD4(m[0], 0), SIMD4(m[1], 0), SIMD4(m[2], 0)))
        stages += (0..<3).map { .transfer(channel: $0, function: d.transfer, encoding: true) }
        if d.range != 0...1 { stages.append(rangeMatrix(scale: Float(d.width), offset: Float(d.range.lowerBound))) }
        if destination.channels == 1 { stages.append(.channels([0])) }
        return try TransformPlan(inputs: source.channels, stages: stages)
    }
}
