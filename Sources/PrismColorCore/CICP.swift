import Foundation

// ITU-T H.273 (V4, 07/2024; ISO/IEC 23091-2) coding-independent code points. Each type keeps any raw value, so
// a code point read from a file survives even when this engine gives it no name. Named values come from
// Table 2 (colour primaries), Table 3 (transfer characteristics), Table 4 (matrix coefficients) and Table 8
// (chroma 4:2:0 sample location type).

public struct CICPColorPrimaries: RawRepresentable, Hashable, Sendable {
    public let rawValue: UInt8
    public init(rawValue: UInt8) { self.rawValue = rawValue }

    public static let bt709 = Self(rawValue: 1)
    public static let unspecified = Self(rawValue: 2)
    public static let bt470M = Self(rawValue: 4)
    /// BT.601 625-line (BT.470 System B, G). EBU Tech. 3213-E (1975) primaries are this value.
    public static let bt601_625 = Self(rawValue: 5)
    /// BT.601 525-line (SMPTE 170M).
    public static let bt601_525 = Self(rawValue: 6)
    public static let smpte240M = Self(rawValue: 7)
    public static let genericFilm = Self(rawValue: 8)
    public static let bt2020 = Self(rawValue: 9)
    /// SMPTE ST 428-1 (CIE 1931 XYZ).
    public static let xyz = Self(rawValue: 10)
    /// SMPTE RP 431-2 (DCI-P3).
    public static let dciP3 = Self(rawValue: 11)
    /// SMPTE EG 432-1 (P3-D65, Display P3).
    public static let p3D65 = Self(rawValue: 12)
    /// Value 22: H.273 V4 lists "no corresponding industry specification identified"; CoreVideo names it
    /// `kCVImageBufferColorPrimaries_P22`. EBU Tech. 3213-E primaries are value 5, `bt601_625`.
    public static let p22 = Self(rawValue: 22)
}

public struct CICPTransferCharacteristics: RawRepresentable, Hashable, Sendable {
    public let rawValue: UInt8
    public init(rawValue: UInt8) { self.rawValue = rawValue }

    public static let bt709 = Self(rawValue: 1)
    public static let unspecified = Self(rawValue: 2)
    public static let gamma22 = Self(rawValue: 4)
    public static let gamma28 = Self(rawValue: 5)
    public static let bt601 = Self(rawValue: 6)
    public static let smpte240M = Self(rawValue: 7)
    public static let linear = Self(rawValue: 8)
    public static let log100 = Self(rawValue: 9)
    public static let log316 = Self(rawValue: 10)
    public static let iec61966_2_4 = Self(rawValue: 11)
    public static let bt1361 = Self(rawValue: 12)
    /// IEC 61966-2-1 (sRGB).
    public static let sRGB = Self(rawValue: 13)
    public static let bt2020TenBit = Self(rawValue: 14)
    public static let bt2020TwelveBit = Self(rawValue: 15)
    /// SMPTE ST 2084 (PQ).
    public static let pq = Self(rawValue: 16)
    public static let smpte428 = Self(rawValue: 17)
    /// ARIB STD-B67 (HLG).
    public static let hlg = Self(rawValue: 18)
}

public struct CICPMatrixCoefficients: RawRepresentable, Hashable, Sendable {
    public let rawValue: UInt8
    public init(rawValue: UInt8) { self.rawValue = rawValue }

    /// GBR (RGB samples, no matrix).
    public static let identity = Self(rawValue: 0)
    public static let bt709 = Self(rawValue: 1)
    public static let unspecified = Self(rawValue: 2)
    public static let fcc = Self(rawValue: 4)
    public static let bt601_625 = Self(rawValue: 5)
    public static let bt601_525 = Self(rawValue: 6)
    public static let smpte240M = Self(rawValue: 7)
    public static let yCgCo = Self(rawValue: 8)
    public static let bt2020NonConstant = Self(rawValue: 9)
    public static let bt2020Constant = Self(rawValue: 10)
    public static let smpte2085 = Self(rawValue: 11)
    public static let chromaticityNonConstant = Self(rawValue: 12)
    public static let chromaticityConstant = Self(rawValue: 13)
    public static let iCtCp = Self(rawValue: 14)
    /// IPT-C2 (SMPTE IPT-PQ-C2).
    public static let iptC2 = Self(rawValue: 15)
    public static let yCgCoRe = Self(rawValue: 16)
    public static let yCgCoRo = Self(rawValue: 17)
}

/// H.273 `VideoFullRangeFlag`: narrow ("video", "limited") or full range.
public enum VideoSignalRange: Hashable, Sendable {
    case narrow, full

    /// H.273 clause 8.3: the flag is 0 for narrow range and 1 for full range. Any other byte throws.
    public init(videoFullRangeFlag flag: UInt8) throws(VideoMetadataError) {
        switch flag {
        case 0: self = .narrow
        case 1: self = .full
        default: throw .invalidFullRangeFlag(flag)
        }
    }

    public var videoFullRangeFlag: UInt8 { self == .full ? 1 : 0 }
}

/// H.273 chroma sample location type for 4:2:0 content.
public enum ChromaLocation: UInt8, Hashable, Sendable, CaseIterable {
    case left = 0, center = 1, topLeft = 2, top = 3, bottomLeft = 4, bottom = 5
}

/// The color description a video stream or pixel buffer carries.
public struct VideoSignalDescription: Hashable, Sendable {
    public var primaries: CICPColorPrimaries
    public var transfer: CICPTransferCharacteristics
    public var matrix: CICPMatrixCoefficients
    public var range: VideoSignalRange
    public var chromaLocation: ChromaLocation?
    /// A display gamma that accompanies the tags (CoreVideo's gamma-level attachment), or nil when absent.
    public var gammaLevel: Double?

    public init(
        primaries: CICPColorPrimaries, transfer: CICPTransferCharacteristics, matrix: CICPMatrixCoefficients,
        range: VideoSignalRange = .narrow, chromaLocation: ChromaLocation? = nil, gammaLevel: Double? = nil
    ) {
        self.primaries = primaries
        self.transfer = transfer
        self.matrix = matrix
        self.range = range
        self.chromaLocation = chromaLocation
        self.gammaLevel = gammaLevel
    }

    /// Reads an ICC `cicp` tag's four bytes (ICC.1:2022 clause 10.3, Table 32, bytes 8–11): ColourPrimaries,
    /// TransferCharacteristics, MatrixCoefficients and VideoFullRangeFlag, each encoded as in H.273. A full-range
    /// flag other than 0 or 1 throws. The tag has no chroma location or gamma level, so both are nil.
    public init(iccCICP cicp: SIMD4<UInt8>) throws(VideoMetadataError) {
        self.init(
            primaries: CICPColorPrimaries(rawValue: cicp[0]),
            transfer: CICPTransferCharacteristics(rawValue: cicp[1]),
            matrix: CICPMatrixCoefficients(rawValue: cicp[2]),
            range: try VideoSignalRange(videoFullRangeFlag: cicp[3]))
    }

    /// The four `cicp` tag bytes in `ICCProfile.cicp` order. Chroma location and gamma level have no place in
    /// the tag and are dropped.
    public var iccCICP: SIMD4<UInt8> {
        SIMD4(primaries.rawValue, transfer.rawValue, matrix.rawValue, range.videoFullRangeFlag)
    }
}

extension ICCProfile {
    /// The profile's `cicp` tag as a signal description, or nil when the profile has no `cicp` tag.
    public func videoSignalDescription() throws(VideoMetadataError) -> VideoSignalDescription? {
        guard let cicp else { return nil }
        return try VideoSignalDescription(iccCICP: cicp)
    }
}

// MARK: - HDR static metadata

/// SMPTE ST 2086 mastering display color volume, in the payload of the ITU-T H.265 (V10, 07/2024) D.2.28
/// mastering display colour volume SEI message. That payload is the 24-byte big-endian blob CoreVideo stores
/// under `kCVImageBufferMasteringDisplayColorVolumeKey` (CVImageBuffer.h), CoreMedia under
/// `kCMFormatDescriptionExtension_MasteringDisplayColorVolume` and VideoToolbox under
/// `kVTCompressionPropertyKey_MasteringDisplayColorVolume`.
///
/// Stored fields are the payload's integer codes, so a blob round-trips byte for byte. H.265 D.3.28 gives
/// codes outside its stated ranges the meaning "unknown or unspecified" (CTA-861-G writes 0 for unknown), so
/// parsing accepts every code; `validateSpecifiedRanges()` checks the stated ranges.
public struct MasteringDisplayColorVolume: Hashable, Sendable {
    /// A CIE 1931 (x, y) chromaticity in the payload's units of 0.00002 (H.265 D.3.28).
    public struct Chromaticity: Hashable, Sendable {
        public var x: UInt16
        public var y: UInt16

        public init(x: UInt16, y: UInt16) {
            self.x = x
            self.y = y
        }

        /// Encodes (x, y) to the nearest 0.00002 step. Each coordinate must lie in H.265 D.3.28's specified range:
        /// x code 5…37 000 and y code 5…42 000.
        public init(encodingX x: Double, y: Double) throws(VideoMetadataError) {
            self.x = try MasteringDisplayColorVolume.code(
                x, perUnit: MasteringDisplayColorVolume.chromaticityCodesPerUnit, field: .chromaticityX,
                range: MasteringDisplayColorVolume.chromaticityXCodes)
            self.y = try MasteringDisplayColorVolume.code(
                y, perUnit: MasteringDisplayColorVolume.chromaticityCodesPerUnit, field: .chromaticityY,
                range: MasteringDisplayColorVolume.chromaticityYCodes)
        }

        public var xValue: Double { Double(x) / MasteringDisplayColorVolume.chromaticityCodesPerUnit }
        public var yValue: Double { Double(y) / MasteringDisplayColorVolume.chromaticityCodesPerUnit }
    }

    /// Payload size in bytes: six u(16) primary coordinates, two u(16) white coordinates, two u(32) luminances.
    public static let byteCount = 24
    /// Chromaticity codes per unit of x or y: H.265 D.3.28 uses increments of 0.00002.
    public static let chromaticityCodesPerUnit = 50_000.0
    /// Luminance codes per candela per square metre: H.265 D.3.28 uses units of 0.0001 cd/m².
    public static let luminanceCodesPerCandela = 10_000.0
    /// H.265 D.3.28 specified ranges.
    public static let chromaticityXCodes: ClosedRange<UInt32> = 5...37_000
    public static let chromaticityYCodes: ClosedRange<UInt32> = 5...42_000
    public static let maxLuminanceCodes: ClosedRange<UInt32> = 50_000...100_000_000
    public static let minLuminanceCodes: ClosedRange<UInt32> = 1...50_000

    /// Payload index c = 0, 1 and 2. H.265 D.3.28 suggests c = 0 green, 1 blue and 2 red for RGB displays; the
    /// payload order is kept as written either way.
    public var green, blue, red: Chromaticity
    public var whitePoint: Chromaticity
    /// Nominal maximum and minimum display luminance in units of 0.0001 cd/m².
    public var maxLuminance, minLuminance: UInt32

    public init(
        green: Chromaticity, blue: Chromaticity, red: Chromaticity, whitePoint: Chromaticity,
        maxLuminance: UInt32, minLuminance: UInt32
    ) {
        self.green = green
        self.blue = blue
        self.red = red
        self.whitePoint = whitePoint
        self.maxLuminance = maxLuminance
        self.minLuminance = minLuminance
    }

    /// Encodes chromaticities and luminances in cd/m² to the nearest code. Every value must lie in H.265 D.3.28's
    /// specified range, and the result must pass `validateSpecifiedRanges()`.
    public init(
        red: SIMD2<Double>, green: SIMD2<Double>, blue: SIMD2<Double>, whitePoint: SIMD2<Double>,
        maxLuminanceCandelas: Double, minLuminanceCandelas: Double
    ) throws(VideoMetadataError) {
        self.init(
            green: try Chromaticity(encodingX: green.x, y: green.y), blue: try Chromaticity(encodingX: blue.x, y: blue.y),
            red: try Chromaticity(encodingX: red.x, y: red.y), whitePoint: try Chromaticity(encodingX: whitePoint.x, y: whitePoint.y),
            maxLuminance: try Self.code(
                maxLuminanceCandelas, perUnit: Self.luminanceCodesPerCandela, field: .maxLuminance,
                range: Self.maxLuminanceCodes),
            minLuminance: try Self.code(
                minLuminanceCandelas, perUnit: Self.luminanceCodesPerCandela, field: .minLuminance,
                range: Self.minLuminanceCodes))
        try validateSpecifiedRanges()
    }

    /// Parses the 24-byte payload. Any other length throws before anything is read.
    public init(coreVideoData data: Data) throws(VideoMetadataError) {
        guard data.count == Self.byteCount else {
            throw .invalidLength(.masteringDisplayColorVolume, expected: Self.byteCount, actual: data.count)
        }
        let reader = BigEndianReader(data)
        func point(_ offset: Int) -> Chromaticity { Chromaticity(x: reader.u16(offset), y: reader.u16(offset + 2)) }
        self.init(
            green: point(0), blue: point(4), red: point(8), whitePoint: point(12),
            maxLuminance: reader.u32(16), minLuminance: reader.u32(20))
    }

    /// The 24-byte big-endian payload in H.265 D.2.28 syntax order.
    public var coreVideoData: Data {
        var out = Data(capacity: Self.byteCount)
        for point in [green, blue, red, whitePoint] {
            out.appendBigEndian(point.x)
            out.appendBigEndian(point.y)
        }
        out.appendBigEndian(maxLuminance)
        out.appendBigEndian(minLuminance)
        return out
    }

    public var maxLuminanceCandelas: Double { Double(maxLuminance) / Self.luminanceCodesPerCandela }
    public var minLuminanceCandelas: Double { Double(minLuminance) / Self.luminanceCodesPerCandela }

    /// Throws when a code lies outside H.265 D.3.28's specified ranges, or when both luminances are 50 000
    /// (D.3.28: "When max_display_mastering_luminance is equal to 50 000, min_display_mastering_luminance shall
    /// not be equal to 50 000").
    public func validateSpecifiedRanges() throws(VideoMetadataError) {
        for point in [green, blue, red, whitePoint] {
            try Self.check(UInt32(point.x), Self.chromaticityXCodes, .chromaticityX)
            try Self.check(UInt32(point.y), Self.chromaticityYCodes, .chromaticityY)
        }
        try Self.check(maxLuminance, Self.maxLuminanceCodes, .maxLuminance)
        try Self.check(minLuminance, Self.minLuminanceCodes, .minLuminance)
        if maxLuminance == 50_000 && minLuminance == 50_000 { throw .outOfRange(.minLuminance, value: 50_000) }
    }

    private static func check(_ code: UInt32, _ range: ClosedRange<UInt32>, _ field: VideoMetadataField)
        throws(VideoMetadataError)
    {
        guard range.contains(code) else { throw .outOfRange(field, value: Double(code)) }
    }

    fileprivate static func code<T: FixedWidthInteger>(
        _ value: Double, perUnit: Double, field: VideoMetadataField, range: ClosedRange<UInt32>
    ) throws(VideoMetadataError) -> T {
        let scaled = (value * perUnit).rounded()
        guard scaled.isFinite, scaled >= Double(range.lowerBound), scaled <= Double(range.upperBound) else {
            throw .outOfRange(field, value: value)
        }
        return T(scaled)
    }
}

/// CTA-861.3 content light level (MaxCLL and MaxFALL), in the payload of the ITU-T H.265 (V10, 07/2024) D.2.35
/// content light level information SEI message, which H.265 D.3.35 says is "intended to be adequate for
/// purposes corresponding to the use of the Consumer Electronics Association 861.3 specification". That payload
/// is the 4-byte big-endian blob CoreVideo stores under `kCVImageBufferContentLightLevelInfoKey`.
public struct ContentLightLevel: Hashable, Sendable {
    public static let byteCount = 4

    /// MaxCLL (`max_content_light_level`) in cd/m². 0 indicates no upper bound.
    public var maxContentLightLevel: UInt16
    /// MaxFALL (`max_pic_average_light_level`) in cd/m². 0 indicates no upper bound.
    public var maxFrameAverageLightLevel: UInt16

    public init(maxContentLightLevel: UInt16, maxFrameAverageLightLevel: UInt16) {
        self.maxContentLightLevel = maxContentLightLevel
        self.maxFrameAverageLightLevel = maxFrameAverageLightLevel
    }

    /// Parses the 4-byte payload. Any other length throws before anything is read.
    public init(coreVideoData data: Data) throws(VideoMetadataError) {
        guard data.count == Self.byteCount else {
            throw .invalidLength(.contentLightLevel, expected: Self.byteCount, actual: data.count)
        }
        let reader = BigEndianReader(data)
        self.init(maxContentLightLevel: reader.u16(0), maxFrameAverageLightLevel: reader.u16(2))
    }

    /// The 4-byte big-endian payload in H.265 D.2.35 syntax order.
    public var coreVideoData: Data {
        var out = Data(capacity: Self.byteCount)
        out.appendBigEndian(maxContentLightLevel)
        out.appendBigEndian(maxFrameAverageLightLevel)
        return out
    }
}

/// Everything the video metadata bridges carry for one stream or buffer.
public struct VideoColorMetadata: Hashable, Sendable {
    public var signal: VideoSignalDescription
    public var masteringDisplay: MasteringDisplayColorVolume?
    public var contentLightLevel: ContentLightLevel?

    public init(
        signal: VideoSignalDescription, masteringDisplay: MasteringDisplayColorVolume? = nil,
        contentLightLevel: ContentLightLevel? = nil
    ) {
        self.signal = signal
        self.masteringDisplay = masteringDisplay
        self.contentLightLevel = contentLightLevel
    }
}

// MARK: - Errors

/// The piece of video metadata an error is about.
public enum VideoMetadataField: String, Hashable, Sendable {
    case primaries, transfer, matrix, range, chromaLocation, gammaLevel
    case masteringDisplayColorVolume, contentLightLevel
    case chromaticityX, chromaticityY, maxLuminance, minLuminance
}

/// A video metadata value that is malformed, out of range or not representable where it is going.
public enum VideoMetadataError: Error, Hashable, Sendable {
    /// A blob is shorter or longer than its fixed layout.
    case invalidLength(VideoMetadataField, expected: Int, actual: Int)
    /// A value lies outside the range its standard specifies, or is not finite.
    case outOfRange(VideoMetadataField, value: Double)
    /// An H.273 `VideoFullRangeFlag` byte other than 0 or 1.
    case invalidFullRangeFlag(UInt8)
    /// The destination has no representation for this code point.
    case unsupportedCodePoint(VideoMetadataField, code: UInt8, destination: String)
    /// The destination has no place for this field (for example chroma location in AVFoundation settings).
    case notRepresentable(VideoMetadataField, destination: String)
    /// A stored string value that names no code point this engine can read back exactly.
    case unrecognizedValue(VideoMetadataField, value: String)
    /// A stored value of the wrong type (for example a number where a string belongs).
    case invalidValueType(VideoMetadataField)
    /// The pixel format fixes a range that differs from the requested one.
    case rangeMismatch(pixelFormat: UInt32, formatRange: VideoSignalRange, requested: VideoSignalRange)
    /// The pixel format declares no narrow or full component range.
    case unknownPixelFormatRange(pixelFormat: UInt32)
    /// The image buffer is not a pixel buffer, so it has no pixel format to take the range from.
    case notAPixelBuffer
    /// Top and bottom field chroma locations differ; a signal description has one location per frame.
    case fieldChromaLocationsDiffer
    /// A CoreMedia call failed with this `OSStatus`.
    case coreMediaFailure(status: Int32)
}

// MARK: - Byte helpers

private struct BigEndianReader {
    let bytes: [UInt8]
    init(_ data: Data) { bytes = [UInt8](data) }
    func u16(_ offset: Int) -> UInt16 { UInt16(bytes[offset]) << 8 | UInt16(bytes[offset + 1]) }
    func u32(_ offset: Int) -> UInt32 { UInt32(u16(offset)) << 16 | UInt32(u16(offset + 2)) }
}

extension Data {
    fileprivate mutating func appendBigEndian<T: FixedWidthInteger>(_ value: T) {
        Swift.withUnsafeBytes(of: value.bigEndian) { append(contentsOf: $0) }
    }
}
