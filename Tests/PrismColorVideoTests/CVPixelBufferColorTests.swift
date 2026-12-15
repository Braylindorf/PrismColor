import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import PrismColorCore
import PrismColorVideo
import Testing
import VideoToolbox

// MARK: - Fixtures

private func hex(_ string: String) -> Data {
    let digits = Array(string.filter { !$0.isWhitespace })
    var out = Data()
    var index = 0
    while index + 1 < digits.count {
        out.append(UInt8(String(digits[index...index + 1]), radix: 16)!)
        index += 2
    }
    return out
}

/// P3-D65 primaries and white from H.273 Table 2 value 12, 1000 cd/m² peak, 0.0001 cd/m² black.
/// Hand-encoded per H.265 D.2.28/D.3.28 (x, y × 50 000; luminance × 10 000), payload order green, blue, red:
///   G (0.265, 0.690) → 13250 0x33C2, 34500 0x86C4    B (0.150, 0.060) → 7500 0x1D4C, 3000 0x0BB8
///   R (0.680, 0.320) → 34000 0x84D0, 16000 0x3E80    W (0.3127, 0.3290) → 15635 0x3D13, 16450 0x4042
///   max 1000 → 10 000 000 0x00989680                 min 0.0001 → 1 0x00000001
private let p3MasteringBytes = "33C2 86C4 1D4C 0BB8 84D0 3E80 3D13 4042 00989680 00000001"

/// BT.2020 primaries and D65 from H.273 Table 2 value 9, 4000 cd/m² peak, 0.005 cd/m² black:
///   G (0.170, 0.797) → 8500 0x2134, 39850 0x9BAA     B (0.131, 0.046) → 6550 0x1996, 2300 0x08FC
///   R (0.708, 0.292) → 35400 0x8A48, 14600 0x3908    W → 0x3D13 0x4042
///   max 4000 → 40 000 000 0x02625A00                 min 0.005 → 50 0x00000032
private let bt2020MasteringBytes = "2134 9BAA 1996 08FC 8A48 3908 3D13 4042 02625A00 00000032"

/// MaxCLL 1000 cd/m² (0x03E8), MaxFALL 400 cd/m² (0x0190), per H.265 D.2.35.
private let cllBytes = "03E8 0190"

private let d65 = SIMD2(0.3127, 0.3290)
private let p3Mastering = try! MasteringDisplayColorVolume(
    red: SIMD2(0.680, 0.320), green: SIMD2(0.265, 0.690), blue: SIMD2(0.150, 0.060), whitePoint: d65,
    maxLuminanceCandelas: 1000, minLuminanceCandelas: 0.0001)
private let cll = ContentLightLevel(maxContentLightLevel: 1000, maxFrameAverageLightLevel: 400)

struct PixelFormatCase: Sendable, CustomTestStringConvertible {
    let name: String
    let format: OSType
    let range: VideoSignalRange
    let isRGB: Bool
    var testDescription: String { name }
}

/// Every format `MetalVideoBridge` supports, with the range and model CVPixelBuffer.h's comments give for it.
private let m3cFormats: [PixelFormatCase] = [
    .init(name: "420v", format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, range: .narrow, isRGB: false),
    .init(name: "420f", format: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange, range: .full, isRGB: false),
    .init(name: "422v", format: kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange, range: .narrow, isRGB: false),
    .init(name: "422f", format: kCVPixelFormatType_422YpCbCr8BiPlanarFullRange, range: .full, isRGB: false),
    .init(name: "444v", format: kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange, range: .narrow, isRGB: false),
    .init(name: "444f", format: kCVPixelFormatType_444YpCbCr8BiPlanarFullRange, range: .full, isRGB: false),
    .init(name: "x420", format: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, range: .narrow, isRGB: false),
    .init(name: "xf20", format: kCVPixelFormatType_420YpCbCr10BiPlanarFullRange, range: .full, isRGB: false),
    .init(name: "x422", format: kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange, range: .narrow, isRGB: false),
    .init(name: "xf22", format: kCVPixelFormatType_422YpCbCr10BiPlanarFullRange, range: .full, isRGB: false),
    .init(name: "x444", format: kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange, range: .narrow, isRGB: false),
    .init(name: "xf44", format: kCVPixelFormatType_444YpCbCr10BiPlanarFullRange, range: .full, isRGB: false),
    .init(name: "y416", format: kCVPixelFormatType_4444AYpCbCr16, range: .narrow, isRGB: false),
    .init(name: "RGhA", format: kCVPixelFormatType_64RGBAHalf, range: .full, isRGB: true),
    .init(name: "RGfA", format: kCVPixelFormatType_128RGBAFloat, range: .full, isRGB: true),
    .init(name: "l10r", format: kCVPixelFormatType_ARGB2101010LEPacked, range: .full, isRGB: true),
]

private func makeBuffer(_ format: OSType) -> CVPixelBuffer? {
    var buffer: CVPixelBuffer?
    guard CVPixelBufferCreate(kCFAllocatorDefault, 64, 32, format, nil, &buffer) == kCVReturnSuccess else { return nil }
    return buffer
}

private func requireBuffer(_ testCase: PixelFormatCase) -> CVPixelBuffer? {
    guard let buffer = makeBuffer(testCase.format) else {
        print("Skipping \(testCase.name): CVPixelBufferCreate cannot create this format on this Mac.")
        return nil
    }
    return buffer
}

private func attachment(_ buffer: CVBuffer, _ key: CFString) -> (value: CFTypeRef?, mode: CVAttachmentMode) {
    var mode = CVAttachmentMode.shouldNotPropagate
    let value = CVBufferCopyAttachment(buffer, key, &mode)
    return (value, mode)
}

/// HDR10-style metadata for a format: BT.2020 PQ with the format's range; RGB formats use the identity matrix.
private func hdrMetadata(_ testCase: PixelFormatCase) -> VideoColorMetadata {
    VideoColorMetadata(
        signal: VideoSignalDescription(
            primaries: .bt2020, transfer: .pq, matrix: testCase.isRGB ? .identity : .bt2020NonConstant,
            range: testCase.range, chromaLocation: .topLeft),
        masteringDisplay: p3Mastering, contentLightLevel: cll)
}

// MARK: - H.273 code points

@Test func cicpRawValuesMatchH273() {
    // H.273 V4 (07/2024) Table 2.
    let primaries: [(CICPColorPrimaries, UInt8)] = [
        (.bt709, 1), (.unspecified, 2), (.bt470M, 4), (.bt601_625, 5), (.bt601_525, 6), (.smpte240M, 7),
        (.genericFilm, 8), (.bt2020, 9), (.xyz, 10), (.dciP3, 11), (.p3D65, 12), (.p22, 22),
    ]
    // Table 3.
    let transfers: [(CICPTransferCharacteristics, UInt8)] = [
        (.bt709, 1), (.unspecified, 2), (.gamma22, 4), (.gamma28, 5), (.bt601, 6), (.smpte240M, 7), (.linear, 8),
        (.log100, 9), (.log316, 10), (.iec61966_2_4, 11), (.bt1361, 12), (.sRGB, 13), (.bt2020TenBit, 14),
        (.bt2020TwelveBit, 15), (.pq, 16), (.smpte428, 17), (.hlg, 18),
    ]
    // Table 4.
    let matrices: [(CICPMatrixCoefficients, UInt8)] = [
        (.identity, 0), (.bt709, 1), (.unspecified, 2), (.fcc, 4), (.bt601_625, 5), (.bt601_525, 6),
        (.smpte240M, 7), (.yCgCo, 8), (.bt2020NonConstant, 9), (.bt2020Constant, 10), (.smpte2085, 11),
        (.chromaticityNonConstant, 12), (.chromaticityConstant, 13), (.iCtCp, 14), (.iptC2, 15), (.yCgCoRe, 16),
        (.yCgCoRo, 17),
    ]
    #expect(primaries.allSatisfy { $0.0.rawValue == $0.1 })
    #expect(transfers.allSatisfy { $0.0.rawValue == $0.1 })
    #expect(matrices.allSatisfy { $0.0.rawValue == $0.1 })
    // Table 8 types 0–5.
    #expect(ChromaLocation.allCases.map(\.rawValue) == [0, 1, 2, 3, 4, 5])
}

@Test func iccCICPBridge() throws {
    // ICC.1:2022 Table 32 example 9-16-0-1: PQ R'G'B' full range.
    let pq = try VideoSignalDescription(iccCICP: SIMD4(9, 16, 0, 1))
    #expect(pq == VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .identity, range: .full))
    #expect(pq.iccCICP == SIMD4(9, 16, 0, 1))
    let narrow = try VideoSignalDescription(iccCICP: SIMD4(1, 1, 0, 0))
    #expect(narrow.range == .narrow && narrow.iccCICP == SIMD4(1, 1, 0, 0))
    #expect(throws: VideoMetadataError.invalidFullRangeFlag(2)) { try VideoSignalDescription(iccCICP: SIMD4(1, 1, 0, 2)) }
    // Chroma location and gamma have no place in the tag.
    var tagged = pq
    tagged.chromaLocation = .topLeft
    tagged.gammaLevel = 2.4
    #expect(tagged.iccCICP == pq.iccCICP)
}

// MARK: - MDCV and CLL bytes

@Test func masteringDisplayBytesMatchHandEncodedVectors() throws {
    #expect(p3Mastering.coreVideoData == hex(p3MasteringBytes))
    #expect(p3Mastering.green == .init(x: 13250, y: 34500))
    #expect(p3Mastering.whitePoint == .init(x: 15635, y: 16450))
    #expect(p3Mastering.maxLuminance == 10_000_000 && p3Mastering.minLuminance == 1)
    #expect(try MasteringDisplayColorVolume(coreVideoData: hex(p3MasteringBytes)) == p3Mastering)

    let bt2020 = try MasteringDisplayColorVolume(
        red: SIMD2(0.708, 0.292), green: SIMD2(0.170, 0.797), blue: SIMD2(0.131, 0.046), whitePoint: d65,
        maxLuminanceCandelas: 4000, minLuminanceCandelas: 0.005)
    #expect(bt2020.coreVideoData == hex(bt2020MasteringBytes))
    let parsed = try MasteringDisplayColorVolume(coreVideoData: hex(bt2020MasteringBytes))
    #expect(parsed == bt2020)
    #expect(parsed.red.xValue == 0.708 && parsed.red.yValue == 0.292)
    #expect(parsed.maxLuminanceCandelas == 4000 && parsed.minLuminanceCandelas == 0.005)
    #expect(MasteringDisplayColorVolume.byteCount == 24)
}

@Test func contentLightLevelBytesMatchHandEncodedVector() throws {
    #expect(cll.coreVideoData == hex(cllBytes))
    #expect(try ContentLightLevel(coreVideoData: hex(cllBytes)) == cll)
    #expect(ContentLightLevel.byteCount == 4)
}

@Test func hdrBlobsParseFromDataSlices() throws {
    // A slice keeps its parent's indices; parsing must not assume startIndex == 0.
    let padded = hex("FFFF" + p3MasteringBytes + cllBytes + "FF")
    #expect(try MasteringDisplayColorVolume(coreVideoData: padded[2..<26]) == p3Mastering)
    #expect(try ContentLightLevel(coreVideoData: padded[26..<30]) == cll)
}

@Test func malformedHDRBlobsThrow() {
    for count in [0, 1, 4, 23, 25, 48] {
        #expect(throws: VideoMetadataError.invalidLength(.masteringDisplayColorVolume, expected: 24, actual: count)) {
            try MasteringDisplayColorVolume(coreVideoData: Data(repeating: 0, count: count))
        }
    }
    for count in [0, 3, 5, 24] {
        #expect(throws: VideoMetadataError.invalidLength(.contentLightLevel, expected: 4, actual: count)) {
            try ContentLightLevel(coreVideoData: Data(repeating: 0, count: count))
        }
    }
}

@Test func masteringDisplayRanges() throws {
    // CTA-861-G's "unknown" zeros are outside H.265 D.3.28's specified ranges: they parse and round-trip,
    // and strict validation rejects them.
    let zeros = try MasteringDisplayColorVolume(coreVideoData: Data(repeating: 0, count: 24))
    #expect(zeros.coreVideoData == Data(repeating: 0, count: 24))
    #expect(throws: VideoMetadataError.outOfRange(.chromaticityX, value: 0)) { try zeros.validateSpecifiedRanges() }
    try p3Mastering.validateSpecifiedRanges()

    var equalLimits = p3Mastering
    equalLimits.maxLuminance = 50_000
    equalLimits.minLuminance = 50_000
    #expect(throws: VideoMetadataError.outOfRange(.minLuminance, value: 50_000)) {
        try equalLimits.validateSpecifiedRanges()
    }
    #expect(throws: VideoMetadataError.outOfRange(.chromaticityX, value: 0.75)) {
        try MasteringDisplayColorVolume.Chromaticity(encodingX: 0.75, y: 0.3)
    }
    let nanError = #expect(throws: VideoMetadataError.self) {
        try MasteringDisplayColorVolume.Chromaticity(encodingX: 0.3, y: .nan)
    }
    if case .outOfRange(.chromaticityY, let value) = nanError { #expect(value.isNaN) } else { Issue.record("\(String(describing: nanError))") }
    #expect(throws: VideoMetadataError.outOfRange(.maxLuminance, value: 10_001)) {
        try MasteringDisplayColorVolume(
            red: SIMD2(0.68, 0.32), green: SIMD2(0.265, 0.69), blue: SIMD2(0.15, 0.06), whitePoint: d65,
            maxLuminanceCandelas: 10_001, minLuminanceCandelas: 0.0001)
    }
    #expect(throws: VideoMetadataError.outOfRange(.minLuminance, value: 0)) {
        try MasteringDisplayColorVolume(
            red: SIMD2(0.68, 0.32), green: SIMD2(0.265, 0.69), blue: SIMD2(0.15, 0.06), whitePoint: d65,
            maxLuminanceCandelas: 1000, minLuminanceCandelas: 0)
    }
}

// MARK: - CoreVideo code points

@Test func everyCodePointRoundTripsOrThrows() throws {
    // A code point either reads back as itself, reads back as 1 for the documented BT.709-equivalent transfers,
    // or throws. Nothing silently becomes another value.
    var counts = (stored: 0, thrown: 0)
    func check(_ code: UInt8, _ write: () throws(VideoMetadataError) -> String?, _ read: (String) throws -> UInt8,
        equivalent: Set<UInt8> = []) throws
    {
        do {
            guard let string = try write() else {
                #expect(code == 2, "Only unspecified (2) has no attachment")
                return
            }
            let back = try read(string)
            #expect(back == code || (equivalent.contains(code) && back == 1), "code \(code) read back as \(back)")
            counts.stored += 1
        } catch {
            guard let error = error as? VideoMetadataError, case .unsupportedCodePoint(_, let rejected, "CoreVideo") = error,
                rejected == code
            else {
                Issue.record("code \(code): \(error)")
                return
            }
            counts.thrown += 1
        }
    }
    for code in UInt8.min...UInt8.max {
        try check(code, { () throws(VideoMetadataError) in try VideoColorBridge.attachmentValue(for: CICPColorPrimaries(rawValue: code)) },
            { try VideoColorBridge.primaries(attachmentValue: $0).rawValue })
        try check(code, { () throws(VideoMetadataError) in try VideoColorBridge.attachmentValue(for: CICPTransferCharacteristics(rawValue: code)) },
            { try VideoColorBridge.transfer(attachmentValue: $0).rawValue }, equivalent: [6, 14, 15])
        try check(code, { () throws(VideoMetadataError) in try VideoColorBridge.attachmentValue(for: CICPMatrixCoefficients(rawValue: code)) },
            { try VideoColorBridge.matrix(attachmentValue: $0).rawValue })
    }
    print("CoreVideo code points stored exactly or as a documented equivalent:", counts.stored, "rejected:", counts.thrown)
    #expect(try VideoColorBridge.attachmentValue(for: CICPColorPrimaries.unspecified) == nil)
    #expect(throws: VideoMetadataError.unsupportedCodePoint(.primaries, code: 0, destination: "CoreVideo")) {
        try VideoColorBridge.attachmentValue(for: CICPColorPrimaries(rawValue: 0))
    }
    #expect(throws: VideoMetadataError.unsupportedCodePoint(.matrix, code: 0, destination: "CoreVideo")) {
        try VideoColorBridge.attachmentValue(for: CICPMatrixCoefficients.identity)
    }
}

@Test func codePointStringsMatchCoreVideoConstants() throws {
    #expect(try VideoColorBridge.attachmentValue(for: CICPColorPrimaries.bt709) == kCVImageBufferColorPrimaries_ITU_R_709_2 as String)
    #expect(try VideoColorBridge.attachmentValue(for: CICPColorPrimaries.bt2020) == kCVImageBufferColorPrimaries_ITU_R_2020 as String)
    #expect(try VideoColorBridge.attachmentValue(for: CICPColorPrimaries.p3D65) == kCVImageBufferColorPrimaries_P3_D65 as String)
    #expect(try VideoColorBridge.attachmentValue(for: CICPColorPrimaries.p22) == kCVImageBufferColorPrimaries_P22 as String)
    #expect(try VideoColorBridge.primaries(attachmentValue: kCVImageBufferColorPrimaries_EBU_3213 as String) == .bt601_625)
    #expect(try VideoColorBridge.attachmentValue(for: CICPTransferCharacteristics.pq) == kCVImageBufferTransferFunction_SMPTE_ST_2084_PQ as String)
    #expect(try VideoColorBridge.attachmentValue(for: CICPTransferCharacteristics.hlg) == kCVImageBufferTransferFunction_ITU_R_2100_HLG as String)
    #expect(try VideoColorBridge.attachmentValue(for: CICPTransferCharacteristics.bt2020TenBit) == kCVImageBufferTransferFunction_ITU_R_709_2 as String)
    #expect(try VideoColorBridge.attachmentValue(for: CICPMatrixCoefficients.bt2020NonConstant) == kCVImageBufferYCbCrMatrix_ITU_R_2020 as String)
    for location in ChromaLocation.allCases {
        #expect(try VideoColorBridge.chromaLocation(attachmentValue: VideoColorBridge.attachmentValue(for: location)) == location)
    }
    #expect(VideoColorBridge.attachmentValue(for: .topLeft) == kCVImageBufferChromaLocation_TopLeft as String)
    #expect(VideoColorBridge.attachmentValue(for: .left) == kCVImageBufferChromaLocation_Left as String)
    #expect(throws: VideoMetadataError.unrecognizedValue(.chromaLocation, value: kCVImageBufferChromaLocation_DV420 as String)) {
        try VideoColorBridge.chromaLocation(attachmentValue: kCVImageBufferChromaLocation_DV420 as String)
    }
    #expect(throws: VideoMetadataError.unrecognizedValue(.primaries, value: "Bogus")) {
        try VideoColorBridge.primaries(attachmentValue: "Bogus")
    }
}

@Test(arguments: m3cFormats) func pixelFormatRanges(_ testCase: PixelFormatCase) throws {
    #expect(try VideoColorBridge.signalRange(pixelFormat: testCase.format) == testCase.range)
}

// MARK: - Pixel buffers

@Test(arguments: m3cFormats) func pixelBufferRoundTrip(_ testCase: PixelFormatCase) throws {
    guard let buffer = requireBuffer(testCase) else { return }
    let metadata = hdrMetadata(testCase)
    try VideoColorBridge.setMetadata(metadata, on: buffer)
    #expect(try VideoColorBridge.metadata(of: buffer) == metadata)

    // Frozen attachment encodings, all propagated.
    let primaries = attachment(buffer, kCVImageBufferColorPrimariesKey)
    #expect(primaries.value as? String == "ITU_R_2020" && primaries.mode == .shouldPropagate)
    #expect(attachment(buffer, kCVImageBufferTransferFunctionKey).value as? String == "SMPTE_ST_2084_PQ")
    #expect(attachment(buffer, kCVImageBufferYCbCrMatrixKey).value as? String == (testCase.isRGB ? nil : "ITU_R_2020"))
    #expect(attachment(buffer, kCVImageBufferChromaLocationTopFieldKey).value as? String == "TopLeft")
    #expect(attachment(buffer, kCVImageBufferChromaLocationBottomFieldKey).value as? String == "TopLeft")
    let mdcv = attachment(buffer, kCVImageBufferMasteringDisplayColorVolumeKey)
    #expect(mdcv.value as? Data == hex(p3MasteringBytes) && mdcv.mode == .shouldPropagate)
    #expect(attachment(buffer, kCVImageBufferContentLightLevelInfoKey).value as? Data == hex(cllBytes))

    // SDR 709 with a gamma level on top of the HDR tags: stale keys go, gamma stays beside the transfer.
    let sdr = VideoColorMetadata(signal: VideoSignalDescription(
        primaries: .bt709, transfer: .bt709, matrix: testCase.isRGB ? .identity : .bt709, range: testCase.range,
        gammaLevel: 2.4))
    try VideoColorBridge.setMetadata(sdr, on: buffer)
    #expect(try VideoColorBridge.metadata(of: buffer) == sdr)
    #expect(attachment(buffer, kCVImageBufferMasteringDisplayColorVolumeKey).value == nil)
    #expect(attachment(buffer, kCVImageBufferContentLightLevelInfoKey).value == nil)
    #expect(attachment(buffer, kCVImageBufferChromaLocationTopFieldKey).value == nil)
    #expect((attachment(buffer, kCVImageBufferGammaLevelKey).value as? NSNumber)?.doubleValue == 2.4)

    // (1, 2, 1) with an explicit gamma: the transfer is UseGamma.
    let useGamma = VideoColorMetadata(signal: VideoSignalDescription(
        primaries: .bt709, transfer: .unspecified, matrix: testCase.isRGB ? .identity : .bt709,
        range: testCase.range, gammaLevel: 2.4))
    try VideoColorBridge.setMetadata(useGamma, on: buffer)
    #expect(attachment(buffer, kCVImageBufferTransferFunctionKey).value as? String
        == kCVImageBufferTransferFunction_UseGamma as String)
    #expect(try VideoColorBridge.metadata(of: buffer) == useGamma)

    // All unspecified: every key is removed.
    let empty = VideoColorMetadata(signal: VideoSignalDescription(
        primaries: .unspecified, transfer: .unspecified, matrix: testCase.isRGB ? .identity : .unspecified,
        range: testCase.range))
    try VideoColorBridge.setMetadata(empty, on: buffer)
    #expect(try VideoColorBridge.metadata(of: buffer) == empty)
    for key in [kCVImageBufferColorPrimariesKey, kCVImageBufferTransferFunctionKey, kCVImageBufferGammaLevelKey,
        kCVImageBufferYCbCrMatrixKey]
    {
        #expect(attachment(buffer, key).value == nil)
    }
}

@Test(arguments: m3cFormats) func pixelBufferRejectsMismatchedRange(_ testCase: PixelFormatCase) throws {
    guard let buffer = requireBuffer(testCase) else { return }
    var metadata = hdrMetadata(testCase)
    let other: VideoSignalRange = testCase.range == .full ? .narrow : .full
    metadata.signal.range = other
    #expect(throws: VideoMetadataError.rangeMismatch(pixelFormat: testCase.format, formatRange: testCase.range, requested: other)) {
        try VideoColorBridge.setMetadata(metadata, on: buffer)
    }
    #expect(attachment(buffer, kCVImageBufferColorPrimariesKey).value == nil)
}

@Test func pixelBufferMatrixRulesByModel() throws {
    let yuv = try #require(makeBuffer(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange))
    let rgb = try #require(makeBuffer(kCVPixelFormatType_64RGBAHalf))
    let identity = VideoColorMetadata(signal: .init(primaries: .bt709, transfer: .bt709, matrix: .identity))
    #expect(throws: VideoMetadataError.unsupportedCodePoint(.matrix, code: 0, destination: "CoreVideo")) {
        try VideoColorBridge.setMetadata(identity, on: yuv)
    }
    let unspecified = VideoColorMetadata(signal: .init(primaries: .bt709, transfer: .bt709, matrix: .unspecified, range: .full))
    #expect(throws: VideoMetadataError.unsupportedCodePoint(.matrix, code: 2, destination: "CoreVideo RGB pixel format")) {
        try VideoColorBridge.setMetadata(unspecified, on: rgb)
    }
    // An RGB buffer may still carry the matrix of the Y'CbCr source it came from.
    let decoded = VideoColorMetadata(signal: .init(primaries: .bt709, transfer: .bt709, matrix: .bt709, range: .full))
    try VideoColorBridge.setMetadata(decoded, on: rgb)
    #expect(try VideoColorBridge.metadata(of: rgb) == decoded)
}

@Test func bt709EquivalentTransfersReadBackAsBT709() throws {
    let buffer = try #require(makeBuffer(kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange))
    for transfer: CICPTransferCharacteristics in [.bt601, .bt2020TenBit, .bt2020TwelveBit] {
        let written = VideoColorMetadata(signal: .init(primaries: .bt2020, transfer: transfer, matrix: .bt2020NonConstant))
        try VideoColorBridge.setMetadata(written, on: buffer)
        #expect(try VideoColorBridge.metadata(of: buffer).signal.transfer == .bt709)
    }
}

@Test func malformedAttachmentsThrow() throws {
    let buffer = try #require(makeBuffer(kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange))
    func expectFailure(_ key: CFString, _ value: CFTypeRef, _ error: VideoMetadataError) {
        CVBufferSetAttachment(buffer, key, value, .shouldPropagate)
        #expect(throws: error) { try VideoColorBridge.metadata(of: buffer) }
        CVBufferRemoveAttachment(buffer, key)
    }
    expectFailure(kCVImageBufferColorPrimariesKey, "NotAPrimary" as CFString, .unrecognizedValue(.primaries, value: "NotAPrimary"))
    expectFailure(kCVImageBufferColorPrimariesKey, 1 as CFNumber, .invalidValueType(.primaries))
    expectFailure(kCVImageBufferYCbCrMatrixKey, "NotAMatrix" as CFString, .unrecognizedValue(.matrix, value: "NotAMatrix"))
    expectFailure(kCVImageBufferTransferFunctionKey, kCVImageBufferTransferFunction_UseGamma,
        .unrecognizedValue(.transfer, value: kCVImageBufferTransferFunction_UseGamma as String))
    expectFailure(kCVImageBufferGammaLevelKey, "2.2" as CFString, .invalidValueType(.gammaLevel))
    expectFailure(kCVImageBufferGammaLevelKey, -1.0 as CFNumber, .outOfRange(.gammaLevel, value: -1))
    expectFailure(kCVImageBufferChromaLocationTopFieldKey, kCVImageBufferChromaLocation_DV420,
        .unrecognizedValue(.chromaLocation, value: kCVImageBufferChromaLocation_DV420 as String))
    expectFailure(kCVImageBufferChromaLocationBottomFieldKey, kCVImageBufferChromaLocation_Left, .fieldChromaLocationsDiffer)
    expectFailure(kCVImageBufferMasteringDisplayColorVolumeKey, Data(count: 23) as CFData,
        .invalidLength(.masteringDisplayColorVolume, expected: 24, actual: 23))
    expectFailure(kCVImageBufferMasteringDisplayColorVolumeKey, Data(count: 25) as CFData,
        .invalidLength(.masteringDisplayColorVolume, expected: 24, actual: 25))
    expectFailure(kCVImageBufferContentLightLevelInfoKey, Data(count: 2) as CFData,
        .invalidLength(.contentLightLevel, expected: 4, actual: 2))
    expectFailure(kCVImageBufferContentLightLevelInfoKey, "03E80190" as CFString, .invalidValueType(.contentLightLevel))

    // Apple Log has no H.273 transfer, so it fails instead of reading as unspecified; a write clears it.
    CVBufferSetAttachment(buffer, kCVImageBufferLogTransferFunctionKey, kCVImageBufferLogTransferFunction_AppleLog, .shouldPropagate)
    CVBufferSetAttachment(buffer, kCMFormatDescriptionExtension_LogTransferFunction,
                          kCVImageBufferLogTransferFunction_AppleLog, .shouldPropagate)
    #expect(throws: VideoMetadataError.unrecognizedValue(.transfer, value: kCVImageBufferLogTransferFunction_AppleLog as String)) {
        try VideoColorBridge.metadata(of: buffer)
    }
    let hlg = VideoColorMetadata(signal: .init(primaries: .bt2020, transfer: .hlg, matrix: .bt2020NonConstant))
    try VideoColorBridge.setMetadata(hlg, on: buffer)
    #expect(attachment(buffer, kCVImageBufferLogTransferFunctionKey).value == nil)
    #expect(attachment(buffer, kCMFormatDescriptionExtension_LogTransferFunction).value == nil)
    #expect(try VideoColorBridge.metadata(of: buffer) == hlg)
    try VideoColorBridge.setMetadata(.init(signal: .init(primaries: .unspecified, transfer: .unspecified, matrix: .unspecified)), on: buffer)

    // A gamma level without a transfer attachment reads as unspecified transfer plus the gamma.
    CVBufferSetAttachment(buffer, kCVImageBufferGammaLevelKey, 2.2 as CFNumber, .shouldPropagate)
    #expect(try VideoColorBridge.metadata(of: buffer).signal
        == .init(primaries: .unspecified, transfer: .unspecified, matrix: .unspecified, gammaLevel: 2.2))
    // Invalid writes change nothing.
    let bad = VideoColorMetadata(signal: .init(primaries: .bt709, transfer: .bt709, matrix: .bt709, gammaLevel: .infinity))
    #expect(throws: VideoMetadataError.outOfRange(.gammaLevel, value: .infinity)) { try VideoColorBridge.setMetadata(bad, on: buffer) }
    #expect(attachment(buffer, kCVImageBufferColorPrimariesKey).value == nil)
}

// MARK: - Format descriptions

@Test(arguments: m3cFormats) func formatDescriptionFromPixelBuffer(_ testCase: PixelFormatCase) throws {
    guard let buffer = requireBuffer(testCase) else { return }
    let metadata = hdrMetadata(testCase)
    try VideoColorBridge.setMetadata(metadata, on: buffer)
    let description = try VideoColorBridge.makeFormatDescription(for: buffer)
    #expect(CMFormatDescriptionGetMediaSubType(description) == testCase.format)
    #expect(try VideoColorBridge.metadata(of: description) == metadata)
}

@Test(arguments: m3cFormats) func formatDescriptionForPixelFormat(_ testCase: PixelFormatCase) throws {
    let metadata = hdrMetadata(testCase)
    let description = try VideoColorBridge.makeFormatDescription(
        codecType: testCase.format, width: 64, height: 32, metadata: metadata)
    #expect(try VideoColorBridge.metadata(of: description) == metadata)
    var wrong = metadata
    wrong.signal.range = testCase.range == .full ? .narrow : .full
    #expect(throws: VideoMetadataError.rangeMismatch(pixelFormat: testCase.format, formatRange: testCase.range, requested: wrong.signal.range)) {
        try VideoColorBridge.makeFormatDescription(codecType: testCase.format, width: 64, height: 32, metadata: wrong)
    }
}

@Test func compressedFormatDescriptionRoundTrip() throws {
    for range: VideoSignalRange in [.narrow, .full] {
        let metadata = VideoColorMetadata(
            signal: .init(primaries: .bt2020, transfer: .hlg, matrix: .bt2020NonConstant, range: range, chromaLocation: .left),
            masteringDisplay: p3Mastering, contentLightLevel: cll)
        let description = try VideoColorBridge.makeFormatDescription(
            codecType: kCMVideoCodecType_HEVC, width: 3840, height: 2160, metadata: metadata,
            additionalExtensions: [kCMFormatDescriptionExtension_FormatName: "HEVC" as CFString])
        #expect(try VideoColorBridge.metadata(of: description) == metadata)
        let extensions = try #require(CMFormatDescriptionGetExtensions(description) as? [String: Any])
        #expect(extensions[kCMFormatDescriptionExtension_FullRangeVideo as String] as? Bool == (range == .full))
        #expect(extensions[kCMFormatDescriptionExtension_MasteringDisplayColorVolume as String] as? Data == hex(p3MasteringBytes))
        #expect(extensions[kCMFormatDescriptionExtension_FormatName as String] as? String == "HEVC")
    }
    // No FullRangeVideo extension on a compressed format reads as narrow (CMFormatDescription.h default).
    var bare: CMVideoFormatDescription?
    #expect(CMVideoFormatDescriptionCreate(allocator: nil, codecType: kCMVideoCodecType_HEVC, width: 64, height: 32,
        extensions: nil, formatDescriptionOut: &bare) == noErr)
    #expect(try VideoColorBridge.metadata(of: try #require(bare)).signal.range == .narrow)
}

@Test func reusedExtensionsRespectRGBIdentity() throws {
    let rgb = VideoColorMetadata(signal: .init(primaries: .bt709, transfer: .bt709, matrix: .identity, range: .full))
    let format = try VideoColorBridge.makeFormatDescription(
        codecType: kCVPixelFormatType_32BGRA, width: 16, height: 16, metadata: rgb,
        additionalExtensions: [kCVImageBufferYCbCrMatrixKey: kCVImageBufferYCbCrMatrix_ITU_R_709_2,
                               kCMFormatDescriptionExtension_FullRangeVideo: false])
    #expect(CMFormatDescriptionGetExtension(format, extensionKey: kCVImageBufferYCbCrMatrixKey) == nil)
    #expect(try VideoColorBridge.metadata(of: format) == rgb)
}

@Test func reusedExtensionsClearAbsentColorFields() throws {
    let hdr = VideoColorMetadata(
        signal: .init(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant, range: .full,
                      chromaLocation: .left), masteringDisplay: p3Mastering, contentLightLevel: cll)
    let codec = kCMVideoCodecType_HEVC
    var previous = try VideoColorBridge.formatDescriptionExtensions(for: hdr, codecType: codec)
    previous[kCMFormatDescriptionExtension_FormatName] = "HEVC" as CFString
    previous[kCVImageBufferGammaLevelKey] = 2.2 as CFNumber
    previous[kCVImageBufferLogTransferFunctionKey] = kCVImageBufferLogTransferFunction_AppleLog
    previous[kCMFormatDescriptionExtension_LogTransferFunction] = kCVImageBufferLogTransferFunction_AppleLog
    for signal in [
        VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709, range: .narrow),
        VideoSignalDescription(primaries: .unspecified, transfer: .unspecified, matrix: .unspecified, range: .narrow)
    ] {
        let metadata = VideoColorMetadata(signal: signal)
        let format = try VideoColorBridge.makeFormatDescription(
            codecType: codec, width: 64, height: 32, metadata: metadata, additionalExtensions: previous)
        let extensions = try #require(CMFormatDescriptionGetExtensions(format) as? [String: Any])
        #expect(extensions[kCMFormatDescriptionExtension_FormatName as String] as? String == "HEVC")
        #expect(extensions[kCMFormatDescriptionExtension_FullRangeVideo as String] as? Bool == false)
        for key in [kCVImageBufferGammaLevelKey, kCVImageBufferLogTransferFunctionKey,
                    kCMFormatDescriptionExtension_LogTransferFunction, kCVImageBufferChromaLocationTopFieldKey,
                    kCVImageBufferChromaLocationBottomFieldKey, kCVImageBufferMasteringDisplayColorVolumeKey,
                    kCVImageBufferContentLightLevelInfoKey] {
            #expect(extensions[key as String] == nil)
        }
        #expect(try VideoColorBridge.metadata(of: format) == metadata)
    }
}

@Test func formatDescriptionRejectsContradictoryRange() throws {
    var description: CMVideoFormatDescription?
    let extensions = [kCMFormatDescriptionExtension_FullRangeVideo: kCFBooleanTrue] as CFDictionary
    #expect(CMVideoFormatDescriptionCreate(allocator: nil, codecType: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
        width: 64, height: 32, extensions: extensions, formatDescriptionOut: &description) == noErr)
    #expect(throws: VideoMetadataError.rangeMismatch(pixelFormat: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, formatRange: .narrow, requested: .full)) {
        try VideoColorBridge.metadata(of: try #require(description))
    }
}

// MARK: - AVFoundation

@Test func writerSettingsRoundTrip() throws {
    let hdr10 = VideoColorMetadata(
        signal: .init(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant, range: .narrow),
        masteringDisplay: p3Mastering, contentLightLevel: cll)
    var settings: [String: Any] = [
        AVVideoCodecKey: AVVideoCodecType.hevc,
        AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 20_000_000],
    ]
    try VideoColorBridge.applyWriterSettings(hdr10, to: &settings)
    let color = try #require(settings[AVVideoColorPropertiesKey] as? [String: String])
    #expect(color == [
        AVVideoColorPrimariesKey: AVVideoColorPrimaries_ITU_R_2020,
        AVVideoTransferFunctionKey: AVVideoTransferFunction_SMPTE_ST_2084_PQ,
        AVVideoYCbCrMatrixKey: AVVideoYCbCrMatrix_ITU_R_2020,
    ])
    let compression = try #require(settings[AVVideoCompressionPropertiesKey] as? [String: Any])
    #expect(compression[AVVideoAverageBitRateKey] as? Int == 20_000_000)
    #expect(compression[kVTCompressionPropertyKey_MasteringDisplayColorVolume as String] as? Data == hex(p3MasteringBytes))
    #expect(compression[kVTCompressionPropertyKey_ContentLightLevelInfo as String] as? Data == hex(cllBytes))
    #expect(try VideoColorBridge.metadata(fromWriterSettings: settings, range: .narrow) == hdr10)

    // Rewriting with SDR metadata drops the HDR entries and keeps the caller's own.
    let sdr = VideoColorMetadata(signal: .init(primaries: .p3D65, transfer: .sRGB, matrix: .bt709, range: .full, gammaLevel: 2.2))
    try VideoColorBridge.applyWriterSettings(sdr, to: &settings)
    let sdrCompression = try #require(settings[AVVideoCompressionPropertiesKey] as? [String: Any])
    #expect(sdrCompression[kVTCompressionPropertyKey_MasteringDisplayColorVolume as String] == nil)
    #expect(sdrCompression[AVVideoAverageBitRateKey] as? Int == 20_000_000)
    #expect(sdrCompression[kVTCompressionPropertyKey_GammaLevel as String] as? Double == 2.2)
    #expect(try VideoColorBridge.metadata(fromWriterSettings: settings, range: .full) == sdr)
}

@Test func writerSettingsRejectWhatAVFoundationCannotCarry() throws {
    func fails(_ signal: VideoSignalDescription, _ error: VideoMetadataError) {
        var settings: [String: Any] = [:]
        #expect(throws: error) { try VideoColorBridge.applyWriterSettings(.init(signal: signal), to: &settings) }
        #expect(settings.isEmpty)
    }
    let destination = "AVFoundation output settings"
    fails(.init(primaries: .dciP3, transfer: .pq, matrix: .bt709), .unsupportedCodePoint(.primaries, code: 11, destination: destination))
    fails(.init(primaries: .bt709, transfer: .unspecified, matrix: .bt709, gammaLevel: 2.4),
        .unsupportedCodePoint(.transfer, code: 2, destination: destination))
    fails(.init(primaries: .bt709, transfer: .bt709, matrix: .bt601_625), .unsupportedCodePoint(.matrix, code: 5, destination: destination))
    fails(.init(primaries: .bt709, transfer: .bt709, matrix: .identity), .unsupportedCodePoint(.matrix, code: 0, destination: "CoreVideo"))
    fails(.init(primaries: .bt709, transfer: .bt709, matrix: .bt709, chromaLocation: .left),
        .notRepresentable(.chromaLocation, destination: destination))
    #expect(throws: VideoMetadataError.invalidValueType(.primaries)) {
        try VideoColorBridge.metadata(fromWriterSettings: [:], range: .narrow)
    }
    let badBlob: [String: Any] = [
        AVVideoColorPropertiesKey: try VideoColorBridge.colorProperties(for: .init(primaries: .bt709, transfer: .bt709, matrix: .bt709)),
        AVVideoCompressionPropertiesKey: [kVTCompressionPropertyKey_ContentLightLevelInfo as String: Data(count: 5)],
    ]
    #expect(throws: VideoMetadataError.invalidLength(.contentLightLevel, expected: 4, actual: 5)) {
        try VideoColorBridge.metadata(fromWriterSettings: badBlob, range: .narrow)
    }
}
