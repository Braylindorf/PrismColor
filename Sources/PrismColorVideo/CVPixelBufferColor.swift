import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import PrismColorCore
import VideoToolbox

/// Reads and writes `VideoColorMetadata` on CoreVideo image buffers (attachments), CoreMedia video format
/// descriptions (extensions) and AVFoundation asset-writer output settings.
///
/// Code points travel as CoreVideo's strings, converted with CoreVideo's own functions
/// (`CVColorPrimariesGetStringForIntegerCodePoint` and its siblings, CVImageBuffer.h). Each write converts the
/// string back and accepts it only when it reads as the same code point, with one exception: CoreVideo stores
/// transfer 6, 14 and 15 as `ITU_R_709_2`, which reads back as 1, and H.273 Table 3 states those four values are
/// "functionally the same". Every other code point CoreVideo cannot store exactly throws.
public enum VideoColorBridge {
    // MARK: Code points

    /// CoreVideo's string for a primaries code point, or nil for `.unspecified` (the attachment is then absent).
    public static func attachmentValue(for primaries: CICPColorPrimaries) throws(VideoMetadataError) -> String? {
        try string(
            primaries.rawValue, .primaries, CVColorPrimariesGetStringForIntegerCodePoint,
            CVColorPrimariesGetIntegerCodePointForString)
    }

    /// CoreVideo's string for a transfer code point, or nil for `.unspecified`.
    public static func attachmentValue(for transfer: CICPTransferCharacteristics) throws(VideoMetadataError)
        -> String?
    {
        try string(
            transfer.rawValue, .transfer, CVTransferFunctionGetStringForIntegerCodePoint,
            CVTransferFunctionGetIntegerCodePointForString)
    }

    /// CoreVideo's string for a matrix code point, or nil for `.unspecified`. CoreVideo has no string for
    /// `.identity` (0), so it throws here; on RGB pixel formats `.identity` is the absence of the attachment.
    public static func attachmentValue(for matrix: CICPMatrixCoefficients) throws(VideoMetadataError) -> String? {
        try string(
            matrix.rawValue, .matrix, CVYCbCrMatrixGetStringForIntegerCodePoint,
            CVYCbCrMatrixGetIntegerCodePointForString)
    }

    public static func primaries(attachmentValue: String) throws(VideoMetadataError) -> CICPColorPrimaries {
        CICPColorPrimaries(rawValue: try code(attachmentValue, .primaries, CVColorPrimariesGetIntegerCodePointForString))
    }

    public static func transfer(attachmentValue: String) throws(VideoMetadataError) -> CICPTransferCharacteristics {
        CICPTransferCharacteristics(
            rawValue: try code(attachmentValue, .transfer, CVTransferFunctionGetIntegerCodePointForString))
    }

    public static func matrix(attachmentValue: String) throws(VideoMetadataError) -> CICPMatrixCoefficients {
        CICPMatrixCoefficients(rawValue: try code(attachmentValue, .matrix, CVYCbCrMatrixGetIntegerCodePointForString))
    }

    /// CoreVideo's chroma location string. CVImageBuffer.h's descriptions of `Left`, `Center`, `TopLeft`, `Top`,
    /// `BottomLeft` and `Bottom` match H.273 Table 8 types 0 to 5.
    public static func attachmentValue(for location: ChromaLocation) -> String {
        chromaStrings[Int(location.rawValue)] as String
    }

    /// The H.273 type for a CoreVideo chroma location string. `DV420` has no H.273 type and throws.
    public static func chromaLocation(attachmentValue: String) throws(VideoMetadataError) -> ChromaLocation {
        guard let index = chromaStrings.firstIndex(where: { ($0 as String) == attachmentValue }),
            let location = ChromaLocation(rawValue: UInt8(index))
        else { throw .unrecognizedValue(.chromaLocation, value: attachmentValue) }
        return location
    }

    /// The range a pixel format fixes, from CoreVideo's own pixel format description
    /// (`kCVPixelFormatComponentRange`, CVPixelFormatDescription.h). Wide range and formats without a declared
    /// range throw.
    public static func signalRange(pixelFormat: OSType) throws(VideoMetadataError) -> VideoSignalRange {
        guard let range = try declaredRange(pixelFormat: pixelFormat) else {
            throw .unknownPixelFormatRange(pixelFormat: pixelFormat)
        }
        return range
    }

    // MARK: Image buffers

    /// Reads the color attachments of a pixel buffer. The range comes from the pixel format. On RGB pixel
    /// formats a missing matrix attachment reads as `.identity`. Unknown strings, a log transfer identifier
    /// (`kCVImageBufferLogTransferFunctionKey`, which has no H.273 code point), values of the wrong type,
    /// malformed blobs and differing top and bottom field chroma locations throw.
    public static func metadata(of buffer: CVImageBuffer) throws(VideoMetadataError) -> VideoColorMetadata {
        let format = try pixelFormat(of: buffer)
        let read = Source { CVBufferCopyAttachment(buffer, $0, nil) }
        return try read.metadata(range: try signalRange(pixelFormat: format), isRGB: isRGB(pixelFormat: format))
    }

    /// Replaces the color attachments of a pixel buffer, with `kCVAttachmentMode_ShouldPropagate` so that
    /// `CVBufferPropagateAttachments` and `CMVideoFormatDescriptionCreateForImageBuffer` carry them on
    /// (CVBuffer.h). Keys for nil or unspecified values are removed. The description's range must equal the
    /// pixel format's. Every value is validated before any attachment changes. A log transfer identifier is
    /// removed; `kCVImageBufferCGColorSpaceKey` and `kCVImageBufferICCProfileKey` are left as they are.
    ///
    /// Transfer `.unspecified` with a gamma level is written as `kCVImageBufferTransferFunction_UseGamma` plus the
    /// gamma level, the form `CVImageBufferCreateColorSpaceFromAttachments` reads the gamma from; a gamma level
    /// with no transfer attachment reads back the same way. Chroma location is written to both the top and
    /// bottom field keys (H.273 clause 8.7: a frame's location applies to both fields).
    public static func setMetadata(_ metadata: VideoColorMetadata, on buffer: CVImageBuffer) throws(VideoMetadataError) {
        let format = try pixelFormat(of: buffer)
        let formatRange = try signalRange(pixelFormat: format)
        guard formatRange == metadata.signal.range else {
            throw .rangeMismatch(pixelFormat: format, formatRange: formatRange, requested: metadata.signal.range)
        }
        let values = try entries(metadata, isRGB: isRGB(pixelFormat: format))
        for (key, value) in values {
            if let value {
                CVBufferSetAttachment(buffer, key, value, .shouldPropagate)
            } else {
                CVBufferRemoveAttachment(buffer, key)
            }
        }
    }

    // MARK: Format descriptions

    /// Reads the color extensions of a format description. When the media subtype is a CoreVideo pixel format the
    /// range comes from it; otherwise from `kCMFormatDescriptionExtension_FullRangeVideo`, which CMFormatDescription.h
    /// defaults to false (narrow) when absent. A full-range extension that contradicts the pixel format throws.
    public static func metadata(of format: CMFormatDescription) throws(VideoMetadataError) -> VideoColorMetadata {
        let subtype = CMFormatDescriptionGetMediaSubType(format)
        let read = Source { CMFormatDescriptionGetExtension(format, extensionKey: $0) }
        let flag = try read.bool(kCMFormatDescriptionExtension_FullRangeVideo, .range)
        let flagRange = flag.map { $0 ? VideoSignalRange.full : .narrow }
        let range: VideoSignalRange
        if let formatRange = try declaredRange(pixelFormat: subtype) {
            if let flagRange, flagRange != formatRange {
                throw .rangeMismatch(pixelFormat: subtype, formatRange: formatRange, requested: flagRange)
            }
            range = formatRange
        } else {
            range = flagRange ?? .narrow
        }
        return try read.metadata(range: range, isRGB: isRGB(pixelFormat: subtype))
    }

    /// The format description extensions for `metadata`, including `FullRangeVideo`, for a format whose media
    /// subtype is `codecType`. When `codecType` is a pixel format its range must match.
    public static func formatDescriptionExtensions(
        for metadata: VideoColorMetadata, codecType: CMVideoCodecType
    ) throws(VideoMetadataError) -> [CFString: Any] {
        try formatDescriptionExtensions(for: metadata, codecType: codecType, additionalExtensions: [:])
    }

    private static func formatDescriptionExtensions(
        for metadata: VideoColorMetadata, codecType: CMVideoCodecType, additionalExtensions: [CFString: Any]
    ) throws(VideoMetadataError) -> [CFString: Any] {
        if let formatRange = try declaredRange(pixelFormat: codecType), formatRange != metadata.signal.range {
            throw .rangeMismatch(pixelFormat: codecType, formatRange: formatRange, requested: metadata.signal.range)
        }
        var extensions = additionalExtensions
        for (key, value) in try entries(metadata, isRGB: isRGB(pixelFormat: codecType)) {
            // Absence carries meaning, including an implicit identity matrix on RGB.
            extensions[key] = value
        }
        extensions[kCMFormatDescriptionExtension_FullRangeVideo] = metadata.signal.range == .full
        return extensions
    }

    /// A video format description carrying `metadata`. Replaces the managed color and range keys in
    /// `additionalExtensions`, removing absent fields and preserving unrelated extensions.
    public static func makeFormatDescription(
        codecType: CMVideoCodecType, width: Int32, height: Int32, metadata: VideoColorMetadata,
        additionalExtensions: [CFString: Any] = [:]
    ) throws(VideoMetadataError) -> CMVideoFormatDescription {
        let extensions = try formatDescriptionExtensions(
            for: metadata, codecType: codecType, additionalExtensions: additionalExtensions)
        var description: CMVideoFormatDescription?
        let status = CMVideoFormatDescriptionCreate(
            allocator: kCFAllocatorDefault, codecType: codecType, width: width, height: height,
            extensions: extensions as CFDictionary, formatDescriptionOut: &description)
        guard status == noErr, let description else { throw .coreMediaFailure(status: status) }
        return description
    }

    /// The format description CoreMedia derives from a pixel buffer, which copies its propagated color
    /// attachments (`CMVideoFormatDescriptionGetExtensionKeysCommonWithImageBuffers`).
    public static func makeFormatDescription(for buffer: CVImageBuffer) throws(VideoMetadataError)
        -> CMVideoFormatDescription
    {
        var description: CMVideoFormatDescription?
        let status = CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault, imageBuffer: buffer, formatDescriptionOut: &description)
        guard status == noErr, let description else { throw .coreMediaFailure(status: status) }
        return description
    }

    // MARK: AVFoundation

    /// The `AVVideoColorPropertiesKey` dictionary. AVVideoSettings.h requires all three of primaries, transfer
    /// and matrix, and lists the values it accepts; an unspecified code point or one outside that list throws.
    /// The settings carry no range (the appended pixel buffers' format does), no chroma location and no
    /// gamma level.
    public static func colorProperties(for signal: VideoSignalDescription) throws(VideoMetadataError)
        -> [String: String]
    {
        func value(_ string: String?, _ allowed: [String], _ field: VideoMetadataField, _ code: UInt8)
            throws(VideoMetadataError) -> String
        {
            guard let string, allowed.contains(string) else {
                throw .unsupportedCodePoint(field, code: code, destination: avDestination)
            }
            return string
        }
        return [
            AVVideoColorPrimariesKey: try value(
                try attachmentValue(for: signal.primaries), avPrimaries, .primaries, signal.primaries.rawValue),
            AVVideoTransferFunctionKey: try value(
                try attachmentValue(for: signal.transfer), avTransfers, .transfer, signal.transfer.rawValue),
            AVVideoYCbCrMatrixKey: try value(
                try attachmentValue(for: signal.matrix), avMatrices, .matrix, signal.matrix.rawValue),
        ]
    }

    /// The `AVVideoCompressionPropertiesKey` entries for the HDR blobs and gamma level, keyed by VideoToolbox's
    /// `kVTCompressionPropertyKey_MasteringDisplayColorVolume`, `…ContentLightLevelInfo` and `…GammaLevel`.
    public static func compressionProperties(for metadata: VideoColorMetadata) throws(VideoMetadataError)
        -> [String: Any]
    {
        var properties: [String: Any] = [:]
        if let gamma = metadata.signal.gammaLevel {
            properties[kVTCompressionPropertyKey_GammaLevel as String] = try validGamma(gamma)
        }
        if let mdcv = metadata.masteringDisplay {
            properties[kVTCompressionPropertyKey_MasteringDisplayColorVolume as String] = mdcv.coreVideoData
        }
        if let cll = metadata.contentLightLevel {
            properties[kVTCompressionPropertyKey_ContentLightLevelInfo as String] = cll.coreVideoData
        }
        return properties
    }

    /// Sets `AVVideoColorPropertiesKey` and merges the HDR and gamma entries into `AVVideoCompressionPropertiesKey`
    /// of `AVAssetWriterInput` output settings. Chroma location has no AVFoundation or VideoToolbox setting and
    /// throws; attach it to the source pixel buffers instead.
    public static func applyWriterSettings(_ metadata: VideoColorMetadata, to settings: inout [String: Any])
        throws(VideoMetadataError)
    {
        if metadata.signal.chromaLocation != nil { throw .notRepresentable(.chromaLocation, destination: avDestination) }
        let color = try colorProperties(for: metadata.signal)
        let compression = try compressionProperties(for: metadata)
        var existing: [String: Any] = [:]
        if let current = settings[AVVideoCompressionPropertiesKey] {
            guard let dictionary = current as? [String: Any] else { throw .invalidValueType(.masteringDisplayColorVolume) }
            existing = dictionary
        }
        for key in [kVTCompressionPropertyKey_GammaLevel, kVTCompressionPropertyKey_MasteringDisplayColorVolume,
            kVTCompressionPropertyKey_ContentLightLevelInfo]
        {
            existing[key as String] = compression[key as String]
        }
        settings[AVVideoColorPropertiesKey] = color
        if existing.isEmpty {
            settings[AVVideoCompressionPropertiesKey] = nil
        } else {
            settings[AVVideoCompressionPropertiesKey] = existing
        }
    }

    /// Reads metadata back from output settings. The settings carry no range, so the caller states it.
    public static func metadata(fromWriterSettings settings: [String: Any], range: VideoSignalRange)
        throws(VideoMetadataError) -> VideoColorMetadata
    {
        guard let color = settings[AVVideoColorPropertiesKey] as? [String: Any] else {
            throw .invalidValueType(.primaries)
        }
        func string(_ key: String, _ field: VideoMetadataField) throws(VideoMetadataError) -> String {
            guard let value = color[key] as? String else { throw .invalidValueType(field) }
            return value
        }
        var signal = VideoSignalDescription(
            primaries: try primaries(attachmentValue: try string(AVVideoColorPrimariesKey, .primaries)),
            transfer: try transfer(attachmentValue: try string(AVVideoTransferFunctionKey, .transfer)),
            matrix: try matrix(attachmentValue: try string(AVVideoYCbCrMatrixKey, .matrix)),
            range: range)
        var metadata = VideoColorMetadata(signal: signal)
        if let compression = settings[AVVideoCompressionPropertiesKey] {
            guard let properties = compression as? [String: Any] else { throw .invalidValueType(.masteringDisplayColorVolume) }
            let read = Source { properties[$0 as String] as CFTypeRef? }
            signal.gammaLevel = try read.gamma(kVTCompressionPropertyKey_GammaLevel)
            metadata.signal = signal
            metadata.masteringDisplay = try read.data(kVTCompressionPropertyKey_MasteringDisplayColorVolume, .masteringDisplayColorVolume)
                .map { data throws(VideoMetadataError) in try MasteringDisplayColorVolume(coreVideoData: data) }
            metadata.contentLightLevel = try read.data(kVTCompressionPropertyKey_ContentLightLevelInfo, .contentLightLevel)
                .map { data throws(VideoMetadataError) in try ContentLightLevel(coreVideoData: data) }
        }
        return metadata
    }

    // MARK: - Private

    private static let avDestination = "AVFoundation output settings"
    private static let avPrimaries = [
        AVVideoColorPrimaries_ITU_R_709_2, AVVideoColorPrimaries_EBU_3213, AVVideoColorPrimaries_SMPTE_C,
        AVVideoColorPrimaries_P3_D65, AVVideoColorPrimaries_ITU_R_2020,
    ]
    private static let avTransfers = [
        AVVideoTransferFunction_ITU_R_709_2, AVVideoTransferFunction_SMPTE_240M_1995,
        AVVideoTransferFunction_SMPTE_ST_2084_PQ, AVVideoTransferFunction_ITU_R_2100_HLG,
        AVVideoTransferFunction_Linear, AVVideoTransferFunction_IEC_sRGB,
    ]
    private static let avMatrices = [
        AVVideoYCbCrMatrix_ITU_R_709_2, AVVideoYCbCrMatrix_ITU_R_601_4, AVVideoYCbCrMatrix_SMPTE_240M_1995,
        AVVideoYCbCrMatrix_ITU_R_2020,
    ]

    /// Indexed by H.273 Table 8 type.
    private static var chromaStrings: [CFString] { [
        kCVImageBufferChromaLocation_Left, kCVImageBufferChromaLocation_Center, kCVImageBufferChromaLocation_TopLeft,
        kCVImageBufferChromaLocation_Top, kCVImageBufferChromaLocation_BottomLeft, kCVImageBufferChromaLocation_Bottom,
    ] }

    /// H.273 Table 3: values 1, 6, 14 and 15 are functionally the same.
    private static let bt709Transfers: Set<UInt8> = [1, 6, 14, 15]

    private static func string(
        _ code: UInt8, _ field: VideoMetadataField, _ toString: (Int32) -> Unmanaged<CFString>?,
        _ toCode: (CFString?) -> Int32
    ) throws(VideoMetadataError) -> String? {
        if code == 2 { return nil }
        guard let string = toString(Int32(code))?.takeUnretainedValue() else {
            throw .unsupportedCodePoint(field, code: code, destination: "CoreVideo")
        }
        let back = toCode(string)
        let equivalent = field == .transfer && bt709Transfers.contains(code) && back == 1
        guard back == Int32(code) || equivalent else {
            throw .unsupportedCodePoint(field, code: code, destination: "CoreVideo")
        }
        return string as String
    }

    private static func code(_ string: String, _ field: VideoMetadataField, _ toCode: (CFString?) -> Int32)
        throws(VideoMetadataError) -> UInt8
    {
        // CoreVideo returns 2 for strings it does not recognize (CVImageBuffer.h).
        let code = toCode(string as CFString)
        guard code != 2, let byte = UInt8(exactly: code) else { throw .unrecognizedValue(field, value: string) }
        return byte
    }

    private static func pixelFormat(of buffer: CVImageBuffer) throws(VideoMetadataError) -> OSType {
        guard CFGetTypeID(buffer) == CVPixelBufferGetTypeID() else { throw .notAPixelBuffer }
        return CVPixelBufferGetPixelFormatType(buffer)
    }

    private static func formatDescription(_ pixelFormat: OSType) -> [String: Any]? {
        CVPixelFormatDescriptionCreateWithPixelFormatType(kCFAllocatorDefault, pixelFormat) as? [String: Any]
    }

    /// nil when `pixelFormat` is not a CoreVideo pixel format (for example a codec type).
    private static func declaredRange(pixelFormat: OSType) throws(VideoMetadataError) -> VideoSignalRange? {
        guard let description = formatDescription(pixelFormat) else { return nil }
        let range = description[kCVPixelFormatComponentRange as String] as? String
        if range == (kCVPixelFormatComponentRange_VideoRange as String) { return .narrow }
        if range == (kCVPixelFormatComponentRange_FullRange as String) { return .full }
        throw .unknownPixelFormatRange(pixelFormat: pixelFormat)
    }

    private static func isRGB(pixelFormat: OSType) -> Bool {
        (formatDescription(pixelFormat)?[kCVPixelFormatContainsRGB as String] as? Bool) == true
    }

    private static func validGamma(_ gamma: Double) throws(VideoMetadataError) -> Double {
        guard gamma.isFinite, gamma > 0 else { throw .outOfRange(.gammaLevel, value: gamma) }
        return gamma
    }

    /// Attachment or extension values for `metadata`; nil removes the key.
    private static func entries(_ metadata: VideoColorMetadata, isRGB: Bool) throws(VideoMetadataError)
        -> [(CFString, CFTypeRef?)]
    {
        let signal = metadata.signal
        let gamma = try signal.gammaLevel.map { value throws(VideoMetadataError) in try validGamma(value) }
        var transfer = try attachmentValue(for: signal.transfer)
        if transfer == nil, gamma != nil { transfer = kCVImageBufferTransferFunction_UseGamma as String }
        let matrix: String?
        if isRGB && signal.matrix == .identity {
            matrix = nil
        } else if isRGB && signal.matrix == .unspecified {
            // An RGB format with no matrix attachment reads as identity, so unspecified cannot be stored.
            throw .unsupportedCodePoint(.matrix, code: signal.matrix.rawValue, destination: "CoreVideo RGB pixel format")
        } else {
            matrix = try attachmentValue(for: signal.matrix)
        }
        let chroma = signal.chromaLocation.map { attachmentValue(for: $0) as CFString }
        return [
            (kCVImageBufferColorPrimariesKey, try attachmentValue(for: signal.primaries) as CFString?),
            (kCVImageBufferTransferFunctionKey, transfer as CFString?),
            (kCVImageBufferLogTransferFunctionKey, nil),
            (kCMFormatDescriptionExtension_LogTransferFunction, nil),
            (kCVImageBufferGammaLevelKey, gamma as CFNumber?),
            (kCVImageBufferYCbCrMatrixKey, matrix as CFString?),
            (kCVImageBufferChromaLocationTopFieldKey, chroma),
            (kCVImageBufferChromaLocationBottomFieldKey, chroma),
            (kCVImageBufferMasteringDisplayColorVolumeKey, metadata.masteringDisplay?.coreVideoData as CFData?),
            (kCVImageBufferContentLightLevelInfoKey, metadata.contentLightLevel?.coreVideoData as CFData?),
        ]
    }

    /// Typed reads from an attachment or extension lookup.
    private struct Source {
        let value: (CFString) -> CFTypeRef?

        func string(_ key: CFString, _ field: VideoMetadataField) throws(VideoMetadataError) -> String? {
            guard let raw = value(key) else { return nil }
            guard CFGetTypeID(raw) == CFStringGetTypeID(), let string = raw as? String else {
                throw .invalidValueType(field)
            }
            return string
        }

        func data(_ key: CFString, _ field: VideoMetadataField) throws(VideoMetadataError) -> Data? {
            guard let raw = value(key) else { return nil }
            guard CFGetTypeID(raw) == CFDataGetTypeID(), let data = raw as? Data else { throw .invalidValueType(field) }
            return data
        }

        func gamma(_ key: CFString) throws(VideoMetadataError) -> Double? {
            guard let raw = value(key) else { return nil }
            guard CFGetTypeID(raw) == CFNumberGetTypeID(), let number = raw as? NSNumber else {
                throw .invalidValueType(.gammaLevel)
            }
            return try validGamma(number.doubleValue)
        }

        func bool(_ key: CFString, _ field: VideoMetadataField) throws(VideoMetadataError) -> Bool? {
            guard let raw = value(key) else { return nil }
            if CFGetTypeID(raw) == CFBooleanGetTypeID(), let flag = raw as? Bool { return flag }
            if CFGetTypeID(raw) == CFNumberGetTypeID(), let number = raw as? NSNumber {
                switch number.intValue {
                case 0 where number.doubleValue == 0: return false
                case 1 where number.doubleValue == 1: return true
                default: break
                }
            }
            throw .invalidValueType(field)
        }

        func metadata(range: VideoSignalRange, isRGB: Bool) throws(VideoMetadataError) -> VideoColorMetadata {
            // A log curve identifier (Apple Log) replaces the transfer attachment and has no H.273 code point.
            for key in [kCVImageBufferLogTransferFunctionKey, kCMFormatDescriptionExtension_LogTransferFunction] {
                if let log = try string(key, .transfer) { throw .unrecognizedValue(.transfer, value: log) }
            }
            let gammaLevel = try gamma(kCVImageBufferGammaLevelKey)
            let transferString = try string(kCVImageBufferTransferFunctionKey, .transfer)
            let transfer: CICPTransferCharacteristics
            if transferString == kCVImageBufferTransferFunction_UseGamma as String {
                guard gammaLevel != nil else { throw .unrecognizedValue(.transfer, value: transferString ?? "") }
                transfer = .unspecified
            } else {
                transfer = try transferString.map { s throws(VideoMetadataError) in try VideoColorBridge.transfer(attachmentValue: s) }
                    ?? .unspecified
            }
            let matrixString = try string(kCVImageBufferYCbCrMatrixKey, .matrix)
            let matrix = try matrixString.map { s throws(VideoMetadataError) in try VideoColorBridge.matrix(attachmentValue: s) }
                ?? (isRGB ? .identity : .unspecified)
            let top = try string(kCVImageBufferChromaLocationTopFieldKey, .chromaLocation)
            let bottom = try string(kCVImageBufferChromaLocationBottomFieldKey, .chromaLocation)
            if let bottom, bottom != top { throw .fieldChromaLocationsDiffer }
            let signal = VideoSignalDescription(
                primaries: try string(kCVImageBufferColorPrimariesKey, .primaries)
                    .map { s throws(VideoMetadataError) in try VideoColorBridge.primaries(attachmentValue: s) } ?? .unspecified,
                transfer: transfer, matrix: matrix, range: range,
                chromaLocation: try top.map { s throws(VideoMetadataError) in try VideoColorBridge.chromaLocation(attachmentValue: s) },
                gammaLevel: gammaLevel)
            return VideoColorMetadata(
                signal: signal,
                masteringDisplay: try data(kCVImageBufferMasteringDisplayColorVolumeKey, .masteringDisplayColorVolume)
                    .map { d throws(VideoMetadataError) in try MasteringDisplayColorVolume(coreVideoData: d) },
                contentLightLevel: try data(kCVImageBufferContentLightLevelInfoKey, .contentLightLevel)
                    .map { d throws(VideoMetadataError) in try ContentLightLevel(coreVideoData: d) })
        }
    }
}
