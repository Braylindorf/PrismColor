import AVFoundation
import CoreMedia
import CoreVideo
import Foundation
import Metal
import Synchronization
import Testing
import VideoToolbox
import PrismColorCore
import PrismColorVideo

@Suite(.serialized)
struct VideoToolboxRoundTripTests {
    private static let width = 256
    private static let height = 192
    private static let duration = CMTime(value: 1, timescale: 24)

    enum Clip: String, CaseIterable {
        case hq709, hqGamma, proResLog, proResXQPQ, hevcPQ, hevcHLG

        var codec: CMVideoCodecType {
            switch self {
            case .hq709, .hqGamma: kCMVideoCodecType_AppleProRes422HQ
            case .proResLog: kCMVideoCodecType_AppleProRes4444
            case .proResXQPQ: kCMVideoCodecType_AppleProRes4444XQ
            case .hevcPQ, .hevcHLG: kCMVideoCodecType_HEVC
            }
        }

        var writerCodec: AVVideoCodecType {
            switch self {
            case .hq709, .hqGamma: .proRes422HQ
            case .proResLog: .proRes4444
            case .proResXQPQ: AVVideoCodecType(rawValue: "ap4x") // AVVideoSettings.h
            case .hevcPQ, .hevcHLG: .hevc
            }
        }

        var hevc: Bool { codec == kCMVideoCodecType_HEVC }
        var alpha: Bool { self == .proResLog || self == .proResXQPQ }
        var bits: Int { alpha ? 12 : 10 }

        // Measured with this chart on Apple M1 Pro. HQ and HEVC at quality 1
        // reconstruct every tested 10-bit code. Allow one code of codec rounding.
        // Both 4444 variants measure 0 in flats and 1.125 at ramps and edges.
        // Allow one 12-bit code in flats and round the transform residual up to two.
        // Both alpha variants reconstruct every full-range 16-bit alpha word.
        var budget: SIMD3<Double> { alpha ? .init(1, 2, 2) : .init(repeating: 1) }
        var format: OSType {
            if alpha { return kCVPixelFormatType_4444AYpCbCr16 }
            // Request a format represented by MetalVideoBridge. ProRes 422 otherwise returns v216
            // on the machine measured by MetalVideoBridgeTests.
            return hevc ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                : kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange
        }

        var attributes: [String: Any] {
            [
                kCVPixelBufferPixelFormatTypeKey as String: format,
                kCVPixelBufferIOSurfacePropertiesKey as String: [String: Any](),
                kCVPixelBufferMetalCompatibilityKey as String: true,
            ]
        }

        func metadata() throws -> VideoColorMetadata {
            switch self {
            case .hq709, .hqGamma:
                let tagging: Rec709ExportTagging = self == .hq709 ? .bt709 : .explicitGamma
                return VideoColorMetadata(signal: try tagging.export(chromaLocation: .left).signal)
            case .proResLog, .proResXQPQ, .hevcPQ, .hevcHLG:
                let transfer: CICPTransferCharacteristics = switch self {
                case .proResLog: .unspecified
                case .hevcHLG: .hlg
                default: .pq
                }
                let signal = VideoSignalDescription(
                    primaries: .bt2020, transfer: transfer, matrix: .bt2020NonConstant,
                    range: .narrow, chromaLocation: hevc ? .left : nil)
                guard self == .hevcPQ else { return VideoColorMetadata(signal: signal) }
                // Synthetic ST 2086 and CTA-861.3 payloads with distinct, valid fields.
                let display = MasteringDisplayColorVolume(
                    green: .init(x: 8500, y: 39850), blue: .init(x: 6550, y: 2300),
                    red: .init(x: 35400, y: 14600), whitePoint: .init(x: 15635, y: 16450),
                    maxLuminance: 10_000_000, minLuminance: 50)
                try display.validateSpecifiedRanges()
                return VideoColorMetadata(
                    signal: signal, masteringDisplay: display,
                    contentLightLevel: .init(maxContentLightLevel: 800, maxFrameAverageLightLevel: 250))
            }
        }
    }

    // CVPixelBuffer.h defines the storage words. x420/x422 left-justify 10-bit color.
    // y416 stores little-endian A/Y'/Cb/Cr, with full-range alpha. Exercise 12 bits of
    // color in y416, retaining four storage bits per measured fractional code.
    private struct Chart {
        let colors: [SIMD3<Int>]

        init(clip: Clip, signal: VideoSignalDescription) throws {
            let matrix = try YCbCr(matrix: signal.matrix)
            let range = try VideoRangeTransform(range: signal.range, packing: .native(bits: clip.bits))
            // Encoded-domain R'G'B' patches. The two halves exercise flat colors and
            // continuous luma/chroma ramps independently. Bars align to chroma pairs.
            let bars: [SIMD3<Double>] = [
                .init(0.70, 0.70, 0.70), .init(0.70, 0.70, 0.20),
                .init(0.20, 0.70, 0.70), .init(0.20, 0.70, 0.20),
                .init(0.70, 0.20, 0.70), .init(0.70, 0.20, 0.20),
                .init(0.20, 0.20, 0.70), .init(0.20, 0.20, 0.20),
            ]
            colors = try (0 ..< width * 2).map { index in
                let x = index % width
                if index < width {
                    return try range.quantize(matrix.encode(bars[x / (width / bars.count)]))
                }
                let t = Double(x) / Double(width - 1)
                return try range.quantize(matrix.encode(.init(0.12 + 0.65 * t, 0.20 + 0.50 * t, 0.26 + 0.32 * t)))
            }
        }

        func color(x: Int, y: Int) -> SIMD3<Int> { colors[x + (y < height / 2 ? 0 : width)] }
        func alpha(x: Int, y: Int) -> Int { y < height / 2 ? (x / 32) * 9362 : x * 257 }

        func pixelBuffer(clip: Clip, metadata: VideoColorMetadata) throws -> CVPixelBuffer {
            var result: CVPixelBuffer?
            try check(CVPixelBufferCreate(nil, width, height, clip.format, clip.attributes as CFDictionary, &result),
                      "allocate source buffer")
            let buffer = try #require(result)
            try VideoColorBridge.setMetadata(metadata, on: buffer)
            var written = try VideoColorBridge.metadata(of: buffer)
            if let gamma = metadata.signal.gammaLevel {
                let attached = try #require(written.signal.gammaLevel)
                // CoreVideo's bridge reads a 1.49e-9 difference before compression on this SDK.
                #expect(abs(attached - gamma) <= 1e-8)
                written.signal.gammaLevel = gamma
            }
            #expect(written == metadata)
            if clip == .proResLog {
                // CVImageBuffer.h specifies a reverse-DNS log identifier in a separate attachment.
                CVBufferSetAttachment(buffer, kCVImageBufferLogTransferFunctionKey,
                                      kCVImageBufferLogTransferFunction_AppleLog, .shouldPropagate)
            }
            try access(buffer, flags: [], clip: clip) { row, x, y, channel in
                row.pointee = UInt16(channel == 3 ? alpha(x: x, y: y)
                    : color(x: x, y: y)[channel] << (16 - clip.bits)).littleEndian
            }
            return buffer
        }

        // Without a hardware ProRes encoder, as on a virtual machine, VideoToolbox's pixel
        // conversion resamples 4:2:2 chroma: the first chroma sample after a bar edge takes up to a
        // quarter of its left neighbor. Every other sample stays within the budget.
        private func chromaBlend(x: Int, y: Int, channel: Int) -> Double {
            guard channel == 1 || channel == 2, x > 0, x % 32 == 0, y < height / 2 else { return 0 }
            return Double(abs(color(x: x - 1, y: y)[channel] - color(x: x, y: y)[channel])) / 4
        }

        func verify(_ buffer: CVPixelBuffer, clip: Clip, hardware: Bool, path: String) throws {
            var errors = SIMD4<Double>.zero
            try access(buffer, flags: .readOnly, clip: clip) { word, x, y, channel in
                let actual = Double(UInt16(littleEndian: word.pointee))
                if channel == 3 {
                    errors.w = max(errors.w, abs(actual - Double(alpha(x: x, y: y))))
                    return
                }
                var error = abs(actual / Double(1 << (16 - clip.bits)) - Double(color(x: x, y: y)[channel]))
                if !hardware, clip.codec == kCMVideoCodecType_AppleProRes422HQ {
                    error = max(0, error - chromaBlend(x: x, y: y, channel: channel))
                }
                // Include the edge samples in a separate bound for ringing and chroma resampling.
                let region = if abs(y - height / 2) < 8 || (y < height / 2 && (x % 32 < 8 || x % 32 >= 24)) {
                    2
                } else {
                    y < height / 2 ? 0 : 1
                }
                errors[region] = max(errors[region], error)
            }
            let budget = clip.budget
            #expect(errors.x <= budget.x, "\(path) flat bars: \(errors.x) codes")
            #expect(errors.y <= budget.y, "\(path) ramps: \(errors.y) codes")
            #expect(errors.z <= budget.z, "\(path) edges: \(errors.z) codes")
            if clip.alpha {
                #expect(errors.w == 0, "\(path) alpha: \(errors.w) 16-bit codes")
            }
            print("\(clip.rawValue) \(path) max codes (flat/ramp/edge/16-bit alpha): \(errors)")
        }

        // Visit each stored component exactly once at its source luma-grid coordinate.
        private func access(
            _ buffer: CVPixelBuffer, flags: CVPixelBufferLockFlags, clip: Clip,
            visit: (UnsafeMutablePointer<UInt16>, Int, Int, Int) -> Void
        ) throws {
            try #require(CVPixelBufferGetPixelFormatType(buffer) == clip.format)
            try #require(CVPixelBufferGetWidth(buffer) == width && CVPixelBufferGetHeight(buffer) == height)
            try check(CVPixelBufferLockBaseAddress(buffer, flags), "lock pixel buffer")
            defer { CVPixelBufferUnlockBaseAddress(buffer, flags) }

            if clip.alpha {
                let base = try #require(CVPixelBufferGetBaseAddress(buffer))
                let stride = CVPixelBufferGetBytesPerRow(buffer)
                for y in 0 ..< height {
                    let row = base.advanced(by: y * stride).assumingMemoryBound(to: UInt16.self)
                    for x in 0 ..< width {
                        visit(row + 4 * x, x, y, 3)
                        for channel in 0 ..< 3 { visit(row + 4 * x + 1 + channel, x, y, channel) }
                    }
                }
            } else {
                try #require(CVPixelBufferGetPlaneCount(buffer) == 2)
                for plane in 0 ..< 2 {
                    let base = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, plane))
                    let stride = CVPixelBufferGetBytesPerRowOfPlane(buffer, plane)
                    let xStep = plane == 0 ? 1 : 2
                    let yStep = plane == 1 && clip.hevc ? 2 : 1
                    for y in Swift.stride(from: 0, to: height, by: yStep) {
                        let row = base.advanced(by: y / yStep * stride).assumingMemoryBound(to: UInt16.self)
                        for x in Swift.stride(from: 0, to: width, by: xStep) {
                            if plane == 0 {
                                visit(row + x, x, y, 0)
                            } else {
                                visit(row + x, x, y, 1)
                                visit(row + x + 1, x, y, 2)
                            }
                        }
                    }
                }
            }
        }
    }

    private struct CodecError: Error {
        let operation: String
        let status: OSStatus
    }

    private static func check(_ status: OSStatus, _ operation: String) throws {
        guard status == noErr else { throw CodecError(operation: operation, status: status) }
    }

    // VideoToolbox owns the buffers in its callbacks. The mutex protects publication,
    // and the caller reads the retained buffers only after VideoToolbox completes.
    private struct CallbackResult<Buffer>: @unchecked Sendable {
        let status: OSStatus
        let buffer: Buffer?
    }

    private func encode(_ buffer: CVPixelBuffer, clip: Clip, metadata: VideoColorMetadata) throws
        -> (sample: CMSampleBuffer, hardware: Bool) {
        var sessionOut: VTCompressionSession?
        try Self.check(VTCompressionSessionCreate(
            allocator: nil, width: Int32(Self.width), height: Int32(Self.height), codecType: clip.codec,
            encoderSpecification: nil, imageBufferAttributes: clip.attributes as CFDictionary,
            compressedDataAllocator: nil, outputCallback: nil, refcon: nil, compressionSessionOut: &sessionOut),
            "create encoder")
        let session = try #require(sessionOut)
        defer { VTCompressionSessionInvalidate(session) }

        var properties = try compressionProperties(clip, metadata: metadata)
        // VTCompressionProperties.h places these onto the compressed format description.
        properties[kVTCompressionPropertyKey_ColorPrimaries as String] =
            try VideoColorBridge.attachmentValue(for: metadata.signal.primaries)
        properties[kVTCompressionPropertyKey_YCbCrMatrix as String] =
            try VideoColorBridge.attachmentValue(for: metadata.signal.matrix)
        properties[kVTCompressionPropertyKey_TransferFunction as String] =
            try metadata.signal.gammaLevel.map { _ in kCVImageBufferTransferFunction_UseGamma as String }
                ?? VideoColorBridge.attachmentValue(for: metadata.signal.transfer)
        for (key, value) in properties.sorted(by: { $0.key < $1.key }) {
            try Self.check(VTSessionSetProperty(session, key: key as CFString, value: value as CFTypeRef), key)
        }

        let result = Mutex<CallbackResult<CMSampleBuffer>?>(nil)
        try Self.check(VTCompressionSessionEncodeFrame(
            session, imageBuffer: buffer, presentationTimeStamp: .zero, duration: Self.duration,
            frameProperties: nil, infoFlagsOut: nil) { status, _, sample in
                result.withLock { $0 = CallbackResult(status: status, buffer: sample) }
            }, "enqueue encode")
        try Self.check(VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid), "finish encode")
        let output = try #require(result.withLock { $0 })
        try Self.check(output.status, "encode callback")
        // Encoders without hardware support do not implement this property.
        var hardware: Unmanaged<CFBoolean>?
        let status = VTSessionCopyProperty(
            session, key: kVTCompressionPropertyKey_UsingHardwareAcceleratedVideoEncoder,
            allocator: nil, valueOut: &hardware)
        return (try #require(output.buffer), status == noErr && hardware?.takeRetainedValue() == kCFBooleanTrue)
    }

    private func decode(_ sample: CMSampleBuffer, clip: Clip) throws -> CVPixelBuffer {
        let format = try #require(CMSampleBufferGetFormatDescription(sample))
        var sessionOut: VTDecompressionSession?
        try Self.check(VTDecompressionSessionCreate(
            allocator: nil, formatDescription: format, decoderSpecification: nil,
            imageBufferAttributes: clip.attributes as CFDictionary, outputCallback: nil,
            decompressionSessionOut: &sessionOut), "create decoder")
        let session = try #require(sessionOut)
        defer { VTDecompressionSessionInvalidate(session) }
        let result = Mutex<CallbackResult<CVPixelBuffer>?>(nil)
        try Self.check(VTDecompressionSessionDecodeFrame(
            session, sampleBuffer: sample, flags: [], infoFlagsOut: nil) { status, _, buffer, _, _ in
                result.withLock { $0 = CallbackResult(status: status, buffer: buffer) }
            }, "enqueue decode")
        try Self.check(VTDecompressionSessionWaitForAsynchronousFrames(session), "finish decode")
        let output = try #require(result.withLock { $0 })
        try Self.check(output.status, "decode callback")
        return try #require(output.buffer)
    }

    private func compressionProperties(_ clip: Clip, metadata: VideoColorMetadata) throws -> [String: Any] {
        var properties = try VideoColorBridge.compressionProperties(for: metadata)
        if clip.hevc {
            properties[kVTCompressionPropertyKey_ProfileLevel as String] = kVTProfileLevel_HEVC_Main10_AutoLevel
            properties[kVTCompressionPropertyKey_Quality as String] = 1.0
        }
        return properties
    }

    private func movieRoundTrip(
        _ buffer: CVPixelBuffer, clip: Clip, metadata: VideoColorMetadata
    ) async throws -> (CMFormatDescription, CVPixelBuffer) {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".mov")
        defer {
            if FileManager.default.fileExists(atPath: url.path) {
                do { try FileManager.default.removeItem(at: url) }
                catch { Issue.record("Remove temporary movie: \(error)") }
            }
        }
        let writer = try AVAssetWriter(outputURL: url, fileType: .mov)
        defer { if writer.status == .writing { writer.cancelWriting() } }
        var settings: [String: Any] = [
            AVVideoCodecKey: clip.writerCodec.rawValue,
            AVVideoWidthKey: Self.width, AVVideoHeightKey: Self.height,
            AVVideoCompressionPropertiesKey: try compressionProperties(clip, metadata: metadata),
        ]
        // AVVideoSettings.h requires three supported color entries. Use input attachments for
        // UseGamma and Apple Log. Both survive through the source attachments in this test.
        if clip != .hqGamma, clip != .proResLog {
            settings[AVVideoColorPropertiesKey] = try VideoColorBridge.colorProperties(for: metadata.signal)
        }
        try #require(writer.canApply(outputSettings: settings, forMediaType: .video))
        let sourceFormat = try VideoColorBridge.makeFormatDescription(for: buffer)
        let input = AVAssetWriterInput(mediaType: .video, outputSettings: settings, sourceFormatHint: sourceFormat)
        try #require(writer.canAdd(input))
        let receiver = writer.inputReceiver(for: input)
        try writer.start()
        writer.startSession(atSourceTime: .zero)

        try await receiver.append(try movieSample(buffer, format: sourceFormat))
        receiver.finish()
        await writer.finishWriting()
        if let error = writer.error { throw error }
        try #require(writer.status == .completed)

        let asset = AVURLAsset(url: url)
        let track = try #require(try await asset.loadTracks(withMediaType: .video).first)
        let format = try #require(try await track.load(.formatDescriptions).first)
        let reader = try AVAssetReader(asset: asset)
        defer { if reader.status == .reading { reader.cancelReading() } }
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: clip.attributes)
        try #require(reader.canAdd(output))
        let provider = reader.outputProvider(for: output)
        try reader.start()
        let decoded = try #require(try await provider.next())
        let image = try #require(decoded.withUnsafeSampleBuffer {
            CallbackResult(status: noErr, buffer: CMSampleBufferGetImageBuffer($0))
        }.buffer)
        let end = try await provider.next()
        try #require(end == nil)
        return (format, image)
    }

    private func movieSample(
        _ buffer: CVPixelBuffer, format: CMFormatDescription
    ) throws -> CMReadySampleBuffer<CMSampleBuffer.DynamicContent> {
        var timing = CMSampleTimingInfo(duration: Self.duration, presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
        var sample: CMSampleBuffer?
        try Self.check(CMSampleBufferCreateReadyWithImageBuffer(
            allocator: nil, imageBuffer: buffer, formatDescription: format, sampleTiming: &timing,
            sampleBufferOut: &sample), "wrap movie source frame")
        // The sample is ready and the source storage is immutable for the duration of the encode.
        nonisolated(unsafe) let ready = try #require(sample)
        return CMReadySampleBuffer(unsafeBuffer: ready)
    }

    @Test(arguments: Clip.allCases)
    func roundTrip(_ clip: Clip) async throws {
        let metadata = try clip.metadata()
        let chart = try Chart(clip: clip, signal: metadata.signal)
        let source = try chart.pixelBuffer(clip: clip, metadata: metadata)
        let sample: CMSampleBuffer
        let hardware: Bool
        let decoded: CVPixelBuffer
        do {
            (sample, hardware) = try encode(source, clip: clip, metadata: metadata)
            decoded = try decode(sample, clip: clip)
        } catch let error as CodecError
            where error.status == kVTCouldNotFindVideoEncoderErr || error.status == kVTCouldNotFindVideoDecoderErr {
            print("Skipping \(clip.rawValue): \(error.operation) returned \(error.status)")
            return
        }

        let bridge = try MetalVideoBridge(device: try #require(MTLCreateSystemDefaultDevice()))
        let memoryFormat = try #require(CMSampleBufferGetFormatDescription(sample))
        try verify(memoryFormat, decoded, clip: clip, source: metadata, chart: chart, hardware: hardware,
                   bridge: bridge, path: "VT")
        do {
            let (movieFormat, movieBuffer) = try await movieRoundTrip(source, clip: clip, metadata: metadata)
            try verify(movieFormat, movieBuffer, clip: clip, source: metadata, chart: chart, hardware: hardware,
                   bridge: bridge, path: "MOV")
        } catch let error as AVError where error.code == .encoderNotFound || error.code == .decoderNotFound {
            print("Skipping \(clip.rawValue) MOV: \(error.localizedDescription)")
        }
    }

    private func verify(
        _ format: CMFormatDescription, _ buffer: CVPixelBuffer, clip: Clip, source: VideoColorMetadata,
        chart: Chart, hardware: Bool, bridge: MetalVideoBridge, path: String
    ) throws {
        #expect(CMFormatDescriptionGetMediaSubType(format) == clip.codec)
        var expected = source
        if clip == .hq709 || clip == .hqGamma {
            // Both ProRes 422 HQ paths drop Left from the source.
            expected.signal.chromaLocation = nil
        }
        if let gamma = source.signal.gammaLevel {
            // Both measured ProRes paths read 2.399993896484375 from the gama atom's
            // 16.16 quantization. Require the stored value, including in decoded attachments.
            let gammaCodesPerUnit = 65_536.0
            expected.signal.gammaLevel = (gamma * gammaCodesPerUnit).rounded() / gammaCodesPerUnit
        }

        let frame: MetalVideoFrame
        if clip == .proResLog {
            try verifyLog(format, buffer, expected: expected)
            // The log identifier lives beside CICP. A caller retains the encoding separately
            // and supplies the storage signal explicitly to the Metal bridge.
            frame = try bridge.makeFrame(from: buffer, signal: source.signal)
        } else {
            #expect(try VideoColorBridge.metadata(of: format) == expected, "\(path) compressed metadata")
            #expect(try VideoColorBridge.metadata(of: buffer) == expected, "\(path) decoded metadata")
            frame = try bridge.makeFrame(from: buffer)
        }
        #expect(frame.descriptor.signal == expected.signal)
        #expect(frame.descriptor.hasAlpha == clip.alpha)
        #expect(frame.textures.count == (clip.alpha ? 1 : 2))
        try chart.verify(buffer, clip: clip, hardware: hardware, path: path)
    }

    private func verifyLog(
        _ format: CMFormatDescription, _ buffer: CVPixelBuffer, expected: VideoColorMetadata
    ) throws {
        // Attachment-only Apple Log survives VT and MOV on the measured system. The CICP
        // bridge rejects the log key by design because the curve has no H.273 transfer code.
        let log = kCVImageBufferLogTransferFunction_AppleLog as String
        let formatLog = CMFormatDescriptionGetExtension(format, extensionKey: kCMFormatDescriptionExtension_LogTransferFunction)
        let bufferLog = CVBufferCopyAttachment(buffer, kCVImageBufferLogTransferFunctionKey, nil)
        #expect(formatLog as? String == log)
        #expect(bufferLog as? String == log)
        let unrecognizedLog = VideoMetadataError.unrecognizedValue(.transfer, value: log)
        #expect(throws: unrecognizedLog) { try VideoColorBridge.metadata(of: format) }
        #expect(throws: unrecognizedLog) { try VideoColorBridge.metadata(of: buffer) }

        // Read the CICP subset of each description through the bridge as well.
        // Strip the separate log identifier from copies of the extensions.
        let decodedFormat = try VideoColorBridge.makeFormatDescription(for: buffer)
        for description in [format, decodedFormat] {
            var extensions = try #require(CMFormatDescriptionGetExtensions(description) as? [String: Any])
            extensions.removeValue(forKey: kCMFormatDescriptionExtension_LogTransferFunction as String)
            extensions.removeValue(forKey: kCVImageBufferLogTransferFunctionKey as String)
            var result: CMFormatDescription?
            try Self.check(CMVideoFormatDescriptionCreate(
                allocator: nil, codecType: CMFormatDescriptionGetMediaSubType(description),
                width: Int32(Self.width), height: Int32(Self.height),
                extensions: extensions as CFDictionary, formatDescriptionOut: &result), "project CICP from log description")
            #expect(try VideoColorBridge.metadata(of: #require(result)) == expected)
        }
    }
}
