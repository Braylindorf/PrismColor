import CoreMedia
import CoreVideo
import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import PrismColorVideo
import Synchronization
import Testing
import VideoToolbox
import simd

@Suite struct MetalVideoBridgeTests {
    // MARK: - Helpers

    private static var metalBufferAttributes: CFDictionary {
        [
            kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
            kCVPixelBufferMetalCompatibilityKey: true,
        ] as CFDictionary
    }

    private func makePixelBuffer(
        width: Int, height: Int, format: OSType, attributes: CFDictionary? = Self.metalBufferAttributes
    ) throws -> CVPixelBuffer {
        var buffer: CVPixelBuffer?
        let status = CVPixelBufferCreate(kCFAllocatorDefault, width, height, format, attributes, &buffer)
        try #require(
            status == kCVReturnSuccess,
            "CVPixelBufferCreate failed for \(MetalVideoBridge.fourCharCodeString(format)): \(status)")
        return try #require(buffer)
    }

    private func defaultSignal(for info: MetalVideoFormatInfo) -> VideoSignalDescription {
        if info.layout == .interleavedRGBA {
            return VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .identity, range: info.range)
        }
        return VideoSignalDescription(
            primaries: .bt709, transfer: .bt709, matrix: .bt709, range: info.range, chromaLocation: .left)
    }

    private func makeFetchPipeline(device: any MTLDevice) throws -> any MTLComputePipelineState {
        let source = "#include <metal_stdlib>\nusing namespace metal;\n"
            + VideoUniforms.mslSource
            + VideoSourceKernel.fetchSource
            + """
            kernel void fetchSample(
                texture2d<float, access::read> plane0 [[texture(0)]],
                texture2d<float, access::read> plane1 [[texture(1)]],
                constant PrismVideoSource& source [[buffer(0)]],
                constant uint2& coord [[buffer(1)]],
                device float4* out [[buffer(2)]],
                uint tid [[thread_position_in_grid]]
            ) {
                if (tid != 0) return;
                out[0] = prismFetchSource(plane0, plane1, source, coord);
            }
            """
        let library = try device.makeLibrary(source: source, options: VideoUniforms.compileOptions())
        let function = try #require(library.makeFunction(name: "fetchSample"))
        return try device.makeComputePipelineState(function: function)
    }

    private func fetchOnGPU(
        frame: MetalVideoFrame, at coord: SIMD2<UInt32>, device: any MTLDevice,
        pipeline: any MTLComputePipelineState, queue: any MTLCommandQueue
    ) throws -> SIMD4<Float> {
        var uniforms = VideoSourceUniforms(frame.descriptor)
        var position = coord
        let output = try #require(device.makeBuffer(length: MemoryLayout<SIMD4<Float>>.stride))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(frame.plane0, index: 0)
        // Bind plane0 as dummy when single-plane (unused by prismFetchSource when layout != 0).
        encoder.setTexture(frame.plane1 ?? frame.plane0, index: 1)
        withUnsafeBytes(of: &uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 0) }
        withUnsafeBytes(of: &position) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 1) }
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.dispatchThreads(
            .init(width: 1, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        #expect(command.status == .completed)
        return output.contents().assumingMemoryBound(to: SIMD4<Float>.self).pointee
    }

    private static let v216OddLuma: UInt16 = 45678

    /// Fills `buffer` with a known pattern and returns the exact normalized sample for even columns.
    /// Chroma is flat, and only v216 alternates luma between even and odd columns.
    private func fillKnownPattern(into buffer: CVPixelBuffer, info: MetalVideoFormatInfo) throws -> SIMD4<Float> {
        let lockStatus = CVPixelBufferLockBaseAddress(buffer, [])
        try #require(lockStatus == kCVReturnSuccess)
        defer { CVPixelBufferUnlockBaseAddress(buffer, []) }

        let width = CVPixelBufferGetWidth(buffer)
        let height = CVPixelBufferGetHeight(buffer)

        switch (info.layout, info.packing) {
        case (.biPlanarYCbCr, .native(bits: 8)):
            let yCode: UInt8 = 180
            let cbCode: UInt8 = 91
            let crCode: UInt8 = 213
            let yBase = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, 0)).assumingMemoryBound(to: UInt8.self)
            let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
            for row in 0..<height {
                let ptr = yBase.advanced(by: row * yStride)
                for col in 0..<width { ptr[col] = yCode }
            }
            let cWidth = CVPixelBufferGetWidthOfPlane(buffer, 1)
            let cHeight = CVPixelBufferGetHeightOfPlane(buffer, 1)
            let cBase = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, 1)).assumingMemoryBound(to: UInt8.self)
            let cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
            for row in 0..<cHeight {
                let ptr = cBase.advanced(by: row * cStride)
                for col in 0..<cWidth {
                    ptr[2 * col] = cbCode
                    ptr[2 * col + 1] = crCode
                }
            }
            return SIMD4(Float(yCode) / 255, Float(cbCode) / 255, Float(crCode) / 255, 1)

        case (.biPlanarYCbCr, .msbPacked(bits: 10)):
            let yCode: UInt16 = 721
            let cbCode: UInt16 = 317
            let crCode: UInt16 = 845
            let yWord = yCode << 6
            let cbWord = cbCode << 6
            let crWord = crCode << 6
            let yBase = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, 0))
            let yStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 0)
            for row in 0..<height {
                let ptr = yBase.advanced(by: row * yStride).assumingMemoryBound(to: UInt16.self)
                for col in 0..<width { ptr[col] = yWord.littleEndian }
            }
            let cWidth = CVPixelBufferGetWidthOfPlane(buffer, 1)
            let cHeight = CVPixelBufferGetHeightOfPlane(buffer, 1)
            let cBase = try #require(CVPixelBufferGetBaseAddressOfPlane(buffer, 1))
            let cStride = CVPixelBufferGetBytesPerRowOfPlane(buffer, 1)
            for row in 0..<cHeight {
                let ptr = cBase.advanced(by: row * cStride).assumingMemoryBound(to: UInt16.self)
                for col in 0..<cWidth {
                    ptr[2 * col] = cbWord.littleEndian
                    ptr[2 * col + 1] = crWord.littleEndian
                }
            }
            return SIMD4(Float(yWord) / 65535, Float(cbWord) / 65535, Float(crWord) / 65535, 1)

        case (.packedYCbCr422, .native(bits: 16)):
            let cb: UInt16 = 21234, y0: UInt16 = 31456, cr: UInt16 = 55789
            let pairWidth = (width + 1) / 2
            let base = try #require(CVPixelBufferGetBaseAddress(buffer))
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            try #require(stride >= pairWidth * 8)
            for row in 0..<height {
                let ptr = base.advanced(by: row * stride).assumingMemoryBound(to: UInt16.self)
                for pair in 0..<pairWidth {
                    ptr[4 * pair] = cb.littleEndian
                    ptr[4 * pair + 1] = y0.littleEndian
                    ptr[4 * pair + 2] = cr.littleEndian
                    ptr[4 * pair + 3] = Self.v216OddLuma.littleEndian
                }
            }
            return SIMD4(Float(y0) / 65535, Float(cb) / 65535, Float(cr) / 65535, 1)

        case (.interleavedAYCbCr, .native(bits: 16)):
            // CVPixelBuffer.h line 70: ordered A, Y', Cb, Cr, 16-bit little-endian samples.
            let aCode: UInt16 = 49152
            let yCode: UInt16 = 41234
            let cbCode: UInt16 = 21345
            let crCode: UInt16 = 51234
            let base = try #require(CVPixelBufferGetBaseAddress(buffer))
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            for row in 0..<height {
                let ptr = base.advanced(by: row * stride).assumingMemoryBound(to: UInt16.self)
                for col in 0..<width {
                    ptr[4 * col + 0] = aCode.littleEndian
                    ptr[4 * col + 1] = yCode.littleEndian
                    ptr[4 * col + 2] = cbCode.littleEndian
                    ptr[4 * col + 3] = crCode.littleEndian
                }
            }
            // prismFetchSource layout 1 returns (Y', Cb, Cr, A).
            return SIMD4(Float(yCode) / 65535, Float(cbCode) / 65535, Float(crCode) / 65535, Float(aCode) / 65535)

        case (.interleavedRGBA, .normalizedFloat) where info.pixelFormat == kCVPixelFormatType_64RGBAHalf:
            let r = Float16(0.25), g = Float16(0.5), b = Float16(1.5), a = Float16(0.75)
            let base = try #require(CVPixelBufferGetBaseAddress(buffer))
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            for row in 0..<height {
                let ptr = base.advanced(by: row * stride).assumingMemoryBound(to: Float16.self)
                for col in 0..<width {
                    ptr[4 * col + 0] = r
                    ptr[4 * col + 1] = g
                    ptr[4 * col + 2] = b
                    ptr[4 * col + 3] = a
                }
            }
            return SIMD4(Float(r), Float(g), Float(b), Float(a))

        case (.interleavedRGBA, .normalizedFloat) where info.pixelFormat == kCVPixelFormatType_128RGBAFloat:
            let r: Float = -0.125, g: Float = 0.375, b: Float = 2.5, a: Float = 0.625
            let base = try #require(CVPixelBufferGetBaseAddress(buffer))
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            for row in 0..<height {
                let ptr = base.advanced(by: row * stride).assumingMemoryBound(to: Float.self)
                for col in 0..<width {
                    ptr[4 * col + 0] = r
                    ptr[4 * col + 1] = g
                    ptr[4 * col + 2] = b
                    ptr[4 * col + 3] = a
                }
            }
            return SIMD4(r, g, b, a)

        case (.interleavedRGBA, .native(bits: 10)) where info.pixelFormat == kCVPixelFormatType_ARGB2101010LEPacked:
            // Little-endian ARGB2101010: bits [31:30]=A, [29:20]=R, [19:10]=G, [9:0]=B.
            let r: UInt32 = 801
            let g: UInt32 = 403
            let b: UInt32 = 197
            let a: UInt32 = 2
            let word: UInt32 = (a << 30) | (r << 20) | (g << 10) | b
            let base = try #require(CVPixelBufferGetBaseAddress(buffer))
            let stride = CVPixelBufferGetBytesPerRow(buffer)
            for row in 0..<height {
                let ptr = base.advanced(by: row * stride).assumingMemoryBound(to: UInt32.self)
                for col in 0..<width { ptr[col] = word.littleEndian }
            }
            return SIMD4(Float(r) / 1023, Float(g) / 1023, Float(b) / 1023, Float(a) / 3)

        default:
            Issue.record("Unhandled test fill pattern for \(MetalVideoBridge.fourCharCodeString(info.pixelFormat))")
            return .zero
        }
    }

    // MARK: - Format table, plane geometry and GPU readback

    @Test(arguments: MetalVideoBridge.supportedPixelFormats)
    func supportedFormatsBindAndReadBackExact(_ pixelFormat: OSType) throws {
        let info = try #require(MetalVideoBridge.formatInfo(for: pixelFormat))
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let pipeline = try makeFetchPipeline(device: device)
        let bridge = try MetalVideoBridge(device: device)

        // Verify the table's range matches CoreVideo's declared kCVPixelFormatComponentRange.
        #expect(try VideoColorBridge.signalRange(pixelFormat: pixelFormat) == info.range)

        // Test both even and odd dimensions (verifying chroma plane rounding for subsampled formats).
        for (width, height) in [(32, 18), (17, 13)] {
            let buffer = try makePixelBuffer(width: width, height: height, format: pixelFormat)
            let signal = defaultSignal(for: info)
            try VideoColorBridge.setMetadata(VideoColorMetadata(signal: signal), on: buffer)

            let expected = try fillKnownPattern(into: buffer, info: info)
            let frame = try bridge.makeFrame(from: buffer)

            #expect(frame.descriptor.pixelFormat == pixelFormat)
            #expect(frame.descriptor.width == width && frame.descriptor.height == height)
            #expect(frame.descriptor.layout == info.layout)
            #expect(frame.descriptor.chroma == info.chroma)
            #expect(frame.descriptor.packing == info.packing)
            #expect(frame.descriptor.hasAlpha == info.hasAlpha)
            #expect(frame.descriptor.signal == signal)
            #expect(frame.textures.count == frame.descriptor.planes.count)
            #expect(frame.textures.count == info.planePixelFormats.count)
            #expect((frame.plane1 != nil) == (info.layout == .biPlanarYCbCr))
            if pixelFormat == kCVPixelFormatType_422YpCbCr16 {
                #expect(!CVPixelBufferIsPlanar(buffer))
                #expect(CVPixelBufferGetPlaneCount(buffer) == 0)
                #expect(frame.descriptor.planes == [.init(width: (width + 1) / 2, height: height, components: 4)])
                #expect(frame.plane0.pixelFormat == .rgba16Unorm)
            }

            // Verify descriptor.signalStages() succeeds for every supported format.
            let stages = try frame.descriptor.signalStages()
            if info.layout == .interleavedRGBA {
                #expect(stages.isEmpty)
            } else {
                #expect(stages.count == 1)
            }

            for (index, plane) in frame.descriptor.planes.enumerated() {
                let tex = frame.textures[index]
                #expect(tex.pixelFormat == info.planePixelFormats[index])
                #expect(tex.width == plane.width)
                #expect(tex.height == plane.height)
                #expect(tex.usage.contains(.shaderRead))
            }

            // Sample an interior pixel and the last odd corner pixel.
            for coord in [SIMD2<UInt32>(4, 4), SIMD2<UInt32>(UInt32(width - 1), UInt32(height - 1))] {
                let actual = try fetchOnGPU(frame: frame, at: coord, device: device, pipeline: pipeline, queue: queue)
                var sample = expected
                if info.layout == .packedYCbCr422 && !coord.x.isMultiple(of: 2) {
                    sample.x = Float(Self.v216OddLuma) / 65535
                }
                #expect(
                    actual == sample,
                    "Format \(MetalVideoBridge.fourCharCodeString(pixelFormat)) \(width)×\(height) at \(coord): got \(actual), expected \(sample)")
            }

            // Flush while frame is alive; retained CVMetalTextures must stay valid for GPU reads.
            bridge.flush()
            let afterFlush = try fetchOnGPU(frame: frame, at: SIMD2(0, 0), device: device, pipeline: pipeline, queue: queue)
            #expect(afterFlush == expected)
        }
    }

    /// Proves that `kCVPixelFormatType_ARGB2101010LEPacked` ('l10r') packs R, G, B, A into the exact bit
    /// positions that `MTLPixelFormat.bgr10a2Unorm` unpacks into lanes 0–3, by converting a known `64RGBAHalf`
    /// color through VideoToolbox's `VTPixelTransferSession` into `l10r` and reading it back on the GPU.
    @Test func argb2101010LEPackedMatchesVTPixelTransfer() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let pipeline = try makeFetchPipeline(device: device)
        let bridge = try MetalVideoBridge(device: device)

        let src = try makePixelBuffer(width: 8, height: 8, format: kCVPixelFormatType_64RGBAHalf)
        let dst = try makePixelBuffer(width: 8, height: 8, format: kCVPixelFormatType_ARGB2101010LEPacked)
        let signal = VideoSignalDescription(primaries: .bt709, transfer: .sRGB, matrix: .identity, range: .full)
        try VideoColorBridge.setMetadata(VideoColorMetadata(signal: signal), on: src)
        try VideoColorBridge.setMetadata(VideoColorMetadata(signal: signal), on: dst)

        // Distinct R, G, B, A values so any channel swap (e.g. R↔B or A↔B) fails unmistakably.
        let r: Float16 = 0.8, g: Float16 = 0.4, b: Float16 = 0.15, a: Float16 = 1.0
        CVPixelBufferLockBaseAddress(src, [])
        let base = try #require(CVPixelBufferGetBaseAddress(src))
        let stride = CVPixelBufferGetBytesPerRow(src)
        for row in 0..<8 {
            let ptr = base.advanced(by: row * stride).assumingMemoryBound(to: Float16.self)
            for col in 0..<8 {
                ptr[4 * col + 0] = r
                ptr[4 * col + 1] = g
                ptr[4 * col + 2] = b
                ptr[4 * col + 3] = a
            }
        }
        CVPixelBufferUnlockBaseAddress(src, [])

        var transfer: VTPixelTransferSession?
        try #require(VTPixelTransferSessionCreate(allocator: kCFAllocatorDefault, pixelTransferSessionOut: &transfer) == noErr)
        let session = try #require(transfer)
        defer { VTPixelTransferSessionInvalidate(session) }
        try #require(VTPixelTransferSessionTransferImage(session, from: src, to: dst) == noErr)

        let frame = try bridge.makeFrame(from: dst)
        #expect(frame.plane0.pixelFormat == .bgr10a2Unorm)
        let gpu = try fetchOnGPU(frame: frame, at: SIMD2(4, 4), device: device, pipeline: pipeline, queue: queue)
        #expect(abs(gpu.x - Float(r)) < 2.0 / 1023.0, "R mismatch: \(gpu)")
        #expect(abs(gpu.y - Float(g)) < 2.0 / 1023.0, "G mismatch: \(gpu)")
        #expect(abs(gpu.z - Float(b)) < 2.0 / 1023.0, "B mismatch: \(gpu)")
        #expect(abs(gpu.w - Float(a)) < 1e-5, "A mismatch: \(gpu)")
    }

    // MARK: - Signal attachments and overrides

    @Test func signalAttachmentHandlingAndOverrides() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let bridge = try MetalVideoBridge(device: device, maximumTextureAge: 0)

        // Untagged Y'CbCr buffer throws when signal is not supplied.
        let untaggedYUV = try makePixelBuffer(width: 16, height: 16, format: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange)
        #expect(throws: MetalVideoBridgeError.missingColorAttachments) {
            try bridge.makeFrame(from: untaggedYUV)
        }

        // Passing an explicit signal succeeds and rejects a mismatched range.
        let explicitYUV = VideoSignalDescription(
            primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant, range: .narrow, chromaLocation: .topLeft)
        let frame = try bridge.makeFrame(from: untaggedYUV, signal: explicitYUV)
        #expect(frame.descriptor.signal == explicitYUV)
        #expect(frame.metadata == nil)

        var wrongRange = explicitYUV
        wrongRange.range = .full
        #expect(throws: MetalVideoBridgeError.rangeMismatch(
            pixelFormat: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, formatRange: .narrow, requested: .full)) {
            try bridge.makeFrame(from: untaggedYUV, signal: wrongRange)
        }

        // Explicit identity matrix on Y'CbCr buffer is rejected by VideoSourceDescriptor validation.
        let identityOnYUV = VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .identity, range: .narrow)
        let invalidSignalError = #expect(throws: MetalVideoBridgeError.self) {
            try bridge.makeFrame(from: untaggedYUV, signal: identityOnYUV)
        }
        if case .invalidSignal = invalidSignalError {} else {
            Issue.record("Expected .invalidSignal, got \(String(describing: invalidSignalError))")
        }

        // Untagged RGB buffer also throws when signal is nil.
        let untaggedRGB = try makePixelBuffer(width: 16, height: 16, format: kCVPixelFormatType_64RGBAHalf)
        #expect(throws: MetalVideoBridgeError.missingColorAttachments) {
            try bridge.makeFrame(from: untaggedRGB)
        }

        // RGB buffer carrying an inherited Y'CbCr matrix attachment gets identity matrix in its descriptor,
        // while preserving HDR static metadata on frame.metadata.
        let cll = ContentLightLevel(maxContentLightLevel: 1000, maxFrameAverageLightLevel: 400)
        let inherited = VideoColorMetadata(
            signal: VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709, range: .full),
            contentLightLevel: cll)
        try VideoColorBridge.setMetadata(inherited, on: untaggedRGB)
        let rgbFrame = try bridge.makeFrame(from: untaggedRGB)
        #expect(rgbFrame.descriptor.signal.matrix == .identity)
        #expect(rgbFrame.descriptor.signal.primaries == .bt709)
        #expect(rgbFrame.descriptor.signal.transfer == .bt709)
        #expect(rgbFrame.descriptor.signal.range == .full)
        #expect(rgbFrame.metadata == inherited)

        // Apple Log transfer attachment throws via VideoColorBridge when signal == nil, succeeds with override.
        CVBufferSetAttachment(
            untaggedYUV, kCVImageBufferLogTransferFunctionKey, kCVImageBufferLogTransferFunction_AppleLog, .shouldPropagate)
        #expect(throws: MetalVideoBridgeError.metadataError(
            .unrecognizedValue(.transfer, value: kCVImageBufferLogTransferFunction_AppleLog as String))) {
            try bridge.makeFrame(from: untaggedYUV)
        }
        let logFrame = try bridge.makeFrame(from: untaggedYUV, signal: explicitYUV)
        #expect(logFrame.descriptor.signal == explicitYUV)
    }

    // MARK: - Validation errors

    @Test func rejectsUnsupportedAndIncompatibleBuffers() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let bridge = try MetalVideoBridge(device: device)

        // Four-char code formatting for both ASCII and non-ASCII pixel formats.
        #expect(MetalVideoBridge.fourCharCodeString(kCVPixelFormatType_32BGRA) == "'BGRA'")
        #expect(MetalVideoBridge.fourCharCodeString(kCVPixelFormatType_32ARGB) == "0x00000020")

        // Unsupported pixel formats name the four-char code.
        for format in [kCVPixelFormatType_32BGRA, kCVPixelFormatType_422YpCbCr10] {
            let buf = try makePixelBuffer(width: 16, height: 16, format: format)
            let error = #expect(throws: MetalVideoBridgeError.self) {
                try bridge.makeFrame(from: buf)
            }
            #expect(error == .unsupportedPixelFormat(format))
            #expect(error?.description.contains(MetalVideoBridge.fourCharCodeString(format)) == true)
        }

        // Non-IOSurface buffer throws .missingIOSurface.
        let cpuOnly = try makePixelBuffer(
            width: 16, height: 16, format: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange, attributes: nil)
        #expect(CVPixelBufferGetIOSurface(cpuOnly) == nil)
        #expect(throws: MetalVideoBridgeError.missingIOSurface) {
            try bridge.makeFrame(from: cpuOnly)
        }

        // Dimensions above VideoSourceDescriptor.maximumDimension throw .invalidDimensions before creating textures.
        let overWidth = VideoSourceDescriptor.maximumDimension + 1
        var oversized: CVPixelBuffer?
        let createStatus = CVPixelBufferCreate(
            kCFAllocatorDefault, overWidth, 2, kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            Self.metalBufferAttributes, &oversized)
        if createStatus == kCVReturnSuccess, let oversized {
            #expect(throws: MetalVideoBridgeError.invalidDimensions(
                width: overWidth, height: 2, maximum: VideoSourceDescriptor.maximumDimension)) {
                try bridge.makeFrame(from: oversized)
            }
        }

        // Invalid maximumTextureAge throws.
        #expect(throws: MetalVideoBridgeError.invalidMaximumTextureAge(-1)) {
            _ = try MetalVideoBridge(device: device, maximumTextureAge: -1)
        }
        #expect(throws: MetalVideoBridgeError.invalidMaximumTextureAge(.infinity)) {
            _ = try MetalVideoBridge(device: device, maximumTextureAge: .infinity)
        }
        let nanError = #expect(throws: MetalVideoBridgeError.self) {
            _ = try MetalVideoBridge(device: device, maximumTextureAge: .nan)
        }
        if case .invalidMaximumTextureAge(let v) = nanError { #expect(v.isNaN) } else {
            Issue.record("Expected .invalidMaximumTextureAge(.nan), got \(String(describing: nanError))")
        }
    }

    // MARK: - Concurrency

    @Test func concurrentFrameCreationIsThreadSafe() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let pipeline = try makeFetchPipeline(device: device)
        let bridge = try MetalVideoBridge(device: device, maximumTextureAge: 0.5)

        let formats: [OSType] = [
            kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
            kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
            kCVPixelFormatType_4444AYpCbCr16,
            kCVPixelFormatType_64RGBAHalf,
            kCVPixelFormatType_ARGB2101010LEPacked,
        ]

        try await withThrowingTaskGroup(of: Void.self) { group in
            for worker in 0..<8 {
                let format = formats[worker % formats.count]
                let info = try #require(MetalVideoBridge.formatInfo(for: format))
                let signal = defaultSignal(for: info)
                group.addTask {
                    for iter in 0..<12 {
                        let buffer = try self.makePixelBuffer(width: 24, height: 16, format: format)
                        try VideoColorBridge.setMetadata(VideoColorMetadata(signal: signal), on: buffer)
                        let expected = try self.fillKnownPattern(into: buffer, info: info)
                        let frame = try bridge.makeFrame(from: buffer)
                        if iter % 4 == 0 { bridge.flush() }
                        let actual = try self.fetchOnGPU(
                            frame: frame, at: SIMD2(3, 5), device: device, pipeline: pipeline, queue: queue)
                        #expect(actual == expected)
                    }
                }
            }
            try await group.waitForAll()
        }
    }

    // MARK: - VideoToolbox decoder format confirmation

    private struct SendableSampleBuffer: @unchecked Sendable {
        let buffer: CMSampleBuffer
    }
    private struct SendablePixelBuffer: @unchecked Sendable {
        let buffer: CVPixelBuffer
    }

    private func encodeSyntheticFrames(
        codec: CMVideoCodecType, width: Int32, height: Int32, sourceFormat: OSType,
        signal: VideoSignalDescription, profileLevel: CFString? = nil, frameCount: Int = 3
    ) throws -> [CMSampleBuffer]? {
        var sessionOut: VTCompressionSession?
        let createStatus = VTCompressionSessionCreate(
            allocator: kCFAllocatorDefault, width: width, height: height, codecType: codec,
            encoderSpecification: nil, imageBufferAttributes: nil, compressedDataAllocator: nil,
            outputCallback: nil, refcon: nil, compressionSessionOut: &sessionOut)
        guard createStatus == noErr, let session = sessionOut else {
            print("Skipping codec \(MetalVideoBridge.fourCharCodeString(codec)): VTCompressionSessionCreate returned \(createStatus)")
            return nil
        }
        defer { VTCompressionSessionInvalidate(session) }

        if let profileLevel {
            let status = VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ProfileLevel, value: profileLevel)
            guard status == noErr else {
                print("Skipping codec \(MetalVideoBridge.fourCharCodeString(codec)): ProfileLevel \(profileLevel) unsupported (\(status))")
                return nil
            }
        }
        if let primaries = try VideoColorBridge.attachmentValue(for: signal.primaries) {
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_ColorPrimaries, value: primaries as CFString)
        }
        if let transfer = try VideoColorBridge.attachmentValue(for: signal.transfer) {
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_TransferFunction, value: transfer as CFString)
        }
        if let matrix = try VideoColorBridge.attachmentValue(for: signal.matrix) {
            VTSessionSetProperty(session, key: kVTCompressionPropertyKey_YCbCrMatrix, value: matrix as CFString)
        }
        VTSessionSetProperty(session, key: kVTCompressionPropertyKey_AllowFrameReordering, value: kCFBooleanFalse)

        let info = try #require(MetalVideoBridge.formatInfo(for: sourceFormat))
        let encoded = Mutex<[SendableSampleBuffer]>([])
        for index in 0..<frameCount {
            let pixelBuffer = try makePixelBuffer(width: Int(width), height: Int(height), format: sourceFormat)
            try VideoColorBridge.setMetadata(VideoColorMetadata(signal: signal), on: pixelBuffer)
            _ = try fillKnownPattern(into: pixelBuffer, info: info)
            let pts = CMTime(value: CMTimeValue(index), timescale: 24)
            let duration = CMTime(value: 1, timescale: 24)
            let encodeStatus = VTCompressionSessionEncodeFrame(
                session, imageBuffer: pixelBuffer, presentationTimeStamp: pts, duration: duration,
                frameProperties: nil, infoFlagsOut: nil) { status, _, sampleBuffer in
                    if status == noErr, let sampleBuffer {
                        encoded.withLock { $0.append(SendableSampleBuffer(buffer: sampleBuffer)) }
                    }
                }
            guard encodeStatus == noErr else {
                print("Skipping codec \(MetalVideoBridge.fourCharCodeString(codec)): encode returned \(encodeStatus)")
                return nil
            }
        }
        let completeStatus = VTCompressionSessionCompleteFrames(session, untilPresentationTimeStamp: .invalid)
        guard completeStatus == noErr else {
            print("Skipping codec \(MetalVideoBridge.fourCharCodeString(codec)): completeFrames returned \(completeStatus)")
            return nil
        }
        let samples = encoded.withLock { $0.map(\.buffer) }
        guard !samples.isEmpty else {
            print("Skipping codec \(MetalVideoBridge.fourCharCodeString(codec)): encoder produced 0 sample buffers")
            return nil
        }
        return samples
    }

    private func decodeFrames(
        _ samples: [CMSampleBuffer], destinationAttributes: CFDictionary?
    ) -> (status: OSStatus, buffers: [CVPixelBuffer]) {
        guard let first = samples.first, let formatDesc = CMSampleBufferGetFormatDescription(first) else {
            return (-1, [])
        }
        var sessionOut: VTDecompressionSession?
        let createStatus = VTDecompressionSessionCreate(
            allocator: kCFAllocatorDefault, formatDescription: formatDesc, decoderSpecification: nil,
            imageBufferAttributes: destinationAttributes, outputCallback: nil, decompressionSessionOut: &sessionOut)
        guard createStatus == noErr, let session = sessionOut else {
            return (createStatus, [])
        }
        defer { VTDecompressionSessionInvalidate(session) }

        let decoded = Mutex<[SendablePixelBuffer]>([])
        let decodeError = Mutex<OSStatus>(noErr)
        for sample in samples {
            let status = VTDecompressionSessionDecodeFrame(
                session, sampleBuffer: sample, flags: [], infoFlagsOut: nil) { cbStatus, _, imageBuffer, _, _ in
                    if cbStatus != noErr {
                        decodeError.withLock { if $0 == noErr { $0 = cbStatus } }
                    } else if let imageBuffer {
                        decoded.withLock { $0.append(SendablePixelBuffer(buffer: imageBuffer)) }
                    }
                }
            if status != noErr { return (status, []) }
        }
        let waitStatus = VTDecompressionSessionWaitForAsynchronousFrames(session)
        let cbErr = decodeError.withLock { $0 }
        if waitStatus != noErr { return (waitStatus, []) }
        if cbErr != noErr { return (cbErr, []) }
        return (noErr, decoded.withLock { $0.map(\.buffer) })
    }

    @Test func videoToolboxDecoderFormats() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let pipeline = try makeFetchPipeline(device: device)
        let bridge = try MetalVideoBridge(device: device)

        func checkV216(_ frame: MetalVideoFrame, gpu: SIMD4<Float>) {
            #expect(frame.descriptor.layout == .packedYCbCr422)
            #expect(frame.plane0.width == 64 && frame.plane0.height == 72)
            let codes = SIMD3(gpu.x, gpu.y, gpu.z) * (65535.0 / 64.0)
            #expect(simd_reduce_max(simd_abs(codes - SIMD3(721, 317, 845))) <= 1)
            #expect(gpu.w == 1)
        }

        struct CodecSpec {
            let name: String
            let codec: CMVideoCodecType
            let sourceFormat: OSType
            let signal: VideoSignalDescription
            let profileLevel: CFString?
            let requestedFormats: [OSType]
            let expectedAlpha: Float?
        }

        let specs: [CodecSpec] = [
            CodecSpec(
                name: "ProRes 422",
                codec: kCMVideoCodecType_AppleProRes422,
                sourceFormat: kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
                signal: VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709, range: .narrow),
                profileLevel: nil,
                requestedFormats: [
                    kCVPixelFormatType_422YpCbCr16,
                    kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,
                    kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange,
                    kCVPixelFormatType_422YpCbCr8BiPlanarFullRange,
                    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                    kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange,
                    kCVPixelFormatType_4444AYpCbCr16,
                    kCVPixelFormatType_64RGBAHalf,
                    kCVPixelFormatType_128RGBAFloat,
                    kCVPixelFormatType_ARGB2101010LEPacked,
                ],
                expectedAlpha: nil),
            CodecSpec(
                name: "ProRes 4444 with alpha",
                codec: kCMVideoCodecType_AppleProRes4444,
                sourceFormat: kCVPixelFormatType_4444AYpCbCr16,
                signal: VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709, range: .narrow),
                profileLevel: nil,
                requestedFormats: [
                    kCVPixelFormatType_4444AYpCbCr16,
                    kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_444YpCbCr10BiPlanarFullRange,
                    kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange,
                    kCVPixelFormatType_444YpCbCr8BiPlanarFullRange,
                    kCVPixelFormatType_64RGBAHalf,
                    kCVPixelFormatType_128RGBAFloat,
                    kCVPixelFormatType_ARGB2101010LEPacked,
                ],
                expectedAlpha: Float(49152) / 65535),
            CodecSpec(
                name: "HEVC Main 10",
                codec: kCMVideoCodecType_HEVC,
                sourceFormat: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                signal: VideoSignalDescription(primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant, range: .narrow),
                profileLevel: kVTProfileLevel_HEVC_Main10_AutoLevel,
                requestedFormats: [
                    kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,
                    kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,
                    kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                    kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange,
                    kCVPixelFormatType_4444AYpCbCr16,
                    kCVPixelFormatType_64RGBAHalf,
                    kCVPixelFormatType_128RGBAFloat,
                    kCVPixelFormatType_ARGB2101010LEPacked,
                ],
                expectedAlpha: nil),
        ]

        for spec in specs {
            guard let samples = try encodeSyntheticFrames(
                codec: spec.codec, width: 128, height: 72, sourceFormat: spec.sourceFormat,
                signal: spec.signal, profileLevel: spec.profileLevel)
            else { continue }

            // 1. Native/preferred format with no requested destination attributes.
            let nativeResult = decodeFrames(samples, destinationAttributes: nil)
            #expect(nativeResult.status == noErr && !nativeResult.buffers.isEmpty, "\(spec.name) native decode failed: \(nativeResult.status)")
            if let first = nativeResult.buffers.first {
                let fmt = CVPixelBufferGetPixelFormatType(first)
                let hasIOSurface = CVPixelBufferGetIOSurface(first) != nil
                let isMetal = CVPixelBufferIsCompatibleWithAttributes(
                    first, [kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary)
                let meta = try? VideoColorBridge.metadata(of: first)
                print("VT [\(spec.name)] native (nil attrs): format=\(MetalVideoBridge.fourCharCodeString(fmt)) supported=\(MetalVideoBridge.formatInfo(for: fmt) != nil) ioSurface=\(hasIOSurface) metalCompat=\(isMetal) signal=\(String(describing: meta?.signal))")

                // If native format is supported and Metal-compatible, verify it bridges cleanly.
                if MetalVideoBridge.formatInfo(for: fmt) != nil && hasIOSurface && isMetal {
                    let frame = try bridge.makeFrame(from: first)
                    let gpu = try fetchOnGPU(frame: frame, at: SIMD2(64, 36), device: device, pipeline: pipeline, queue: queue)
                    if spec.codec == kCMVideoCodecType_AppleProRes422, fmt == kCVPixelFormatType_422YpCbCr16 {
                        checkV216(frame, gpu: gpu)
                    }
                    if let expectedAlpha = spec.expectedAlpha {
                        #expect(abs(gpu.w - expectedAlpha) < 0.01, "\(spec.name) alpha round-trip mismatch: \(gpu)")
                    }
                }
            }

            // 2. Each applicable format from our supported list.
            for reqFmt in spec.requestedFormats {
                let attrs = [
                    kCVPixelBufferPixelFormatTypeKey: NSNumber(value: reqFmt),
                    kCVPixelBufferIOSurfacePropertiesKey: [:] as CFDictionary,
                    kCVPixelBufferMetalCompatibilityKey: true,
                ] as CFDictionary
                let res = decodeFrames(samples, destinationAttributes: attrs)
                if res.status == noErr, let buf = res.buffers.first {
                    let actualFmt = CVPixelBufferGetPixelFormatType(buf)
                    #expect(actualFmt == reqFmt)
                    let frame = try bridge.makeFrame(from: buf)
                    let gpu = try fetchOnGPU(frame: frame, at: SIMD2(64, 36), device: device, pipeline: pipeline, queue: queue)
                    #expect(gpu.x.isFinite && gpu.y.isFinite && gpu.z.isFinite && gpu.w.isFinite)
                    if reqFmt == kCVPixelFormatType_422YpCbCr16 {
                        checkV216(frame, gpu: gpu)
                    }
                    if let expectedAlpha = spec.expectedAlpha, reqFmt == kCVPixelFormatType_4444AYpCbCr16 {
                        #expect(abs(gpu.w - expectedAlpha) < 0.01, "\(spec.name) y416 alpha mismatch: \(gpu)")
                    }
                    print("VT [\(spec.name)] requested \(MetalVideoBridge.fourCharCodeString(reqFmt)) -> OK planes=\(frame.textures.count) sample=\(gpu)")
                } else {
                    if reqFmt == kCVPixelFormatType_422YpCbCr16 {
                        Issue.record("Requested ProRes 422 v216 decode failed (status \(res.status)).")
                    }
                    print("VT [\(spec.name)] requested \(MetalVideoBridge.fourCharCodeString(reqFmt)) -> decode failed status=\(res.status)")
                }
            }
        }
    }
}
