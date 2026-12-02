import CoreVideo
import Foundation
import Metal
import PrismColorCore
import Synchronization

// Zero-copy CVPixelBuffer to Metal plane textures via CVMetalTextureCache.
// Format layouts and API semantics cite the macOS SDK headers:
//   CoreVideo/CVPixelBuffer.h
//   CoreVideo/CVPixelFormatDescription.h
//   CoreVideo/CVPixelBufferIOSurface.h
//   CoreVideo/CVMetalTextureCache.h
//   CoreVideo/CVMetalTexture.h
//   Metal/MTLPixelFormat.h

/// The Metal plane mapping and signal properties of a supported CoreVideo pixel format.
public struct MetalVideoFormatInfo: Hashable, Sendable {
    public let pixelFormat: OSType
    /// Metal pixel format for each plane, in `VideoSourceDescriptor.planes` order.
    public let planePixelFormats: [MTLPixelFormat]
    public let layout: VideoPlaneLayout
    public let chroma: VideoChromaSampling
    public let packing: SamplePacking
    public let range: VideoSignalRange
    public let hasAlpha: Bool

    public init(
        pixelFormat: OSType, planePixelFormats: [MTLPixelFormat], layout: VideoPlaneLayout,
        chroma: VideoChromaSampling, packing: SamplePacking, range: VideoSignalRange, hasAlpha: Bool
    ) {
        self.pixelFormat = pixelFormat
        self.planePixelFormats = planePixelFormats
        self.layout = layout
        self.chroma = chroma
        self.packing = packing
        self.range = range
        self.hasAlpha = hasAlpha
    }
}

/// Errors thrown while initializing `MetalVideoBridge` or mapping a `CVPixelBuffer` to Metal textures.
public enum MetalVideoBridgeError: Error, Hashable, Sendable, CustomStringConvertible {
    /// `CVMetalTextureCacheCreate` failed with this CoreVideo status.
    case cacheCreationFailed(status: CVReturn)
    /// `maximumTextureAge` is negative or not finite.
    case invalidMaximumTextureAge(Double)
    /// The pixel buffer's CoreVideo format is not in the bridge's supported format table.
    case unsupportedPixelFormat(OSType)
    /// The frame dimensions are outside `1...VideoSourceDescriptor.maximumDimension`.
    case invalidDimensions(width: Int, height: Int, maximum: Int)
    /// The pixel buffer has no backing `IOSurface` (`CVPixelBufferGetIOSurface` returned nil).
    case missingIOSurface
    /// The pixel buffer is not compatible with `kCVPixelBufferMetalCompatibilityKey`.
    case notMetalCompatible
    /// The pixel buffer's plane count disagrees with the descriptor's `planes`.
    case planeCountMismatch(expected: Int, actual: Int)
    /// One plane's width or height disagrees with the descriptor's `planes`.
    case planeDimensionsMismatch(plane: Int, expectedWidth: Int, expectedHeight: Int, actualWidth: Int, actualHeight: Int)
    /// The buffer carries no usable color attachments (or a Y'CbCr buffer carries no matrix attachment)
    /// and the caller provided no explicit `VideoSignalDescription`.
    case missingColorAttachments
    /// The caller-supplied signal range disagrees with the pixel format's fixed component range.
    case rangeMismatch(pixelFormat: OSType, formatRange: VideoSignalRange, requested: VideoSignalRange)
    /// Reading the buffer's color attachments through `VideoColorBridge` failed.
    case metadataError(VideoMetadataError)
    /// `VideoSourceDescriptor` rejected the signal and layout combination.
    case invalidSignal(String)
    /// `CVMetalTextureCacheCreateTextureFromImage` or `CVMetalTextureGetTexture` failed for `plane`.
    case textureCreationFailed(plane: Int, status: CVReturn)

    public var description: String {
        switch self {
        case .cacheCreationFailed(let status):
            "CVMetalTextureCacheCreate failed with CVReturn \(status)."
        case .invalidMaximumTextureAge(let age):
            "Invalid maximum texture age \(age); expected a finite non-negative number of seconds."
        case .unsupportedPixelFormat(let format):
            "Unsupported CoreVideo pixel format \(MetalVideoBridge.fourCharCodeString(format))."
        case .invalidDimensions(let width, let height, let maximum):
            "Video frame dimensions \(width)×\(height) are outside 1...\(maximum)."
        case .missingIOSurface:
            "Pixel buffer is not backed by an IOSurface; zero-copy Metal textures require IOSurface backing."
        case .notMetalCompatible:
            "Pixel buffer is not compatible with kCVPixelBufferMetalCompatibilityKey."
        case .planeCountMismatch(let expected, let actual):
            "Pixel buffer has \(actual) plane(s); expected \(expected)."
        case .planeDimensionsMismatch(let plane, let ew, let eh, let aw, let ah):
            "Plane \(plane) has size \(aw)×\(ah); expected \(ew)×\(eh)."
        case .missingColorAttachments:
            "Pixel buffer lacks required color attachments; pass an explicit VideoSignalDescription."
        case .rangeMismatch(let format, let formatRange, let requested):
            "Signal range \(requested) disagrees with pixel format \(MetalVideoBridge.fourCharCodeString(format)) range \(formatRange)."
        case .metadataError(let error):
            "Failed to read pixel buffer color metadata: \(error)."
        case .invalidSignal(let message):
            "Invalid video signal description: \(message)"
        case .textureCreationFailed(let plane, let status):
            "CVMetalTextureCacheCreateTextureFromImage failed for plane \(plane) with CVReturn \(status)."
        }
    }
}

/// Zero-copy Metal textures for one decoded `CVPixelBuffer`, paired with its `VideoSourceDescriptor`.
///
/// **Lifetime contract:** Retain `MetalVideoFrame` until all GPU work (for example, any `MTLCommandBuffer`
/// reading `textures`) has completed. `MetalVideoFrame` retains the underlying `CVMetalTexture` objects and
/// the source `CVPixelBuffer` (`CVMetalTextureCache.h`, `CVMetalTexture.h`), preventing CoreVideo's texture
/// cache and pixel buffer pools from recycling the backing `IOSurface` while the GPU is reading it.
public struct MetalVideoFrame: @unchecked Sendable {
    /// Describes the frame's layout, chroma sampling, sample packing, alpha presence and color signal.
    public let descriptor: VideoSourceDescriptor
    /// Color metadata read from the pixel buffer's attachments via `VideoColorBridge.metadata(of:)`, or
    /// nil when an explicit `VideoSignalDescription` override bypassed reading attachments.
    public let metadata: VideoColorMetadata?
    /// One Metal texture per plane in `descriptor.planes` order (2 for bi-planar Y'CbCr, 1 otherwise).
    public let textures: [any MTLTexture]

    /// The primary plane texture (luma for bi-planar Y'CbCr, or the only plane).
    public var plane0: any MTLTexture { textures[0] }
    /// The interleaved CbCr plane texture for bi-planar Y'CbCr formats, or nil for single-plane formats.
    public var plane1: (any MTLTexture)? { textures.count > 1 ? textures[1] : nil }

    // Retain both the source CVPixelBuffer and every CVMetalTexture for as long as this frame lives
    // (CVMetalTextureCache.h: "Clients should retain CVMetalTexture objects until they are done using the
    // images in them"). Kept private so callers cannot mutate the pixel buffer across concurrency domains.
    private let pixelBuffer: CVPixelBuffer
    private let metalTextures: [CVMetalTexture]

    fileprivate init(
        descriptor: VideoSourceDescriptor, metadata: VideoColorMetadata?, textures: [any MTLTexture],
        pixelBuffer: CVPixelBuffer, metalTextures: [CVMetalTexture]
    ) {
        self.descriptor = descriptor
        self.metadata = metadata
        self.textures = textures
        self.pixelBuffer = pixelBuffer
        self.metalTextures = metalTextures
    }
}

/// Thread-safe bridge around `CVMetalTextureCache` for a single `MTLDevice`.
///
/// Validates pixel format, dimensions, `IOSurface` backing, `kCVPixelBufferMetalCompatibilityKey`, plane
/// count and plane sizes before creating zero-copy `CVMetalTexture` bindings. Serializes all access to the
/// underlying `CVMetalTextureCache` so multiple threads can safely create frames and flush concurrently.
public final class MetalVideoBridge: Sendable {
    /// The Metal device whose textures this bridge creates.
    public let device: any MTLDevice

    private struct CacheBox: @unchecked Sendable {
        let raw: CVMetalTextureCache
    }
    private let cache: Mutex<CacheBox>

    /// Creates a texture cache for `device`.
    /// - Parameters:
    ///   - device: The Metal device for which textures will be created.
    ///   - maximumTextureAge: Optional `kCVMetalTextureCacheMaximumTextureAgeKey` in seconds
    ///     (`CVMetalTextureCache.h`: default is 1 second; 0 disables automatic age-out).
    public init(device: any MTLDevice, maximumTextureAge: Double? = nil) throws(MetalVideoBridgeError) {
        var cacheAttributes: CFDictionary?
        if let maximumTextureAge {
            guard maximumTextureAge.isFinite, maximumTextureAge >= 0 else {
                throw .invalidMaximumTextureAge(maximumTextureAge)
            }
            cacheAttributes = [kCVMetalTextureCacheMaximumTextureAgeKey: maximumTextureAge as CFNumber] as CFDictionary
        }
        var created: CVMetalTextureCache?
        let status = CVMetalTextureCacheCreate(kCFAllocatorDefault, cacheAttributes, device, nil, &created)
        guard status == kCVReturnSuccess, let created else {
            throw .cacheCreationFailed(status: status)
        }
        self.device = device
        self.cache = Mutex(CacheBox(raw: created))
    }

    /// Maps `pixelBuffer` to zero-copy Metal plane textures and builds its `VideoSourceDescriptor`.
    ///
    /// - Parameters:
    ///   - pixelBuffer: An `IOSurface`-backed, Metal-compatible `CVPixelBuffer` in a supported pixel format.
    ///   - signal: Optional explicit `VideoSignalDescription`. When nil, the bridge reads color attachments via
    ///     `VideoColorBridge.metadata(of:)` and throws `.missingColorAttachments` if the buffer lacks usable
    ///     color tags (for Y'CbCr, a matrix attachment; for RGB, at least primaries, transfer or gamma level).
    ///     For interleaved RGB formats, the descriptor's matrix is set to `.identity` even when the buffer
    ///     carries an inherited Y'CbCr matrix attachment. When `signal` is supplied, its `range` must match
    ///     the pixel format's fixed range and attachment reading is bypassed.
    /// - Returns: A `MetalVideoFrame` that retains the `CVMetalTexture`s and `pixelBuffer`.
    public func makeFrame(
        from pixelBuffer: CVPixelBuffer, signal explicitSignal: VideoSignalDescription? = nil
    ) throws(MetalVideoBridgeError) -> MetalVideoFrame {
        let pixelFormat = CVPixelBufferGetPixelFormatType(pixelBuffer)
        guard let info = Self.formatInfo(for: pixelFormat) else {
            throw .unsupportedPixelFormat(pixelFormat)
        }

        let width = CVPixelBufferGetWidth(pixelBuffer)
        let height = CVPixelBufferGetHeight(pixelBuffer)
        guard (1...VideoSourceDescriptor.maximumDimension).contains(width),
            (1...VideoSourceDescriptor.maximumDimension).contains(height)
        else {
            throw .invalidDimensions(width: width, height: height, maximum: VideoSourceDescriptor.maximumDimension)
        }

        // Validate IOSurface backing and Metal compatibility before creating any GPU resources.
        guard CVPixelBufferGetIOSurface(pixelBuffer) != nil else {
            throw .missingIOSurface
        }
        guard CVPixelBufferIsCompatibleWithAttributes(
            pixelBuffer, [kCVPixelBufferMetalCompatibilityKey: true] as CFDictionary)
        else {
            throw .notMetalCompatible
        }

        let (resolvedSignal, metadata) = try resolveSignal(for: pixelBuffer, info: info, explicit: explicitSignal)

        let descriptor: VideoSourceDescriptor
        do {
            descriptor = try VideoSourceDescriptor(
                pixelFormat: pixelFormat, width: width, height: height, layout: info.layout, chroma: info.chroma,
                packing: info.packing, signal: resolvedSignal, hasAlpha: info.hasAlpha)
        } catch {
            throw .invalidSignal(error.localizedDescription)
        }

        try validatePlanes(of: pixelBuffer, descriptor: descriptor)

        let textureAttributes = [kCVMetalTextureUsage: NSNumber(value: MTLTextureUsage.shaderRead.rawValue)] as CFDictionary
        return try cache.withLock { box throws(MetalVideoBridgeError) -> MetalVideoFrame in
            var cvTextures: [CVMetalTexture] = []
            var mtlTextures: [any MTLTexture] = []
            cvTextures.reserveCapacity(descriptor.planes.count)
            mtlTextures.reserveCapacity(descriptor.planes.count)

            for (index, plane) in descriptor.planes.enumerated() {
                var cvTexture: CVMetalTexture?
                let status = CVMetalTextureCacheCreateTextureFromImage(
                    kCFAllocatorDefault, box.raw, pixelBuffer, textureAttributes,
                    info.planePixelFormats[index], plane.width, plane.height, index, &cvTexture)
                guard status == kCVReturnSuccess, let cvTexture, let mtlTexture = CVMetalTextureGetTexture(cvTexture) else {
                    throw .textureCreationFailed(plane: index, status: status)
                }
                cvTextures.append(cvTexture)
                mtlTextures.append(mtlTexture)
            }
            return MetalVideoFrame(
                descriptor: descriptor, metadata: metadata, textures: mtlTextures,
                pixelBuffer: pixelBuffer, metalTextures: cvTextures)
        }
    }

    /// Flushes internal texture cache entries that are no longer retained by any live `MetalVideoFrame`
    /// (`CVMetalTextureCacheFlush`, `CVMetalTextureCache.h`).
    public func flush() {
        cache.withLock { box in
            CVMetalTextureCacheFlush(box.raw, 0)
        }
    }

    // MARK: - Supported formats

    /// Every CoreVideo pixel format supported by `MetalVideoBridge`, in table order.
    public static let supportedPixelFormats: [OSType] = formatTable.map(\.pixelFormat)

    /// Returns the Metal plane mapping and signal properties for `pixelFormat`, or nil when unsupported.
    public static func formatInfo(for pixelFormat: OSType) -> MetalVideoFormatInfo? {
        formatTableByCode[pixelFormat]
    }

    /// Formats a CoreVideo four-character code as `'xxxx'` when printable ASCII, or `0xXXXXXXXX` otherwise.
    public static func fourCharCodeString(_ code: OSType) -> String {
        let bytes: [UInt8] = [
            UInt8((code >> 24) & 0xFF),
            UInt8((code >> 16) & 0xFF),
            UInt8((code >> 8) & 0xFF),
            UInt8(code & 0xFF),
        ]
        if bytes.allSatisfy({ (0x20...0x7E).contains($0) }), let ascii = String(bytes: bytes, encoding: .ascii) {
            return "'\(ascii)'"
        }
        return String(format: "0x%08X", code)
    }

    // MARK: - Private

    private func resolveSignal(
        for pixelBuffer: CVPixelBuffer, info: MetalVideoFormatInfo, explicit: VideoSignalDescription?
    ) throws(MetalVideoBridgeError) -> (VideoSignalDescription, VideoColorMetadata?) {
        if let explicit {
            guard explicit.range == info.range else {
                throw .rangeMismatch(pixelFormat: info.pixelFormat, formatRange: info.range, requested: explicit.range)
            }
            return (explicit, nil)
        }

        let metadata: VideoColorMetadata
        do {
            metadata = try VideoColorBridge.metadata(of: pixelBuffer)
        } catch {
            throw .metadataError(error)
        }

        var signal = metadata.signal
        guard signal.range == info.range else {
            throw .rangeMismatch(pixelFormat: info.pixelFormat, formatRange: info.range, requested: signal.range)
        }

        switch info.layout {
        case .interleavedRGBA:
            // An RGB buffer may carry an inherited Y'CbCr matrix attachment from a decoded bitstream,
            // while its stored samples are RGB. Require at least primaries, transfer or gamma to be tagged.
            guard signal.primaries != .unspecified || signal.transfer != .unspecified || signal.gammaLevel != nil else {
                throw .missingColorAttachments
            }
            signal.matrix = .identity
        case .biPlanarYCbCr, .interleavedAYCbCr, .packedYCbCr422:
            // Decoding Y'CbCr requires a matrix; absent color attachments leave matrix .unspecified.
            guard signal.matrix != .unspecified else {
                throw .missingColorAttachments
            }
        }
        return (signal, metadata)
    }

    private func validatePlanes(
        of pixelBuffer: CVPixelBuffer, descriptor: VideoSourceDescriptor
    ) throws(MetalVideoBridgeError) {
        let expected = descriptor.planes
        let isPlanar = CVPixelBufferIsPlanar(pixelBuffer)
        if expected.count == 1 {
            if isPlanar {
                let actualCount = CVPixelBufferGetPlaneCount(pixelBuffer)
                guard actualCount == 1 else { throw .planeCountMismatch(expected: 1, actual: actualCount) }
                let pw = CVPixelBufferGetWidthOfPlane(pixelBuffer, 0)
                let ph = CVPixelBufferGetHeightOfPlane(pixelBuffer, 0)
                guard pw == expected[0].width, ph == expected[0].height else {
                    throw .planeDimensionsMismatch(
                        plane: 0, expectedWidth: expected[0].width, expectedHeight: expected[0].height,
                        actualWidth: pw, actualHeight: ph)
                }
            } else {
                // CVPixelBuffer.h: CVPixelBufferGetPlaneCount returns 0 for non-planar (single-plane) buffers.
                let pw: Int
                if descriptor.layout == .packedYCbCr422 {
                    // CoreVideo reports luma pixels. A Metal texel is one eight-byte block of two pixels.
                    let bytesPerTexel = expected[0].components * MemoryLayout<UInt16>.stride
                    pw = min(expected[0].width, CVPixelBufferGetBytesPerRow(pixelBuffer) / bytesPerTexel)
                } else {
                    pw = descriptor.width
                }
                guard pw == expected[0].width, descriptor.height == expected[0].height else {
                    throw .planeDimensionsMismatch(
                        plane: 0, expectedWidth: expected[0].width, expectedHeight: expected[0].height,
                        actualWidth: pw, actualHeight: descriptor.height)
                }
            }
            return
        }

        guard isPlanar else {
            throw .planeCountMismatch(expected: expected.count, actual: 1)
        }
        let actualCount = CVPixelBufferGetPlaneCount(pixelBuffer)
        guard actualCount == expected.count else {
            throw .planeCountMismatch(expected: expected.count, actual: actualCount)
        }
        for (index, plane) in expected.enumerated() {
            let pw = CVPixelBufferGetWidthOfPlane(pixelBuffer, index)
            let ph = CVPixelBufferGetHeightOfPlane(pixelBuffer, index)
            guard pw == plane.width, ph == plane.height else {
                throw .planeDimensionsMismatch(
                    plane: index, expectedWidth: plane.width, expectedHeight: plane.height,
                    actualWidth: pw, actualHeight: ph)
            }
        }
    }

    /// Supported pixel formats. Every layout, bit packing, range and Metal pixel format cites CoreVideo and
    /// Metal SDK headers and is verified by GPU readback in `MetalVideoBridgeTests`.
    private static let formatTable: [MetalVideoFormatInfo] = [
        // 8-bit bi-planar Y'CbCr (CVPixelBuffer.h lines 79–84; CVMetalTextureCache.h lines 101–105:
        // plane 0 is r8Unorm luma, plane 1 is rg8Unorm interleaved Cb, Cr).
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange,  // '420v'
            planePixelFormats: [.r8Unorm, .rg8Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv420, packing: .native(bits: 8), range: .narrow, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,   // '420f'
            planePixelFormats: [.r8Unorm, .rg8Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv420, packing: .native(bits: 8), range: .full, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_422YpCbCr8BiPlanarVideoRange,  // '422v'
            planePixelFormats: [.r8Unorm, .rg8Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv422, packing: .native(bits: 8), range: .narrow, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_422YpCbCr8BiPlanarFullRange,   // '422f'
            planePixelFormats: [.r8Unorm, .rg8Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv422, packing: .native(bits: 8), range: .full, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_444YpCbCr8BiPlanarVideoRange,  // '444v'
            planePixelFormats: [.r8Unorm, .rg8Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv444, packing: .native(bits: 8), range: .narrow, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_444YpCbCr8BiPlanarFullRange,   // '444f'
            planePixelFormats: [.r8Unorm, .rg8Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv444, packing: .native(bits: 8), range: .full, hasAlpha: false),

        // 10-bit bi-planar Y'CbCr: each 10-bit sample sits in the MSBs of a 16-bit word
        // (CVPixelBuffer.h lines 111–116; MTLPixelFormat.h lines 28, 91: r16Unorm, rg16Unorm).
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange, // 'x420'
            planePixelFormats: [.r16Unorm, .rg16Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv420, packing: .msbPacked(bits: 10), range: .narrow, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_420YpCbCr10BiPlanarFullRange,  // 'xf20'
            planePixelFormats: [.r16Unorm, .rg16Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv420, packing: .msbPacked(bits: 10), range: .full, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_422YpCbCr10BiPlanarVideoRange, // 'x422'
            planePixelFormats: [.r16Unorm, .rg16Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv422, packing: .msbPacked(bits: 10), range: .narrow, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_422YpCbCr10BiPlanarFullRange,  // 'xf22'
            planePixelFormats: [.r16Unorm, .rg16Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv422, packing: .msbPacked(bits: 10), range: .full, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_444YpCbCr10BiPlanarVideoRange, // 'x444'
            planePixelFormats: [.r16Unorm, .rg16Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv444, packing: .msbPacked(bits: 10), range: .narrow, hasAlpha: false),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_444YpCbCr10BiPlanarFullRange,  // 'xf44'
            planePixelFormats: [.r16Unorm, .rg16Unorm],
            layout: .biPlanarYCbCr, chroma: .yuv444, packing: .msbPacked(bits: 10), range: .full, hasAlpha: false),

        // CVPixelBuffer.h names v216; vImage Conversion.h and Apple TN2162 give the little-endian
        // Cb, Y′0, Cr, Y′1 order. CoreVideo declares 64-bit blocks of two luma pixels and video range.
        // Narrow-range pedestals and excursions scale by the same power of two as the left-justified codes.
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_422YpCbCr16,                    // 'v216'
            planePixelFormats: [.rgba16Unorm],
            layout: .packedYCbCr422, chroma: .yuv422, packing: .native(bits: 16), range: .narrow, hasAlpha: false),

        // 16-bit interleaved AY'CbCr 4:4:4:4 for ProRes 4444 with alpha
        // (CVPixelBuffer.h line 70: ordered A Y' Cb Cr, full range alpha, video range Y'CbCr, 16-bit LE samples;
        // MTLPixelFormat.h line 172: rgba16Unorm delivers (A, Y', Cb, Cr) in texture lanes (r, g, b, a)).
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_4444AYpCbCr16,                 // 'y416'
            planePixelFormats: [.rgba16Unorm],
            layout: .interleavedAYCbCr, chroma: .yuv444, packing: .native(bits: 16), range: .narrow, hasAlpha: true),

        // Interleaved float RGBA (CVPixelBuffer.h lines 101–102; MTLPixelFormat.h lines 176, 214).
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_64RGBAHalf,                    // 'RGhA'
            planePixelFormats: [.rgba16Float],
            layout: .interleavedRGBA, chroma: .yuv444, packing: .normalizedFloat, range: .full, hasAlpha: true),
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_128RGBAFloat,                  // 'RGfA'
            planePixelFormats: [.rgba32Float],
            layout: .interleavedRGBA, chroma: .yuv444, packing: .normalizedFloat, range: .full, hasAlpha: true),

        // Little-endian ARGB2101010 full-range packed 32-bit word: bits [31:30]=A, [29:20]=R, [19:10]=G, [9:0]=B
        // (CVPixelBuffer.h line 90; MTLPixelFormat.h line 114: bgr10a2Unorm unpacks to (R, G, B, A) in lanes 0–3,
        // verified by GPU readback in MetalVideoBridgeTests).
        MetalVideoFormatInfo(
            pixelFormat: kCVPixelFormatType_ARGB2101010LEPacked,           // 'l10r'
            planePixelFormats: [.bgr10a2Unorm],
            layout: .interleavedRGBA, chroma: .yuv444, packing: .native(bits: 10), range: .full, hasAlpha: true),
    ]

    private static let formatTableByCode: [OSType: MetalVideoFormatInfo] = Dictionary(
        uniqueKeysWithValues: formatTable.map { ($0.pixelFormat, $0) })
}
