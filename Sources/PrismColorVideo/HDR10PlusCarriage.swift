import CoreMedia
import Foundation
import Metal
import PrismColorCore

public enum HDR10PlusCarriage {
    /// A single-layer HEVC prefix SEI NAL unit at TemporalId zero, with no start code or length prefix.
    /// The caller places it before the first VCL NAL unit of the associated access unit.
    public static func hevcPrefixSEINALUnit(for metadata: HDR10Plus) -> Data {
        let payload = metadata.t35Payload()
        // H.265 §§7.3.2.4, 7.3.2.11, 7.3.5 and D.2.6. The size counts RBSP payload bytes.
        var rbsp = Data([4])
        rbsp.append(contentsOf: repeatElement(0xff, count: payload.count / 255))
        rbsp.append(UInt8(payload.count % 255))
        rbsp.append(payload)
        rbsp.append(0x80)

        // H.265 Table 7-1 and §7.3.1. Insert prevention bytes after the NAL header.
        var nal = Data([0x4e, 0x01])
        var consecutiveZeros = 0
        for byte in rbsp {
            if consecutiveZeros == 2, byte <= 3 {
                nal.append(3)
                consecutiveZeros = 0
            }
            nal.append(byte)
            consecutiveZeros = byte == 0 ? consecutiveZeros + 1 : 0
        }
        return nal
    }

    /// Reads Apple's opaque sample attachment bytes. The attachment is separate from in-band SEI.
    public static func coreMediaAttachment(in sampleBuffer: CMSampleBuffer, sampleIndex: Int = 0) throws -> Data? {
        guard let attachments = try sampleAttachments(in: sampleBuffer, sampleIndex: sampleIndex, create: false),
              let value = CFDictionaryGetValue(attachments, attachmentKey) else { return nil }
        let object = Unmanaged<CFTypeRef>.fromOpaque(value).takeUnretainedValue()
        guard let data = object as? Data, data.first == 0xb5 else {
            throw ColorError("Invalid CoreMedia HDR10+ attachment.")
        }
        return data
    }

    /// Sets or removes bytes already in Apple's attachment format (CMSampleBuffer.h).
    /// This operation changes the sample dictionary. Keep the bytes in the Apple format.
    public static func setCoreMediaAttachment(
        _ data: Data?, in sampleBuffer: CMSampleBuffer, sampleIndex: Int = 0
    ) throws {
        if let data, data.first != 0xb5 { throw ColorError("Invalid CoreMedia HDR10+ attachment.") }
        guard let attachments = try sampleAttachments(in: sampleBuffer, sampleIndex: sampleIndex, create: data != nil)
        else { return }
        if let data {
            let value = data as CFData
            CFDictionarySetValue(attachments, attachmentKey, Unmanaged.passUnretained(value).toOpaque())
        } else {
            CFDictionaryRemoveValue(attachments, attachmentKey)
        }
    }

    private static var attachmentKey: UnsafeRawPointer {
        UnsafeRawPointer(Unmanaged.passUnretained(kCMSampleAttachmentKey_HDR10PlusPerFrameData).toOpaque())
    }

    private static func sampleAttachments(
        in sampleBuffer: CMSampleBuffer, sampleIndex: Int, create: Bool
    ) throws -> CFMutableDictionary? {
        guard (0..<CMSampleBufferGetNumSamples(sampleBuffer)).contains(sampleIndex) else {
            throw ColorError("CoreMedia HDR10+ sample index is out of range.")
        }
        guard let array = CMSampleBufferGetSampleAttachmentsArray(sampleBuffer, createIfNecessary: create),
              let value = CFArrayGetValueAtIndex(array, sampleIndex) else {
            if create { throw ColorError("Cannot create the CoreMedia HDR10+ sample attachment.") }
            return nil
        }
        // CMSampleBufferGetSampleAttachmentsArray returns one mutable dictionary per sample.
        return Unmanaged<CFMutableDictionary>.fromOpaque(value).takeUnretainedValue()
    }
}

extension HDR10PlusGeneration {
    /// Stages a single-sample, straight RGB Metal texture and runs the CPU reference calculation.
    /// Inputs use RGBA16F or RGBA32F with identity RGB swizzles. Alpha is ignored. Coordinates have an upper-left origin.
    /// Submit the texture producer before calling on the same queue, or synchronize the producer first.
    public static func frame(
        texture: any MTLTexture, activeRegion: MTLRegion, commandQueue: any MTLCommandQueue,
        input: LightLevelAnalysis.Input = .displayLinear, targetedDisplayMaximumLuminance: UInt32
    ) async throws -> HDR10Plus {
        let origin = activeRegion.origin
        let size = activeRegion.size
        // A blit copies storage bytes, bypassing the view's shader-visible channel mapping.
        let swizzle = texture.swizzle
        guard swizzle.red == .red, swizzle.green == .green, swizzle.blue == .blue,
              texture.textureType == .type2D, texture.sampleCount == 1,
              !texture.isFramebufferOnly, texture.storageMode != .memoryless,
              texture.pixelFormat == .rgba16Float || texture.pixelFormat == .rgba32Float,
              texture.device.registryID == commandQueue.device.registryID,
              size.width > 0, size.height > 0, size.depth == 1,
              origin.x >= 0, origin.y >= 0, origin.z == 0,
              size.width <= texture.width, origin.x <= texture.width - size.width,
              size.height <= texture.height, origin.y <= texture.height - size.height,
              targetedDisplayMaximumLuminance <= 10_000 else {
            throw ColorError("Invalid HDR10+ Metal texture, active region, queue or target display luminance.")
        }

        let pixelBytes = texture.pixelFormat == .rgba16Float ? 8 : 16
        let (unalignedRowBytes, rowOverflow) = size.width.multipliedReportingOverflow(by: pixelBytes)
        guard !rowOverflow, unalignedRowBytes <= Int.max - 255 else {
            throw ColorError("HDR10+ Metal texture row size is out of range.")
        }
        let rowBytes = (unalignedRowBytes + 255) & ~255
        let (length, overflow) = rowBytes.multipliedReportingOverflow(by: size.height)
        guard !overflow, length <= texture.device.maxBufferLength,
              let staging = texture.device.makeBuffer(length: length, options: .storageModeShared),
              let command = commandQueue.makeCommandBuffer(), let blit = command.makeBlitCommandEncoder() else {
            throw ColorError("Cannot stage the HDR10+ Metal texture.")
        }
        blit.copy(from: texture, sourceSlice: 0, sourceLevel: 0, sourceOrigin: origin, sourceSize: size,
                  to: staging, destinationOffset: 0, destinationBytesPerRow: rowBytes, destinationBytesPerImage: 0)
        blit.endEncoding()
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, any Error>) in
            command.addCompletedHandler {
                if $0.status == .completed {
                    continuation.resume()
                } else {
                    continuation.resume(throwing: $0.error ?? ColorError("HDR10+ Metal texture readback failed."))
                }
            }
            command.commit()
        }

        func analyze<Scalar: BinaryFloatingPoint & SIMDScalar>(_: Scalar.Type) throws -> HDR10Plus {
            try frame(width: size.width, height: size.height, input: input,
                      targetedDisplayMaximumLuminance: targetedDisplayMaximumLuminance) { x, y in
                let row = staging.contents().advanced(by: y * rowBytes).assumingMemoryBound(to: SIMD4<Scalar>.self)
                let sample = row[x]
                return SIMD3(sample.x, sample.y, sample.z)
            }
        }

        if texture.pixelFormat == .rgba16Float { return try analyze(Float16.self) }
        return try analyze(Float.self)
    }
}
