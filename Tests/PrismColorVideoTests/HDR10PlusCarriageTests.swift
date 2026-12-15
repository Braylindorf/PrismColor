import CoreMedia
import CoreVideo
import Foundation
import Metal
import PrismColorCore
import PrismColorVideo
import Testing

@Suite struct HDR10PlusCarriageTests {
    @Test func registeredPrefixSEIBytes() throws {
        let metadata = try HDR10Plus(mode: .legacy, targetedDisplayMaximumLuminanceCode: 0, windows: [
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: []),
        ])
        // Independently laid out Table 167 bits, then H.265 §§7.3.1, 7.3.5 and D.2.6.
        let expected = Data([
            0x4e, 0x01, 0x04, 0x16, 0xb5, 0x00, 0x3c, 0x00, 0x01, 0x04, 0x00, 0x40,
            0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x00, 0x03,
            0x00, 0x00, 0x03, 0x00, 0x00, 0x03, 0x00, 0x00, 0x80,
        ])
        #expect(HDR10PlusCarriage.hevcPrefixSEINALUnit(for: metadata) == expected)
    }

    @Test func extendedSizeUsesUnescapedByteCount() throws {
        let grid = HDR10Plus.PeakLuminanceGrid(rows: 25, columns: 25, values: Array(repeating: 0, count: 625))
        let metadata = try HDR10Plus(mode: .legacy, targetedDisplayMaximumLuminanceCode: 0,
                                     targetedDisplayActualPeakLuminance: grid,
                                     windows: [.init(maxSCL: .zero, averageMaxRGB: 0, distribution: [])],
                                     masteringDisplayActualPeakLuminance: grid)
        let nal = HDR10PlusCarriage.hevcPrefixSEINALUnit(for: metadata)
        #expect(nal.prefix(5) == Data([0x4e, 0x01, 4, 0xff, 0xff]))
        let data = [UInt8](nal.dropFirst(2))
        var rbsp = Data()
        for index in data.indices {
            if index >= 2, data[index - 1] == 0, data[index - 2] == 0, data[index] == 3 {
                #expect(index + 1 < data.count)
                #expect(data[index + 1] <= 3)
            } else {
                rbsp.append(data[index])
            }
        }
        let payload = metadata.t35Payload()
        #expect(Int(rbsp[3]) + 510 == payload.count)
        #expect(rbsp.dropFirst(4).dropLast() == payload)
        #expect(rbsp.last == 0x80)
    }

    @Test func opaqueCoreMediaSampleAttachment() throws {
        var pixelBuffer: CVPixelBuffer?
        #expect(CVPixelBufferCreate(nil, 16, 16, kCVPixelFormatType_32BGRA, nil, &pixelBuffer) == noErr)
        let image = try #require(pixelBuffer)
        var format: CMVideoFormatDescription?
        #expect(CMVideoFormatDescriptionCreateForImageBuffer(allocator: nil, imageBuffer: image,
                                                             formatDescriptionOut: &format) == noErr)
        var sampleBuffer: CMSampleBuffer?
        var timing = CMSampleTimingInfo(duration: .invalid, presentationTimeStamp: .zero, decodeTimeStamp: .invalid)
        #expect(CMSampleBufferCreateReadyWithImageBuffer(allocator: nil, imageBuffer: image,
                                                        formatDescription: try #require(format), sampleTiming: &timing,
                                                        sampleBufferOut: &sampleBuffer) == noErr)
        let sample = try #require(sampleBuffer)
        #expect(try HDR10PlusCarriage.coreMediaAttachment(in: sample) == nil)
        let opaque = Data([0xb5, 0x3c, 0x00, 0x01, 0x00, 0x04, 0x01])
        try HDR10PlusCarriage.setCoreMediaAttachment(opaque, in: sample)
        #expect(try HDR10PlusCarriage.coreMediaAttachment(in: sample) == opaque)
        #expect(throws: ColorError.self) {
            try HDR10PlusCarriage.setCoreMediaAttachment(Data([0]), in: sample)
        }
        #expect(throws: ColorError.self) {
            try HDR10PlusCarriage.coreMediaAttachment(in: sample, sampleIndex: 1)
        }
        try HDR10PlusCarriage.setCoreMediaAttachment(nil, in: sample)
        #expect(try HDR10PlusCarriage.coreMediaAttachment(in: sample) == nil)
    }

    private func verifyTexture<Scalar: BinaryFloatingPoint & SIMDScalar>(
        device: any MTLDevice, pixelFormat: MTLPixelFormat, input: LightLevelAnalysis.Input, pixels: [SIMD4<Scalar>]
    ) async throws {
        let queue = try #require(device.makeCommandQueue())
        let descriptor = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: pixelFormat, width: 3, height: 2,
                                                                   mipmapped: false)
        descriptor.usage = [.shaderRead, .pixelFormatView]
        descriptor.storageMode = .shared
        let source = try #require(device.makeTexture(descriptor: descriptor))
        let fullRegion = MTLRegionMake2D(0, 0, 3, 2)
        pixels.withUnsafeBytes { bytes in
            if let base = bytes.baseAddress {
                source.replace(region: fullRegion, mipmapLevel: 0, withBytes: base,
                               bytesPerRow: 3 * MemoryLayout<SIMD4<Scalar>>.stride)
            }
        }
        descriptor.storageMode = .private
        let texture = try #require(device.makeTexture(descriptor: descriptor))
        let command = try #require(queue.makeCommandBuffer())
        let blit = try #require(command.makeBlitCommandEncoder())
        blit.copy(from: source, sourceSlice: 0, sourceLevel: 0, sourceOrigin: fullRegion.origin, sourceSize: fullRegion.size,
                  to: texture, destinationSlice: 0, destinationLevel: 0, destinationOrigin: fullRegion.origin)
        blit.endEncoding()
        command.commit()

        let indices = [1, 2, 4, 5]
        let rgb = indices.map { index in
            let value = pixels[index]
            return SIMD3(value.x, value.y, value.z)
        }
        let expected = try HDR10PlusGeneration.frame(rgb, width: 2, height: 2, input: input,
                                                     targetedDisplayMaximumLuminance: 500)
        let actual = try await HDR10PlusGeneration.frame(texture: texture, activeRegion: MTLRegionMake2D(1, 0, 2, 2),
                                                         commandQueue: queue, input: input,
                                                         targetedDisplayMaximumLuminance: 500)
        #expect(actual == expected)
        #expect(actual.t35Payload() == expected.t35Payload())

        func view(_ channels: MTLTextureSwizzleChannels) throws -> any MTLTexture {
            try #require(texture.makeTextureView(pixelFormat: pixelFormat, textureType: .type2D,
                                                 levels: 0..<1, slices: 0..<1, swizzle: channels))
        }
        for mapping in [MTLTextureSwizzleChannels(red: .blue, green: .green, blue: .red, alpha: .alpha),
                        .init(red: .zero, green: .green, blue: .blue, alpha: .alpha)] {
            let swapped = try view(mapping)
            await #expect(throws: ColorError.self) {
                try await HDR10PlusGeneration.frame(texture: swapped, activeRegion: MTLRegionMake2D(1, 0, 2, 2),
                                                     commandQueue: queue, input: input,
                                                     targetedDisplayMaximumLuminance: 500)
            }
        }
        let opaque = try view(.init(red: .red, green: .green, blue: .blue, alpha: .one))
        let unchanged = try await HDR10PlusGeneration.frame(texture: opaque, activeRegion: MTLRegionMake2D(1, 0, 2, 2),
                                                            commandQueue: queue, input: input,
                                                            targetedDisplayMaximumLuminance: 500)
        #expect(unchanged == expected)
    }

    @Test func privateMetalTextureMatchesCPUInBothInputEncodings() async throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let rgba: [SIMD4<Float>] = [
            SIMD4(1, 1, 1, 1), SIMD4(0.125, 0.25, 0, 1), SIMD4(0.25, 0, 0.5, 1),
            SIMD4(1, 1, 1, 1), SIMD4(0.75, 0.1, 0.2, 1), SIMD4(0.5, 0.625, 0.875, 1),
        ]
        try await verifyTexture(device: device, pixelFormat: .rgba32Float, input: .displayLinear,
                                pixels: rgba.map { $0 * 100 })
        try await verifyTexture(device: device, pixelFormat: .rgba16Float, input: .pq, pixels: rgba.map {
            SIMD4<Float16>(Float16($0.x), Float16($0.y), Float16($0.z), Float16($0.w))
        })
    }
}
