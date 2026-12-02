import Foundation
import PrismColorCore
import Testing
import simd

@Suite struct ChromaSamplingTests {
    private func signal(
        _ matrix: CICPMatrixCoefficients = .bt709,
        range: VideoSignalRange = .narrow,
        location: ChromaLocation? = nil
    ) -> VideoSignalDescription {
        VideoSignalDescription(
            primaries: matrix == .bt2020NonConstant || matrix == .bt2020Constant ? .bt2020 : .bt709,
            transfer: .bt709,
            matrix: matrix,
            range: range,
            chromaLocation: location)
    }

    // MARK: - Chroma siting

    @Test(arguments: ChromaLocation.allCases)
    func siting420EdgesLandAtExpectedLumaPositions(location: ChromaLocation) throws {
        // 8×8 frame with 4×4 chroma. Cb steps 0 → 255 between chroma columns 1 and 2;
        // Cr steps 0 → 255 between chroma rows 1 and 2.
        let width = 8, height = 8
        let chromaWidth = 4, chromaHeight = 4
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: 0x3432_3076, width: width, height: height, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .native(bits: 8), signal: signal(.bt709, range: .narrow, location: location), hasAlpha: false)
        let luma = try VideoSourcePlane(
            width: width, height: height, components: 1, uInt8: [UInt8](repeating: 128, count: width * height))
        var chromaBytes = [UInt8]()
        chromaBytes.reserveCapacity(chromaWidth * chromaHeight * 2)
        for cy in 0..<chromaHeight {
            for cx in 0..<chromaWidth {
                chromaBytes.append(cx < 2 ? 0 : 255) // Cb step between column 1 and 2
                chromaBytes.append(cy < 2 ? 0 : 255) // Cr step between row 1 and 2
            }
        }
        let chroma = try VideoSourcePlane(width: chromaWidth, height: chromaHeight, components: 2, uInt8: chromaBytes)
        let fetcher = try VideoSourceFetch(descriptor: descriptor, planes: [luma, chroma])

        // Expected horizontal weights along the Cb step (o.x = 0 co-sited at even columns; o.x = 0.5 centered).
        let expectedX: [Double] = switch location {
        case .left, .topLeft, .bottomLeft:
            [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0]
        case .center, .top, .bottom:
            [0.0, 0.0, 0.0, 0.25, 0.75, 1.0, 1.0, 1.0]
        }
        // Expected vertical weights along the Cr step (o.y = 0 top, o.y = 0.5 centered, o.y = 1 bottom).
        let expectedY: [Double] = switch location {
        case .topLeft, .top:
            [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0]
        case .left, .center:
            [0.0, 0.0, 0.0, 0.25, 0.75, 1.0, 1.0, 1.0]
        case .bottomLeft, .bottom:
            [0.0, 0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0]
        }

        let all = fetcher.fetch()
        #expect(all.count == width * height)
        for y in 0..<height {
            for x in 0..<width {
                let sample = all[y * width + x]
                let probed = try fetcher.fetch(x: x, y: y)
                #expect(sample == probed)
                // All weights are exact dyadic rationals {0, 0.25, 0.5, 0.75, 1}, so Double values are exact.
                #expect(sample == SIMD4(128.0 / 255.0, expectedX[x], expectedY[y], 1.0))
            }
        }
    }

    @Test(arguments: ChromaLocation.allCases)
    func siting422EdgesAndVerticalIsolation(location: ChromaLocation) throws {
        // 8×4 frame with 4×4 chroma. Cb steps 0 → 255 horizontally; Cr varies per row to verify no vertical bleed.
        let width = 8, height = 4
        let chromaWidth = 4, chromaHeight = 4
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: 0x3432_3276, width: width, height: height, layout: .biPlanarYCbCr, chroma: .yuv422,
            packing: .native(bits: 8), signal: signal(.bt709, range: .narrow, location: location), hasAlpha: false)
        let luma = try VideoSourcePlane(
            width: width, height: height, components: 1, uInt8: [UInt8](repeating: 64, count: width * height))
        let rowCr: [UInt8] = [0, 85, 170, 255]
        var chromaBytes = [UInt8]()
        for cy in 0..<chromaHeight {
            for cx in 0..<chromaWidth {
                chromaBytes.append(cx < 2 ? 0 : 255)
                chromaBytes.append(rowCr[cy])
            }
        }
        let chroma = try VideoSourcePlane(width: chromaWidth, height: chromaHeight, components: 2, uInt8: chromaBytes)
        let fetcher = try VideoSourceFetch(descriptor: descriptor, planes: [luma, chroma])

        let expectedX: [Double] = switch location {
        case .left, .topLeft, .bottomLeft:
            [0.0, 0.0, 0.0, 0.5, 1.0, 1.0, 1.0, 1.0]
        case .center, .top, .bottom:
            [0.0, 0.0, 0.0, 0.25, 0.75, 1.0, 1.0, 1.0]
        }

        for y in 0..<height {
            for x in 0..<width {
                let sample = try fetcher.fetch(x: x, y: y)
                #expect(sample == SIMD4(64.0 / 255.0, expectedX[x], Double(rowCr[y]) / 255.0, 1.0))
            }
        }
    }

    @Test(arguments: ChromaLocation.allCases.map(Optional.some) + [nil], [10, 12, 14, 16])
    func packed422MatchesBiPlanarBitForBit(location: ChromaLocation?, bits: Int) throws {
        for (width, height) in [(6, 4), (7, 5), (1, 1)] {
            let pairs = (width + 1) / 2
            let packedStride = pairs * 4 + 3
            let description = signal(location: location)
            let packed = try VideoSourceDescriptor(
                pixelFormat: 0x7632_3136, width: width, height: height, layout: .packedYCbCr422,
                chroma: .yuv422, packing: .native(bits: 16), signal: description, hasAlpha: false)
            let biPlanar = try VideoSourceDescriptor(
                pixelFormat: 0, width: width, height: height, layout: .biPlanarYCbCr, chroma: .yuv422,
                packing: bits == 10 || bits == 12 ? .msbPacked(bits: bits) : .native(bits: 16),
                signal: description, hasAlpha: false)

            let mask = UInt16.max << (16 - bits)
            let luma = (0..<width * height).map { (UInt16($0) &* 4027 &+ 2429) & mask }
            let chroma = (0..<pairs * height * 2).map { (UInt16($0) &* 12889 &+ 5917) & mask }
            var words = [UInt16](repeating: .max, count: packedStride * height)
            for y in 0..<height {
                for pair in 0..<pairs {
                    let p = y * packedStride + pair * 4
                    let c = (y * pairs + pair) * 2
                    let x = pair * 2
                    words[p] = chroma[c]
                    words[p + 1] = luma[y * width + x]
                    words[p + 2] = chroma[c + 1]
                    if x + 1 < width { words[p + 3] = luma[y * width + x + 1] }
                }
            }
            let packedFetch = try VideoSourceFetch(descriptor: packed, planes: [
                try VideoSourcePlane(width: pairs, height: height, components: 4, stride: packedStride, uInt16: words),
            ])
            let biPlanarFetch = try VideoSourceFetch(descriptor: biPlanar, planes: [
                try VideoSourcePlane(width: width, height: height, components: 1, uInt16: luma),
                try VideoSourcePlane(width: pairs, height: height, components: 2, uInt16: chroma),
            ])
            let packedSamples = packedFetch.fetch()
            let biPlanarSamples = biPlanarFetch.fetch()
            for (p, b) in zip(packedSamples, biPlanarSamples) {
                #expect((0..<4).allSatisfy { p[$0].bitPattern == b[$0].bitPattern })
            }
            #expect(try packedFetch.fetchRGB() == biPlanarFetch.fetchRGB())
        }
    }

    @Test func absentChromaLocationDefaultsToLeftAnd422IgnoresAdjacentRowNaN() throws {
        // Absent chromaLocation reads as .left per H.273.
        let unspecified = try VideoSourceDescriptor(
            pixelFormat: 0x3432_3076, width: 6, height: 4, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .native(bits: 8), signal: signal(.bt709, range: .narrow, location: nil), hasAlpha: false)
        let explicitLeft = try VideoSourceDescriptor(
            pixelFormat: 0x3432_3076, width: 6, height: 4, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .native(bits: 8), signal: signal(.bt709, range: .narrow, location: .left), hasAlpha: false)
        let luma = try VideoSourcePlane(width: 6, height: 4, components: 1, uInt8: Array(0..<24))
        let chroma = try VideoSourcePlane(
            width: 3, height: 2, components: 2, uInt8: [16, 240, 128, 128, 240, 16, 64, 192, 192, 64, 100, 200])
        let a = try VideoSourceFetch(descriptor: unspecified, planes: [luma, chroma]).fetch()
        let b = try VideoSourceFetch(descriptor: explicitLeft, planes: [luma, chroma]).fetch()
        #expect(a == b)

        // For 4:2:2 float planes, fy == 0 guarantees a non-finite value on row 1 cannot contaminate row 0.
        let f422 = try VideoSourceDescriptor(
            pixelFormat: 0, width: 4, height: 2, layout: .biPlanarYCbCr, chroma: .yuv422,
            packing: .normalizedFloat, signal: signal(.bt709, range: .full, location: .center), hasAlpha: false)
        let fluma = try VideoSourcePlane(width: 4, height: 2, components: 1, float32: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
        let fchroma = try VideoSourcePlane(
            width: 2, height: 2, components: 2,
            float32: [0.0, 0.25, 1.0, 0.75, .nan, .infinity, .nan, -.infinity])
        let ffetch = try VideoSourceFetch(descriptor: f422, planes: [fluma, fchroma])
        #expect(try ffetch.fetch(x: 1, y: 0) == SIMD4(Double(Float(0.2)), 0.25, 0.375, 1.0))
    }

    @Test(arguments: ChromaLocation.allCases)
    func chroma444ReadsDirectlyWithoutOffset(location: ChromaLocation) throws {
        let width = 3, height = 2
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: 0x3434_3476, width: width, height: height, layout: .biPlanarYCbCr, chroma: .yuv444,
            packing: .native(bits: 8), signal: signal(.bt709, range: .narrow, location: location), hasAlpha: false)
        let lumaValues: [UInt8] = [16, 80, 144, 180, 210, 235]
        let chromaValues: [UInt8] = [16, 240, 64, 192, 128, 128, 192, 64, 240, 16, 200, 50]
        let luma = try VideoSourcePlane(width: width, height: height, components: 1, uInt8: lumaValues)
        let chroma = try VideoSourcePlane(width: width, height: height, components: 2, uInt8: chromaValues)
        let samples = try VideoSourceFetch(descriptor: descriptor, planes: [luma, chroma]).fetch()
        for i in 0..<(width * height) {
            #expect(samples[i] == SIMD4(
                Double(lumaValues[i]) / 255.0,
                Double(chromaValues[2 * i]) / 255.0,
                Double(chromaValues[2 * i + 1]) / 255.0,
                1.0))
        }
    }

    // MARK: - Flat fields

    @Test func flatFieldsStayBitExactAcrossSizesLocationsAndDepths() throws {
        let sizes: [(Int, Int)] = [(1, 1), (3, 1), (1, 3), (5, 3), (7, 5), (8, 6)]
        for (width, height) in sizes {
            for chromaMode: VideoChromaSampling in [.yuv420, .yuv422] {
                let cw = (width + 1) / 2
                let ch = chromaMode == .yuv420 ? (height + 1) / 2 : height
                for location in ChromaLocation.allCases {
                    // 8-bit non-dyadic values (100/255, 128/255, 203/255) test that bilinear blend has 0 ULP drift.
                    let d8 = try VideoSourceDescriptor(
                        pixelFormat: 0, width: width, height: height, layout: .biPlanarYCbCr, chroma: chromaMode,
                        packing: .native(bits: 8), signal: signal(.bt709, range: .narrow, location: location), hasAlpha: false)
                    let y8 = try VideoSourcePlane(
                        width: width, height: height, components: 1, uInt8: [UInt8](repeating: 100, count: width * height))
                    let uv8 = try VideoSourcePlane(
                        width: cw, height: ch, components: 2,
                        uInt8: (0..<(cw * ch)).flatMap { _ in [UInt8(128), UInt8(203)] })
                    let expected8 = SIMD4(100.0 / 255.0, 128.0 / 255.0, 203.0 / 255.0, 1.0)
                    let out8 = try VideoSourceFetch(descriptor: d8, planes: [y8, uv8]).fetch()
                    #expect(out8.count == width * height)
                    #expect(out8.allSatisfy { $0 == expected8 })

                    // 10-bit MSB-packed in UInt16.
                    let d10 = try VideoSourceDescriptor(
                        pixelFormat: 0, width: width, height: height, layout: .biPlanarYCbCr, chroma: chromaMode,
                        packing: .msbPacked(bits: 10), signal: signal(.bt2020NonConstant, range: .narrow, location: location),
                        hasAlpha: false)
                    let yCode: UInt16 = 721 << 6
                    let cbCode: UInt16 = 333 << 6
                    let crCode: UInt16 = 817 << 6
                    let y10 = try VideoSourcePlane(
                        width: width, height: height, components: 1, uInt16: [UInt16](repeating: yCode, count: width * height))
                    let uv10 = try VideoSourcePlane(
                        width: cw, height: ch, components: 2,
                        uInt16: (0..<(cw * ch)).flatMap { _ in [cbCode, crCode] })
                    let expected10 = SIMD4(Double(yCode) / 65535.0, Double(cbCode) / 65535.0, Double(crCode) / 65535.0, 1.0)
                    let out10 = try VideoSourceFetch(descriptor: d10, planes: [y10, uv10]).fetch()
                    #expect(out10.allSatisfy { $0 == expected10 })

                    // Float16 full-range bi-planar (including negative and HDR values).
                    let dHalf = try VideoSourceDescriptor(
                        pixelFormat: 0, width: width, height: height, layout: .biPlanarYCbCr, chroma: chromaMode,
                        packing: .normalizedFloat, signal: signal(.bt709, range: .full, location: location), hasAlpha: false)
                    let yH: Float16 = 1.25, cbH: Float16 = -0.3125, crH: Float16 = 0.4375
                    let yHalf = try VideoSourcePlane(
                        width: width, height: height, components: 1, float16: [Float16](repeating: yH, count: width * height))
                    let uvHalf = try VideoSourcePlane(
                        width: cw, height: ch, components: 2,
                        float16: (0..<(cw * ch)).flatMap { _ in [cbH, crH] })
                    let expectedHalf = SIMD4(Double(yH), Double(cbH), Double(crH), 1.0)
                    let outHalf = try VideoSourceFetch(descriptor: dHalf, planes: [yHalf, uvHalf]).fetch()
                    #expect(outHalf.allSatisfy { $0 == expectedHalf })
                }
            }
        }
    }

    // MARK: - Plane normalization and stride padding

    @Test func everyPlaneTypeNormalizesExactlyAndRespectsStride() throws {
        // 8-bit UNORM with padded stride and sentinel bytes in padding.
        let d8 = try VideoSourceDescriptor(
            pixelFormat: 0x3434_3466, width: 3, height: 2, layout: .biPlanarYCbCr, chroma: .yuv444,
            packing: .native(bits: 8), signal: signal(.bt709, range: .full), hasAlpha: false)
        let y8 = try VideoSourcePlane(
            width: 3, height: 2, components: 1, stride: 5,
            uInt8: [0, 128, 255, 0xFF, 0xEE, 16, 200, 235]) // Exact minimum length: 5 * (2 - 1) + 3 = 8
        let uv8 = try VideoSourcePlane(
            width: 3, height: 2, components: 2, stride: 8,
            uInt8: [
                0, 255, 128, 64, 255, 0, 0xAA, 0xBB,
                16, 240, 100, 150, 255, 128, 0xCC, 0xDD, // Trailing padding after last row is also allowed
            ])
        let f8 = try VideoSourceFetch(descriptor: d8, planes: [y8, uv8])
        #expect(try f8.fetch(x: 0, y: 0) == SIMD4(0.0, 0.0, 1.0, 1.0))
        #expect(try f8.fetch(x: 1, y: 0) == SIMD4(128.0 / 255.0, 128.0 / 255.0, 64.0 / 255.0, 1.0))
        #expect(try f8.fetch(x: 2, y: 0) == SIMD4(1.0, 1.0, 0.0, 1.0))
        #expect(try f8.fetch(x: 2, y: 1) == SIMD4(235.0 / 255.0, 1.0, 128.0 / 255.0, 1.0))

        // 16-bit native UNORM.
        let d16 = try VideoSourceDescriptor(
            pixelFormat: 0, width: 3, height: 1, layout: .biPlanarYCbCr, chroma: .yuv444,
            packing: .native(bits: 16), signal: signal(.bt709, range: .full), hasAlpha: false)
        let y16 = try VideoSourcePlane(width: 3, height: 1, components: 1, uInt16: [0, 32768, 65535])
        let uv16 = try VideoSourcePlane(width: 3, height: 1, components: 2, uInt16: [0, 65535, 32768, 32768, 65535, 0])
        let f16 = try VideoSourceFetch(descriptor: d16, planes: [y16, uv16])
        #expect(try f16.fetch(x: 0, y: 0) == SIMD4(0.0, 0.0, 1.0, 1.0))
        #expect(try f16.fetch(x: 1, y: 0) == SIMD4(32768.0 / 65535.0, 32768.0 / 65535.0, 32768.0 / 65535.0, 1.0))
        #expect(try f16.fetch(x: 2, y: 0) == SIMD4(1.0, 1.0, 0.0, 1.0))

        // 10-bit MSB-packed: code 1023 stored as 1023 << 6 = 65472 reads 65472 / 65535 (no packing correction here).
        let d10 = try VideoSourceDescriptor(
            pixelFormat: 0x7866_3434, width: 2, height: 1, layout: .biPlanarYCbCr, chroma: .yuv444,
            packing: .msbPacked(bits: 10), signal: signal(.bt709, range: .full), hasAlpha: false)
        let y10 = try VideoSourcePlane(width: 2, height: 1, components: 1, uInt16: [0, 1023 << 6])
        let uv10 = try VideoSourcePlane(width: 2, height: 1, components: 2, uInt16: [512 << 6, 1023 << 6, 64 << 6, 960 << 6])
        let f10 = try VideoSourceFetch(descriptor: d10, planes: [y10, uv10])
        #expect(try f10.fetch(x: 0, y: 0) == SIMD4(0.0, 32768.0 / 65535.0, 65472.0 / 65535.0, 1.0))
        #expect(try f10.fetch(x: 1, y: 0) == SIMD4(65472.0 / 65535.0, 4096.0 / 65535.0, 61440.0 / 65535.0, 1.0))

        // 12-bit MSB-packed: code 4095 stored as 4095 << 4 = 65520 reads 65520 / 65535.
        let d12 = try VideoSourceDescriptor(
            pixelFormat: 0, width: 1, height: 1, layout: .biPlanarYCbCr, chroma: .yuv444,
            packing: .msbPacked(bits: 12), signal: signal(.bt2020NonConstant, range: .full), hasAlpha: false)
        let y12 = try VideoSourcePlane(width: 1, height: 1, components: 1, uInt16: [4095 << 4])
        let uv12 = try VideoSourcePlane(width: 1, height: 1, components: 2, uInt16: [2048 << 4, 4095 << 4])
        #expect(try VideoSourceFetch(descriptor: d12, planes: [y12, uv12]).fetch(x: 0, y: 0)
            == SIMD4(65520.0 / 65535.0, 32768.0 / 65535.0, 65520.0 / 65535.0, 1.0))

        // Float16 RGBA with negative and HDR values and NaN in stride padding.
        let dHalf = try VideoSourceDescriptor(
            pixelFormat: 0x5247_6841, width: 2, height: 2, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .normalizedFloat, signal: signal(.identity, range: .full), hasAlpha: true)
        let halfValues: [Float16] = [
            -0.25, 0.5, 4.5, 0.75, 0.0, 1.0, 2.0, 1.0, .nan, .nan,
            1.25, -0.5, 0.125, 0.0, 8.0, 0.25, -1.0, 0.5,
        ]
        let pHalf = try VideoSourcePlane(width: 2, height: 2, components: 4, stride: 10, float16: halfValues)
        let fHalf = try VideoSourceFetch(descriptor: dHalf, planes: [pHalf])
        #expect(try fHalf.fetch(x: 0, y: 0) == SIMD4(-0.25, 0.5, 4.5, 0.75))
        #expect(try fHalf.fetch(x: 1, y: 1) == SIMD4(8.0, 0.25, -1.0, 0.5))

        // Float32 RGBA.
        let dFloat = try VideoSourceDescriptor(
            pixelFormat: 0x5247_6641, width: 1, height: 1, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .normalizedFloat, signal: signal(.identity, range: .full), hasAlpha: true)
        let rF: Float = -0.125, gF: Float = 0.18, bF: Float = 12.75, aF: Float = 0.5
        let pFloat = try VideoSourcePlane(width: 1, height: 1, components: 4, float32: [rF, gF, bF, aF])
        #expect(try VideoSourceFetch(descriptor: dFloat, planes: [pFloat]).fetch(x: 0, y: 0)
            == SIMD4(Double(rF), Double(gF), Double(bF), Double(aF)))

        // ARGB2101010LEPacked ('l10r'): A[31:30], R[29:20], G[19:10], B[9:0], with padded stride.
        let dPacked = try VideoSourceDescriptor(
            pixelFormat: 0x6C31_3072, width: 4, height: 2, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .native(bits: 10), signal: signal(.identity, range: .full), hasAlpha: true)
        let mixedWord: UInt32 = (2 << 30) | (1000 << 20) | (500 << 10) | 250 // 0xBE87_D0FA
        #expect(mixedWord == 0xBE87_D0FA)
        let words: [UInt32] = [
            0x0000_0000, // A=0, R=0, G=0, B=0
            0xC000_0000, // CoreVideo BlackBlock: A=3, R=0, G=0, B=0
            0x3FF0_0000, // R=1023 only
            0x000F_FC00, // G=1023 only
            0xDEAD_BEEF, // Row 0 stride padding (never read)
            0x0000_03FF, // B=1023 only
            0xFFFF_FFFF, // A=3, R=1023, G=1023, B=1023
            mixedWord,   // A=2, R=1000, G=500, B=250
            (1 << 30) | (512 << 20) | (256 << 10) | 128,
        ]
        let pPacked = try VideoSourcePlane(width: 4, height: 2, stride: 5, argb2101010LEPacked: words)
        let fPacked = try VideoSourceFetch(descriptor: dPacked, planes: [pPacked])
        #expect(try fPacked.fetch(x: 0, y: 0) == SIMD4(0.0, 0.0, 0.0, 0.0))
        #expect(try fPacked.fetch(x: 1, y: 0) == SIMD4(0.0, 0.0, 0.0, 1.0))
        #expect(try fPacked.fetch(x: 2, y: 0) == SIMD4(1.0, 0.0, 0.0, 0.0))
        #expect(try fPacked.fetch(x: 3, y: 0) == SIMD4(0.0, 1.0, 0.0, 0.0))
        #expect(try fPacked.fetch(x: 0, y: 1) == SIMD4(0.0, 0.0, 1.0, 0.0))
        #expect(try fPacked.fetch(x: 1, y: 1) == SIMD4(1.0, 1.0, 1.0, 1.0))
        #expect(try fPacked.fetch(x: 2, y: 1) == SIMD4(1000.0 / 1023.0, 500.0 / 1023.0, 250.0 / 1023.0, 2.0 / 3.0))
        #expect(try fPacked.fetch(x: 3, y: 1) == SIMD4(512.0 / 1023.0, 256.0 / 1023.0, 128.0 / 1023.0, 1.0 / 3.0))
    }

    // MARK: - Alpha lanes

    @Test func alphaLanesFollowPrismFetchSourceContract() throws {
        // Interleaved AYCbCr (4444AYpCbCr16, 'y416'): stored [A, Y', Cb, Cr] → fetched (Y', Cb, Cr, A or 1).
        let ayPlane = try VideoSourcePlane(width: 2, height: 1, components: 4, uInt16: [
            16384, 4096, 32768, 49152,
            0, 60160, 16384, 32768,
        ])
        for hasAlpha in [true, false] {
            let desc = try VideoSourceDescriptor(
                pixelFormat: 0x7934_3136, width: 2, height: 1, layout: .interleavedAYCbCr, chroma: .yuv444,
                packing: .native(bits: 16), signal: signal(.bt709, range: .narrow), hasAlpha: hasAlpha)
            let samples = try VideoSourceFetch(descriptor: desc, planes: [ayPlane]).fetch()
            #expect(samples[0] == SIMD4(
                4096.0 / 65535.0, 32768.0 / 65535.0, 49152.0 / 65535.0, hasAlpha ? 16384.0 / 65535.0 : 1.0))
            #expect(samples[1] == SIMD4(
                60160.0 / 65535.0, 16384.0 / 65535.0, 32768.0 / 65535.0, hasAlpha ? 0.0 : 1.0))
        }

        // Interleaved RGBA (Float16 and ARGB2101010LEPacked): hasAlpha false forces lane 3 to 1.0.
        let halfPlane = try VideoSourcePlane(width: 1, height: 1, components: 4, float16: [0.25, 0.5, 0.75, 0.125])
        for hasAlpha in [true, false] {
            let desc = try VideoSourceDescriptor(
                pixelFormat: 0x5247_6841, width: 1, height: 1, layout: .interleavedRGBA, chroma: .yuv444,
                packing: .normalizedFloat, signal: signal(.identity, range: .full), hasAlpha: hasAlpha)
            #expect(try VideoSourceFetch(descriptor: desc, planes: [halfPlane]).fetch(x: 0, y: 0)
                == SIMD4(0.25, 0.5, 0.75, hasAlpha ? 0.125 : 1.0))
        }

        let packedPlane = try VideoSourcePlane(
            width: 1, height: 1, argb2101010LEPacked: [(1 << 30) | (300 << 20) | (600 << 10) | 900])
        for hasAlpha in [true, false] {
            let desc = try VideoSourceDescriptor(
                pixelFormat: 0x6C31_3072, width: 1, height: 1, layout: .interleavedRGBA, chroma: .yuv444,
                packing: .native(bits: 10), signal: signal(.identity, range: .full), hasAlpha: hasAlpha)
            #expect(try VideoSourceFetch(descriptor: desc, planes: [packedPlane]).fetch(x: 0, y: 0)
                == SIMD4(300.0 / 1023.0, 600.0 / 1023.0, 900.0 / 1023.0, hasAlpha ? 1.0 / 3.0 : 1.0))
        }
    }

    // MARK: - Validation and error cases

    @Test func malformedPlanesAndMismatchesThrowTypedErrors() throws {
        // Invalid plane dimensions and component counts.
        #expect(throws: VideoSourceFetchError.invalidPlaneDimensions(width: 0, height: 4, components: 1)) {
            try VideoSourcePlane(width: 0, height: 4, components: 1, uInt8: [])
        }
        #expect(throws: VideoSourceFetchError.invalidPlaneDimensions(width: 4, height: 0, components: 1)) {
            try VideoSourcePlane(width: 4, height: 0, components: 1, uInt8: [])
        }
        #expect(throws: VideoSourceFetchError.invalidPlaneDimensions(
            width: VideoSourceDescriptor.maximumDimension + 1, height: 1, components: 1))
        {
            try VideoSourcePlane(width: VideoSourceDescriptor.maximumDimension + 1, height: 1, components: 1, uInt8: [])
        }
        #expect(throws: VideoSourceFetchError.invalidPlaneDimensions(width: 2, height: 2, components: 0)) {
            try VideoSourcePlane(width: 2, height: 2, components: 0, uInt8: [0, 0, 0, 0])
        }
        #expect(throws: VideoSourceFetchError.invalidPlaneDimensions(width: 2, height: 2, components: 5)) {
            try VideoSourcePlane(width: 2, height: 2, components: 5, uInt8: [UInt8](repeating: 0, count: 20))
        }
        #expect(throws: VideoSourceFetchError.invalidComponentCount(expected: 4, actual: 3)) {
            try VideoSourcePlane(width: 2, height: 2, components: 3, storage: .argb2101010LEPacked([0, 0, 0, 0]))
        }

        // Stride too small (scalar and packed).
        #expect(throws: VideoSourceFetchError.strideTooSmall(stride: 3, minimum: 4)) {
            try VideoSourcePlane(width: 2, height: 2, components: 2, stride: 3, uInt8: [UInt8](repeating: 0, count: 16))
        }
        #expect(throws: VideoSourceFetchError.strideTooSmall(stride: -1, minimum: 2)) {
            try VideoSourcePlane(width: 2, height: 2, components: 1, stride: -1, uInt8: [UInt8](repeating: 0, count: 4))
        }
        #expect(throws: VideoSourceFetchError.strideTooSmall(stride: 3, minimum: 4)) {
            try VideoSourcePlane(width: 4, height: 2, stride: 3, argb2101010LEPacked: [UInt32](repeating: 0, count: 8))
        }

        // Short arrays and stride overflow.
        #expect(throws: VideoSourceFetchError.bufferTooShort(count: 7, required: 8)) {
            try VideoSourcePlane(width: 2, height: 2, components: 2, uInt8: [UInt8](repeating: 0, count: 7))
        }
        #expect(throws: VideoSourceFetchError.bufferTooShort(count: 13, required: 14)) {
            // stride 10 * (2 - 1) + 4 = 14
            try VideoSourcePlane(width: 2, height: 2, components: 2, stride: 10, uInt8: [UInt8](repeating: 0, count: 13))
        }
        #expect(throws: VideoSourceFetchError.bufferTooShort(count: 3, required: 4)) {
            try VideoSourcePlane(width: 2, height: 2, argb2101010LEPacked: [0, 0, 0])
        }
        #expect(throws: VideoSourceFetchError.bufferTooShort(count: 1, required: Int.max)) {
            try VideoSourcePlane(width: 1, height: 2, components: 1, stride: Int.max, uInt8: [0])
        }

        // Plane count mismatch.
        let yuv420 = try VideoSourceDescriptor(
            pixelFormat: 0x3432_3076, width: 5, height: 3, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .native(bits: 8), signal: signal(.bt709, range: .narrow), hasAlpha: false)
        let luma5x3 = try VideoSourcePlane(width: 5, height: 3, components: 1, uInt8: [UInt8](repeating: 0, count: 15))
        #expect(throws: VideoSourceFetchError.planeCountMismatch(expected: 2, actual: 1)) {
            try VideoSourceFetch(descriptor: yuv420, planes: [luma5x3])
        }
        let rgbaDesc = try VideoSourceDescriptor(
            pixelFormat: 0x5247_6841, width: 2, height: 2, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .normalizedFloat, signal: signal(.identity, range: .full), hasAlpha: true)
        let rgbaPlane = try VideoSourcePlane(width: 2, height: 2, components: 4, float16: [Float16](repeating: 0, count: 16))
        #expect(throws: VideoSourceFetchError.planeCountMismatch(expected: 1, actual: 2)) {
            try VideoSourceFetch(descriptor: rgbaDesc, planes: [rgbaPlane, rgbaPlane])
        }

        // Plane size/component mismatch (e.g., forgetting odd-size ceil for chroma 5×3 → 3×2).
        let badChromaSize = try VideoSourcePlane(width: 2, height: 1, components: 2, uInt8: [UInt8](repeating: 0, count: 4))
        #expect(throws: VideoSourceFetchError.planeDescriptorMismatch(
            plane: 1, expected: VideoPlaneDescriptor(width: 3, height: 2, components: 2),
            actual: VideoPlaneDescriptor(width: 2, height: 1, components: 2)))
        {
            try VideoSourceFetch(descriptor: yuv420, planes: [luma5x3, badChromaSize])
        }
        let badChromaComps = try VideoSourcePlane(width: 3, height: 2, components: 1, uInt8: [UInt8](repeating: 0, count: 6))
        #expect(throws: VideoSourceFetchError.planeDescriptorMismatch(
            plane: 1, expected: VideoPlaneDescriptor(width: 3, height: 2, components: 2),
            actual: VideoPlaneDescriptor(width: 3, height: 2, components: 1)))
        {
            try VideoSourceFetch(descriptor: yuv420, planes: [luma5x3, badChromaComps])
        }

        // Wrong element type for the layout and packing.
        let u16Chroma = try VideoSourcePlane(width: 3, height: 2, components: 2, uInt16: [UInt16](repeating: 0, count: 12))
        #expect(throws: VideoSourceFetchError.incompatibleElementType(
            plane: 1, layout: .biPlanarYCbCr, packing: .native(bits: 8), actual: .uInt16))
        {
            try VideoSourceFetch(descriptor: yuv420, planes: [luma5x3, u16Chroma])
        }

        let x420 = try VideoSourceDescriptor(
            pixelFormat: 0x7834_3230, width: 5, height: 3, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .msbPacked(bits: 10), signal: signal(.bt709, range: .narrow), hasAlpha: false)
        let u8Chroma = try VideoSourcePlane(width: 3, height: 2, components: 2, uInt8: [UInt8](repeating: 0, count: 12))
        #expect(throws: VideoSourceFetchError.incompatibleElementType(
            plane: 0, layout: .biPlanarYCbCr, packing: .msbPacked(bits: 10), actual: .uInt8))
        {
            try VideoSourceFetch(descriptor: x420, planes: [luma5x3, u8Chroma])
        }

        // ARGB2101010LEPacked is rejected on interleaved AYCbCr and on non-10-bit RGBA.
        let ay10Desc = try VideoSourceDescriptor(
            pixelFormat: 0, width: 2, height: 2, layout: .interleavedAYCbCr, chroma: .yuv444,
            packing: .native(bits: 10), signal: signal(.bt709, range: .narrow), hasAlpha: true)
        let packed2x2 = try VideoSourcePlane(width: 2, height: 2, argb2101010LEPacked: [0, 0, 0, 0])
        #expect(throws: VideoSourceFetchError.incompatibleElementType(
            plane: 0, layout: .interleavedAYCbCr, packing: .native(bits: 10), actual: .argb2101010LEPacked))
        {
            try VideoSourceFetch(descriptor: ay10Desc, planes: [packed2x2])
        }
        #expect(throws: VideoSourceFetchError.incompatibleElementType(
            plane: 0, layout: .interleavedRGBA, packing: .normalizedFloat, actual: .argb2101010LEPacked))
        {
            try VideoSourceFetch(descriptor: rgbaDesc, planes: [packed2x2])
        }

        // Native 12-bit has no matching plane storage (12-bit CoreVideo uses msbPacked(bits: 12) in UInt16).
        let native12 = try VideoSourceDescriptor(
            pixelFormat: 0, width: 2, height: 2, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .native(bits: 12), signal: signal(.identity, range: .full), hasAlpha: false)
        let u16RGBA = try VideoSourcePlane(width: 2, height: 2, components: 4, uInt16: [UInt16](repeating: 0, count: 16))
        #expect(throws: VideoSourceFetchError.incompatibleElementType(
            plane: 0, layout: .interleavedRGBA, packing: .native(bits: 12), actual: .uInt16))
        {
            try VideoSourceFetch(descriptor: native12, planes: [u16RGBA])
        }

        // Out-of-bounds single-texel probe coordinates.
        let valid = try VideoSourceFetch(descriptor: yuv420, planes: [luma5x3, u8Chroma])
        #expect(throws: VideoSourceFetchError.coordinateOutOfBounds(x: -1, y: 0, width: 5, height: 3)) {
            try valid.fetch(x: -1, y: 0)
        }
        #expect(throws: VideoSourceFetchError.coordinateOutOfBounds(x: 0, y: -1, width: 5, height: 3)) {
            try valid.fetch(x: 0, y: -1)
        }
        #expect(throws: VideoSourceFetchError.coordinateOutOfBounds(x: 5, y: 0, width: 5, height: 3)) {
            try valid.fetch(x: 5, y: 0)
        }
        #expect(throws: VideoSourceFetchError.coordinateOutOfBounds(x: 0, y: 3, width: 5, height: 3)) {
            try valid.fetch(x: 0, y: 3)
        }
        #expect(throws: VideoSourceFetchError.coordinateOutOfBounds(x: 5, y: 3, width: 5, height: 3)) {
            try valid.fetchRGB(x: 5, y: 3)
        }
    }

    // MARK: - Frozen fixtures

    @Test func frozenFixture420TenBitOddSize() throws {
        // 5×3 4:2:0 10-bit MSB-packed ('x420'), narrow range, .left siting (o = (0, 0.5), s = (2, 2)).
        // Hand-checked texels:
        //   (0, 0): u = 0, v = -0.25 (clamped to row 0) → Y=64, Cb=512, Cr=512 (all × 64 / 65535).
        //   (1, 0): u = 0.5, clamped row 0 → Cb = 0.5·(512 + 200) = 356, Cr = 0.5·(512 + 800) = 656.
        //   (0, 1): u = 0, v = 0.25 → Cb = 0.75·512 + 0.25·320 = 464, Cr = 0.75·512 + 0.25·640 = 544.
        //   (1, 1): u = 0.5, v = 0.25 → Cb = 0.75·356 + 0.25·460 = 382, Cr = 0.75·656 + 0.25·520 = 622.
        //   (4, 2): u = 2.0, v = 0.75 → Y = 1023, Cb = 0.25·700 + 0.75·960 = 895, Cr = 0.25·300 + 0.75·64 = 123.
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: 0x7834_3230, width: 5, height: 3, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .msbPacked(bits: 10), signal: signal(.bt709, range: .narrow, location: .left), hasAlpha: false)
        let lumaCodes: [UInt16] = [
            64, 200, 502, 721, 940,
            100, 300, 512, 700, 900,
            128, 384, 640, 800, 1023,
        ].map { $0 << 6 }
        let chromaCodes: [UInt16] = [
            512, 512, 200, 800, 700, 300,
            320, 640, 600, 400, 960, 64,
        ].map { $0 << 6 }
        let luma = try VideoSourcePlane(width: 5, height: 3, components: 1, uInt16: lumaCodes)
        let chroma = try VideoSourcePlane(width: 3, height: 2, components: 2, uInt16: chromaCodes)
        let fetcher = try VideoSourceFetch(descriptor: descriptor, planes: [luma, chroma], behavior: .v1)

        let expected: [SIMD4<Double>] = [
            SIMD4(0.062500953688868544, 0.50000762951094835, 0.50000762951094835, 1.0), // (0, 0)
            SIMD4(0.1953154802777142, 0.34766155489433126, 0.64063477531090252, 1.0),   // (1, 0)
            SIMD4(0.49024185549706262, 0.1953154802777142, 0.78126192111085679, 1.0),   // (2, 0)
            SIMD4(0.70411230640115974, 0.43945983062485694, 0.53711757076371403, 1.0),  // (3, 0)
            SIMD4(0.91798275730525669, 0.68360418097199971, 0.29297322041657131, 1.0),  // (4, 0)
            SIMD4(0.097657740138857099, 0.45313191424429694, 0.53125810635538262, 1.0), // (0, 1)
            SIMD4(0.29297322041657131, 0.37305256733043413, 0.60743114366369111, 1.0),  // (1, 1)
            SIMD4(0.50000762951094835, 0.29297322041657131, 0.68360418097199971, 1.0),  // (2, 1)
            SIMD4(0.68360418097199971, 0.52002746623941398, 0.45947966735332263, 1.0),  // (3, 1)
            SIMD4(0.87891966124971388, 0.74708171206225682, 0.23535515373464561, 1.0),  // (4, 1)
            SIMD4(0.12500190737773709, 0.35938048371099413, 0.59375906004425116, 1.0),  // (0, 2)
            SIMD4(0.37500572213321126, 0.4238345922026398, 0.5410238803692683, 1.0),    // (1, 2)
            SIMD4(0.62500953688868544, 0.48828870069428554, 0.48828870069428548, 1.0),  // (2, 2)
            SIMD4(0.78126192111085679, 0.68116273746852829, 0.30420386053253984, 1.0),  // (3, 2)
            SIMD4(0.99903868162050813, 0.87403677424277104, 0.12011902037079425, 1.0),  // (4, 2)
        ]

        // Frozen Double contract: exact bit-for-bit equality (0 code-value drift).
        let actual = fetcher.fetch()
        #expect(actual == expected)
        for y in 0..<3 {
            for x in 0..<5 {
                #expect(try fetcher.fetch(x: x, y: y) == expected[y * 5 + x])
            }
        }
    }

    @Test func frozenFixture422EightBit() throws {
        // 5×2 4:2:2 8-bit ('422v'), narrow range, .center siting (o = (0.5, 0), s = (2, 1)).
        // Hand-checked texels (all exact integers / 255):
        //   (0, 0): u = -0.25 (clamped col 0) → (16, 128, 128) / 255.
        //   (1, 0): u = 0.25 → Cb = 0.75·128 + 0.25·64 = 112, Cr = 0.75·128 + 0.25·192 = 144.
        //   (2, 0): u = 0.75 → Cb = 0.25·128 + 0.75·64 = 80,  Cr = 0.25·128 + 0.75·192 = 176.
        //   (4, 1): u = 1.75 → Y = 255, Cb = 0.25·176 + 0.75·240 = 224, Cr = 0.25·112 + 0.75·16 = 40.
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: 0x3432_3276, width: 5, height: 2, layout: .biPlanarYCbCr, chroma: .yuv422,
            packing: .native(bits: 8), signal: signal(.bt709, range: .narrow, location: .center), hasAlpha: false)
        let luma = try VideoSourcePlane(width: 5, height: 2, components: 1, uInt8: [
            16, 80, 128, 192, 235,
            32, 96, 160, 210, 255,
        ])
        let chroma = try VideoSourcePlane(width: 3, height: 2, components: 2, uInt8: [
            128, 128, 64, 192, 224, 48,
            96, 160, 176, 112, 240, 16,
        ])
        let fetcher = try VideoSourceFetch(descriptor: descriptor, planes: [luma, chroma], behavior: .v1)

        let expected: [SIMD4<Double>] = [
            SIMD4(0.062745098039215685, 0.50196078431372548, 0.50196078431372548, 1.0), // (0, 0)
            SIMD4(0.31372549019607843, 0.4392156862745098, 0.56470588235294117, 1.0),   // (1, 0)
            SIMD4(0.50196078431372548, 0.31372549019607843, 0.69019607843137254, 1.0),  // (2, 0)
            SIMD4(0.75294117647058822, 0.40784313725490196, 0.61176470588235299, 1.0),  // (3, 0)
            SIMD4(0.92156862745098034, 0.72156862745098038, 0.32941176470588235, 1.0),  // (4, 0)
            SIMD4(0.12549019607843137, 0.37647058823529411, 0.62745098039215685, 1.0),  // (0, 1)
            SIMD4(0.37647058823529411, 0.45490196078431372, 0.58039215686274503, 1.0),  // (1, 1)
            SIMD4(0.62745098039215685, 0.61176470588235299, 0.48627450980392156, 1.0),  // (2, 1)
            SIMD4(0.82352941176470584, 0.75294117647058822, 0.34509803921568627, 1.0),  // (3, 1)
            SIMD4(1.0, 0.8784313725490196, 0.15686274509803921, 1.0),                   // (4, 1)
        ]

        // Frozen Double contract: exact bit-for-bit equality (0 code-value drift).
        let actual = fetcher.fetch()
        #expect(actual == expected)
        for y in 0..<2 {
            for x in 0..<5 {
                #expect(try fetcher.fetch(x: x, y: y) == expected[y * 5 + x])
            }
        }
    }

    // MARK: - End-to-end reference (fetch + signalStages)

    @Test func endToEndFetchRGBMatchesYCbCrAndSignalStages() throws {
        let descriptor = try VideoSourceDescriptor(
            pixelFormat: 0x7834_3230, width: 5, height: 3, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .msbPacked(bits: 10), signal: signal(.bt709, range: .narrow, location: .left), hasAlpha: false)
        let lumaCodes: [UInt16] = [
            64, 200, 502, 721, 940,
            100, 300, 512, 700, 900,
            128, 384, 640, 800, 1023,
        ].map { $0 << 6 }
        let chromaCodes: [UInt16] = [
            512, 512, 200, 800, 700, 300,
            320, 640, 600, 400, 960, 64,
        ].map { $0 << 6 }
        let fetcher = try VideoSourceFetch(
            descriptor: descriptor,
            planes: [
                try VideoSourcePlane(width: 5, height: 3, components: 1, uInt16: lumaCodes),
                try VideoSourcePlane(width: 3, height: 2, components: 2, uInt16: chromaCodes),
            ])

        let fetched = fetcher.fetch()
        let decoded = try fetcher.fetchRGB()
        let plan = try TransformPlan(inputs: 3, stages: descriptor.signalStages())
        let range = try VideoRangeTransform(range: .narrow, packing: .msbPacked(bits: 10))
        let ycbcr = try YCbCr(matrix: .bt709)

        var maxCodeError = 0.0
        for y in 0..<3 {
            for x in 0..<5 {
                let idx = y * 5 + x
                let pixel = decoded[idx]
                #expect(pixel == (try fetcher.fetchRGB(x: x, y: y)))
                // Bit-for-bit identical to running fetch + signalStages through TransformPlan.referenceEvaluate.
                #expect(pixel == (try plan.referenceEvaluate(fetched[idx])))
                #expect(pixel.w == 1.0)
                // Compare with pure Double YCbCr.decode(VideoRangeTransform.decode(read)).
                // TransformStage.matrix stores Float coefficients; budget < 0.001 of a 10-bit narrow-range
                // code value (excursion 876, docs/video.md "Accuracy budgets" encoded-signal unit) covers Float matrix row rounding.
                let refRGB = ycbcr.decode(range.decode(SIMD3(fetched[idx].x, fetched[idx].y, fetched[idx].z)))
                let err = simd_reduce_max(simd_abs(SIMD3(pixel.x, pixel.y, pixel.z) - refRGB)) * 876.0
                maxCodeError = max(maxCodeError, err)
            }
        }
        #expect(maxCodeError < 0.001)

        // BT.2020 constant luminance end-to-end: range matrix + inverse constant luminance.
        let clDesc = try VideoSourceDescriptor(
            pixelFormat: 0x7834_3230, width: 2, height: 2, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .msbPacked(bits: 10), signal: signal(.bt2020Constant, range: .narrow, location: .topLeft),
            hasAlpha: false)
        let clFetcher = try VideoSourceFetch(
            descriptor: clDesc,
            planes: [
                try VideoSourcePlane(width: 2, height: 2, components: 1, uInt16: [64, 512, 721, 940].map { $0 << 6 }),
                try VideoSourcePlane(width: 1, height: 1, components: 2, uInt16: [420 << 6, 610 << 6]),
            ])
        let clFetched = clFetcher.fetch()
        let clDecoded = try clFetcher.fetchRGB()
        let clRef = BT2020ConstantLuminance()
        var maxCLError = 0.0
        for (raw, rgb) in zip(clFetched, clDecoded) {
            let ref = clRef.decode(range.decode(SIMD3(raw.x, raw.y, raw.z)))
            // Budget < 0.002 of a 10-bit narrow-range code (excursion 876) for Float range-matrix rounding
            // amplified through the BT.2020 constant-luminance inverse OETF near black.
            maxCLError = max(maxCLError, simd_reduce_max(simd_abs(SIMD3(rgb.x, rgb.y, rgb.z) - ref)) * 876.0)
        }
        #expect(maxCLError < 0.002)

        // Interleaved AYCbCr preserves alpha lane unchanged through signalStages.
        let ayDesc = try VideoSourceDescriptor(
            pixelFormat: 0x7934_3136, width: 1, height: 1, layout: .interleavedAYCbCr, chroma: .yuv444,
            packing: .native(bits: 16), signal: signal(.bt709, range: .narrow), hasAlpha: true)
        let ayFetcher = try VideoSourceFetch(
            descriptor: ayDesc,
            planes: [try VideoSourcePlane(width: 1, height: 1, components: 4, uInt16: [16384, 60160, 32768, 32768])])
        let ayRGB = try ayFetcher.fetchRGB(x: 0, y: 0)
        #expect(ayRGB.w == 16384.0 / 65535.0)
        // Narrow white (60160, 32768, 32768) decodes to (1, 1, 1); Float matrix rounding < 0.02 of a 16-bit narrow code (56064).
        #expect(simd_reduce_max(simd_abs(SIMD3(ayRGB.x, ayRGB.y, ayRGB.z) - SIMD3(repeating: 1.0))) * 56064.0 < 0.02)

        // Full-range RGB (ARGB2101010LEPacked and Float16): signalStages is empty, fetchRGB equals fetch bit-for-bit.
        let packedDesc = try VideoSourceDescriptor(
            pixelFormat: 0x6C31_3072, width: 1, height: 1, layout: .interleavedRGBA, chroma: .yuv444,
            packing: .native(bits: 10), signal: signal(.identity, range: .full), hasAlpha: true)
        let packedFetcher = try VideoSourceFetch(
            descriptor: packedDesc,
            planes: [try VideoSourcePlane(width: 1, height: 1, argb2101010LEPacked: [0xBE87_D0FA])])
        #expect(try packedFetcher.fetchRGB() == packedFetcher.fetch())
    }
}
