import Foundation
import PrismColorCore
import Testing

@Suite struct HDR10PlusTests {
    private typealias Point = HDR10Plus.DistributionPoint

    // ST 2094-2:2023 Table B.4 is an MXF KLV example. Encode its equivalent fields
    // independently in CTA-861-H Table 167 order. Use the exact rational numerators.
    private static let exampleT35 = Data([
        0xb5, 0x00, 0x3c, 0x00, 0x01, 0x04, 0x01, 0x40, 0x00, 0x0f, 0xa1, 0x8a, 0xb8, 0x7a, 0x03, 0x27,
        0x41, 0x00, 0xf1, 0x64, 0x08, 0x00, 0x44, 0x28, 0x00, 0x00, 0x50, 0x03, 0xfc, 0xc8, 0x01, 0x51,
        0x90, 0x03, 0x22, 0x58, 0x0b, 0x5e, 0xd0, 0x25, 0x16, 0xf8, 0x49, 0x1f, 0x1a, 0x2e, 0xec, 0x00,
        0x4f, 0xfc, 0xcc, 0xe5, 0xea, 0xb4, 0x30, 0xfd, 0x1f, 0x78, 0xe8, 0x3b, 0xdf, 0x43, 0xd6, 0x00,
    ])

    private static func distribution(_ values: [UInt32]) -> [Point] {
        zip([1, 5, 10, 25, 50, 75, 90, 95, 99], values).map { Point(percentage: $0, value: $1) }
    }

    @Test func publishedSMPTEFieldValuesInT35Layout() throws {
        let expected = try HDR10Plus(targetedDisplayMaximumLuminanceCode: 500, windows: [
            .init(maxSCL: SIMD3(50_524, 31_235, 20_098), averageMaxRGB: 965,
                  distribution: Self.distribution([17, 0, 255, 84, 200, 727, 2_373, 4_679, 35_771]),
                  toneMapping: .init(knee: SIMD2(1_023, 819), anchors: [490, 720, 783, 839, 888, 928, 957, 976, 982])),
        ])
        let parsed = try HDR10Plus(t35Payload: Self.exampleT35)
        #expect(parsed == expected)
        #expect(parsed.targetedDisplayMaximumLuminance == 500)
        #expect(parsed.t35Payload() == Self.exampleT35)
        #expect(try HDR10Plus(t35Payload: expected.t35Payload()) == expected)
    }

    private static func ellipse(offset: UInt16 = 0, rotation: UInt8 = 180,
                                externalMajor: UInt16 = 30, externalMinor: UInt16 = 20) -> HDR10Plus.EllipticalWindow {
        .init(upperLeft: SIMD2(offset, 0), lowerRight: SIMD2(offset + 100, 100), center: SIMD2(offset + 50, 50),
              rotationDegrees: rotation, internalSemiMajor: 10, externalSemiMajor: externalMajor,
              externalSemiMinor: externalMinor, overlapProcess: .layering)
    }

    @Test func legacyMaximumStructureRoundTrips() throws {
        let grid = HDR10Plus.PeakLuminanceGrid(rows: 25, columns: 25, values: (0..<625).map { UInt8($0 % 16) })
        let points = (0..<15).map { Point(percentage: UInt8($0), value: UInt32($0 * 1_000)) }
        let tone = HDR10Plus.ToneMapping(knee: SIMD2(0, 4_095), anchors: (1...15).map { UInt16($0 * 64) })
        let windows: [HDR10Plus.Window] = [nil, Self.ellipse(), Self.ellipse(offset: 110)].map {
            .init(ellipse: $0, maxSCL: SIMD3(100_000, 65_536, 1), averageMaxRGB: 20_000, distribution: points,
                  toneMapping: tone, colorSaturationWeight: 63)
        }
        let model = try HDR10Plus(mode: .legacy, targetedDisplayMaximumLuminanceCode: 100_000_000,
                                  targetedDisplayActualPeakLuminance: grid, windows: windows,
                                  masteringDisplayActualPeakLuminance: grid)
        let bytes = model.t35Payload()
        let reparsed = try HDR10Plus(t35Payload: bytes)
        #expect(reparsed.targetedDisplayMaximumLuminance == 10_000)
        #expect(reparsed == model)
        #expect(reparsed.t35Payload() == bytes)
        try reparsed.validatePictureDimensions(width: 211, height: 101)
        #expect(throws: ColorError.self) { try reparsed.validatePictureDimensions(width: 210, height: 101) }
    }

    @Test func invalidModels() throws {
        let good = HDR10Plus.Window(maxSCL: .zero, averageMaxRGB: 0, distribution: [])
        let v1Points = Self.distribution([0, 0, 255, 0, 0, 0, 0, 0, 0])
        let v1 = HDR10Plus.Window(maxSCL: .zero, averageMaxRGB: 0, distribution: v1Points)
        let grid = HDR10Plus.PeakLuminanceGrid(rows: 2, columns: 2, values: [0, 5, 10, 15])
        for invalid in [
            HDR10Plus.PeakLuminanceGrid(rows: Int.max, columns: Int.max, values: []),
            .init(rows: 1, columns: 2, values: [0, 1]), .init(rows: 2, columns: 26, values: []),
            .init(rows: 2, columns: 2, values: [0, 1, 2]), .init(rows: 2, columns: 2, values: [0, 1, 2, 16]),
        ] {
            #expect(throws: ColorError.self) {
                try HDR10Plus(mode: .legacy, targetedDisplayMaximumLuminanceCode: 0,
                              targetedDisplayActualPeakLuminance: invalid, windows: [good])
            }
        }
        #expect(throws: ColorError.self) {
            try HDR10Plus(targetedDisplayMaximumLuminanceCode: 0, windows: [v1], masteringDisplayActualPeakLuminance: grid)
        }
        #expect(throws: ColorError.self) {
            try HDR10Plus(mode: .legacy, targetedDisplayMaximumLuminanceCode: 100_000_001, windows: [good])
        }
        #expect(throws: ColorError.self) {
            try HDR10Plus(targetedDisplayMaximumLuminanceCode: 10_001, windows: [v1])
        }
        for windows: [HDR10Plus.Window] in [[], [v1, v1], [good, good, good, good]] {
            #expect(throws: ColorError.self) { try HDR10Plus(targetedDisplayMaximumLuminanceCode: 0, windows: windows) }
        }
        let badWindows: [HDR10Plus.Window] = [
            .init(maxSCL: SIMD3(0, 100_001, 0), averageMaxRGB: 0, distribution: []),
            .init(maxSCL: .zero, averageMaxRGB: 100_001, distribution: []),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [], fractionBrightPixels: 1),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [], colorSaturationWeight: 64),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [.init(percentage: 100, value: 0)]),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [.init(percentage: 25, value: 100_001)]),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [.init(percentage: 2, value: 0), .init(percentage: 1, value: 0)]),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [.init(percentage: 1, value: 5), .init(percentage: 2, value: 4)]),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: Array(repeating: .init(percentage: 1, value: 0), count: 16)),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [], toneMapping: .init(knee: SIMD2(0, 4_096), anchors: [])),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [], toneMapping: .init(knee: .zero, anchors: [1_024])),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [], toneMapping: .init(knee: .zero, anchors: [1_023, 0, 0])),
            .init(maxSCL: .zero, averageMaxRGB: 0, distribution: [], toneMapping: .init(knee: .zero, anchors: Array(repeating: 0, count: 16))),
        ]
        for window in badWindows {
            #expect(throws: ColorError.self) {
                try HDR10Plus(mode: .legacy, targetedDisplayMaximumLuminanceCode: 0, windows: [window])
            }
        }
        for ellipse in [Self.ellipse(rotation: 181), Self.ellipse(externalMajor: 9), Self.ellipse(externalMinor: 0)] {
            let window = HDR10Plus.Window(ellipse: ellipse, maxSCL: .zero, averageMaxRGB: 0, distribution: [])
            #expect(throws: ColorError.self) {
                try HDR10Plus(mode: .legacy, targetedDisplayMaximumLuminanceCode: 0, windows: [good, window])
            }
        }
        let decreasingAnchors = HDR10Plus.ToneMapping(knee: .zero, anchors: [1_023, 0])
        let monotone = HDR10Plus.Window(maxSCL: .zero, averageMaxRGB: 0, distribution: [], toneMapping: decreasingAnchors)
        _ = try HDR10Plus(mode: .legacy, targetedDisplayMaximumLuminanceCode: 0, windows: [monotone])
    }

    @Test func malformedWireData() throws {
        let good = Self.exampleT35
        for byteCount in 0..<good.count {
            #expect(throws: ColorError.self) { try HDR10Plus(t35Payload: good.prefix(byteCount)) }
        }
        // Absolute bit offsets from CTA-861-H Table 167 for this one-window fixture.
        let mutations: [(offset: Int, width: Int, value: Int)] = [
            (0, 8, 0), (8, 16, 1), (24, 16, 0), (40, 8, 5), (48, 8, 2),
            (56, 2, 0), (56, 2, 3), (58, 27, 10_001), (85, 1, 1),
            (86, 17, 100_001), (137, 17, 100_001), (154, 4, 8),
            (158, 7, 100), (165, 17, 100_001), (189, 17, 1), (213, 17, 254),
            (374, 10, 1), (384, 1, 1), (410, 4, 10), (504, 1, 1), (511, 1, 1),
        ]
        for field in mutations {
            let bytes = Self.replacingBits(in: good, at: field.offset, width: field.width, value: field.value)
            // The reserved 5% and 10% slots (offsets 189 and 213) reject wrong markers only when strict.
            let strict = field.offset == 189 || field.offset == 213
            #expect(throws: ColorError.self, "bit offset \(field.offset)") {
                try HDR10Plus(t35Payload: bytes, allowNonstandardDistributionMarkers: !strict)
            }
        }
        #expect(throws: ColorError.self) { try HDR10Plus(t35Payload: good + Data([0])) }
        #expect(throws: ColorError.self) { try HDR10Plus(t35Payload: Data(repeating: 0, count: 1_000)) }
        // Mode 0 target grid dimensions follow its flag immediately.
        for dimensions in [0x00, 0xff] as [UInt8] {
            let malformed = Data([0xb5, 0x00, 0x3c, 0x00, 0x01, 0x04, 0x00, 0x40, 0, 0, 4, dimensions, 0])
            #expect(throws: ColorError.self) { try HDR10Plus(t35Payload: malformed) }
        }
    }

    @Test func producerMarkersImportByDefaultAndRoundTrip() throws {
        let alteredFive = Self.replacingBits(in: Self.exampleT35, at: 189, width: 17, value: 1_234)
        let payload = Self.replacingBits(in: alteredFive, at: 213, width: 17, value: 56)
        #expect(throws: ColorError.self) { try HDR10Plus(t35Payload: payload, allowNonstandardDistributionMarkers: false) }
        let imported = try HDR10Plus(t35Payload: payload)
        #expect(imported.windows[0].distribution[1] == Point(percentage: 5, value: 1_234))
        #expect(imported.windows[0].distribution[2] == Point(percentage: 10, value: 56))
        #expect(imported.t35Payload() == payload)
        let outOfRange = Self.replacingBits(in: payload, at: 189, width: 17, value: 100_001)
        #expect(throws: ColorError.self) {
            try HDR10Plus(t35Payload: outOfRange)
        }
    }

    private static func replacingBits(in payload: Data, at start: Int, width: Int, value: Int) -> Data {
        var bytes = payload
        for bit in 0..<width {
            let offset = start + bit
            let mask = UInt8(1 << (7 - offset % 8))
            let newBit = (value >> (width - 1 - bit)) & 1
            bytes[offset / 8] = (bytes[offset / 8] & ~mask) | (newBit == 1 ? mask : 0)
        }
        return bytes
    }

    @Test func generatedFrameUsesMaxRGBAndRoundsAtWirePrecision() throws {
        let pixels: [SIMD3<Double>] = [
            SIMD3(10.25, 0, 0), SIMD3(20.25, 15, 0), SIMD3(0, 30.25, 25), SIMD3(40.25, 0, 35),
        ]
        let metadata = try HDR10PlusGeneration.frame(pixels, width: 2, height: 2, targetedDisplayMaximumLuminance: 600)
        let window = try #require(metadata.windows.first)
        #expect(window.maxSCL == SIMD3(403, 303, 350))
        #expect(window.averageMaxRGB == 253)
        #expect(window.distribution == Self.distribution([103, 0, 255, 103, 203, 303, 403, 403, 403]))
        #expect(window.fractionBrightPixels == 0)
        #expect(window.toneMapping == nil)
        #expect(window.colorSaturationWeight == nil)
        #expect(metadata.targetedDisplayActualPeakLuminance == nil)
        #expect(metadata.masteringDisplayActualPeakLuminance == nil)
    }

    @Test func generatedCFDMatchesSMPTEAnnexC() throws {
        let pixels = (0..<10).map { SIMD3<Double>(repeating: Double(2_000 + $0 * 500)) }
        let result = try HDR10PlusGeneration.frame(pixels, width: 5, height: 2, targetedDisplayMaximumLuminance: 500)
        #expect(result.windows[0].distribution == Self.distribution(
            [20_000, 0, 255, 30_000, 40_000, 55_000, 60_000, 65_000, 65_000]))
        let highTail = Array(repeating: SIMD3<Double>.zero, count: 9_900) +
            Array(repeating: SIMD3<Double>(100, 0, 0), count: 98) +
            [SIMD3<Double>(200, 0, 0), SIMD3<Double>(300, 0, 0)]
        let tail = try HDR10PlusGeneration.frame(highTail, width: 100, height: 100, targetedDisplayMaximumLuminance: 500)
        #expect(tail.windows[0].distribution.last == .init(percentage: 99, value: 1_000))
    }

    @Test func generatedFrameValidatesInputsBeforeAnalysis() throws {
        let equivalent = [SIMD3<Double>(0, 0, 10_000)]
        let expected = try HDR10PlusGeneration.frame(equivalent, width: 1, height: 1, targetedDisplayMaximumLuminance: 0)
        let linear = try HDR10PlusGeneration.frame([SIMD3<Double>(-.infinity, .nan, 20_000)],
                                                   width: 1, height: 1, targetedDisplayMaximumLuminance: 0)
        let pq = try HDR10PlusGeneration.frame([SIMD3<Double>(-0.5, 0, 1.25)], width: 1, height: 1,
                                               input: .pq, targetedDisplayMaximumLuminance: 0)
        #expect(linear == expected)
        #expect(pq == expected)
        #expect(throws: ColorError.self) {
            try HDR10PlusGeneration.frame(equivalent, width: Int.max, height: 2, targetedDisplayMaximumLuminance: 0)
        }
        #expect(throws: ColorError.self) {
            try HDR10PlusGeneration.frame(equivalent, width: -1, height: -1, targetedDisplayMaximumLuminance: 0)
        }
        #expect(throws: ColorError.self) {
            try HDR10PlusGeneration.frame(equivalent, width: 1, height: 1, targetedDisplayMaximumLuminance: 10_001)
        }
    }
}
