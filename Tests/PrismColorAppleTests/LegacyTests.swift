@preconcurrency import ColorSync
import CoreGraphics
import Foundation
import ICCFixtures
import PrismColorApple
import PrismColorCore
import XCTest

/// Independent oracle using the two applications' ColorSync calls.
final class LegacyTests: XCTestCase {
    private func linked(_ a: AppleProfile, _ b: AppleProfile, bpc: Bool) throws -> ColorSyncTransform {
        let src = try XCTUnwrap(ColorSyncProfileCreate(a.profile.bytes as CFData, nil)?.takeRetainedValue())
        let dst = try XCTUnwrap(ColorSyncProfileCreate(b.profile.bytes as CFData, nil)?.takeRetainedValue())
        let seq = [(src, kColorSyncTransformDeviceToPCS), (dst, kColorSyncTransformPCSToDevice)].map {
            [
                kColorSyncProfile.takeUnretainedValue() as String: $0.0,
                kColorSyncTransformTag.takeUnretainedValue() as String: $0.1!.takeUnretainedValue(),
                kColorSyncRenderingIntent.takeUnretainedValue() as String:
                    kColorSyncRenderingIntentRelative.takeUnretainedValue(),
                kColorSyncBlackPointCompensation.takeUnretainedValue() as String: bpc,
            ] as [String: Any]
        }
        return try XCTUnwrap(ColorSyncTransformCreate(seq as CFArray, nil)?.takeRetainedValue())
    }

    private func run<T>(
        _ t: ColorSyncTransform, _ input: [T], _ channels: Int, _ outputs: Int,
        depth: ColorSyncDataDepth = kColorSync32BitFloat, height: Int = 1
    ) throws -> [Float] {
        // Before macOS 27 ColorSync misreads integer samples when it writes Float.
        if #unavailable(macOS 27) {
            if let codes = input as? [UInt8] { return try run(t, codes.map { Float($0) / 255 }, channels, outputs, height: height) }
            if let codes = input as? [UInt16] { return try run(t, codes.map { Float($0) / 65535 }, channels, outputs, height: height) }
        }
        let count = input.count / channels
        var out = [Float](repeating: 0, count: count * outputs)
        let ok = out.withUnsafeMutableBytes { dst in
            input.withUnsafeBytes { src in
                ColorSyncTransformConvert(
                    t, count / height, height, dst.baseAddress!, kColorSync32BitFloat, 0, dst.count / height,
                    src.baseAddress!, depth, 0, src.count / height, nil)
            }
        }
        XCTAssertTrue(ok)
        return out
    }

    private func neutral(_ input: [Float], _ src: AppleProfile, _ dst: AppleProfile) throws -> [Float] {
        let xyz = try AppleProfile.colorSyncNamed(kColorSyncGenericXYZProfile.takeUnretainedValue())
        func black(_ device: AppleProfile) throws -> Float {
            let zero: [Float] = [0, 0, 0]
            let codes = try run(linked(xyz, device, bpc: false), zero, 3, device.channelCount).map {
                min(max($0, 0), 1)
            }
            let measured = try run(linked(device, xyz, bpc: false), codes, device.channelCount, 3)
            return min(max(measured[1], 0), 0.5)
        }
        let s = try black(src)
        let d = try black(dst)
        guard abs(s - d) > 1e-5 else {
            return try run(linked(src, dst, bpc: false), input, src.channelCount, dst.channelCount)
        }
        let white: [Float] = [0.9642, 1, 0.8249]
        let scale = (1 - d) / (1 - s)
        let offset = (d - s) / (1 - s)
        var pcs = try run(linked(src, xyz, bpc: false), input, src.channelCount, 3)
        for i in pcs.indices { pcs[i] = pcs[i] * scale + white[i % 3] * offset }
        return try run(linked(xyz, dst, bpc: false), pcs, 3, dst.channelCount)
    }

    private func compare(_ press: AppleProfile) throws {
        let rgb = try AppleProfile.named(CGColorSpace.sRGB)
        for (src, dst) in [(rgb, press), (press, rgb)] {
            let n = src.channelCount
            var input = [Float]()
            for gray: Float in [0, 0.25, 0.5, 0.75, 1] { input += Array(repeating: gray, count: n) }
            for mask in 0..<(1 << n) { input += (0..<n).map { Float((mask >> $0) & 1) } }
            for mode: BlackPointMode in [.colorSyncOption, .neutralXYZScale] {
                let conversion = try ColorConversion.make(from: src, to: dst, options: .init(blackPoint: mode))
                let expected =
                    mode == .colorSyncOption
                    ? try run(linked(src, dst, bpc: true), input, n, dst.channelCount) : try neutral(input, src, dst)
                XCTAssertEqual(try conversion.convert(input).map(\.bitPattern), expected.map(\.bitPattern))
            }
        }
    }
    func testGeneric() throws {
        let press = try AppleProfile.named(CGColorSpace.genericCMYK)
        try compare(press)
        let rgb = try AppleProfile.named(CGColorSpace.sRGB)
        let white: [Float] = [1, 1, 1]
        XCTAssertEqual(try ColorConversion.make(from: rgb, to: press).convert(white), [0, 0, 0, 0])
        let legacy = try ColorConversion.make(from: rgb, to: press, options: .init(blackPoint: .colorSyncOption))
        print("Generic CMYK legacy paper", try legacy.convert(white))
        let conversion = try ColorConversion.make(from: press, to: rgb, options: .init(blackPoint: .colorSyncOption))
        let u16 = (0..<256 * 256 * 4).map { UInt16(truncatingIfNeeded: $0 * 971) }
        let u8 = u16.map { UInt8($0 >> 8) }
        let ref = try linked(press, rgb, bpc: true)
        XCTAssertTrue(
            try conversion.convert(u8).map(\.bitPattern)
                == run(ref, u8, 4, 3, depth: kColorSync8BitInteger, height: 256).map(\.bitPattern))
        XCTAssertTrue(
            try conversion.convert(u16).map(\.bitPattern)
                == run(ref, u16, 4, 3, depth: kColorSync16BitInteger, height: 256).map(\.bitPattern))
    }
    func testGeneratedPress() throws {
        for wide in [false, true] {
            let profile = try AppleProfile(PressFixture.profile(wide: wide))
            try compare(profile)
            let p3 = try AppleProfile.named(CGColorSpace.displayP3)
            let display = try ColorConversion.make(from: profile, to: p3, options: .init(blackPoint: .colorSyncOption))
            if case .unsupported(let reason) = display.inspectPlan(linearDisplayP3: true) {
                XCTFail("Unsupported linked press plan: " + reason)
            }
        }
    }

    func testGenerated() throws {
        let tone = try GrayEncoding(transfer: .sRGB)
        let srgb = try RGBEncoding(
            red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06), tone: tone)
        let p3 = try RGBEncoding(red: .init(0.68, 0.32), green: .init(0.265, 0.69), blue: .init(0.15, 0.06), tone: tone)
        let gray = try ICCWriter.gray(tone, description: "Prism gray", copyright: "Prism")
        XCTAssertEqual(try AppleProfile(gray).channelCount, 1)
        func profile(_ encoding: RGBEncoding) throws -> AppleProfile {
            try AppleProfile(ICCWriter.rgb(encoding, description: "Prism test", copyright: "Prism"))
        }
        let conversion = try ColorConversion.make(from: profile(srgb), to: profile(p3))
        let analytic = try EncodingConversion(from: srgb, to: p3)
        var worst = 0.0
        for r in 0...8 {
            for g in 0...8 {
                for b in 0...8 {
                    let input = SIMD3<Double>(Double(r), Double(g), Double(b)) / 8
                    let expected = analytic.convert(input)
                    let found = try conversion.convert([Float(input.x), Float(input.y), Float(input.z)])
                    for i in 0..<3 { worst = max(worst, abs(Double(found[i]) - expected[i])) }
                }
            }
        }
        print("Generated ColorSync vs analytic maximum encoded channel", worst)
        XCTAssertLessThan(worst, 0.0005)
    }
}

extension LegacyTests {
    func testLayoutAndSharedTransform() async throws {
        let rgb = try AppleProfile.named(CGColorSpace.sRGB)
        let p3 = try AppleProfile.named(CGColorSpace.displayP3)
        let conversion = try ColorConversion.make(from: rgb, to: p3)
        let input: [UInt16] = [0, 65535, 4400]
        let expected = try conversion.convert(input).map(\.bitPattern)
        let layout = conversion.inputLayout(precision: .uInt16)
        try await withThrowingTaskGroup(of: [UInt32].self) { group in
            for _ in 0..<16 {
                group.addTask {
                    let hit = try ColorConversion.make(from: rgb, to: p3)
                    XCTAssertTrue(hit === conversion)
                    return try input.withUnsafeBytes { try hit.convert($0, layout: layout) }.map(\.bitPattern)
                }
            }
            for try await bits in group { XCTAssertEqual(bits, expected) }
        }
        XCTAssertThrowsError(
            try input.withUnsafeBytes { try conversion.convert($0, layout: .init(channels: 4, precision: .uInt16)) })
    }
}
