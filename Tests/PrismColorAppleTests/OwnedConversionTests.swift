@preconcurrency import ColorSync
import CoreGraphics
import Foundation
import PrismColorCore
import Testing

@testable import PrismColorApple

@Test func selectionAndNearestIntegerCodes() throws {
    let linear = try AppleProfile(
        ICCWriter.gray(GrayEncoding(transfer: .gamma(1)), description: "Linear", copyright: ""))
    let square = try AppleProfile(
        ICCWriter.gray(GrayEncoding(transfer: .gamma(2)), description: "Square", copyright: ""))
    for policy in [ICCPolicy.specification, .prismV1] {
        let options = ConversionOptions(policy: policy)
        let transform = try ColorConversion.make(from: square, to: linear, options: options)
        #expect(transform.route == .owned(policy))
        #expect(
            try ColorConversion.preflight(from: square.profile, to: linear.profile, options: options)
                == transform.route)
        let bytes = Array(UInt8.min...UInt8.max)
        let words = Array(UInt16.min...UInt16.max)
        #expect(
            try transform.convert8(bytes)
                == bytes.map { UInt8((Double($0) * Double($0) / 255).rounded()) })
        #expect(
            try transform.convert16(words)
                == words.map { UInt16((Double($0) * Double($0) / 65535).rounded()) })
        #expect(try transform.convert16([]).isEmpty)
    }
    #expect(try ColorConversion.make(from: square, to: linear).route == .colorSync)
}

/// Before macOS 27 ColorSync needs integer samples as `Float`. Both readings give the same color.
@Test(arguments: [CGColorSpace.sRGB, CGColorSpace.genericCMYK, CGColorSpace.genericGrayGamma2_2])
func integerSamplesConvertLikeFloatSamples(name: CFString) throws {
    let source = try AppleProfile.named(name), display = try AppleProfile.named(CGColorSpace.displayP3)
    let transform = try ColorConversion.transform(source, display, .relativeColorimetric)
    let n = source.channelCount, count = 1024
    let words = (0..<count * n).map { UInt16(truncatingIfNeeded: $0 &* 40503) }, bytes = words.map { UInt8($0 >> 8) }
    func run<T>(_ input: [T], _ depth: ColorSyncDataDepth, readsIntegers: Bool) throws -> [Float] {
        var output = [Float](repeating: -1, count: count * 3)
        try ColorConversion.run(transform, count, input, n, &output, 3, depth, readsIntegers: readsIntegers)
        return output
    }
    func expectEqual(_ a: [Float], _ b: [Float]) {
        let peak = zip(a, b).map { abs($0 - $1) }.max() ?? .infinity
        #expect(peak < 4e-5)  // Measured 2.2e-5, 1.4 codes at 16 bits, through the CMYK table.
    }
    let fromWords = try run(words.map { Float($0) / 65535 }, kColorSync32BitFloat, readsIntegers: true)
    let fromBytes = try run(bytes.map { Float($0) / 255 }, kColorSync32BitFloat, readsIntegers: true)
    expectEqual(try run(words, kColorSync16BitInteger, readsIntegers: false), fromWords)
    expectEqual(try run(bytes, kColorSync8BitInteger, readsIntegers: false), fromBytes)
    let conversion = try ColorConversion.make(from: source, to: display)
    expectEqual(try conversion.convert(words), fromWords)
    expectEqual(try conversion.convert(bytes), fromBytes)
}

@Test func deviceLinkRunsAsOnePlatformTransform() throws {
    let profile = try AppleProfile(
        ICCWriter.gray(GrayEncoding(transfer: .gamma(2)), description: "Test Gray", copyright: ""))
    let sequence: [[String: Any]] = [kColorSyncTransformDeviceToPCS, kColorSyncTransformPCSToDevice]
        .compactMap { direction in
            guard let direction else { return nil }
            return [
                kColorSyncProfile.takeUnretainedValue() as String: profile.syncProfile,
                kColorSyncTransformTag.takeUnretainedValue() as String: direction.takeUnretainedValue(),
                kColorSyncRenderingIntent.takeUnretainedValue() as String:
                    kColorSyncRenderingIntentRelative.takeUnretainedValue(),
            ]
        }
    let made = try #require(ColorSyncProfileCreateLink(sequence as CFArray, nil)?.takeRetainedValue())
    let bytes = try #require(ColorSyncProfileCopyData(made, nil)?.takeRetainedValue())
    let icc = try ICCProfile(bytes: bytes as Data)
    let link = try DeviceLinkConversion(icc)
    #expect(
        try ColorConversion.preflight(
            from: icc, to: profile.profile, options: .init(policy: .specification)) == link.route)
    let samples: [Float] = [0, 0.25, 0.5, 1]
    let output = try link.convert(samples)
    #expect(try link.convert8([0, 127, 255]) == [0, 127, 255])
    #expect(try link.convert16([0, 65535]) == [0, 65535])
    #expect(zip(output, samples).allSatisfy { abs($0 - $1) < 0.002 })
}

@Test func isoCompensationUsesPlatformLegsForLabEndpoint() throws {
    let lab = try AppleProfile.colorSyncNamed(kColorSyncGenericLabProfile.takeUnretainedValue())
    let gray = try AppleProfile(
        ICCWriter.gray(
            white: .d65, curve: .sampled([4096, 65535]),
            description: "Raised black", copyright: ""))
    let options = ConversionOptions(blackPoint: .iso18619, policy: .prismV1)
    let transform = try ColorConversion.make(from: lab, to: gray, options: options)
    guard case .colorSyncFallback = transform.route else {
        Issue.record("Expected ColorSync profile stages")
        return
    }
    #expect(
        try ColorConversion.preflight(from: lab.profile, to: gray.profile, options: options)
            == transform.route)
    #expect(transform.sourceBlack < 0.0001)
    let xyz = try AppleProfile.colorSyncNamed(kColorSyncGenericXYZProfile.takeUnretainedValue())
    let measured = try ColorConversion.make(from: gray, to: xyz).convert([Float(0)])
    #expect(abs(transform.destinationBlack - Double(measured[1])) < 1e-6)
    let endpoints = try transform.convert([Float(0), 0.5, 0.5, 1, 0.5, 0.5])
    #expect(endpoints.count == 2 && abs(endpoints[0]) < 0.002 && abs(endpoints[1] - 1) < 0.002)
}

@Test func platformISOSourceUsesPerceptualSeparation() throws {
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let xyz = try AppleProfile.colorSyncNamed(kColorSyncGenericXYZProfile.takeUnretainedValue())
    let lab = try AppleProfile.colorSyncNamed(kColorSyncGenericLabProfile.takeUnretainedValue())
    let inks = try ColorConversion.make(from: xyz, to: press, options: .init(intent: .perceptual))
        .convert([Float](repeating: 0, count: 3))
    let pcs = try ColorConversion.make(from: press, to: xyz).convert(inks)
    let iso = try ColorConversion.make(from: press, to: lab, options: .init(blackPoint: .iso18619))
    #expect(iso.sourceBlack > 0 && abs(iso.sourceBlack - Double(pcs[1])) < 1e-6)
}

@Test func callerBuffersCheckBoundsAndKeepSpareCapacity() throws {
    let gray = try AppleProfile(ICCWriter.gray(GrayEncoding(transfer: .gamma(1)), description: "Gray", copyright: ""))
    for policy: ICCPolicy? in [nil, .prismV1] {
        let transform = try ColorConversion.make(from: gray, to: gray, options: .init(policy: policy))
        let input: [UInt16] = [0, 128, 12019, 55321, 65535]
        let expected = try transform.convert(input)
        var output = [Float](repeating: -7, count: input.count + 1)
        try input.withUnsafeBytes { src in
            try output.withUnsafeMutableBytes { dst in
                let layout = transform.inputLayout(precision: .uInt16)
                try transform.convert(src, layout: layout, into: dst, precision: .float32)
                #expect(throws: ColorError.self) {
                    try transform.convert(src, layout: layout, into: .init(rebasing: dst.prefix(3)), precision: .float32)
                }
                #expect(throws: ColorError.self) {
                    try transform.convert(.init(rebasing: src.dropFirst()), layout: layout, into: dst, precision: .float32)
                }
                #expect(throws: ColorError.self) {
                    try transform.convert(UnsafeRawBufferPointer(dst), layout: layout, into: dst, precision: .uInt8)
                }
            }
        }
        #expect(Array(output.dropLast()) == expected)
        #expect(output.last == -7)
    }
}

@Test func concurrentOwnedTilesUseIndependentOutputStorage() async throws {
    let gray = try AppleProfile(ICCWriter.gray(GrayEncoding(transfer: .gamma(2)), description: "Gray", copyright: ""))
    let linear = try AppleProfile(ICCWriter.gray(GrayEncoding(transfer: .gamma(1)), description: "Linear", copyright: ""))
    let conversion = try ColorConversion.make(from: gray, to: linear, options: .init(policy: .prismV1))
    let tile = Array(UInt16.min...UInt16.max)
    let expected = try conversion.convert16(tile)
    try await withThrowingTaskGroup(of: Bool.self) { group in
        for _ in 0..<8 {
            group.addTask {
                var output = [UInt16](repeating: 0, count: tile.count)
                try tile.withUnsafeBytes { src in
                    try output.withUnsafeMutableBytes { dst in
                        try conversion.convert(src, layout: conversion.inputLayout(precision: .uInt16),
                                               into: dst, precision: .uInt16)
                    }
                }
                return output == expected
            }
        }
        for try await matches in group { #expect(matches) }
    }
}

@Test func paperWhiteIsAnExplicitSeparationOption() throws {
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let srgb = try AppleProfile.colorSyncNamed(kColorSyncSRGBProfile.takeUnretainedValue())
    for policy in [ICCPolicy.prismV1, nil] {
        let normal = try ColorConversion.make(from: srgb, to: press, options: .init(policy: policy))
        let noInk = try ColorConversion.make(from: srgb, to: press, options: .init(policy: policy, paperWhite: .zeroInk))
        let words: [UInt16] = [.max,.max,.max, .max-1,.max,.max]
        let profile = try normal.convert16(words)
        let cleared = try noInk.convert16(words)
        #expect(cleared.prefix(4).allSatisfy { $0 == 0 })
        #expect(cleared.suffix(4) == profile.suffix(4))
        #expect(try noInk.convert([Float](repeating: 1, count: 3)) == [0,0,0,0])
        #expect(try noInk.convert8([255,255,255]) == [0,0,0,0])
        if policy != nil {
            #expect(profile.prefix(4).contains { $0 > 0 })
            let residual = try normal.convert([Float](repeating: 1, count: 3))
            print("Generic CMYK white (% ink)", residual.map { $0 * 100 })
        }
    }
}
