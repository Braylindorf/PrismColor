@preconcurrency import ColorSync
import CoreGraphics
import Foundation
import PrismColorApple
import PrismColorCore
import Testing

@Test func labPackedAndScalarAgree() throws {
    let rgb = try AppleProfile.named(CGColorSpace.sRGB)
    let gray = try AppleProfile.named(CGColorSpace.genericGrayGamma2_2)
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    for profile in [rgb, gray, press] {
        for options in [ConversionOptions(), .init(policy: .specification),
                        .init(intent: .perceptual, blackPoint: .iso18619, policy: .prismV1)] {
            let read = try LabConversion(profile: profile, direction: .deviceToLab, options: options)
            let write = try LabConversion(profile: profile, direction: .labToDevice, options: options)
            let words = Array([UInt16(12345), 23456, 34567, 56789].prefix(profile.channelCount))
            var device = SIMD4<Double>.zero
            for i in words.indices { device[i] = Double(words[i]) / 65535 }
            let expected = try read.convert(device)
            for encoding in LabEncoding.allCases {
                let tuple = encoding.encode16(Lab(expected.x, expected.y, expected.z))
                let packed = try read.convert16(words, encoding: encoding)
                #expect(packed == [tuple.x, tuple.y, tuple.z])
                let lab = encoding.decode(tuple)
                let result = try write.convert(SIMD4(lab, 0))
                let reverse = try write.convert16(packed, encoding: encoding)
                for i in reverse.indices {
                    let code = UInt16((min(1, max(0, result[i])) * 65535).rounded())
                    #expect(abs(Int(reverse[i]) - Int(code)) <= 1)
                }

                let bytes = words.map { UInt8($0 >> 8) }
                for i in bytes.indices { device[i] = Double(bytes[i]) / 255 }
                let expected8 = try read.convert(device)
                let code8 = encoding.encode8(Lab(expected8.x, expected8.y, expected8.z))
                #expect(try read.convert8(bytes, encoding: encoding) == [code8.x, code8.y, code8.z])
                for i in words.indices { device[i] = Double(words[i]) / 65535 }
            }
            #expect(throws: ColorError.self) { try write.convert([Float(10), 20]) }
            #expect(try write.convert([] as [Float]) == [])
        }
    }
}

@Test func labExtendedAndPCSComposition() throws {
    let tone = try GrayEncoding(white: .d65, transfer: .gamma(1))
    let encoding = try RGBEncoding(red: .init(0.68, 0.32), green: .init(0.265, 0.69), blue: .init(0.15, 0.06), tone: tone)
    let rgb = try AppleProfile(ICCWriter.rgb(encoding, description: "Linear P3", copyright: ""))
    let relative = ConversionOptions(policy: .specification)
    let encode = try LabConversion(profile: rgb, direction: .deviceToLab, options: relative)
    let decode = try LabConversion(profile: rgb, direction: .labToDevice, options: relative)
    let input = SIMD4<Double>(-0.2, 1.5, 1.5, 0)
    let lab = try encode.convert(input)
    #expect(lab.x > 100)
    let output = try decode.convert(lab)
    #expect(abs(output.x - input.x) < 1e-12)
    #expect(abs(output.y - input.y) < 1e-12)
    #expect(abs(output.z - input.z) < 1e-12)
    #expect(try encode.convert([Float(input.x), Float(input.y), Float(input.z)])[0] > 100)

    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let dst = try AppleProfile.named(CGColorSpace.sRGB)
    for intent in RenderingIntent.allCases {
        for black in [BlackPointMode.off, .iso18619] {
            let options = ConversionOptions(intent: intent, blackPoint: black, policy: .specification)
            let read = try LabConversion(profile: press, direction: .deviceToLab, options: options)
            let write = try LabConversion(profile: dst, direction: .labToDevice, options: options)
            let linked = try ICCConversion(from: press.profile, to: dst.profile, intent: intent,
                                           compensateBlack: black == .iso18619)
            for device in [SIMD4<Double>(0.25, 0.4, 0.1, 0.6), .zero, .one] {
                let actual = try write.convert(read.convert(device))
                let expected = linked.convert(device)
                for i in 0..<3 { #expect(abs(actual[i] - expected[i]) < 1e-10) }
            }
        }
    }
}

@Test func typedColorErrorsAndDiscovery() throws {
    let rgb = try AppleProfile.named(CGColorSpace.sRGB)
    do {
        _ = try AppleProfile(rgb.profile, expecting: .gray)
        Issue.record("Expected model mismatch")
    } catch let error as ColorError {
        #expect(error.reason == .wrongColorModel(expected: .gray, found: .rgb))
        #expect(error.message == "Expected gray, found RGB .")
    }
    let transform = try ColorConversion.make(from: rgb, to: rgb)
    do {
        _ = try transform.convert([Float(0), 1])
        Issue.record("Expected incomplete sample")
    } catch let error as ColorError {
        #expect(error.reason == .invalidSamples)
        #expect(error.message == "Expected complete RGB samples.")
    }

    let canonical: (URL) -> String = { $0.resolvingSymlinksInPath().standardizedFileURL.path }
    let standard = InstalledProfile.all(discovery: .colorSyncOnly)
    let defaultPaths = Set(InstalledProfile.all().map { canonical($0.url) })
    #expect(!standard.isEmpty)
    #expect(standard.allSatisfy { defaultPaths.contains(canonical($0.url)) })
    #expect(standard.allSatisfy { canonical($0.url).contains("/ColorSync/Profiles/") })
}

@Test func preparedDisplayReferenceKeepsExtendedValues() throws {
    let source = try AppleProfile.named(CGColorSpace.sRGB)
    let destination = try AppleProfile.named(CGColorSpace.displayP3)
    let options = ConversionOptions(blackPoint: .iso18619, policy: .prismV1)
    let prepared = try ColorConversion.make(from: source, to: destination, options: options)
    let oracle = try ICCConversion(from: source.profile, to: destination.profile, intent: .relativeColorimetric,
                                   policy: .prismV1, compensateBlack: true)
    let sample = SIMD4<Double>(0.25, 0.5, 0.75, 0)
    #expect(try prepared.linearDisplayP3(sample) == oracle.linearRGB(sample))

    let wide = try AppleProfile.named(CGColorSpace.itur_2020)
    let outOfGamut = try ColorConversion.make(from: wide, to: destination, options: options)
    #expect(try outOfGamut.linearDisplayP3([1, 0, 0, 0]).x > 1)
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    let legacy = try ColorConversion.make(from: press, to: destination, options: .init(blackPoint: .colorSyncOption))
    let ink = SIMD4<Double>(0, 1, 1, 0)
    let encoded = try legacy.convert([Float(0), 1, 1, 0])
    let linear = try legacy.linearDisplayP3(ink)
    for c in 0..<3 { #expect(abs(linear[c] - TransferFunction.sRGB.decode(Double(encoded[c]))) < 0.0001) }
}
