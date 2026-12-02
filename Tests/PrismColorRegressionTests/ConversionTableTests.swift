@preconcurrency import ColorSync
import Foundation
import ICCFixtures
import PrismColorApple
import PrismColorCatalog
import PrismColorCore
import Testing
import simd

/// The profiles the tables cover: macOS system profiles, catalog recreations and generated presses.
enum RegressionProfile: String, CaseIterable, Sendable {
    case sRGB, adobeRGB, displayP3, bt709, bt2020, genericRGB, proPhoto, gamma18RGB
    case genericGray, grayGamma22, dotGain20
    case genericCMYK, press8, press16, pressV4

    private static let cache = Dictionary(uniqueKeysWithValues: allCases.map { p in (p, Result { try p.make() }) })
    func load() throws -> AppleProfile { try Self.cache[self]!.get() }

    private var systemName: CFString? {
        let name: Unmanaged<CFString>? = switch self {
        case .sRGB: kColorSyncSRGBProfile
        case .adobeRGB: kColorSyncAdobeRGB1998Profile
        case .displayP3: kColorSyncDisplayP3Profile
        case .bt709: kColorSyncITUR709Profile
        case .bt2020: kColorSyncITUR2020Profile
        case .genericRGB: kColorSyncGenericRGBProfile
        case .genericGray: kColorSyncGenericGrayProfile
        case .grayGamma22: kColorSyncGenericGrayGamma22Profile
        case .genericCMYK: kColorSyncGenericCMYKProfile
        default: nil
        }
        return name?.takeUnretainedValue()
    }

    private func make() throws -> AppleProfile {
        if let systemName { return try AppleProfile.colorSyncNamed(systemName) }
        func catalog(_ id: String) throws -> AppleProfile {
            try AppleProfile(#require(ProfileCatalog.entry(id: id)).generatedProfile())
        }
        return switch self {
        case .proPhoto: try catalog("rgb.prophoto")
        case .gamma18RGB: try catalog("rgb.apple")
        case .dotGain20: try catalog("gray.gain-20")
        case .press8: try AppleProfile(PressFixture.profile(wide: false))
        case .press16: try AppleProfile(PressFixture.profile(wide: true))
        default: try AppleProfile(MultiFunctionFixture.press(grid: 9))
        }
    }

    /// macOS can revise a system profile. Its recorded digest keeps the tables from judging different input.
    var recordedDigest: String { get throws { systemName == nil ? "generated" : try load().profile.digest } }
}

struct ConversionCase: CustomTestStringConvertible, Sendable {
    let source, destination: RegressionProfile
    let intent: RenderingIntent
    let compensate: Bool
    let bits: Int

    var options: ConversionOptions {
        .init(intent: intent, blackPoint: compensate ? .iso18619 : .off, policy: .prismV1)
    }
    var testDescription: String {
        "\(source.rawValue).\(destination.rawValue).\(intent)\(compensate ? "-bpc" : "").\(bits)"
    }

    static let all: [Self] = {
        var result = [Self]()
        func add(_ a: RegressionProfile, _ b: RegressionProfile) {
            for (intent, compensate) in [(RenderingIntent.relativeColorimetric, false), (.relativeColorimetric, true),
                                         (.perceptual, true), (.absoluteColorimetric, false)] {
                result.append(.init(source: a, destination: b, intent: intent, compensate: compensate, bits: 16))
            }
            result.append(.init(source: a, destination: b, intent: .relativeColorimetric, compensate: true, bits: 8))
        }
        for profile in RegressionProfile.allCases where profile != .sRGB {
            add(.sRGB, profile)
            add(profile, .sRGB)
        }
        add(.press8, .press16)
        add(.press16, .genericCMYK)
        add(.proPhoto, .press16)
        add(.adobeRGB, .genericCMYK)
        return result
    }()
}

/// Grid, neutral ramp and near-endpoint codes. `count` random codes follow for the batch comparison.
private func patches(channels: Int, bits: Int, random count: Int = 0) -> [UInt16] {
    let top = (1 << bits) - 1
    func code(_ fraction: Double) -> UInt16 { UInt16((fraction * Double(top)).rounded()) }
    var result = [UInt16]()
    let side = [1: 33, 3: 4, 4: 3][channels]!
    for i in 0..<Int(pow(Double(side), Double(channels)).rounded()) {
        var index = i
        for _ in 0..<channels {
            result.append(code(Double(index % side) / Double(side - 1)))
            index /= side
        }
    }
    for level in (1..<16).map({ Double($0) / 16 }) + [0.002, 0.008, 0.03, 0.97, 0.992, 0.998] {
        result += Array(repeating: code(level), count: channels)
    }
    var state: UInt32 = 93
    for _ in 0..<count * channels {
        state = state &* 1_664_525 &+ 1_013_904_223
        result.append(UInt16(state >> (32 - bits)))
    }
    return result
}

private func convert(_ transform: ColorConversion, _ codes: [UInt16], bits: Int) throws -> [UInt16] {
    bits == 8 ? try transform.convert8(codes.map { UInt8($0) }).map(UInt16.init) : try transform.convert16(codes)
}

private struct RecordedTable: Sendable {
    let sourceDigest, destinationDigest: String
    let codes: [UInt16]

    static let all: [String: Self] = {
        guard let url = Bundle.module.url(forResource: "conversions", withExtension: "tsv"),
              let text = try? String(contentsOf: url, encoding: .utf8) else { return [:] }
        return text.split(separator: "\n").reduce(into: [:]) { result, line in
            let field = line.split(separator: "\t").map(String.init)
            guard field.count == 4 else { return }
            result[field[0]] = .init(sourceDigest: field[1], destinationDigest: field[2],
                                     codes: field[3].split(separator: " ").compactMap { UInt16($0, radix: 16) })
        }
    }()
}

@Suite struct ConversionTableTests {
    /// Integer output of `.prismV1`, recorded from this engine. A change to these codes is a behavior change.
    @Test(arguments: ConversionCase.all) func matchesRecordedCodes(_ test: ConversionCase) throws {
        let recorded = try #require(RecordedTable.all[test.testDescription])
        guard try test.source.recordedDigest == recorded.sourceDigest,
              try test.destination.recordedDigest == recorded.destinationDigest else {
            try Test.cancel("This macOS version ships a different system profile than the recorded one.")
        }
        let source = try test.source.load()
        let transform = try ColorConversion.make(from: source, to: test.destination.load(), options: test.options)
        #expect(transform.route == .owned(.prismV1))
        let output = try convert(transform, patches(channels: source.channelCount, bits: test.bits), bits: test.bits)
        try #require(output.count == recorded.codes.count)
        // One 16-bit code absorbs a platform math library's last-place difference at a rounding boundary.
        let peak = zip(output, recorded.codes).map { abs(Int($0) - Int($1)) }.max() ?? 0
        #expect(peak <= (test.bits == 8 ? 0 : 1))
    }

    @Test func tablesCoverEveryCase() {
        #expect(Set(RecordedTable.all.keys) == Set(ConversionCase.all.map(\.testDescription)))
    }

    /// The packed integer path against the scalar Double evaluator.
    @Test(arguments: ConversionCase.all) func batchMatchesReference(_ test: ConversionCase) throws {
        let source = try test.source.load(), destination = try test.destination.load()
        let transform = try ColorConversion.make(from: source, to: destination, options: test.options)
        let reference = try ICCConversion(from: source.profile, to: destination.profile, intent: test.intent,
                                          policy: .prismV1, compensateBlack: test.compensate)
        let ins = source.channelCount, outs = destination.channelCount, top = Double((1 << test.bits) - 1)
        let input = patches(channels: ins, bits: test.bits, random: 2048)
        let output = try convert(transform, input, bits: test.bits)
        var peak = 0
        for i in 0..<input.count / ins {
            var sample = SIMD4<Double>.zero
            for c in 0..<ins { sample[c] = Double(input[i * ins + c]) / top }
            let expected = reference.convert(sample)
            for c in 0..<outs {
                let code = Int((min(1, max(0, expected[c])) * top).rounded())
                peak = max(peak, abs(code - Int(output[i * outs + c])))
            }
        }
        #expect(peak <= (test.bits == 8 ? 0 : 1))
    }

    /// Literal tag evaluation against a linked ColorSync transform, in CIEDE2000 read through the destination.
    /// ColorSync renders the BT.709 and BT.2020 system profiles with its own video response, and `pressV4`
    /// encodes Lab far outside any gamut, so neither is a reference for tag evaluation.
    @Test(arguments: ConversionCase.all.filter {
        $0.bits == 16 && $0.intent == .relativeColorimetric && !$0.compensate
            && Set([$0.source, $0.destination]).isDisjoint(with: [.bt709, .bt2020, .pressV4])
    })
    func agreesWithColorSync(_ test: ConversionCase) throws {
        let source = try test.source.load(), destination = try test.destination.load()
        let input = patches(channels: source.channelCount, bits: 16)
        let ours = try ColorConversion.make(from: source, to: destination, options: .init(policy: .specification))
            .convert16(input)
        let platform = try ColorConversion.make(from: source, to: destination).convert(input)
        let leg = try ICCConversion(from: destination.profile, to: RegressionProfile.displayP3.load().profile,
                                    intent: .relativeColorimetric)
        let p3 = try RGBEncoding(red: .init(0.68, 0.32), green: .init(0.265, 0.69), blue: .init(0.15, 0.06),
                                 tone: GrayEncoding(transfer: .sRGB))
        let outs = destination.channelCount
        func lab(_ value: (Int) -> Double) throws -> Lab {
            var sample = SIMD4<Double>.zero
            for c in 0..<outs { sample[c] = min(1, max(0, value(c))) }
            return try Colorimetry.lab(p3.toD50 * leg.linearRGB(sample))
        }
        var errors = [Double]()
        for i in stride(from: 0, to: ours.count, by: outs) {
            errors.append(Colorimetry.deltaE2000(try lab { Double(ours[i + $0]) / 65535 },
                                                 try lab { Double(platform[i + $0]) }))
        }
        let peak = errors.max() ?? .infinity
        print("COLORSYNC|\(test.testDescription)|\(peak)")
        // Measured peaks are 0.25 for RGB and gray and 1.12 through lookup tables. Each limit adds about 15%.
        let usesTables = source.colorModel == .cmyk || destination.colorModel == .cmyk
        #expect(peak <= (usesTables ? 1.3 : 0.3))
    }

    /// `PRISM_RECORD_CONVERSIONS=<path>` writes the tables for a reviewed new behavior version or case.
    @Test(.enabled(if: ProcessInfo.processInfo.environment["PRISM_RECORD_CONVERSIONS"] != nil))
    func record() throws {
        let path = try #require(ProcessInfo.processInfo.environment["PRISM_RECORD_CONVERSIONS"])
        let lines = try ConversionCase.all.map { test in
            let source = try test.source.load()
            let transform = try ColorConversion.make(from: source, to: test.destination.load(), options: test.options)
            let codes = try convert(transform, patches(channels: source.channelCount, bits: test.bits), bits: test.bits)
            return try [test.testDescription, test.source.recordedDigest, test.destination.recordedDigest,
                        codes.map { String($0, radix: 16) }.joined(separator: " ")].joined(separator: "\t")
        }
        try (lines.joined(separator: "\n") + "\n").write(toFile: path, atomically: true, encoding: .utf8)
    }
}
