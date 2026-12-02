@preconcurrency import ColorSync
import CoreGraphics
import PrismColorApple
import PrismColorCatalog
import PrismColorCore
import Testing

private struct ObservedSpace {
    let name: String
    let profile: AppleProfile
    let namedSpace: CGColorSpace?
}

private func workingProfiles() throws -> [ObservedSpace] {
    let resolver = CatalogResolver(files: [])
    var entries = [CatalogEntry]()
    for entry in ProfileCatalog.entries where entry.colorModel == .gray || entry.id.hasPrefix("rgb.") {
        entries.append(entry)
        if let linear = try entry.linearVariant() { entries.append(linear) }
    }
    var profiles = [ObservedSpace]()
    for entry in entries {
        let resolved = resolver.resolve(entry)
        guard case .available(let icc, _) = resolved.availability else {
            Issue.record("Unavailable working profile \(entry.id)")
            continue
        }
        let named: CGColorSpace?
        if case .system(let name) = resolved.byteSource {
            let space: CFString? = switch name {
            case .sRGB: CGColorSpace.sRGB
            case .adobeRGB1998: CGColorSpace.adobeRGB1998
            case .displayP3: CGColorSpace.displayP3
            case .bt709: CGColorSpace.itur_709
            case .bt2020: CGColorSpace.itur_2020
            default: nil
            }
            named = space.flatMap { CGColorSpace(name: $0) }
        } else {
            named = nil
        }
        profiles.append(try ObservedSpace(name: entry.id, profile: AppleProfile(icc), namedSpace: named))
        if let generated = try? entry.generatedProfile(), generated != icc {
            profiles.append(try ObservedSpace(name: entry.id + ".generated", profile: AppleProfile(generated), namedSpace: nil))
        }
    }
    return profiles
}

@Test func taggedPresentationRetainsChromaDecisions() throws {
    let spaces = try workingProfiles()
    for space in spaces {
        #expect(TaggedPresentation.probe(space.profile, namedSpace: space.namedSpace).equivalent ==
                chromaDecision(space.profile, system: space.namedSpace), "\(space.name)")
        #expect(TaggedPresentation.probe(space.profile).equivalent ==
                chromaDecision(space.profile, system: nil), "embedded \(space.name)")
    }
}

// Frozen decision from the Chroma call site, including the early tolerance checks.
private func chromaDecision(_ profile: AppleProfile, system: CGColorSpace?) -> Bool {
    let icc = profile.profile
    guard icc.colorModel == .rgb, icc.deviceClass == .display, icc.pcs == "XYZ ",
        icc.issues.isEmpty, icc.colorants.count == 3,
        let curve = icc.toneCurves["rTRC"], icc.toneCurves["gTRC"] == curve, icc.toneCurves["bTRC"] == curve
    else { return false }
    if system == nil {
        let allowed: Set<String> = ["rTRC", "gTRC", "bTRC", "rXYZ", "gXYZ", "bXYZ", "wtpt", "desc", "cprt", "chad"]
        let exact: [Double] = [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]
        let srgb: [Double] = exact.map { ($0 * 65536).rounded() / 65536 }
        guard icc.tagSignatures.isSubset(of: allowed) else { return false }
        switch curve {
        case .gamma(563.0 / 256): break
        case .parametric(let p) where p.type == 3 && p.parameters == srgb: break
        default: return false
        }
    } else if icc.tagSignatures.contains(where: { ["A2B", "B2A", "D2B", "B2D"].contains(String($0.prefix(3))) }) {
        return false
    }
    guard let p3 = try? AppleProfile.named(CGColorSpace.displayP3),
        let reference = try? ICCConversion(from: icc, to: p3.profile, intent: .relativeColorimetric,
                                            policy: .prismV1, compensateBlack: true),
        let linear = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) else { return false }
    for level in [1.0/4096, 1.0/255, 0.015625, 0.03125, 0.04045, 0.125, 0.25, 0.5, 0.75, 1] {
        for mask in 1...7 {
            let v = SIMD4<Double>(mask & 1 == 0 ? 0 : level, mask & 2 == 0 ? 0 : level, mask & 4 == 0 ? 0 : level, 0)
            guard let color = CGColor(colorSpace: system ?? profile.colorSpace, components: [v.x, v.y, v.z, 1]),
                let rgb = color.converted(to: linear, intent: .relativeColorimetric, options: nil)?.components,
                let expected = try? reference.linearRGB(v) else { return false }
            for c in 0..<3 where !(abs(rgb[c] - expected[c]) <= (level <= 0.03125 ? 0.000025 : 0.00025)) {
                return false
            }
        }
    }
    return true
}

@Test func catalogLabAgreement() throws {
    var spaces = try workingProfiles()
    let press = try AppleProfile.colorSyncNamed(kColorSyncGenericCMYKProfile.takeUnretainedValue())
    spaces.append(.init(name: "Generic CMYK", profile: press, namedSpace: nil))
    let lab = try AppleProfile.colorSyncNamed(kColorSyncGenericLabProfile.takeUnretainedValue())
    let xyz = try AppleProfile.colorSyncNamed(kColorSyncGenericXYZProfile.takeUnretainedValue())
    for space in spaces {
        let profile = space.profile
        let options = ConversionOptions(policy: .specification)
        let read = try LabConversion(profile: profile, direction: .deviceToLab, options: options)
        let write = try LabConversion(profile: profile, direction: .labToDevice, options: options)
        #expect(read.route == .owned(.specification), "\(space.name)")
        #expect(write.route == .owned(.specification), "\(space.name)")
        let platform = try ColorConversion.make(from: profile, to: lab)
        let platformReverse = try ColorConversion.make(from: lab, to: profile)
        let n = profile.channelCount
        let side = n == 1 ? 257 : 9
        let count = (0..<n).reduce(1) { total, _ in total * side }
        var samples = [Float]()
        for patch in 0..<count {
            var index = patch
            for _ in 0..<n {
                samples.append(Float(index % side) / Float(side - 1))
                index /= side
            }
        }
        let reference = try platform.convert(samples)
        let platformXYZ = try ColorConversion.make(from: profile, to: xyz).convert(samples)
        let actual = try read.convert(samples)
        let reversed = try write.convert(actual)
        var normalized = actual
        for j in stride(from: 0, to: actual.count, by: 3) {
            normalized[j] = actual[j] / 100
            normalized[j + 1] = actual[j + 1] / 256 + 0.5
            normalized[j + 2] = actual[j + 2] / 256 + 0.5
        }
        let reversedReference = try platformReverse.convert(normalized)
        var maximum = 0.0
        var total = 0.0
        var maxL = 0.0
        var maxA = 0.0
        var maxB = 0.0
        var peakPatch = 0
        var xyzPeak = 0.0
        for j in stride(from: 0, to: actual.count, by: 3) {
            let expected = Lab(Double(reference[j]) * 100, (Double(reference[j + 1]) - 0.5) * 256,
                               (Double(reference[j + 2]) - 0.5) * 256)
            let ours = Lab(Double(actual[j]), Double(actual[j + 1]), Double(actual[j + 2]))
            let fromXYZ = Colorimetry.lab([Double(platformXYZ[j]), Double(platformXYZ[j + 1]), Double(platformXYZ[j + 2])])
            xyzPeak = max(xyzPeak, Colorimetry.deltaE2000(fromXYZ, ours))
            let error = Colorimetry.deltaE2000(expected, ours)
            if error > maximum { maximum = error; peakPatch = j / 3 }
            total += error
            maxL = max(maxL, abs(ours.x - expected.x))
            maxA = max(maxA, abs(ours.y - expected.y))
            maxB = max(maxB, abs(ours.z - expected.z))
        }
        let roundTrip = zip(reversed, samples).map { abs($0 - $1) }.max() ?? 0
        let reverseError = zip(reversed, reversedReference).map { abs($0 - $1) }.max() ?? 0
        let bytes = samples.map { UInt8(($0 * 255).rounded()) }
        let words = samples.map { UInt16(($0 * 65535).rounded()) }
        let byteTrip = try write.convert8(read.convert8(bytes, encoding: .tiffICCLab), encoding: .tiffICCLab)
        let wordTrip = try write.convert16(read.convert16(words, encoding: .tiffICCLab), encoding: .tiffICCLab)
        let maxByte = zip(bytes, byteTrip).map { abs(Int($0) - Int($1)) }.max() ?? 0
        let maxWord = zip(words, wordTrip).map { abs(Int($0) - Int($1)) }.max() ?? 0
        print("LAB-CMM", space.name, "n", count, "mean", total / Double(count), "peak", maximum,
              "max Lab", maxL, maxA, maxB, "sample", samples[(peakPatch*n)..<(peakPatch*n+n)],
              "via XYZ peak", xyzPeak, "round trip", roundTrip, "reverse", reverseError, "codes", maxByte, maxWord)
        let j = peakPatch * 3
        print("LAB-PEAK", space.name, actual[j..<(j+3)], "CMM",
              [reference[j] * 100, (reference[j+1] - 0.5) * 256, (reference[j+2] - 0.5) * 256])
        let limit: Double
        if space.name.hasSuffix(".linear") { limit = 0.1 }
        else if ["rgb.bt709", "rgb.bt2020"].contains(where: space.name.hasPrefix) { limit = 17 }
        else if space.name.hasSuffix("-26") { limit = 5.5 }
        else if space.name.hasSuffix("-24") { limit = 1.7 }
        else if space.name == "gray.gamma22", #unavailable(macOS 27) {
            limit = 1.1  // ColorSync's own near-black error for this curve; 8e-5 from macOS 27.
        } else { limit = n == 4 ? 1 : 0.5 }
        #expect(maximum < limit, "\(space.name)")
        if n != 4 { #expect(roundTrip < 0.004, "\(space.name)") }
    }
}

@Test func catalogTransferRoundTrips() throws {
    for space in try workingProfiles() {
        guard case .success(let transfer) = ProfileTransferCurves.resolve(space.profile.profile) else {
            // A system LUT takes precedence even when the catalog also has a generated matrix definition.
            let hasLUT = space.profile.profile.tagSignatures.contains(where: {
                ["A2B", "B2A", "D2B", "B2D"].contains(String($0.prefix(3)))
            })
            #expect(hasLUT, "Expected separable profile \(space.name)")
            print("SHAPER", space.name, "unavailable")
            continue
        }
        let codes = (0...65535).map(UInt16.init)
        for channel in 0..<transfer.channels {
            let decoded = try transfer.decodeTable(channel: channel, depth: .uInt16)
            #expect(zip(decoded, decoded.dropFirst()).allSatisfy(<=), "\(space.name)")
            let interleaved = decoded.flatMap { Array(repeating: $0, count: transfer.channels) }
            let encoded = try transfer.encode16(interleaved)
            let maxError = codes.indices.map { abs(Int(codes[$0]) - Int(encoded[$0 * transfer.channels + channel])) }.max() ?? 0
            print("SHAPER", space.name, channel, "max codes", maxError)
            #expect(maxError <= 1, "\(space.name) channel \(channel)")
        }
    }
}
