@preconcurrency import ColorSync
import CryptoKit
import Foundation
import PrismColorApple
import PrismColorCatalog
import XCTest
import simd

@testable import PrismColorCore

/// The macOS system profiles the generated definitions are compared with, found by digest.
private enum Specimens {
    static let byDigest: [String: Data] = {
        var found = [String: Data]()
        let wanted = Set(specimenDigests.values)
        let root = URL(filePath: "/System/Library/ColorSync/Profiles")
        let files = FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil)
        for case let url as URL in files ?? .init() where url.pathExtension.lowercased() == "icc" {
            guard let data = try? Data(contentsOf: url, options: .mappedIfSafe) else { continue }
            let sha = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            if wanted.contains(sha) { found[sha] = data }
        }
        return found
    }()
}

func decoded(_ curve: ToneCurve, _ x: Double) -> Double {
    switch curve {
    case .identity: return x
    case .gamma(let g): return pow(x, g)
    case .parametric(let p): return TransferFunction.parametric(p).decode(x)
    case .sampled(let values):
        let f = Double(values.count - 1) * x
        let i = Int(f)
        let fraction = f - Double(i)
        return
            (Double(values[i]) * (1 - fraction) + Double(values[min(i + 1, values.count - 1)]) * fraction)
            / 65535
    }
}

private func nativeWhite(_ profile: ICCProfile) throws -> XYZ {
    let white = try XCTUnwrap(profile.whitePoint)
    guard let m = profile.chad else { return white }
    let matrix = simd_double3x3(rows: [
        XYZ(m[0], m[1], m[2]), XYZ(m[3], m[4], m[5]), XYZ(m[6], m[7], m[8]),
    ])
    return matrix.inverse * white
}

final class SpecimenTests: XCTestCase {
    func compare(_ id: String, _ fixture: String) throws {
        let entry = try XCTUnwrap(ProfileCatalog.entry(id: id))
        let sha = try XCTUnwrap(specimenDigests[fixture])
        guard let bytes = Specimens.byDigest[sha] else {
            throw XCTSkip("This macOS version has a different \(fixture) than \(sha).")
        }
        let specimen = try ICCProfile(bytes: bytes)
        let ours = try entry.generatedProfile()
        let white = try abs(nativeWhite(ours) - nativeWhite(specimen)).max()
        var colorant = 0.0
        var curve = 0.0
        var de = 0.0
        for (key, xyz) in ours.colorants {
            colorant = max(colorant, try abs(xyz - XCTUnwrap(specimen.colorants[key])).max())
        }
        var tolerance = 2.0 / 65535
        for (key, trc) in ours.toneCurves {
            let other = try XCTUnwrap(specimen.toneCurves[key])
            if case .gamma = other { tolerance = 0.0005 }  // Half a u8.8 exponent step near gamma 1.8.
            for i in 0...4096 {
                let u = Double(i) / 4096
                curve = max(curve, abs(decoded(trc, u) - decoded(other, u)))
            }
        }
        let destination = try AppleProfile.colorSyncNamed(
            kColorSyncGenericXYZProfile.takeUnretainedValue())
        let values: [Float]
        if entry.colorModel == .gray {
            values = (0...255).map { Float($0) / 255 }
        } else {
            var patches = [Float]()
            for r in 0...8 {
                for g in 0...8 {
                    for b in 0...8 {
                        patches += [Float(r) / 8, Float(g) / 8, Float(b) / 8]
                    }
                }
            }
            values = patches
        }
        func labs(_ p: ICCProfile) throws -> [Lab] {
            let transform = try ColorConversion.make(
                from: AppleProfile(p), to: destination,
                options: ConversionOptions(intent: .relativeColorimetric, blackPoint: .off))
            let xyz = try transform.convert(values)
            return stride(from: 0, to: xyz.count, by: 3).map {
                Colorimetry.lab(XYZ(Double(xyz[$0]), Double(xyz[$0 + 1]), Double(xyz[$0 + 2])))
            }
        }
        let a = try labs(ours)
        let b = try labs(specimen)
        for (l, r) in zip(a, b) { de = max(de, Colorimetry.deltaE2000(l, r)) }
        print("COMPARE|\(id)|\(fixture)|\(colorant)|\(white)|\(curve)|\(de)|\(tolerance)")
        // Budgets for the fields which depart from the published-definition/quantization envelope.
        // Keep the default on all unaffected fields. These limits describe specimens, never writer inputs.
        let exceptions =
            knownDifferences[id + "/" + fixture] ?? knownDifferences[fixture] ?? DifferenceLimits()
        XCTAssertLessThanOrEqual(colorant, exceptions.colorant ?? 2 / 65536, fixture)
        XCTAssertLessThanOrEqual(white, exceptions.white ?? 4 / 65536, fixture)
        XCTAssertLessThanOrEqual(curve, exceptions.curve ?? tolerance, fixture)
        XCTAssertLessThanOrEqual(de, exceptions.deltaE ?? 0.03, fixture)
        XCTAssertTrue([colorant, white, curve, de].allSatisfy(\.isFinite))
    }
    func testStandardGrayAgainstSystemNeutralCurve() throws {
        try compare("gray.srgb", "Generic Gray Gamma 2.2 Profile.icc")
    }
    func testAdobeRGB1998icc() throws { try compare("rgb.1998", "AdobeRGB1998.icc") }
    func testDCIP3RGBicc() throws { try compare("rgb.p3-dci-26", "DCI(P3) RGB.icc") }
    func testDisplayP3icc() throws { try compare("rgb.image-p3", "Display P3.icc") }
    func testGenericGrayGamma22Profileicc() throws {
        try compare("gray.gamma22", "Generic Gray Gamma 2.2 Profile.icc")
    }
    func testGenericGrayProfileicc() throws {
        try compare("gray.gamma18", "Generic Gray Profile.icc")
    }
    func testITU2020icc() throws { try compare("rgb.bt2020", "ITU-2020.icc") }
    func testITU709icc() throws { try compare("rgb.bt709", "ITU-709.icc") }
    func testROMMRGBicc() throws { try compare("rgb.prophoto", "ROMM RGB.icc") }
    func testsRGBProfileicc() throws { try compare("rgb.srgb", "sRGB Profile.icc") }
}
