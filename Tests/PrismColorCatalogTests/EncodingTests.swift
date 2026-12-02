@preconcurrency import ColorSync
import PrismColorApple
import PrismColorCatalog
import PrismColorCore
import XCTest
import simd

final class CatalogEncodingTests: XCTestCase {
    func testGeneratedTagsRepresentDefinitionsAndMeasureColorSync() throws {
        let destination = try AppleProfile.colorSyncNamed(
            kColorSyncGenericXYZProfile.takeUnretainedValue())
        for e in ProfileCatalog.entries {
            let encoding: ColorEncoding
            switch e.provenance {
            case .generated(_, .working(let working)): encoding = working
            case .generated(_, .dotGain(let midpoint, let gray)):
                encoding = .gray(gray)
                XCTAssertEqual(gray.transfer.decode(0.5), 0.5 - midpoint, accuracy: 1e-12, e.id)
            default: continue
            }
            let profile = try e.generatedProfile()
            // Gate the writer against its own publication-derived encoding independently of the CMM.
            // One s15Fixed16 step covers a rounded parametric coefficient. Accumulated toe/slope
            // rounding takes up to two unsigned 16-bit output steps on the normalized ramp.
            XCTAssertEqual(profile.issues, [])
            for trc in profile.toneCurves.values {
                for i in 0...4096 {
                    let u = Double(i) / 4096
                    XCTAssertEqual(decoded(trc, u), encoding.tone.transfer.decode(u), accuracy: 2 / 65535)
                }
            }
            if case .rgb(let rgb) = encoding {
                for (i, key) in ["rXYZ", "gXYZ", "bXYZ"].enumerated() {
                    XCTAssertLessThanOrEqual(
                        try abs(XCTUnwrap(profile.colorants[key]) - rgb.toD50[i]).max(), 0.5 / 65536)
                }
            }
            let transform = try ColorConversion.make(from: AppleProfile(profile), to: destination)
            var input = [Float]()
            var expected = [XYZ]()
            switch encoding {
            case .rgb(let rgb):
                for r in 0...8 {
                    for g in 0...8 {
                        for b in 0...8 {
                            let codes = XYZ(Double(r) / 8, Double(g) / 8, Double(b) / 8)
                            input += [Float(codes.x), Float(codes.y), Float(codes.z)]
                            let t = rgb.tone.transfer
                            expected.append(
                                rgb.toD50 * XYZ(t.decode(codes.x), t.decode(codes.y), t.decode(codes.z)))
                        }
                    }
                }
            case .gray(let gray):
                for i in 0...255 {
                    let x = Double(i) / 255
                    input.append(Float(x))
                    expected.append(gray.toD50(x))
                }
            }
            let actual = try transform.convert(input)
            var worst = 0.0
            var worstIndex = 0
            for (i, v) in expected.enumerated() {
                let xyz = XYZ(Double(actual[i * 3]), Double(actual[i * 3 + 1]), Double(actual[i * 3 + 2]))
                if abs(xyz - v).max() > worst {
                    worst = abs(xyz - v).max()
                    worstIndex = i
                }
            }
            XCTAssertTrue(actual.allSatisfy(\.isFinite))
            print("ANALYTIC|\(e.id)|\(worst)|patch \(worstIndex)")

        }
    }

    func testVideoReferenceUnitsAndDisplayModel() throws {
        for e in ProfileCatalog.entries {
            guard case .generated(_, .video(let v)) = e.provenance else { continue }
            XCTAssertEqual(
                profileCapability(e, mode: .rgb, depth: 16, operation: .openPreserving), .allowed)
            for d in [8, 16, 32] {
                XCTAssertNotEqual(
                    profileCapability(e, mode: .rgb, depth: d, operation: .createDocument), .allowed)
            }
            let t = v.signal.tone
            switch t.transfer {
            case .pq:
                XCTAssertEqual(v.reference, .display)
                guard case .candelasPerSquareMetre(let w) = v.white else { return XCTFail(e.id) }
                XCTAssertEqual(t.referenceWhite, .candelasPerSquareMetre(w))
                XCTAssertEqual(t.transfer.decode(t.transfer.encode(w)), w, accuracy: 1e-8)
            case .hlg where v.reference == .display:
                let model = try XCTUnwrap(v.displayModel)
                XCTAssertEqual(
                    model.displayLight(fromScene: .init(repeating: t.transfer.decode(0.75))).x, 203,
                    accuracy: 1)
                guard case .candelasPerSquareMetre = v.white else { return XCTFail(e.id) }
            case .hlg:
                guard case .signalPercent(let w) = v.white else { return XCTFail(e.id) }
                XCTAssertTrue([63, 75, 81, 100].contains(w))
                XCTAssertNil(v.displayModel)
            case .vLog, .gamma(1), .log: XCTAssertEqual(v.white, .relativeScene(1))
            default: XCTFail(e.id)
            }
        }
    }
}
