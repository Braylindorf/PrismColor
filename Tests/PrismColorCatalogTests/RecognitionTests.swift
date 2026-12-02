import Foundation
import PrismColorCatalog
import PrismColorCore
import XCTest

final class RecognitionTests: XCTestCase {
    func testEmbeddedHeadersAndGeneratedVariants() throws {
        let resolver = CatalogResolver(files: [])
        for id in ["rgb.srgb", "rgb.image-p3", "rgb.display-p3", "rgb.colormatch.linear", "gray.gain-30", "system.cmyk"] {
            let entry = try XCTUnwrap(ProfileCatalog.entry(id: id))
            guard case .available(let assigned, _) = resolver.resolve(entry).availability else { return XCTFail(id) }
            var profiles = [assigned]
            if let owned = try? entry.generatedProfile() { profiles.append(owned) }
            for profile in profiles {
                var bytes = profile.bytes
                XCTAssertEqual(resolver.entry(matching: profile)?.id, id)
                for range in [44..<48, 64..<68, 84..<100] {
                    for i in range { bytes[i] ^= 1 }
                    let embedded = try ICCProfile(bytes: bytes)
                    XCTAssertNotEqual(embedded.digest, profile.digest)
                    XCTAssertEqual(resolver.entry(matching: embedded)?.id, id)
                }
                bytes.append(0)
                XCTAssertNil(resolver.entry(matching: try ICCProfile(bytes: bytes)))
            }
        }
    }

    func testSameDescriptionWithDifferentColorData() throws {
        let entry = try XCTUnwrap(ProfileCatalog.entry(id: "gray.gamma22"))
        let different = try ICCWriter.gray(
            GrayEncoding(white: XCTUnwrap(Chromaticity(xyz: Colorimetry.d50)), transfer: .gamma(1.8)),
            description: entry.displayName, copyright: "PrismColor")
        XCTAssertNil(CatalogResolver(files: []).entry(matching: different))
    }
}
