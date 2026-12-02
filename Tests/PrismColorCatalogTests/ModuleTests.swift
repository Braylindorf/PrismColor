import Foundation
import PrismColorApple
import PrismColorCore
import XCTest

@testable import PrismColorCatalog

final class CatalogTests: XCTestCase {
    func testCatalogAndInstalledResolution() throws {
        let resolver = CatalogResolver(files: InstalledProfile.all(.cmyk, discovery: .colorSyncOnly).map(\.url))
        let entries = ProfileCatalog.entries
        XCTAssertEqual(entries.count, 107)
        XCTAssertEqual(Set(entries.map(\.id)).count, entries.count)
        for e in entries {
            let result = resolver.resolve(e)
            let category: String
            switch e.provenance {
            case .generated(_, .video(let video)):
                category = "Typed"
                XCTAssertEqual(video.signal.tone.range, 0...1)
                XCTAssertNotEqual(
                    profileCapability(result, mode: .rgb, depth: 16, operation: .createDocument), .allowed)
                guard case .unavailable(_, .none) = result.availability else { return XCTFail(e.id) }
            case .generated:
                category = e.namedSystemProfile == nil ? "Generated" : "System preferred"
                guard case .available(let p, nil) = result.availability else { return XCTFail(e.id) }
                let generated = try e.generatedProfile()
                XCTAssertEqual(generated.digest, generatedDigests[e.id], e.id)
                if let name = e.namedSystemProfile {
                    guard case .system(name) = result.byteSource else { return XCTFail(e.id) }
                    XCTAssertEqual(p.description, e.commonName)
                    XCTAssertEqual(p.bytes, try name.load().bytes)
                    // A different named profile and a missing profile both select the published fallback.
                    for replacement in [generated, nil] {
                        let fallback = resolver.resolve(e) { _ in
                            guard let replacement else { throw ColorError("Missing") }
                            return replacement
                        }
                        guard case .generated = fallback.byteSource,
                            case .available(let actual, nil) = fallback.availability else { return XCTFail(e.id) }
                        XCTAssertEqual(actual.bytes, generated.bytes)
                    }
                } else {
                    XCTAssertEqual(p.digest, generated.digest)
                }
                if let linear = try e.linearVariant() {
                    XCTAssertEqual(ProfileCatalog.entry(id: linear.id)?.id, linear.id)
                    let resolved = resolver.resolve(linear)
                    guard case .available(let p, nil) = resolved.availability else {
                        return XCTFail(linear.id)
                    }
                    XCTAssertEqual(p.digest, generatedDigests[linear.id], linear.id)
                    XCTAssertEqual(
                        profileCapability(resolved, mode: e.colorModel, depth: 32, operation: .assign), .allowed
                    )
                }
                XCTAssertNotEqual(
                    profileCapability(result, mode: e.colorModel, depth: 32, operation: .assign), .allowed)
            case .system:
                category = "System"
                guard case .available(let p, nil) = result.availability else { return XCTFail(e.id) }
                XCTAssertEqual(p.bytes, try XCTUnwrap(e.namedSystemProfile).load().bytes)
            case .installedOnly: category = "Installed"
            case .standardsBody: category = "Standards"
            }
            switch result.availability {
            case .available(let p, _):
                XCTAssertEqual(
                    profileCapability(result, mode: e.colorModel, depth: 8, operation: .createDocument),
                    .allowed)
                print("CATALOG|\(e.commonName)|\(category)|yes|\(p.digest)")
            case .unavailable(let reason, _): print("CATALOG|\(e.commonName)|\(category)|no|\(reason)")
            }
        }
    }

    func testDiscoveryReadsDescriptionsAndReportsDifferentPayloads() throws {
        let e = try XCTUnwrap(ProfileCatalog.entry(id: "press.fogra39"))
        guard case .unavailable(_, .locateFile) = CatalogResolver(files: []).resolve(e).availability
        else { return XCTFail() }
        let dir = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let a = dir.appending(path: "a.icc")
        let b = dir.appending(path: "b.icc")
        var bytes = try ICCWriter.gray(
            GrayEncoding(transfer: .gamma(2)), description: e.commonName, copyright: "Test"
        ).bytes
        bytes[16..<20] = Data("CMYK".utf8)
        try bytes.write(to: a)
        bytes.append(1)
        try bytes.write(to: b)
        guard
            case .unavailable(_, .chooseFile(let urls)) = CatalogResolver(files: [a, b]).resolve(e)
                .availability
        else { return XCTFail() }
        XCTAssertEqual(Set(urls), Set([a, b]))
        XCTAssertNotEqual(ProfileCatalog.entry(id: "press.eci-39")?.commonName, e.commonName)
    }

    func testHalftoneEndpointsAndMidpoint() throws {
        for e in ProfileCatalog.entries {
            guard case .generated(_, .dotGain(let g, let gray)) = e.provenance else { continue }
            XCTAssertEqual(gray.transfer.decode(0), 0)
            XCTAssertEqual(gray.transfer.decode(1), 1)
            XCTAssertEqual(gray.transfer.decode(0.5), 0.5 - g, accuracy: 1e-15)
            XCTAssertNil(try e.linearVariant())
        }
    }
}

extension CatalogTests {
    func testLocatedBytesAndPublisherPin() throws {
        // An engine-owned fixture exercises the file panel path on a machine without any vendor profiles.
        let gray = try ICCWriter.gray(
            GrayEncoding(transfer: .gamma(1.8)), description: "Fixture", copyright: "Prism")
        let url = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try gray.bytes.write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        let resolver = CatalogResolver(files: [])
        func entry(_ source: ProfileProvenance, _ name: String = "Fixture") -> CatalogEntry {
            CatalogEntry(
                id: "test", displayName: "Test", commonName: name, colorModel: .gray,
                provenance: source, printingCondition: nil)
        }
        for source in [
            ProfileProvenance.installedOnly, .standardsBody(publisher: "Prism", sha256: gray.digest),
        ] {
            guard
                case .available(let p, let file) = resolver.resolve(entry(source), locatedAt: url)
                    .availability
            else { return XCTFail() }
            XCTAssertEqual(file, url)
            XCTAssertEqual(p.bytes, gray.bytes)
        }
        for wrong in [
            entry(.standardsBody(publisher: "Prism", sha256: "other")), entry(.installedOnly, "Other"),
        ] {
            guard case .unavailable(_, .locateFile) = resolver.resolve(wrong, locatedAt: url).availability
            else { return XCTFail() }
        }
    }
}
