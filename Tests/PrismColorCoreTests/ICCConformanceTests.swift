import Foundation
import PrismColorCore
import Testing

private func word(_ n: Int) -> Data {
    Data([24, 16, 8, 0].map { UInt8(truncatingIfNeeded: n >> $0) })
}

@Test func inspectNonconformingEmbeddedPayload() throws {
    let p = try ICCWriter.gray(GrayEncoding(transfer: .gamma(2)), description: "Seed", copyright: "Prism")
    var bytes = p.bytes
    bytes[64..<68] = word(9)
    // Replace the first two rows by unknown tags. Both ranges remain independently bounded.
    for row in [132, 144] { bytes[row..<row+4] = Data("both".utf8) }
    let start = bytes.count + 1
    bytes.append(contentsOf: [UInt8](repeating: 0, count: 9))
    bytes[136..<140] = word(start)
    bytes[140..<144] = word(8)
    bytes[0..<4] = word(bytes.count)
    let parsed = try ICCProfile(bytes: bytes)
    #expect(parsed.bytes == bytes && parsed.intent == nil)
    #expect(parsed.issues == [.unalignedTag("both", start), .duplicateTag("both"), .unknownRenderingIntent(9)])
    bytes[152..<156] = word(bytes.count)
    #expect(throws: ColorError.self) { try ICCProfile(bytes: bytes) }
}

@Test func multilingualDescriptionSelectsEnglishAndBoundsChecksEveryRecord() throws {
    let seed = try ICCWriter.gray(GrayEncoding(transfer: .gamma(1)), description: "D", copyright: "P")
    var bytes = seed.bytes
    let row = try #require(tagRow("desc", in: bytes, count: seed.tagSignatures.count))
    let start = bytes.count
    var tag = Data("mluc".utf8) + word(0) + word(3) + word(12)
    for (i, locale) in ["deDE", "enUS", "frFR"].enumerated() {
        tag += Data(locale.utf8) + word(2) + word(52 + 2*i)
    }
    tag += Data([0, 68, 0, 69, 0, 70])
    bytes[row+4..<row+8] = word(start)
    bytes[row+8..<row+12] = word(tag.count)
    bytes += tag
    bytes[0..<4] = word(bytes.count)
    #expect(try ICCProfile(bytes: bytes).description == "E")
    bytes[start+28..<start+32] = Data("enGB".utf8)
    #expect(try ICCProfile(bytes: bytes).description == "D")
    bytes[start+48..<start+52] = word(999)
    #expect(throws: ColorError.self) { try ICCProfile(bytes: bytes) }
}
