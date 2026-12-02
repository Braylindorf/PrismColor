import PrismColorCore
import Testing

@Test func documentCapabilityMatrix() throws {
    struct Subject: ProfileCapabilitySource {
        let colorModel: ProfileColorModel
        let representation: ProfileRepresentation
    }
    for mode in [ProfileColorModel.gray, .rgb, .cmyk] {
        for depth in [1, 8, 16, 32] {
            for op in ProfileOperation.allCases {
                for (kind, working) in [
                    (ProfileRepresentation.standard, [8, 16].contains(depth)),
                    (.linear, [8, 16].contains(depth) || (depth == 32 && mode != .cmyk)),
                    (.extended(qualified: true), depth == 16 && mode == .rgb), (.extended(qualified: false), false),
                ] {
                    let subject = Subject(colorModel: mode, representation: kind)
                    #expect(
                        (profileCapability(subject, mode: mode, depth: depth, operation: op) == .allowed)
                            == (working || op == .openPreserving))
                }
            }
        }
    }
}

@Test func embeddedProfileNamesDoNotOverrideLinearColorimetry() throws {
    let rgb = try RGBEncoding(
        red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06),
        tone: GrayEncoding(transfer: .gamma(1)))
    let file = try ICCWriter.rgb(rgb, description: "Rec.709 V-Log", copyright: "Test fixture")
    #expect(profileCapability(file, mode: .rgb, depth: 32, operation: .openPreserving) == .allowed)
    for depth in [8, 16, 32] {
        #expect(profileCapability(file, mode: .rgb, depth: depth, operation: .createDocument) == .allowed)
    }
}
