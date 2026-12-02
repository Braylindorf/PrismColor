import PrismColorCore
import Testing

@Test func profileShapersCoverICCCurveTypes() throws {
    let curves: [(String, ToneCurve)] = [
        ("identity", .identity),
        ("legacy gamma", .gamma(1.8)),
        ("parametric 0", .parametric(try .init(type: 0, parameters: [2.2]))),
        ("parametric 1", .parametric(try .init(type: 1, parameters: [2, 0.875, 0.125]))),
        ("parametric 2", .parametric(try .init(type: 2, parameters: [2, 0.875, 0.125, 0.125]))),
        ("parametric 3", .parametric(try .init(type: 3, parameters: [2, 1, 0, 0.51, 0.5]))),
        ("parametric 4", .parametric(try .init(type: 4, parameters: [2, 1, 0, 0.5, 0.5, 0.125, 0.05]))),
        ("sampled", .sampled([0, 256, 10000, 30000, 65535])),
        ("decreasing sampled", .sampled([65535, 30000, 10000, 256, 0])),
    ]
    let codes = (0...65535).map(UInt16.init)
    for (name, curve) in curves {
        let profile = try ICCWriter.gray(white: .d65, curve: curve, description: name, copyright: "")
        let transfer = try ProfileTransferCurves.resolve(profile).get()
        let decoded = try transfer.decode(codes)
        #expect(decoded == (try transfer.decodeTable(channel: 0, depth: .uInt16)))
        #expect(zip(decoded, decoded.dropFirst()).allSatisfy(decoded[0] < decoded[65535] ? (<=) : (>=)), "\(name)")
        let encoded = try transfer.encode16(decoded)
        let error = zip(codes, encoded).map { abs(Int($0) - Int($1)) }.max()
        #expect(error ?? 65535 <= 1, "\(name) maximum error \(String(describing: error))")
        #expect(try transfer.plan(.decode).outputs == 1)
        #expect(try transfer.plan(.encode).outputs == 1)
    }
}

@Test func profileShaperPlateauAndInvalidInputs() throws {
    let curve = ToneCurve.parametric(try .init(type: 1, parameters: [2, 1, -0.25]))
    let profile = try ICCWriter.gray(white: .d65, curve: curve, description: "Cutoff", copyright: "")
    let transfer = try ProfileTransferCurves.resolve(profile).get()
    #expect(try transfer.decode(0.125, channel: 0) == 0)
    #expect(try transfer.encode(0, channel: 0) == 0.25)
    #expect(throws: ColorError.self) { try transfer.decode(0, channel: 1) }

    let irregular = try ICCWriter.gray(white: .d65, curve: .sampled([0, 50000, 40000, 65535]),
                                       description: "Nonmonotone", copyright: "")
    guard case .failure(.nonMonotone(channel: 0)) = ProfileTransferCurves.resolve(irregular) else {
        Issue.record("Expected typed rejection of nonmonotone curve")
        return
    }
}
