import Foundation
import PrismColorCore
import Testing
import simd

@Test func transferDefinitions() throws {
    let curves: [TransferFunction] = [.gamma(2.2), .sRGB, .bt709, .bt2020TwelveBit, .pq, .hlg, .vLog]
    var maximum = 0.0
    var batchMaximum: Float = 0
    for curve in curves {
        let inputs = (0...1000).map { Double($0) / 1000 * (curve == .pq ? 10000 : 1) }
        let codes = inputs.map(curve.encode)
        #expect(zip(codes, codes.dropFirst()).allSatisfy { $0 <= $1 })
        for (x, y) in zip(inputs, codes.map(curve.decode)) {
            maximum = max(maximum, abs(x - y) / (curve == .pq ? 10000 : 1))
        }
        let floats = curve.encode(inputs.map(Float.init))
        batchMaximum = max(batchMaximum, zip(floats, codes).map { abs($0 - Float($1)) }.max() ?? 0)
    }
    print("Transfer round trip normalized max", maximum, "Float encoding vs Double max", batchMaximum)
    #expect(maximum < 6e-8)  // Published rounded V-Log constants at the piece boundary.
    #expect(batchMaximum < 2e-5)
    #expect(abs(TransferFunction.pq.encode(100) - 0.508078421517399) < 1e-12)
    #expect(TransferFunction.pq.decode(1) == 10000)
    #expect(TransferFunction.sRGB.decode(0.04045) == 0.04045 / 12.92)
    #expect(TransferFunction.sRGB.encode(0.0031308) == 12.92 * 0.0031308)
    let scene = TransferFunction.hlg.decode(0.75)
    let white = HLGDisplay.display(.init(repeating: scene), peak: 1000, gamma: 1.2)
    #expect(abs(white.y - 203) < 0.2)
    #expect(abs(HLGDisplay.scene(white, peak: 1000, gamma: 1.2).y - scene) < 1e-12)
    #expect(abs(TransferFunction.vLog.encode(0.18) - 0.42331145) < 1e-7)
    for (i, p) in [[2.0], [2, 1, 0], [2, 1, 0, 0.25], [2, 1, 0, 0.25, 0.25], [2, 1, 0, 0.25, 0.25, 0.125, 0.125]]
        .enumerated()
    {
        let curve = TransferFunction.parametric(try ParametricCurve(type: i, parameters: p))
        for x in [0.125, 0.25, 0.5, 1] { #expect(abs(curve.encode(curve.decode(x)) - x) < 1e-12) }
    }
}

@Test func primaryMatricesAndConversions() throws {
    let tone = try GrayEncoding(transfer: .gamma(1))
    // Native D65 matrices: IEC 61966-2-1, SMPTE EG 432-1 (P3-D65), Adobe RGB (1998).
    let cases: [([Chromaticity], [XYZ])] = [
        (
            [.init(0.64, 0.33), .init(0.30, 0.60), .init(0.15, 0.06)],
            [[0.412391, 0.212639, 0.019331], [0.357584, 0.715169, 0.119195], [0.180481, 0.072192, 0.950532]]
        ),
        (
            [.init(0.68, 0.32), .init(0.265, 0.69), .init(0.15, 0.06)],
            [[0.486571, 0.228975, 0], [0.265668, 0.691739, 0.045113], [0.198217, 0.079287, 1.043944]]
        ),
        (
            [.init(0.64, 0.33), .init(0.21, 0.71), .init(0.15, 0.06)],
            [[0.576669, 0.297345, 0.027031], [0.185558, 0.627364, 0.070689], [0.188229, 0.075291, 0.991338]]
        ),
    ]
    var encodings = [RGBEncoding]()
    var worst = 0.0
    for (points, columns) in cases {
        let enc = try RGBEncoding(red: points[0], green: points[1], blue: points[2], tone: tone)
        let undo = Colorimetry.bradford(from: Colorimetry.d50, to: tone.white.xyz())
        for i in 0..<3 { worst = max(worst, abs(undo * enc.toD50[i] - columns[i]).max()) }
        encodings.append(enc)
    }
    let conversion = try EncodingConversion(from: encodings[0], to: encodings[1])
    let expected = XYZ(0.822462, 0.033194, 0.017083)
    let result = conversion.convert(XYZ(1, 0, 0))
    print("Matrix max", worst, "linear red max", abs(result - expected).max())
    #expect(worst < 1e-6)
    #expect(abs(result - expected).max() < 1e-6)
    #expect(abs(XYZ(conversion.convert([SIMD3<Float>(1, 0, 0)])[0]) - expected).max() < 1e-6)
    let xyz = XYZ(0.02, 0.004, 0.8)
    #expect(abs(Colorimetry.xyz(Colorimetry.lab(xyz)) - xyz).max() < 1e-14)
    #expect(abs(Colorimetry.deltaE2000([50, 2.6772, -79.7751], [50, 0, -82.7485]) - 2.0425) < 0.0001)
}

@Test func writerAndBounds() throws {
    let gray = try GrayEncoding(transfer: .gamma(2.2))
    func make() throws -> ICCProfile { try ICCWriter.gray(gray, description: "Prism γ", copyright: "Owner") }
    let p = try make()
    #expect(p.digest == "485e79fac1c6ce6d779767bd30edcc408795272dc8ba44cf96fe2b6767ad99fb")
    #expect(p.bytes == (try make()).bytes)
    #expect(p.description == "Prism γ" && p.copyright == "Owner" && p.colorModel == .gray)
    #expect(p.toneCurves["kTRC"] != nil && p.chad?.count == 9)
    var tail = p.bytes
    tail.append(1)
    #expect(try ICCProfile(bytes: tail).digest != p.digest)
    for offset in [0, 36, 128, 136, 140] {
        var corrupt = p.bytes
        corrupt.replaceSubrange(offset..<offset + 4, with: repeatElement(UInt8.max, count: 4))
        #expect(throws: ColorError.self) { try ICCProfile(bytes: corrupt) }
    }
}

@Test func independentICCChannelsAndSharedTags() throws {
    let srgb = try RGBEncoding(
        red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06),
        tone: GrayEncoding(transfer: .gamma(1)))
    let curves: [ToneCurve] = [.identity, .gamma(2.25), .sampled([0, 17000, 65535])]
    let profile = try ICCWriter.rgb(
        srgb, red: curves[0], green: curves[1], blue: curves[2], description: "RGB test", copyright: "Prism")
    let parsed = try ICCProfile(bytes: profile.bytes)
    #expect(parsed.toneCurves == Dictionary(uniqueKeysWithValues: zip(["rTRC", "gTRC", "bTRC"], curves)))
    #expect(parsed.version == 0x0440_0000 && parsed.pcs == "XYZ " && parsed.intent == .relativeColorimetric)
    #expect(profile.digest == "ff4b8e41ac58a7fdf9b2957f13410a526b74d798a9f4f218fe854d3e3d3a5905")
    var bytes = profile.bytes
    let r = try #require(tagRow("rTRC", in: bytes, count: profile.tagSignatures.count))
    let b = try #require(tagRow("bTRC", in: bytes, count: profile.tagSignatures.count))
    bytes.replaceSubrange(r + 4..<r + 12, with: bytes[b + 4..<b + 12])
    #expect(try ICCProfile(bytes: bytes).toneCurves["rTRC"] == curves[2])
    let offset = bytes[b + 4..<b + 8].reduce(0) { ($0 << 8) + Int($1) }
    bytes.replaceSubrange(offset + 8..<offset + 12, with: [255, 255, 255, 255])
    #expect(throws: ColorError.self) { try ICCProfile(bytes: bytes) }
}

@Test func absolutePQReferenceWhiteAndRange() throws {
    func encoding(_ transfer: TransferFunction, _ range: ClosedRange<Double>, _ white: ReferenceWhite) throws
        -> RGBEncoding
    {
        try RGBEncoding(
            red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046),
            tone: GrayEncoding(transfer: transfer, range: range, referenceWhite: white))
    }
    let pq = try encoding(.pq, 64...940, .candelasPerSquareMetre(203))
    let linear = try encoding(.gamma(1), 0...1, .candelasPerSquareMetre(100))
    let convert = try EncodingConversion(from: pq, to: linear)
    let value = convert.convert(XYZ(repeating: 64 + 876 * 0.508078421517399))
    print("PQ range conversion residual",abs(value-1).max())
    #expect(abs(value - 1).max() < 1e-12)
    #expect(throws: ColorError.self) { try EncodingConversion(from: pq, to: encoding(.hlg, 0...1, .relative(1))) }
    #expect(throws: ColorError.self) { try LookupTable(grid: [Int.max, Int.max], outputs: 4, data: Data()) }
}

@Test func bradfordAndReferenceResiduals() throws {
    // ICC Technical Note 02-2003 uses this tabulated D65 (slightly different from rounded xy).
    let m = Colorimetry.bradford(from: [0.9504, 1, 1.0889], to: Colorimetry.d50)
    let expected = simd_double3x3(rows: [
        [1.04790738171017, 0.0229333845542104, -0.0502016347980104],
        [0.0296059594177168, 0.990456039910785, -0.01707552919587],
        [-0.00924679432678241, 0.0150626801401488, 0.751791232609078],
    ])
    let residual = (0..<3).map { abs(m[$0] - expected[$0]).max() }.max() ?? 0
    print("Bradford published matrix residual", residual)
    #expect(residual < 1e-14)
    let hlg = TransferFunction.hlg.decode(0.75)
    let display = HLGDisplay.display(.init(repeating: hlg), peak: 1000, gamma: 1.2)
    let xyz = XYZ(0.02, 0.004, 0.8)
    print(
        "PQ100", abs(TransferFunction.pq.encode(100) - 0.508078421517399),
        "VLog18", abs(TransferFunction.vLog.encode(0.18) - 0.42331145),
        "HLG203", abs(display.y - 203), "HLG inverse", abs(HLGDisplay.scene(display, peak: 1000, gamma: 1.2).y - hlg),
        "Lab round trip", abs(Colorimetry.xyz(Colorimetry.lab(xyz)) - xyz).max(),
        "ΔE00 reference", abs(Colorimetry.deltaE2000([50, 2.6772, -79.7751], [50, 0, -82.7485]) - 2.0425))
}

@Test func optionalTagInspectionUsesDeclaredTagBounds() throws {
    let gray = try ICCWriter.gray(GrayEncoding(transfer: .gamma(1)), description: "Prism", copyright: "Prism")
    var bytes = gray.bytes
    func rename(_ old: String, _ new: String) throws -> Int {
        let row = try #require(tagRow(old, in: bytes, count: gray.tagSignatures.count))
        bytes.replaceSubrange(row..<row + 4, with: new.utf8)
        return bytes[row + 4..<row + 8].reduce(0) { ($0 << 8) + Int($1) }
    }
    _ = try rename("wtpt", "lumi")
    let offset = try rename("kTRC", "cicp")
    bytes.replaceSubrange(offset..<offset + 4, with: "cicp".utf8)
    bytes.replaceSubrange(offset + 8..<offset + 12, with: [9, 16, 0, 1])
    _ = try rename("desc", "A2B1")
    _ = try rename("cprt", "B2A0")
    let parsed = try ICCProfile(bytes: bytes)
    #expect(parsed.cicp == [9, 16, 0, 1] && parsed.luminance == gray.whitePoint)
    #expect(parsed.deviceToPCSTags == ["A2B1"] && parsed.pcsToDeviceTags == ["B2A0"])
}

@Test func grayConversions() throws {
    let g = try GrayEncoding(transfer: .gamma(1))
    let rgb = try RGBEncoding(red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06), tone: g)
    let toGray = try EncodingConversion(from: .rgb(rgb), to: .gray(g))
    let gray = try toGray.convert([Float(1), 0, 0])
    #expect(gray == [Float(rgb.toD50[0].y)])
    let fromGray = try EncodingConversion(from: .gray(g), to: .rgb(rgb))
    let trip = try fromGray.convert(gray)
    print("Gray to RGB channel residual",trip.map { abs($0-gray[0]) }.max() ?? 0)
    #expect(trip.count == 3 && trip.allSatisfy { abs($0 - gray[0]) < 1e-7 })
    #expect(try fromGray.transformPlan().inputs == 1)
    #expect(try toGray.transformPlan().outputs == 1)
}

/// The offset of a signature's row in an ICC tag table of `count` rows.
func tagRow(_ name: String, in bytes: Data, count: Int) -> Int? {
    let signature = Data(name.utf8)
    for index in 0..<count {
        let row = 132 + 12 * index
        if bytes[row..<row + 4] == signature { return row }
    }
    return nil
}
