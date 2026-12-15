import Foundation
import PrismColorCore
import Testing
import simd

@Test(arguments: [TransferFunction.vLog, .log(.sLog3)])
func cameraLogsRequireRelativeSceneLight(_ transfer: TransferFunction) throws {
    #expect(throws: ColorError.self) { try GrayEncoding(transfer: transfer) }
    for reference in [LightReference.display, .scene] {
        #expect(throws: ColorError.self) {
            try GrayEncoding(transfer: transfer, reference: reference, referenceWhite: .candelasPerSquareMetre(100))
        }
    }
    let scene = try GrayEncoding(transfer: transfer, reference: .scene)
    let middleGray = transfer.encode(0.18)
    #expect(abs(scene.toD50(middleGray).y - 0.18) < 1e-12)
    let scaled = try GrayEncoding(transfer: transfer, reference: .scene, referenceWhite: .relative(2))
    #expect(abs(scaled.toD50(middleGray).y - 0.36) < 1e-12)
}

@Test func bradfordEncodingMatrixBits() throws {
    let srgb = try sceneSRGB(reference: .display)
    let tone = srgb.tone
    let rec2020 = try RGBEncoding(
        red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046), tone: tone)
    let displayP3 = try RGBEncoding(
        red: .init(0.68, 0.32), green: .init(0.265, 0.690), blue: .init(0.15, 0.06), tone: tone)

    // Column-major Double bit patterns captured from the Bradford path before CAT selection.
    #expect(bits(srgb.toD50) == [
        0x3fdbe81990d9764e, 0x3fcc7a5f98135a93, 0x3f8c822fef8ccac7,
        0x3fd8a5b09f494ef2, 0x3fe6f0e2eb5eb551, 0x3fb8d96607b798aa,
        0x3fc24f53752144c3, 0x3faf0852e9c74099, 0x3fe6d85f2e99e743,
    ])
    #expect(bits(srgb.fromD50) == [
        0x400912d04cefbaf5, 0xbfef51e862104123, 0x3fb26c3a5c6700bf,
        0xbff9e016805b2201, 0x3ffea878084861c9, 0xbfcd4fabd6bba1a8,
        0xbfdf6788134feb88, 0x3fa11e2eb7f8fba3, 0x3ff67df7a0505288,
    ])
    #expect(bits(rec2020.toD50) == [
        0x3fe58d2652b49537, 0x3fd1dbd56deb50ee, 0xbf5fad9d53b17449,
        0x3fc534b6cf3de32b, 0x3fe59c6c0f6a4c12, 0x3f9eb3d3002fba9e,
        0x3fc00197bb56973a, 0x3fa75a939a00b759, 0x3fe97fcce5f76868,
    ])
    #expect(bits(rec2020.fromD50) == [
        0x3ffa5b10652ce8ad, 0xbfe5d8004b079860, 0x3f9e64d299d135ee,
        0xbfd930f26eb69eef, 0x3ffa5c9ec9e4fdcf, 0xbfb01d7153ebd105,
        0xbfce3429172e3884, 0x3f8a3c4feb78ca4c, 0x3ff40fea872ba3d9,
    ])
    #expect(bits(displayP3.toD50) == [
        0x3fe07bda36c169e7, 0x3fcedf4962016bc1, 0xbf5135eb01b658d7,
        0x3fd2afc3c9f1946f, 0x3fe626dcfecae14c, 0x3fa5712e1616539d,
        0x3fc41bf7667dfec9, 0x3fb10a8545a61e1a, 0x3fe9171cc36e8375,
    ])
    #expect(bits(displayP3.fromD50) == [
        0x40033b5bf748e1da, 0xbfeaf37d7e8dc472, 0x3fa8ae6ffaf117d4,
        0xbfefad513bc0e582, 0x3ffcc8105ef6288e, 0xbfb8efa625d9b804,
        0xbfd972f55c01eede, 0x3f906b9602740a23, 0x3ff46252ffd334f9,
    ])
    // Unit-linear conversions expose the matrix by applying it to the three basis vectors.
    #expect(bits(conversionMatrix(try EncodingConversion(from: srgb, to: displayP3))) == [
        0x3fea519bc33a9f6b, 0x3fa0fed47cf6aea9, 0x3f917e1bf11b7ffe,
        0x3fc6b990f315824e, 0x3feef012b8309516, 0x3fb288a37ff74034,
        0x3ca60e5361918a7a, 0xbc74fbeba9b2187b, 0x3fed22fab0783bf9,
    ])
}

@Test func fullAdaptationMatricesAndWhitePoints() {
    #expect(Chromaticity.acesWhite == .init(0.32168, 0.33767)) // ST 2065-1:2021 Table 2.
    #expect(Chromaticity.dciWhite == .init(0.3140, 0.3510)) // RP 431-2:2011 Table A.4, White-2.

    let d65 = Chromaticity.d65.xyz()
    let aces = Chromaticity.acesWhite.xyz()
    // Evaluated independently with exact rational arithmetic on the published decimal inputs.
    let fixtures: [(simd_double3x3, [XYZ])] = [
        (Colorimetry.cat02(from: d65, to: aces), [
            [1.0119593492787886, 0.005771078153540519, -0.000337622089268448],
            [0.008007966657797530, 1.0013620155134944, -0.001046614032335086],
            [-0.015779377662330816, -0.006287243211140926, 0.92758413646559934],
        ]),
        (Colorimetry.cat16(from: d65, to: aces), [
            [1.0028051347201734, 0.001443739579555685, 0.000085716161954803],
            [0.010764969527782777, 0.99821174880355878, -0.003504793400669015],
            [-0.010321747329498528, 0.000382018635506789, 0.9294718371103784],
        ]),
    ]
    // Tiny off-diagonal coefficients use an absolute floor because the Double products cancel.
    for (actual, columns) in fixtures {
        for column in 0..<3 { expectLinear(actual[column], columns[column]) }
        expectLinear(actual * d65, aces)
    }
}

@Test func cat02PublishedWorkedExample() {
    // Fairchild's CIECAM02 worksheet, reproduced in Park's Graphical User Interface for The
    // CIECAM02 Color Appearance Model (2003), Appendix A, case 1. Xc, Yc, Zc are rounded to 0.1.
    let sample = XYZ(19.01, 20, 21.78)
    let full = Colorimetry.cat02(from: [95.05, 100, 108.88], to: [100, 100, 100])
    // A partial CAT mixes the identity and the full CAT by the published degree D = 0.994.
    let partiallyAdapted = sample + 0.994 * (full * sample - sample)
    // Relative XYZ error of 0.05/20 covers rounding to one decimal at the expected value.
    expectLinear(partiallyAdapted, [20, 20, 20], relative: 0.0025)
}

@Test func cat16PublishedWorkedExample() {
    // PNST 1029-2025, Lighting devices, electric light sources. The procedure for calculating
    // color attributes using the CIECAM16 model, Table A.1. Recreate the partial two-step example
    // from two full CATs via equal-energy white, as in Li et al. (2017), Eqs. (21) and (23).
    func partialToEqualEnergy(_ white: XYZ, adaptingLuminance: Double) -> simd_double3x3 {
        let degree = 1 - exp((-adaptingLuminance - 42) / 92) / 3.6 // Li et al. (2017), Appendix A, average surround.
        let full = Colorimetry.cat16(from: white, to: [100, 100, 100])
        return full * degree + matrix_identity_double3x3 * (1 - degree)
    }
    let source = partialToEqualEnergy([109.850, 100, 35.585], adaptingLuminance: 100)
    let destination = partialToEqualEnergy([95.047, 100, 108.883], adaptingLuminance: 200)
    let sample = XYZ(48.900, 43.620, 6.250)
    // 2.5e-6 relative covers rounding by 0.00005 at the smallest published component, 20.5167.
    expectLinear(destination.inverse * (source * sample), [40.3743, 43.6943, 20.5167], relative: 2.5e-6)
}

@Test func sceneEncodingMakesOneDirectAdaptation() throws {
    let sample = XYZ(0.18, -0.09, 1.4)
    // Exact-rational evaluation of the published primaries and full CAT equations, rounded to Double.
    let cat02 = XYZ(0.14369996066758406, -0.053317948072344794, 1.2159229095269073)
    let cat16 = XYZ(0.14851258575029311, -0.044601040259441012, 1.2183282924681611)
    let cases: [(ChromaticAdaptation, ChromaticAdaptation, XYZ)] = [
        (.bradford, .cat02, cat02), (.cat02, .bradford, cat02), (.cat02, .cat02, cat02),
        (.bradford, .cat16, cat16), (.cat16, .bradford, cat16), (.cat16, .cat16, cat16),
        (.cat02, .cat16, cat16), (.cat16, .cat02, cat16),
    ]
    let srgbBradford = try sceneSRGB()
    for (sourceCAT, destinationCAT, expected) in cases {
        let source = try sceneSRGB(adaptation: sourceCAT)
        let destination = try acesCG(adaptation: destinationCAT)
        #expect(source.adaptation == sourceCAT)
        #expect(destination.adaptation == destinationCAT)
        #expect(bits(source.toD50) == bits(srgbBradford.toD50))
        #expect(bits(source.fromD50) == bits(srgbBradford.fromD50))

        let forward = try EncodingConversion(from: source, to: destination)
        let reverse = try EncodingConversion(from: destination, to: source)
        expectLinear(forward.convert(sample), expected)
        // Signed and super-white scene values round-trip within 2e-14 absolute linear units
        // across two Double matrix products and inverses.
        #expect(abs(reverse.convert(forward.convert(sample)) - sample).max() < 2e-14)

        let floatSample = SIMD3<Float>(sample)
        let batched = try #require(forward.convert([floatSample]).first)
        // 1e-6 relative and 1e-7 absolute below 0.1 cover Float rounding and cancellation.
        expectLinear(XYZ(batched), expected, relative: 1e-6, floor: 0.1, absolute: 1e-7)
        let plan = try forward.transformPlan()
        guard case .matrix(let r, let g, let b) = plan.stages[3] else {
            Issue.record("Expected a matrix after the three input transfers.")
            return
        }
        let input = SIMD4(floatSample, 1)
        let planned = SIMD3(simd_dot(r, input), simd_dot(g, input), simd_dot(b, input))
        expectLinear(XYZ(planned), expected, relative: 1e-6, floor: 0.1, absolute: 1e-7)
    }
}

@Test func acesSharedWhiteUsesOnlyPrimaryConversion() throws {
    let tone = try GrayEncoding(white: .acesWhite, transfer: .gamma(1), reference: .scene)
    // SMPTE ST 2065-1:2021 Table 1 (AP0), including the negative blue y coordinate.
    let source = try RGBEncoding(
        red: .init(0.7347, 0.2653), green: .init(0, 1), blue: .init(0.0001, -0.077),
        tone: tone, adaptation: .cat02)
    let conversion = try EncodingConversion(from: source, to: acesCG(adaptation: .cat16))
    let actual = conversionMatrix(conversion)
    // Academy ACEScg specification, Eq. (1), stated to 10 digits. 1e-8 relative above 0.01
    // and 5.1e-11 absolute below it cover the published decimal rounding of TRA1.
    let columns: [XYZ] = [
        [1.4514393161, -0.0765537734, 0.0083161484],
        [-0.2365107469, 1.1762296998, -0.0060324498],
        [-0.2149285693, -0.0996759264, 0.9977163014],
    ]
    for column in 0..<3 {
        expectLinear(actual[column], columns[column], relative: 1e-8, floor: 0.01, absolute: 5.1e-11)
    }
}

@Test func sceneRGBAndGrayAdaptBetweenRGBWhiteAndD50() throws {
    let rgb = try sceneSRGB(adaptation: .cat16)
    let gray = try GrayEncoding(transfer: .gamma(1), reference: .scene)
    let toGray = try EncodingConversion(from: .rgb(rgb), to: .gray(gray))
    let toRGB = try EncodingConversion(from: .gray(gray), to: .rgb(rgb))
    // Exact-rational CAT16 sRGB-to-D50 luminance and the inverse direction's neutral axis.
    expectLinear([toGray.convert(XYZ(0.18, -0.09, 1.4)).x, 0, 0], [0.07762913440247443, 0, 0])
    expectLinear(toRGB.convert(XYZ(0.18, 0, 0)), [0.18, 0.18, 0.18])
}

private func sceneSRGB(
    adaptation: ChromaticAdaptation? = nil, reference: LightReference = .scene
) throws -> RGBEncoding {
    // IEC 61966-2-1 sRGB and ITU-R BT.709 primaries.
    let red = Chromaticity(0.64, 0.33), green = Chromaticity(0.30, 0.60), blue = Chromaticity(0.15, 0.06)
    let tone = try GrayEncoding(transfer: .gamma(1), reference: reference)
    if let adaptation { return try RGBEncoding(red: red, green: green, blue: blue, tone: tone, adaptation: adaptation) }
    return try RGBEncoding(red: red, green: green, blue: blue, tone: tone)
}

private func acesCG(adaptation: ChromaticAdaptation) throws -> RGBEncoding {
    // Academy ACEScg specification, Color space chromaticities table (AP1).
    try RGBEncoding(
        red: .init(0.713, 0.293), green: .init(0.165, 0.830), blue: .init(0.128, 0.044),
        tone: GrayEncoding(white: .acesWhite, transfer: .gamma(1), reference: .scene), adaptation: adaptation)
}

private func bits(_ matrix: simd_double3x3) -> [UInt64] {
    (0..<3).flatMap { column in (0..<3).map { matrix[column][$0].bitPattern } }
}

private func conversionMatrix(_ conversion: EncodingConversion) -> simd_double3x3 {
    simd_double3x3(columns: (
        conversion.convert(XYZ(1, 0, 0)), conversion.convert(XYZ(0, 1, 0)), conversion.convert(XYZ(0, 0, 1))
    ))
}

// Double fixtures allow 2e-12 relative error above 1e-3 and 2e-15 absolute below it,
// covering Double matrix inversion, multiplication and cancellation against exact rational values.
private func expectLinear(
    _ actual: XYZ, _ expected: XYZ, relative: Double = 2e-12, floor: Double = 1e-3, absolute: Double = 2e-15,
    sourceLocation: SourceLocation = #_sourceLocation
) {
    for lane in 0..<3 {
        let magnitude = abs(expected[lane])
        let tolerance = magnitude >= floor ? relative * magnitude : absolute
        #expect(abs(actual[lane] - expected[lane]) <= tolerance, "XYZ/RGB lane \(lane)", sourceLocation: sourceLocation)
    }
}
