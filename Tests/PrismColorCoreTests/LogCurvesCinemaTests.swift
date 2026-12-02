import Foundation
import Metal
import Testing
@testable import PrismColorCore

// Accuracy budgets follow docs/video.md "Accuracy budgets": encoded signals in code values at the stated bit
// depth, scene-linear values as relative error above a floor and absolute error below it. S-Log3 and LogC3
// documents count in 10-bit code values and LogC4 in 12-bit; ACEScct (32-bit float) and DaVinci Intermediate
// (six-decimal table) name no integer depth, so their budgets are stated at 12 bits.

/// A curve with its documented breakpoints (code side and linear side) and the depth its budgets use.
private struct Case: CustomStringConvertible {
    let curve: LogCurve
    let bits: Int
    let linearCut: Double
    let codeCut: Double
    var description: String { "\(curve)" }
    var scale: Double { Double((1 << bits) - 1) }
}

private let logC3Indices = [160, 200, 250, 320, 400, 500, 640, 800, 1000, 1280, 1600]

private let cases: [Case] = {
    // LogC4 breakpoints are the specification's t (Eq. 2c) and E' = 0 (Eq. 3).
    let a4 = (pow(2.0, 18) - 16) / 117.45, b4 = (1023.0 - 95) / 1023, c4 = 95.0 / 1023
    var list = [
        Case(curve: .sLog3, bits: 10, linearCut: 0.01125000, codeCut: 171.2102946929 / 1023),
        Case(curve: .logC4, bits: 12, linearCut: (pow(2.0, 14 * (-c4 / b4) + 6) - 64) / a4, codeCut: 0),
        Case(curve: .acesCCT, bits: 12, linearCut: 0.0078125, codeCut: 0.155251141552511),
        Case(curve: .davinciIntermediate, bits: 12, linearCut: 0.00262409, codeCut: 0.02740668),
    ]
    for ei in logC3Indices {
        let p = LogC3ExposureIndex(ei)!.parameters
        list.append(Case(curve: .logC3(LogC3ExposureIndex(ei)!), bits: 10, linearCut: p.cut, codeCut: p.e * p.cut + p.f))
    }
    return list
}()

/// Code values from below black to above white.
private let codes: [Double] = stride(from: -0.25, through: 1.25, by: 1.0 / 2048).map { $0 }
/// Linear values in increasing order: negatives, zero, a dense run through the toes, then log spacing from
/// just above the toe run up to 0.18 · 2^12.
private let linears: [Double] =
    [-0.05, -0.01, -0.001, 0] + (1...300).map { Double($0) / 10000 }
    + stride(from: -2.5, through: 12, by: 1.0 / 16).map { 0.18 * exp2($0) }

/// Scene-linear comparison: relative error above `floor`, absolute error (scaled to the floor) below it.
private func linearError(_ actual: Double, _ expected: Double, floor: Double) -> Double {
    abs(actual - expected) / max(abs(expected), floor)
}

// MARK: - Values the documents tabulate

@Test func sLog3DocumentValues() {
    // Sony technical summary, Appendix table "S-Log3 10bit code values (18%, 90%)": 0% black 95, 18% grey 420,
    // 90% white 598. The table gives whole code values, so the budget is their rounding, 0.5 code value; the
    // computed value must also round to the tabulated one.
    let curve = LogCurve.sLog3
    for (reflection, cv) in [(0.0, 95.0), (0.18, 420.0), (0.9, 598.0)] {
        let code = curve.encode(reflection) * 1023
        #expect(abs(code - cv) <= 0.5 && code.rounded() == cv, "\(reflection) → \(code)")
        #expect(linearError(curve.decode(cv / 1023), reflection, floor: 0.01) <= 0.004)
    }
    // Black and 18% grey are exact in the formula (log10(1) = 0), to 1e-9 code values.
    #expect(abs(curve.encode(0) * 1023 - 95) < 1e-9 && abs(curve.encode(0.18) * 1023 - 420) < 1e-9)
    // The breakpoint pair from the Appendix formula: in = 0.01125000 ↔ 171.2102946929 / 1023, within 1e-6 CV.
    #expect(abs(curve.encode(0.01125) * 1023 - 171.2102946929) < 1e-6)
}

@Test func logC3AcceptsExactlyTabulatedIndices() {
    // ALEXA Log C Curve – Usage in VFX, Appendix: parameter tables list EI 160 through 1600. The black and
    // clipping table also lists EI 2000, 2560 and 3200, but the document states that EI above 1600 cannot be
    // expressed in the formula, so those have no parameters.
    for ei in logC3Indices { #expect(LogC3ExposureIndex(ei)?.value == ei) }
    for ei in [0, -800, 100, 150, 180, 700, 801, 1500, 1700, 2000, 2560, 3200, 6400] {
        #expect(LogC3ExposureIndex(ei) == nil, "EI \(ei)")
    }
}

@Test func logC3DocumentValues() {
    // "e*cut+f" column of the exposure-value table, given to six decimals: our breakpoint must match it within
    // the column's rounding plus the rounding of e, cut and f (|cut|·0.5e-6 + |e|·0.5e-6 + 0.5e-6 < 1e-5).
    let column: [Int: Double] = [
        160: 0.125266, 200: 0.128643, 250: 0.132021, 320: 0.135761, 400: 0.139142, 500: 0.142526,
        640: 0.146271, 800: 0.149658, 1000: 0.153047, 1280: 0.156799, 1600: 0.160192,
    ]
    // Appendix table "Black / Clipping Level" (four decimals) and the sensor-signal parameter table's a and b.
    // Both tables share c and d, so a sensor signal x_s is the exposure value (a_s·x_s + b_s − b_e) / a_e.
    let clipping: [Int: Double] = [
        160: 0.8128, 200: 0.8341, 250: 0.8549, 320: 0.8773, 400: 0.8968, 500: 0.9158, 640: 0.9362,
        800: 0.9539, 1000: 0.9711, 1280: 0.9895, 1600: 1.0000,
    ]
    let sensor: [Int: (a: Double, b: Double)] = [
        160: (40.0, -0.076072), 200: (50.0, -0.118740), 250: (62.5, -0.171260), 320: (80.0, -0.243808),
        400: (100.0, -0.325820), 500: (125.0, -0.427461), 640: (160.0, -0.568709), 800: (200.0, -0.729169),
        1000: (250.0, -0.928805), 1280: (320.0, -1.207168), 1600: (400.0, -1.524256),
    ]
    for ei in logC3Indices {
        let index = LogC3ExposureIndex(ei)!, p = index.parameters, curve = LogCurve.logC3(index)
        #expect(abs(p.e * p.cut + p.f - column[ei]!) < 1e-5, "EI \(ei) breakpoint")
        // "Each curve maps the sensor signal corresponding to 18% gray to the Log C value of 0.391, which is
        // 400/1023." Six-decimal parameters put the formula within 0.0003 CV; budget 0.001 CV at 10 bits.
        #expect(abs(curve.encode(0.18) * 1023 - 400) < 0.001, "EI \(ei) gray \(curve.encode(0.18) * 1023)")
        // Black (zero exposure) is 0.0928 at every EI; a four-decimal table value, so 0.00005 plus 1e-6.
        #expect(abs(curve.encode(0) - 0.0928) < 0.000051, "EI \(ei) black")
        // Sensor saturation. The document notes that at EI 1600 the formula rises "just above 1.0" where the
        // camera clips to 1.0; this curve does not clip, so EI 1600 is checked to land just above 1.0.
        let saturation = (sensor[ei]!.a + sensor[ei]!.b - p.b) / p.a
        let clip = curve.encode(saturation)
        if ei == 1600 {
            #expect(clip > 1 && clip < 1.01, "EI 1600 saturation \(clip)")
        } else {
            #expect(abs(clip - clipping[ei]!) < 0.000051, "EI \(ei) clipping \(clip)")
        }
        #expect(linearError(curve.decode(curve.encode(0.18)), 0.18, floor: 0.01) < 1e-12)
    }
}

@Test func logC4DocumentValues() {
    // ARRI LogC4 specification, Appendix B (four decimals; neutral rows, whose AWG4 → AP0 matrix rows sum to 1
    // within 1e-6): relative scene linear 0 → 0.0929, 0.18 → 0.2784; LogC4 0 → −0.0181; LogC4 1 → 469.80.
    let curve = LogCurve.logC4
    #expect(abs(curve.encode(0) - 0.0929) < 0.000051)
    #expect(abs(curve.encode(0.18) - 0.2784) < 0.000051)
    #expect(abs(curve.decode(0) - -0.0181) < 0.000051)
    #expect(abs(curve.decode(1) - 469.80) < 0.0051)
    // Appendix D, "ARRI LogC4 Signal (1/3 Stops)", from −6 1/3 to +11 1/3 stops about 18% gray: the 10-bit
    // Full and 12-bit Full code values and the IRE (signal percent) column. Whole code values carry 0.5 CV of
    // rounding and IRE two decimals carry 0.005%. The table is slightly coarser than its printed precision and
    // the document does not say how it was computed: the −2 stop row gives 742 at 12 bits where the equation
    // gives 741.495 (0.505 CV), though that row's 10-bit value (185) and IRE (18.11%) agree with 741.495, and
    // four IRE entries sit up to 0.0056% from the equation. The budgets are therefore 0.5 CV at 10 bits,
    // 0.51 CV at 12 bits and 0.006% IRE (0.25 CV at 12 bits).
    let tenBitFull: [Double] = [
        102, 104, 106, 109, 112, 116, 121, 127, 133, 141, 150, 161, 172, 185, 199, 215, 231, 248, 266, 285, 304,
        324, 344, 365, 386, 407, 428, 450, 471, 493, 515, 537, 559, 581, 603, 625, 647, 669, 691, 713, 735, 757,
        779, 801, 823, 845, 867, 889, 911, 934, 956, 978, 1000, 1022,
    ]
    let twelveBitFull: [Double] = [
        409, 416, 425, 436, 449, 465, 484, 507, 534, 566, 602, 643, 690, 742, 798, 859, 924, 993, 1065, 1140,
        1217, 1297, 1378, 1461, 1544, 1629, 1714, 1800, 1887, 1974, 2061, 2149, 2236, 2324, 2412, 2500, 2588,
        2676, 2765, 2853, 2941, 3030, 3118, 3206, 3295, 3383, 3472, 3560, 3648, 3737, 3825, 3914, 4002, 4091,
    ]
    let ire: [Double] = [
        9.99, 10.16, 10.38, 10.64, 10.96, 11.35, 11.82, 12.38, 13.04, 13.81, 14.70, 15.71, 16.85, 18.11, 19.49,
        20.97, 22.56, 24.25, 26.01, 27.84, 29.73, 31.67, 33.65, 35.67, 37.72, 39.78, 41.87, 43.97, 46.08, 48.20,
        50.33, 52.47, 54.61, 56.75, 58.90, 61.05, 63.21, 65.36, 67.51, 69.67, 71.83, 73.98, 76.14, 78.30, 80.46,
        82.62, 84.78, 86.94, 89.10, 91.26, 93.41, 95.57, 97.73, 99.89,
    ]
    #expect(tenBitFull.count == 54 && twelveBitFull.count == 54 && ire.count == 54)
    for i in 0..<54 {
        let stops = Double(i - 19) / 3
        let code = curve.encode(0.18 * exp2(stops))
        #expect(abs(code * 1023 - tenBitFull[i]) <= 0.5, "\(stops) stops → \(code * 1023), table \(tenBitFull[i])")
        #expect(abs(code * 4095 - twelveBitFull[i]) <= 0.51, "\(stops) stops → \(code * 4095), table \(twelveBitFull[i])")
        #expect(abs(code * 100 - ire[i]) <= 0.006, "\(stops) stops → \(code * 100)%, table \(ire[i])")
    }
}

@Test func acesCCTDocumentValues() {
    // S-2016-001: X_break = 0.0078125 encodes to Y_break = 0.155251141552511 (both 15 significant digits), and
    // "the ACEScct value of 1.0 corresponds to an ACES value of ~222". Budget 1e-9 CV at 12 bits for the break.
    let curve = LogCurve.acesCCT
    #expect(abs(curve.encode(0.0078125) - 0.155251141552511) * 4095 < 1e-9)
    #expect(abs(curve.decode(0.155251141552511) - 0.0078125) < 1e-15)
    #expect(curve.decode(1) >= 222 && curve.decode(1) < 223)
    #expect(abs(curve.encode(0.18) - (log2(0.18) + 9.72) / 17.52) < 1e-15)
}

@Test func davinciIntermediateDocumentValues() {
    // DaVinci Wide Gamut Intermediate, "Mapping Values" table (six decimals). The budget is the table's rounding
    // (5e-7) plus the effect of DI_C's eight-decimal rounding at 100.0 (1e-8 × log2 term < 5e-7): 1e-6, or
    // 0.004 code values at 12 bits. "Middle (18%) grey is mapped to 0.336043."
    let curve = LogCurve.davinciIntermediate
    let table: [(Double, Double)] = [
        (-0.01, -0.104443), (0, 0), (0.18, 0.336043), (1, 0.513837), (10, 0.756599), (40, 0.903125), (100, 1),
    ]
    for (linear, code) in table {
        #expect(abs(curve.encode(linear) - code) <= 1e-6, "\(linear) → \(curve.encode(linear))")
        #expect(abs(curve.encode(curve.decode(code)) - code) < 1e-12)
    }
    // DI_LIN_CUT · DI_M and DI_LOG_CUT agree to the rounding of DI_LIN_CUT's eight decimals scaled by DI_M
    // (5e-9 × 10.44 ≈ 5.2e-8) plus DI_LOG_CUT's own (5e-9).
    #expect(abs(0.00262409 * 10.44426855 - 0.02740668) < 6e-8)
}

// MARK: - Shape

@Test(arguments: cases) private func continuousAtBreakpoints(_ c: Case) {
    // Each side of each breakpoint, one ulp apart. Budgets are code values at the curve's depth. LogC3's
    // six-decimal parameters leave a step of up to 0.00087 CV at EI 160 and DaVinci Intermediate's eight-decimal
    // parameters about 1e-6 CV; budget 0.001 CV. Decoding is checked in the code domain by scaling the linear
    // step with the encoding slope at the breakpoint.
    let curve = c.curve, x = c.linearCut, y = c.codeCut
    let encodeStep = abs(curve.encode(x.nextUp) - curve.encode(x.nextDown)) * c.scale
    // One-sided slope on the logarithmic side, so the step itself does not enter it.
    let h = max(abs(x), 1e-3) * 1e-6
    let slope = abs(curve.encode(x + 2 * h) - curve.encode(x + h)) / h
    let decodeStep = abs(curve.decode(y.nextUp) - curve.decode(y.nextDown)) * slope * c.scale
    #expect(encodeStep < 0.001, "\(c) encode step \(encodeStep) CV")
    #expect(decodeStep < 0.001, "\(c) decode step \(decodeStep) CV")
    // The two directions break at the same point: encode(linear cut) is the code cut.
    #expect(abs(curve.encode(x) - y) * c.scale < 0.001, "\(c) cut pair")
}

@Test(arguments: cases) private func roundTripsBelowBlackAndAboveWhite(_ c: Case) {
    // Double: 1e-9 CV in the code domain, and 1e-10 relative above 1e-3 (absolute below) in the linear domain.
    // Float: 0.005 CV and 2e-5 relative above 1e-3 — single precision rounds the code value to ~6e-8, and the
    // exponentials amplify that by the log slope (up to ~13 for LogC4 at 2^12).
    let curve = c.curve
    var worstCode = 0.0, worstLinear = 0.0, worstFloatCode = 0.0, worstFloatLinear = 0.0
    for y in codes {
        worstCode = max(worstCode, abs(curve.encode(curve.decode(y)) - y) * c.scale)
        let f = curve.encode(curve.decode([Float(y)]))[0]
        worstFloatCode = max(worstFloatCode, abs(Double(f) - Double(Float(y))) * c.scale)
    }
    for x in linears {
        worstLinear = max(worstLinear, linearError(curve.decode(curve.encode(x)), x, floor: 1e-3))
        let f = curve.decode(curve.encode([Float(x)]))[0]
        worstFloatLinear = max(worstFloatLinear, linearError(Double(f), Double(Float(x)), floor: 1e-3))
    }
    print("\(c) round trip: code \(worstCode) CV, linear \(worstLinear), Float code \(worstFloatCode) CV, Float linear \(worstFloatLinear)")
    #expect(worstCode < 1e-9 && worstLinear < 1e-10)
    #expect(worstFloatCode < 0.005 && worstFloatLinear < 2e-5)
}

@Test(arguments: cases) private func floatAgreesWithDouble(_ c: Case) {
    // Encoding: 0.005 CV. Decoding: 2e-5 relative above 1e-3, absolute below. Same reasoning as the round trip.
    let curve = c.curve
    let encoded = curve.encode(linears.map(Float.init)), decoded = curve.decode(codes.map(Float.init))
    var worstCode = 0.0, worstLinear = 0.0
    for (x, f) in zip(linears, encoded) {
        worstCode = max(worstCode, abs(Double(f) - curve.encode(Double(Float(x)))) * c.scale)
    }
    for (y, f) in zip(codes, decoded) {
        worstLinear = max(worstLinear, linearError(Double(f), curve.decode(Double(Float(y))), floor: 1e-3))
    }
    print("\(c) Float vs Double: encode \(worstCode) CV, decode \(worstLinear)")
    #expect(worstCode < 0.005 && worstLinear < 2e-5)
}

@Test(arguments: cases) private func monotonic(_ c: Case) {
    let curve = c.curve
    let decoded = codes.map { curve.decode($0) }
    #expect(zip(decoded, decoded.dropFirst()).allSatisfy { $0 < $1 }, "\(c) decode")
    #expect(zip(linears, linears.dropFirst()).allSatisfy { $0 < $1 })
    let encoded = linears.map { curve.encode($0) }
    #expect(zip(encoded, encoded.dropFirst()).allSatisfy { $0 < $1 }, "\(c) encode")
}

// MARK: - Frozen fixtures

/// Literal inputs and outputs of `.v1` in both directions, recorded from this implementation. A change to any
/// of these numbers is a behavior change and needs a new `VideoBehaviorVersion` (docs/development.md rule 4). Inputs
/// cover below black, the toe, mid gray, white and beyond. Budget 1e-13 relative (1e-13 absolute below 1),
/// which leaves room only for libm last-bit differences.
@Test func frozenFixtures() {
    let fixtures: [(LogCurve, encode: [(Double, Double)], decode: [(Double, Double)])] = [
        (.sLog3,
         [(-0.01, 0.02664468800443142), (0.0, 0.09286412512218964), (0.005, 0.12597384368106876), (0.18, 0.41055718475073316), (1.0, 0.5960273436901234), (10.0, 0.8506543935598017), (100.0, 1.106175258635127)],
         [(-0.05, -0.021574349064328945), (0.0, -0.01402369593644372), (0.1, 0.0010776103193267297), (0.391, 0.14931071865604248), (0.5, 0.4152633917647167), (1.0, 38.42093433720254), (1.1, 94.58877925753886)]),
        (.logC4,
         [(-0.01, 0.052778017073297455), (0.0, 0.09286412512218964), (0.005, 0.10788865969709344), (0.18, 0.2783958365482653), (1.0, 0.42751936483530617), (10.0, 0.6403898462614473), (100.0, 0.8553946933762028)],
         [(-0.05, -0.023736856550440763), (0.0, -0.01805699611991131), (0.1, 0.002274728220414109), (0.391, 0.667333220069328), (0.5, 2.2049630828737086), (1.0, 469.8), (1.1, 1369.3539767713073)]),
        (.acesCCT,
         [(-0.01, -0.03249684322070952), (0.0, 0.0729055341958355), (0.005, 0.12560672290410801), (0.18, 0.4135884024924423), (1.0, 0.5547945205479452), (10.0, 0.7444022885209682), (100.0, 0.9340100564939913)],
         [(-0.05, -0.011660603603856), (0.0, -0.006916877586898862), (0.1, 0.002570574447015414), (0.391, 0.13681705628643342), (0.5, 0.5140569133280329), (1.0, 222.8609442038076), (1.1, 750.6517796808758)]),
        (.davinciIntermediate,
         [(-0.01, -0.10444268550000001), (0.0, 0.0), (0.005, 0.049697571544029866), (0.18, 0.33604327238485526), (1.0, 0.5138374411162252), (10.0, 0.7565989827548953), (100.0, 0.9999999870168722)],
         [(-0.05, -0.004787314665515758), (0.0, 0.0), (0.1, 0.012614733812901985), (0.391, 0.30779848540797755), (0.5, 0.8764166757579556), (1.0, 100.00001227942333), (1.1, 257.48043456526455)]),
        (.logC3(LogC3ExposureIndex(160)!),
         [(-0.01, 0.03435762999999999), (0.0, 0.092778), (0.005, 0.121988185), (0.18, 0.3910065679678751), (1.0, 0.5840245029676747), (10.0, 0.8515540990738562), (100.0, 1.1204383849552622)],
         [(-0.05, -0.02443976304840247), (0.0, -0.015881104484617267), (0.1, 0.0012362126429531354), (0.391, 0.17998907032588216), (0.5, 0.47976816993433913), (1.0, 35.66321396580064), (1.1, 83.94968164378062)]),
        (.logC3(LogC3ExposureIndex(200)!),
         [(-0.01, 0.03501935), (0.0, 0.092782), (0.005, 0.121663325), (0.18, 0.3910069502413206), (1.0, 0.5821631491333314), (10.0, 0.8467469562447979), (100.0, 1.112610667882303)],
         [(-0.05, -0.02471874126273639), (0.0, -0.016062628705573585), (0.1, 0.0012495964087520226), (0.391, 0.1799883414432018), (0.5, 0.4840288327933929), (1.0, 37.71932309586313), (1.1, 89.65733241731299)]),
        (.logC3(LogC3ExposureIndex(250)!),
         [(-0.01, 0.035681059999999994), (0.0, 0.092786), (0.005, 0.12133846999999999), (0.18, 0.3910067820785644), (1.0, 0.580302702808957), (10.0, 0.8419408084361217), (100.0, 1.1047839503552572)],
         [(-0.05, -0.02500414149809106), (0.0, -0.01624833158042019), (0.1, 0.0012632882549215554), (0.391, 0.17998853181906738), (0.5, 0.4884109901302663), (1.0, 39.9450437001841), (1.1, 95.8972412836022)]),
        (.logC3(LogC3ExposureIndex(320)!),
         [(-0.01, 0.03641368), (0.0, 0.092791), (0.005, 0.12097966), (0.18, 0.3910069298641433), (1.0, 0.5782465098528166), (10.0, 0.836625858333361), (100.0, 1.0961273305047599)],
         [(-0.05, -0.02532773817556422), (0.0, -0.01645892355294647), (0.1, 0.0012787056922890282), (0.391, 0.1799881768512548), (0.5, 0.49340254066579964), (1.0, 42.6261380549331), (1.1, 103.49469686236493)]),
        (.logC3(LogC3ExposureIndex(400)!),
         [(-0.01, 0.0370754), (0.0, 0.092795), (0.005, 0.1206548), (0.18, 0.39100650341888205), (1.0, 0.5763889005963588), (10.0, 0.831822703814304), (100.0, 1.0883036124049466)],
         [(-0.05, -0.02562742733257238), (0.0, -0.01665392429234955), (0.1, 0.0012930817880961105), (0.391, 0.1799888140412159), (0.5, 0.49805388661292543), (1.0, 45.26958972676332), (1.1, 111.06765207756938)]),
        (.logC3(LogC3ExposureIndex(500)!),
         [(-0.01, 0.03773811999999999), (0.0, 0.0928), (0.005, 0.12033094), (0.18, 0.3910073009727658), (1.0, 0.5745341860780535), (10.0, 0.8270225435683276), (100.0, 1.080482893781557)],
         [(-0.05, -0.02593445774099976), (0.0, -0.016853765254655307), (0.1, 0.0013076197180336036), (0.391, 0.17998733956055632), (0.5, 0.5028348809756701), (1.0, 48.14468302713003), (1.1, 119.39258179408355)]),
        (.logC3(LogC3ExposureIndex(640)!),
         [(-0.01, 0.038470739999999996), (0.0, 0.092805), (0.005, 0.11997213), (0.18, 0.39100674797300244), (1.0, 0.5724834529934979), (10.0, 0.82171432628936), (100.0, 1.0718340176378955)],
         [(-0.05, -0.02628268057759506), (0.0, -0.017080383537016977), (0.1, 0.0013242105441391872), (0.391, 0.17998819206836644), (0.5, 0.5082939904995222), (1.0, 51.626665925968744), (1.1, 129.5911657188179)]),
        (.logC3(LogC3ExposureIndex(800)!),
         [(-0.01, 0.03913245), (0.0, 0.092809), (0.005, 0.119647275), (0.18, 0.39100683203408376), (1.0, 0.5706315581204173), (10.0, 0.8169171588006766), (100.0, 1.064016298400436)],
         [(-0.05, -0.026605472967245476), (0.0, -0.01729041825527162), (0.1, 0.0013396911686760797), (0.391, 0.1799879462684808), (0.5, 0.513383396023284), (1.0, 55.079576698813185), (1.1, 139.8243026794663)]),
        (.logC3(LogC3ExposureIndex(1000)!),
         [(-0.01, 0.03979516999999999), (0.0, 0.092814), (0.005, 0.11932341499999999), (0.18, 0.3910070345019598), (1.0, 0.5687815737862587), (10.0, 0.8121219878110331), (100.0, 1.056200578868353)],
         [(-0.05, -0.026936467666298935), (0.0, -0.017505855938352466), (0.1, 0.0013553675175404685), (0.391, 0.1799874861636313), (0.5, 0.5186270767399443), (1.0, 58.85663297827405), (1.1, 151.14721645686487)]),
        (.logC3(LogC3ExposureIndex(1280)!),
         [(-0.01, 0.040527789999999994), (0.0, 0.092819), (0.005, 0.118964605), (0.18, 0.3910067885315714), (1.0, 0.5667367471367106), (10.0, 0.8068190096160083), (100.0, 1.0475559565687593)],
         [(-0.05, -0.027312238519628825), (0.0, -0.017750402027415315), (0.1, 0.0013732709570117056), (0.391, 0.1799878124398607), (0.5, 0.5246189463968378), (1.0, 63.45959148636911), (1.1, 165.1182708562217)]),
        (.logC3(LogC3ExposureIndex(1600)!),
         [(-0.01, 0.0411905), (0.0, 0.092824), (0.005, 0.11864075), (0.18, 0.39100659121356984), (1.0, 0.5648905360073871), (10.0, 0.8020278281382036), (100.0, 1.0397442361117641)],
         [(-0.05, -0.02766111148769694), (0.0, -0.017977475863538206), (0.1, 0.0013897953847792617), (0.391, 0.17998806777759702), (0.5, 0.530213553612132), (1.0, 68.0517713964088), (1.1, 179.23466333262496)]),
    ]
    #expect(fixtures.count == cases.count)
    for (curve, encode, decode) in fixtures {
        for (x, y) in encode {
            #expect(abs(curve.encode(x, behavior: .v1) - y) <= 1e-13 * max(1, abs(y)), "\(curve) encode \(x)")
        }
        for (y, x) in decode {
            #expect(abs(curve.decode(y, behavior: .v1) - x) <= 1e-13 * max(1, abs(x)), "\(curve) decode \(y)")
        }
    }
}

// MARK: - Metal

@Test(.enabled(if: MTLCreateSystemDefaultDevice() != nil, "No Metal device on this Mac"))
func metalExpressionsCompileAndAgreeWithDouble() throws {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    var lines = [String]()
    for (i, c) in cases.enumerated() {
        lines.append("    decoded[id * \(cases.count) + \(i)] = \(c.curve.metalExpression(input: "y", encoding: false));")
        lines.append("    encoded[id * \(cases.count) + \(i)] = \(c.curve.metalExpression(input: "x", encoding: true));")
    }
    let source = """
        #include <metal_stdlib>
        using namespace metal;
        kernel void curves(device const float *codes [[buffer(0)]], device const float *linears [[buffer(1)]],
                           device float *decoded [[buffer(2)]], device float *encoded [[buffer(3)]],
                           constant uint &count [[buffer(4)]], uint id [[thread_position_in_grid]]) {
            if (id >= count) { return; }
            float y = codes[id];
            float x = linears[id];
        \(lines.joined(separator: "\n"))
        }
        """
    let n = max(codes.count, linears.count)
    let codeInput = (0..<n).map { Float(codes[$0 % codes.count]) }
    let linearInput = (0..<n).map { Float(linears[$0 % linears.count]) }
    for mode in [MTLMathMode.safe, .fast] {
        let options = MTLCompileOptions()
        options.mathMode = mode
        let library = try device.makeLibrary(source: source, options: options)
        let pipeline = try device.makeComputePipelineState(function: try #require(library.makeFunction(name: "curves")))
        let size = n * cases.count * MemoryLayout<Float>.stride
        let codeBuffer = try #require(device.makeBuffer(bytes: codeInput, length: n * 4))
        let linearBuffer = try #require(device.makeBuffer(bytes: linearInput, length: n * 4))
        let decodedBuffer = try #require(device.makeBuffer(length: size)), encodedBuffer = try #require(device.makeBuffer(length: size))
        var count = UInt32(n)
        let commands = try #require(queue.makeCommandBuffer()), encoder = try #require(commands.makeComputeCommandEncoder())
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffers([codeBuffer, linearBuffer, decodedBuffer, encodedBuffer], offsets: [0, 0, 0, 0], range: 0..<4)
        encoder.setBytes(&count, length: 4, index: 4)
        encoder.dispatchThreads(MTLSize(width: n, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        commands.commit()
        commands.waitUntilCompleted()
        let decoded = decodedBuffer.contents().bindMemory(to: Float.self, capacity: n * cases.count)
        let encoded = encodedBuffer.contents().bindMemory(to: Float.self, capacity: n * cases.count)
        for (i, c) in cases.enumerated() {
            var worstCode = 0.0, worstLinear = 0.0
            for id in 0..<n {
                let d = Double(decoded[id * cases.count + i]), e = Double(encoded[id * cases.count + i])
                #expect(d.isFinite && e.isFinite)
                worstLinear = max(worstLinear, linearError(d, c.curve.decode(Double(codeInput[id])), floor: 1e-3))
                worstCode = max(worstCode, abs(e - c.curve.encode(Double(linearInput[id]))) * c.scale)
            }
            print("\(c) GPU \(mode == .safe ? "safe" : "fast"): encode \(worstCode) CV, decode \(worstLinear)")
            #expect(worstCode < 0.005 && worstLinear < 2e-5)
        }
    }
}

