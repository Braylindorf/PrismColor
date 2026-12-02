import Foundation
import ICCFixtures
import Testing
import simd

@testable import PrismColorCore

private func word(_ n: Int) -> Data {
    Data([24, 16, 8, 0].map { UInt8(truncatingIfNeeded: n >> $0) })
}

private func xyzTag(_ xyz: XYZ) -> Data {
    var data = Data("XYZ ".utf8) + word(0)
    for i in 0..<3 { data += word(Int((xyz[i] * 65536).rounded())) }
    return data
}

/// Construct the table of contents independently of the production writer.
private func profile(
    _ tags: [String: Data], model: String = "GRAY", pcs: String = "Lab ",
    version: UInt8 = 4, deviceClass: String = "mntr"
) throws -> ICCProfile {
    var header = Data(repeating: 0, count: 128)
    header[8] = version
    header[12..<24] = Data((deviceClass + model + pcs).utf8)
    header[36..<40] = Data("acsp".utf8)
    header += word(tags.count)
    var payload = Data()
    for key in tags.keys.sorted() {
        let tag = try #require(tags[key])
        header += Data(key.utf8) + word(132 + 12 * tags.count + payload.count) + word(tag.count)
        payload += tag
        while !payload.count.isMultiple(of: 4) { payload.append(0) }
    }
    header += payload
    header[0..<4] = word(header.count)
    return try ICCProfile(bytes: header)
}

/// Two grid points per axis. Corner bits are in ICC channel order, slowest axis first.
private func lut(wide: Bool, inputs: Int, outputs: Int, node: (Int) -> [Int]) -> Data {
    var tag =
        Data((wide ? "mft2" : "mft1").utf8) + word(0) + Data([UInt8(inputs), UInt8(outputs), 2, 0])
    for i in 0..<9 { tag += word(i.isMultiple(of: 4) ? 65536 : 0) }
    let identity = wide ? Data([0, 0, 255, 255]) : Data(0...255)
    if wide { tag += Data([0, 2, 0, 2]) }
    for _ in 0..<inputs { tag += identity }
    for i in 0..<(1 << inputs) {
        for value in node(i) {
            if wide { tag.append(UInt8(value >> 8)) }
            tag.append(UInt8(truncatingIfNeeded: value))
        }
    }
    for _ in 0..<outputs { tag += identity }
    return tag
}

@Test(arguments: [UInt8(2), 4], [false, true])
func literalPCSUsesTagPrecision(version: UInt8, wide: Bool) throws {
    let scale = wide ? 256 : 1
    let forward = lut(wide: wide, inputs: 1, outputs: 3) {
        [$0 * 255 * scale, 128 * scale, 128 * scale]
    }
    let reverse = lut(wide: wide, inputs: 3, outputs: 1) { [$0 & 2 == 0 ? 0 : (wide ? 65535 : 255)] }
    let p = try profile(["A2B0": forward, "B2A0": reverse], version: version)
    let read = try ICCProfileLeg(
        p, forward: true, intent: .relativeColorimetric, policy: .specification)
    #expect(simd_distance(Colorimetry.lab(read.toXYZ([0.5, 0, 0, 0])), [50, 0, 0]) < 1e-9)
    for policy in [ICCPolicy.specification, .prismV1] {
        let write = try ICCProfileLeg(p, forward: false, intent: .relativeColorimetric, policy: policy)
        let neutral = wide ? 32768.0 / 65535 : (policy == .specification ? 128.0 / 255 : 0.5)
        #expect(abs(write.fromXYZ(Colorimetry.d50).x - neutral) < 1e-12)
    }
}

@Test func fourDimensionalInterpolationAndCurveOrder() throws {
    var tag = lut(wide: true, inputs: 4, outputs: 1) { [$0 == 15 ? 65535 : 0] }
    // Invert the first input shaper, and map the output from [0,1] to [1,0].
    tag[52..<56] = Data([255, 255, 0, 0])
    tag[(tag.count - 4)...] = Data([255, 255, 0, 0])
    let table = try ICCLookup(ICCView(data: tag), inputs: 4, outputs: 1, xyzInput: false)
    let x = table.evaluate([0.75, 0.5, 0.4, 0.2]).x
    #expect(abs(x - (1 - 0.25 * 0.5 * 0.4 * 0.2)) < 1e-12)
}

@Test func xyzTableMatrixAndIntentPriority() throws {
    var reverse = lut(wide: true, inputs: 3, outputs: 1) { [$0 & 4 == 0 ? 0 : 65535] }
    reverse[12..<16] = word(32768)
    let zero = lut(wide: true, inputs: 3, outputs: 1) { _ in [0] }
    let p = try profile(
        ["B2A1": reverse, "B2A0": zero, "B2D2": Data("mpet".utf8) + word(0)], pcs: "XYZ ")
    for intent in [RenderingIntent.relativeColorimetric, .absoluteColorimetric, .perceptual] {
        let leg = try ICCProfileLeg(p, forward: false, intent: intent, policy: .specification)
        #expect(abs(leg.fromXYZ([1, 0, 0]).x - (intent == .perceptual ? 0 : 16384.0 / 65535)) < 1e-12)
    }
    #expect(throws: UnsupportedICCTransform.self) {
        try ICCProfileLeg(p, forward: false, intent: .saturation, policy: .specification)
    }
}

@Test func compatibleUncompensatedLabBridgeBoundsNegativeTristimulus() throws {
    let lab = lut(wide: false, inputs: 1, outputs: 3) { _ in [0, 96, 160] }
    let source = try profile(["A2B0": lab])
    let identity = Data("curv".utf8) + word(0) + word(0)
    // A positive green output observes the negative X through the inverse RGB matrix.
    let rgb = try profile(
        [
            "rXYZ": xyzTag([1, 1, 0]), "gXYZ": xyzTag([0, 1, 0]), "bXYZ": xyzTag([0, 0, 1]),
            "rTRC": identity, "gTRC": identity, "bTRC": identity,
        ], model: "RGB ", pcs: "XYZ ")
    let literal = try ICCConversion(from: source, to: rgb, intent: .relativeColorimetric)
    let compatible = try ICCConversion(
        from: source, to: rgb, intent: .relativeColorimetric, policy: .prismV1)
    let compensated = try ICCConversion(
        from: source, to: rgb, intent: .relativeColorimetric,
        policy: .prismV1, compensateBlack: true)
    #expect(literal.convert(.zero).y > 0)
    #expect(compatible.convert(.zero).y == 0)
    #expect(compensated.convert(.zero) == literal.convert(.zero))
}

@Test func absoluteDisplayWhiteAndISOMapAreIndependent() throws {
    let identity = Data("curv".utf8) + word(0) + word(0)
    let source = try profile(
        ["kTRC": identity, "wtpt": xyzTag([0.5, 0.5, 0.5])], pcs: "XYZ ", version: 2)
    let dest = try profile(
        ["kTRC": identity, "wtpt": xyzTag(Colorimetry.d50)], pcs: "XYZ ", deviceClass: "prtr")
    let literal = try ICCConversion(from: source, to: dest, intent: .absoluteColorimetric)
    #expect(literal.convert(.one).x == 0.5)
    let compatible = try ICCConversion(
        from: source, to: dest, intent: .absoluteColorimetric,
        policy: .prismV1, compensateBlack: true)
    #expect(compatible.convert(.one).x == 1 && compatible.sourceBlack == 0)
    let lifted = try ICCWriter.gray(
        white: .d65, curve: .sampled([6553, 65535]), description: "Lift", copyright: "")
    let map = try ICCConversion(
        from: lifted, to: dest, intent: .relativeColorimetric, compensateBlack: true)
    #expect(abs(map.sourceBlack - 6553.0 / 65535) < 1e-12 && map.destinationBlack == 0)
    #expect(abs(map.convert(.zero).x) < 1e-12 && abs(map.convert(.one).x - 1) < 1e-12)
}

@Test func trcBranchesPlateausAndNearZeroInverse() throws {
    let sampled = ToneCurve.sampled([65535, 50000, 50000, 0, 0])
    #expect(sampled.apply(50000.0 / 65535, inverse: true) == 0.5)
    #expect(sampled.apply(0, inverse: true) == 0.75)
    for (type, params) in [
        [2], [2, 1, -0.25], [2, 1, -0.25, 0.125],
        [2, 1, 0, 0.25, 0.25], [2, 1, 0, 0.25, 0.25, 0.125, 0.125],
    ].enumerated() {
        let curve = try ToneCurve.parametric(ParametricCurve(type: type, parameters: params))
        let value = curve.apply(0.75, inverse: false)
        #expect(abs(curve.apply(value, inverse: true) - 0.75) < 1e-12)
        let toe = [0.015625, 0, 0.125, 0.03125, 0.15625][type]
        #expect(curve.apply(0.125, inverse: false) == toe)
    }
    #expect(ToneCurve.gamma(2).apply(1e-8, inverse: true) == 1e-4)
}

@Test func malformedTablesFailBeforeGridAccess() throws {
    let good = lut(wide: true, inputs: 4, outputs: 3) { _ in [0, 0, 0] }
    var hugeGrid = good
    hugeGrid[10] = 255
    var badCurve = good
    badCurve[48..<50] = Data([255, 255])
    for tag in [Data(), good.prefix(48), good.dropLast(), hugeGrid, badCurve] {
        #expect(throws: ColorError.self) {
            try ICCLookup(ICCView(data: tag), inputs: 4, outputs: 3, xyzInput: false)
        }
    }
}

@Test func isoEstimatesUsePerceptualInkBlackAndIntentSpecificRamps() throws {
    let inks = try profile(["B2A0": Data("mft1".utf8) + word(0)], model: "CMYK", deviceClass: "prtr")
    let estimator = ICCBlackPoint(
        inks,
        forward: { intent in
            #expect(intent == .relativeColorimetric)
            return { Colorimetry.xyz([$0.w * 100, 0, 0]) }
        },
        reverse: { intent in
            #expect(intent == .perceptual)
            return { _ in [0, 0, 0, 0.2] }
        })
    #expect(
        abs(try estimator.source(intent: .relativeColorimetric) - Colorimetry.xyz([20, 0, 0]).y) < 1e-12
    )

    let gray = try profile([:])
    // The normalized shadow response crosses zero at L*=10. The increasing root is 10.
    for intent in [RenderingIntent.relativeColorimetric, .perceptual, .saturation] {
        let ramp = ICCBlackPoint(
            gray,
            forward: { selected in
                #expect(selected == .relativeColorimetric)
                return { sample in Colorimetry.xyz([sample.x * 100, 0, 0]) }
            },
            reverse: { selected in
                #expect(selected == intent)
                return { xyz in
                    let t = max(0, (Colorimetry.lab(xyz).x - 10) / 90)
                    return [0.2 + 0.8 * t * (0.5 + 0.5 * t), 0, 0, 0]
                }
            })
        #expect(
            abs(try ramp.destination(intent: intent, usesLookup: true) - Colorimetry.xyz([10, 0, 0]).y)
                < 1e-10)
    }
    let flat = ICCBlackPoint(
        gray, forward: { _ in { _ in Colorimetry.d50 * 0.1 } },
        reverse: { _ in { _ in .zero } })
    #expect(try flat.destination(intent: .relativeColorimetric, usesLookup: true) == 0)
}

@Test func parametricInverseRespectsTheDomainOfEachBranch() throws {
    let gap = try ToneCurve.parametric(ParametricCurve(type: 4, parameters: [1, 1, 0, 0.5, 0.5, 0.125, 0]))
    #expect(gap.apply(0.4, inverse: true) == 0.5)
    let linearOnly = try ToneCurve.parametric(ParametricCurve(type: 3, parameters: [2, 0.1, 0, 1, 2]))
    #expect(linearOnly.apply(0.8, inverse: true) == 0.8)
}

@Test func selectedUnsupportedTagIsDistinguishedFromInvalidLookup() throws {
    for (forward, signature, type) in [(true, "A2B1", "mAB "), (false, "B2A1", "mBA ")] {
        let unsupported = try profile([signature: Data("mpet".utf8) + word(0)])
        #expect(throws: UnsupportedICCTransform.self) {
            try ICCProfileLeg(unsupported, forward: forward, intent: .relativeColorimetric, policy: .specification)
        }
        let truncated = try profile([signature: Data(type.utf8) + word(0)])
        #expect(throws: ColorError.self) {
            try ICCProfileLeg(truncated, forward: forward, intent: .relativeColorimetric, policy: .specification)
        }
    }
}

@Test func relativePaperWhiteSurvivesRoundedColorants() throws {
    let forward = lut(wide: false, inputs: 4, outputs: 3) { _ in [255, 128, 128] }
    let press = try profile(["A2B0": forward], model: "CMYK")
    let identity = Data("curv".utf8) + word(0) + word(0)
    let rgb = try profile([
        "rXYZ": xyzTag([0.9644, 0, 0]), "gXYZ": xyzTag([0, 1, 0]), "bXYZ": xyzTag([0, 0, 0.8251]),
        "rTRC": identity, "gTRC": identity, "bTRC": identity,
    ], model: "RGB ", pcs: "XYZ ")
    let literal = try ICCConversion(from: press, to: rgb, intent: .relativeColorimetric)
    let compatible = try ICCConversion(from: press, to: rgb, intent: .relativeColorimetric, policy: .prismV1)
    #expect(literal.convert(.zero).x < 1)
    #expect(compatible.convert(.zero) == [1, 1, 1, 0])
    #expect(compatible.convert([0, 0, 0, 1 / 65535]) == literal.convert(.zero))
}

@Test(arguments: [false, true], [1, 2])
func multiFunctionCombinations(forward: Bool, bytes: Int) throws {
    let x: ICCSample = [0.125, 0.375, 0.75, 0]
    for grid in [[], [2, 4, 6]] {
        for affine in [false, true] {
            let tag = MultiFunctionFixture.tag(forward: forward, inputs: 3, outputs: 3, grid: grid, affine: affine, bytes: bytes)
            let p = try profile([forward ? "A2B1" : "B2A1": tag], model: "RGB ")
            let leg = try ICCProfileLeg(p, forward: forward, intent: .relativeColorimetric, policy: .specification)
            func matrix(_ v: XYZ) -> XYZ { affine ? v * 0.5 + 0.25 : v }
            func clut(_ v: XYZ) -> XYZ { grid.isEmpty ? v : 1 - XYZ(v.y, v.z, v.x) }
            let actual: XYZ
            let expected: XYZ
            if forward {
                let v = matrix(clut(x.xyz))
                expected = v * v
                let lab = Colorimetry.lab(leg.toXYZ(x))
                actual = [lab.x / 100, (lab.y + 128) / 255, (lab.z + 128) / 255]
            } else {
                expected = clut(matrix(x.xyz * x.xyz))
                actual = leg.fromXYZ(Colorimetry.xyz([100*x.x, 255*x.y-128, 255*x.z-128])).xyz
            }
            #expect(abs(actual - expected).max() < 1e-12)
        }
    }
}

@Test func malformedMultiFunctionOffsetsAndSizes() throws {
    let valid = MultiFunctionFixture.tag(forward: true, inputs: 3, outputs: 3, grid: [2,3,4], affine: true)
    func offset(_ i: Int) -> Int { valid[i..<i+4].reduce(0) { $0*256 + Int($1) } }
    let grid = offset(24)
    for (field, value) in [(12, 0), (12, 33), (12, 12), (12, Int(UInt32.max)), (28, 0), (20, 0),
                           (20, offset(16)), (20, offset(12)+4), (offset(12)+8, Int(UInt32.max))] {
        var tag = valid
        tag[field..<field+4] = word(value)
        #expect(throws: ColorError.self) { try ICCMultiFunction(ICCView(data: tag), forward: true, inputs: 3, outputs: 3) }
    }
    for (i,b) in [(grid, UInt8(1)), (grid, 255), (grid+16, 3), (9, 4)] {
        var tag = valid
        tag[i] = b
        #expect(throws: ColorError.self) { try ICCMultiFunction(ICCView(data: tag), forward: true, inputs: 3, outputs: 3) }
    }
    var shared = valid
    shared[20..<24] = valid[28..<32]
    _ = try ICCMultiFunction(ICCView(data: shared), forward: true, inputs: 3, outputs: 3)
}

@Test func multiFunctionBoundsBeforeAffineAndPreservesCurveBlack() throws {
    func tag(forward: Bool) -> Data {
        var t = Data((forward ? "mAB " : "mBA ").utf8) + word(0) + Data([3,3,0,0])
        t += word(32) + word(68) + word(116) + word(0) + word(0)
        for _ in 0..<3 { t += Data("curv".utf8) + word(0) + word(0) }
        for i in 0..<9 { t += word(i.isMultiple(of: 4) ? 32768 : 0) }
        for _ in 0..<3 { t += word(forward ? 0 : -16384) }
        for _ in 0..<3 {
            t += Data("para".utf8) + word(0) + word(2 << 16)
            for n in [65536, 131072, 0, forward ? 0 : 8192] { t += word(n) }
        }
        return t
    }
    for forward in [false, true] {
        let lut = try ICCMultiFunction(ICCView(data: tag(forward: forward)), forward: forward, inputs: 3, outputs: 3)
        let x: ICCSample = forward ? [1, 0.75, 0.125, 0] : .zero
        let expected: XYZ = forward ? [0.5, 0.5, 0.125] : XYZ(repeating: 0.125)
        #expect(lut.evaluate(x).xyz == expected)
        var block = [x]
        block.withUnsafeMutableBufferPointer { buffer in
            for operation in lut.operations() { operation(buffer) }
        }
        #expect(block[0].xyz == expected)
    }
}

@Test(arguments: [1, 4], [false, true])
func dimensionChangingMultiFunction(deviceWidth: Int, forward: Bool) throws {
    let inputs = forward ? deviceWidth : 3
    let outputs = forward ? 3 : deviceWidth
    let grid = Array([2, 4, 6, 16].prefix(inputs))
    let tag = MultiFunctionFixture.tag(forward: forward, inputs: inputs, outputs: outputs, grid: grid, affine: false, bytes: 1)
    let lut = try ICCMultiFunction(ICCView(data: tag), forward: forward, inputs: inputs, outputs: outputs)
    let sample: ICCSample = [0.15, 0.35, 0.55, 0.75]
    let actual = lut.evaluate(sample)
    var block = [sample]
    block.withUnsafeMutableBufferPointer { buffer in
        for operation in lut.operations() { operation(buffer) }
    }
    for c in 0..<outputs {
        let x = sample[(c+1) % inputs]
        let expected = forward ? (1-x)*(1-x) : 1-x*x
        #expect(abs(actual[c] - expected) < 1e-12)
        #expect(block[0][c] == actual[c])
    }
}
