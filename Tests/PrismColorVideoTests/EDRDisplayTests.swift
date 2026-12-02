import AppKit
import Foundation
import Metal
import PrismColorCore
import QuartzCore
import Testing
@testable import PrismColorVideo

// Every screen value here is injected, so the suite passes on a Mac with no EDR or XDR display.

// MARK: - Headroom

@Test func sdrOnlyScreenHasNoHeadroomAndClips() throws {
    let headroom = EDRHeadroom(current: 1, potential: 1, reference: 0)
    #expect(headroom == .sdr)
    #expect(!headroom.supportsEDR)
    #expect(!headroom.supportsReferenceRendering)
    #expect(headroom.ceiling(for: .current) == 1)
    #expect(headroom.ceiling(for: .reference) == 1)
    let rollOff = try headroom.rollOff()
    #expect(rollOff.knee == 1 && rollOff.ceiling == 1)
    // No headroom leaves no room to roll off: SDR values pass and everything above SDR white clips.
    for x in [-0.25, 0, 0.18, 0.5, 1] { #expect(rollOff.apply(x) == x) }
    for x in [1.0001, 2, 49, .infinity] { #expect(rollOff.apply(x) == 1) }
}

@Test(arguments: [(2.0, 1.5), (5.0, 3.75), (16.0, 12.0)])
func headroomSetsKneeAndCeiling(headroom value: Double, knee: Double) throws {
    let headroom = EDRHeadroom(current: value, potential: value)
    #expect(headroom.supportsEDR)
    #expect(!headroom.supportsReferenceRendering)
    #expect(headroom.ceiling(for: .reference) == value)
    let rollOff = try headroom.rollOff()
    #expect(rollOff.knee == knee)
    #expect(rollOff.ceiling == value)
    #expect(rollOff.behavior == .v1)
    #expect(try headroom.rollOff(behavior: .v1) == rollOff)
    #expect(rollOff.apply(1.0) == 1)  // SDR white is never touched.
}

@Test func currentHeadroomBelowPotentialFitsTheCurrentValue() throws {
    // NSScreen.h: current stays near 1.0 until a context requests EDR, while potential reports capability.
    let headroom = EDRHeadroom(current: 1, potential: 16)
    #expect(headroom.supportsEDR)
    #expect(try headroom.rollOff().ceiling == 1)
}

@Test func referenceModeUsesTheReferenceCeiling() throws {
    let headroom = EDRHeadroom(current: 16, potential: 16, reference: 10)
    #expect(headroom.supportsReferenceRendering)
    #expect(headroom.ceiling(for: .current) == 16)
    #expect(headroom.ceiling(for: .reference) == 10)
    let reference = try headroom.rollOff(policy: .reference)
    #expect(reference.ceiling == 10 && reference.knee == 7.5)
    #expect(try headroom.rollOff(policy: .current).ceiling == 16)
    for x in stride(from: 0.0, through: 400, by: 0.5) { #expect(reference.apply(x) <= 10) }
}

@Test func injectedValuesAreSanitized() {
    let odd = EDRHeadroom(current: .nan, potential: 0.5, reference: -3)
    #expect(odd == .sdr)
    #expect(EDRHeadroom(current: .infinity, potential: 2, reference: .nan) == EDRHeadroom(current: 1, potential: 2))
    #expect(EDRHeadroom(current: 2, potential: 2, reference: 0.4).reference == 1)
}

@MainActor @Test func screenValuesRespectTheInvariants() {
    // Reads only the public NSScreen properties; on a Mac with no screen there is nothing to check.
    guard let headroom = EDRHeadroom.mainScreen() else { return }
    #expect(headroom.current >= 1 && headroom.potential >= 1)
    #expect(headroom.reference == 0 || headroom.reference >= 1)
}

// MARK: - Roll-off

private func rollOffs() throws -> [EDRRollOff] {
    try [1.2, 2, 5, 16].map { try EDRRollOff(headroom: $0) }
        + [EDRRollOff(knee: 0, ceiling: 1), EDRRollOff(knee: 0.9, ceiling: 1)]
}

@Test func identityAtAndBelowTheKnee() throws {
    for r in try rollOffs() {
        for i in 0...200 {
            let x = -1 + (r.knee + 1) * Double(i) / 200
            #expect(r.apply(x) == x)
            #expect(r.apply(Float(x)) == Float(x))
        }
        #expect(r.apply(-Double.infinity) == -.infinity)
    }
}

@Test func monotonicAndNeverAboveTheCeiling() throws {
    for r in try rollOffs() {
        var previousDouble = -Double.infinity
        var previousFloat = -Float.infinity
        // Dense near the knee, then geometric out to values far beyond any headroom.
        var samples = (0...4000).map { r.knee - 0.5 + Double($0) / 1000 }
        samples += (0...2000).map { r.knee + pow(10, -6 + Double($0) / 200) }
        for x in samples.sorted() {
            let d = r.apply(x)
            let f = r.apply(Float(x))
            #expect(d >= previousDouble && f >= previousFloat)
            #expect(d <= r.ceiling && f <= Float(r.ceiling))
            previousDouble = d
            previousFloat = f
        }
        // Strictly increasing where the slope is well above the rounding step.
        let room = r.ceiling - r.knee
        for i in 0..<100 {
            let x = r.knee + room * Double(i) / 50
            #expect(r.apply(x + room / 50) > r.apply(x))
        }
        for x in [Double.greatestFiniteMagnitude, .infinity] { #expect(r.apply(x) == r.ceiling) }
        #expect(r.apply(Float.greatestFiniteMagnitude) == Float(r.ceiling))
        #expect(r.apply(Double.nan).isNaN && r.apply(Float.nan).isNaN)
    }
}

@Test func smoothAtTheKnee() throws {
    // Above the knee f(k + h) = k + h − h³ / (2R²) + O(h⁵) with R = H − k, so the value is continuous, the slope
    // deviates from 1 by h² / (2R²) and the central second difference is −h / (2R²). Budgets allow 2× that.
    for r in try rollOffs() where r.ceiling > r.knee {
        let k = r.knee
        let room = r.ceiling - k
        for h in [1e-2, 1e-3] {
            let step = h * room
            let slope = (r.apply(k + step) - r.apply(k)) / step
            #expect(abs(slope - 1) <= (h * h))
            let second = (r.apply(k + step) - 2 * r.apply(k) + r.apply(k - step)) / (step * step)
            #expect(abs(second) <= h / room)
        }
        // Approaching the ceiling: f(k + tR) → H as t grows.
        #expect(r.ceiling - r.apply(k + 1e3 * room) <= 1e-6 * room)
    }
}

@Test func floatAgreesWithDouble() throws {
    // Relative error above a floor of 1e-3, absolute below it (docs/video.md "Accuracy budgets", linear light). The Float path
    // is a subtraction, two divisions, a multiply-add and a square root, each within half a Float ulp, so the
    // budget is 8 Float ulps of the value.
    for r in try rollOffs() {
        for i in 0...5000 {
            let input = Float(r.knee - 1 + Double(i) * (8 * r.ceiling) / 5000)
            let reference = r.apply(Double(input))
            let error = abs(Double(r.apply(input)) - reference)
            #expect(error <= 8 * Double(Float.ulpOfOne) * max(abs(reference), 1e-3))
        }
    }
}

/// (headroom, input, Double output, Float output for `Float(input)`), default knee fraction, behavior `.v1`.
private let rollOffFixtures: [(Double, Double, Double, Float)] = [
    (2, 0.5, 0.5, 0.5),
    (2, 1, 1, 1),
    (2, 1.5, 1.5, 1.5),
    (2, 1.75, 1.7236067977499789, 1.72360682),
    (2, 2, 1.8535533905932737, 1.85355341),
    (2, 4, 1.9902903378454599, 1.9902904),
    (2, 20, 1.9998174849364267, 1.99981749),
    (2, 49.261083743842363, 1.999972603443704, 1.99997258),
    (5, 0.5, 0.5, 0.5),
    (5, 1, 1, 1),
    (5, 3.75, 3.75, 3.75),
    (5, 4, 3.99514516892273, 3.99514508),
    (5, 5, 4.6338834764831844, 4.63388348),
    (5, 10, 4.9757258446136499, 4.97572613),
    (5, 50, 4.9995437123410671, 4.99954367),
    (5, 49.261083743842363, 4.9995287839670173, 4.99952888),
    (16, 0.5, 0.5, 0.5),
    (16, 1, 1, 1),
    (16, 12, 12, 12),
    (16, 12.25, 12.249513144620723, 12.2495136),
    (16, 16, 14.82842712474619, 14.8284273),
    (16, 32, 15.92232270276368, 15.9223232),
    (16, 160, 15.998539879491414, 15.9985399),
    (16, 49.261083743842363, 15.977149009013873, 15.977149),
]

@Test func frozenRollOffFixtures() throws {
    // The v1 curve uses only IEEE-754 basic operations and square root, which are correctly rounded, so the
    // outputs are exact. 49.261… is 10000 / 203, PQ peak over BT.2408 HDR reference white.
    for (headroom, input, double, float) in rollOffFixtures {
        let r = try EDRRollOff(headroom: headroom, behavior: .v1)
        #expect(r.apply(input) == double, "H \(headroom), x \(input)")
        #expect(r.apply(Float(input)) == float, "H \(headroom), x \(input)")
    }
    let rgb = try EDRRollOff(headroom: 2).apply(SIMD3<Double>(0.5, 2, 4))
    #expect(rgb == SIMD3(0.5, 1.8535533905932737, 1.9902903378454599))
}

@Test func invalidRollOffsThrow() {
    #expect(throws: ColorError.self) { try EDRRollOff(knee: 2, ceiling: 1) }
    #expect(throws: ColorError.self) { try EDRRollOff(knee: -1, ceiling: 1) }
    #expect(throws: ColorError.self) { try EDRRollOff(knee: 0, ceiling: 0) }
    #expect(throws: ColorError.self) { try EDRRollOff(knee: 0, ceiling: .infinity) }
    #expect(throws: ColorError.self) { try EDRRollOff(headroom: 0.5) }
    #expect(throws: ColorError.self) { try EDRRollOff(headroom: .nan) }
    #expect(throws: ColorError.self) { try EDRRollOff(headroom: 2, kneeFraction: 1.5) }
    #expect(throws: ColorError.self) { try EDRRollOff(headroom: 2, kneeFraction: -0.1) }
}

// MARK: - Layer configuration

private let mastering = EDRMasteringLuminance(minimum: 0.005, maximum: 1000)

private func targets() throws -> [EDRDisplayTarget] {
    let pq = try #require(mastering)
    return [
        .extendedLinearDisplayP3, .extendedLinearRec2020, .rec2100PQ(pq), .rec2100HLG, .sdrRec709BT1886,
        .sdrDisplayP3,
    ]
}

@Test func masteringLuminanceIsValidated() {
    #expect(mastering?.minimum == 0.005 && mastering?.maximum == 1000)
    #expect(EDRMasteringLuminance(minimum: 0, maximum: 10000) != nil)
    #expect(EDRMasteringLuminance(minimum: 100, maximum: 100) == nil)
    #expect(EDRMasteringLuminance(minimum: -1, maximum: 100) == nil)
    #expect(EDRMasteringLuminance(minimum: 0, maximum: 10001) == nil)
    #expect(EDRMasteringLuminance(minimum: 0, maximum: .nan) == nil)
}

@Test func configurationDescriptions() throws {
    let p3 = EDRDisplayTarget.extendedLinearDisplayP3.configuration
    #expect(p3.pixelFormat == .rgba16Float)
    #expect(p3.colorSpace == .named(CGColorSpace.extendedLinearDisplayP3 as String))
    #expect(p3.wantsExtendedDynamicRangeContent && p3.metadata == nil && p3.sdrWhite == 1 && p3.rollsOffToHeadroom)

    let rec2020 = EDRDisplayTarget.extendedLinearRec2020.configuration
    #expect(rec2020.pixelFormat == .rgba16Float)
    #expect(rec2020.colorSpace.name == CGColorSpace.extendedLinearITUR_2020 as String)
    #expect(rec2020.wantsExtendedDynamicRangeContent && rec2020.metadata == nil && rec2020.sdrWhite == 1)
    #expect(rec2020.rollsOffToHeadroom)

    let pq = EDRDisplayTarget.rec2100PQ(try #require(mastering)).configuration
    #expect(pq.pixelFormat == .rgb10a2Unorm)
    #expect(pq.colorSpace.name == CGColorSpace.itur_2100_PQ as String)
    #expect(pq.wantsExtendedDynamicRangeContent && pq.sdrWhite == nil && !pq.rollsOffToHeadroom)
    #expect(pq.metadata == .hdr10(minLuminance: 0.005, maxLuminance: 1000, opticalOutputScale: 10000))

    let hlg = EDRDisplayTarget.rec2100HLG.configuration
    #expect(hlg.pixelFormat == .rgb10a2Unorm)
    #expect(hlg.colorSpace.name == CGColorSpace.itur_2100_HLG as String)
    #expect(hlg.wantsExtendedDynamicRangeContent && hlg.metadata == .hlg && !hlg.rollsOffToHeadroom)

    let bt1886 = EDRDisplayTarget.sdrRec709BT1886.configuration
    #expect(bt1886.pixelFormat == .rgb10a2Unorm && bt1886.colorSpace == .rec709BT1886)
    #expect(bt1886.colorSpace.name == "PrismColor.Rec709.BT1886")
    #expect(!bt1886.wantsExtendedDynamicRangeContent && bt1886.metadata == nil && !bt1886.rollsOffToHeadroom)

    let sdrP3 = EDRDisplayTarget.sdrDisplayP3.configuration
    #expect(sdrP3.pixelFormat == .rgb10a2Unorm && sdrP3.colorSpace.name == CGColorSpace.displayP3 as String)
    #expect(!sdrP3.wantsExtendedDynamicRangeContent && sdrP3.metadata == nil)
}

@Test func bt1886ProfileIsTheCatalogDisplayProfile() throws {
    let profile = try #require(try EDRLayerColorSpace.rec709BT1886.profile())
    // The digest the catalog freezes for `rgb.709-24` (Tests/PrismColorCatalogTests/GeneratedDigests.swift).
    #expect(profile.digest == "198ebad2209db2fe50e6b6239c52e34fb6a8cf8b81c34ac3e7b1ec85c90169aa")
    // ICCWriter stores the exponent as s15Fixed16 (ICC.1:2022 §4.6), within 1/65536 of 2.4.
    guard case .parametric(let curve) = profile.toneCurves["rTRC"] else {
        Issue.record("Expected a parametric rTRC, found \(String(describing: profile.toneCurves["rTRC"])).")
        return
    }
    #expect(curve.type == 0 && abs(curve.parameters[0] - 2.4) <= 1.0 / 65536)
    #expect(try EDRLayerColorSpace.named(CGColorSpace.displayP3 as String).profile() == nil)
    #expect(throws: ColorError.self) { try EDRLayerColorSpace.named("PrismColor.NoSuchSpace").makeColorSpace() }
}

@Test func applyingTargetsConfiguresAnOffscreenLayer() throws {
    let layer = CAMetalLayer()
    for target in try targets() {
        let expected = target.configuration
        try target.apply(to: layer)
        #expect(layer.pixelFormat == expected.pixelFormat, "\(target)")
        #expect(layer.wantsExtendedDynamicRangeContent == expected.wantsExtendedDynamicRangeContent, "\(target)")
        #expect((layer.edrMetadata != nil) == (expected.metadata != nil), "\(target)")
        let space = try #require(layer.colorspace)
        switch expected.colorSpace {
        case .named(let name):
            #expect(space.name as String? == name, "\(target)")
        case .rec709BT1886:
            let profile = try #require(try expected.colorSpace.profile())
            #expect(space.name == nil)
            #expect(space.copyICCData() as Data? == profile.bytes)
            #expect(space.model == .rgb)
        }
    }
}
