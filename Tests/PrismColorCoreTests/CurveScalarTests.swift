import Foundation
import Testing
@testable import PrismColorCore

@Test func logTwoExpTwoAndClamp() {
    for x in [0.001, 0.18, 1, 3.5, 1024] {
        #expect(Double.logTwo(x) == log2(x))
        #expect(Double.expTwo(Double.logTwo(x)) == exp2(log2(x)))
        #expect(Float.logTwo(Float(x)) == log2(Float(x)))
        #expect(Float.expTwo(Float(x).squareRoot()) == exp2(Float(x).squareRoot()))
    }
    #expect(Double.clamp(-0.5, 0, 1) == 0)
    #expect(Double.clamp(0.25, 0, 1) == 0.25)
    #expect(Double.clamp(1.5, 0, 1) == 1)
    #expect(Float.clamp(2, -1, 1) == 1)
    #expect(ShaderScalar.logTwo(ShaderScalar("x")).source == "log2(x)")
    #expect(ShaderScalar.expTwo(ShaderScalar("x")).source == "exp2(x)")
    #expect(ShaderScalar.clamp(ShaderScalar("x"), ShaderScalar(0), ShaderScalar(1)).source == "clamp(x, 0.0f, 1.0f)")
}

/// The new scalar functions must not change any existing curve's generated MSL.
@Test func existingCurveExpressionsUnchanged() {
    let curves: [TransferFunction] = [.gamma(2.2), .sRGB, .bt709, .bt2020TwelveBit, .pq, .hlg, .vLog]
    for curve in curves {
        for encoding in [false, true] {
            let source = curve.metalExpression(input: "v", encoding: encoding)
            #expect(!source.contains("log2(") && !source.contains("exp2(") && !source.contains("clamp("))
        }
    }
}

@Test func videoBehaviorVersionDefaultsToFirst() {
    #expect(VideoBehaviorVersion.allCases == [.v1])
    #expect(VideoBehaviorVersion.v1.rawValue == 1)
    func originalClient(_ value: VideoBehaviorVersion) -> Int {
        switch value { case .v1: 1 }
    }
    #expect(originalClient(.v1) == 1)
    #expect(VideoMath(rawValue: 1) == .v1)
    #expect(VideoMath(rawValue: 2) == .v2)
    #expect(VideoMath(rawValue: 3) == nil)
}

@Test func signalDescriptionKeepsUnknownCodePoints() {
    let tags = VideoSignalDescription(
        primaries: CICPColorPrimaries(rawValue: 200), transfer: .pq, matrix: .bt2020NonConstant)
    #expect(tags.primaries.rawValue == 200)
    #expect(tags.range == .narrow)
    #expect(tags.chromaLocation == nil && tags.gammaLevel == nil)
}
