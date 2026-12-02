@preconcurrency import ColorSync
import Foundation
import PrismColorCore
import Testing

@testable import PrismColorApple

@Test func unknownOrAmbiguousConversionDataFailsClosed() throws {
    let base: [String: Any] = [
        "com.apple.cmm.ChannelID": 0, "com.apple.cmm.ChannelsInStageCount": 3,
        "com.apple.cmm.ParamCurve4": [Float(1), 1, 0, 1, 0, 0, 0],
    ]
    for bad in [
        ["com.apple.cmm.UnknownOperation": true],
        ["com.apple.cmm.FunctionDoesSignedReflection": "unknown"],
        ["com.apple.cmm.ParamCurve1": [Float(1), 1, 0, 0, 0, 0, 0]],
    ] as [[String: Any]] {
        var width = 3
        var stages = [TransformStage]()
        #expect(throws: ColorError.self) {
            try ColorConversion.decode(
                base.merging(bad) { _, b in b }, width: &width, stages: &stages, boundedInk: false)
        }
    }
}

@Suite struct PlanTests {
    @Test(arguments: RenderingIntent.allCases, [BlackPointMode.off, .colorSyncOption, .neutralXYZScale])
    func linkedDisplayP3IdentityDecodesProfileCurves(intent: RenderingIntent, blackPoint: BlackPointMode) throws {
        let p3 = try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
        let conversion = try ColorConversion.make(from: p3, to: p3, options: .init(intent: intent, blackPoint: blackPoint))
        #expect(conversion.route == .colorSync)
        let plan = try #require(conversion.inspectPlan(linearDisplayP3: true).plan)
        #expect(plan.inputs == 3 && plan.outputs == 3)
        try #require(plan.stages.count == 3)
        let curves = try ["rTRC", "gTRC", "bTRC"].map { tag -> ParametricCurve in
            guard case .parametric(let curve)? = p3.profile.toneCurves[tag] else {
                throw ColorError("Expected a Display P3 parametric curve.")
            }
            return curve
        }
        for (channel, stage) in plan.stages.enumerated() {
            guard case .parametric(let lane, let curve, true) = stage else {
                Issue.record("Expected a signed ICC decode stage.")
                continue
            }
            #expect(lane == channel && curve == curves[channel])
        }
        let nominal: SIMD4<Double> = [0.5, 0.25, 0.75, 17]
        let extended: SIMD4<Double> = [-0.02, 1.25, -0.7, -17]
        for sample in [nominal, extended] {
            let cpu = try conversion.linearDisplayP3(sample)
            let evaluated = try plan.referenceEvaluate(sample)
            for c in 0..<3 {
                let expected = copysign(TransferFunction.parametric(curves[c]).decode(abs(sample[c])), sample[c])
                #expect(cpu[c] == expected)
                #expect(evaluated[c] == expected)
                #expect(abs(expected - TransferFunction.sRGB.decode(sample[c])) < 0.00002)
            }
        }
        #expect(try conversion.convert([Float(0.5), 0.25, 0.75]) == [0.5, 0.25, 0.75])
        if intent == .relativeColorimetric && blackPoint == .off {
            print("Display P3 identity", try conversion.linearDisplayP3(nominal))
        }
    }

    @Test(arguments: RenderingIntent.allCases)
    func displayP3IdentityRetainsOwnedISOReference(intent: RenderingIntent) throws {
        let p3 = try AppleProfile.colorSyncNamed(kColorSyncDisplayP3Profile.takeUnretainedValue())
        let conversion = try ColorConversion.make(from: p3, to: p3, options: .init(intent: intent, blackPoint: .iso18619))
        #expect(conversion.route == .owned(.specification))
        let reference = try ICCConversion(from: p3.profile, to: p3.profile, intent: intent,
                                          policy: .specification, compensateBlack: true)
        let sample: SIMD4<Double> = [-0.02, 1.25, 0.75, 17]
        #expect(try conversion.linearDisplayP3(sample) == reference.linearRGB(sample))
        let plan = try #require(conversion.inspectPlan(linearDisplayP3: true).plan)
        #expect(try plan.referenceEvaluate(sample) == reference.linearRGBPlan().referenceEvaluate(sample))
    }

    @Test func oneChannelMatrixRejectsAmbiguousForms() throws {
        let matrix = [[Float(1), 0, 0, 0], [1, 0, 0, 0], [1, 0, 0, 0]]
        let gray: [String: Any] = [
            "com.apple.cmm.Matrix": matrix,
            "com.apple.cmm.OneChannelInputMatrix": true,
            "com.apple.cmm.OneChannelActiveMatrix": false,
        ]
        let malformed: [[String: Any]] = [
            ["com.apple.cmm.OneChannelInputMatrix": false],
            ["com.apple.cmm.OneChannelActiveMatrix": true],
            ["com.apple.cmm.BPC": [Float(0), 0]],
            ["com.apple.cmm.Matrix": [[Float(1), 1, 0, 0], matrix[1], matrix[2]]],
            ["com.apple.cmm.Matrix": [[Float(1), 0, 0, 0.001], matrix[1], matrix[2]]],
            ["com.apple.cmm.Matrix": [[Float(0.99), 0, 0, 0], matrix[1], matrix[2]]],
            ["com.apple.cmm.Matrix": [matrix[0], matrix[1], [1, 0, 0]]],
        ]
        func decode(_ row: [String: Any], inputs: Int, qualified: Bool) throws -> TransformPlan {
            var width = inputs
            var stages = [TransformStage]()
            try ColorConversion.decode(row, width: &width, stages: &stages, boundedInk: false,
                                       allowOneChannelInputMatrix: qualified)
            return try TransformPlan(inputs: inputs, stages: stages)
        }
        let plan = try decode(gray, inputs: 1, qualified: true)
        #expect(plan.outputs == 3 && plan.stages.count == 2)
        let expanded = try plan.referenceEvaluate([-0.25, 7, 8, 9])
        #expect(SIMD3(expanded.x, expanded.y, expanded.z) == SIMD3(repeating: -0.25))
        for row in malformed {
            #expect(throws: ColorError.self) { try decode(gray.merging(row) { _, b in b }, inputs: 1, qualified: true) }
        }
        #expect(throws: ColorError.self) { try decode(gray, inputs: 3, qualified: true) }
        #expect(throws: ColorError.self) { try decode(gray, inputs: 1, qualified: false) }
    }
}
