import Foundation
import PrismColorCore
import Testing
import simd

@Suite struct VideoSourceTests {
    @Test func packedYCbCrNeutralIsUnchanged() throws {
        for bits in [10, 12] {
            let signal = VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: .bt709, range: .full)
            let descriptor = try VideoSourceDescriptor(pixelFormat: 0, width: 1, height: 1, layout: .biPlanarYCbCr,
                chroma: .yuv444, packing: .msbPacked(bits: bits), signal: signal, hasAlpha: false)
            let planes = try [VideoSourcePlane(width: 1, height: 1, components: 1, uInt16: [0]),
                              VideoSourcePlane(width: 1, height: 1, components: 2, uInt16: [32768, 32768])]
            let legacy = try VideoSourceFetch(descriptor: descriptor, planes: planes).fetchRGB()
            let corrected = try VideoSourceFetch(descriptor: descriptor, planes: planes, behavior: .v2).fetchRGB()
            #expect(legacy == corrected)
            #expect(abs(corrected[0] - SIMD4(0, 0, 0, 1)).max() < 1e-6)
        }
    }

    /// A grid over R′G′B′ that includes negative and above-white codes, and its Y′cCbcCrc image.
    private func grid() -> [SIMD3<Double>] {
        let steps = stride(from: -0.1, through: 1.1, by: 0.05).map { $0 }
        return steps.flatMap { r in steps.flatMap { g in steps.map { b in SIMD3(r, g, b) } } }
    }

    @Test func constantLuminanceSharedEquationsMatchTheReference() {
        let conversion = BT2020ConstantLuminance()
        for rgb in grid() {
            let signal = conversion.encode(rgb)
            // The shared equations are the reference's own operations in the same order: identical bits.
            #expect(conversion.sharedEquations(rgb, inverse: false) == signal)
            #expect(conversion.sharedEquations(signal, inverse: true) == conversion.decode(signal))
            // Float evaluates the same expressions. Budget in 12-bit narrow-range code values (docs/video.md "Accuracy budgets"): luma
            // excursion 3504, color differences 3584. Float pow carries most of the error.
            let float = SIMD3<Double>(conversion.sharedEquations(SIMD3<Float>(rgb), inverse: false))
            #expect(simd_reduce_max(simd_abs((float - signal) * SIMD3(3504, 3584, 3584))) < 0.01)
        }
    }

    @Test func constantLuminanceStage() throws {
        #expect(throws: ColorError.self) { try TransformPlan(inputs: 1, stages: [.constantLuminance(inverse: false)]) }
        let forward = try TransformPlan(inputs: 3, stages: [.constantLuminance(inverse: false)])
        let inverse = try TransformPlan(inputs: 3, stages: [.constantLuminance(inverse: true)])
        let conversion = BT2020ConstantLuminance()
        for rgb in grid() {
            let signal = try forward.referenceEvaluate(SIMD4(rgb, 0.5))
            #expect(SIMD3(signal.x, signal.y, signal.z) == conversion.encode(rgb) && signal.w == 0.5)
            let back = try inverse.referenceEvaluate(signal)
            #expect(SIMD3(back.x, back.y, back.z) == conversion.decode(conversion.encode(rgb)))
        }
    }

    @Test func referenceEvaluatorFollowsMetalLaneRules() throws {
        let plan = try TransformPlan(inputs: 4, stages: [
            .channels([2, 0, 1]),
            .sampled(channel: 0, samples: [0, 0.5, 1.5]),
            .matrix(SIMD4(1, 0, 0, 0.25), SIMD4(0, 2, 0, 0), SIMD4(0, 0, 1, -1)),
            .clampUnit(channel: 1),
            .clampNegative,
        ])
        let out = try plan.referenceEvaluate(SIMD4(0.2, 0.7, 0.75, 9))
        // Lane 0 = sample(0.75) = 0.5 + 0.5·(1.5 − 0.5) = 1.0, then + 0.25. Lane 1 = 2·0.2 clamped. Lane 2 =
        // 0.7 − 1 clamped to 0. The channel map dropped lane 3 to zero.
        #expect(out == SIMD4(1.25, 0.4, 0, 0))
        let lab = try TransformPlan(inputs: 3, stages: [.xyzToLab])
        #expect(throws: ColorError.self) { try lab.referenceEvaluate(.zero) }
    }

    private func signal(_ matrix: CICPMatrixCoefficients, _ range: VideoSignalRange = .narrow,
                        location: ChromaLocation? = nil) -> VideoSignalDescription {
        VideoSignalDescription(primaries: .bt709, transfer: .bt709, matrix: matrix, range: range,
                               chromaLocation: location)
    }

    @Test func descriptorValidation() throws {
        let yuv = try VideoSourceDescriptor(
            pixelFormat: 0x7834_3230, width: 1921, height: 1081, layout: .biPlanarYCbCr, chroma: .yuv420,
            packing: .msbPacked(bits: 10), signal: signal(.bt709, location: .topLeft), hasAlpha: false)
        #expect(yuv.planes == [
            VideoPlaneDescriptor(width: 1921, height: 1081, components: 1),
            VideoPlaneDescriptor(width: 961, height: 541, components: 2),
        ])
        #expect(yuv.chromaOffset() == ChromaLocation.topLeft.lumaOffset(for: .yuv420))
        let defaultSiting = try VideoSourceDescriptor(
            pixelFormat: 0, width: 4, height: 4, layout: .biPlanarYCbCr, chroma: .yuv422,
            packing: .native(bits: 8), signal: signal(.bt709), hasAlpha: false)
        #expect(defaultSiting.chromaOffset() == ChromaLocation.left.lumaOffset(for: .yuv422))

        func rejects(_ layout: VideoPlaneLayout, _ chroma: VideoChromaSampling, _ packing: SamplePacking,
                     _ description: VideoSignalDescription, alpha: Bool = false, width: Int = 16) {
            #expect(throws: ColorError.self) {
                try VideoSourceDescriptor(pixelFormat: 0, width: width, height: 16, layout: layout, chroma: chroma,
                                          packing: packing, signal: description, hasAlpha: alpha)
            }
        }
        rejects(.biPlanarYCbCr, .yuv420, .native(bits: 8), signal(.bt709), width: 0)
        rejects(.biPlanarYCbCr, .yuv420, .native(bits: 8), signal(.bt709), width: VideoSourceDescriptor.maximumDimension + 1)
        rejects(.biPlanarYCbCr, .yuv420, .native(bits: 8), signal(.bt709), alpha: true)
        rejects(.biPlanarYCbCr, .yuv420, .native(bits: 8), signal(.identity))
        rejects(.interleavedAYCbCr, .yuv422, .native(bits: 16), signal(.bt709), alpha: true)
        rejects(.interleavedRGBA, .yuv444, .normalizedFloat, signal(.bt709, .full), alpha: true)
        rejects(.biPlanarYCbCr, .yuv420, .msbPacked(bits: 8), signal(.bt709))
        rejects(.biPlanarYCbCr, .yuv420, .normalizedFloat, signal(.bt709))
    }

    @Test func packed422DescriptorValidation() throws {
        let limit = VideoSourceDescriptor.maximumDimension
        func descriptor(
            width: Int = 17, height: Int = 13, chroma: VideoChromaSampling = .yuv422,
            packing: SamplePacking = .native(bits: 16), matrix: CICPMatrixCoefficients = .bt709,
            hasAlpha: Bool = false
        ) throws -> VideoSourceDescriptor {
            try VideoSourceDescriptor(
                pixelFormat: 0x7632_3136, width: width, height: height, layout: .packedYCbCr422,
                chroma: chroma, packing: packing, signal: signal(matrix), hasAlpha: hasAlpha)
        }

        #expect(try descriptor().planes == [.init(width: 9, height: 13, components: 4)])
        #expect(try descriptor(width: 1, height: 1).planes == [.init(width: 1, height: 1, components: 4)])
        #expect(try descriptor(width: limit, height: limit).planes == [
            .init(width: limit / 2, height: limit, components: 4),
        ])
        #expect(try descriptor(matrix: .bt2020Constant).signalStages().count == 2)
        #expect(throws: ColorError.self) { try descriptor(width: limit + 1) }
        #expect(throws: ColorError.self) { try descriptor(height: limit + 1) }
        #expect(throws: ColorError.self) { try descriptor(width: 0) }
        #expect(throws: ColorError.self) { try descriptor(height: 0) }
        #expect(throws: ColorError.self) { try descriptor(chroma: .yuv444) }
        #expect(throws: ColorError.self) { try descriptor(chroma: .yuv420) }
        #expect(throws: ColorError.self) { try descriptor(packing: .native(bits: 8)) }
        #expect(throws: ColorError.self) { try descriptor(packing: .msbPacked(bits: 10)) }
        #expect(throws: ColorError.self) { try descriptor(packing: .msbPacked(bits: 12)) }
        #expect(throws: ColorError.self) { try descriptor(matrix: .identity) }
        #expect(throws: ColorError.self) { try descriptor(matrix: .unspecified) }
        #expect(throws: ColorError.self) { try descriptor(matrix: .iCtCp) }
        #expect(throws: ColorError.self) { try descriptor(hasAlpha: true) }
    }

    @Test func signalStages() throws {
        func stages(_ matrix: CICPMatrixCoefficients, _ range: VideoSignalRange, _ packing: SamplePacking,
                    layout: VideoPlaneLayout = .biPlanarYCbCr) throws -> [TransformStage] {
            try VideoSourceDescriptor(pixelFormat: 0, width: 2, height: 2, layout: layout, chroma: .yuv444,
                                      packing: packing, signal: signal(matrix, range), hasAlpha: false).signalStages()
        }
        // Narrow 10-bit MSB-packed reads decode to R′G′B′ through one matrix, as YCbCr.decodeStage(range:).
        let ncl = try stages(.bt709, .narrow, .msbPacked(bits: 10))
        let range = try VideoRangeTransform(range: .narrow, packing: .msbPacked(bits: 10))
        let expected = try YCbCr(matrix: .bt709).decodeStage(range: range)
        guard ncl.count == 1, case .matrix(let a, let b, let c) = ncl[0], case .matrix(let x, let y, let z) = expected
        else { Issue.record("Expected one matrix stage."); return }
        #expect(a == x && b == y && c == z)

        let cl = try stages(.bt2020Constant, .narrow, .native(bits: 10))
        guard cl.count == 2, case .matrix = cl[0], case .constantLuminance(inverse: true) = cl[1] else {
            Issue.record("Expected a range matrix and an inverse constant-luminance stage."); return
        }
        #expect(try stages(.identity, .full, .normalizedFloat, layout: .interleavedRGBA).isEmpty)
        #expect(try stages(.identity, .full, .native(bits: 10), layout: .interleavedRGBA).isEmpty)
        #expect(throws: ColorError.self) { try stages(.iCtCp, .narrow, .native(bits: 10)) }
    }

    @Test func alphaPolicies() throws {
        let matrix = try TransformPlan(inputs: 3, stages: [.matrix(SIMD4(2, 0, 0, 0), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0))])
        let curve = try TransformPlan(inputs: 3, stages: [.transfer(channel: 0, function: .gamma(2), encoding: false)])
        try AlphaPolicy.associatedLinear.validate(matrix)
        #expect(throws: ColorError.self) { try AlphaPolicy.associatedLinear.validate(curve) }
        // An offset makes the matrix affine, which does not commute with alpha.
        let affine = try TransformPlan(inputs: 3, stages: [.matrix(SIMD4(1, 0, 0, 0.1), SIMD4(0, 1, 0, 0), SIMD4(0, 0, 1, 0))])
        #expect(throws: ColorError.self) { try AlphaPolicy.associatedLinear.validate(affine) }
        #expect(throws: ColorError.self) { try AlphaPolicy.associatedEmissive(threshold: 1).validate(curve) }
        #expect(throws: ColorError.self) { try AlphaPolicy.associatedEmissive(threshold: .nan).validate(curve) }

        // Emissive pixels (RGB > 0, A = 0) survive both associated policies.
        let emissive = SIMD4<Double>(0.5, 0.25, 0.125, 0)
        #expect(try AlphaPolicy.associatedLinear.referenceEvaluate(matrix, emissive) == SIMD4(1, 0.25, 0.125, 0))
        #expect(try AlphaPolicy.associatedEmissive().referenceEvaluate(curve, emissive) == SIMD4(0.25, 0.25, 0.125, 0))
        // Covered pixels unassociate, transform and reassociate: (0.6 / 0.5)² · 0.5 = 0.72.
        let covered = try AlphaPolicy.associatedEmissive().referenceEvaluate(curve, SIMD4(0.6, 0.2, 0.1, 0.5))
        #expect(abs(covered.x - 0.72) < 1e-15 && covered.w == 0.5)
        // At or below the threshold, color is light with full coverage.
        let faint = try AlphaPolicy.associatedEmissive(threshold: 0.01).referenceEvaluate(curve, SIMD4(0.5, 0, 0, 0.01))
        #expect(faint == SIMD4(0.25, 0, 0, 0.01))
    }
}

/// NaN reaching a sampled curve passes through instead of trapping on the integer index.
@Test func referenceEvaluatorPassesNaNThroughSampledCurves() throws {
    let plan = try TransformPlan(inputs: 3, stages: [.sampled(channel: 1, samples: [0, 0.5, 1])])
    let out = try plan.referenceEvaluate(SIMD4(0.25, .nan, 0.75, 1))
    #expect(out.x == 0.25 && out.y.isNaN && out.z == 0.75 && out.w == 1)
}
