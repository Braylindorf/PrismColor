import CryptoKit
import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing

@Suite struct GamutCompressionTests {
    private static let forward = GamutCompression.reference
    private static let inverse = GamutCompression.reference(inverse: true, behavior: .v1)

    // ACES 1.3 RGC Specification, Equation 1: columns of TRA_1 (unit AP0 primaries in AP1).
    // The frozen RGB and distance pairs are independent decimal evaluations of Equations 2–5.
    private static let primaries: [(input: SIMD3<Double>, output: SIMD3<Double>, distance: SIMD3<Double>)] = [
        (SIMD3(1.4514393161, -0.0765537734, 0.0083161484),
         SIMD3(1.4514393161, 0.068847690517514452, 0.069646591825679694),
         SIMD3(0, 0.952565918703024134, 0.952015498648045962)),
        (SIMD3(-0.2365107469, 1.1762296998, -0.0060324498),
         SIMD3(-0.016103690442375436, 1.1762296998, 0.052013360563897019),
         SIMD3(1.013690940166800433, 0, 0.955779589162949124)),
        (SIMD3(-0.2149285693, -0.0996759264, 0.9977163014),
         SIMD3(-0.016905809866660859, 0.033432624535559149, 0.9977163014),
         SIMD3(1.016944506011316594, 0.966490850667021938, 0))
    ]

    @Test func referenceParametersAndLimitAnchors() {
        // ACES 1.3 RGC Specification, Equation 4: each input limit maps to distance one.
        #expect(Self.forward.thresholds == SIMD3(0.815, 0.803, 0.880))
        #expect(Self.forward.limits == SIMD3(1.147, 1.264, 1.312))
        #expect(Self.forward.power == 1.2)
        #expect(Self.forward.behavior == .v1)
        for lane in 0..<3 {
            var patch = SIMD3<Double>(repeating: 1)
            patch[lane] = 1 - Self.forward.limits[lane]
            let compressed = Self.forward.evaluate(patch)
            #expect(abs(compressed[lane]) <= 2e-15)
            var boundary = patch
            boundary[lane] = 0
            #expect(abs(Self.inverse.evaluate(boundary)[lane] - patch[lane]) <= 2e-15)
        }
    }

    @Test func frozenForwardAndInverseV1() {
        for fixture in Self.primaries {
            let compressed = Self.forward.evaluate(fixture.input)
            // A few Double ULPs in scene-linear units allow decimal coefficient and pow rounding.
            Self.expectClose(compressed, fixture.output, absolute: 2e-15)
            Self.expectClose(Self.inverse.evaluate(fixture.output), fixture.input, absolute: 2e-15)
            let achromatic = fixture.input.max()
            let distance = (SIMD3(repeating: achromatic) - compressed) / abs(achromatic)
            Self.expectClose(distance, fixture.distance, absolute: 2e-15)
            for lane in 0..<3 where fixture.input[lane] < 0 {
                #expect(compressed[lane] > fixture.input[lane])
            }
        }

        // A = -1 in Equations 2, 3 and 5, with one channel at its threshold and one at its limit.
        let input = SIMD3(-1.0, -1.803, -2.312)
        let output = SIMD3(-1.0, -1.803, -2.0)
        Self.expectClose(Self.forward.evaluate(input), output, absolute: 2e-15)
        Self.expectClose(Self.inverse.evaluate(output), input, absolute: 2e-15)
    }

    @Test func academyIllustration() {
        // ACES 1.3 RGC Specification, Appendix C, "Gamut Compression" animation.
        let input = SIMD3(1.05, -1.5, 15.0)
        let achromatic = SIMD3<Double>(repeating: input.z)
        Self.expectClose((achromatic - input) / input.z, SIMD3(0.93, 1.1, 0), absolute: 2e-15)

        let compressed = Self.forward.evaluate(input)
        let distance = (achromatic - compressed) / input.z
        let publishedDistance = SIMD3(0.9083, 0.9665, 0)
        let publishedRGB = SIMD3(1.3755, 0.5025, 15)
        // The figure prints normalized distances to four decimals and scales those rounded values
        // by A to reconstruct RGB. Propagate half a printed digit into the scene-linear budget.
        Self.expectClose(distance, publishedDistance, absolute: 0.00005)
        for lane in 0..<3 {
            let relative = abs(compressed[lane] - publishedRGB[lane]) / abs(publishedRGB[lane])
            #expect(relative <= input.z * 0.00005 / abs(publishedRGB[lane]))
        }
        #expect(compressed.z == input.z)
    }

    @Test func neutralsAndProtectedChannelsAreExact() {
        let t = Self.forward.thresholds
        for stage in [Self.forward, Self.inverse] {
            // Unit exposure from Equation 4 and the 0.1 floor from the Implementation Guide, Appendix A.
            for exposure in [-1.0, -0.1, -0.0, 0.0, 0.1, 1.0] {
                let patch = SIMD3(repeating: exposure)
                let result = stage.evaluate(patch)
                #expect((0..<3).allSatisfy { result[$0].bitPattern == patch[$0].bitPattern })
            }
            for fraction in [0.1, 1.0] {
                for patch in [SIMD3(1 - t.x * fraction, 1 - t.y * fraction, 1),
                              SIMD3(-1, -1 - t.y * fraction, -1 - t.z * fraction)] {
                    #expect(stage.evaluate(patch) == patch)
                }
            }
            // With A = 0, Equations 3 and 5 zero every channel, even when some start negative.
            #expect(stage.evaluate(SIMD3(0, -Self.forward.limits.y, -Self.forward.limits.z)) == .zero)
        }
    }

    @Test func configurableParametersAndInverseDomain() throws {
        // Implementation Guide §Parametric Version: zero threshold and upper UI limit of two.
        // At p = 1, Equation 4 simplifies to s = 2 and d_c = 2d/(2+d).
        let thresholds = SIMD3<Double>.zero, limits = SIMD3<Double>(repeating: 2)
        let forward = try GamutCompression(thresholds: thresholds, limits: limits, power: 1)
        let inverse = try GamutCompression(thresholds: thresholds, limits: limits, power: 1, inverse: true)
        #expect(forward.evaluate(SIMD3(1, -1, -1)) == SIMD3(1, 0, 0))
        #expect(inverse.evaluate(SIMD3(1, 0, 0)) == SIMD3(1, -1, -1))
        // Red lies at t + s and blue is past it. Channels inside the domain still decompress.
        let input = SIMD3(-1.0, 1.0, -2.0)
        #expect(inverse.evaluate(input) == input)
        #expect(inverse.evaluateFloat(SIMD3<Float>(input)) == SIMD3<Float>(input))
        #expect(inverse.evaluate(SIMD3(1, 0, -1)) == SIMD3(1, -1, -1))

        for invalid in [-0.1, 1, Double(1).nextDown, .infinity, .nan] {
            #expect(throws: ColorError.self) {
                try GamutCompression(thresholds: SIMD3(invalid, 0, 0), limits: limits, power: 1)
            }
        }
        for invalid in [0, 0.1, 1, .infinity, .nan, Double.greatestFiniteMagnitude] {
            #expect(throws: ColorError.self) {
                try GamutCompression(thresholds: thresholds, limits: SIMD3(2, invalid, 2), power: 1)
            }
        }
        for invalid in [-1, 0, .infinity, .nan, Double.leastNonzeroMagnitude, Double.greatestFiniteMagnitude] {
            #expect(throws: ColorError.self) {
                try GamutCompression(thresholds: thresholds, limits: limits, power: invalid)
            }
        }
        #expect(throws: ColorError.self) {
            try TransformPlan(inputs: 4, stages: [.gamutCompress(forward)])
        }
        var emitter = MetalStageEmitter()
        _ = try emitter.emit(.gamutCompress(forward))
        #expect(emitter.coefficients == [0, 0, 0, 2, 2, 2, 1, 1])
    }

    @Test(arguments: [false, true]) func parameterValuesKeepMetalSource(inverse: Bool) throws {
        let reference = GamutCompression.reference(inverse: inverse)
        let adjusted = try GamutCompression(thresholds: [0.6, 0.7, 0.8], limits: [1.2, 1.3, 1.4],
                                            power: 1, inverse: inverse)
        let first = try reference.metalStatements(base: 7)
        let second = try adjusted.metalStatements(base: 7)
        #expect(first.source == second.source)
        #expect(first.coefficients.count == second.coefficients.count)
        #expect(first.coefficients != second.coefficients)
    }

    @Test func roundTripInsideDistanceLimits() {
        var errors = ErrorMaxima()
        for patch in Self.patches() {
            errors.include(Self.inverse.evaluate(Self.forward.evaluate(patch)), expected: patch)
        }
        print("RGC Double round trip", errors)
        // Allow for cancellation and inverse curvature through l. The sweep stays within 5.85e-15
        // relative, 4.45e-16 below the floor and 7.11e-15 scene-linear overall.
        #expect(errors.relative <= 2e-14)
        #expect(errors.belowFloor <= 2e-15)
        #expect(errors.absolute <= 5e-14)
    }

    @Test func forwardAtExtremeExposures() {
        // Appendix A's exposure invariance also applies when A minus the channel would overflow.
        let bright = Double.greatestFiniteMagnitude
        let unit = Self.forward.evaluate(SIMD3(1, -1, 1))
        #expect(Self.forward.evaluate(SIMD3(bright, -bright, bright)) == unit * bright)

        // Equations 4–5 tend to (1 - t - s) * A in the blue channel as distance grows.
        let dim = Double.leastNormalMagnitude
        let result = Self.forward.evaluate(SIMD3(dim, dim, -bright))
        #expect(abs(result.z / dim - (-0.0268214578384228704)) <= 2e-15)
    }

    @Test(arguments: [false, true]) func packedFloat4OnMetal(inverse: Bool) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let stage = GamutCompression.reference(inverse: inverse)
        let plan = try TransformPlan(inputs: 3, stages: [.gamutCompress(stage)])
        let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
        let structured = Self.primaries.map { inverse ? $0.output : $0.input } + [
            SIMD3(0, -Self.forward.limits.y, -Self.forward.limits.z),
            SIMD3(1 - Self.forward.limits.x, 1, 1 - Self.forward.limits.z)
        ]
        let exact = [SIMD3<Double>(repeating: -1), SIMD3<Double>(repeating: -0.0), SIMD3<Double>(repeating: 1)]
        let patches = Self.patches().map { inverse ? Self.forward.evaluate($0) : $0 } + structured + exact
        let input = patches.enumerated().map { i, patch in
            SIMD4<Float>(SIMD3<Float>(patch), i.isMultiple(of: 2) ? 0.1 : 1)
        }
        let length = input.count * MemoryLayout<SIMD4<Float>>.stride
        let source = try #require(device.makeBuffer(bytes: input, length: length))
        let output = try #require(device.makeBuffer(length: length))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        encoder.setBuffer(source, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        resources.bindTables(to: encoder)
        encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1),
                                threadsPerThreadgroup: .init(width: resources.samples.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed, "\(String(describing: command.error))")

        let results = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)
        var metalErrors = ErrorMaxima(), floatErrors = ErrorMaxima()
        for (index, pair) in zip(input, results).enumerated() {
            let (sample, result) = pair
            let rgb = SIMD3(sample.x, sample.y, sample.z)
            let expected = try plan.referenceEvaluate(SIMD4<Double>(sample))
            let expectedRGB = SIMD3(expected.x, expected.y, expected.z)
            let actual = SIMD3<Double>(SIMD3(result.x, result.y, result.z))
            #expect(result.w.bitPattern == sample.w.bitPattern)
            if index >= patches.count - exact.count {
                #expect(result.x.bitPattern == sample.x.bitPattern)
                #expect(result.y.bitPattern == sample.y.bitPattern)
                #expect(result.z.bitPattern == sample.z.bitPattern)
            }
            metalErrors.include(actual, expected: expectedRGB)
            floatErrors.include(SIMD3<Double>(stage.evaluateFloat(rgb)), expected: expectedRGB)
        }
        print("RGC \(inverse ? "inverse" : "forward") Metal vs Double", metalErrors, "Float vs Double", floatErrors)
        // Use the ACES 1.3 Implementation Guide Appendix A floor. The maxima are 3.10e-6 relative
        // and 2.84e-7 scene-linear below the floor. Allow 3× headroom for Float pow and inversion.
        for errors in [metalErrors, floatErrors] {
            #expect(errors.relative <= 1e-5)
            #expect(errors.belowFloor <= 1e-6)
        }
    }

    private static func patches() -> [SIMD3<Double>] {
        let t = forward.thresholds, l = forward.limits
        var patches = [SIMD3<Double>]()
        // Equation 4's threshold and limit anchors, and power-of-two exposure changes per Appendix A.
        for lane in 0..<3 {
            for distance in [SIMD3<Double>.zero, t, (t + l) / 2, l] {
                for achromatic in [-8.0, -0.1, 0.1, 1.0, 8.0] {
                    var patch = SIMD3(repeating: achromatic) - distance * abs(achromatic)
                    patch[lane] = achromatic
                    patches.append(patch)
                }
            }
        }
        // Hash a counter for reproducible distances from zero through each Equation 4 limit.
        for index in 0..<1024 {
            let bytes = withUnsafeBytes(of: UInt32(index).littleEndian) { Array(SHA256.hash(data: Data($0))) }
            let fractions = SIMD3(Double(bytes[0]), Double(bytes[1]), Double(bytes[2])) / Double(UInt8.max)
            let magnitude = Double(sign: .plus, exponent: Int(bytes[3] % 12) - 8, significand: 1)
            let achromatic = index.isMultiple(of: 2) ? magnitude : -magnitude
            var patch = SIMD3(repeating: achromatic) - l * fractions * magnitude
            patch[index % 3] = achromatic
            patches.append(patch)
        }
        return patches
    }

    private struct ErrorMaxima {
        var relative = 0.0, belowFloor = 0.0, absolute = 0.0

        mutating func include(_ actual: SIMD3<Double>, expected: SIMD3<Double>) {
            for lane in 0..<3 {
                let error = abs(actual[lane] - expected[lane])
                #expect(error.isFinite)
                absolute = max(absolute, error)
                if abs(expected[lane]) >= 0.1 {
                    relative = max(relative, error / abs(expected[lane]))
                } else {
                    belowFloor = max(belowFloor, error)
                }
            }
        }
    }

    private static func expectClose(_ actual: SIMD3<Double>, _ expected: SIMD3<Double>, absolute: Double) {
        for lane in 0..<3 {
            #expect(abs(actual[lane] - expected[lane]) <= absolute)
        }
    }
}
