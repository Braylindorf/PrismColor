import Foundation
import Metal
import PrismColorCore
import Testing

@Suite struct LogCurvesBroadcastTests {
    private static let max10 = 1023.0
    private static let curves: [LogCurve] = [
        .log3G10, .canonLog2, .canonLog3, .blackmagicFilmGen5, .fLog, .fLog2, .nLog, .dLog,
    ]

    @Test func publishedMappingValues() {
        func check(
            _ curve: LogCurve, _ rows: [(linear: Double, code: Double)], budget: Double,
            scale: Double = Self.max10, offset: Double = 0
        ) {
            for (linear, code) in rows {
                let error = abs(curve.encode(linear) * scale + offset - code)
                #expect(error <= budget, "\(curve) at \(linear): \(error) code values")
            }
        }

        // RED 915-0187 Rev C, p. 5. Six decimal places allow half a unit in the last place
        // (0.000512 of a 10-bit code). The 184.322 row also rounds the scene-linear input.
        check(.log3G10, [
            (-0.01, 0), (0, 0.091551), (0.18, 0.333333), (1, 0.493449), (184.322, 1),
        ].map { ($0.0, $0.1 * Self.max10) }, budget: 0.000512)

        // Canon Log Gamma Curves (Nov 2018), Appendix [4], all Log 2 and Log 3 rows.
        // The table's scene-linear percentages are converted to reflectance using its 0.9 factor.
        // The published integer samples are rounded to the nearest 10-bit code.
        check(.canonLog2, [(0, 95), (0.18, 407), (0.9, 575), (7.2, 797), (14.4, 871), (57.6, 1020)], budget: 0.5)
        check(.canonLog3, [(0, 128), (0.18, 351), (0.9, 577), (7.2, 908), (14.4, 1020)], budget: 0.5)

        // Blackmagic Gen 5 Technical Reference (May 2021), printed p. 3 "Mapping Values".
        let film: [(Double, Double)] = [
            (0, 0.0924657534246575), (0.18, 0.3835616438356165), (1, 0.5304896249573048),
            (10, 0.7302219538415439), (40, 0.8506949973834717), (100, 0.9303398518999735),
        ]
        // The normalized column has 16 decimal places. Allow 1e-9 full-range 10-bit codes
        // for Double arithmetic, plus the input rounding for the separate 222.86 row.
        check(.blackmagicFilmGen5, film.map { ($0.0, $0.1 * Self.max10) }, budget: 1e-9)
        check(.blackmagicFilmGen5, [(222.86, Self.max10)], budget: 0.0005)
        // The same table lists rounded 10-bit video levels (64–940), so allow half a code.
        check(.blackmagicFilmGen5, [(0, 145), (0.18, 400), (1, 529), (10, 704), (40, 809), (100, 879), (222.86, 940)],
              budget: 0.5, scale: 940 - 64, offset: 64)

        // Fujifilm F-Log v1.2 and F-Log2 v1.1, §2-2; DJI X9 D-Log rev. 1.0, p. 4,
        // native-EI reflectance table. These values are rounded to whole 10-bit codes.
        check(.fLog, [(0, 95), (0.18, 470), (0.9, 705)], budget: 0.5)
        check(.fLog2, [(0, 95), (0.18, 400), (0.9, 570)], budget: 0.5)
        check(.dLog, [(0, 95), (0.18, 408), (0.9, 586)], budget: 0.5)
        // Nikon N-Log v1.0.0 §2 defines the gray reflectance and the two branch cuts.
        // Its code values there are frozen below from the equations.
    }

    @Test func frozenV1Encoding() {
        let fixtures: [(LogCurve, Double, Double)] = [
            // Values calculated from the cited forward equations. Negative inputs reflect the
            // published gray or linear cut, or extend its toe past the code-zero point.
            (.log3G10, -0.02, -0.151927),
            (.log3G10, 0.18, 0.33333291202599186),
            (.canonLog2, -0.18, -0.21252644203794913),
            (.canonLog2, 0.18, 0.39825469203794917),
            (.canonLog3, -0.18, -0.09314499037393553),
            (.canonLog3, 0, 0.12512219),
            (.canonLog3, 0.18, 0.3433893703739355),
            (.blackmagicFilmGen5, -0.005, 0.051047723762645054),
            (.blackmagicFilmGen5, 0.18, 0.38356164383561653),
            (.fLog, -0.00089, 0.08508928841),
            (.fLog, 0.18, 0.45931845866162124),
            (.fLog2, -0.000889, 0.085041279171),
            (.fLog2, 0.18, 0.39100724189123004),
            (.nLog, -0.015, -0.12437262789637153),
            (.nLog, 0.18, 0.3636677701171387),
            (.nLog, 0.328, 0.4416312310951134),
            (.dLog, 0.0078, 0.139895),
            (.dLog, 0.18, 0.3987645561893306),
        ]
        for (curve, linear, code) in fixtures {
            // 1e-9 full-range 10-bit codes covers Double libm and oracle rounding.
            #expect(abs(curve.encode(linear, behavior: .v1) - code) * Self.max10 <= 1e-9, "\(curve) at \(linear)")
        }
    }

    @Test func frozenV1Decoding() {
        let fixtures: [(LogCurve, Double, Double)] = [
            // Endpoints, black, and cuts calculated independently from the cited inverse equations.
            (.log3G10, -0.151927, -0.02),
            (.log3G10, 1, 184.32234764032498),
            (.canonLog2, 0, -0.014726903701747047),
            (.canonLog2, 1, 59.23450201202016),
            (.canonLog3, 0, -0.0738133400250836),
            (.canonLog3, 0.12512219, 0),
            (.canonLog3, 1, 14.668301411196483),
            (.blackmagicFilmGen5, 0, -0.01116250026609362),
            (.blackmagicFilmGen5, 1, 222.86094420380755),
            (.fLog, 0, -0.010630485651236872),
            (.fLog, 1, 7.281324880488497),
            (.fLog2, 0, -0.010553373666864367),
            (.fLog2, 1, 58.250874019561095),
            (.nLog, 0, -0.0075),
            (.nLog, 0.4418377321603128, 0.3284622600554351),
            (.nLog, 1, 14.78086344050015),
            (.dLog, 0.14, 0.007817427385892119),
            (.dLog, 1, 41.99939267086707),
        ]
        for (curve, code, linear) in fixtures {
            // Double libm: 1e-12 relative above unit reflectance, 1e-12 absolute below it.
            #expect(abs(curve.decode(code, behavior: .v1) - linear) <= 1e-12 * max(1, abs(linear)), "\(curve) at \(code)")
        }
    }

    @Test(arguments: curves) func branchJoinsAndMonotonicity(curve: LogCurve) {
        for encoding in [true, false] {
            let cuts = Self.joins(for: curve).map { encoding ? $0.linear : $0.code }
            let evaluate: (Double) -> Double = { encoding ? curve.encode($0) : curve.decode($0) }
            let input = Self.samples(for: curve, encoding: encoding).sorted()
            for (a, b) in zip(input, input.dropFirst()) {
                if cuts.contains(where: { a <= $0 && $0 <= b }) { continue }
                #expect(evaluate(a) <= evaluate(b), "\(curve) at \(a) and \(b), encoding \(encoding)")
            }
        }
        for join in Self.joins(for: curve) {
            // 0.000000000001 on either side isolates the published branches.
            let belowCode = curve.encode(join.linear - 1e-12)
            let aboveCode = curve.encode(join.linear + 1e-12)
            let belowLinear = curve.decode(join.code - 1e-12)
            let aboveLinear = curve.decode(join.code + 1e-12)
            #expect(abs(belowCode - join.encodeBelow) * Self.max10 < 2e-8)
            #expect(abs(aboveCode - join.encodeAbove) * Self.max10 < 2e-8)
            // All join linears are below unit reflectance. Allow 3e-12 absolute for the
            // small offset from the cut and Double arithmetic.
            #expect(abs(belowLinear - join.decodeBelow) < 3e-12)
            #expect(abs(aboveLinear - join.decodeAbove) < 3e-12)
        }
    }

    @Test(arguments: curves) func roundTrips(curve: LogCurve) {
        // The bounds are just above each curve's error from the published joins and DJI's
        // rounded inverse across this domain. All other curves need only Double headroom.
        let budget: (code10: Double, linear: Double) =
            switch curve {
            case .canonLog3: (0.000003, 1.2e-9)
            case .fLog: (0.104, 0.0000122)
            case .fLog2: (0.000037, 4.3e-9)
            case .nLog: (0.136, 0.00030)
            case .dLog: (0.0021, 0.0000021)
            default: (1e-9, 1e-11)
            }

        for code in Self.samples(for: curve, encoding: false) {
            let error = abs(curve.encode(curve.decode(code)) - code) * Self.max10
            #expect(error <= budget.code10, "\(curve) at \(code): \(error) code values")
        }
        for linear in Self.samples(for: curve, encoding: true) {
            let error = abs(curve.decode(curve.encode(linear)) - linear)
            #expect(error <= budget.linear, "\(curve) at \(linear): \(error) scene-linear units")
        }
    }

    @Test(arguments: curves) func floatAgreesWithDouble(curve: LogCurve) {
        for encoding in [true, false] {
            let inputs = Self.floatSamples(for: curve, encoding: encoding)
            let results = encoding ? curve.encode(inputs) : curve.decode(inputs)
            Self.checkSinglePrecision(results, inputs: inputs, curve: curve, encoding: encoding)
        }
    }

    @Test(
        .enabled(if: MTLCreateSystemDefaultDevice() != nil, "No system Metal device for broadcast log curves."),
        arguments: curves
    )
    func metalAgreesWithDouble(curve: LogCurve) throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let source = """
            #include <metal_stdlib>
            using namespace metal;
            kernel void evaluateCurve(
                device const float *inputs [[buffer(0)]],
                device float *outputs [[buffer(1)]],
                constant uint &encoding [[buffer(2)]],
                uint i [[thread_position_in_grid]]
            ) {
                const float x = inputs[i];
                outputs[i] = encoding ? \(curve.metalExpression(input: "x", encoding: true))
                                      : \(curve.metalExpression(input: "x", encoding: false));
            }
            """
        let options = MTLCompileOptions()
        options.mathMode = .safe
        let library = try device.makeLibrary(source: source, options: options)
        let function = try #require(library.makeFunction(name: "evaluateCurve"))
        let pipeline = try device.makeComputePipelineState(function: function)

        for encoding in [true, false] {
            let inputs = Self.floatSamples(for: curve, encoding: encoding)
            let input = try inputs.withUnsafeBytes { bytes in
                let address = try #require(bytes.baseAddress)
                return try #require(device.makeBuffer(bytes: address, length: bytes.count, options: .storageModeShared))
            }
            let output = try #require(device.makeBuffer(length: input.length, options: .storageModeShared))
            let command = try #require(queue.makeCommandBuffer())
            let encoder = try #require(command.makeComputeCommandEncoder())
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBuffer(output, offset: 0, index: 1)
            var direction: UInt32 = encoding ? 1 : 0
            encoder.setBytes(&direction, length: MemoryLayout<UInt32>.size, index: 2)
            encoder.dispatchThreads(
                MTLSize(width: inputs.count, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: pipeline.threadExecutionWidth, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            try #require(command.status == .completed, "\(String(describing: command.error))")

            let values = output.contents().bindMemory(to: Float.self, capacity: inputs.count)
            let results = Array(UnsafeBufferPointer(start: values, count: inputs.count))
            Self.checkSinglePrecision(results, inputs: inputs, curve: curve, encoding: encoding)
        }
    }

    @Test func vLogMatchesPanasonicReferenceManual() {
        // Panasonic V-Log/V-Gamut Reference Manual Rev. 1.0 (Nov 2014), §§3.1–3.3,
        // with the published inputs and outputs extended through both end codes.
        func encode(_ linear: Double) -> Double {
            linear < 0.01 ? 5.6 * linear + 0.125 : 0.241514 * log10(linear + 0.00873) + 0.598206
        }
        func decode(_ code: Double) -> Double {
            code < 0.181 ? (code - 0.125) / 5.6 : pow(10, (code - 0.598206) / 0.241514) - 0.00873
        }

        let curve = TransferFunction.vLog
        let codes = (-1...1024).map { Double($0) / Self.max10 }
        let linearCut = 0.01
        let codeCut = 0.181
        for code in codes + [codeCut.nextDown, codeCut, codeCut.nextUp] {
            let expected = decode(code)
            // Double: 1e-12 relative above unit reflectance, 1e-12 absolute below it.
            #expect(abs(curve.decode(code) - expected) <= 1e-12 * max(1, abs(expected)), "V-Log code \(code)")
        }
        for linear in codes.map(decode) + [linearCut.nextDown, linearCut, linearCut.nextUp] {
            // 1e-9 of a 10-bit code covers Double arithmetic in the forward direction.
            #expect(abs(curve.encode(linear) - encode(linear)) * Self.max10 <= 1e-9, "V-Log linear \(linear)")
        }

        // Fig. 2.2 rounds to whole 10-bit codes, then §2 defines 12-bit codes as four
        // times those rounded results. The 12-bit check uses Panasonic's left shift.
        for (linear, code10, code12) in [(0.0, 128.0, 512.0), (0.18, 433, 1732), (0.9, 602, 2408)] {
            let code = curve.encode(linear) * Self.max10
            #expect(abs(code - code10) <= 0.5)
            #expect(code.rounded() * 4 == code12)
        }
    }

    private struct Join {
        let linear: Double
        let code: Double
        let encodeBelow: Double
        let encodeAbove: Double
        let decodeBelow: Double
        let decodeAbove: Double

        init(_ linear: Double, _ code: Double, encode: (Double, Double), decode: (Double, Double)) {
            self.linear = linear
            self.code = code
            (encodeBelow, encodeAbove) = encode
            (decodeBelow, decodeAbove) = decode
        }
    }

    private static func joins(for curve: LogCurve) -> [Join] {
        // One-sided limits calculated from the published coefficients, including their rounding.
        switch curve {
        case .log3G10: [Join(-0.01, 0, encode: (0, 0), decode: (-0.01, -0.01))]
        case .canonLog2: [Join(0, 0.092864125, encode: (0.092864125, 0.092864125), decode: (0, 0))]
        case .canonLog3: [
            Join(-0.0126, 0.097465473, encode: (0.09746547023636, 0.0974654728),
                 decode: (-0.012599998740926, -0.012599999908883)),
            Join(0.0126, 0.15277891, encode: (0.1527789072, 0.152778909763641),
                 decode: (0.012600001275639, 0.012600000107682)),
        ]
        case .blackmagicFilmGen5: [
            Join(0.005, 0.13388378308667, encode: (0.13388378308667, 0.13388378308667), decode: (0.005, 0.005)),
        ]
        case .fLog: [
            Join(0.00089, 0.100537775223865, encode: (0.10063871159, 0.100537775223865),
                 decode: (0.000878445440731756, 0.00089)),
        ]
        case .fLog2: [
            Join(0.000889, 0.100686685370811, encode: (0.100686720829, 0.100686685370811),
                 decode: (0.000888995970414, 0.000889)),
        ]
        case .nLog: [
            Join(0.328, 452 / max10, encode: (0.441504598255002, 0.4416312310951134),
                 decode: (0.32876002002731, 0.3284622600554351)),
        ]
        case .dLog: [
            Join(0.0078, 0.14, encode: (0.139895, 0.139897015013075),
                 decode: (0.007817427385892119, 0.007817284753876398)),
        ]
        default: []
        }
    }

    private static func samples(for curve: LogCurve, encoding: Bool) -> [Double] {
        // Every full-range 10-bit code plus a guard code at each end. Map these codes to
        // scene-linear light for the encoding sweep and add exact and near-cut inputs.
        let codes = (-1...1024).map { Double($0) / max10 }
        let base = encoding ? codes.map { curve.decode($0) } + [0, 0.18, 1] : codes
        return base + joins(for: curve).flatMap { join in
            let cut = encoding ? join.linear : join.code
            return [cut, cut - 1e-12, cut + 1e-12, cut - 1e-6, cut + 1e-6]
        }
    }

    private static func floatSamples(for curve: LogCurve, encoding: Bool) -> [Float] {
        let inputs = samples(for: curve, encoding: encoding).map(Float.init)
        var cuts = joins(for: curve).map { Float(encoding ? $0.linear : $0.code) }
        if encoding && curve == .nLog {
            // The signed cube root is most sensitive to rounding near its zero (Nikon §2).
            cuts.append(-0.0075)
        }
        return inputs + cuts.flatMap { [$0.nextDown, $0, $0.nextUp] }
    }

    private static func checkSinglePrecision(
        _ results: [Float], inputs: [Float], curve: LogCurve, encoding: Bool
    ) {
        for (input, result) in zip(inputs, results) {
            #expect(result.isFinite, "\(curve) at \(input), encoding \(encoding)")
            let reference = encoding ? curve.encode(Double(input)) : curve.decode(Double(input))
            let error = abs(Double(result) - reference)
            if encoding {
                // 0.005 full-range 10-bit codes is 1/100 of a rounding unit. Includes the
                // Float branch choice at D-Log's rounded input cut.
                #expect(error * max10 <= 0.005, "\(curve) at \(input), encoding")
            } else {
                // 3e-5 relative above 0.01 reflectance, 3e-7 absolute below it. This covers
                // the Float branch choice at D-Log's rounded code cut and GPU transcendental rounding.
                #expect(error <= 3e-5 * max(0.01, abs(reference)), "\(curve) at \(input), decoding")
            }
        }
    }
}
