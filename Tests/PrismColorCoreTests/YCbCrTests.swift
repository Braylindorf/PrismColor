import simd
import Testing
import PrismColorCore

@Suite struct YCbCrTests {
    @Test(arguments: [CICPMatrixCoefficients.bt601_525, .bt601_625, .bt709, .bt2020NonConstant])
    func nonConstantLuminance(matrix: CICPMatrixCoefficients) throws {
        let transform = try YCbCr(matrix: matrix)
        let weights: SIMD3<Double>
        let blueExcursion, redExcursion: Double
        switch matrix {
        case .bt601_525, .bt601_625:
            // BT.601-7 Table 1 and §2.5.2.
            weights = SIMD3(0.299, 0.587, 0.114)
            (blueExcursion, redExcursion) = (1.772, 1.402)
        case .bt709:
            // BT.709-6 items 3.2–3.3.
            weights = SIMD3(0.2126, 0.7152, 0.0722)
            (blueExcursion, redExcursion) = (1.8556, 1.5748)
        default:
            // BT.2020-2 Table 4.
            weights = SIMD3(0.2627, 0.6780, 0.0593)
            (blueExcursion, redExcursion) = (1.8814, 1.4746)
        }
        #expect(transform.lumaCoefficients == weights)
        let encode = try TransformPlan(inputs: 3, stages: [transform.encodeStage()])
        let decode = try TransformPlan(inputs: 3, stages: [transform.decodeStage()])
        let fused = try TransformPlan(inputs: 3, stages: [
            transform.decodeStage(range: VideoRangeTransform(range: .narrow, packing: .msbPacked(bits: 12))),
        ])
        let rgbBasis: [SIMD3<Double>] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
        for (channel, rgb) in rgbBasis.enumerated() {
            let y = weights[channel]
            let signal = SIMD3(y, (rgb.z - y) / blueExcursion, (rgb.x - y) / redExcursion)
            // 12-bit code-value budgets: Double roundoff and Float row rounding respectively.
            #expect(codeError(transform.encode(rgb), signal, scale: [3504, 3584, 3584]) < 1e-9)
            #expect(codeError(transform.decode(signal), rgb, scale: SIMD3(repeating: 3504)) < 1e-9)
            #expect(codeError(try evaluate(encode, rgb), signal, scale: [3504, 3584, 3584]) < 0.005)
            #expect(codeError(try evaluate(decode, signal), rgb, scale: SIMD3(repeating: 3504)) < 0.005)
            // BT.2020-2 Table 5, 12-bit quantization, with the Apple TN2162 word shift.
            let read = (signal * SIMD3(3504, 3584, 3584) + SIMD3(256, 2048, 2048)) * (16.0 / 65535)
            #expect(codeError(try evaluate(fused, read), rgb, scale: SIMD3(repeating: 3504)) < 0.005)
        }
    }

    @Test(arguments: [CICPMatrixCoefficients.bt709, .bt2020NonConstant])
    func publishedColorBars(matrix: CICPMatrixCoefficients) throws {
        // SMPTE RP 219-2:2016 Tables A.1 (BT.2020) and B.1 (BT.709), 10-bit Pattern 1.
        let rgb: [SIMD3<Double>] = [
            [0.75, 0.75, 0.75], [0.75, 0.75, 0], [0, 0.75, 0.75], [0, 0.75, 0],
            [0.75, 0, 0.75], [0.75, 0, 0], [0, 0, 0.75],
        ]
        let hd: [SIMD3<Int>] = [
            [721, 512, 512], [674, 176, 543], [581, 589, 176], [534, 253, 207],
            [251, 771, 817], [204, 435, 848], [111, 848, 481],
        ]
        let uhd: [SIMD3<Int>] = [
            [721, 512, 512], [682, 176, 539], [548, 606, 176], [509, 270, 203],
            [276, 754, 821], [237, 418, 848], [103, 848, 485],
        ]
        let conversion = try YCbCr(matrix: matrix)
        let range = try VideoRangeTransform(range: .narrow, packing: .msbPacked(bits: 10))
        let plan = try TransformPlan(inputs: 3, stages: [conversion.decodeStage(range: range)])
        for (rgb, codes) in zip(rgb, matrix == .bt709 ? hd : uhd) {
            #expect(try range.quantize(conversion.encode(rgb)) == codes)
            // A 0.5-code error on each input can reach 1.5 RGB codes after the inverse matrix.
            let read = SIMD3<Double>(codes) * (64.0 / 65535)
            #expect(codeError(try evaluate(plan, read), rgb, scale: SIMD3(repeating: 876)) <= 1.5)
        }
    }

    @Test(arguments: [8, 10, 12, 16])
    func rangeEndpointsAndHeadroom(bits: Int) throws {
        // BT.601-7 §2.5.3, BT.709-6 items 4.6–4.7, BT.2020-2 Table 5 for narrow range;
        // BT.2100-3 Table 9 and H.273 v4 (07/2024) §8.3 eqs. 30–38 for depth scaling and full range.
        let factor = 1 << (bits - 8)
        let maximum = (1 << bits) - 1
        let neutral = 128 * factor
        let narrow = try VideoRangeTransform(range: .narrow, packing: .native(bits: bits))
        let full = try VideoRangeTransform(range: .full, packing: .native(bits: bits))
        let black = SIMD3(16 * factor, neutral, neutral)
        let white = SIMD3(235 * factor, neutral, neutral)
        #expect(try narrow.quantize(.zero) == black)
        #expect(try narrow.quantize([1, -0.5, 0.5]) == SIMD3(235 * factor, 16 * factor, 240 * factor))
        #expect(try full.quantize(.zero) == SIMD3(0, neutral, neutral))
        #expect(try full.quantize([1, -0.5, 0.5]) == SIMD3(maximum, 1, maximum))
        #expect(narrow.encode(.zero) == SIMD3<Double>(black) / Double(maximum))
        #expect(full.encode(.zero) == SIMD3<Double>(SIMD3(0, neutral, neutral)) / Double(maximum))
        let stage = try TransformPlan(inputs: 3, stages: [narrow.decodeStage()])
        let lower = SIMD3(factor, factor, neutral)
        let upper = SIMD3(maximum - factor, neutral, maximum - factor)
        let excursions = SIMD3(219, 224, 224) * Double(factor)
        for codes in [lower, black, white, upper] {
            let read = SIMD3<Double>(codes) / Double(maximum)
            let decoded = narrow.decode(read)
            let target = (SIMD3<Double>(codes) - SIMD3<Double>(black)) / excursions
            #expect(try narrow.quantize(decoded) == codes)
            #expect(codeError(decoded, target, scale: excursions) < 1e-9)
            // Budget < 0.02 code at 16 bits for Float scale/offset and product rounding.
            #expect(codeError(try evaluate(stage, read), target, scale: excursions) < 0.02)
        }
        #expect(narrow.decode(SIMD3<Double>(lower) / Double(maximum)).x < 0)
        #expect(narrow.decode(SIMD3<Double>(upper) / Double(maximum)).x > 1)
        let fullNeutral = Double(neutral) / Double(maximum)
        #expect(full.decode([1, fullNeutral, fullNeutral]) == SIMD3(1, 0, 0))
        // Full-range code 0 carries chroma below the nominal −0.5 endpoint.
        #expect(full.decode(.zero).y < -0.5)
        #expect(try full.quantize(full.decode(.zero)) == .zero)
    }

    @Test(arguments: [10, 12], [VideoSignalRange.narrow, .full])
    func everyMSBPackedCode(bits: Int, range: VideoSignalRange) throws {
        let native = try VideoRangeTransform(range: range, packing: .native(bits: bits))
        let packed = try VideoRangeTransform(range: range, packing: .msbPacked(bits: bits))
        let stage = try TransformPlan(inputs: 3, stages: [packed.decodeStage()])
        let maximum = (1 << bits) - 1
        let scale = SIMD3<Double>(repeating: Double(maximum))
        var doubleError = 0.0
        var stageError = 0.0
        for code in 0...maximum {
            // CVPixelBuffer.h for the 10-bit bi-planar formats and Apple TN2162 v216 for 12-bit words.
            let read = SIMD3(repeating: Double(code << (16 - bits)) / 65535)
            let reference = native.decode(SIMD3(repeating: Double(code) / Double(maximum)))
            doubleError = max(doubleError, codeError(packed.decode(read), reference, scale: scale))
            doubleError = max(doubleError, codeError(packed.encode(reference), read, scale: scale))
            stageError = max(stageError, codeError(try evaluate(stage, read), reference, scale: scale))
        }
        // Use full-container code units, a conservative scale even for narrow-range values.
        #expect(doubleError < 1e-9)
        #expect(stageError < 0.005)
    }

    @Test func floatAndInvalidSignalDescriptions() throws {
        let range = try VideoRangeTransform(range: .full, packing: .normalizedFloat)
        let plan = try TransformPlan(inputs: 3, stages: [range.decodeStage()])
        // H.273 v4 (07/2024) §8.3 lists nominal luma and chroma extrema in signal units.
        let signal = SIMD3<Double>(1, -0.5, 0.5)
        #expect(range.encode(signal) == signal)
        #expect(range.decode(signal) == signal)
        #expect(try evaluate(plan, signal) == signal)
        #expect(throws: ColorError.self) { try range.quantize(signal) }
        let integer = try VideoRangeTransform(range: .full, packing: .native(bits: 8))
        #expect(throws: ColorError.self) { try integer.quantize([.nan, 0, 0]) }
        #expect(throws: ColorError.self) { try VideoRangeTransform(range: .narrow, packing: .normalizedFloat) }
        #expect(throws: ColorError.self) { try VideoRangeTransform(range: .narrow, packing: .native(bits: -1)) }
        #expect(throws: ColorError.self) { try VideoRangeTransform(range: .full, packing: .msbPacked(bits: 8)) }
        #expect(throws: ColorError.self) { try YCbCr(matrix: .bt2020Constant) }
        #expect(throws: ColorError.self) { try ICtCp(transfer: .bt709) }
    }

    @Test func constantLuminancePrimaries() {
        // BT.2020-2 Table 4 with the smooth OETF and the published normalized primary extrema.
        // Values calculated independently from BT.2020-2 Table 4 and frozen to 15 decimals.
        let fixtures: [(SIMD3<Double>, SIMD3<Double>)] = [
            ([1, 0, 0], [0.503085202365792, -0.259276387278995, 0.5]),
            ([0, 1, 0], [0.823632266950074, -0.424477598659229, -0.479345909567898]),
            ([0, 0, 1], [0.209014575350528, 0.5, -0.121644434967748]),
            ([1, 1, 0], [0.970171652817051, -0.5, 0.030013542890010]),
            ([0, 1, 1], [0.859120992283557, 0.089052846820075, -0.5]),
            ([1, 1, 1], [1, 0, 0]),
            ([0, 0, 0], [0, 0, 0]),
        ]
        let conversion = BT2020ConstantLuminance()
        for (rgb, signal) in fixtures {
            // < 1e-8 at 12 bits covers Double evaluation and printed fixture rounding.
            #expect(codeError(conversion.encode(rgb), signal, scale: [3504, 3584, 3584]) < 1e-8)
            #expect(codeError(conversion.decode(signal), rgb, scale: SIMD3(repeating: 3504)) < 1e-8)
        }
    }

    @Test(arguments: [CICPTransferCharacteristics.pq, .hlg])
    func ictcpPrimariesAndPlans(transfer: CICPTransferCharacteristics) throws {
        // BT.2100-3 Tables 4–5 and 7 applied independently to normalized RGB-cube vertices.
        let rgb: [SIMD3<Double>] = [[0, 0, 0], [1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
        let pq: [SIMD3<Double>] = [
            [0.000000730955903, 0, 0], [1, 0, 0],
            [0.856694694763412, -0.198217945501596, 0.457499943516303],
            [0.948510266443513, -0.472467149573603, -0.116111360005652],
            [0.734091496519227, 0.283433810214305, -0.299949056642427],
        ]
        let hlg: [SIMD3<Double>] = [
            [0, 0, 0], [0.999999995066130, 0, 0],
            [0.745836794922968, -0.204926140210862, 0.441576977624177],
            [0.910040694481477, -0.487395973809294, -0.104831792945971],
            [0.504937567612299, 0.264999590816051, -0.338987224707154],
        ]
        let peak = transfer == .pq ? 10000.0 : 1.0
        let transform = try ICtCp(transfer: transfer)
        let encode = try TransformPlan(inputs: 3, stages: transform.encodeStages())
        let decode = try TransformPlan(inputs: 3, stages: transform.decodeStages())
        for (vertex, fixture) in zip(rgb, transfer == .pq ? pq : hlg) {
            let linear = vertex * peak
            let encoded = transform.encode(linear)
            let decoded = transform.decode(fixture)
            // 12-bit narrow-range scale. Float PQ power evaluation adds more error than matrix rounding alone.
            #expect(codeError(encoded, fixture, scale: [3504, 3584, 3584]) < 1e-8)
            #expect(codeError(try evaluate(encode, linear), fixture, scale: [3504, 3584, 3584]) < 0.05)
            // Round trip in starting linear units. The absolute peak fraction allows inverse-matrix cancellation.
            #expect(codeError(transform.decode(encoded), linear, scale: SIMD3(repeating: 1)) < peak * 1e-11)
            // Double fixtures allow 1e-11 relative above 1% of peak and 1e-13 of peak below.
            // The Float inverse compounds power and matrix roundoff. Near zero use 5e-5 of peak absolute.
            let planLinear = try evaluate(decode, fixture)
            for channel in 0..<3 {
                let scale = max(abs(linear[channel]), peak * 0.01)
                #expect(abs(decoded[channel] - linear[channel]) <= scale * 1e-11)
                #expect(abs(planLinear[channel] - decoded[channel]) <= max(abs(decoded[channel]) * 1e-4, peak * 5e-5))
            }
        }
    }

    @Test func chromaSiting() {
        // H.273 v4 (07/2024) §8.7 Table 8 and Figures 10–11, frame locations in luma texels.
        let offsets: [SIMD2<Double>] = [[0, 0.5], [0.5, 0.5], [0, 0], [0.5, 0], [0, 1], [0.5, 1]]
        for location in ChromaLocation.allCases {
            let offset = offsets[Int(location.rawValue)]
            #expect(location.lumaOffset(for: .yuv420) == offset)
            // H.266 v3 (09/2023) §6.2 Figure 2 for the row grid, projected horizontally for explicit tags.
            #expect(location.lumaOffset(for: .yuv422) == SIMD2(offset.x, 0))
        }
    }

    private func codeError(_ actual: SIMD3<Double>, _ expected: SIMD3<Double>, scale: SIMD3<Double>) -> Double {
        let difference = simd_abs((actual - expected) * scale)
        guard difference.x.isFinite, difference.y.isFinite, difference.z.isFinite else { return .infinity }
        return simd_reduce_max(difference)
    }

    // TransformPlan validates and stores stages. Mirror MetalProgram's row dot and per-channel transfer
    // in Float here to check stage parameters without a runtime dependency on PrismColorMetal.
    private func evaluate(_ plan: TransformPlan, _ input: SIMD3<Double>) throws -> SIMD3<Double> {
        var value = SIMD3<Float>(input)
        for stage in plan.stages {
            switch stage {
            case .matrix(let r, let g, let b):
                let sample = SIMD4(value, 1)
                value = SIMD3(simd_dot(r, sample), simd_dot(g, sample), simd_dot(b, sample))
            case .transfer(let channel, let function, let encoding):
                let sample = [value[channel]]
                value[channel] = encoding ? function.encode(sample)[0] : function.decode(sample)[0]
            default:
                throw ColorError("Unexpected video test stage.")
            }
        }
        return SIMD3<Double>(value)
    }
}
