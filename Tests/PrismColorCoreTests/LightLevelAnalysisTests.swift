import PrismColorCore
import Testing

@Suite struct LightLevelAnalysisTests {
    private typealias Analysis = LightLevelAnalysis

    @Test func frameAndClipFixtures() throws {
        let highlight = try Analysis.analyzeFrame(
            [SIMD3<Double>(repeating: 1_000), .zero, .zero, .zero], width: 2, height: 2, behavior: .v1)
        let field = try Analysis.analyzeFrame(
            [SIMD3<Float>](repeating: SIMD3(repeating: 203), count: 4), width: 2, height: 2)
        let mix = try Analysis.analyzeFrame(
            [SIMD3<Double>(17, 2, 0), SIMD3(0, 400, 12), SIMD3(5, 4, 600), SIMD3(200, 100, 0)],
            width: 2, height: 2)

        // Integer maxima and these binary-exact means require exact agreement.
        #expect(highlight.maxLightLevel == 1_000)
        #expect(highlight.averageLightLevel == 250)
        #expect(field.maxLightLevel == 203)
        #expect(field.averageLightLevel == 203)
        #expect(mix.maxLightLevel == 600)
        #expect(mix.averageLightLevel == 304.25)

        var clip = Analysis.ClipAccumulator()
        #expect(Array(clip.contentLightLevel.coreVideoData) == [0, 0, 0, 0])
        clip.append(highlight)
        #expect(Array(clip.contentLightLevel.coreVideoData) == [0x03, 0xe8, 0x00, 0xfa])
        clip.append(field)
        clip.append(mix)
        #expect(clip.maxLightLevel == 1_000)
        #expect(clip.maxFrameAverageLightLevel == 304.25)
        #expect(Array(clip.contentLightLevel.coreVideoData) == [0x03, 0xe8, 0x01, 0x31])
    }

    @Test func integerPayloadFixtures() throws {
        for (input, code): (Double, UInt16) in [
            (0, 0), (0.125, 1), (202.25, 203), (203, 203), (65_534, 65_534),
            (65_534.25, 65_535), (65_535, 65_535), (65_535.25, 65_535), (70_000, 65_535),
        ] {
            let frame = try Analysis.analyzeFrame([SIMD3(repeating: input)], width: 1, height: 1)
            var clip = Analysis.ClipAccumulator()
            clip.append(frame)
            #expect(clip.contentLightLevel.maxContentLightLevel == code)
            #expect(clip.contentLightLevel.maxFrameAverageLightLevel == code)
        }
    }

    @Test func invalidChannelsKeepActivePixels() throws {
        let frame = try Analysis.analyzeFrame(
            [SIMD3<Double>(-.infinity, .infinity, .nan), SIMD3(-40, .nan, 100), SIMD3(-3, -2, -1),
             SIMD3(200, .infinity, -5)], width: 2, height: 2)
        #expect(frame.maxLightLevel == 200)
        #expect(frame.averageLightLevel == 75)
        expectHistogram(frame, [0: 3, 5: 1])
    }

    @Test func linearLuminanceHistogramFixture() throws {
        let frame = try Analysis.analyzeFrame(
            [SIMD3<Double>.zero, SIMD3(repeating: 9.75), SIMD3(repeating: 9.765625),
             SIMD3(1_000, 0, 0), SIMD3(0, 1_000, 0), SIMD3(0, 0, 1_000),
             SIMD3(repeating: 203), SIMD3(repeating: 1_000), SIMD3(repeating: 10_000),
             SIMD3(repeating: 10_001)], width: 5, height: 2)
        // Equal-width bins derive from BT.2020 Table 4 weights and include the top endpoint.
        expectHistogram(frame, [0: 2, 1: 1, 6: 1, 20: 1, 26: 1, 69: 1, 102: 1, 1023: 1])
        #expect(frame.maxLightLevel == 10_001)
    }

    @Test func pqDecodeFixture() throws {
        let frame = try Analysis.analyzeFrame(
            [SIMD3<Float>(repeating: 0.5), SIMD3(repeating: 1), SIMD3(-0.1, .infinity, .nan),
             SIMD3(repeating: 1.25)], width: 2, height: 2, input: .pq)
        // ST 2084 gives 92.2457089941 cd/m² at code 0.5. Allow 1e-9 cd/m² for pow and fixture precision.
        #expect(frame.maxLightLevel == 10_000)
        #expect(abs(frame.averageLightLevel - 5_023.061427248525) < 1e-9)
        expectHistogram(frame, [0: 1, 9: 1, 1023: 2])

        let color = try Analysis.analyzeFrame([SIMD3<Double>(0.5, 0.25, 0.75)], width: 1, height: 1, input: .pq)
        #expect(abs(color.maxLightLevel - 983.3778555870275) < 1e-9)
        #expect(color.averageLightLevel == color.maxLightLevel)
        expectHistogram(color, [8: 1])
    }

    @Test func frameReductionOrderAndOverflow() throws {
        let large = 9_007_199_254_740_992.0
        let ordered = try Analysis.analyzeFrame(
            [SIMD3(large, 0, 0), SIMD3(1, 0, 0), SIMD3(1, 0, 0), .zero], width: 2, height: 2)
        // Each +1 rounds back to the running sum in the left-to-right Double fold.
        #expect(ordered.averageLightLevel == 2_251_799_813_685_248)

        let biggest = Double.greatestFiniteMagnitude
        let overflowing = try Analysis.analyzeFrame(
            [SIMD3(biggest, 0, 0), SIMD3(biggest, 0, 0), .zero, .zero], width: 2, height: 2)
        #expect(overflowing.maxLightLevel == biggest)
        #expect(overflowing.averageLightLevel == biggest / 2)
        expectHistogram(overflowing, [0: 2])
    }

    @Test func invalidFrameSizes() {
        let empty: [SIMD3<Double>] = []
        let one = [SIMD3<Double>.zero]
        #expect(throws: ColorError.self) { try Analysis.analyzeFrame(empty, width: 0, height: 1) }
        #expect(throws: ColorError.self) { try Analysis.analyzeFrame(one, width: -1, height: -1) }
        #expect(throws: ColorError.self) { try Analysis.analyzeFrame(empty, width: 1, height: 1) }
        #expect(throws: ColorError.self) { try Analysis.analyzeFrame(one, width: 1, height: 2) }
        #expect(throws: ColorError.self) { try Analysis.analyzeFrame(one, width: Int.max, height: 2) }
    }

    private func expectHistogram(_ frame: Analysis.FrameStatistics, _ occupied: [Int: Int]) {
        #expect(frame.luminanceHistogram == (0..<1_024).map { occupied[$0, default: 0] })
    }
}
