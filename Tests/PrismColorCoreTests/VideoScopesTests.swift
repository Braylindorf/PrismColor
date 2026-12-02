import PrismColorCore
import simd
import Testing

@Suite struct VideoScopesTests {
    private typealias Scope = VideoScopes

    @Test(arguments: [CICPMatrixCoefficients.bt709, .bt2020NonConstant], VideoScopes.BarLevel.allCases)
    func colorBarBins(matrix: CICPMatrixCoefficients, level: VideoScopes.BarLevel) throws {
        let vector = try Scope.Vectorscope(size: 257, matrix: matrix)
        let luma = try Scope.Waveform(raster: vector.raster, layout: .luma, matrix: matrix)
        let paradeRaster = try Scope.Raster(width: 771, height: 257)
        let rgb = try Scope.Waveform(raster: paradeRaster, layout: .rgbParade, matrix: matrix)
        let ycc = try Scope.Waveform(raster: paradeRaster, layout: .yCbCrParade, matrix: matrix)
        let expected = barBins(matrix: matrix, level: level)
        let masks: [SIMD3<Double>] = [
            [1, 1, 1], [1, 1, 0], [0, 1, 1], [0, 1, 0], [1, 0, 1], [1, 0, 0], [0, 0, 1], [0, 0, 0],
        ]
        let high = level == .percent75 ? 0.75 : 1
        let highRow = level == .percent75 ? 74 : 21
        let targets = vector.targets(level: level)
        #expect(targets.map(\.bar) == [.yellow, .cyan, .green, .magenta, .red, .blue])
        for (index, bar) in Scope.ColorBar.allCases.enumerated() {
            let encoded = bar.rgb(level: level)
            #expect(encoded == masks[index] * high)
            let sample = Scope.Signal.rgb(encoded)
            let chroma = try #require(vector.chroma(for: sample))
            let levels = try #require(luma.values(for: sample))
            let rgbValues = try #require(rgb.values(for: sample))
            let yccValues = try #require(ycc.values(for: sample))
            #expect(vector.bin(for: chroma) == expected.vector[index])
            #expect(luma.bin(column: index, sourceWidth: 8, lane: 0, value: levels.x)
                == SIMD2(16 + 32 * index, expected.luma[index]))
            for lane in 0..<3 {
                let column = 16 + 32 * index + 257 * lane
                let row = masks[index][lane] == 0 ? 235 : highRow
                #expect(rgb.bin(column: index, sourceWidth: 8, lane: lane, value: rgbValues[lane]) == SIMD2(column, row))
                #expect(ycc.bin(column: index, sourceWidth: 8, lane: lane, value: yccValues[lane])
                    == SIMD2(column, expected.ycc[index][lane]))
            }
            if (1...6).contains(index) {
                let target = targets[index - 1]
                #expect(target.halfSize == 0.015)
                #expect(target.center == chroma)
                #expect(vector.bin(for: target.center) == expected.vector[index])
            }
        }
    }

    // Frozen pixels derived from BT.2111-3 Annex 1 Table 2 and the equations in
    // BT.709-6 items 3.2–3.3 and BT.2020-2 Table 4. Integer bins require exact agreement.
    private func barBins(
        matrix: CICPMatrixCoefficients, level: VideoScopes.BarLevel
    ) -> (vector: [SIMD2<Int>], luma: [Int], ycc: [SIMD3<Int>]) {
        switch (matrix == .bt709, level) {
        case (true, .percent75):
            return (
                [[128, 128], [32, 119], [150, 224], [54, 216], [202, 40], [106, 32], [224, 137], [128, 128]],
                [74, 86, 109, 120, 189, 201, 223, 235],
                [[52, 166, 166], [61, 222, 161], [77, 153, 222], [85, 209, 217],
                 [134, 122, 114], [142, 179, 109], [158, 109, 171], [166, 166, 166]])
        case (true, .percent100):
            return (
                [[128, 128], [0, 116], [157, 256], [29, 245], [227, 11], [99, 0], [256, 140], [128, 128]],
                [21, 36, 66, 82, 174, 190, 220, 235],
                [[15, 166, 166], [26, 241, 159], [47, 148, 241], [58, 224, 234],
                 [123, 108, 97], [134, 183, 90], [155, 90, 173], [166, 166, 166]])
        case (false, .percent75):
            return (
                [[128, 128], [32, 120], [155, 224], [59, 217], [197, 39], [101, 32], [224, 136], [128, 128]],
                [74, 84, 117, 126, 183, 193, 226, 235],
                [[52, 166, 166], [59, 222, 161], [82, 150, 222], [89, 207, 218],
                 [129, 125, 114], [136, 182, 109], [159, 109, 170], [166, 166, 166]])
        case (false, .percent100):
            return (
                [[128, 128], [0, 118], [164, 256], [35, 246], [221, 10], [92, 0], [256, 138], [128, 128]],
                [21, 34, 77, 90, 166, 179, 222, 235],
                [[15, 166, 166], [24, 241, 160], [54, 145, 241], [63, 220, 235],
                 [117, 111, 96], [126, 187, 90], [157, 90, 172], [166, 166, 166]])
        }
    }

    @Test(arguments: [8, 10, 12])
    func narrowRangeIRE(bits: Int) throws {
        // BT.709-6 item 3.4 and BT.2020-2 Table 5. Include both container endpoints.
        let f = 1 << (bits - 8)
        let maximum = (1 << bits) - 1
        let range = try VideoRangeTransform(range: .narrow, packing: .native(bits: bits))
        let raster = try Scope.Raster(width: 1, height: 257)
        let waveform = try Scope.Waveform(raster: raster, layout: .luma, matrix: .bt709)
        let highIRE = [8: 109.1324200913242, 10: 109.47488584474885, 12: 109.56050228310502]
        let fixture: [(code: Int, ire: Double, row: Int)] = [
            (0, -7.30593607305936, 251), (16 * f, 0, 235), (235 * f, 100, 21),
            (maximum, try #require(highIRE[bits]), bits == 12 ? 0 : 1),
        ]
        for (code, expected, row) in fixture {
            let read = SIMD3(Double(code), Double(128 * f), Double(128 * f)) / Double(maximum)
            let value = try #require(waveform.values(for: .yCbCr(range.decode(read)))).x
            // Allow Double rounding well below a billionth of a 12-bit code.
            #expect(abs(value - expected) * 3504 / 100 < 1e-9)
            #expect(waveform.bin(column: 0, sourceWidth: 1, lane: 0, value: value) == SIMD2(0, row))
        }
    }

    @Test func pqWaveform() throws {
        let raster = try Scope.Raster(width: 3, height: 257)
        let luma = try Scope.Waveform(raster: raster, layout: .luma, scale: .pq, matrix: .bt2020NonConstant)
        let rgb = try Scope.Waveform(raster: raster, layout: .rgbParade, scale: .pq, matrix: .bt2020NonConstant)
        // BT.2100-3 Table 4 inverse EOTF at the BT.2408 reference levels and PQ peak.
        let fixtures: [(Double, Double, Int)] = [
            (0.508078421517399, 100, 254), (0.5806888810416109, 203, 251),
            (0.751827096247041, 1000, 231), (1, 10000, 0),
        ]
        for (signal, nits, row) in fixtures {
            let light = try #require(luma.values(for: .rgb(SIMD3(repeating: signal)))).x
            // The relative budget covers Double power evaluation and decimal fixture rounding.
            #expect(abs(light - nits) / nits < 1e-12)
            #expect(luma.values(for: .yCbCr([signal, 0, 0]))?.x == light)
            #expect(luma.bin(column: 0, sourceWidth: 1, lane: 0, value: light) == SIMD2(1, row))
        }
        let sample = SIMD3(0.508078421517399, 0.5806888810416109, 0.751827096247041)
        let light = try #require(rgb.values(for: .rgb(sample)))
        #expect(simd_reduce_max(abs(light - SIMD3(100, 203, 1000)) / SIMD3(100, 203, 1000)) < 1e-12)
        let mixed = try #require(luma.values(for: .rgb(sample))).x
        #expect(abs(mixed - 223.204) / 223.204 < 1e-12)
        let signal = try YCbCr(matrix: .bt2020NonConstant).encode(sample)
        let fromYCbCr = try #require(luma.values(for: .yCbCr(signal))).x
        #expect(abs(fromYCbCr - mixed) / mixed < 1e-12)
        #expect(rgb.values(for: .rgb([-1, 0, 2])) == SIMD3(0, 0, 10000))
    }

    @Test func vectorGeometry() throws {
        let hd = try Scope.Vectorscope(size: 100, matrix: .bt709, gain: 2)
        #expect(hd.point(for: [0.125, -0.125]) == SIMD2(0.75, 0.75))
        #expect(hd.bin(for: [0.125, -0.125]) == SIMD2(75, 75))
        #expect(hd.bin(for: [0.25, 0.25]) == SIMD2(99, 0))
        #expect(hd.bin(for: [0.251, 0]) == nil)
        #expect(hd.chroma(for: .yCbCr([1.09, 0.125, -0.125])) == SIMD2(0.125, -0.125))
        #expect(hd.chroma(for: .rgb([0.73, 0.73, 0.73])) == .zero)
        let uhd = try Scope.Vectorscope(size: 100, matrix: .bt2020NonConstant)
        // Absolute direction-component tolerance covers Double normalization roundoff.
        #expect(simd_length(hd.skinToneDirection() - SIMD2(-0.7528007495246442, 0.6582484572827602)) < 1e-14)
        #expect(simd_length(uhd.skinToneDirection() - SIMD2(-0.7716501632040244, 0.6360471882079209)) < 1e-14)
    }

    @Test func chromaticityAndGamut() throws {
        // H.273 (07/2021) Table 2, entries 1, 12 and 9. Core tests construct the
        // equivalent encodings because the catalog depends on Core.
        let primaries: [[Chromaticity]] = [
            [.init(0.64, 0.33), .init(0.30, 0.60), .init(0.15, 0.06)],
            [.init(0.68, 0.32), .init(0.265, 0.690), .init(0.15, 0.06)],
            [.init(0.708, 0.292), .init(0.170, 0.797), .init(0.131, 0.046)],
        ]
        let d65 = SIMD2(0.3127, 0.3290)
        let uvD65 = SIMD2(0.1978300066428368, 0.468319994938791)
        let raster = try Scope.Raster(width: 1000, height: 1000)
        for p in primaries {
            let encoding = try RGBEncoding(red: p[0], green: p[1], blue: p[2], tone: GrayEncoding(transfer: .gamma(1)))
            for diagram in Scope.ChromaticityChart.Diagram.allCases {
                let chart = Scope.ChromaticityChart(raster: raster, diagram: diagram, encoding: encoding)
                let triangle = try #require(chart.gamutTriangle())
                let neutral = try #require(chart.coordinates(for: [1, 1, 1]))
                let basis: [SIMD3<Double>] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
                let vertices = [triangle.red, triangle.green, triangle.blue]
                // Absolute chromaticity tolerance accounts for Double matrix inversion and division.
                for i in 0..<3 {
                    let point = try #require(chart.coordinates(for: basis[i]))
                    #expect(simd_length(point - vertices[i]) < 1e-14)
                }
                if diagram == .xy {
                    #expect(vertices == p.map { SIMD2($0.x, $0.y) })
                    #expect(triangle.white == d65)
                    #expect(simd_length(neutral - d65) < 1e-14)
                    #expect(chart.bin(for: SIMD2(0.3127, 0.3290)) == SIMD2(312, 671))
                } else {
                    #expect(simd_length(triangle.white - uvD65) < 1e-14)
                    #expect(simd_length(neutral - uvD65) < 1e-14)
                    #expect(chart.bin(for: neutral) == SIMD2(197, 531))
                }
                let veryBright = try #require(chart.coordinates(for: SIMD3(repeating: .greatestFiniteMagnitude)))
                #expect(veryBright == neutral)
                #expect(chart.coordinates(for: .zero) == nil)
                #expect(chart.coordinates(for: [-1, -1, -1]) == nil)
                #expect(chart.coordinates(for: [.nan, 1, 1]) == nil)
                #expect(chart.bin(for: [0.5, -Double.leastNonzeroMagnitude]) == nil)
            }
        }
    }

    @Test func falseColorBoundaries() {
        let bands = Scope.FalseColor.bands()
        let cuts = [0.0, 0.01125, 0.045, 0.12727922061357855, 0.2545584412271571, 0.72, 1]
        let regions = Scope.FalseColor.Region.allCases
        let colors: [SIMD3<Double>] = [
            [0.4, 0, 0.65], [0, 0.25, 0.75], [0, 0.65, 0.85], [0.25, 0.3, 0.4],
            [0.15, 0.75, 0.35], [0.75, 0.7, 0.55], [1, 0.65, 0], [1, 0.2, 0.15],
        ]
        #expect(bands.map(\.region) == regions)
        #expect(bands.map(\.sRGB) == colors)
        for (i, cut) in cuts.enumerated() {
            guard let limit = bands[i].upperLimit else {
                Issue.record("Missing upper limit.")
                continue
            }
            #expect(abs(cut - limit) <= cut.ulp)
            #expect(Scope.FalseColor.band(for: limit.nextDown)?.region == regions[i])
            #expect(Scope.FalseColor.band(for: limit)?.region == regions[i == 0 ? 0 : i + 1])
            #expect(Scope.FalseColor.band(for: limit.nextUp)?.region == regions[i + 1])
        }
        #expect(Scope.FalseColor.band(for: 0.18)?.region == .middleGray)
        #expect(Scope.FalseColor.band(for: .infinity) == nil)
    }

    @Test func invalidInputsAndRasterBoundaries() throws {
        #expect(throws: ColorError.self) { try Scope.Raster(width: 0, height: 10) }
        #expect(throws: ColorError.self) { try Scope.Raster(width: 10, height: Int.max) }
        #expect(throws: ColorError.self) { try Scope.Vectorscope(size: 10, matrix: .bt709, gain: .nan) }
        #expect(throws: ColorError.self) { try Scope.Vectorscope(size: 10, matrix: .bt601_525) }
        let raster = try Scope.Raster(width: 3, height: 4)
        #expect(throws: ColorError.self) {
            try Scope.Waveform(raster: raster, layout: .yCbCrParade, scale: .pq, matrix: .bt709)
        }
        #expect(throws: ColorError.self) {
            try Scope.Waveform(raster: raster, layout: .luma, limits: -.infinity...1, matrix: .bt709)
        }
        #expect(throws: ColorError.self) {
            try Scope.Waveform(raster: Scope.Raster(width: 4, height: 4), layout: .rgbParade, matrix: .bt709)
        }
        #expect(raster.bin(at: [0, 0]) == SIMD2(0, 0))
        #expect(raster.bin(at: [0.5, 0.5]) == SIMD2(1, 2))
        #expect(raster.bin(at: [1, 1]) == SIMD2(2, 3))
        #expect(raster.bin(at: [1.nextUp, 1]) == nil)
        #expect(raster.bin(at: [.nan, 0.5]) == nil)
        let waveform = try Scope.Waveform(raster: raster, layout: .luma, matrix: .bt709)
        #expect(waveform.values(for: .rgb([1, .infinity, 0])) == nil)
        #expect(waveform.values(for: .yCbCr([1, 0, .nan])) == nil)
        #expect(waveform.bin(column: 0, sourceWidth: 0, lane: 0, value: 0) == nil)
        #expect(waveform.bin(column: 0, sourceWidth: 1, lane: 1, value: 0) == nil)
        #expect(waveform.bin(column: 0, sourceWidth: 1, lane: 0, value: 111) == nil)
        #expect(waveform.bin(column: 0, sourceWidth: 1, lane: 0, value: .nan) == nil)
        let vector = try Scope.Vectorscope(size: 1, matrix: .bt709)
        #expect(vector.bin(for: [.infinity, 0]) == nil)
        #expect(vector.bin(for: [0, 0]) == SIMD2(0, 0))
    }
}
