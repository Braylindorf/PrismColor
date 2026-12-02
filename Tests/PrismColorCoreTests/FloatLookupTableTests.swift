import PrismColorCore
import Testing

@Suite struct FloatLookupTableTests {
    private let cubeSamples: [SIMD3<Float>] = [
        // At lattice index (r, g, b), the output is (2rg + b − 3, 2gb + r, 2br − g).
        SIMD3(-3, 0, 0), SIMD3(-3, 1, 0), SIMD3(-3, 2, 0),
        SIMD3(-3, 0, -1), SIMD3(-1, 1, -1), SIMD3(1, 2, -1),
        SIMD3(-3, 0, -2), SIMD3(1, 1, -2), SIMD3(5, 2, -2),

        SIMD3(-2, 0, 0), SIMD3(-2, 1, 2), SIMD3(-2, 2, 4),
        SIMD3(-2, 2, -1), SIMD3(0, 3, 1), SIMD3(2, 4, 3),
        SIMD3(-2, 4, -2), SIMD3(2, 5, 0), SIMD3(6, 6, 2),

        SIMD3(-1, 0, 0), SIMD3(-1, 1, 4), SIMD3(-1, 2, 8),
        SIMD3(-1, 4, -1), SIMD3(1, 5, 3), SIMD3(3, 6, 7),
        SIMD3(-1, 8, -2), SIMD3(3, 9, 2), SIMD3(7, 10, 6),
    ]

    private func cube(_ interpolation: FloatLookupTable.Interpolation) throws -> FloatLookupTable.Cube {
        try .init(gridSize: 3, samples: cubeSamples, interpolation: interpolation)
    }

    private func shaper() throws -> FloatLookupTable.Shaper {
        try .init(samples: [SIMD3(-0.5, 0.25, 0), SIMD3(0.375, 0.5, 0.5), SIMD3(1.5, 1.25, 1)],
                  domainMin: SIMD3(-2, 0, 2), domainMax: SIMD3(2, 4, 10))
    }

    @Test func frozenCubeV1() throws {
        let trilinear = try FloatLookupTable(cube: cube(.trilinear))
        let tetrahedral = try FloatLookupTable(cube: cube(.tetrahedral))

        // At RGB (3/8, 1/4, 1/8), the fractions are (3/4, 1/2, 1/4).
        // Trilinear weights the rg, gb and br cross terms by the products of the fractions.
        // The R-G-B tetrahedron weights them by the smaller fraction in each pair.
        let fixtures: [(input: SIMD3<Double>, trilinear: SIMD3<Double>, tetrahedral: SIMD3<Double>)] = [
            (SIMD3(0.375, 0.25, 0.125), SIMD3(-2, 1, -0.125), SIMD3(-1.75, 1.25, 0)),
            (SIMD3(0.375, 0.125, 0.25), SIMD3(-2.125, 1, 0.5), SIMD3(-2, 1.25, 0.75)),
            (SIMD3(0.25, 0.375, 0.125), SIMD3(-2, 0.875, -0.5), SIMD3(-1.75, 1, -0.25)),
            (SIMD3(0.25, 0.125, 0.375), SIMD3(-2, 0.875, 0.5), SIMD3(-1.75, 1, 0.75)),
            (SIMD3(0.125, 0.375, 0.25), SIMD3(-2.125, 1, -0.5), SIMD3(-2, 1.25, -0.25)),
            (SIMD3(0.125, 0.25, 0.375), SIMD3(-2, 1, -0.125), SIMD3(-1.75, 1.25, 0)),
            (SIMD3(0.875, 0.625, 0.25), SIMD3(1.875, 3, 0.5), SIMD3(2, 3.25, 0.75)),
            (SIMD3(1, 1, 1), SIMD3(7, 10, 6), SIMD3(7, 10, 6)),
        ]
        // Inputs, samples and all intermediate weights are dyadic with enough precision for exact results.
        for fixture in fixtures {
            #expect(trilinear.apply(fixture.input, behavior: .v1) == fixture.trilinear)
            #expect(tetrahedral.apply(fixture.input, behavior: .v1) == fixture.tetrahedral)
        }
    }

    @Test func frozenShaperAndCompositionV1() throws {
        let shaper = try shaper()
        let shaperOnly = try FloatLookupTable(shaper: shaper)
        let trilinear = try FloatLookupTable(shaper: shaper, cube: cube(.trilinear))
        let tetrahedral = try FloatLookupTable(shaper: shaper, cube: cube(.tetrahedral))
        let fixtures: [(input: SIMD3<Double>, shaped: SIMD3<Double>,
                        trilinear: SIMD3<Double>, tetrahedral: SIMD3<Double>)] = [
            // R hits the middle knot, G the lower knot, and B is halfway to its middle knot.
            (SIMD3(0, 0, 4), SIMD3(0.375, 0.25, 0.25), SIMD3(-1.75, 1.25, 0.25), SIMD3(-1.5, 1.75, 0.5)),
            // B clamps in the shaper. The cube then clamps the shaper's R and G outputs.
            (SIMD3(-1, 4, 20), SIMD3(-0.0625, 1.25, 1), SIMD3(-1, 8, -2), SIMD3(-1, 8, -2)),
        ]
        for fixture in fixtures {
            #expect(shaperOnly.apply(fixture.input, behavior: .v1) == fixture.shaped)
            #expect(trilinear.apply(fixture.input, behavior: .v1) == fixture.trilinear)
            #expect(tetrahedral.apply(fixture.input, behavior: .v1) == fixture.tetrahedral)
        }
        #expect(shaperOnly.apply(SIMD3(-3, -1, 0)) == SIMD3(-0.5, 0.25, 0))
        #expect(shaperOnly.apply(SIMD3(3, 5, 12)) == SIMD3(1.5, 1.25, 1))

        let plan = try TransformPlan(inputs: 3, stages: [.floatLookup(tetrahedral)])
        let planned = try plan.referenceEvaluate(SIMD4(0, 0, 4, 0.375))
        #expect(planned == SIMD4(-1.5, 1.75, 0.5, 0.375))
        #expect(throws: ColorError.self) {
            try TransformPlan(inputs: 4, stages: [.floatLookup(tetrahedral)])
        }
    }

    @Test(arguments: FloatLookupTable.Interpolation.allCases)
    func affineTransformAtAndBetweenKnots(interpolation: FloatLookupTable.Interpolation) throws {
        func affine(_ v: SIMD3<Double>) -> SIMD3<Double> {
            let r = 0.13 + 0.81 * v.x - 0.06 * v.y + 0.23 * v.z
            let g = -0.11 + 0.28 * v.x + 1.27 * v.y - 0.32 * v.z
            let b = 0.37 - 0.29 * v.x + 0.17 * v.y - 0.43 * v.z
            return SIMD3(r, g, b)
        }

        let n = 5
        let lower = SIMD3<Float>(-2, -1, 2)
        let upper = SIMD3<Float>(2, 3, 6)
        var samples: [SIMD3<Float>] = []
        for b in 0..<n {
            for g in 0..<n {
                for r in 0..<n {
                    samples.append(SIMD3<Float>(affine(SIMD3(Double(r), Double(g), Double(b)) / Double(n - 1))))
                }
            }
        }
        let table = try FloatLookupTable(cube: .init(gridSize: n, samples: samples, domainMin: lower,
                                                     domainMax: upper, interpolation: interpolation))

        // Compare relative scene-linear RGB against the unrounded affine equations. Float32 rounding
        // dominates, including near zero where the error from larger neighboring samples can survive.
        // Both methods peak at 5.40e-8 relative above the floor and 1.20e-8 absolute at or below it.
        let floor = 0.25
        var maxAbsolute = 0.0
        var maxRelative = 0.0
        for b in 0...16 {
            for g in 0...16 {
                for r in 0...16 {
                    let normalized = SIMD3(Double(r), Double(g), Double(b)) / 16
                    let input = SIMD3<Double>(lower) + 4 * normalized
                    let output = table.apply(input, behavior: .v1)
                    let expected = affine(normalized)
                    for channel in 0..<3 {
                        let error = abs(output[channel] - expected[channel])
                        let magnitude = abs(expected[channel])
                        if magnitude > floor {
                            maxRelative = max(maxRelative, error / magnitude)
                        } else {
                            maxAbsolute = max(maxAbsolute, error)
                        }
                    }
                }
            }
        }
        print("Float LUT affine \(interpolation): max relative \(maxRelative), max absolute \(maxAbsolute)")
        #expect(maxRelative <= 1e-7)
        #expect(maxAbsolute <= 2e-8)
    }

    @Test(arguments: FloatLookupTable.Interpolation.allCases)
    func identityAndClampToPerAxisDomain(interpolation: FloatLookupTable.Interpolation) throws {
        var samples: [SIMD3<Float>] = []
        for b: Float in [2, 4] {
            for g: Float in [0, 4] {
                for r: Float in [-2, 0] {
                    samples.append(SIMD3(r, g, b))
                }
            }
        }
        let table = try FloatLookupTable(cube: .init(gridSize: 2, samples: samples, domainMin: SIMD3(-2, 0, 2),
                                                     domainMax: SIMD3(0, 4, 4), interpolation: interpolation))
        for sample in samples {
            #expect(table.apply(SIMD3<Double>(sample)) == SIMD3<Double>(sample))
        }
        #expect(table.apply(SIMD3(-1.25, 2, 3.75)) == SIMD3(-1.25, 2, 3.75))
        #expect(table.apply(SIMD3(-100, 100, -100)) == SIMD3(-2, 4, 2))
        #expect(table.apply(SIMD3(100, -100, 100)) == SIMD3(0, 0, 4))
    }

    @Test func tetrahedralTiePlanesAndDiagonalAreContinuous() throws {
        let table = try FloatLookupTable(cube: cube(.tetrahedral))
        let epsilon = 0x1p-40
        let ties: [(point: SIMD3<Double>, step: SIMD3<Double>)] = [
            (SIMD3(0.25, 0.25, 0.125), SIMD3(epsilon, 0, 0)),
            (SIMD3(0.25, 0.25, 0.375), SIMD3(epsilon, 0, 0)),
            (SIMD3(0.25, 0.125, 0.25), SIMD3(epsilon, 0, 0)),
            (SIMD3(0.25, 0.375, 0.25), SIMD3(epsilon, 0, 0)),
            (SIMD3(0.125, 0.25, 0.25), SIMD3(0, epsilon, 0)),
            (SIMD3(0.375, 0.25, 0.25), SIMD3(0, epsilon, 0)),
            (SIMD3(0.25, 0.25, 0.25), SIMD3(epsilon, 0, 0)),
            (SIMD3(0.25, 0.25, 0.25), SIMD3(0, epsilon, 0)),
            (SIMD3(0.25, 0.25, 0.25), SIMD3(0, 0, epsilon)),
        ]
        // Near these first-cell points the greatest per-axis slope is 4 units of relative scene light
        // per input unit, so movement on each side contributes at most 4ε (and both sides at most 8ε).
        let budget = 8 * epsilon
        var maxDelta = 0.0
        for (point, step) in ties {
            let center = table.apply(point, behavior: .v1)
            let before = table.apply(point - step, behavior: .v1)
            let after = table.apply(point + step, behavior: .v1)
            for channel in 0..<3 {
                // Relative error above one unit of scene light, absolute error below.
                let scale = max(1, abs(center[channel]))
                maxDelta = max(maxDelta, abs(before[channel] - center[channel]) / scale,
                               abs(after[channel] - center[channel]) / scale,
                               abs(after[channel] - before[channel]) / scale)
            }
        }
        print("Float LUT tetrahedral ties: max scaled error \(maxDelta)")
        #expect(maxDelta <= budget)
        // The three fractions are 1/2, so only the two diagonal endpoints contribute.
        #expect(table.apply(SIMD3(0.25, 0.25, 0.25), behavior: .v1) == SIMD3(-1.5, 1.5, 0.5))
    }

    @Test(arguments: FloatLookupTable.Interpolation.allCases)
    func floatBatchAndExtremeFiniteSamples(interpolation: FloatLookupTable.Interpolation) throws {
        let table = try FloatLookupTable(shaper: shaper(), cube: cube(interpolation))
        let pixels: [SIMD3<Float>] = [.zero, SIMD3(0, 0, 4), SIMD3(-1, 4, 20), SIMD3(-0.93, 1.23, 6.54)]
        let expected = pixels.map { SIMD3<Float>(table.apply(SIMD3<Double>($0), behavior: .v1)) }
        #expect(table.apply(pixels, behavior: .v1) == expected)
        #expect(table.apply([SIMD3<Float>](), behavior: .v1).isEmpty)

        let largest = Float.greatestFiniteMagnitude
        let low = SIMD3<Float>(repeating: -largest)
        let high = SIMD3<Float>(repeating: largest)
        let wideShaper = try FloatLookupTable.Shaper(samples: [low, high], domainMin: low, domainMax: high)
        let largeOutputs = try FloatLookupTable(cube: .init(
            gridSize: 2, samples: [low, high, low, high, low, high, low, high],
            domainMin: low, domainMax: high, interpolation: interpolation))
        let largeShaper = try FloatLookupTable(shaper: wideShaper)
        for lut in [largeOutputs, largeShaper] {
            #expect(lut.apply(SIMD3<Double>(low)) == SIMD3<Double>(low))
            #expect(lut.apply(SIMD3<Double>(high)) == SIMD3<Double>(high))
            #expect(lut.apply(SIMD3<Double>.zero) == .zero)
            #expect(lut.apply([low, .zero, high]) == [low, .zero, high])
        }
    }

    @Test func nonFiniteInputsHaveDefinedResults() throws {
        let shaperOnly = try FloatLookupTable(shaper: shaper())
        let both = try FloatLookupTable(shaper: shaper(), cube: cube(.trilinear))
        let nonFinite = SIMD3<Double>(.nan, .infinity, -.infinity)
        let shaped = shaperOnly.apply(nonFinite)
        #expect(shaped.x.isNaN && shaped.y == 1.25 && shaped.z == 0)
        let cubed = both.apply(nonFinite)
        #expect(cubed.x.isNaN && cubed.y.isNaN && cubed.z.isNaN)
        let cubeOnly = try FloatLookupTable(cube: cube(.tetrahedral))
        #expect(cubeOnly.apply(SIMD3(-.infinity, .infinity, .infinity)) == SIMD3(-1, 8, -2))
    }

    @Test func rejectsMalformedTables() {
        typealias Shaper = FloatLookupTable.Shaper
        typealias Cube = FloatLookupTable.Cube
        let rows = [SIMD3<Float>](repeating: .zero, count: 8)

        #expect(throws: ColorError.self) { try FloatLookupTable() }
        for grid in [1, 130, Int.min, Int.max] {
            #expect(throws: ColorError.self) { try Cube(gridSize: grid, samples: []) }
        }
        #expect(throws: ColorError.self) { try Cube(gridSize: 2, samples: []) }
        #expect(throws: ColorError.self) { try Cube(gridSize: 2, samples: rows + [.zero]) }
        #expect(throws: ColorError.self) { try Shaper(samples: [.zero]) }
        #expect(throws: ColorError.self) { try Shaper(samples: .init(repeating: .zero, count: 65_537)) }

        for upper: SIMD3<Float> in [SIMD3(1, 0, 1), SIMD3(1, 1, -1), SIMD3(.nan, 1, 1), SIMD3(1, .infinity, 1)] {
            #expect(throws: ColorError.self) { try Shaper(samples: rows, domainMax: upper) }
            #expect(throws: ColorError.self) { try Cube(gridSize: 2, samples: rows, domainMax: upper) }
        }
        let invalidLower = SIMD3<Float>(0, 0, -.infinity)
        #expect(throws: ColorError.self) { try Shaper(samples: rows, domainMin: invalidLower) }
        #expect(throws: ColorError.self) { try Cube(gridSize: 2, samples: rows, domainMin: invalidLower) }

        for invalid: Float in [.nan, .infinity, -.infinity] {
            var samples = rows
            samples[7].z = invalid
            #expect(throws: ColorError.self) { try Shaper(samples: samples) }
            #expect(throws: ColorError.self) { try Cube(gridSize: 2, samples: samples) }
        }
    }

    @Test func maximumTableSizes() throws {
        let shaper = try FloatLookupTable.Shaper(samples: .init(repeating: .zero, count: 65_536))
        let cube = try FloatLookupTable.Cube(
            gridSize: 129, samples: .init(repeating: SIMD3(-1, 2, 4), count: 129 * 129 * 129))
        let lut = try FloatLookupTable(shaper: shaper, cube: cube)
        try lut.validate()
        #expect(lut.apply(SIMD3<Double>.zero) == SIMD3(-1, 2, 4))
    }
}
