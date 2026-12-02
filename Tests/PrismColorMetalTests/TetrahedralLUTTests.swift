import CryptoKit
import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

@Suite struct TetrahedralLUTTests {
    private static let cubeMin = SIMD3<Float>(-2, 2, -8)
    private static let cubeMax = SIMD3<Float>(0, 6, 0)
    private static let sourceByteCap = 3_000

    @Test(arguments: [2, 17, 33, 65], FloatLookupTable.Interpolation.allCases)
    func randomCubesOnMetal(grid: Int, interpolation: FloatLookupTable.Interpolation) throws {
        let cube = try Self.randomCube(grid: grid, interpolation: interpolation)
        try Self.checkSweep(cube: cube, shaper: nil)
        try Self.checkSweep(cube: cube, shaper: Self.randomShaper())
    }

    @Test func maximumGridOnMetal() throws {
        let tetrahedral = try Self.randomCube(grid: 129, interpolation: .tetrahedral)
        let trilinear = try FloatLookupTable.Cube(gridSize: tetrahedral.gridSize, samples: tetrahedral.samples,
                                                domainMin: tetrahedral.domainMin, domainMax: tetrahedral.domainMax)
        for cube in [tetrahedral, trilinear] {
            try Self.checkSweep(cube: cube, shaper: nil)
            try Self.checkSweep(cube: cube, shaper: Self.randomShaper())
        }
    }

    @Test(arguments: FloatLookupTable.Interpolation.allCases)
    func dyadicGridPointsAreExact(interpolation: FloatLookupTable.Interpolation) throws {
        let grid = 17
        let cube = try Self.randomCube(grid: grid, interpolation: interpolation)
        let table = try FloatLookupTable(cube: cube)
        let plan = try TransformPlan(inputs: 3, stages: [.floatLookup(table)])
        let points = cube.samples.indices.map { index in
            let coordinate = SIMD3(Float(index % grid), Float(index / grid % grid), Float(index / (grid * grid)))
            return cube.domainMin + (cube.domainMax - cube.domainMin) * (coordinate / Float(grid - 1))
        }
        let results = try Self.run(MetalProgram(plan), rgb: points)
        let exact = zip(results, cube.samples).allSatisfy { actual, expected in
            actual.x.bitPattern == expected.x.bitPattern && actual.y.bitPattern == expected.y.bitPattern
                && actual.z.bitPattern == expected.z.bitPattern
        }
        #expect(exact, "Every dyadic grid point must match the stored Float32 bits")
    }

    @Test func tetrahedralTiePlanesUseRedThenGreenThenBlue() throws {
        let ties: [(SIMD3<Float>, Int, Int)] = [
            (SIMD3(0.5, 0.5, 0.25), 1, 3),
            (SIMD3(0.5, 0.5, 0.75), 4, 5),
            (SIMD3(0.5, 0.25, 0.5), 1, 5),
            (SIMD3(0.5, 0.75, 0.5), 2, 3),
            (SIMD3(0.25, 0.5, 0.5), 2, 6),
            (SIMD3(0.75, 0.5, 0.5), 1, 3),
            (SIMD3(0.5, 0.5, 0.5), 1, 3),
        ]
        for (point, edge, face) in ties {
            // A tie has a zero-weight vertex. Its signed zero still records which vertex was read.
            var samples = [SIMD3<Float>](repeating: .zero, count: 8)
            let minusZero = -Float.zero
            for index in [0, edge, face, 7] { samples[index] = SIMD3(repeating: minusZero) }
            let table = try FloatLookupTable(cube: .init(gridSize: 2, samples: samples, interpolation: .tetrahedral))
            let plan = try TransformPlan(inputs: 3, stages: [.floatLookup(table)])
            let expected = SIMD3<Float>(table.apply(SIMD3<Double>(point)))
            let results = try Self.run(MetalProgram(plan), rgb: [point])
            let actual = try #require(results.first)
            for channel in 0..<3 {
                #expect(expected[channel].bitPattern == minusZero.bitPattern, "\(point)")
                #expect(actual[channel].bitPattern == expected[channel].bitPattern, "\(point)")
            }
        }
    }

    @Test func frozenStatementsAndOutputsAtNonzeroBase() throws {
        let prefix: [Float] = [0, 1]
        let knots: [SIMD3<Float>] = [SIMD3(-0.25, 0, 0), SIMD3(0.75, 1, 1)]
        let vertices: [SIMD3<Float>] = [
            SIMD3(-4, 0, 8), SIMD3(2, -8, 4), SIMD3(3, 21, -2), SIMD3(4, 8, -4),
            SIMD3(7, 9, 15), SIMD3(0, 5, -8), SIMD3(-8, 4, 24), SIMD3(12, 16, -8),
        ]
        let table = try FloatLookupTable(shaper: .init(samples: knots),
                                        cube: .init(gridSize: 2, samples: vertices, interpolation: .tetrahedral))
        let plan = try TransformPlan(inputs: 3, stages: [.sampled(channel: 0, samples: prefix), .floatLookup(table)])
        let program = try MetalProgram(plan)
        let stage = try table.metalStatements(base: prefix.count)
        let digest = SHA256.hash(data: Data(stage.source.utf8)).map { String(format: "%02x", $0) }.joined()
        #expect(digest == "35a76e8051208ace274f164327021d0d89af67e8641945be4ec0a62d2ac68230")
        #expect(program.statements.hasSuffix(stage.source))
        #expect(program.coefficients == prefix + (knots + vertices).flatMap { [$0.x, $0.y, $0.z] })

        let input: [SIMD3<Float>] = [.zero, SIMD3(0.75, 0.25, 0.125), SIMD3(repeating: 1)]
        let expected: [SIMD3<Float>] = [SIMD3(-4, 0, 8), SIMD3(0.5, 1, 3.5), SIMD3(7, 13, 0)]
        #expect(try Self.run(program, rgb: input) == expected)
        for (sample, output) in zip(input, expected) {
            let reference = try plan.referenceEvaluate(SIMD4(SIMD3<Double>(sample), 0.375))
            #expect(reference == SIMD4(SIMD3<Double>(output), 0.375))
        }
        let lastBase = MetalStageEmitter.maximumCoefficients - stage.coefficients.count
        #expect(try table.metalStatements(base: lastBase).coefficients == stage.coefficients)
        #expect(throws: ColorError.self) { try table.metalStatements(base: lastBase + 1) }
    }

    @Test func wideAndNarrowDomainsMatchReference() throws {
        let large = Float.greatestFiniteMagnitude
        let small = Float.leastNormalMagnitude / 4
        let low = SIMD3(-large, -small, 2)
        let high = SIMD3(large, small, 5)
        let knots = [SIMD3(-large, -8, 16), SIMD3(large, 4, -32)]
        let shaper = try FloatLookupTable.Shaper(samples: knots, domainMin: low, domainMax: high)
        let vertices = (0..<8).map { SIMD3(knots[$0 & 1].x, knots[$0 >> 1 & 1].y, knots[$0 >> 2].z) }
        let cubes = try FloatLookupTable.Interpolation.allCases.map { interpolation in
            try FloatLookupTable(cube: .init(gridSize: 2, samples: vertices, domainMin: low, domainMax: high,
                                             interpolation: interpolation))
        }
        let input: [SIMD3<Float>] = [low, high, SIMD3(0, -small / 2, 3.5), SIMD3(0, small / 2, 3.5),
                                    SIMD3(.infinity, .infinity, -.infinity), SIMD3(.nan, .infinity, -.infinity)]
        for lut in [try FloatLookupTable(shaper: shaper)] + cubes {
            let plan = try TransformPlan(inputs: 3, stages: [.floatLookup(lut)])
            for (sample, actual) in zip(input, try Self.run(MetalProgram(plan), rgb: input)) {
                let expected = SIMD3<Float>(lut.apply(SIMD3<Double>(sample)))
                for c in 0..<3 {
                    #expect(expected[c].isNaN ? actual[c].isNaN : actual[c] == expected[c], "\(sample), \(actual)")
                }
            }
        }
    }

    @Test(arguments: FloatLookupTable.Interpolation.allCases)
    func cubeKeepsLargestFiniteSamplesFinite(interpolation: FloatLookupTable.Interpolation) throws {
        let sample = SIMD3(Float.greatestFiniteMagnitude, -Float.greatestFiniteMagnitude, 0)
        let cube = try FloatLookupTable.Cube(gridSize: 2, samples: Array(repeating: sample, count: 8),
                                           interpolation: interpolation)
        let lut = try FloatLookupTable(cube: cube)
        let plan = try TransformPlan(inputs: 3, stages: [.floatLookup(lut)])
        let point = SIMD3<Float>(0.7703729, 0.37597033, 0.004997713)
        let output = try #require(try Self.run(MetalProgram(plan), rgb: [point]).first)
        #expect(output.x.isFinite && output.y.isFinite)
        #expect(output.x >= sample.x.nextDown && output.y <= sample.y.nextUp)
    }

    private static func checkSweep(cube: FloatLookupTable.Cube, shaper: FloatLookupTable.Shaper?) throws {
        let table = try FloatLookupTable(shaper: shaper, cube: cube)
        let plan = try TransformPlan(inputs: 3, stages: [.floatLookup(table)])
        let program = try MetalProgram(plan)
        #expect(program.statements.utf8.count <= sourceByteCap)
        #expect(program.coefficients.count == 3 * (cube.samples.count + (shaper?.samples.count ?? 0)))

        let low = shaper?.domainMin ?? cube.domainMin
        let high = shaper?.domainMax ?? cube.domainMax
        let span = high - low
        var random = Sequence(state: 0x5071_8D61)
        var input = (0..<8192).map { _ in low + span * (random.rgb() * 1.25 - 0.125) }
        input += [low, high, low - span, high + span, SIMD3(low.x - 1, high.y + 1, low.z - 1),
                  SIMD3(high.x + 1, low.y - 1, high.z + 1), SIMD3(.infinity, -.infinity, high.z),
                  SIMD3(.nan, low.y, high.z)]

        var relative = 0.0, belowFloor = 0.0
        let floor = 1.0
        for (sample, actual) in zip(input, try run(program, rgb: input)) {
            let expected = table.apply(SIMD3<Double>(sample))
            if expected.x.isNaN {
                #expect(actual.x.isNaN && actual.y.isNaN && actual.z.isNaN)
                continue
            }
            for channel in 0..<3 {
                let error = abs(Double(actual[channel]) - expected[channel])
                if abs(expected[channel]) >= floor {
                    relative = error.isFinite ? max(relative, error / abs(expected[channel])) : .infinity
                } else {
                    belowFloor = error.isFinite ? max(belowFloor, error) : .infinity
                }
            }
        }
        print("Float LUT \(cube.gridSize)³ \(cube.interpolation), shaper \(shaper != nil): "
              + "relative \(relative), absolute below \(floor): \(belowFloor), source \(program.statements.utf8.count) bytes")
        // In LUT output units (docs/video.md "Accuracy budgets"), the cube-only maxima are 2.66e-6 relative and 4.52e-6 absolute.
        // The shaper rounds to Float before the cube. Steep slopes amplify that rounding to maxima
        // of 0.01032 relative and 0.01662 absolute across the sweep with a shaper.
        #expect(relative <= (shaper == nil ? 6e-6 : 0.02))
        #expect(belowFloor <= (shaper == nil ? 1e-5 : 0.025))
    }

    private static func randomCube(grid: Int, interpolation: FloatLookupTable.Interpolation) throws -> FloatLookupTable.Cube {
        var random = Sequence(state: 0x44B3_10EF)
        let samples = (0..<(grid * grid * grid)).map { _ in random.rgb() * 192 - 64 }
        return try .init(gridSize: grid, samples: samples, domainMin: cubeMin, domainMax: cubeMax,
                         interpolation: interpolation)
    }

    private static func randomShaper() throws -> FloatLookupTable.Shaper {
        var random = Sequence(state: 0x6B1A_FB01)
        let samples = (0..<11).map { _ in cubeMin + (cubeMax - cubeMin) * (random.rgb() * 1.25 - 0.125) }
        return try .init(samples: samples, domainMin: SIMD3(-0.75, -1.7, 3.25), domainMax: SIMD3(1.6, 2.3, 9.9))
    }

    private struct Sequence {
        var state: UInt64

        mutating func unit() -> Float {
            state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
            return Float(state >> 40) * 0x1p-24
        }

        mutating func rgb() -> SIMD3<Float> { SIMD3(unit(), unit(), unit()) }
    }

    private static func run(_ program: MetalProgram, rgb: [SIMD3<Float>]) throws -> [SIMD3<Float>] {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let resources = try MetalResources(program, device: device, options: VideoUniforms.compileOptions())
        let alphas: [Float] = [-0.0, 0.375, 1, Float(bitPattern: 0x7fc01234)]
        let input = rgb.enumerated().map { SIMD4($0.element, alphas[$0.offset % alphas.count]) }
        let length = input.count * MemoryLayout<SIMD4<Float>>.stride
        let source = try #require(device.makeBuffer(bytes: input, length: length))
        let output = try #require(device.makeBuffer(length: length))
        let command = try #require(queue.makeCommandBuffer())
        let encoder = try #require(command.makeComputeCommandEncoder())
        encoder.setComputePipelineState(resources.samples)
        encoder.setBuffer(source, offset: 0, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        resources.bindTables(to: encoder)
        encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup:
                                .init(width: resources.samples.threadExecutionWidth, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        try #require(command.status == .completed, "\(String(describing: command.error))")
        let results = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)
        #expect(zip(input, results).allSatisfy { $0.w.bitPattern == $1.w.bitPattern })
        return results.map { SIMD3($0.x, $0.y, $0.z) }
    }
}

/// A production-shaped table: a 4,096-knot log2 shaper over 16 stops around 0.18 into a smooth 33³ cube
/// (a mild saturation matrix and a 1/2.4 display power). Unlike the random cubes above, its slopes are those
/// of a real look, so the shaper's Float rounding stays near Float precision.
@Test(arguments: [FloatLookupTable.Interpolation.trilinear, .tetrahedral])
func productionShapedTableOnMetal(interpolation: FloatLookupTable.Interpolation) throws {
    let knots = 4096, grid = 33
    let low = 0.18 * pow(2.0, -8), high = 0.18 * pow(2.0, 8)
    let shaper = try FloatLookupTable.Shaper(
        samples: (0..<knots).map { i in
            let x = low + (high - low) * Double(i) / Double(knots - 1)
            return SIMD3<Float>(repeating: Float((log2(x / 0.18) + 8) / 16))
        },
        domainMin: SIMD3(repeating: Float(low)), domainMax: SIMD3(repeating: Float(high)))
    func look(_ u: SIMD3<Double>) -> SIMD3<Float> {
        let linear = SIMD3<Double>(pow(2, u.x * 16 - 8), pow(2, u.y * 16 - 8), pow(2, u.z * 16 - 8)) * 0.18
        let y: Double = 0.2126 * linear.x + 0.7152 * linear.y + 0.0722 * linear.z
        let gray = SIMD3<Double>(repeating: y)
        let saturated: SIMD3<Double> = simd_max(gray + (linear - gray) * 1.2, SIMD3<Double>.zero) / 16
        return SIMD3<Float>(Float(pow(saturated.x, 1 / 2.4)), Float(pow(saturated.y, 1 / 2.4)), Float(pow(saturated.z, 1 / 2.4)))
    }
    var samples = [SIMD3<Float>]()
    for b in 0..<grid { for g in 0..<grid { for r in 0..<grid {
        samples.append(look(SIMD3(Double(r), Double(g), Double(b)) / Double(grid - 1)))
    } } }
    let table = try FloatLookupTable(shaper: shaper, cube: .init(gridSize: grid, samples: samples, interpolation: interpolation))
    let plan = try TransformPlan(inputs: 3, stages: [.floatLookup(table)])
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
    var state: UInt64 = 0x1234_5678
    func unit() -> Double { state = state &* 6364136223846793005 &+ 1442695040888963407; return Double(state >> 11) / Double(1 << 53) }
    let input = (0..<16384).map { _ in SIMD4<Float>(Float(low + (high - low) * unit() * unit()), Float(low + (high - low) * unit() * unit()),
                                                   Float(low + (high - low) * unit() * unit()), 1) }
    let buffer = try #require(device.makeBuffer(bytes: input, length: input.count * 16))
    let output = try #require(device.makeBuffer(length: input.count * 16))
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(resources.samples)
    encoder.setBuffer(buffer, offset: 0, index: 1)
    encoder.setBuffer(output, offset: 0, index: 2)
    resources.bindTables(to: encoder)
    encoder.dispatchThreads(.init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    let gpu = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)
    var worst = 0.0
    for (sample, result) in zip(input, gpu) {
        let expected = table.apply(SIMD3<Double>(SIMD3<Float>(sample.x, sample.y, sample.z)))
        worst = max(worst, simd_reduce_max(simd_abs(SIMD3<Double>(SIMD3<Float>(result.x, result.y, result.z)) - expected)))
    }
    // Display-encoded output in [0, 1]: absolute error in 12-bit code values (docs/video.md "Accuracy budgets").
    print("Production-shaped Float LUT \(interpolation): maximum 12-bit code error \(worst * 4095)")
    #expect(worst * 4095 < 0.01)
}
