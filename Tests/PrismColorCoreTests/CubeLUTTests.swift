import Foundation
import Testing
@testable import PrismColorCore

@Suite struct CubeLUTTests {
    private static let oneDimensional = """
        # Independent curves
        TITLE "Wide # shaper"
        DOMAIN_MIN -2 -.5 0

        LUT_1D_SIZE 3
        DOMAIN_MAX 2 1 3
        -1 0 .25
        # Middle knot
        +.5 6.25e-1 1.
        1 2 4
        """

    private static let cubeRows = """
        -1 0 0
        2 1 4
        3 5 6
        4 10 10
        5 2 8
        6 3 12
        7 7 14
        8 12 18
        """

    private static let cubeSamples: [SIMD3<Float>] = [
        SIMD3(-1, 0, 0), SIMD3(2, 1, 4), SIMD3(3, 5, 6), SIMD3(4, 10, 10),
        SIMD3(5, 2, 8), SIMD3(6, 3, 12), SIMD3(7, 7, 14), SIMD3(8, 12, 18)
    ]

    private static let threeDimensional = """
        LUT_3D_SIZE 2
        \(cubeRows)
        """

    private static let combined = """
        TITLE "Shaper and look"
        LUT_1D_SIZE 2
        LUT_1D_INPUT_RANGE -4 4
        LUT_3D_SIZE 2
        LUT_3D_INPUT_RANGE -.5 2
        0 .125 .25
        1.5 2 2.5
        \(cubeRows)
        """

    @Test func oneDimensionalFixture() throws {
        let crlf = Self.oneDimensional.replacingOccurrences(of: "\n", with: "\r\n")
        let lut = try CubeLUT(data: Data(("\u{FEFF}" + crlf).utf8))
        let shaper = try #require(lut.shaper)
        #expect(lut.cube == nil)
        #expect(lut.title == "Wide # shaper")
        #expect(shaper.domainMin == SIMD3(-2, -0.5, 0))
        #expect(shaper.domainMax == SIMD3(2, 1, 3))
        #expect(shaper.samples == [SIMD3(-1, 0, 0.25), SIMD3(0.5, 0.625, 1), SIMD3(1, 2, 4)])
        #expect(try CubeLUT(text: lut.encodedText()) == lut)
    }

    @Test func threeDimensionalFixture() throws {
        let lut = try CubeLUT(text: Self.threeDimensional)
        let cube = try #require(lut.cube)
        #expect(lut.shaper == nil)
        #expect(lut.title == nil)
        #expect(cube.gridSize == 2)
        #expect(cube.table.domainMin == .zero)
        #expect(cube.table.domainMax == SIMD3(repeating: 1))
        #expect(cube.table.samples == Self.cubeSamples)
        func sample(red: Int, green: Int, blue: Int) -> SIMD3<Float> {
            cube.table.samples[red + cube.gridSize * (green + cube.gridSize * blue)]
        }
        #expect(sample(red: 1, green: 0, blue: 0) == SIMD3(2, 1, 4))
        #expect(sample(red: 0, green: 1, blue: 0) == SIMD3(3, 5, 6))
        #expect(sample(red: 0, green: 0, blue: 1) == SIMD3(5, 2, 8))
        #expect(try CubeLUT(data: lut.encodedData()) == lut)
    }

    @Test func combinedFixture() throws {
        let lut = try CubeLUT(text: Self.combined)
        let shaper = try #require(lut.shaper)
        let cube = try #require(lut.cube)
        #expect(shaper.domainMin == SIMD3(repeating: -4))
        #expect(shaper.domainMax == SIMD3(repeating: 4))
        #expect(shaper.samples == [SIMD3(0, 0.125, 0.25), SIMD3(1.5, 2, 2.5)])
        #expect(cube.table.domainMin == SIMD3(repeating: -0.5))
        #expect(cube.table.domainMax == SIMD3(repeating: 2))
        #expect(cube.table.samples == Self.cubeSamples)
        #expect(lut.encodedText().contains("LUT_1D_INPUT_RANGE "))
        #expect(lut.encodedText().contains("LUT_3D_INPUT_RANGE "))
        #expect(try CubeLUT(data: lut.encodedData()) == lut)
    }

    @Test func decimalRoundTripPreservesBits() throws {
        let low = SIMD3<Float>(-0.0, -.greatestFiniteMagnitude, -.leastNonzeroMagnitude)
        let high = SIMD3<Float>(.leastNonzeroMagnitude, .greatestFiniteMagnitude, .leastNormalMagnitude)
        var samples = [low, high]
        var seed: UInt32 = 0xB813_77D2
        for _ in 0..<256 {
            var row = SIMD3<Float>.zero
            for channel in 0..<3 {
                seed = seed &* 1_664_525 &+ 1_013_904_223
                let value = Float(bitPattern: seed)
                row[channel] = value.isFinite ? value : 1
            }
            samples.append(row)
        }
        let shaper = try CubeLUT.Table(samples: samples, domainMin: low, domainMax: high)
        let table = try CubeLUT.Table(samples: Array(samples.prefix(8)), domainMin: SIMD3(repeating: -0.0))
        let cube = try CubeLUT.Cube(gridSize: 2, table: table)
        let lut = try CubeLUT(title: "", shaper: shaper, cube: cube)
        let decoded = try CubeLUT(data: lut.encodedData())
        #expect(decoded.title == "")
        for (original, reparsed) in [(shaper, try #require(decoded.shaper)),
                                     (table, try #require(decoded.cube).table)] {
            #expect(original.samples.count == reparsed.samples.count)
            for (lhs, rhs) in zip(original.samples + [original.domainMin, original.domainMax],
                                  reparsed.samples + [reparsed.domainMin, reparsed.domainMax]) {
                for channel in 0..<3 {
                    #expect(lhs[channel].bitPattern == rhs[channel].bitPattern)
                }
            }
        }
    }

    @Test func domainDefaultsAndOrdering() throws {
        let lut = try CubeLUT(text: "LUT_3D_SIZE 2\nDOMAIN_MAX 2 3 4\n\(Self.cubeRows)")
        #expect(lut.cube?.table.domainMin == .zero)
        #expect(lut.cube?.table.domainMax == SIMD3(2, 3, 4))
        let mixed = try CubeLUT(text: """
            DOMAIN_MIN -2 -1 0
            LUT_3D_SIZE 2
            LUT_1D_SIZE 2
            0 0 0
            1 1 1
            \(Self.cubeRows)
            """)
        #expect(mixed.shaper?.domainMin == SIMD3(-2, -1, 0))
        #expect(mixed.shaper?.domainMax == SIMD3(repeating: 1))
        #expect(mixed.cube?.table.domainMin == .zero)
        #expect(mixed.cube?.table.domainMax == SIMD3(repeating: 1))
    }

    @Test func rejectsMalformedInputWithPhysicalLine() {
        typealias Issue = CubeLUT.Issue
        let cases: [(String, Int, Issue)] = [
            ("# Comment\n\n", 3, .missingSize),
            ("1 2 3\nLUT_1D_SIZE 2", 1, .missingSize),
            ("\nLUT_1D_SIZE 1", 2, .invalidParameters("LUT_1D_SIZE")),
            ("LUT_1D_SIZE 65537", 1, .invalidParameters("LUT_1D_SIZE")),
            ("LUT_3D_SIZE 130", 1, .invalidParameters("LUT_3D_SIZE")),
            ("LUT_3D_SIZE 9223372036854775808", 1, .invalidParameters("LUT_3D_SIZE")),
            ("LUT_3D_SIZE 2.0", 1, .invalidParameters("LUT_3D_SIZE")),
            ("LUT_3D_SIZE 0x2", 1, .invalidParameters("LUT_3D_SIZE")),
            ("LUT_1D_SIZE 2 3", 1, .invalidParameters("LUT_1D_SIZE")),
            ("LUT_1D_SIZE 2\nLUT_1D_SIZE 2", 2, .duplicateKeyword("LUT_1D_SIZE")),
            ("LUT_1D_SIZE 2\n0 0 0\nLUT_3D_SIZE 2", 3, .misplacedKeyword("LUT_3D_SIZE")),
            ("LUT_IN_VIDEO_RANGE", 1, .unknownKeyword("LUT_IN_VIDEO_RANGE")),
            ("TITLE unquoted", 1, .invalidParameters("TITLE")),
            ("TITLE \"a\" \"b\"", 1, .invalidParameters("TITLE")),
            ("TITLE \"a\"\nTITLE \"b\"", 2, .duplicateKeyword("TITLE")),
            ("LUT_1D_SIZE 2\nDOMAIN_MIN 0 1 0", 2, .invalidDomain),
            ("DOMAIN_MAX 1 0 1\nLUT_1D_SIZE 2", 1, .invalidDomain),
            ("DOMAIN_MIN 0 0", 1, .invalidParameters("DOMAIN_MIN")),
            ("DOMAIN_MAX 1 1 NaN", 1, .invalidParameters("DOMAIN_MAX")),
            ("LUT_1D_INPUT_RANGE 0 1\nLUT_3D_SIZE 2", 1, .rangeWithoutTable("LUT_1D_INPUT_RANGE")),
            ("LUT_1D_SIZE 2\nLUT_3D_INPUT_RANGE 0 1", 2, .rangeWithoutTable("LUT_3D_INPUT_RANGE")),
            ("LUT_3D_INPUT_RANGE 1 0", 1, .invalidDomain),
            ("LUT_1D_INPUT_RANGE 0 Inf", 1, .invalidParameters("LUT_1D_INPUT_RANGE")),
            ("LUT_1D_SIZE 2\nLUT_1D_INPUT_RANGE 0 1\nDOMAIN_MAX 1 1 1", 3,
             .conflictingDomain("LUT_1D_INPUT_RANGE")),
            ("LUT_3D_SIZE 2\nDOMAIN_MIN 0 0 0\nLUT_3D_INPUT_RANGE 0 1", 3,
             .conflictingDomain("LUT_3D_INPUT_RANGE")),
            ("LUT_1D_SIZE 2\n0 0 0\n# EOF", 4, .wrongSampleCount(expected: 2, actual: 1)),
            ("LUT_1D_SIZE 2\n0 0 0\n1 1 1\n2 2 2", 4, .wrongSampleCount(expected: 2, actual: 3)),
            ("LUT_1D_SIZE 2\n0 0 0\r1 1 1", 2, .invalidText),
            ("#\u{0000}", 1, .invalidText),
            ("#" + String(repeating: "X", count: 250) + "\r\n", 1, .lineTooLong)
        ]
        for (input, line, issue) in cases {
            #expect(throws: CubeLUT.ParseError(line: line, issue: issue)) { try CubeLUT(text: input) }
        }
        for row in ["0 0", "0 0 0 0", "NaN 0 0", "0 inf 0", "-Infinity 0 0", "1e99 0 0",
                    "0x1p0 0 0", "0 0 0 # inline", "1e+ 0 0", "0 1,0 2"] {
            #expect(throws: CubeLUT.ParseError(line: 2, issue: .invalidSample)) {
                try CubeLUT(text: "LUT_1D_SIZE 2\n\(row)")
            }
        }
    }

    @Test func validatesLimitsBeforeCollectingSamples() throws {
        #expect(throws: CubeLUT.ParseError(line: 2, issue: .wrongSampleCount(expected: 2_146_689, actual: 0))) {
            try CubeLUT(text: "LUT_3D_SIZE 129")
        }
        #expect(throws: CubeLUT.ParseError(line: 2, issue: .wrongSampleCount(expected: 65_536, actual: 0))) {
            try CubeLUT(text: "LUT_1D_SIZE 65536")
        }
        let data = Data(count: CubeLUT.maximumFileBytes + 1)
        #expect(throws: CubeLUT.ParseError(line: 1, issue: .fileTooLarge)) { try CubeLUT(data: data) }
        let title = String(repeating: "x", count: 242)
        let lut = try CubeLUT(text: "TITLE \"\(title)\"\r\n\(Self.threeDimensional)")
        #expect(lut.title == title)
        #expect(try CubeLUT(text: lut.encodedText()) == lut)
    }

    @Test func validatesExportModel() throws {
        #expect(throws: CubeLUT.Issue.missingSize) { try CubeLUT() }
        #expect(throws: CubeLUT.Issue.invalidDomain) {
            try CubeLUT.Table(samples: [], domainMax: .zero)
        }
        #expect(throws: CubeLUT.Issue.invalidSample) {
            try CubeLUT.Table(samples: [SIMD3(0, 0, .infinity)])
        }
        let short = try CubeLUT.Table(samples: [.zero])
        #expect(throws: CubeLUT.Issue.invalidParameters("LUT_1D_SIZE")) { try CubeLUT(shaper: short) }
        #expect(throws: CubeLUT.Issue.invalidParameters("LUT_3D_SIZE")) {
            try CubeLUT.Cube(gridSize: .max, table: short)
        }
        #expect(throws: CubeLUT.Issue.wrongSampleCount(expected: 8, actual: 1)) {
            try CubeLUT.Cube(gridSize: 2, table: short)
        }
        let shaper = try CubeLUT.Table(samples: [.zero, SIMD3(repeating: 1)])
        #expect(throws: CubeLUT.Issue.invalidParameters("TITLE")) {
            try CubeLUT(title: "Broken\"Title", shaper: shaper)
        }
        let table = try CubeLUT.Table(samples: Self.cubeSamples, domainMax: SIMD3(1, 2, 3))
        let cube = try CubeLUT.Cube(gridSize: 2, table: table)
        #expect(throws: CubeLUT.Issue.unrepresentableCubeDomain) { try CubeLUT(shaper: shaper, cube: cube) }
        let standalone = try CubeLUT(cube: cube)
        #expect(try CubeLUT(text: standalone.encodedText()) == standalone)
    }

    @Test func malformedByteFlipsAndTruncations() throws {
        let original = Data("LUT_1D_SIZE 2\n0 0 0\n1 1 1".utf8)
        #expect(try CubeLUT(data: original).shaper?.samples.count == 2)
        var seed: UInt32 = 0x7A91_6B1F
        for _ in 0..<256 {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            let offset = Int(seed) % original.count
            var flipped = original
            flipped[offset] ^= 0x80
            #expect(throws: CubeLUT.ParseError.self) { try CubeLUT(data: flipped) }
        }
        for length in 0..<original.count {
            #expect(throws: CubeLUT.ParseError.self) { try CubeLUT(data: original.prefix(length)) }
        }
        // Some arbitrary flips still describe a valid table; accepted inputs must round-trip.
        for _ in 0..<512 {
            seed = seed &* 1_664_525 &+ 1_013_904_223
            var flipped = original
            flipped[Int(seed >> 8) % original.count] ^= UInt8(truncatingIfNeeded: seed)
            do {
                let lut = try CubeLUT(data: flipped)
                #expect(try CubeLUT(data: lut.encodedData()) == lut)
            } catch let error as CubeLUT.ParseError {
                #expect(error.line > 0)
            }
        }
    }
}
