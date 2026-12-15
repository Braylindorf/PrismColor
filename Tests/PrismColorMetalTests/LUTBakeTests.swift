import Foundation
import PrismColorCore
import Testing
import simd

// Accuracy budgets follow docs/video.md "Accuracy budgets": the baked table against the live plan, both on the
// CPU `Double` reference, as the maximum and 99th-percentile absolute error in 12-bit output code values of the
// Rec.709 BT.1886 and Rec.2100 PQ signals. Outputs are clipped to [0, 1] first, as quantizing to a code clips
// them. Each budget is ⌈1.1 × measured + 0.5⌉ codes; debug and release builds measure identical values.
//
// Three input sets, 4,000 deterministic pseudo-random samples each:
// - full: uniform over the whole input domain — S-Log3 codes in [0, 1]³, or per-channel scene-linear values
//   uniform in log2 over the shaper's 22 stops. Most are far outside any display gamut.
// - natural: a scene-linear level 0.18 · 2^[−8, 6] with each channel within ±1 stop of it.
// - neutral: the same levels with each channel within ±0.25 stop.
// S-Log3 inputs are those scene-linear values in S-Gamut3.Cine, encoded with S-Log3. Rec.709 display gamut
// compression reduces the wide-gamut preset's natural p99 from 110–371 codes to 16–74. Its largest S-Log3
// errors occur on magentas where Prism Filmic puts the BT.2020 green channel at exactly zero. Rec.709 green
// is still near zero after compression, so the steep BT.1886 encode amplifies interpolation across nearby
// lattice nodes. The BT.2020 PQ output omits display compression. Deep shadows also stress a coarse lattice.

// MARK: - Inputs

/// `camera.slog3-sgamut3cine`: Sony S-Gamut3.Cine primaries, D65, S-Log3.
private func sLog3() throws -> RGBEncoding {
    try RGBEncoding(red: Chromaticity(0.76600, 0.27500), green: Chromaticity(0.22500, 0.80000),
                    blue: Chromaticity(0.08900, -0.08700),
                    tone: GrayEncoding(white: .d65, transfer: .log(.sLog3), reference: .scene))
}

private struct Generator {
    var state: UInt64
    mutating func next() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(state >> 11) / Double(1 << 53)
    }
}

/// The corners of the unit cube, red varying fastest.
private let unitCubeCorners: [SIMD3<Float>] = (0..<8).map { (i: Int) -> SIMD3<Float> in
    let r = i & 1, g = (i >> 1) & 1, b = i >> 2
    return SIMD3<Float>(Float(r), Float(g), Float(b))
}

enum BakePreset: String, CaseIterable { case aces, wideGamut }
enum BakeSource: String, CaseIterable { case sLog3, acesCG }
enum BakeSet: String, CaseIterable { case full, natural, neutral }

private func pipeline(_ preset: BakePreset, _ source: BakeSource, _ display: ColorPipeline.PresetDisplay) throws -> ColorPipeline {
    let input: ColorPipeline.Source = source == .sLog3 ? .scene(try sLog3()) : .scene(ColorPipeline.acesCG)
    switch preset {
    case .aces: return try ColorPipeline.aces(source: input, display: display)
    case .wideGamut: return try ColorPipeline.wideGamut(source: input, display: display)
    }
}

private func samples(_ set: BakeSet, _ source: BakeSource, count: Int = 4000) -> [SIMD3<Double>] {
    var random = Generator(state: 0x5EED_0000 + UInt64(BakeSet.allCases.firstIndex(of: set)!))
    let sLog3 = TransferFunction.log(.sLog3)
    return (0..<count).map { _ in
        var x: SIMD3<Double>
        switch set {
        case .full:
            if source == .sLog3 { return SIMD3(random.next(), random.next(), random.next()) }
            return SIMD3(0.18 * exp2(-12 + 22 * random.next()), 0.18 * exp2(-12 + 22 * random.next()),
                         0.18 * exp2(-12 + 22 * random.next()))
        case .natural, .neutral:
            let level = 0.18 * exp2(-8 + 14 * random.next())
            let spread = set == .natural ? 1.0 : 0.25
            x = SIMD3(level * exp2(spread * (2 * random.next() - 1)), level * exp2(spread * (2 * random.next() - 1)),
                      level * exp2(spread * (2 * random.next() - 1)))
        }
        if source == .sLog3 { x = SIMD3(sLog3.encode(x.x), sLog3.encode(x.y), sLog3.encode(x.z)) }
        return x
    }
}

/// (p99, max) in clipped 12-bit codes.
private func codeError(_ table: FloatLookupTable, _ inputs: [SIMD3<Double>],
                       _ reference: [SIMD3<Double>]) -> (p99: Double, max: Double) {
    func clip(_ v: SIMD3<Double>) -> SIMD3<Double> { simd_clamp(v, .zero, SIMD3(repeating: 1)) }
    var errors = zip(inputs, reference).map { x, expected in
        let d = abs(clip(table.apply(x)) - clip(expected)) * 4095
        return max(d.x, d.y, d.z)
    }
    errors.sort()
    return (errors[Int(Double(errors.count) * 0.99)], errors.last ?? 0)
}

// MARK: - Budgets

struct BakeCase: Hashable, CustomStringConvertible {
    let preset: BakePreset
    let source: BakeSource
    let display: ColorPipeline.PresetDisplay
    var description: String { "\(preset.rawValue) \(source.rawValue) → \(display)" }
}

/// Budgets per case, grid and set: (p99, max) for trilinear, then tetrahedral, in 12-bit codes.
private let budgets: [BakeCase: [Int: [BakeSet: [(p99: Double, max: Double)]]]] = [
    BakeCase(preset: .aces, source: .sLog3, display: .rec709BT1886): [
        33: [.full: [(200, 1035), (190, 845)], .natural: [(49, 126), (37, 109)], .neutral: [(23, 42), (15, 20)]],
        65: [.full: [(66, 431), (53, 418)], .natural: [(20, 50), (14, 36)], .neutral: [(10, 16), (7, 15)]],
    ],
    BakeCase(preset: .aces, source: .sLog3, display: .rec2100PQ1000): [
        33: [.full: [(39, 158), (35, 155)], .natural: [(20, 28), (17, 25)], .neutral: [(13, 14), (8, 12)]],
        65: [.full: [(17, 80), (14, 77)], .natural: [(10, 14), (9, 13)], .neutral: [(6, 7), (5, 6)]],
    ],
    BakeCase(preset: .aces, source: .acesCG, display: .rec709BT1886): [
        33: [.full: [(332, 791), (317, 691)], .natural: [(93, 167), (74, 146)], .neutral: [(41, 58), (30, 41)]],
        65: [.full: [(128, 461), (108, 486)], .natural: [(35, 59), (26, 57)], .neutral: [(15, 22), (10, 15)]],
    ],
    BakeCase(preset: .aces, source: .acesCG, display: .rec2100PQ1000): [
        33: [.full: [(29, 66), (21, 49)], .natural: [(22, 29), (14, 22)], .neutral: [(9, 15), (7, 9)]],
        65: [.full: [(11, 31), (8, 19)], .natural: [(8, 13), (6, 12)], .neutral: [(6, 8), (5, 7)]],
    ],
    BakeCase(preset: .wideGamut, source: .sLog3, display: .rec709BT1886): [
        33: [.full: [(204, 710), (170, 616)], .natural: [(46, 275), (46, 184)], .neutral: [(24, 28), (39, 43)]],
        65: [.full: [(78, 404), (60, 326)], .natural: [(23, 160), (27, 117)], .neutral: [(15, 17), (23, 26)]],
    ],
    BakeCase(preset: .wideGamut, source: .sLog3, display: .rec2100PQ1000): [
        33: [.full: [(613, 1259), (596, 1202)], .natural: [(108, 511), (103, 403)], .neutral: [(105, 107), (90, 94)]],
        65: [.full: [(356, 780), (389, 867)], .natural: [(72, 187), (69, 158)], .neutral: [(70, 72), (54, 57)]],
    ],
    BakeCase(preset: .wideGamut, source: .acesCG, display: .rec709BT1886): [
        33: [.full: [(85, 431), (87, 418)], .natural: [(82, 151), (51, 94)], .neutral: [(50, 94), (38, 64)]],
        65: [.full: [(36, 316), (32, 332)], .natural: [(29, 52), (19, 38)], .neutral: [(16, 27), (13, 28)]],
    ],
    BakeCase(preset: .wideGamut, source: .acesCG, display: .rec2100PQ1000): [
        33: [.full: [(603, 944), (622, 945)], .natural: [(16, 18), (16, 18)], .neutral: [(16, 18), (16, 18)]],
        65: [.full: [(343, 780), (345, 839)], .natural: [(11, 13), (11, 13)], .neutral: [(11, 13), (11, 13)]],
    ],
]

// MARK: - Tests

@Suite struct LUTBakeTests {
    static let cases: [BakeCase] = BakePreset.allCases.flatMap { preset in
        BakeSource.allCases.flatMap { source in
            [ColorPipeline.PresetDisplay.rec709BT1886, .rec2100PQ1000].map { BakeCase(preset: preset, source: source, display: $0) }
        }
    }

    /// Baked 33³ and 65³ tables against the live plan, trilinear and tetrahedral (the same samples).
    @Test(arguments: cases) func bakeAccuracy(_ c: BakeCase) throws {
        let live = try pipeline(c.preset, c.source, c.display).plan
        let input: BakedLUT.Input = c.source == .sLog3 ? .codeValues : .sceneLinear(try .init())
        let sets = BakeSet.allCases.map { set in
            let x = samples(set, c.source)
            return (set, x, x.map { (try? live.referenceEvaluate(SIMD4($0, 1))).map { SIMD3($0.x, $0.y, $0.z) } ?? SIMD3(repeating: .nan) })
        }
        for grid in [33, 65] {
            let bake = try BakedLUT(plan: live, gridSize: grid, input: input)
            let cube = try #require(bake.table.cube)
            let tetrahedral = try FloatLookupTable(shaper: bake.table.shaper, cube: FloatLookupTable.Cube(
                gridSize: grid, samples: cube.samples, interpolation: .tetrahedral))
            for (set, x, reference) in sets {
                let measured = [codeError(bake.table, x, reference), codeError(tetrahedral, x, reference)]
                let budget = try #require(budgets[c]?[grid]?[set])
                for (m, b) in zip(measured, budget) {
                    #expect(m.p99 <= b.p99 && m.max <= b.max, "\(c) \(grid)³ \(set): \(m) over \(b)")
                }
            }
            // Code-value bakes reproduce the plan at every node exactly; spot-check the lattice.
            if c.source == .sLog3 {
                for (r, g, b) in [(0, 0, 0), (grid - 1, grid - 1, grid - 1), (grid / 2, 3, grid - 2), (1, grid / 3, 7)] {
                    let x = SIMD3(Double(r), Double(g), Double(b)) / Double(grid - 1)
                    let expected = SIMD3<Float>(try live.referenceEvaluate(SIMD4(x, 1)).xyz)
                    #expect(cube.samples[r + grid * (g + grid * b)] == expected)
                    #expect(bake.table.apply(x) == SIMD3<Double>(expected))
                }
            }
        }
    }

    /// Scene-linear nodes sit where the stored shaper maps to the cube's knots, so the composed table reproduces
    /// the plan at each node to the shaper's Double rounding.
    @Test func sceneLinearNodesReproduceThePlan() throws {
        let live = try pipeline(.aces, .acesCG, .rec2100PQ1000).plan
        let shaper = try BakedLUT.LogShaper()
        let bake = try BakedLUT(plan: live, gridSize: 17, input: .sceneLinear(shaper))
        #expect(shaper.domainMin == Float(0.18 * 0x1p-12) && shaper.domainMax == 184.32)
        let knots = try #require(bake.table.shaper).samples
        #expect(knots.count == 65_536 && knots.first == .zero && knots.last == SIMD3(repeating: 1))
        #expect(zip(knots, knots.dropFirst()).allSatisfy { $0.x < $1.x && $0 == SIMD3(repeating: $0.x) })
        var worst = 0.0
        let storedShaper = try #require(bake.table.shaper)
        let shaperTable = try FloatLookupTable(shaper: storedShaper)
        let edges = (0..<17).map { j -> Double in
            // The linear value whose stored shaper output is j / 16, by bisection on the stored shaper.
            var lo = Double(shaper.domainMin), hi = Double(shaper.domainMax)
            for _ in 0..<200 {
                let mid = (lo + hi) / 2
                if shaperTable.apply(SIMD3(repeating: mid)).x < Double(j) / 16 { lo = mid } else { hi = mid }
            }
            return (lo + hi) / 2
        }
        for (r, g, b) in [(0, 0, 0), (16, 16, 16), (8, 3, 12), (1, 15, 6)] {
            let x = SIMD3(edges[r], edges[g], edges[b])
            let expected = try live.referenceEvaluate(SIMD4(x, 1)).xyz
            let d = abs(bake.table.apply(x) - expected) * 4095
            worst = max(worst, d.max())
        }
        // Measured 1.2e-4 codes: Float32 sample rounding and the bisection only.
        #expect(worst < 0.001)
    }

    /// Repeated bakes are bit-identical whatever the scheduling.
    @Test func bakesAreDeterministic() throws {
        let live = try pipeline(.wideGamut, .acesCG, .rec709BT1886).plan
        let a = try BakedLUT(plan: live, gridSize: 33, input: .sceneLinear(try .init(size: 1024)))
        let b = try BakedLUT(plan: live, gridSize: 33, input: .sceneLinear(try .init(size: 1024)))
        #expect(a == b)
    }

    /// The largest grid and shaper together fit the float LUT coefficient limit.
    @Test func largestTable() throws {
        let plan = try TransformPlan(inputs: 3, stages: [.matrix(SIMD4(0.5, 0.25, 0, 0.125), SIMD4(0, 1, 0, 0), SIMD4(-1, 0, 2, 0))])
        let bake = try BakedLUT(plan: plan, gridSize: 129, input: .sceneLinear(try .init(size: 65_536)))
        #expect(bake.table.cube?.samples.count == 2_146_689 && bake.table.shaper?.samples.count == 65_536)
        let x = SIMD3(0.18, 0.5, 2.0)
        let expected = try plan.referenceEvaluate(SIMD4(x, 1)).xyz
        // A linear plan is not linear in the log2 shaper's coordinates: about (0.17 stop · ln 2)² / 8 relative
        // = 1.8e-3 relative between 129-point nodes (measured 1.7e-3).
        let relative = (abs(bake.table.apply(x) - expected) / abs(expected)).max()
        #expect(relative < 2e-3, "\(relative)")
    }

    // MARK: Rejection

    @Test func intermediateLaneLimit() throws {
        for middle: [TransformStage] in [[], [.sampled(channel: 4, samples: [0, 1])]] {
            let stages: [TransformStage] = [.channels([0, 1, 2, 0, 1])] + middle + [.channels([0, 4, 2])]
            let plan = try TransformPlan(inputs: 3, stages: stages)
            #expect { try BakedLUT(plan: plan, gridSize: 2) } throws: { error in
                if case LUTBakeError.unsupportedStage = error { true } else { false }
            }
        }
        let wide = try TransformPlan(inputs: 5, stages: [.channels([0, 4, 2])])
        #expect(throws: ColorError.self) { try wide.referenceEvaluate(.zero) }
        let four = try TransformPlan(inputs: 3, stages: [.channels([0, 1, 2, 1]), .channels([0, 3, 2])])
        let bake = try BakedLUT(plan: four, gridSize: 2)
        #expect(bake.table.apply([0, 1, 0]) == [0, 1, 0])
    }

    @Test func malformedRequests() throws {
        let identity = try TransformPlan(inputs: 3, stages: [])
        for grid in [Int.min, -1, 0, 1, 130, Int.max] {
            #expect(throws: LUTBakeError.invalidGridSize(grid)) { try BakedLUT(plan: identity, gridSize: grid) }
        }
        let wide = try TransformPlan(inputs: 3, stages: [.channels([0, 1, 2, 0])])
        #expect(throws: LUTBakeError.planWidth(inputs: 3, outputs: 4)) { try BakedLUT(plan: wide, gridSize: 2) }
        let narrow = try TransformPlan(inputs: 1, stages: [])
        #expect(throws: LUTBakeError.planWidth(inputs: 1, outputs: 1)) { try BakedLUT(plan: narrow, gridSize: 2) }
        let lab = try TransformPlan(inputs: 3, stages: [.xyzToLab])
        #expect { try BakedLUT(plan: lab, gridSize: 2) } throws: { error in
            if case LUTBakeError.unsupportedStage = error { true } else { false }
        }

        for (below, above) in [(-1.0, 10.0), (12, 64.5), (.nan, 10), (12, .infinity), (0, 0)] {
            #expect { try BakedLUT.LogShaper(stopsBelow: below, stopsAbove: above) } throws: { error in
                if case LUTBakeError.invalidShaper = error { true } else { false }
            }
        }
        for size in [Int.min, 0, 1, 65_537] {
            #expect { try BakedLUT.LogShaper(size: size) } throws: { error in
                if case LUTBakeError.invalidShaper = error { true } else { false }
            }
        }

        // Red plus green overflows Float32 at (1, 1, 0), the first failing point in red-fastest order, although
        // the later planes fail too.
        let overflow = try TransformPlan(inputs: 3, stages: [
            .matrix(SIMD4(3e38, 3e38, 0, 0), SIMD4(0, 0, 3e38, 0), SIMD4(0, 0, 0, 0)),
            .matrix(SIMD4(1, 0, 0, 0), SIMD4(0, 2, 0, 0), SIMD4(0, 0, 1, 0)),
        ])
        #expect { try BakedLUT(plan: overflow, gridSize: 2) } throws: { error in
            guard case LUTBakeError.nonFiniteSample(let lattice, let input, let output) = error else { return false }
            return lattice == SIMD3(1, 1, 0) && input == SIMD3(1, 1, 0) && output.x > 6e38 && output.y == 0
        }
        let blueOnly = try TransformPlan(inputs: 3, stages: [
            .matrix(SIMD4(0, 0, 1, 0), SIMD4(0, 0, 0, 0), SIMD4(0, 0, 0, 0)),
            .matrix(SIMD4(3e38, 0, 0, 0), SIMD4(0, 0, 0, 0), SIMD4(0, 0, 0, 0)),
            .matrix(SIMD4(3, 0, 0, 0), SIMD4(0, 0, 0, 0), SIMD4(0, 0, 0, 0)),
        ])
        #expect { try BakedLUT(plan: blueOnly, gridSize: 3) } throws: { error in
            guard case LUTBakeError.nonFiniteSample(let lattice, let input, _) = error else { return false }
            return lattice == SIMD3(0, 0, 1) && input == SIMD3(0, 0, 0.5)
        }
    }

    // MARK: .cube

    /// `.cube` write → read → `transformPlan` gives the baked table's plan exactly, on both input rules.
    @Test(arguments: [BakeSource.sLog3, .acesCG]) func cubeRoundTrip(_ source: BakeSource) throws {
        let live = try pipeline(.aces, source, .rec709BT1886).plan
        let input: BakedLUT.Input = source == .sLog3 ? .codeValues : .sceneLinear(try .init())
        for interpolation in FloatLookupTable.Interpolation.allCases {
            let bake = try BakedLUT(plan: live, gridSize: 17, input: input, interpolation: interpolation)
            let text = try bake.cubeLUT(title: "Baked \(source.rawValue)").encodedText()
            let plan = try CubeLUT(text: text).transformPlan(interpolation: interpolation)
            guard case .floatLookup(let table) = try #require(plan.stages.first) else {
                Issue.record("Expected a float LUT stage"); return
            }
            #expect(plan.stages.count == 1 && table == bake.table)
            let baked = try bake.transformPlan()
            for x in samples(.full, source, count: 500) {
                #expect(try plan.referenceEvaluate(SIMD4(x, 0.5)) == baked.referenceEvaluate(SIMD4(x, 0.5)))
            }
            #expect(text.hasPrefix(source == .sLog3 ? "TITLE \"Baked sLog3\"\nLUT_3D_SIZE 17\nDOMAIN_MIN 0.0 0.0 0.0\n"
                                   : "TITLE \"Baked acesCG\"\nLUT_1D_SIZE 65536\nLUT_3D_SIZE 17\nLUT_1D_INPUT_RANGE 4.3945314e-05 184.32\nLUT_3D_INPUT_RANGE 0.0 1.0\n"))
        }
    }

    /// `.cube` carries a per-channel shaper domain but only a scalar cube domain after a shaper.
    @Test func cubeDomains() throws {
        let shaper = try FloatLookupTable.Shaper(samples: [.zero, SIMD3(1, 2, 3)], domainMin: SIMD3(-1, 0, 0.5),
                                                 domainMax: SIMD3(1, 2, 4))
        let corners = unitCubeCorners
        let uniform = try FloatLookupTable.Cube(gridSize: 2, samples: corners, domainMin: SIMD3(repeating: -1),
                                                domainMax: SIMD3(repeating: 3))
        let perChannel = try FloatLookupTable.Cube(gridSize: 2, samples: corners, domainMin: SIMD3(0, -1, 0),
                                                   domainMax: SIMD3(1, 1, 2))
        let combined = try FloatLookupTable(shaper: shaper, cube: uniform)
        let read = try CubeLUT(text: CubeLUT(lookupTable: combined).encodedText()).transformPlan()
        guard case .floatLookup(let table) = try #require(read.stages.first) else { Issue.record("no table"); return }
        #expect(table == combined)
        let alone = try FloatLookupTable(cube: perChannel)
        guard case .floatLookup(let cubeOnly) = try #require(CubeLUT(text: CubeLUT(lookupTable: alone).encodedText())
            .transformPlan().stages.first) else { Issue.record("no table"); return }
        #expect(cubeOnly == alone)
        #expect(throws: CubeLUT.Issue.unrepresentableCubeDomain) {
            try CubeLUT(lookupTable: FloatLookupTable(shaper: shaper, cube: perChannel))
        }
    }

    // MARK: CLF

    /// The specification's examples and the chained fixture: read → write → read gives an equal model, and a
    /// second write is byte-identical to the first.
    @Test(arguments: Array(clfDocuments.indices)) func clfRoundTripsSpecificationExamples(_ index: Int) throws {
        let model = try CLFProcessList(xml: clfDocuments[index])
        let written = try model.encodedXML()
        let read = try CLFProcessList(xml: written)
        #expect(read == model)
        #expect(try read.encodedXML() == written)
        #expect(try CLFProcessList(data: model.encodedData()) == model)
    }

    /// Exact `Double` round trips, half floats, escaping and free-form metadata.
    @Test func clfRoundTripsEdgeValues() throws {
        let values = ["4.9406564584124654e-324", "-0.0", "1.7976931348623157e308", "0.1", "0.3333333333333333",
                      "2.220446049250313e-16", "-123456789.125", "1e-300", "65504", "1e22"]
        let rows = (values + values).joined(separator: " ")
        let xml = #"""
            <?xml version="1.0" encoding="UTF-8"?>
            <ProcessList id="a&amp;b &lt;&quot;q&quot;&gt; &#9;tab&#10;line&#13;" name="  spaced  " compCLFversion="2.0" inverseOf="x'y">
                <Description xml:lang="fr">É &amp; &lt;tag&gt; ]]&gt; 🎞️ cr&#13;lf
            next	tab</Description>
                <Description>  </Description>
                <InputDescriptor xml:lang="en-US"></InputDescriptor>
                <Info a="1" b="&quot;&#9;&#10;"> lead <Child x="y">text &amp; more</Child> mid <Empty/><Nest><Deep k="v">d</Deep></Nest> tail </Info>
                <LUT1D id="half" inBitDepth="32f" outBitDepth="16f" halfDomain="true" rawHalfs="true">
                    <Description>Half domain, raw halfs</Description>
                    <Array dim="65536 1">\#((0..<65_536).map { String(($0 * 7919) % 31_744) }.joined(separator: " "))</Array>
                </LUT1D>
                <Matrix inBitDepth="16f" outBitDepth="32f">
                    <Array dim="3 4">\#(values.prefix(10).joined(separator: " ")) 1 2</Array>
                </Matrix>
                <Matrix inBitDepth="32f" outBitDepth="32f">
                    <Array dim="3 3 3">\#(values.prefix(9).joined(separator: " "))</Array>
                </Matrix>
                <LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="20 1">\#(rows)</Array></LUT1D>
                <LUT3D interpolation="tetrahedral" inBitDepth="32f" outBitDepth="12i">
                    <Array dim="2 2 2 3">\#(values.joined(separator: " ")) \#(values.joined(separator: " ")) 1 2 3 4</Array>
                </LUT3D>
                <Range inBitDepth="12i" outBitDepth="10i" style="noClamp">
                    <minInValue>-0.0</minInValue><maxInValue>4095</maxInValue><minOutValue>0.1</minOutValue><maxOutValue>1e3</maxOutValue>
                </Range>
                <Range inBitDepth="10i" outBitDepth="10i"><maxInValue>900.5</maxInValue><maxOutValue>900.5</maxOutValue></Range>
                <Log inBitDepth="10i" outBitDepth="32f" style="cameraLogToLin">
                    <LogParams channel="G" base="10" logSideSlope="0.25" logSideOffset="0.5" linSideSlope="0.1" linSideOffset="0.0108" linSideBreak="0.0078" linearSlope="6.025"/>
                    <LogParams channel="R" base="10" linSideBreak="0.25"/>
                </Log>
                <Log inBitDepth="32f" outBitDepth="32f" style="antiLog2"/>
                <Exponent inBitDepth="32f" outBitDepth="32f" style="monCurveMirrorRev">
                    <ExponentParams exponent="2.4" offset="0.055" channel="B"/>
                    <ExponentParams exponent="1" offset="0" channel="R"/>
                </Exponent>
                <ASC_CDL id="cdl" name="n&amp;m" inBitDepth="32f" outBitDepth="32f" style="FwdNoClamp">
                    <SOPNode><Slope>0.1 0.2 0.3</Slope><Offset>-0.0 1e-9 3</Offset><Power>0.5 1 2</Power></SOPNode>
                </ASC_CDL>
                <ASC_CDL inBitDepth="32f" outBitDepth="32f"/>
            </ProcessList>
            """#
        let model = try CLFProcessList(xml: xml)
        #expect(model.id == "a&b <\"q\"> \ttab\nline\r" && model.descriptions[0].text.contains("cr\rlf\nnext\ttab"))
        let written = try model.encodedXML()
        let read = try CLFProcessList(xml: written)
        #expect(read == model)
        #expect(try read.encodedXML() == written)
        // Signed zero survives, which `==` on Double does not show.
        guard case .range(let range) = read.nodes[5].operation else { Issue.record("not a Range"); return }
        #expect(range.minInValue?.sign == .minus)
        #expect(written.contains("<Array dim=\"65536 1\">\n            0\n            7919\n")
                && written.contains("halfDomain=\"true\" rawHalfs=\"true\""))
    }

    /// Text XML 1.0 cannot hold is rejected rather than written.
    @Test func clfRejectsUnwritableText() throws {
        let table = try FloatLookupTable(cube: .init(gridSize: 2, samples: Array(repeating: .zero, count: 8)))
        for id in ["bell\u{7}", "nul\u{0}", "\u{FFFE}"] {
            #expect { try CLFProcessList(lookupTable: table, id: id).encodedXML() } throws: { error in
                if case .malformedXML = (error as? CLFError)?.kind { true } else { false }
            }
        }
        #expect(try CLFProcessList(lookupTable: table, id: "ok", descriptions: ["\u{1F39E}\t\r\n"]).encodedXML().contains("&#13;"))
    }

    /// Baked tables as CLF: the model round-trips, its LUT samples compile to the table's bit for bit, and the
    /// compiled plan agrees with the table.
    @Test(arguments: [BakeSource.sLog3, .acesCG]) func clfFromBakedTables(_ source: BakeSource) throws {
        let live = try pipeline(.wideGamut, source, .rec2100PQ1000).plan
        let input: BakedLUT.Input = source == .sLog3 ? .codeValues : .sceneLinear(try .init(size: 4096))
        let bake = try BakedLUT(plan: live, gridSize: 17, input: input, interpolation: .tetrahedral)
        let model = bake.clfProcessList(id: "bake-\(source.rawValue)", name: "Baked", description: "Wide gamut to PQ",
                                        inputDescriptor: source == .sLog3 ? "S-Log3 S-Gamut3.Cine" : "ACEScg",
                                        outputDescriptor: "Rec.2100 PQ 1000")
        let read = try CLFProcessList(xml: model.encodedXML())
        #expect(read == model)
        #expect(model.nodes.map(\.id) == (source == .sLog3 ? ["cube"] : ["shaper-domain", "shaper", "cube"]))

        let plan = try read.transformPlan()
        let tables = plan.stages.compactMap { stage -> FloatLookupTable? in
            if case .floatLookup(let t) = stage { t } else { nil }
        }
        #expect(tables.last?.cube?.samples == bake.table.cube?.samples)
        #expect(tables.last?.cube?.interpolation == .tetrahedral)
        if let shaper = bake.table.shaper { #expect(tables.first?.shaper?.samples == shaper.samples) }

        // Code-value tables compile to the same cube; the scene-linear domain map is a Float32 Range, so its
        // plan agrees to the Float32 rounding of the map (measured 4.7e-5 codes).
        var worst = 0.0
        for x in samples(.natural, source, count: 1000) {
            let d = abs(try plan.referenceEvaluate(SIMD4(x, 1)).xyz - bake.table.apply(x)) * 4095
            worst = max(worst, d.max())
        }
        #expect(source == .sLog3 ? worst == 0 : worst < 5e-4, "\(worst)")
    }

    /// Per-channel domains map through a Matrix and a clamping Range.
    @Test func clfDomainMaps() throws {
        let shaper = try FloatLookupTable.Shaper(samples: [SIMD3(-0.5, 0, 0.25), SIMD3(1.5, 2, 3)],
                                                 domainMin: SIMD3(-1, 0, 0.5), domainMax: SIMD3(1, 2, 4))
        let corners = unitCubeCorners.map { $0 * 0.75 }
        let cube = try FloatLookupTable.Cube(gridSize: 2, samples: corners, domainMin: SIMD3(repeating: -1),
                                             domainMax: SIMD3(repeating: 3))
        let table = try FloatLookupTable(shaper: shaper, cube: cube)
        let model = CLFProcessList(lookupTable: table, id: "maps")
        #expect(model.nodes.map(\.id) == ["shaper-domain-scale", "shaper-domain", "shaper", "cube-domain", "cube"])
        #expect(try CLFProcessList(xml: model.encodedXML()) == model)
        let plan = try model.transformPlan()
        var worst = 0.0
        var random = Generator(state: 7)
        for _ in 0..<2000 {
            let x = SIMD3(4 * random.next() - 2, 3 * random.next() - 0.5, 5 * random.next() - 0.5)
            worst = max(worst, abs(try plan.referenceEvaluate(SIMD4(x, 1)).xyz - table.apply(x)).max())
        }
        // Float32 matrix coefficients only (measured 2.3e-8).
        #expect(worst < 1e-7, "\(worst)")
    }

    // MARK: Frozen fixtures

    /// `.v1` samples of small bakes, as Float32 bit patterns: ACES from S-Log3 to Rec.709 BT.1886 on a 5³ grid,
    /// and wide gamut from ACEScg to Rec.2100 PQ 1000 on a 5³ grid behind a 256-knot log2 shaper.
    @Test func frozenFixtures() throws {
        let aces = try BakedLUT(plan: pipeline(.aces, .sLog3, .rec709BT1886).plan, gridSize: 5)
        let wide = try BakedLUT(plan: pipeline(.wideGamut, .acesCG, .rec2100PQ1000).plan, gridSize: 5,
                                input: .sceneLinear(try .init(size: 256)))
        let picks = [0, 31, 62, 93, 124]
        func bits(_ table: FloatLookupTable) -> [[UInt32]] {
            picks.map { i in let s = table.cube!.samples[i]; return [s.x.bitPattern, s.y.bitPattern, s.z.bitPattern] }
        }
        let knots = [0, 1, 17, 128, 254, 255].map { wide.table.shaper!.samples[$0].x.bitPattern }
        #expect(bits(aces.table) == frozenACES)
        #expect(bits(wide.table) == frozenWide)
        #expect(knots == frozenKnots)
    }
}

private let frozenACES: [[UInt32]] = [
    [0, 0, 0], [1_041_005_610, 1_041_005_610, 1_041_005_611], [1_057_808_171, 1_057_808_172, 1_057_808_172],
    [1_063_772_411, 1_063_772_411, 1_063_772_411], [1_065_216_179, 1_065_216_179, 1_065_216_179],
]
private let frozenWide: [[UInt32]] = [
    [913_551_287, 913_284_572, 893_662_952], [1_054_612_339, 1_054_612_339, 1_054_612_338],
    [1_057_148_630, 1_057_148_630, 1_057_148_630], [1_060_357_391, 1_060_357_391, 1_060_357_391],
    [1_061_189_566, 1_061_189_566, 1_061_189_566],
]
private let frozenKnots: [UInt32] = [0, 1_059_256_783, 1_062_373_822, 1_064_594_922, 1_065_348_893, 1_065_353_216]

private extension SIMD4<Double> {
    var xyz: SIMD3<Double> { SIMD3(x, y, z) }
}

// MARK: - CLF documents

private let clfHeader = #"<?xml version="1.0" encoding="UTF-8"?>"#

private func clfDocument(_ body: String) -> String {
    "\(clfHeader)\n<ProcessList id=\"test\" compCLFversion=\"3.0\">\n\(body)\n</ProcessList>\n"
}

/// The specification's Examples 1–15 (Examples 1–12 wrapped in a minimal ProcessList) and the chained fixture
/// from CLFTests, literally.
private let clfDocuments: [String] = [
    clfDocument(#"""
        <LUT1D id="lut-23" name="4 Value Lut" inBitDepth="12i" outBitDepth="12i">
            <Description>1D LUT - Turn 4 grey levels into 4 inverted codes</Description>
            <Array dim="4 1">
                3
                2
                1
                0
            </Array>
        </LUT1D>
        """#),
    clfDocument(#"""
        <LUT3D id="lut-24" name="green look" interpolation="trilinear" inBitDepth="12i" outBitDepth="16f">
            <Description>3D LUT</Description>
            <Array dim="2 2 2 3">
                0.0 0.0 0.0
                0.0 0.0 1.0
                0.0 1.0 0.0
                0.0 1.0 1.0
                1.0 0.0 0.0
                1.0 0.0 1.0
                1.0 1.0 0.0
                1.0 1.0 1.0
            </Array>
        </LUT3D>
        """#),
    clfDocument(#"""
        <Matrix id="lut-28" name="AP0 to AP1" inBitDepth="16f" outBitDepth="16f" >
            <Description>3x3 color space conversion from AP0 to AP1</Description>
            <Array dim="3 3 3">
                 1.45143931614567     -0.236510746893740    -0.214928569251925
                -0.0765537733960204    1.17622969983357     -0.0996759264375522
                 0.00831614842569772  -0.00603244979102103   0.997716301365324
            </Array>
        </Matrix>
        """#),
    clfDocument(#"""
        <Matrix id="lut-25" name="colorspace conversion" inBitDepth="10i" outBitDepth="10i" >
            <Description> 3x4 Matrix , 4th column is offset </Description>
            <Array dim="3 4">
                1.2     0.0     0.0     0.002
                0.0     1.03    0.001   -0.005
                0.004   -0.007  1.004   0.0
            </Array>
        </Matrix>
        """#),
    clfDocument(#"""
        <Range inBitDepth="10i" outBitDepth="10i">
            <Description>10-bit full range to SMPTE range</Description>
            <minInValue>0</minInValue>
            <maxInValue>1023</maxInValue>
            <minOutValue>64</minOutValue>
            <maxOutValue>940</maxOutValue>
        </Range>
        """#),
    clfDocument(#"""
        <Log inBitDepth="16f" outBitDepth="16f" style="log10">
            <Description>Base 10 Logarithm</Description>
        </Log>
        """#),
    clfDocument(#"""
        <Log inBitDepth="32f" outBitDepth="32f" style="cameraLinToLog">
            <Description>Linear to DJI D-Log</Description>
            <LogParams base="10" logSideSlope="0.256663" logSideOffset="0.584555"
                linSideSlope="0.9892" linSideOffset="0.0108" linSideBreak="0.0078"
                linearSlope="6.025"/>
        </Log>
        """#),
] + [
    ("basicFwd", #"exponent="2.2""#), ("monCurveFwd", #"exponent="2.4" offset="0.055" "#),
    ("monCurveRev", #"exponent="3.0" offset="0.16" "#), ("monCurveRev", #"exponent="2.2222222222222222" offset="0.099" "#),
].map { style, params in
    clfDocument(#"""
        <Exponent inBitDepth="32f" outBitDepth="32f" style="\#(style)">
            <ExponentParams \#(params)/>
        </Exponent>
        """#)
} + [
    clfDocument(#"""
        <ASC_CDL id="cc01234" inBitDepth="16f" outBitDepth="16f" style="Fwd">
            <Description>scene 1 exterior look</Description>
            <SOPNode>
                <Slope>1.000000 1.000000 0.900000</Slope>
                <Offset>-0.030000 -0.020000 0.000000</Offset>
                <Power>1.2500000 1.000000 1.000000</Power>
            </SOPNode>
            <SatNode>
                <Saturation>1.700000</Saturation>
            </SatNode>
        </ASC_CDL>
        """#),
    #"""
    <?xml version="1.0" encoding="UTF-8"?>
    <ProcessList id="ACEScsc.ACES_to_ACEScg.a1.0.3" name="ACES2065-1 to ACEScg"
        compCLFversion="3.0">
        <Info>
            <ACEStransformID>ACEScsc.ACES_to_ACEScg.a1.0.3</ACEStransformID>
            <ACESuserName>ACES2065-1 to ACEScg</ACESuserName>
        </Info>
        <Description>ACES2065-1 to ACEScg</Description>
        <InputDescriptor>ACES2065-1</InputDescriptor>
        <OutputDescriptor>ACEScg</OutputDescriptor>
        <Matrix inBitDepth="16f" outBitDepth="16f">
            <Array dim="3 3">
                 1.451439316146 -0.236510746894 -0.214928569252
                -0.076553773396  1.176229699834 -0.099675926438
                 0.008316148426 -0.006032449791  0.997716301365
            </Array>
        </Matrix>
    </ProcessList>
    """#,
    #"""
    <?xml version="1.0" encoding="UTF-8"?>
    <ProcessList id="ACEScsc.ACES_to_ACEScct.a1.0.3" name="ACES2065-1 to ACEScct"
        compCLFversion="3.0">
        <Description>ACES2065-1 to ACEScct Log working space</Description>
        <InputDescriptor>Academy Color Encoding Specification (ACES2065-1)</InputDescriptor>
        <OutputDescriptor>ACEScct Log working space</OutputDescriptor>
        <Info>
            <ACEStransformID>ACEScsc.ACES_to_ACEScct.a1.0.3</ACEStransformID>
            <ACESuserName>ACES2065-1 to ACEScct</ACESuserName>
        </Info>
        <Matrix inBitDepth="16f" outBitDepth="16f">
            <Array dim="3 3">
                 1.451439316146 -0.236510746894 -0.214928569252
                -0.076553773396  1.176229699834 -0.099675926438
                 0.008316148426 -0.006032449791  0.997716301365
            </Array>
        </Matrix>
        <Log inBitDepth="16f" outBitDepth="16f" style="cameraLinToLog">
            <LogParams base="2" logSideSlope="0.05707762557" logSideOffset="0.5547945205"
                linSideBreak="0.0078125" />
        </Log>
    </ProcessList>
    """#,
    #"""
    <?xml version="1.0" encoding="UTF-8"?>
    <ProcessList id="5ac02dc7-1e02-4f87-af46-fa5a83d5232d" compCLFversion="3.0">
        <Description>CIE-XYZ D65 to CIELAB L*, a*, b* (scaled by 1/100, neutrals at
            0.0 chroma)</Description>
        <InputDescriptor>CIE-XYZ, D65 white (scaled [0,1])</InputDescriptor>
        <OutputDescriptor>CIELAB L*, a*, b* (scaled by 1/100, neutrals at 0.0
            chroma)</OutputDescriptor>
        <Matrix inBitDepth="16f" outBitDepth="16f">
            <Array dim="3 3">
                1.052126639 0.000000000 0.000000000
                0.000000000 1.000000000 0.000000000
                0.000000000 0.000000000 0.918224951
            </Array>
        </Matrix>
        <Exponent inBitDepth="16f" outBitDepth="16f" style="monCurveRev">
            <ExponentParams exponent="3.0" offset="0.16" />
        </Exponent>
        <Matrix inBitDepth="16f" outBitDepth="16f">
            <Array dim="3 3">
                0.00000000  1.00000000  0.00000000
                4.31034483 -4.31034483  0.00000000
                0.00000000  1.72413793 -1.72413793
            </Array>
        </Matrix>
    </ProcessList>
    """#,
    #"""
    <?xml version="1.0" encoding="UTF-8"?>
    <!-- Every node type, chained through every bit depth. -->
    <ProcessList id="fixture" name="All nodes" compCLFversion="3.0" inverseOf="fixture-inverse"
        xmlns="urn:example:clf" xml:lang="en">
        <Description xml:lang="en">First</Description>
        <Description>Second</Description>
        <Info>
            <AppRelease>1.2</AppRelease>
            <CalibrationInfo>
                <OperatorName>Colorist</OperatorName>
            </CalibrationInfo>
            <Custom key="value"><Array dim="not checked">free text</Array></Custom>
        </Info>
        <Range id="r" inBitDepth="10i" outBitDepth="12i">
            <minInValue>64</minInValue>
            <minOutValue>256.250244</minOutValue>
        </Range>
        <LUT1D id="shaper" interpolation="linear" inBitDepth="12i" outBitDepth="16i">
            <Array dim="3 3">
                0 0 0
                32767.5 30000 1e3
                65535 65535 6.5535E+4
            </Array>
        </LUT1D>
        <Matrix id="m" inBitDepth="16i" outBitDepth="16f">
            <Description>Offset matrix</Description>
            <Array dim="3 4">
                +1 0 0 -.5
                0 1. 0 0
                0 0 1 0.25
            </Array>
        </Matrix>
        <LUT3D id="cube" interpolation="tetrahedral" inBitDepth="16f" outBitDepth="32f">
            <Array dim="2 2 2 3"> 0 0 0  0 0 1  0 1 0  0 1 1  1 0 0  1 0 1  1 1 0  1 1 1 </Array>
        </LUT3D>
        <Log style="logToLin" inBitDepth="32f" outBitDepth="32f">
            <LogParams channel="R" base="10" logSideSlope="0.5"/>
            <LogParams channel="B" base="10" linSideOffset="0.01"/>
        </Log>
        <Exponent style="basicMirrorRev" inBitDepth="32f" outBitDepth="32f">
            <ExponentParams exponent="2.4" channel="G"/>
        </Exponent>
        <ASC_CDL style="RevNoClamp" inBitDepth="32f" outBitDepth="8i">
            <SatNode><Saturation>0.5</Saturation></SatNode>
        </ASC_CDL>
    </ProcessList>
    """#,
]
