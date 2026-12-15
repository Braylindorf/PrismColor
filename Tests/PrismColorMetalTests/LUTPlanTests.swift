import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing

struct LUTPlanTests {
    private static let cubeHeader = """
        DOMAIN_MIN -1 0 -2
        DOMAIN_MAX 1 2 2
        """
    private static let shaperRows = "0 0 0\n1 2 4"
    private static let redFastestRows = """
        0 0 0
        2 0 0
        0 -1 0
        2 -1 1
        0 0 0.5
        2 2 0.5
        1 -1 0.5
        3 1 1.5
        """
    private static let blueFastestRows = """
        0 0 0
        0 0 0.5
        0 -1 0
        1 -1 0.5
        2 0 0
        2 2 0.5
        2 -1 1
        3 1 1.5
        """

    @Test(arguments: FloatLookupTable.Interpolation.allCases)
    func cubeFormsMatchFloatLookup(interpolation: FloatLookupTable.Interpolation) throws {
        let files = [
            "LUT_1D_SIZE 2\n\(Self.cubeHeader)\n\(Self.shaperRows)",
            "LUT_3D_SIZE 2\n\(Self.cubeHeader)\n\(Self.redFastestRows)",
            """
            LUT_1D_SIZE 2
            LUT_3D_SIZE 2
            \(Self.cubeHeader)
            LUT_3D_INPUT_RANGE 0 2
            \(Self.shaperRows)
            \(Self.redFastestRows)
            """
        ]
        let probes = [SIMD3(-0.5, 1.5, 0.5), SIMD3(-10, 10, 10), SIMD3(0, 0.25, -0.5)]
        for (index, file) in files.enumerated() {
            let plan = try CubeLUT(text: file).transformPlan(interpolation: interpolation, behavior: .v1)
            let shaper = index == 1 ? nil : try FloatLookupTable.Shaper(
                samples: [.zero, SIMD3(1, 2, 4)], domainMin: SIMD3(-1, 0, -2), domainMax: SIMD3(1, 2, 2))
            let cube = index == 0 ? nil : try FloatLookupTable.Cube(
                gridSize: 2, samples: [.zero, SIMD3(2, 0, 0), SIMD3(0, -1, 0), SIMD3(2, -1, 1),
                                       SIMD3(0, 0, 0.5), SIMD3(2, 2, 0.5), SIMD3(1, -1, 0.5), SIMD3(3, 1, 1.5)],
                domainMin: index == 1 ? SIMD3(-1, 0, -2) : .zero,
                domainMax: index == 1 ? SIMD3(1, 2, 2) : SIMD3(repeating: 2), interpolation: interpolation)
            let direct = try FloatLookupTable(shaper: shaper, cube: cube)
            #expect(plan.inputs == 3 && plan.outputs == 3 && plan.stages.count == 1)
            if case .floatLookup(let compiled) = plan.stages.first {
                #expect(compiled == direct)
            } else {
                Issue.record("Expected one float LUT stage")
            }
            for probe in probes {
                #expect(try plan.referenceEvaluate(SIMD4(probe, -0.0)) == SIMD4(direct.apply(probe), -0.0))
            }
        }

        let combined = try CubeLUT(text: files[2])
        let defaultPlan = try combined.transformPlan()
        let specificPlan = try combined.transformPlan(interpolation: interpolation)
        let input = SIMD4(-0.5, 1.5, 0.5, 0.25)
        // Exact binary fractions for the shaper and both interpolators, including a nonlinear RG term.
        #expect(try defaultPlan.referenceEvaluate(input) == SIMD4(1, -0.5, 0.59375, 0.25))
        #expect(try specificPlan.referenceEvaluate(input) ==
                SIMD4(1, -0.5, interpolation == .trilinear ? 0.59375 : 0.625, 0.25))
        #expect(try specificPlan.referenceEvaluate(SIMD4(-10, 10, 10, 0.25)) == SIMD4(1, -1, 0.5, 0.25))
    }

    @Test func normalizedNodesAcrossAllBitDepths() throws {
        let samples = [SIMD3(-0.25, 0.125, 1.25), SIMD3(0.8, 0.4, 0.6), SIMD3(0, 1, 0.5)]
        var error = 0.0
        for input in CLFBitDepth.allCases {
            for output in CLFBitDepth.allCases {
                let depths = Self.depths(input, output)
                let nodes = [
                    "<Matrix \(depths)><Array dim='3 3'>1 .125 0 0 .5 .25 -.25 0 1</Array></Matrix>",
                    "<Matrix \(depths)><Array dim='3 4'>1 .125 0 .125 0 .5 .25 -.25 -.25 0 1 .75</Array></Matrix>",
                    """
                    <Range \(depths)>
                        <minInValue>\(input.scaleFactor * 0.125)</minInValue><maxInValue>\(input.scaleFactor * 0.875)</maxInValue>
                        <minOutValue>\(output.scaleFactor * 0.25)</minOutValue><maxOutValue>\(output.scaleFactor * 0.75)</maxOutValue>
                    </Range>
                    """,
                    """
                    <Range \(depths) style="noClamp">
                        <minInValue>\(input.scaleFactor * 0.125)</minInValue><maxInValue>\(input.scaleFactor * 0.875)</maxInValue>
                        <minOutValue>\(output.scaleFactor * 0.25)</minOutValue><maxOutValue>\(output.scaleFactor * 0.75)</maxOutValue>
                    </Range>
                    """,
                    """
                    <Range \(depths)>
                        <minInValue>\(input.scaleFactor * 0.2499)</minInValue><minOutValue>\(output.scaleFactor * 0.25)</minOutValue>
                    </Range>
                    """,
                    """
                    <Range \(depths)>
                        <maxInValue>\(input.scaleFactor * 0.7501)</maxInValue><maxOutValue>\(output.scaleFactor * 0.75)</maxOutValue>
                    </Range>
                    """,
                    "<LUT1D \(depths)><Array dim='3 1'>0 \(output.scaleFactor * 0.25) \(output.scaleFactor)</Array></LUT1D>",
                    "<LUT1D \(depths)><Array dim='2 3'>0 -10 2 50 60 70</Array></LUT1D>",
                    "<LUT1D \(depths) rawHalfs='true'><Array dim='2 1'>49152 15360</Array></LUT1D>",
                    "<LUT3D \(depths)><Array dim='2 2 2 3'>\(Self.blueFastestRows)</Array></LUT3D>",
                    "<LUT3D \(depths) interpolation='tetrahedral'><Array dim='2 2 2 3'>\(Self.blueFastestRows)</Array></LUT3D>",
                    "<Log \(depths) style='linToLog'><LogParams linSideOffset='1'/></Log>",
                    "<Exponent \(depths) style='monCurveRev'><ExponentParams exponent='2.4' offset='.055'/></Exponent>"
                ] + CLFASCCDL.Style.allCases.map { Self.cdl($0, depths: depths) }
                for node in nodes {
                    let list = try Self.processList(node)
                    let plan = try list.transformPlan()
                    for sample in samples {
                        let actual = try plan.referenceEvaluate(SIMD4(sample, -0.0))
                        let expected = Self.direct(list, sample)
                        #expect(actual.w.bitPattern == (-0.0 as Double).bitPattern)
                        for lane in 0..<3 {
                            // Float32 coefficients and samples peak at 5.60e-8 relative above 1
                            // or absolute below it, measured in the compiled domain.
                            let normalizedError = abs(actual[lane] - expected[lane]) / max(1, abs(expected[lane]))
                            error = max(error, normalizedError)
                            #expect(normalizedError <= 1e-7, "\(input.rawValue) → \(output.rawValue), \(node), lane \(lane)")
                        }
                    }
                }
            }
        }
        print("CLF all depth pairs CPU worst relative or near-zero absolute error (floor 1): \(error)")
    }

    @Test func frozenV1CLFChain() throws {
        let list = try Self.processList("""
            <Range inBitDepth="10i" outBitDepth="12i">
                <minInValue>0</minInValue><maxInValue>1023</maxInValue>
                <minOutValue>0</minOutValue><maxOutValue>4095</maxOutValue>
            </Range>
            <Matrix inBitDepth="12i" outBitDepth="32f"><Array dim="3 4">
                0.0002442002442002442 0 0 0.125
                0 0.0002442002442002442 0 -0.125
                0 0 0.0002442002442002442 0
            </Array></Matrix>
            <Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">0 0 1 1 0 0 0 1 0</Array></Matrix>
            <LUT1D inBitDepth="32f" outBitDepth="8i"><Array dim="2 3">0 0 0 255 127.5 510</Array></LUT1D>
            <LUT3D inBitDepth="8i" outBitDepth="32f" interpolation="tetrahedral">
                <Array dim="2 2 2 3">\(Self.blueFastestRows)</Array>
            </LUT3D>
            <Log inBitDepth="32f" outBitDepth="32f" style="linToLog"><LogParams linSideOffset="1"/></Log>
            <Exponent inBitDepth="32f" outBitDepth="32f" style="basicPassThruFwd"><ExponentParams exponent="2"/></Exponent>
            <ASC_CDL inBitDepth="32f" outBitDepth="32f" style="FwdNoClamp">
                <SOPNode><Slope>1 2 1</Slope><Offset>.125 0 -.125</Offset><Power>1 1 1</Power></SOPNode>
                <SatNode><Saturation>1.25</Saturation></SatNode>
            </ASC_CDL>
            """)
        let plan = try list.transformPlan(behavior: .v1)
        #expect(plan.stages.count == 12)
        let fixtures = [
            (SIMD3(0.125, 0.375, 0.25), SIMD3(0.6597647888391112, 0.4179385709113626, -0.002158194343246156)),
            (SIMD3(-0.25, 0.8125, 1.25), SIMD3(2.4006838105801465, 5.027190204127935, -0.6527375488840201)),
            (SIMD3(0.75, 0.5, 0.125), SIMD3(0.9348400128590986, -0.682629617941422, 0.33774749576828345))
        ]
        // The normalized matrix and LUT coefficients are exact binary fractions. Allow Double
        // rounding in log2, power, saturation and the code-space reference's bit-depth conversions.
        var maximum = 0.0
        for (sample, expected) in fixtures {
            let actual = try plan.referenceEvaluate(SIMD4(sample, 0.25))
            #expect(actual.w == 0.25)
            let reference = Self.direct(list, sample)
            for lane in 0..<3 {
                maximum = max(maximum, abs(actual[lane] - expected[lane]), abs(reference[lane] - expected[lane]))
            }
        }
        print("CLF v1 chain maximum absolute fixture error in normalized RGB: \(maximum)")
        #expect(maximum <= 4e-15)
    }

    @Test func narrowUnclampedRange() throws {
        let depths = Self.depths(.float32, .float32)
        let list = try Self.processList("""
            <Range \(depths) style="noClamp">
                <minInValue>100</minInValue><maxInValue>100.001</maxInValue>
                <minOutValue>0</minOutValue><maxOutValue>1</maxOutValue>
            </Range>
            """)
        let plan = try VideoMath.v2.transformPlan(for: list)
        let sample = SIMD4<Float>(100, 99.999, 100.002, 0.5)
        let expected = (SIMD4<Double>(sample) - 100) * 1000
        let cpu = try plan.referenceEvaluate(SIMD4<Double>(sample))
        let gpu = try Self.render(plan, input: [sample])[0]
        for lane in 0..<3 {
            #expect(abs(cpu[lane] - expected[lane]) < 1e-6)
            #expect(abs(Double(gpu[lane]) - expected[lane]) < 1e-6)
        }
        #expect(cpu.w == 0.5 && gpu.w == 0.5)
    }

    @Test func rangeConstantAndOneSidedAlpha() throws {
        let depths = Self.depths(.float32, .float32)
        let cases = [
            """
            <Range \(depths)><minInValue>0</minInValue><maxInValue>1</maxInValue>
                <minOutValue>.25</minOutValue><maxOutValue>.25</maxOutValue></Range>
            """,
            "<Range \(depths)><minInValue>0.25</minInValue><minOutValue>0.25</minOutValue></Range>",
            "<Range \(depths)><maxInValue>0.75</maxInValue><maxOutValue>0.75</maxOutValue></Range>",
            "<Range \(depths)><minInValue>-1e30</minInValue><minOutValue>-1e30</minOutValue></Range>",
            "<Range \(depths)><maxInValue>1e30</maxInValue><maxOutValue>1e30</maxOutValue></Range>"
        ]
        let expected = [SIMD3<Float>(repeating: 0.25), SIMD3(0.25, 0.5, 1.5), SIMD3(-1, 0.5, 0.75),
                        SIMD3(-1, 0.5, 1.5), SIMD3(-1, 0.5, 1.5)]
        let input = [SIMD4<Float>(-1, 0.5, 1.5, -0.0), SIMD4<Float>(-1, 0.5, 1.5, -0.25)]
        for (xml, rgb) in zip(cases, expected) {
            let plan = try Self.processList(xml).transformPlan()
            let output = try Self.render(plan, input: input)
            for (sample, actual) in zip(input, output) {
                let cpu = try plan.referenceEvaluate(SIMD4<Double>(sample))
                #expect(cpu == SIMD4<Double>(SIMD4(rgb, sample.w)))
                #expect(cpu.w.bitPattern == Double(sample.w).bitPattern)
                #expect(actual == SIMD4(rgb, sample.w))
                #expect(actual.w.bitPattern == sample.w.bitPattern)
            }
        }
    }

    @Test func rejectsUnrepresentablePlans() throws {
        let depths = Self.depths(.float32, .float32)
        let log = "<Log \(depths) style='log2'/>"
        let clamped = """
            <Range \(depths)>
                <minInValue>0</minInValue><maxInValue>1</maxInValue>
                <minOutValue>0</minOutValue><maxOutValue>1</maxOutValue>
            </Range>
            """
        let atLimit = String(repeating: clamped, count: 204) + String(repeating: log, count: 4)
        #expect(try Self.processList(atLimit).transformPlan().stages.count == 1024)
        let overLimit = try Self.processList(atLimit + log)
        #expect(throws: LUTPlanError.tooManyStages(limit: 1024)) { try overLimit.transformPlan() }

        let shifted = clamped.replacingOccurrences(of: "<minInValue>0", with: "<minInValue>0.5")
        let shiftedLimit = String(repeating: shifted, count: 170) + String(repeating: log, count: 4)
        #expect(try VideoMath.v2.transformPlan(for: Self.processList(shiftedLimit)).stages.count == 1024)
        #expect(throws: LUTPlanError.tooManyStages(limit: 1024)) {
            try VideoMath.v2.transformPlan(for: Self.processList(shiftedLimit + log))
        }

        let half = """
            <LUT1D \(depths) halfDomain="true"><Array dim="65536 1">\(String(repeating: "0 ", count: 65_536))</Array></LUT1D>
            """
        #expect(throws: LUTPlanError.unsupportedHalfDomain(node: 2)) { try Self.processList(log + half).transformPlan() }
        let large = "<LUT1D \(depths)><Array dim='2 1'>0 1e100</Array></LUT1D>"
        #expect(throws: LUTPlanError.unrepresentableLUTSample(node: 1)) { try Self.processList(large).transformPlan() }
        for node in [
            "<Log \(depths) style='logToLin'><LogParams linSideSlope='1e-100'/></Log>",
            "<Exponent \(depths) style='basicRev'><ExponentParams exponent='1e-100'/></Exponent>",
            "<ASC_CDL \(depths) style='Rev'><SatNode><Saturation>0</Saturation></SatNode></ASC_CDL>"
        ] {
            #expect(throws: ColorError.self) { try Self.processList(node).transformPlan() }
        }
    }

    @Test(arguments: CLFLog.Style.allCases)
    func logCPUAndMetal(style: CLFLog.Style) throws {
        let depths = Self.depths(.uint10, .float32)
        let params: String
        if style.isCamera {
            params = """
                <LogParams channel="R" base="10" logSideSlope=".256663" logSideOffset=".584555"
                    linSideSlope=".9892" linSideOffset=".0108" linSideBreak=".0078" linearSlope="6.025"/>
                <LogParams channel="G" base="10" logSideSlope=".4" logSideOffset=".25"
                    linSideSlope="1.2" linSideOffset=".02" linSideBreak=".125"/>
                """
        } else if style.usesParameters {
            params = """
                <LogParams channel="R" base="10" logSideSlope=".5" logSideOffset=".125" linSideSlope=".9" linSideOffset=".1"/>
                <LogParams channel="G" base="10" logSideSlope=".9" logSideOffset=".25" linSideSlope="1.2" linSideOffset=".05"/>
                """
        } else {
            params = ""
        }
        let list = try Self.processList("<Log \(depths) style='\(style.rawValue)'>\(params)</Log>")
        var inputs = Self.curveInputs
        if style.isCamera, case .log(let log) = list.nodes.first?.operation {
            for (lane, p) in log.parameters.enumerated() {
                let cut = try #require(p.linSideBreak)
                let inverseCut = p.logSideSlope * (Foundation.log(p.linSideSlope * cut + p.linSideOffset) / Foundation.log(p.base))
                    + p.logSideOffset
                let breakpoint = Float(style == .cameraLinToLog ? cut : inverseCut)
                for x in [breakpoint.nextDown, breakpoint, breakpoint.nextUp] {
                    var sample = SIMD4<Float>(0.2, 0.2, 0.2, -0.0)
                    sample[lane] = x
                    inputs.append(sample)
                }
            }
        }

        let encoded = [.log2, .log10, .linToLog, .cameraLinToLog].contains(style)
        let errors = try Self.checkCurve(list, inputs: inputs, encoded: encoded, name: style.rawValue)
        if encoded {
            // The log floor and other finite probes peak at 0.00350 of a 10-bit code on Metal.
            #expect(errors.absolute * 1023 <= 0.006)
        } else {
            // Antilogs peak at 8.63e-7 relative above 0.1 and 8.49e-9 absolute below it.
            #expect(errors.relative <= 3e-6)
            #expect(errors.belowFloor <= 4e-8)
        }
    }

    @Test(arguments: CLFExponent.Style.allCases)
    func exponentCPUAndMetal(style: CLFExponent.Style) throws {
        let depths = Self.depths(.float32, .uint12)
        let rOffset = style.isMonCurve ? " offset='.055'" : ""
        let gOffset = style.isMonCurve ? " offset='.16'" : ""
        let list = try Self.processList("""
            <Exponent \(depths) style='\(style.rawValue)'>
                <ExponentParams channel='R' exponent='2.4'\(rOffset)/>
                <ExponentParams channel='G' exponent='3'\(gOffset)/>
            </Exponent>
            """)
        var inputs = Self.curveInputs
        if style.isMonCurve {
            for (lane, pair) in [(2.4, 0.055), (3.0, 0.16)].enumerated() {
                let (exponent, offset) = pair
                let xBreak = offset / (exponent - 1)
                let cut = Float(style.isReverse ? pow((xBreak + offset) / (1 + offset), exponent) : xBreak)
                for x in [cut.nextDown, cut, cut.nextUp, -cut] {
                    var sample = SIMD4<Float>(0.2, 0.2, 0.2, -0.0)
                    sample[lane] = x
                    inputs.append(sample)
                }
            }
        }
        let errors = try Self.checkCurve(list, inputs: inputs, encoded: style.isReverse, name: style.rawValue)
        if style.isReverse {
            // Reverse gamma peaks at 0.00812 of a 12-bit code on the extended negative toe.
            #expect(errors.absolute * 4095 <= 0.02)
        } else {
            // Forward gamma peaks at 2.09e-7 relative above 0.1 and 1.26e-8 absolute below it.
            #expect(errors.relative <= 1e-6)
            #expect(errors.belowFloor <= 5e-8)
        }
    }

    @Test func exponentDegeneracies() throws {
        let depths = Self.depths(.float32, .float32)
        let input = [SIMD4<Float>(-0.5, -0.5, -0.5, -0.0), SIMD4<Float>(0.25, 0.25, 0.25, 0.75)]
        for style in CLFExponent.Style.allCases where style.isMonCurve {
            let list = try Self.processList("""
                <Exponent \(depths) style='\(style.rawValue)'>
                    <ExponentParams channel='R' exponent='2' offset='0'/>
                    <ExponentParams channel='G' exponent='1' offset='.055'/>
                </Exponent>
                """)
            let errors = try Self.checkCurve(list, inputs: input, encoded: false, name: "\(style.rawValue) zero divisors")
            #expect(errors.relative <= 1e-6)
            #expect(errors.belowFloor <= 5e-8)
        }

        for style in CLFExponent.Style.allCases where !style.isMonCurve && !style.isReverse {
            let plan = try Self.processList("""
                <Exponent \(depths) style='\(style.rawValue)'><ExponentParams exponent='0'/></Exponent>
                """).transformPlan()
            let sample = SIMD4<Float>(0, -0.5, 0.5, 0.75)
            let negative: Float = style == .basicFwd ? 1 : (style == .basicMirrorFwd ? -1 : -0.5)
            let expected = SIMD4<Float>(1, negative, 1, 0.75)
            #expect(try plan.referenceEvaluate(SIMD4<Double>(sample)) == SIMD4<Double>(expected))
            #expect(try Self.render(plan, input: [sample]) == [expected])
        }
    }

    @Test(arguments: [CDLParameters.Style.clamped, .unclamped])
    func inverseCDLRoundTrip(style: CDLParameters.Style) throws {
        let depths = Self.depths(.float32, .float32)
        let clamped = style == .clamped
        let forward = try Self.processList(Self.cdl(clamped ? .fwd : .fwdNoClamp, depths: depths)).transformPlan()
        let reverseList = try Self.processList(Self.cdl(clamped ? .rev : .revNoClamp, depths: depths))
        let reverse = try reverseList.transformPlan()
        let fixture = SIMD3(-0.3, 0.4, 1.2)
        let frozen = clamped ? SIMD3(0.12854122660759956, 0.17627774619428574, 0.8863543270517976) :
            SIMD3(-0.14382909090909093, 0.16537439563428574, 0.9506960817974379)
        let inverse = try CDLParameters(slope: SIMD3(1.1, 0.7, 1.2), offset: SIMD3(-0.02, 0.03, -0.13),
                                        power: SIMD3(1.25, 0.5, 2), saturation: 1.25, style: style,
                                        inverse: true, behavior: .v1)
        Self.expectClose(inverse.evaluate(fixture), frozen, absolute: 4e-16)
        // Round-trip only probes that survive both forward clamps without clipping.
        let probes = clamped ? [SIMD3(0.18, 0.4, 0.6), SIMD3(0.4, 0.3, 0.6)] :
            [SIMD3(-1.0, -0.2, 2.5), SIMD3(1.1, 0.2, -2.0), SIMD3(0.18, 0.4, 0.6)]
        var maximum = 0.0
        for sample in probes {
            let result = try reverse.referenceEvaluate(forward.referenceEvaluate(SIMD4(sample, -0.0)))
            #expect(result.w.bitPattern == (-0.0 as Double).bitPattern)
            for lane in 0..<3 {
                maximum = max(maximum, abs(result[lane] - sample[lane]))
            }
        }
        print("CLF inverse CDL \(style) maximum round-trip error in starting RGB units: \(maximum)")
        #expect(maximum <= 2e-15)
        let errors = try Self.checkCurve(reverseList, inputs: Self.curveInputs, encoded: clamped, name: "\(style) inverse CDL")
        if clamped {
            // Measured 0.000126 of a 10-bit code.
            #expect(errors.absolute * 1023 <= 0.001)
        } else {
            // Measured 2.64e-7 relative above 0.1 and 3.00e-8 absolute below it.
            #expect(errors.relative <= 1e-6)
            #expect(errors.belowFloor <= 1e-7)
        }
    }
}

private extension LUTPlanTests {
    static let curveInputs: [SIMD4<Float>] = {
        let levels: [Float] = [-2, -1, -0.1, -0.0, 0, 1e-20, 0.001, 0.0078, 0.018, 0.04, 0.125, 0.18, 0.5, 0.9, 1, 1.25, 2]
        return levels.indices.map {
            SIMD4(levels[$0], levels[($0 + 5) % levels.count], levels[($0 + 11) % levels.count], -0.0)
        }
    }()

    static func depths(_ input: CLFBitDepth, _ output: CLFBitDepth) -> String {
        "inBitDepth='\(input.rawValue)' outBitDepth='\(output.rawValue)'"
    }

    static func processList(_ nodes: String) throws -> CLFProcessList {
        try CLFProcessList(xml: """
            <?xml version="1.0" encoding="UTF-8"?>
            <ProcessList id="plan-test" compCLFversion="3.0">\(nodes)</ProcessList>
            """)
    }

    static func cdl(_ style: CLFASCCDL.Style, depths: String) -> String {
        """
        <ASC_CDL \(depths) style="\(style.rawValue)">
            <SOPNode><Slope>1.1 .7 1.2</Slope><Offset>-.02 .03 -.13</Offset><Power>1.25 .5 2</Power></SOPNode>
            <SatNode><Saturation>1.25</Saturation></SatNode>
        </ASC_CDL>
        """
    }

    struct ErrorMaxima {
        var absolute = 0.0
        var relative = 0.0
        var belowFloor = 0.0

        mutating func include(_ actual: Double, expected: Double) {
            let error = abs(actual - expected)
            #expect(error.isFinite)
            absolute = max(absolute, error)
            if abs(expected) < 0.1 {
                belowFloor = max(belowFloor, error)
            } else {
                relative = max(relative, error / abs(expected))
            }
        }
    }

    static func checkCurve(_ list: CLFProcessList, inputs: [SIMD4<Float>],
                           encoded: Bool, name: String) throws -> ErrorMaxima {
        let plan = try list.transformPlan()
        let outputs = try render(plan, input: inputs)
        var cpuErrors = ErrorMaxima(), metalErrors = ErrorMaxima()
        for (input, output) in zip(inputs, outputs) {
            let rgb = SIMD3(Double(input.x), Double(input.y), Double(input.z))
            let actual = try plan.referenceEvaluate(SIMD4(rgb, Double(input.w)))
            let expected = direct(list, rgb)
            #expect(actual.w.bitPattern == Double(input.w).bitPattern)
            #expect(output.w.bitPattern == input.w.bitPattern)
            for lane in 0..<3 {
                cpuErrors.include(actual[lane], expected: expected[lane])
                metalErrors.include(Double(output[lane]), expected: actual[lane])
            }
        }
        // The two Double implementations use different base conversions and equation arrangements.
        #expect(cpuErrors.relative <= 1e-13)
        #expect(cpuErrors.belowFloor <= 3e-15)
        let codeScale = list.nodes.last?.outBitDepth.scaleFactor ?? 1
        let codes = codeScale == 1 ? 1023 : codeScale
        print("CLF \(name) CPU \(cpuErrors); Metal \(metalErrors)"
              + (encoded ? "; \(metalErrors.absolute * codes) codes at scale \(codes)" : ""))
        return metalErrors
    }

    static func render(_ plan: TransformPlan, input: [SIMD4<Float>]) throws -> [SIMD4<Float>] {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let queue = try #require(device.makeCommandQueue())
        let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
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
        return Array(UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count))
    }

    static func expectClose(_ actual: SIMD3<Double>, _ expected: SIMD3<Double>, absolute: Double) {
        for lane in 0..<3 {
            #expect(abs(actual[lane] - expected[lane]) <= absolute)
        }
    }
}

// Independent Academy CLF v3 model evaluator. It uses the written code units for matrices, ranges
// and table values, and computes with Double table data and parameters straight from the parser.
private extension LUTPlanTests {
    static func direct(_ list: CLFProcessList, _ sample: SIMD3<Double>) -> SIMD3<Double> {
        list.nodes.reduce(sample) { value, node in
            let inScale = node.inBitDepth.scaleFactor, outScale = node.outBitDepth.scaleFactor
            let raw = value * inScale
            switch node.operation {
            case .matrix(let matrix):
                var result = matrix.offsets ?? .zero
                for row in 0..<3 {
                    for column in 0..<3 {
                        result[row] += matrix.coefficients[3 * row + column] * raw[column]
                    }
                }
                return result / outScale
            case .range(let range):
                if let lo = range.minInValue, let hi = range.maxInValue,
                   let low = range.minOutValue, let high = range.maxOutValue {
                    let scaled = (raw - lo) * ((high - low) / (hi - lo)) + low
                    guard range.style == .clamp else { return scaled / outScale }
                    return SIMD3(min(max(low, scaled.x), high), min(max(low, scaled.y), high),
                                 min(max(low, scaled.z), high)) / outScale
                }
                return rgb { lane in
                    let scaled = raw[lane] * (outScale / inScale)
                    if let low = range.minOutValue { return max(low, scaled) / outScale }
                    if let high = range.maxOutValue { return min(high, scaled) / outScale }
                    return scaled / outScale
                }
            case .lut1D(let lut):
                return rgb { lane in
                    let index = min(max(raw[lane], 0), inScale) * Double(lut.length - 1) / inScale
                    let left = min(Int(index), lut.length - 2)
                    let component = lut.components == 1 ? 0 : lane
                    let a = lut.values[left * lut.components + component]
                    let b = lut.values[(left + 1) * lut.components + component]
                    return (a + (index - Double(left)) * (b - a)) / outScale
                }
            case .lut3D(let lut):
                return directCube(lut, raw: raw, inScale: inScale) / outScale
            case .log(let log):
                return rgb { lane in directLog(log, lane: lane, value[lane]) }
            case .exponent(let exponent):
                return rgb { lane in directExponent(exponent, lane: lane, value[lane]) }
            case .ascCDL(let cdl):
                return directCDL(cdl, value)
            }
        }
    }

    // CLF v3, “LUT3D” and “Appendix A: Interpolation”.
    static func directCube(_ lut: CLFLUT3D, raw: SIMD3<Double>, inScale: Double) -> SIMD3<Double> {
        let scale = Double(lut.gridSize - 1)
        let positions = rgb { min(max(raw[$0], 0), inScale) * scale / inScale }
        var cell = SIMD3<Int>(min(Int(positions.x), lut.gridSize - 2),
                             min(Int(positions.y), lut.gridSize - 2), min(Int(positions.z), lut.gridSize - 2))
        let fraction = positions - SIMD3(Double(cell.x), Double(cell.y), Double(cell.z))
        if lut.interpolation == .trilinear {
            var output = SIMD3<Double>.zero
            for r in 0...1 {
                for g in 0...1 {
                    for b in 0...1 {
                        let weight = (r == 0 ? 1 - fraction.x : fraction.x)
                            * (g == 0 ? 1 - fraction.y : fraction.y)
                            * (b == 0 ? 1 - fraction.z : fraction.z)
                        output += weight * lut.entry(r: cell.x + r, g: cell.y + g, b: cell.z + b)
                    }
                }
            }
            return output
        }
        let axes = (0..<3).sorted { fraction[$0] > fraction[$1] }
        var previous = lut.entry(r: cell.x, g: cell.y, b: cell.z)
        var output = previous
        for axis in axes {
            cell[axis] += 1
            let next = lut.entry(r: cell.x, g: cell.y, b: cell.z)
            output += fraction[axis] * (next - previous)
            previous = next
        }
        return output
    }

    // CLF v3, “Log” and “Solving for LogParams”.
    static func directLog(_ log: CLFLog, lane: Int, _ x: Double) -> Double {
        let floor = 0x1p-126
        switch log.style {
        case .log2: return Foundation.log2(max(x, floor))
        case .log10: return Foundation.log10(max(x, floor))
        case .antiLog2: return pow(2, x)
        case .antiLog10: return pow(10, x)
        default: break
        }
        let channel = CLFChannel.allCases[lane]
        let p = log.parameters.first { $0.channel == channel || $0.channel == nil }
        let base = p?.base ?? 2
        let gain = p?.logSideSlope ?? 1, bias = p?.logSideOffset ?? 0
        let slope = p?.linSideSlope ?? 1, offset = p?.linSideOffset ?? 0
        let lnBase = Foundation.log(base)
        let inverse = log.style == .logToLin || log.style == .cameraLogToLin
        if log.style.isCamera, let cut = p?.linSideBreak {
            let atCut = slope * cut + offset
            let encodedCut = gain * Foundation.log(atCut) / lnBase + bias
            let gradient = p?.linearSlope ?? (gain * slope) / (atCut * lnBase)
            if inverse, x <= encodedCut { return cut + (x - encodedCut) / gradient }
            if !inverse, x <= cut { return encodedCut + (x - cut) * gradient }
        }
        if inverse { return (pow(base, (x - bias) / gain) - offset) / slope }
        return bias + gain * Foundation.log(max(slope * x + offset, floor)) / lnBase
    }

    // CLF v3, “Exponent”, using the specified power and toe equations.
    static func directExponent(_ exponent: CLFExponent, lane: Int, _ input: Double) -> Double {
        let channel = CLFChannel.allCases[lane]
        let parameter = exponent.parameters.first { $0.channel == channel || $0.channel == nil }
        let g = parameter?.exponent ?? 1, k = parameter?.offset ?? 0
        let inverse = exponent.style.isReverse
        let power = inverse ? 1 / g : g
        switch exponent.style {
        case .basicFwd, .basicRev: return pow(max(input, 0), power)
        case .basicMirrorFwd, .basicMirrorRev: return copysign(pow(abs(input), power), input)
        case .basicPassThruFwd, .basicPassThruRev: return input < 0 ? input : pow(input, power)
        default: break
        }

        let mirror = exponent.style == .monCurveMirrorFwd || exponent.style == .monCurveMirrorRev
        let x = mirror ? abs(input) : input
        let magnitude: Double
        if g == 1 {
            magnitude = x
        } else if k == 0 {
            magnitude = pow(max(x, 0), power)
        } else {
            let xBreak = k / (g - 1)
            let yBreak = pow(k * g / ((g - 1) * (1 + k)), g)
            let gradient = yBreak / xBreak
            if inverse {
                magnitude = x >= yBreak ? (1 + k) * pow(x, 1 / g) - k : x / gradient
            } else {
                magnitude = x >= xBreak ? pow((x + k) / (1 + k), g) : x * gradient
            }
        }
        return mirror ? copysign(magnitude, input) : magnitude
    }

    // CLF v3, “ASC_CDL”. Forward applies SOP before saturation. Reverse applies inverse
    // saturation (on clamped input for Rev) before inverse SOP.
    static func directCDL(_ cdl: CLFASCCDL, _ input: SIMD3<Double>) -> SIMD3<Double> {
        let clamped = cdl.style == .fwd || cdl.style == .rev
        func clip(_ x: Double) -> Double { clamped ? min(1, max(0, x)) : x }
        func luma(_ x: SIMD3<Double>) -> Double { 0.2126 * x.x + 0.7152 * x.y + 0.0722 * x.z }

        if cdl.style == .rev || cdl.style == .revNoClamp {
            let bounded = rgb { clip(input[$0]) }
            let gray = luma(bounded)
            return rgb { lane in
                let unsat = clip(gray + (bounded[lane] - gray) / cdl.saturation)
                let unpowered = unsat < 0 ? unsat : pow(unsat, 1 / cdl.power[lane])
                return clip((unpowered - cdl.offset[lane]) / cdl.slope[lane])
            }
        }
        let sop = rgb { lane in
            let shifted = clip(input[lane] * cdl.slope[lane] + cdl.offset[lane])
            return shifted < 0 ? shifted : pow(shifted, cdl.power[lane])
        }
        let gray = luma(sop)
        return rgb { lane in clip(gray + cdl.saturation * (sop[lane] - gray)) }
    }

    static func rgb(_ body: (Int) -> Double) -> SIMD3<Double> {
        SIMD3(body(0), body(1), body(2))
    }
}
