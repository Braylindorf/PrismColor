import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing

struct CDLTests {
    @Test func frozenV1Equations() throws {
        // Academy CLF specification, ASC_CDL forward equations and Example 12 parameters.
        // For RGB (0.5, 0.25, 0.75), SOP is (0.47^1.25, 0.23, 0.675).
        // Evaluate the published luma and saturation equations in decimal before rounding to Double.
        let stage = try CDLParameters(slope: SIMD3(1, 1, 0.9), offset: SIMD3(-0.03, -0.02, 0),
                                      power: SIMD3(1.25, 1, 1), saturation: 1.7, style: .clamped, behavior: .v1)
        let expected = SIMD3(0.45438734652075595, 0.18382429188796987, 0.94032429188796987)
        let actual = stage.evaluate(SIMD3(0.5, 0.25, 0.75))
        for lane in 0..<3 {
            // A few Double roundings in SOP and saturation, in normalized 10-bit code values.
            #expect(abs(actual[lane] - expected[lane]) * 1023 <= 5e-13)
        }

        // A negative input can enter range after offset, and a value above one must clamp before power
        // contributes to luma. SOP is (0.25, 1, 0), so desaturation yields 0.76835 on each lane.
        let sop = try CDLParameters(offset: SIMD3(0.75, 0, -0.5), power: SIMD3(2, 2, 0.5),
                                    saturation: 0, style: .clamped, behavior: .v1)
        let gray = sop.evaluate(SIMD3(-0.25, 2, 0.25))
        for lane in 0..<3 { #expect(abs(gray[lane] - 0.76835) * 1023 <= 5e-13) }

        let sat = try CDLParameters(saturation: 2, style: .clamped, behavior: .v1)
        #expect(sat.evaluate(SIMD3(1, 0, 0)) == SIMD3(1, 0, 0))
        let extended = try CDLParameters(power: SIMD3(0.5, 2, 2), saturation: 2,
                                         style: .unclamped, behavior: .v1)
        // Power leaves -4 alone and maps (2, 0.5) to (4, 0.25). Luma is 2.02845.
        let hdr = extended.evaluate(SIMD3(-4, 2, 0.5))
        let hdrExpected = SIMD3(-10.02845, 5.97155, -1.52845)
        for lane in 0..<3 { #expect(abs(hdr[lane] / hdrExpected[lane] - 1) <= 1e-15) }
    }

    @Test func identityAndExtremeValues() throws {
        for style in [CDLParameters.Style.clamped, .unclamped] {
            let stage = try CDLParameters(style: style)
            let unit = SIMD3(-0.0, 0.27, 1.0)
            let input = style == .clamped ? unit : SIMD3(-0.0, -8.0, 16.0)
            let result = stage.evaluate(input)
            let floatResult = stage.evaluateFloat(SIMD3<Float>(input))
            for lane in 0..<3 {
                #expect(result[lane].bitPattern == input[lane].bitPattern)
                #expect(floatResult[lane].bitPattern == Float(input[lane]).bitPattern)
            }
        }
        for saturation in [0.0, 0.5, 2, Double(Float.greatestFiniteMagnitude)] {
            let stage = try CDLParameters(slope: SIMD3(2, 1, 0), power: SIMD3(2, 0.5, 1),
                                          saturation: saturation, style: .unclamped)
            let maxDouble = Double.greatestFiniteMagnitude, maxFloat = Float.greatestFiniteMagnitude
            let doubleResult = stage.evaluate(SIMD3(maxDouble, -maxDouble, maxDouble))
            let floatResult = stage.evaluateFloat(SIMD3(maxFloat, -maxFloat, maxFloat))
            #expect((0..<3).allSatisfy { doubleResult[$0].isFinite && floatResult[$0].isFinite })
        }
    }

    @Test func validatesParameters() throws {
        for value in [-1, .infinity, .nan, Double.greatestFiniteMagnitude] {
            #expect(throws: ColorError.self) { try CDLParameters(slope: SIMD3(1, value, 1), style: .clamped) }
            #expect(throws: ColorError.self) { try CDLParameters(saturation: value, style: .unclamped) }
        }
        for value in [0, -1, .infinity, .nan, Double.leastNonzeroMagnitude] {
            #expect(throws: ColorError.self) { try CDLParameters(power: SIMD3(1, 1, value), style: .clamped) }
        }
        #expect(throws: ColorError.self) { try CDLParameters(offset: SIMD3(0, .infinity, 0), style: .clamped) }
        let zeroSlope = try CDLParameters(slope: .zero, offset: SIMD3(0.25, -0.5, 2), style: .unclamped)
        #expect(zeroSlope.evaluate(SIMD3(-1, 0, 1)) == zeroSlope.offset)
    }

    @Test(arguments: [CDLDocument.Kind.cc, .ccc, .cdl]) func xmlRoundTrips(kind: CDLDocument.Kind) throws {
        let parameters = try CDLParameters(slope: SIMD3(1, 0.8, 0.75), offset: SIMD3(-0.0, -0.2, 0),
                                           power: SIMD3(0.91, 1.2, 1), saturation: 0.85, style: .unclamped)
        let correction = CDLCorrection(parameters: parameters, id: "shot <A & \"B\">\n\t",
                                       descriptions: [" café & <look>\r\n", ""], sopDescriptions: ["SOP"],
                                       satDescriptions: ["Sat"], decisionDescriptions: kind == .cdl ? ["Shot"] : [])
        let corrections = kind == .cc ? [correction] : [correction, CDLCorrection(parameters: parameters, id: "B")]
        let document = try CDLDocument(kind: kind, corrections: corrections,
                                       descriptions: kind == .cc ? [] : ["Group"])
        let data = try document.xmlData()
        let decoded = try CDLDocument.read(data, style: .unclamped)
        #expect(decoded == document)
        #expect(decoded.corrections[0].parameters.offset.x.bitPattern == parameters.offset.x.bitPattern)
        #expect(try decoded.xmlData() == data)
    }

    private static let nodes = """
        <SOPNode><Slope>1 1 1</Slope><Offset>0 0 0</Offset><Power>1 1 1</Power></SOPNode>
        <SATNode><Saturation>1</Saturation></SATNode>
        """

    @Test(arguments: [CDLDocument.Kind.cc, .ccc, .cdl])
    func indentedNumericElements(kind: CDLDocument.Kind) throws {
        let parameters = try CDLParameters(offset: [-0.25, 0, 0.5], saturation: 0.75, style: .clamped)
        let document = try CDLDocument(kind: kind, corrections: [.init(parameters: parameters, id: "A")])
        let xml = String(decoding: try document.xmlData(), as: UTF8.self)
        for tag in ["Slope", "Offset", "Power", "Saturation"] {
            let close = "</\(tag)>"
            for whitespace in ["  ", "\t\t", "\r\n    ", "\n\t "] {
                let indented = xml.replacingOccurrences(of: close, with: whitespace + close)
                #expect(try CDLDocument.read(Data(indented.utf8), style: .clamped) == document)
            }
            for extra in ["  2  ", "\n\tbad", "\u{00a0}"] {
                let malformed = xml.replacingOccurrences(of: close, with: extra + close)
                #expect(throws: ColorError.self) { try CDLDocument.read(Data(malformed.utf8), style: .clamped) }
            }
        }
    }

    @Test func alternateSpellingAndPrefixedNamespace() throws {
        let xml = """
            <cdl:ColorCorrection xmlns:cdl="urn:ASC:CDL:v1.2" id="A">
              <cdl:Description><![CDATA[A & B]]></cdl:Description>
              <cdl:SOPNode><cdl:Slope>1 1 1</cdl:Slope><cdl:Offset>0 0 0</cdl:Offset>
                <cdl:Power>1 1 1</cdl:Power></cdl:SOPNode>
              <cdl:SATNode><cdl:Saturation>1</cdl:Saturation></cdl:SATNode>
            </cdl:ColorCorrection>
            """
        let document = try CDLDocument.read(Data(xml.utf8), style: .clamped)
        #expect(document.kind == .cc)
        #expect(document.corrections == [CDLCorrection(parameters: try CDLParameters(style: .clamped),
                                                       id: "A", descriptions: ["A & B"])])
    }

    @Test func rejectsMalformedXML() {
        let nodes = Self.nodes
        let valid = "<ColorCorrection>\(nodes)</ColorCorrection>"
        let malformed = [
            "<ColorCorrection/>", "<ColorCorrection>\(nodes)", "<Wrong>\(valid)</Wrong>",
            "<ColorDecisionList>\(valid)</ColorDecisionList>", "<ColorDecisionList><ColorDecision/></ColorDecisionList>",
            valid.replacingOccurrences(of: "<Power>1 1 1</Power>", with: ""),
            valid.replacingOccurrences(of: "<SATNode><Saturation>1</Saturation></SATNode>", with: ""),
            valid.replacingOccurrences(of: "<Slope>1 1 1</Slope>", with: "<Slope>1 1</Slope>"),
            valid.replacingOccurrences(of: "<Slope>1 1 1</Slope>", with: "<Slope>1 1 1 1</Slope>"),
            valid.replacingOccurrences(of: "<Slope>1 1 1</Slope>", with: "<Slope>1 one 1</Slope>"),
            valid.replacingOccurrences(of: "<Slope>1 1 1</Slope>", with: "<Slope>1 nan 1</Slope>"),
            "<ColorCorrection>\(nodes)\(nodes)</ColorCorrection>",
            "<ColorCorrection id='A'><Description><Nested/></Description>\(nodes)</ColorCorrection>",
            "<!DOCTYPE ColorCorrection SYSTEM 'file:///nonexistent'>\(valid)",
            "<!DOCTYPE ColorCorrection [<!ENTITY test '1'>]>\(valid)",
            "<!DOCTYPE ColorCorrection [<!ENTITY test SYSTEM 'file:///nonexistent'>]>\(valid)"
        ]
        for (index, xml) in malformed.enumerated() {
            #expect(throws: ColorError.self, "Invalid case \(index)") {
                try CDLDocument.read(Data(xml.utf8), style: .clamped)
            }
        }
    }

    @Test func boundsXML() throws {
        let oversized = Data(repeating: 0x20, count: CDLDocument.maximumBytes + 1)
        #expect(throws: ColorError.self) { try CDLDocument.read(oversized, style: .clamped) }
        let collection = "<ColorCorrectionCollection>" +
            String(repeating: "<ColorCorrection>\(Self.nodes)</ColorCorrection>", count: CDLDocument.maximumCorrections + 1) +
            "</ColorCorrectionCollection>"
        #expect(throws: ColorError.self) { try CDLDocument.read(Data(collection.utf8), style: .clamped) }
        let tooManyElements = "<ColorCorrection>" + Self.nodes +
            String(repeating: "<Description/>", count: CDLDocument.maximumCorrections * 16) + "</ColorCorrection>"
        #expect(throws: ColorError.self) { try CDLDocument.read(Data(tooManyElements.utf8), style: .clamped) }
        let correction = CDLCorrection(parameters: try CDLParameters(style: .clamped),
                                       descriptions: [String(repeating: "<", count: CDLDocument.maximumBytes / 4)])
        let document = try CDLDocument(kind: .cc, corrections: [correction])
        #expect(throws: ColorError.self) { try document.xmlData() }
    }

    @Test(arguments: [CDLParameters.Style.clamped, .unclamped], [false, true])
    func parameterValuesKeepMetalSource(style: CDLParameters.Style, inverse: Bool) throws {
        let identity = try CDLParameters(style: style, inverse: inverse)
        let adjusted = try CDLParameters(slope: [1.1, 0.7, 1.2], offset: [-0.02, 0.03, -0.13],
                                         power: [1.25, 0.5, 2], saturation: 1.7, style: style, inverse: inverse)
        let first = try identity.metalStatements(base: 7)
        let second = try adjusted.metalStatements(base: 7)
        #expect(first.source == second.source)
        #expect(first.coefficients.count == second.coefficients.count)
        #expect(first.coefficients != second.coefficients)
        let exponents: [Float] = inverse ? [0.8, 2, 0.5] : [1.25, 0.5, 2]
        #expect(Array(second.coefficients[6...8]) == exponents)
    }

    @Test(arguments: [CDLParameters.Style.clamped, .unclamped]) func packedFloat4OnMetal(style: CDLParameters.Style) throws {
        let stage = try CDLParameters(slope: SIMD3(1.1, 0.7, 1.2), offset: SIMD3(-0.02, 0.03, -0.13),
                                      power: SIMD3(1.25, 0.5, 2), saturation: 1.7, style: style, behavior: .v1)
        let levels: [Float] = [-8, -1, -0.1, 0, 0.0001, 0.01, 0.05, 0.18, 0.5, 0.9, 1, 2, 5, 16]
        let input = levels.flatMap { r in
            levels.flatMap { g in levels.map { b in SIMD4(r, g, b, 0.375) } }
        }
        let plan = try TransformPlan(inputs: 3, stages: [.cdl(stage)])
        let result = try Self.render(plan, input: input)
        var absolute = [0.0, 0.0], relative = [0.0, 0.0]
        for (sample, output) in zip(input, result) {
            #expect(output.w.bitPattern == sample.w.bitPattern)
            let expected = try plan.referenceEvaluate(SIMD4<Double>(sample))
            let cpuFloat = stage.evaluateFloat(SIMD3(sample.x, sample.y, sample.z))
            for lane in 0..<3 {
                for (backend, actual) in [cpuFloat[lane], output[lane]].enumerated() {
                    let error = abs(Double(actual) - expected[lane])
                    #expect(error.isFinite)
                    if style == .unclamped && abs(expected[lane]) >= 0.1 {
                        relative[backend] = max(relative[backend], error / abs(expected[lane]))
                    } else {
                        absolute[backend] = max(absolute[backend], error)
                    }
                }
            }
        }
        if style == .clamped {
            let codes = absolute.map { $0 * 1023 }
            print("CDL clamped max error in 10-bit codes (Float, Metal): \(codes)")
            // Allow headroom for Float power and GPU rounding.
            #expect(codes.allSatisfy { $0 <= 0.001 })
        } else {
            print("CDL unclamped (Float, Metal) relative error: \(relative), absolute error below 0.1: \(absolute)")
            // Allow headroom for cancellation in saturation and differences in the Float power function.
            #expect(relative.allSatisfy { $0 <= 1.5e-5 })
            #expect(absolute.allSatisfy { $0 <= 1.5e-6 })
        }

        let identity = try CDLParameters(style: style)
        let identityPlan = try TransformPlan(inputs: 3, stages: [.cdl(identity)])
        let probe = style == .clamped ? SIMD4<Float>(-0.0, 0.27, 1, 0.375) : SIMD4<Float>(-0.0, -8, 16, 0.375)
        let rendered = try #require(Self.render(identityPlan, input: [probe]).first)
        #expect((0..<4).allSatisfy { rendered[$0].bitPattern == probe[$0].bitPattern })
        if style == .unclamped {
            let edge = Float.greatestFiniteMagnitude
            let extreme = try #require(Self.render(plan, input: [SIMD4(edge, -edge, edge, 0.375)]).first)
            #expect((0..<3).allSatisfy { extreme[$0].isFinite })
        }
    }

    private static func render(_ plan: TransformPlan, input: [SIMD4<Float>]) throws -> [SIMD4<Float>] {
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
        let results = output.contents().assumingMemoryBound(to: SIMD4<Float>.self)
        return Array(UnsafeBufferPointer(start: results, count: input.count))
    }
}

/// CDL XML has no direction field, so a document refuses inverse corrections instead of writing them forward.
@Test func cdlDocumentsRejectInverseCorrections() throws {
    let forward = try CDLParameters(slope: SIMD3(repeating: 2), style: .unclamped)
    let inverse = try CDLParameters(slope: SIMD3(repeating: 2), style: .unclamped, inverse: true)
    for kind in [CDLDocument.Kind.cc, .ccc, .cdl] {
        _ = try CDLDocument(kind: kind, corrections: [CDLCorrection(parameters: forward)])
        #expect(throws: ColorError.self) { try CDLDocument(kind: kind, corrections: [CDLCorrection(parameters: inverse)]) }
    }
}
