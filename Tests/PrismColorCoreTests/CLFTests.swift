import Foundation
import PrismColorCore
import Testing

// Section names refer to the Academy "Common LUT Format (CLF) - A Common File Format for Look-Up Tables", v3.0,
// docs.acescentral.com/clf/specification. Examples 1–12 are single nodes; the tests wrap each one in a minimal
// ProcessList. Examples 13–15 are complete documents and are written here as the specification prints them.

private let header = #"<?xml version="1.0" encoding="UTF-8"?>"#

private func document(_ body: String, attributes: String = #"id="test" compCLFversion="3.0""#) -> String {
    "\(header)\n<ProcessList \(attributes)>\n\(body)\n</ProcessList>\n"
}

private func parse(_ body: String) throws -> CLFProcessList {
    try CLFProcessList(xml: document(body))
}

private func rejection(_ xml: String) -> CLFError? {
    do {
        _ = try CLFProcessList(xml: xml)
        return nil
    } catch {
        return error
    }
}

private func rejection(body: String) -> CLFError? { rejection(document(body)) }

private func only(_ list: CLFProcessList) -> CLFOperation? { list.nodes.count == 1 ? list.nodes[0].operation : nil }

/// A canonical text rendering of a parsed model, used to freeze fixtures. Doubles print in Swift's shortest
/// round-trip form, so equal text means equal values.
private func dump(_ list: CLFProcessList) -> String {
    var lines: [String] = []
    func opt(_ value: (some CustomStringConvertible)?) -> String { value.map { "\($0)" } ?? "-" }
    func text(_ t: CLFText?) -> String { t.map { "\"\($0.text)\"" + ($0.language.map { "@\($0)" } ?? "") } ?? "-" }
    func vector(_ v: SIMD3<Double>) -> String { "(\(v.x), \(v.y), \(v.z))" }
    func meta(_ m: CLFMetadata, _ depth: Int) {
        let attributes = m.attributes.keys.sorted().map { "\($0)=\(m.attributes[$0] ?? "")" }.joined(separator: " ")
        let body = m.children.isEmpty ? " \"\(m.text)\"" : ""
        lines.append(String(repeating: "  ", count: depth) + "<\(m.name)\(attributes.isEmpty ? "" : " " + attributes)>\(body)")
        for child in m.children { meta(child, depth + 1) }
    }
    lines.append("ProcessList id=\(list.id) name=\(opt(list.name)) compCLFversion=\(list.compCLFVersion) inverseOf=\(opt(list.inverseOf))")
    for d in list.descriptions { lines.append("Description \(text(d))") }
    lines.append("InputDescriptor \(text(list.inputDescriptor))")
    lines.append("OutputDescriptor \(text(list.outputDescriptor))")
    if let info = list.info { meta(info, 0) }
    for node in list.nodes {
        var line = "node id=\(opt(node.id)) name=\(opt(node.name)) \(node.inBitDepth.rawValue)→\(node.outBitDepth.rawValue)"
        for d in node.descriptions { line += " desc=\(text(d))" }
        lines.append(line)
        switch node.operation {
        case .matrix(let m):
            lines.append("  Matrix \(m.coefficients) offsets=\(m.offsets.map(vector) ?? "-")")
        case .range(let r):
            lines.append("  Range in=\(opt(r.minInValue))…\(opt(r.maxInValue)) out=\(opt(r.minOutValue))…\(opt(r.maxOutValue)) \(r.style)")
        case .lut1D(let l):
            lines.append("  LUT1D \(l.length)×\(l.components) \(l.interpolation) halfDomain=\(l.halfDomain) rawHalfs=\(l.rawHalfs) \(l.values.count <= 24 ? "\(l.values)" : "\(l.values.count) values")")
        case .lut3D(let l):
            lines.append("  LUT3D \(l.gridSize)³ \(l.interpolation) \(l.values)")
        case .log(let l):
            lines.append("  Log \(l.style.rawValue)")
            for p in l.parameters {
                lines.append("    base=\(p.base) logSide=\(p.logSideSlope),\(p.logSideOffset) linSide=\(p.linSideSlope),\(p.linSideOffset) break=\(opt(p.linSideBreak)) linearSlope=\(opt(p.linearSlope)) channel=\(opt(p.channel?.rawValue))")
            }
        case .exponent(let e):
            lines.append("  Exponent \(e.style.rawValue)")
            for p in e.parameters {
                lines.append("    exponent=\(p.exponent) offset=\(opt(p.offset)) channel=\(opt(p.channel?.rawValue))")
            }
        case .ascCDL(let c):
            lines.append("  ASC_CDL \(c.style.rawValue) slope=\(vector(c.slope)) offset=\(vector(c.offset)) power=\(vector(c.power)) sat=\(c.saturation)")
        }
    }
    return lines.joined(separator: "\n")
}

@Suite struct CLFTests {
    @Test func exportCountsContainerWhitespace() throws {
        let table = try FloatLookupTable(shaper: .init(samples: [.zero, .one]))
        // One opening LF, then four spaces and one LF per description and per LUT node.
        let count = (CLFLimits.textBytes - 1) / 5
        let list = CLFProcessList(lookupTable: table, id: "x", descriptions: Array(repeating: "", count: count))
        #expect(throws: CLFError(.limitExceeded(.textBytes), element: "ProcessList")) {
            _ = try list.encodedData()
        }
    }

    @Test func exportCountsDecodedUTF8PerElement() throws {
        let table = try FloatLookupTable(shaper: .init(samples: [.zero, .one]))
        let prefix = "色&<"
        let limit = prefix + String(repeating: "x", count: CLFLimits.textBytes - prefix.utf8.count)
        for text in [String(limit.dropLast()), limit] {
            let list = CLFProcessList(lookupTable: table, id: "text", descriptions: [text], inputDescriptor: "in")
            #expect(try CLFProcessList(xml: list.encodedXML()) == list)
            #expect(try CLFProcessList(data: list.encodedData()) == list)
        }
        let over = limit + "x"
        let cases = [
            ("Description", CLFProcessList(lookupTable: table, id: "text", descriptions: [over])),
            ("InputDescriptor", CLFProcessList(lookupTable: table, id: "text", inputDescriptor: over)),
            ("OutputDescriptor", CLFProcessList(lookupTable: table, id: "text", outputDescriptor: over))
        ]
        for (element, list) in cases {
            let error = CLFError(.limitExceeded(.textBytes), element: element)
            #expect(throws: error) { _ = try list.encodedXML() }
            #expect(throws: error) { _ = try list.encodedData() }
        }
    }

    // MARK: Specification examples

    /// LUT1D, Example 1.
    @Test func example1LUT1D() throws {
        let list = try parse(#"""
            <LUT1D id="lut-23" name="4 Value Lut" inBitDepth="12i" outBitDepth="12i">
                <Description>1D LUT - Turn 4 grey levels into 4 inverted codes</Description>
                <Array dim="4 1">
                    3
                    2
                    1
                    0
                </Array>
            </LUT1D>
            """#)
        let node = try #require(list.nodes.first)
        #expect(node.id == "lut-23" && node.name == "4 Value Lut")
        #expect(node.inBitDepth == .uint12 && node.outBitDepth == .uint12)
        #expect(node.descriptions.map(\.text) == ["1D LUT - Turn 4 grey levels into 4 inverted codes"])
        guard case .lut1D(let lut) = node.operation else { Issue.record("not a LUT1D"); return }
        #expect(lut.length == 4 && lut.components == 1 && lut.values == [3, 2, 1, 0])
        #expect(lut.interpolation == .linear && !lut.halfDomain && !lut.rawHalfs)
    }

    /// LUT3D, Example 2: the third index varies fastest.
    @Test func example2LUT3D() throws {
        let list = try parse(#"""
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
            """#)
        guard case .lut3D(let lut) = only(list) else { Issue.record("not a LUT3D"); return }
        #expect(lut.gridSize == 2 && lut.interpolation == .trilinear && lut.values.count == 24)
        for r in 0..<2 { for g in 0..<2 { for b in 0..<2 {
            #expect(lut.entry(r: r, g: g, b: b) == SIMD3(Double(r), Double(g), Double(b)))
        } } }
        #expect(list.nodes[0].inBitDepth == .uint12 && list.nodes[0].outBitDepth == .float16)
    }

    /// Matrix, Example 3 (its caption names dim="3 3 3"; the Note allows and ignores a third value) and Example 4.
    @Test func examples3And4Matrix() throws {
        let rows = """
                 1.45143931614567     -0.236510746893740    -0.214928569251925
                -0.0765537733960204    1.17622969983357     -0.0996759264375522
                 0.00831614842569772  -0.00603244979102103   0.997716301365324
            """
        let expected = [1.45143931614567, -0.236510746893740, -0.214928569251925,
                        -0.0765537733960204, 1.17622969983357, -0.0996759264375522,
                        0.00831614842569772, -0.00603244979102103, 0.997716301365324]
        for dim in ["3 3", "3 3 3"] {
            let list = try parse(#"""
                <Matrix id="lut-28" name="AP0 to AP1" inBitDepth="16f" outBitDepth="16f" >
                    <Description>3x3 color space conversion from AP0 to AP1</Description>
                    <Array dim="\#(dim)">
                \#(rows)
                    </Array>
                </Matrix>
                """#)
            guard case .matrix(let m) = only(list) else { Issue.record("not a Matrix"); return }
            #expect(m.coefficients == expected && m.offsets == nil)
        }

        let offset = try parse(#"""
            <Matrix id="lut-25" name="colorspace conversion" inBitDepth="10i" outBitDepth="10i" >
                <Description> 3x4 Matrix , 4th column is offset </Description>
                <Array dim="3 4">
                    1.2     0.0     0.0     0.002
                    0.0     1.03    0.001   -0.005
                    0.004   -0.007  1.004   0.0
                </Array>
            </Matrix>
            """#)
        guard case .matrix(let m) = only(offset) else { Issue.record("not a Matrix"); return }
        #expect(m.coefficients == [1.2, 0, 0, 0, 1.03, 0.001, 0.004, -0.007, 1.004])
        #expect(m.offsets == SIMD3(0.002, -0.005, 0))
        #expect(offset.nodes[0].descriptions.first?.text == " 3x4 Matrix , 4th column is offset ")
    }

    /// Range, Example 5.
    @Test func example5Range() throws {
        let list = try parse(#"""
            <Range inBitDepth="10i" outBitDepth="10i">
                <Description>10-bit full range to SMPTE range</Description>
                <minInValue>0</minInValue>
                <maxInValue>1023</maxInValue>
                <minOutValue>64</minOutValue>
                <maxOutValue>940</maxOutValue>
            </Range>
            """#)
        guard case .range(let r) = only(list) else { Issue.record("not a Range"); return }
        #expect(r.minInValue == 0 && r.maxInValue == 1023 && r.minOutValue == 64 && r.maxOutValue == 940)
        #expect(r.style == .clamp)
    }

    /// Log, Examples 6 and 7.
    @Test func examples6And7Log() throws {
        let log10 = try parse(#"""
            <Log inBitDepth="16f" outBitDepth="16f" style="log10">
                <Description>Base 10 Logarithm</Description>
            </Log>
            """#)
        guard case .log(let basic) = only(log10) else { Issue.record("not a Log"); return }
        #expect(basic.style == .log10 && basic.parameters.isEmpty)

        let dLog = try parse(#"""
            <Log inBitDepth="32f" outBitDepth="32f" style="cameraLinToLog">
                <Description>Linear to DJI D-Log</Description>
                <LogParams base="10" logSideSlope="0.256663" logSideOffset="0.584555"
                    linSideSlope="0.9892" linSideOffset="0.0108" linSideBreak="0.0078"
                    linearSlope="6.025"/>
            </Log>
            """#)
        guard case .log(let camera) = only(dLog), let p = camera.parameters.first else {
            Issue.record("not a Log"); return
        }
        #expect(camera.style == .cameraLinToLog && camera.parameters.count == 1)
        #expect(p.base == 10 && p.logSideSlope == 0.256663 && p.logSideOffset == 0.584555)
        #expect(p.linSideSlope == 0.9892 && p.linSideOffset == 0.0108 && p.linSideBreak == 0.0078)
        #expect(p.linearSlope == 6.025 && p.channel == nil)
    }

    /// Exponent, Examples 8–11.
    @Test func examples8To11Exponent() throws {
        let cases: [(style: String, params: String, expected: (exponent: Double, offset: Double?))] = [
            ("basicFwd", #"exponent="2.2""#, (2.2, nil)),
            ("monCurveFwd", #"exponent="2.4" offset="0.055" "#, (2.4, 0.055)),
            ("monCurveRev", #"exponent="3.0" offset="0.16" "#, (3, 0.16)),
            ("monCurveRev", #"exponent="2.2222222222222222" offset="0.099" "#,
             (2.2222222222222222, 0.099)),
        ]
        for c in cases {
            let list = try parse(#"""
                <Exponent inBitDepth="32f" outBitDepth="32f" style="\#(c.style)">
                    <ExponentParams \#(c.params)/>
                </Exponent>
                """#)
            guard case .exponent(let e) = only(list), let p = e.parameters.first else {
                Issue.record("not an Exponent"); return
            }
            #expect(e.style.rawValue == c.style && e.parameters.count == 1)
            #expect(p.exponent == c.expected.exponent && p.offset == c.expected.offset && p.channel == nil)
        }
    }

    /// ASC_CDL, Example 12.
    @Test func example12ASCCDL() throws {
        let list = try parse(#"""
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
            """#)
        #expect(list.nodes[0].id == "cc01234")
        guard case .ascCDL(let cdl) = only(list) else { Issue.record("not an ASC_CDL"); return }
        #expect(cdl.style == .fwd)
        #expect(cdl.slope == SIMD3(1, 1, 0.9) && cdl.offset == SIMD3(-0.03, -0.02, 0) && cdl.power == SIMD3(1.25, 1, 1))
        #expect(cdl.saturation == 1.7)
    }

    /// Examples, Example 13: ACES2065-1 to ACEScg.
    @Test func example13Document() throws {
        let list = try CLFProcessList(xml: #"""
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
            """#)
        #expect(dump(list) == #"""
            ProcessList id=ACEScsc.ACES_to_ACEScg.a1.0.3 name=ACES2065-1 to ACEScg compCLFversion=3.0 inverseOf=-
            Description "ACES2065-1 to ACEScg"
            InputDescriptor "ACES2065-1"
            OutputDescriptor "ACEScg"
            <Info>
              <ACEStransformID> "ACEScsc.ACES_to_ACEScg.a1.0.3"
              <ACESuserName> "ACES2065-1 to ACEScg"
            node id=- name=- 16f→16f
              Matrix [1.451439316146, -0.236510746894, -0.214928569252, -0.076553773396, 1.176229699834, -0.099675926438, 0.008316148426, -0.006032449791, 0.997716301365] offsets=-
            """#)
    }

    /// Examples, Example 14: ACES2065-1 to ACEScct, a Matrix chained into a camera Log.
    @Test func example14Document() throws {
        let list = try CLFProcessList(xml: #"""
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
            """#)
        #expect(dump(list) == #"""
            ProcessList id=ACEScsc.ACES_to_ACEScct.a1.0.3 name=ACES2065-1 to ACEScct compCLFversion=3.0 inverseOf=-
            Description "ACES2065-1 to ACEScct Log working space"
            InputDescriptor "Academy Color Encoding Specification (ACES2065-1)"
            OutputDescriptor "ACEScct Log working space"
            <Info>
              <ACEStransformID> "ACEScsc.ACES_to_ACEScct.a1.0.3"
              <ACESuserName> "ACES2065-1 to ACEScct"
            node id=- name=- 16f→16f
              Matrix [1.451439316146, -0.236510746894, -0.214928569252, -0.076553773396, 1.176229699834, -0.099675926438, 0.008316148426, -0.006032449791, 0.997716301365] offsets=-
            node id=- name=- 16f→16f
              Log cameraLinToLog
                base=2.0 logSide=0.05707762557,0.5547945205 linSide=1.0,0.0 break=0.0078125 linearSlope=- channel=-
            """#)
    }

    /// Examples, Example 15: CIE XYZ to CIELAB, Matrix → Exponent → Matrix. Description text spans lines.
    @Test func example15Document() throws {
        let list = try CLFProcessList(xml: #"""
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
            """#)
        #expect(dump(list) == #"""
            ProcessList id=5ac02dc7-1e02-4f87-af46-fa5a83d5232d name=- compCLFversion=3.0 inverseOf=-
            Description "CIE-XYZ D65 to CIELAB L*, a*, b* (scaled by 1/100, neutrals at
                    0.0 chroma)"
            InputDescriptor "CIE-XYZ, D65 white (scaled [0,1])"
            OutputDescriptor "CIELAB L*, a*, b* (scaled by 1/100, neutrals at 0.0
                    chroma)"
            node id=- name=- 16f→16f
              Matrix [1.052126639, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.918224951] offsets=-
            node id=- name=- 16f→16f
              Exponent monCurveRev
                exponent=3.0 offset=0.16 channel=-
            node id=- name=- 16f→16f
              Matrix [0.0, 1.0, 0.0, 4.31034483, -4.31034483, 0.0, 0.0, 1.72413793, -1.72413793] offsets=-
            """#)
    }

    // MARK: Frozen fixture: every node type in one chained list

    @Test func frozenChainedFixture() throws {
        let list = try CLFProcessList(xml: #"""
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
            """#)
        #expect(dump(list) == #"""
            ProcessList id=fixture name=All nodes compCLFversion=3.0 inverseOf=fixture-inverse
            Description "First"@en
            Description "Second"
            InputDescriptor -
            OutputDescriptor -
            <Info>
              <AppRelease> "1.2"
              <CalibrationInfo>
                <OperatorName> "Colorist"
              <Custom key=value>
                <Array dim=not checked> "free text"
            node id=r name=- 10i→12i
              Range in=64.0…- out=256.250244…- clamp
            node id=shaper name=- 12i→16i
              LUT1D 3×3 linear halfDomain=false rawHalfs=false [0.0, 0.0, 0.0, 32767.5, 30000.0, 1000.0, 65535.0, 65535.0, 65535.0]
            node id=m name=- 16i→16f desc="Offset matrix"
              Matrix [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0] offsets=(-0.5, 0.0, 0.25)
            node id=cube name=- 16f→32f
              LUT3D 2³ tetrahedral [0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0, 1.0]
            node id=- name=- 32f→32f
              Log logToLin
                base=10.0 logSide=0.5,0.0 linSide=1.0,0.0 break=- linearSlope=- channel=R
                base=10.0 logSide=1.0,0.0 linSide=1.0,0.01 break=- linearSlope=- channel=B
            node id=- name=- 32f→32f
              Exponent basicMirrorRev
                exponent=2.4 offset=- channel=G
            node id=- name=- 32f→8i
              ASC_CDL RevNoClamp slope=(1.0, 1.0, 1.0) offset=(0.0, 0.0, 0.0) power=(1.0, 1.0, 1.0) sat=0.5
            """#)
    }

    // MARK: Attribute variants

    @Test func bitDepths() throws {
        let expected: [String: Double] = ["8i": 255, "10i": 1023, "12i": 4095, "16i": 65535, "16f": 1, "32f": 1]
        for depth in CLFBitDepth.allCases {
            #expect(depth.scaleFactor == expected[depth.rawValue])
            let list = try parse(#"<Exponent inBitDepth="\#(depth.rawValue)" outBitDepth="\#(depth.rawValue)" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#)
            #expect(list.nodes[0].inBitDepth == depth && list.nodes[0].outBitDepth == depth)
        }
        #expect(rejection(body: #"<Exponent inBitDepth="32i" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#)?.kind
                == .invalidAttributeValue(attribute: "inBitDepth", value: "32i"))
    }

    @Test func lut1DHalfDomain() throws {
        let entries = (0..<65_536).map { String($0 % 7) }.joined(separator: "\n")
        let list = try parse(#"<LUT1D inBitDepth="16f" outBitDepth="16f" halfDomain="true"><Array dim="65536 1">\#(entries)</Array></LUT1D>"#)
        guard case .lut1D(let lut) = only(list) else { Issue.record("not a LUT1D"); return }
        #expect(lut.halfDomain && !lut.rawHalfs && lut.length == 65_536 && lut.values.count == 65_536)
        #expect(lut.values[15_360] == Double(15_360 % 7))

        #expect(rejection(body: #"<LUT1D inBitDepth="16f" outBitDepth="16f" halfDomain="true"><Array dim="2 1">0 1</Array></LUT1D>"#)?.kind
                == .invalidDimensions("halfDomain requires 65536 entries"))
        #expect(rejection(body: #"<LUT1D inBitDepth="16f" outBitDepth="16f" halfDomain="false"><Array dim="2 1">0 1</Array></LUT1D>"#)?.kind
                == .invalidAttributeValue(attribute: "halfDomain", value: "false"))
    }

    @Test func lut1DRawHalfs() throws {
        // LUT1D, rawHalfs: 15360 is the bit pattern of 1.0; 48128 (0xBC00) is −1.0; 1 is the smallest subnormal.
        let list = try parse(#"<LUT1D inBitDepth="32f" outBitDepth="16f" rawHalfs="true"><Array dim="4 1">0 15360 48128 1</Array></LUT1D>"#)
        guard case .lut1D(let lut) = only(list) else { Issue.record("not a LUT1D"); return }
        #expect(lut.rawHalfs && lut.values == [0, 1, -1, 0x1p-24])

        func raw(_ value: String) -> CLFError.Kind? {
            rejection(body: #"<LUT1D inBitDepth="32f" outBitDepth="16f" rawHalfs="true"><Array dim="2 1">0 \#(value)</Array></LUT1D>"#)?.kind
        }
        #expect(raw("65536") == .parameterOutOfRange(name: "rawHalfs", value: 65_536))
        #expect(raw("1.5") == .parameterOutOfRange(name: "rawHalfs", value: 1.5))
        #expect(raw("-1") == .parameterOutOfRange(name: "rawHalfs", value: -1))
        #expect(raw("31744") == .nonFiniteNumber("31744"))  // +infinity
        #expect(raw("32256") == .nonFiniteNumber("32256"))  // NaN
        #expect(rejection(body: #"<LUT1D inBitDepth="32f" outBitDepth="16f" rawHalfs="yes"><Array dim="2 1">0 1</Array></LUT1D>"#)?.kind
                == .invalidAttributeValue(attribute: "rawHalfs", value: "yes"))
    }

    @Test func lut1DInterpolationAndShape() throws {
        let list = try parse(#"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="2 3">0 0.5 -1 1 2.5 4</Array></LUT1D>"#)
        guard case .lut1D(let lut) = only(list) else { Issue.record("not a LUT1D"); return }
        #expect(lut.components == 3 && lut.values == [0, 0.5, -1, 1, 2.5, 4] && lut.interpolation == .linear)
        #expect(rejection(body: #"<LUT1D interpolation="cubic" inBitDepth="32f" outBitDepth="32f"><Array dim="2 1">0 1</Array></LUT1D>"#)?.kind
                == .invalidAttributeValue(attribute: "interpolation", value: "cubic"))
        for dim in ["2 2", "2", "2 1 1", "1 1", "0 3"] {
            #expect(rejection(body: #"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="\#(dim)">0 1</Array></LUT1D>"#)?.kind
                    == .invalidDimensions(dim), "dim \(dim)")
        }
        #expect(rejection(body: #"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="65537 1">0</Array></LUT1D>"#)?.kind
                == .limitExceeded(.lut1DLength))
    }

    @Test func lut3DVariants() throws {
        let cube = "0 0 0  0 0 1  0 1 0  0 1 1  1 0 0  1 0 1  1 1 0  1 1 1"
        let plain = try parse(#"<LUT3D inBitDepth="32f" outBitDepth="32f"><Array dim="2 2 2 3">\#(cube)</Array></LUT3D>"#)
        guard case .lut3D(let defaulted) = only(plain) else { Issue.record("not a LUT3D"); return }
        #expect(defaulted.interpolation == .trilinear)
        let tetra = try parse(#"<LUT3D interpolation="tetrahedral" inBitDepth="32f" outBitDepth="32f"><Array dim="2 2 2 3">\#(cube)</Array></LUT3D>"#)
        guard case .lut3D(let tetrahedral) = only(tetra) else { Issue.record("not a LUT3D"); return }
        #expect(tetrahedral.interpolation == .tetrahedral)

        #expect(rejection(body: #"<LUT3D interpolation="linear" inBitDepth="32f" outBitDepth="32f"><Array dim="2 2 2 3">\#(cube)</Array></LUT3D>"#)?.kind
                == .invalidAttributeValue(attribute: "interpolation", value: "linear"))
        for dim in ["2 2 3 3", "2 2 2 1", "2 2 2", "1 1 1 3"] {
            #expect(rejection(body: #"<LUT3D inBitDepth="32f" outBitDepth="32f"><Array dim="\#(dim)">\#(cube)</Array></LUT3D>"#)?.kind
                    == .invalidDimensions(dim), "dim \(dim)")
        }
        #expect(rejection(body: #"<LUT3D inBitDepth="32f" outBitDepth="32f"><Array dim="130 130 130 3">0</Array></LUT3D>"#)?.kind
                == .limitExceeded(.lut3DGridSize))
    }

    /// A 33-point cube streams through many `XMLParser` text chunks; every entry lands at its lattice index.
    @Test func largeCubeKeepsFileOrder() throws {
        let n = 33
        var rows: [String] = []
        rows.reserveCapacity(n * n * n)
        for r in 0..<n { for g in 0..<n { for b in 0..<n { rows.append("\(r).25 -\(g).5 \(b)e-2") } } }
        let list = try parse(#"<LUT3D inBitDepth="32f" outBitDepth="32f"><Array dim="33 33 33 3">\#(rows.joined(separator: "\n"))</Array></LUT3D>"#)
        guard case .lut3D(let lut) = only(list) else { Issue.record("not a LUT3D"); return }
        var mismatches = 0
        for r in 0..<n { for g in 0..<n { for b in 0..<n
        where lut.entry(r: r, g: g, b: b) != SIMD3(Double(r) + 0.25, -(Double(g) + 0.5), Double("\(b)e-2")!) {
            mismatches += 1
        } } }
        #expect(lut.gridSize == n && mismatches == 0)
    }

    @Test func matrixDimensions() {
        for dim in ["4 4", "3 2", "2 3", "3", "3 3 3 3", "3 x"] {
            let kind = rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="\#(dim)">1 0 0 0 1 0 0 0 1</Array></Matrix>"#)?.kind
            #expect(kind == .invalidDimensions(dim) || kind == .invalidAttributeValue(attribute: "dim", value: dim), "dim \(dim)")
        }
    }

    @Test func rangeVariants() throws {
        func range(_ body: String, style: String? = nil) throws -> CLFRange? {
            let attribute = style.map { #" style="\#($0)""# } ?? ""
            guard case .range(let r) = only(try parse(#"<Range inBitDepth="32f" outBitDepth="32f"\#(attribute)>\#(body)</Range>"#)) else { return nil }
            return r
        }
        let all = "<minInValue>-1</minInValue><maxInValue>2</maxInValue><minOutValue>0</minOutValue><maxOutValue>1</maxOutValue>"
        #expect(try range(all)?.style == .clamp)
        #expect(try range(all, style: "Clamp")?.style == .clamp)
        #expect(try range(all, style: "noClamp")?.style == .noClamp)
        let low = try range("<minInValue>0.1</minInValue><minOutValue>0.1</minOutValue>")
        #expect(low?.minInValue == 0.1 && low?.minOutValue == 0.1 && low?.maxInValue == nil && low?.maxOutValue == nil)
        let high = try range("<maxOutValue>0.9</maxOutValue><maxInValue>0.9</maxInValue>", style: "Clamp")
        #expect(high?.maxInValue == 0.9 && high?.maxOutValue == 0.9 && high?.minInValue == nil)
        // maxOutValue may equal minOutValue.
        #expect(try range("<minInValue>0</minInValue><maxInValue>1</maxInValue><minOutValue>0.5</minOutValue><maxOutValue>0.5</maxOutValue>") != nil)

        func reject(_ body: String, style: String? = nil) -> CLFError.Kind? {
            let attribute = style.map { #" style="\#($0)""# } ?? ""
            return rejection(body: #"<Range inBitDepth="32f" outBitDepth="32f"\#(attribute)>\#(body)</Range>"#)?.kind
        }
        #expect(reject(all, style: "clamp") == .invalidAttributeValue(attribute: "style", value: "clamp"))
        #expect(reject("<minInValue>0</minInValue>") == .inconsistentParameters("minInValue and minOutValue must appear together"))
        #expect(reject("<maxOutValue>0</maxOutValue>") == .inconsistentParameters("maxInValue and maxOutValue must appear together"))
        #expect(reject("") == .missingElement("minInValue"))
        #expect(reject("<minInValue>1</minInValue><maxInValue>1</maxInValue><minOutValue>0</minOutValue><maxOutValue>1</maxOutValue>")
                == .inconsistentParameters("maxInValue must be greater than minInValue"))
        #expect(reject("<minInValue>0</minInValue><maxInValue>1</maxInValue><minOutValue>1</minOutValue><maxOutValue>0</maxOutValue>")
                == .inconsistentParameters("maxOutValue must not be less than minOutValue"))
        #expect(reject("<minInValue>0</minInValue><minOutValue>0</minOutValue>", style: "noClamp")
                == .inconsistentParameters("noClamp requires all four values"))
        #expect(reject("<minInValue>0</minInValue><minInValue>0</minInValue><minOutValue>0</minOutValue>") == .duplicateElement("minInValue"))
        #expect(reject("<minInValue>0 1</minInValue><minOutValue>0</minOutValue>") == .tooManyValues(expected: 1))
        #expect(reject("<minInValue></minInValue><minOutValue>0</minOutValue>") == .tooFewValues(expected: 1, found: 0))
        #expect(reject("<minIn>0</minIn>") == .unknownElement("minIn"))
    }

    @Test func logStyles() throws {
        for style in CLFLog.Style.allCases {
            let params = style.usesParameters ? #"<LogParams linSideBreak="0.01"/>"# : ""
            let list = try parse(#"<Log inBitDepth="32f" outBitDepth="32f" style="\#(style.rawValue)">\#(params)</Log>"#)
            guard case .log(let log) = only(list) else { Issue.record("not a Log"); return }
            #expect(log.style == style && log.parameters.count == (style.usesParameters ? 1 : 0))
            if let p = log.parameters.first {
                // LogParams defaults: base 2, slopes 1, offsets 0.
                #expect(p.base == 2 && p.logSideSlope == 1 && p.logSideOffset == 0 && p.linSideSlope == 1 && p.linSideOffset == 0)
                #expect(p.linSideBreak == 0.01 && p.linearSlope == nil)
            }
        }
        let perChannel = try parse(#"""
            <Log inBitDepth="32f" outBitDepth="32f" style="cameraLogToLin">
                <LogParams channel="G" base="10" linSideBreak="0.1" linearSlope="5"/>
                <LogParams channel="R" base="10" linSideBreak="0.2"/>
                <LogParams channel="B" base="10" linSideBreak="0.3"/>
            </Log>
            """#)
        guard case .log(let log) = only(perChannel) else { Issue.record("not a Log"); return }
        #expect(log.parameters.map(\.channel) == [.green, .red, .blue])
        #expect(log.parameters.map(\.linSideBreak) == [0.1, 0.2, 0.3] && log.parameters[0].linearSlope == 5)
    }

    @Test func logRejections() {
        func reject(_ style: String, _ params: String) -> CLFError.Kind? {
            rejection(body: #"<Log inBitDepth="32f" outBitDepth="32f" style="\#(style)">\#(params)</Log>"#)?.kind
        }
        #expect(reject("ln", "") == .invalidAttributeValue(attribute: "style", value: "ln"))
        #expect(rejection(body: #"<Log inBitDepth="32f" outBitDepth="32f"/>"#)?.kind == .missingAttribute("style"))
        #expect(reject("linToLog", "") == .missingElement("LogParams"))
        #expect(reject("cameraLinToLog", "<LogParams/>") == .missingAttribute("linSideBreak"))
        #expect(reject("linToLog", #"<LogParams base="1"/>"#) == .parameterOutOfRange(name: "base", value: 1))
        #expect(reject("linToLog", #"<LogParams base="-2"/>"#) == .parameterOutOfRange(name: "base", value: -2))
        #expect(reject("logToLin", #"<LogParams logSideSlope="0"/>"#) == .parameterOutOfRange(name: "logSideSlope", value: 0))
        #expect(reject("logToLin", #"<LogParams linSideSlope="0"/>"#) == .parameterOutOfRange(name: "linSideSlope", value: 0))
        #expect(reject("cameraLinToLog", #"<LogParams linSideBreak="-1"/>"#)
                == .inconsistentParameters("linSideSlope × linSideBreak + linSideOffset must be positive"))
        #expect(reject("cameraLogToLin", #"<LogParams linSideBreak="0.1" linearSlope="0"/>"#)
                == .parameterOutOfRange(name: "linearSlope", value: 0))
        #expect(reject("linToLog", #"<LogParams gain="1"/>"#) == .unknownAttribute("gain"))
        #expect(reject("linToLog", #"<LogParams channel="A"/>"#) == .invalidAttributeValue(attribute: "channel", value: "A"))
        #expect(reject("linToLog", #"<LogParams channel="R"/><LogParams channel="R"/>"#) == .duplicateChannel("R"))
        #expect(reject("linToLog", #"<LogParams channel="R"/><LogParams/>"#) == .missingAttribute("channel"))
        #expect(reject("linToLog", #"<LogParams channel="R" base="10"/><LogParams channel="G"/>"#)
                == .inconsistentParameters("every LogParams must use the same base"))
        #expect(reject("linToLog", #"<LogParams base="ten"/>"#) == .invalidNumber("ten"))
        #expect(reject("linToLog", #"<LogParams><Description/></LogParams>"#) == .unknownElement("Description"))
        #expect(reject("linToLog", #"<ExponentParams exponent="1"/>"#) == .unknownElement("ExponentParams"))
    }

    @Test func exponentStyles() throws {
        for style in CLFExponent.Style.allCases {
            let params = style.isMonCurve ? #"exponent="2.4" offset="0.055""# : #"exponent="2.2""#
            let list = try parse(#"<Exponent inBitDepth="32f" outBitDepth="32f" style="\#(style.rawValue)"><ExponentParams \#(params)/></Exponent>"#)
            guard case .exponent(let e) = only(list) else { Issue.record("not an Exponent"); return }
            #expect(e.style == style && e.parameters.first?.offset == (style.isMonCurve ? 0.055 : nil))
        }
        // The monCurve ranges [1, 10] and [0, 0.9] are inclusive.
        let bounds = try parse(#"""
            <Exponent inBitDepth="32f" outBitDepth="32f" style="monCurveMirrorFwd">
                <ExponentParams channel="R" exponent="1" offset="0"/>
                <ExponentParams channel="B" exponent="10" offset="0.9"/>
            </Exponent>
            """#)
        guard case .exponent(let e) = only(bounds) else { Issue.record("not an Exponent"); return }
        #expect(e.parameters.map(\.exponent) == [1, 10] && e.parameters.map(\.offset) == [0, 0.9])
        #expect(e.parameters.map(\.channel) == [.red, .blue])
    }

    @Test func exponentRejections() {
        func reject(_ style: String, _ params: String) -> CLFError.Kind? {
            rejection(body: #"<Exponent inBitDepth="32f" outBitDepth="32f" style="\#(style)">\#(params)</Exponent>"#)?.kind
        }
        #expect(reject("gamma", #"<ExponentParams exponent="2"/>"#) == .invalidAttributeValue(attribute: "style", value: "gamma"))
        #expect(reject("basicFwd", "") == .missingElement("ExponentParams"))
        #expect(reject("basicFwd", "<ExponentParams/>") == .missingAttribute("exponent"))
        #expect(reject("monCurveFwd", #"<ExponentParams exponent="2.4"/>"#) == .missingAttribute("offset"))
        #expect(reject("basicFwd", #"<ExponentParams exponent="2.4" offset="0.1"/>"#)
                == .inconsistentParameters("offset is not allowed with a basic style"))
        #expect(reject("monCurveRev", #"<ExponentParams exponent="0.5" offset="0.1"/>"#) == .parameterOutOfRange(name: "exponent", value: 0.5))
        #expect(reject("monCurveRev", #"<ExponentParams exponent="10.5" offset="0.1"/>"#) == .parameterOutOfRange(name: "exponent", value: 10.5))
        #expect(reject("monCurveRev", #"<ExponentParams exponent="2" offset="0.95"/>"#) == .parameterOutOfRange(name: "offset", value: 0.95))
        #expect(reject("monCurveRev", #"<ExponentParams exponent="2" offset="-0.1"/>"#) == .parameterOutOfRange(name: "offset", value: -0.1))
        #expect(reject("basicPassThruRev", #"<ExponentParams exponent="0"/>"#) == .parameterOutOfRange(name: "exponent", value: 0))
        #expect(reject("basicFwd", #"<ExponentParams exponent="2" channel="G"/><ExponentParams exponent="2" channel="G"/>"#)
                == .duplicateChannel("G"))
        #expect(reject("basicFwd", #"<ExponentParams exponent="1"/><ExponentParams exponent="1"/>"#) == .missingAttribute("channel"))
    }

    @Test func ascCDLStyles() throws {
        for style in CLFASCCDL.Style.allCases {
            let list = try parse(#"<ASC_CDL inBitDepth="32f" outBitDepth="32f" style="\#(style.rawValue)"/>"#)
            guard case .ascCDL(let cdl) = only(list) else { Issue.record("not an ASC_CDL"); return }
            // ASC_CDL, Note: missing SOPNode and SatNode default to the nominal values.
            #expect(cdl.style == style && cdl.slope == SIMD3(repeating: 1) && cdl.offset == .zero)
            #expect(cdl.power == SIMD3(repeating: 1) && cdl.saturation == 1)
        }
        let defaulted = try parse(#"<ASC_CDL inBitDepth="10i" outBitDepth="10i"><SOPNode><Power>1 2 3</Power><Offset>0 0 0</Offset><Slope>0 1 2</Slope></SOPNode></ASC_CDL>"#)
        guard case .ascCDL(let cdl) = only(defaulted) else { Issue.record("not an ASC_CDL"); return }
        #expect(cdl.style == .fwd && cdl.slope == SIMD3(0, 1, 2) && cdl.power == SIMD3(1, 2, 3) && cdl.saturation == 1)
    }

    @Test func ascCDLRejections() {
        func reject(_ body: String, style: String = "Fwd") -> CLFError.Kind? {
            rejection(body: #"<ASC_CDL inBitDepth="32f" outBitDepth="32f" style="\#(style)">\#(body)</ASC_CDL>"#)?.kind
        }
        let sop = "<Slope>1 1 1</Slope><Offset>0 0 0</Offset><Power>1 1 1</Power>"
        #expect(reject("", style: "Forward") == .invalidAttributeValue(attribute: "style", value: "Forward"))
        #expect(reject("<SOPNode><Slope>1 1 1</Slope><Offset>0 0 0</Offset></SOPNode>") == .missingElement("Power"))
        #expect(reject("<SOPNode><Slope>-0.1 1 1</Slope><Offset>0 0 0</Offset><Power>1 1 1</Power></SOPNode>")
                == .parameterOutOfRange(name: "Slope", value: -0.1))
        #expect(reject("<SOPNode><Slope>1 1 1</Slope><Offset>0 0 0</Offset><Power>1 0 1</Power></SOPNode>")
                == .parameterOutOfRange(name: "Power", value: 0))
        #expect(reject("<SOPNode><Slope>1 1</Slope><Offset>0 0 0</Offset><Power>1 1 1</Power></SOPNode>")
                == .tooFewValues(expected: 3, found: 2))
        #expect(reject("<SOPNode><Slope>1 1 1 1</Slope><Offset>0 0 0</Offset><Power>1 1 1</Power></SOPNode>")
                == .tooManyValues(expected: 3))
        #expect(reject("<SOPNode>\(sop)<Slope>1 1 1</Slope></SOPNode>") == .duplicateElement("Slope"))
        #expect(reject("<SOPNode><Description>x</Description>\(sop)</SOPNode>") == .unknownElement("Description"))
        #expect(reject("<SOPNode>\(sop)</SOPNode><SOPNode>\(sop)</SOPNode>") == .duplicateElement("SOPNode"))
        #expect(reject("<SatNode/>") == .missingElement("Saturation"))
        #expect(reject("<SatNode><Saturation>-1</Saturation></SatNode>") == .parameterOutOfRange(name: "Saturation", value: -1))
        #expect(reject("<SatNode><Saturation>1 1</Saturation></SatNode>") == .tooManyValues(expected: 1))
        #expect(reject("<SatNode><Saturation>1</Saturation><Saturation>1</Saturation></SatNode>") == .duplicateElement("Saturation"))
        #expect(reject("<Sat><Saturation>1</Saturation></Sat>") == .unknownElement("Sat"))
        #expect(reject(#"<SOPNode id="x">\#(sop)</SOPNode>"#) == .unknownAttribute("id"))
    }

    // MARK: Process lists

    @Test func processListAttributesAndVersions() throws {
        let node = #"<Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#
        for version in ["3.0", "3", "2.0", "1.0", "3.0.0"] {
            #expect(try CLFProcessList(xml: document(node, attributes: #"id="v" compCLFversion="\#(version)""#)).compCLFVersion == version)
        }
        for version in ["3.1", "4.0", "3.0.1", "10"] {
            #expect(rejection(document(node, attributes: #"id="v" compCLFversion="\#(version)""#))?.kind == .unsupportedVersion(version))
        }
        for version in ["", "3.x", "v3", "3..0", "1.2.3.4"] {
            #expect(rejection(document(node, attributes: #"id="v" compCLFversion="\#(version)""#))?.kind
                    == .invalidAttributeValue(attribute: "compCLFversion", value: version))
        }
        #expect(rejection(document(node, attributes: #"compCLFversion="3.0""#))?.kind == .missingAttribute("id"))
        #expect(rejection(document(node, attributes: #"id="x""#))?.kind == .missingAttribute("compCLFversion"))
        #expect(rejection(document(node, attributes: #"id="x" compCLFversion="3.0" version="3""#))?.kind == .unknownAttribute("version"))
        #expect(rejection(document(""))?.kind == .missingElement("ProcessNode"))
        #expect(rejection(document("<InputDescriptor>a</InputDescriptor><InputDescriptor>b</InputDescriptor>\(node)"))?.kind
                == .duplicateElement("InputDescriptor"))
        #expect(rejection(document("<Info/><Info/>\(node)"))?.kind == .duplicateElement("Info"))
        #expect(rejection(document(#"<Description lang="en">x</Description>\#(node)"#))?.kind == .unknownAttribute("lang"))
        #expect(rejection("\(header)<LUT id=\"x\" compCLFversion=\"3.0\"/>")?.kind == .unexpectedRoot("LUT"))
    }

    @Test func bitDepthChain() throws {
        // ProcessNode substitutes, General: each inBitDepth matches the previous node's outBitDepth.
        let chain = try parse(#"""
            <Range inBitDepth="8i" outBitDepth="10i"><minInValue>0</minInValue><minOutValue>0</minOutValue></Range>
            <Range inBitDepth="10i" outBitDepth="16f"><maxInValue>1023</maxInValue><maxOutValue>1</maxOutValue></Range>
            <Range inBitDepth="16f" outBitDepth="32f"><maxInValue>1</maxInValue><maxOutValue>1</maxOutValue></Range>
            """#)
        #expect(chain.nodes.map(\.inBitDepth) == [.uint8, .uint10, .float16])
        #expect(chain.nodes.map(\.outBitDepth) == [.uint10, .float16, .float32])

        let error = rejection(body: #"""
            <Range inBitDepth="8i" outBitDepth="10i"><minInValue>0</minInValue><minOutValue>0</minOutValue></Range>
            <Range inBitDepth="12i" outBitDepth="12i"><minInValue>0</minInValue><minOutValue>0</minOutValue></Range>
            """#)
        #expect(error?.kind == .bitDepthMismatch(expected: .uint10, found: .uint12))
        #expect(error?.element == "Range" && error?.line == 4)
        #expect(rejection(body: #"<Range outBitDepth="10i"><minInValue>0</minInValue><minOutValue>0</minOutValue></Range>"#)?.kind
                == .missingAttribute("inBitDepth"))
    }

    @Test func nodeIdentifiersAreUnique() {
        let node = #"<Exponent id="same" inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#
        #expect(rejection(body: node + node)?.kind == .duplicateIdentifier("same"))
    }

    // MARK: Malformed input

    @Test func arrayValueCounts() {
        func matrix(_ values: String) -> CLFError? {
            rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">\#(values)</Array></Matrix>"#)
        }
        #expect(matrix("1 0 0 0 1 0 0 0")?.kind == .tooFewValues(expected: 9, found: 8))
        #expect(matrix("1 0 0 0 1 0 0 0 1 0")?.kind == .tooManyValues(expected: 9))
        #expect(rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f"><Array>1</Array></Matrix>"#)?.kind == .missingAttribute("dim"))
        #expect(rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f"/>"#)?.kind == .missingElement("Array"))
        #expect(rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix>"#)?.kind
                == .duplicateElement("Array"))
        #expect(rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3" rows="3">1 0 0 0 1 0 0 0 1</Array></Matrix>"#)?.kind
                == .unknownAttribute("rows"))
        #expect(rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f"><Array dim="3 3">1 0 0 <b/>0 1 0 0 0 1</Array></Matrix>"#)?.kind
                == .unknownElement("b"))
    }

    @Test func badNumbers() {
        for token in ["nan", "NaN", "inf", "-infinity", "0x10", "1.2.3", "1e", "e5", ".", "+", "1,0", "--1", "1f"] {
            let error = rejection(body: #"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="2 1">0 \#(token)</Array></LUT1D>"#)
            #expect(error?.kind == .invalidNumber(token), "token \(token)")
        }
        for token in ["1e999", "-1e400"] {
            let error = rejection(body: #"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="2 1">0 \#(token)</Array></LUT1D>"#)
            #expect(error?.kind == .nonFiniteNumber(token), "token \(token)")
        }
        let long = String(repeating: "1", count: 65)
        #expect(rejection(body: #"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="2 1">0 \#(long)</Array></LUT1D>"#)?.kind
                == .limitExceeded(.numberBytes))
        #expect(rejection(body: #"<Range inBitDepth="32f" outBitDepth="32f"><minInValue>0x1</minInValue><minOutValue>0</minOutValue></Range>"#)?.kind
                == .invalidNumber("0x1"))
        #expect(rejection(body: #"<Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="inf"/></Exponent>"#)?.kind
                == .invalidNumber("inf"))
        // Accepted spellings: signs, bare fractions, exponents; CDATA counts as text.
        #expect(throws: Never.self) {
            try parse(#"<LUT1D inBitDepth="32f" outBitDepth="32f"><Array dim="4 1">-0 +.5 5. <![CDATA[1E-3]]></Array></LUT1D>"#)
        }
    }

    @Test func unknownElementsAndAttributes() {
        #expect(rejection(body: #"<IndexMap dim="2">0@0 1@1</IndexMap>"#)?.kind == .unknownElement("IndexMap"))
        #expect(rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f" bypass="true"><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix>"#)?.kind
                == .unknownAttribute("bypass"))
        #expect(rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f"><Note/><Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix>"#)?.kind
                == .unknownElement("Note"))
        #expect(rejection(body: #"<Matrix inBitDepth="32f" outBitDepth="32f">junk<Array dim="3 3">1 0 0 0 1 0 0 0 1</Array></Matrix>"#)?.kind
                == .unexpectedText)
        #expect(rejection(body: #"<Array dim="3 3">1 0 0 0 1 0 0 0 1</Array>"#)?.kind == .unknownElement("Array"))
        #expect(rejection(body: #"stray text <Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#)?.kind
                == .unexpectedText)
        #expect(rejection(body: #"<Description>a <b>bold</b></Description>"#)?.kind == .unknownElement("b"))
    }

    @Test func errorsCarryElementAndLine() throws {
        let error = try #require(rejection(body: #"""
            <Matrix inBitDepth="32f" outBitDepth="32f">
                <Array dim="3 3">
                    1 0 0
                    0 1 0
                    0 0 nope
                </Array>
            </Matrix>
            """#))
        #expect(error.kind == .invalidNumber("nope") && error.element == "Array")
        #expect(error.line != nil)
        #expect(error.localizedDescription.contains("Array"))
    }

    @Test func documentStructure() {
        let node = #"<Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#
        let body = #"<ProcessList id="x" compCLFversion="3.0">\#(node)</ProcessList>"#
        #expect(rejection(body)?.kind == .missingXMLDeclaration)
        #expect(rejection(#"<?xml version="1.0"?>"# + body)?.kind == .missingXMLDeclaration)
        #expect(rejection(#"<?xml version="1.0" encoding="UTF-16"?>"# + body)?.kind == .unsupportedEncoding("UTF-16"))
        #expect(throws: Never.self) { try CLFProcessList(xml: "\u{FEFF}" + #"<?xml version="1.0" encoding="utf-8"?>"# + body) }
        if case .malformedXML = rejection(header + #"<ProcessList id="x" compCLFversion="3.0">\#(node)"#)?.kind {} else {
            Issue.record("an unclosed root is malformed XML")
        }
        if case .malformedXML = rejection(header + body + "<ProcessList/>")?.kind {} else {
            Issue.record("a second root is malformed XML")
        }
    }

    @Test func entitiesAreNeverProcessed() {
        let node = #"<Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#
        let external = header + #"""
            <!DOCTYPE ProcessList [ <!ENTITY secret SYSTEM "file:///etc/passwd"> ]>
            <ProcessList id="x" compCLFversion="3.0"><Description>&secret;</Description>\#(node)</ProcessList>
            """#
        #expect(rejection(external)?.kind == .documentTypeDeclaration)
        let bomb = header + #"""
            <!DOCTYPE ProcessList [
              <!ENTITY a "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa">
              <!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">
              <!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">
            ]>
            <ProcessList id="x" compCLFversion="3.0"><Description>&c;</Description>\#(node)</ProcessList>
            """#
        #expect(rejection(bomb)?.kind == .documentTypeDeclaration)
        let external2 = header + #"<!DOCTYPE ProcessList SYSTEM "http://example.invalid/clf.dtd">"# + "<ProcessList id=\"x\" compCLFversion=\"3.0\">\(node)</ProcessList>"
        #expect(rejection(external2)?.kind == .documentTypeDeclaration)
        // An undeclared entity reference is malformed XML, never resolved.
        if case .malformedXML = rejection(document("<Description>&undeclared;</Description>\(node)"))?.kind {} else {
            Issue.record("an undeclared entity is malformed XML")
        }
        // The predefined entities and character references are ordinary XML text.
        #expect(try! CLFProcessList(xml: document("<Description>a &amp; b &#x41;</Description>\(node)")).descriptions.first?.text == "a & b A")
    }

    @Test func deeplyNestedDocument() {
        let node = #"<Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#
        let depth = CLFLimits.elementDepth
        let nested = String(repeating: "<m>", count: depth) + String(repeating: "</m>", count: depth)
        #expect(rejection(document("<Info>\(nested)</Info>\(node)"))?.kind == .limitExceeded(.elementDepth))
        let fits = String(repeating: "<m>", count: depth - 2) + String(repeating: "</m>", count: depth - 2)
        #expect(throws: Never.self) { try CLFProcessList(xml: document("<Info>\(fits)</Info>\(node)")) }
    }

    @Test func oversizedDocuments() throws {
        // The file size is checked before anything is read; the sparse file occupies no disk blocks.
        let url = FileManager.default.temporaryDirectory.appending(path: "CLFTests-\(UUID().uuidString).clf")
        #expect(FileManager.default.createFile(atPath: url.path, contents: Data(header.utf8)))
        defer { try? FileManager.default.removeItem(at: url) }
        let handle = try FileHandle(forWritingTo: url)
        try handle.truncate(atOffset: UInt64(CLFLimits.documentBytes) + 1)
        try handle.close()
        do {
            _ = try CLFProcessList(contentsOf: url)
            Issue.record("an oversized file was read")
        } catch {
            #expect(error.kind == .limitExceeded(.documentBytes))
        }

        let missing = FileManager.default.temporaryDirectory.appending(path: "CLFTests-missing-\(UUID().uuidString).clf")
        do {
            _ = try CLFProcessList(contentsOf: missing)
            Issue.record("a missing file was read")
        } catch {
            #expect(error.kind == .unreadableFile)
        }

        let text = String(repeating: "x", count: CLFLimits.textBytes + 1)
        let node = #"<Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="1"/></Exponent>"#
        #expect(rejection(document("<Description>\(text)</Description>\(node)"))?.kind == .limitExceeded(.textBytes))

        let tooMany = String(repeating: node, count: CLFLimits.processNodes + 1)
        #expect(rejection(document(tooMany))?.kind == .limitExceeded(.processNodes))
    }

    @Test func fileRoundTrip() throws {
        let url = FileManager.default.temporaryDirectory.appending(path: "CLFTests-\(UUID().uuidString).clf")
        let xml = document(#"<Exponent inBitDepth="32f" outBitDepth="32f" style="basicFwd"><ExponentParams exponent="2.2"/></Exponent>"#)
        try Data(xml.utf8).write(to: url)
        defer { try? FileManager.default.removeItem(at: url) }
        #expect(try CLFProcessList(contentsOf: url) == CLFProcessList(xml: xml))
    }
}
