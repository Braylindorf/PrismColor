import Foundation

// Academy Common LUT Format (CLF) v3.0 writer. Section names refer to "Common LUT Format (CLF) - A Common File
// Format for Look-Up Tables", v3.0, docs.acescentral.com/clf/specification, as in CLF.swift.

// MARK: - Writing

extension CLFProcessList {
    /// The model as a CLF document that `init(data:)` reads back to an equal model.
    ///
    /// The document starts with the declaration XML Structure, XML Version and Encoding requires, uses LF line
    /// endings (XML Structure, Newline Control Characters) and writes, in order, the `ProcessList` attributes
    /// (XML Elements, ProcessList), its `Description` elements, `InputDescriptor`, `OutputDescriptor`, `Info`
    /// and the process nodes. No namespace is declared, as in the specification's examples.
    ///
    /// Every `Double` is written in Swift's shortest round-trip decimal, which the reader's number grammar
    /// accepts and parses back to the same bits; `rawHalfs` values are written as the bit patterns of the half
    /// floats they hold. Text escapes `&`, `<` and `>`, and attributes also escape `"`, tab, LF and CR, so
    /// attribute-value and line-end normalization leave every character as it is. `Info` and its children are
    /// written without added white space, because the model keeps their text exactly.
    ///
    /// Throws `CLFError` when the model cannot be written: text holding a character XML 1.0 excludes, a
    /// metadata name that is not an XML name, a non-finite number, a `rawHalfs` value that is not a finite half
    /// float, array counts that disagree with the node's dimensions, or text or output exceeding `CLFLimits`.
    public func encodedXML() throws(CLFError) -> String {
        var writer = CLFXMLWriter()
        writer.output += "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
        var attributes: [(String, String)] = [("id", id)]
        if let name { attributes.append(("name", name)) }
        attributes.append(("compCLFversion", compCLFVersion))
        if let inverseOf { attributes.append(("inverseOf", inverseOf)) }
        try writer.open("ProcessList", attributes, depth: 0)
        writer.output += "\n"
        for description in descriptions { try writer.text("Description", description, depth: 1) }
        if let inputDescriptor { try writer.text("InputDescriptor", inputDescriptor, depth: 1) }
        if let outputDescriptor { try writer.text("OutputDescriptor", outputDescriptor, depth: 1) }
        if let info {
            try writer.metadata(info, depth: 1)
            writer.output += "\n"
        }
        for node in nodes { try writer.node(node) }
        writer.output += "</ProcessList>\n"
        guard writer.output.utf8.count <= CLFLimits.documentBytes else {
            throw CLFError(.limitExceeded(.documentBytes))
        }
        return writer.output
    }

    /// `encodedXML()` as UTF-8.
    public func encodedData() throws(CLFError) -> Data {
        Data(try encodedXML().utf8)
    }
}

private struct CLFXMLWriter {
    var output = ""
    private var remainingElements = CLFLimits.elementCount
    // The parser includes the opening LF, each child's indentation and LF, and the closing indentation
    // in its parent's text. Only ProcessList and process nodes can have unbounded descriptive children.
    private static let indentWidth = 4
    private var listText = CLFLimits.textBytes - 1
    private var nodeText = 0

    mutating func indent(_ depth: Int) {
        output += String(repeating: " ", count: Self.indentWidth * depth)
    }

    mutating func open(_ name: String, _ attributes: [(String, String)], depth: Int, empty: Bool = false)
        throws(CLFError) {
        guard remainingElements > 0 else { throw CLFError(.limitExceeded(.elementCount), element: name) }
        remainingElements -= 1
        if depth == 1 {
            listText -= Self.indentWidth + 1
            nodeText = CLFLimits.textBytes - 1 - Self.indentWidth
        } else if depth == 2 {
            nodeText -= 2 * Self.indentWidth + 1
        }
        guard listText >= 0 else { throw CLFError(.limitExceeded(.textBytes), element: "ProcessList") }
        guard nodeText >= 0 else { throw CLFError(.limitExceeded(.textBytes), element: name) }
        guard output.utf8.count <= CLFLimits.documentBytes else { throw CLFError(.limitExceeded(.documentBytes)) }
        indent(depth)
        output += "<" + name
        for (key, value) in attributes {
            output += " " + key + "=\""
            try Self.escape(value, attribute: true, element: name, into: &output)
            output += "\""
        }
        output += empty ? "/>" : ">"
    }

    mutating func close(_ name: String, depth: Int) {
        indent(depth)
        output += "</" + name + ">\n"
    }

    /// A descriptive element: its text exactly, with its `xml:lang` (XML Structure, Language).
    mutating func text(_ name: String, _ text: CLFText, depth: Int) throws(CLFError) {
        try open(name, text.language.map { [("xml:lang", $0)] } ?? [], depth: depth)
        try Self.escape(text.text, attribute: false, element: name, into: &output)
        output += "</" + name + ">\n"
    }

    /// A free-form element below `Info`: attributes in key order, its text, then its children, with nothing
    /// added between them, so the reader's concatenated text and child list come back unchanged.
    mutating func metadata(_ element: CLFMetadata, depth: Int = 0) throws(CLFError) {
        guard Self.isName(element.name) else {
            throw CLFError(.malformedXML("\"\(element.name)\" is not an XML element name"), element: element.name)
        }
        for key in element.attributes.keys where !Self.isName(key) {
            throw CLFError(.malformedXML("\"\(key)\" is not an XML attribute name"), element: element.name)
        }
        let attributes = element.attributes.keys.sorted().map { ($0, element.attributes[$0] ?? "") }
        try open(element.name, attributes, depth: depth)
        try Self.escape(element.text, attribute: false, element: element.name, into: &output)
        for child in element.children { try metadata(child) }
        output += "</" + element.name + ">"
    }

    // MARK: Nodes

    /// XML Elements, ProcessNode: `id`, `name`, `inBitDepth` and `outBitDepth`, then the substitute's own
    /// attributes; `Description` elements come first among the children.
    mutating func node(_ node: CLFNode) throws(CLFError) {
        var attributes: [(String, String)] = []
        if let id = node.id { attributes.append(("id", id)) }
        if let name = node.name { attributes.append(("name", name)) }
        attributes += [("inBitDepth", node.inBitDepth.rawValue), ("outBitDepth", node.outBitDepth.rawValue)]
        let element: String
        switch node.operation {
        case .matrix: element = "Matrix"
        case .range(let range):
            element = "Range"
            // Range, style: absent means Clamp.
            if range.style == .noClamp { attributes.append(("style", "noClamp")) }
        case .lut1D(let lut):
            element = "LUT1D"
            // LUT1D, halfDomain and rawHalfs: "its value must equal 'true'". Linear is the only and default method.
            if lut.halfDomain { attributes.append(("halfDomain", "true")) }
            if lut.rawHalfs { attributes.append(("rawHalfs", "true")) }
        case .lut3D(let lut):
            element = "LUT3D"
            attributes.append(("interpolation", lut.interpolation == .trilinear ? "trilinear" : "tetrahedral"))
        case .log(let log):
            element = "Log"
            attributes.append(("style", log.style.rawValue))
        case .exponent(let exponent):
            element = "Exponent"
            attributes.append(("style", exponent.style.rawValue))
        case .ascCDL(let cdl):
            element = "ASC_CDL"
            attributes.append(("style", cdl.style.rawValue))
        }
        try open(element, attributes, depth: 1)
        output += "\n"
        for description in node.descriptions { try text("Description", description, depth: 2) }

        switch node.operation {
        case .matrix(let matrix):
            // Matrix: dim "3 3", or "3 4" with the offsets in the fourth column.
            guard matrix.coefficients.count == 9 else { throw Self.dimensions("Matrix", "9 coefficients") }
            let a = matrix.coefficients
            if let k = matrix.offsets {
                try array(dim: "3 4", [a[0], a[1], a[2], k.x, a[3], a[4], a[5], k.y, a[6], a[7], a[8], k.z],
                          perLine: 4)
            } else {
                try array(dim: "3 3", a, perLine: 3)
            }
        case .range(let range):
            for (name, value) in [("minInValue", range.minInValue), ("maxInValue", range.maxInValue),
                                  ("minOutValue", range.minOutValue), ("maxOutValue", range.maxOutValue)] {
                guard let value else { continue }
                let text = try Self.number(value, element: name)
                try open(name, [], depth: 2)
                output += "\(text)</\(name)>\n"
            }
        case .lut1D(let lut):
            guard lut.components == 1 || lut.components == 3, lut.length >= 2,
                  lut.values.count == lut.length * lut.components else {
                throw Self.dimensions("LUT1D", "length × components values")
            }
            if lut.rawHalfs {
                // LUT1D, rawHalfs: "unsigned 16-bit integers ... interpreted as the equivalent bit pattern".
                let patterns = try lut.values.map { value throws(CLFError) -> String in
                    let half = Float16(value)
                    guard half.isFinite, Double(half) == value else {
                        throw CLFError(.parameterOutOfRange(name: "rawHalfs", value: value), element: "Array")
                    }
                    return String(half.bitPattern)
                }
                try array(dim: "\(lut.length) \(lut.components)", tokens: patterns, perLine: lut.components)
            } else {
                try array(dim: "\(lut.length) \(lut.components)", lut.values, perLine: lut.components)
            }
        case .lut3D(let lut):
            // LUT3D, Array: "the third component index changing fastest", the model's order.
            let n = lut.gridSize
            guard n >= 2, lut.values.count == 3 * n * n * n else { throw Self.dimensions("LUT3D", "3 × N³ values") }
            try array(dim: "\(n) \(n) \(n) 3", lut.values, perLine: 3)
        case .log(let log):
            for p in log.parameters {
                var attributes: [(String, String)] = [
                    ("base", try Self.number(p.base, element: "LogParams")),
                    ("logSideSlope", try Self.number(p.logSideSlope, element: "LogParams")),
                    ("logSideOffset", try Self.number(p.logSideOffset, element: "LogParams")),
                    ("linSideSlope", try Self.number(p.linSideSlope, element: "LogParams")),
                    ("linSideOffset", try Self.number(p.linSideOffset, element: "LogParams")),
                ]
                if let value = p.linSideBreak { attributes.append(("linSideBreak", try Self.number(value, element: "LogParams"))) }
                if let value = p.linearSlope { attributes.append(("linearSlope", try Self.number(value, element: "LogParams"))) }
                if let channel = p.channel { attributes.append(("channel", channel.rawValue)) }
                try open("LogParams", attributes, depth: 2, empty: true)
                output += "\n"
            }
        case .exponent(let exponent):
            for p in exponent.parameters {
                var attributes = [("exponent", try Self.number(p.exponent, element: "ExponentParams"))]
                if let offset = p.offset { attributes.append(("offset", try Self.number(offset, element: "ExponentParams"))) }
                if let channel = p.channel { attributes.append(("channel", channel.rawValue)) }
                try open("ExponentParams", attributes, depth: 2, empty: true)
                output += "\n"
            }
        case .ascCDL(let cdl):
            // ASC_CDL: the model holds nominal values for an absent SOPNode or SatNode, so both are written.
            try open("SOPNode", [], depth: 2)
            output += "\n"
            for (name, value) in [("Slope", cdl.slope), ("Offset", cdl.offset), ("Power", cdl.power)] {
                let text = try Self.triple(value, element: name)
                try open(name, [], depth: 3)
                output += "\(text)</\(name)>\n"
            }
            close("SOPNode", depth: 2)
            try open("SatNode", [], depth: 2)
            output += "\n"
            let saturation = try Self.number(cdl.saturation, element: "Saturation")
            try open("Saturation", [], depth: 3)
            output += "\(saturation)</Saturation>\n"
            close("SatNode", depth: 2)
        }
        close(element, depth: 1)
    }

    /// XML Elements, Array: the `dim` attribute and the values, one entry per line.
    mutating func array(dim: String, _ values: [Double], perLine: Int) throws(CLFError) {
        var tokens: [String] = []
        tokens.reserveCapacity(values.count)
        for value in values { tokens.append(try Self.number(value, element: "Array")) }
        try array(dim: dim, tokens: tokens, perLine: perLine)
    }

    mutating func array(dim: String, tokens: [String], perLine: Int) throws(CLFError) {
        try open("Array", [("dim", dim)], depth: 2)
        output += "\n"
        var column = 0
        for token in tokens {
            if column == 0 { indent(3) } else { output += " " }
            output += token
            column += 1
            if column == perLine {
                output += "\n"
                column = 0
            }
        }
        if column != 0 { output += "\n" }
        indent(2)
        output += "</Array>\n"
    }

    // MARK: Values

    /// Shortest round-trip decimal: `Double(_:)` of the result returns the same value, signed zero included.
    static func number(_ value: Double, element: String) throws(CLFError) -> String {
        guard value.isFinite else { throw CLFError(.nonFiniteNumber("\(value)"), element: element) }
        return "\(value)"
    }

    static func triple(_ value: SIMD3<Double>, element: String) throws(CLFError) -> String {
        let x = try number(value.x, element: element)
        let y = try number(value.y, element: element)
        let z = try number(value.z, element: element)
        return "\(x) \(y) \(z)"
    }

    static func dimensions(_ element: String, _ expectation: String) -> CLFError {
        CLFError(.invalidDimensions("\(element) needs \(expectation)"), element: element)
    }

    /// Escapes markup characters. Characters XML 1.0 excludes (C0 controls other than tab, LF and CR,
    /// U+FFFE and U+FFFF) cannot be written, even as references, and throw. CR is written as `&#13;` so line-end
    /// normalization keeps it; in attributes tab and LF are also references, so value normalization keeps them.
    static func escape(_ text: String, attribute: Bool, element: String, into output: inout String) throws(CLFError) {
        // The parser counts decoded character data per element, before XML escaping and excluding attributes.
        if !attribute && text.utf8.count > CLFLimits.textBytes {
            throw CLFError(.limitExceeded(.textBytes), element: element)
        }
        for scalar in text.unicodeScalars {
            switch scalar {
            case "&": output += "&amp;"
            case "<": output += "&lt;"
            case ">": output += "&gt;"
            case "\"" where attribute: output += "&quot;"
            case "\r": output += "&#13;"
            case "\t" where attribute: output += "&#9;"
            case "\n" where attribute: output += "&#10;"
            case "\t", "\n": output.unicodeScalars.append(scalar)
            default:
                guard scalar.value >= 0x20, scalar.value != 0xFFFE, scalar.value != 0xFFFF else {
                    let code = String(scalar.value, radix: 16, uppercase: true)
                    throw CLFError(.malformedXML("U+\(code) cannot appear in an XML 1.0 document"), element: element)
                }
                output.unicodeScalars.append(scalar)
            }
        }
    }

    /// An XML 1.0 Name, with every non-ASCII scalar accepted as a name character.
    static func isName(_ name: String) -> Bool {
        guard let first = name.unicodeScalars.first else { return false }
        func start(_ c: Unicode.Scalar) -> Bool {
            (0x41...0x5A).contains(c.value) || (0x61...0x7A).contains(c.value) || c == "_" || c == ":" || c.value >= 0x80
        }
        return start(first) && name.unicodeScalars.dropFirst().allSatisfy {
            start($0) || (0x30...0x39).contains($0.value) || $0 == "-" || $0 == "."
        } && name.unicodeScalars.allSatisfy { $0.value != 0xFFFE && $0.value != 0xFFFF }
    }
}

// MARK: - Building from a float table

extension CLFProcessList {
    /// A CLF process list that evaluates `table`, on normalized float RGB (`32f` throughout):
    /// - a domain map onto [0, 1] for the shaper, when its domain is not [0, 1] on every channel: a clamping
    ///   `Range` for one domain on all three channels, otherwise a 3×4 `Matrix` followed by a clamping `Range`
    ///   on [0, 1] (Range, style: clamping when absent). The clamp states `FloatLookupTable`'s domain rule
    ///   explicitly, because the LUT1D and LUT3D sections leave out-of-domain input unspecified;
    /// - the shaper as a three-component `LUT1D` (linear);
    /// - the same domain map for the cube;
    /// - the cube as a `LUT3D` with the table's interpolation, reordered from red-fastest to blue-fastest.
    ///
    /// Each Float32 sample is stored as the `Double` of its shortest Float32 decimal when that converts back to
    /// the same Float32, and as its exact `Double` otherwise, so the file stays compact and the compiled LUT
    /// samples equal the table's bit for bit. The domain maps compile to Float32 matrices, so a table with a
    /// non-unit domain agrees with its CLF plan to Float32 rounding rather than exactly.
    public init(lookupTable table: FloatLookupTable, id: String, name: String? = nil, descriptions: [String] = [],
                inputDescriptor: String? = nil, outputDescriptor: String? = nil) {
        var nodes: [CLFNode] = []
        func node(_ id: String, _ operation: CLFOperation) -> CLFNode {
            CLFNode(id: id, name: nil, inBitDepth: .float32, outBitDepth: .float32, descriptions: [], operation: operation)
        }
        func domainMap(_ prefix: String, min lo: SIMD3<Float>, max hi: SIMD3<Float>) {
            guard lo != .zero || hi != SIMD3(repeating: 1) else { return }
            let unit = CLFRange(minInValue: 0, maxInValue: 1, minOutValue: 0, maxOutValue: 1, style: .clamp)
            if lo.x == lo.y, lo.x == lo.z, hi.x == hi.y, hi.x == hi.z {
                nodes.append(node("\(prefix)-domain", .range(CLFRange(
                    minInValue: Double(lo.x), maxInValue: Double(hi.x), minOutValue: 0, maxOutValue: 1, style: .clamp))))
                return
            }
            let width = SIMD3<Double>(hi) - SIMD3<Double>(lo)
            let scale = 1 / width
            let offset = -SIMD3<Double>(lo) / width
            nodes.append(node("\(prefix)-domain-scale", .matrix(CLFMatrix(
                coefficients: [scale.x, 0, 0, 0, scale.y, 0, 0, 0, scale.z], offsets: offset))))
            nodes.append(node("\(prefix)-domain", .range(unit)))
        }

        if let shaper = table.shaper {
            domainMap("shaper", min: shaper.domainMin, max: shaper.domainMax)
            var values: [Double] = []
            values.reserveCapacity(3 * shaper.samples.count)
            for sample in shaper.samples {
                values += [Self.decimal(sample.x), Self.decimal(sample.y), Self.decimal(sample.z)]
            }
            nodes.append(node("shaper", .lut1D(CLFLUT1D(length: shaper.samples.count, components: 3, values: values,
                                                        interpolation: .linear, halfDomain: false, rawHalfs: false))))
        }
        if let cube = table.cube {
            domainMap("cube", min: cube.domainMin, max: cube.domainMax)
            let n = cube.gridSize
            var values: [Double] = []
            values.reserveCapacity(3 * n * n * n)
            for r in 0..<n {
                for g in 0..<n {
                    for b in 0..<n {
                        let sample = cube.samples[r + n * (g + n * b)]
                        values += [Self.decimal(sample.x), Self.decimal(sample.y), Self.decimal(sample.z)]
                    }
                }
            }
            nodes.append(node("cube", .lut3D(CLFLUT3D(
                gridSize: n, values: values, interpolation: cube.interpolation == .trilinear ? .trilinear : .tetrahedral))))
        }
        self.init(id: id, name: name, compCLFVersion: Self.supportedVersion, inverseOf: nil,
                  descriptions: descriptions.map { CLFText(text: $0, language: nil) },
                  inputDescriptor: inputDescriptor.map { CLFText(text: $0, language: nil) },
                  outputDescriptor: outputDescriptor.map { CLFText(text: $0, language: nil) }, info: nil, nodes: nodes)
    }

    /// The `Double` a Float32 sample is stored as: its shortest decimal when that rounds back to the sample.
    private static func decimal(_ value: Float) -> Double {
        if let short = Double("\(value)"), Float(short).bitPattern == value.bitPattern { return short }
        return Double(value)
    }
}
