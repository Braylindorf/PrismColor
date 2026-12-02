import Foundation

// Academy Common LUT Format (CLF) v3.0 reader. Section names below refer to "Common LUT Format (CLF) - A Common
// File Format for Look-Up Tables", v3.0, docs.acescentral.com/clf/specification (published September 10, 2025).
// The reader produces a validated model; bit-depth scaling and evaluation belong to the plan compiler.

// MARK: - Model

/// A parsed and validated CLF `ProcessList`: metadata plus an ordered chain of process nodes.
public struct CLFProcessList: Hashable, Sendable {
    /// The `id` attribute (required).
    public let id: String
    /// The `name` attribute.
    public let name: String?
    /// The `compCLFversion` attribute (required) exactly as written.
    public let compCLFVersion: String
    /// The `inverseOf` attribute.
    public let inverseOf: String?
    /// Every `Description` child of the `ProcessList`, in document order.
    public let descriptions: [CLFText]
    public let inputDescriptor: CLFText?
    public let outputDescriptor: CLFText?
    /// The `Info` element and everything below it, kept as free-form metadata.
    public let info: CLFMetadata?
    /// The process nodes in document order. Each node's `inBitDepth` equals the previous node's `outBitDepth`.
    public let nodes: [CLFNode]
}

/// The text of a descriptive element and its own `xml:lang` attribute, if any.
public struct CLFText: Hashable, Sendable {
    public let text: String
    public let language: String?
}

/// A free-form metadata element below `Info`: its name, attributes, concatenated text and children.
public struct CLFMetadata: Hashable, Sendable {
    public let name: String
    public let attributes: [String: String]
    public let text: String
    public let children: [CLFMetadata]
}

/// `inBitDepth` and `outBitDepth` values (ProcessNode, Attributes).
public enum CLFBitDepth: String, Hashable, Sendable, CaseIterable {
    case uint8 = "8i"
    case uint10 = "10i"
    case uint12 = "12i"
    case uint16 = "16i"
    case float16 = "16f"
    case float32 = "32f"

    /// 2ⁿ − 1 for an n-bit integer depth and 1 for a float depth
    /// (Implementation Notes, Conversion Between Integer and Normalized Float Scaling).
    public var scaleFactor: Double {
        switch self {
        case .uint8: 255
        case .uint10: 1023
        case .uint12: 4095
        case .uint16: 65535
        case .float16, .float32: 1
        }
    }
}

/// A color channel selected by the `channel` attribute of `LogParams` or `ExponentParams`.
public enum CLFChannel: String, Hashable, Sendable, CaseIterable {
    case red = "R"
    case green = "G"
    case blue = "B"
}

/// One process node with the attributes every ProcessNode substitute inherits.
public struct CLFNode: Hashable, Sendable {
    public let id: String?
    public let name: String?
    public let inBitDepth: CLFBitDepth
    public let outBitDepth: CLFBitDepth
    public let descriptions: [CLFText]
    public let operation: CLFOperation
}

/// The substitutes for ProcessNode that CLF v3.0 defines.
public enum CLFOperation: Hashable, Sendable {
    case matrix(CLFMatrix)
    case range(CLFRange)
    case lut1D(CLFLUT1D)
    case lut3D(CLFLUT3D)
    case log(CLFLog)
    case exponent(CLFExponent)
    case ascCDL(CLFASCCDL)
}

/// A `Matrix` node. Coefficients are scaled for the node's bit depths exactly as written.
public struct CLFMatrix: Hashable, Sendable {
    /// a₁₁ a₁₂ a₁₃ a₂₁ … a₃₃, row by row.
    public let coefficients: [Double]
    /// k₁ k₂ k₃ from the fourth column of a 3×4 array; `nil` for a 3×3 array.
    public let offsets: SIMD3<Double>?
}

/// A `Range` node. Values are written in the node's bit-depth scaling: inputs in `inBitDepth`, outputs in `outBitDepth`.
public struct CLFRange: Hashable, Sendable {
    public enum Style: Hashable, Sendable {
        /// `style="Clamp"` or no `style` attribute.
        case clamp
        /// `style="noClamp"`; only with all four values.
        case noClamp
    }

    public let minInValue: Double?
    public let maxInValue: Double?
    public let minOutValue: Double?
    public let maxOutValue: Double?
    public let style: Style
}

/// A `LUT1D` node: a 1D LUT (one component) or a 3×1D LUT (three components).
public struct CLFLUT1D: Hashable, Sendable {
    public enum Interpolation: Hashable, Sendable {
        case linear
    }

    /// Number of entries (the first `dim` value).
    public let length: Int
    /// 1 or 3 (the second `dim` value).
    public let components: Int
    /// `length × components` output values, entry by entry; component c of entry i is at `i * components + c`.
    /// With `rawHalfs`, each value is the half-float the written bit pattern denotes.
    public let values: [Double]
    public let interpolation: Interpolation
    /// When true, entry i is the output for the half-float whose bit pattern is i, and `length` is 65,536.
    public let halfDomain: Bool
    public let rawHalfs: Bool
}

/// A `LUT3D` node with the same grid size on each axis.
public struct CLFLUT3D: Hashable, Sendable {
    public enum Interpolation: Hashable, Sendable {
        case trilinear
        case tetrahedral
    }

    public let gridSize: Int
    /// RGB output tuples in file order, blue (the third index) varying fastest:
    /// the tuple for lattice index (r, g, b) starts at `3 * ((r * gridSize + g) * gridSize + b)`.
    public let values: [Double]
    public let interpolation: Interpolation

    /// The output tuple at lattice index (r, g, b), each in `0..<gridSize`.
    public func entry(r: Int, g: Int, b: Int) -> SIMD3<Double> {
        let base = 3 * ((r * gridSize + g) * gridSize + b)
        return SIMD3(values[base], values[base + 1], values[base + 2])
    }
}

/// A `Log` node.
public struct CLFLog: Hashable, Sendable {
    public enum Style: String, Hashable, Sendable, CaseIterable {
        case log10
        case antiLog10
        case log2
        case antiLog2
        case linToLog
        case logToLin
        case cameraLinToLog
        case cameraLogToLin

        /// The four styles that require `LogParams`.
        public var usesParameters: Bool {
            switch self {
            case .log10, .antiLog10, .log2, .antiLog2: false
            default: true
            }
        }

        public var isCamera: Bool { self == .cameraLinToLog || self == .cameraLogToLin }
    }

    /// One `LogParams` element with the specification's defaults filled in.
    public struct Parameters: Hashable, Sendable {
        public let base: Double
        public let logSideSlope: Double
        public let logSideOffset: Double
        public let linSideSlope: Double
        public let linSideOffset: Double
        /// Required for the camera styles.
        public let linSideBreak: Double?
        /// When `nil`, the camera styles derive it from `linSideBreak` (Log, Solving for LogParams).
        public let linearSlope: Double?
        /// `nil` applies the parameters to all three channels.
        public let channel: CLFChannel?
    }

    public let style: Style
    /// Empty, one element without a channel, or up to three elements with distinct channels, in document order.
    public let parameters: [Parameters]
}

/// An `Exponent` node.
public struct CLFExponent: Hashable, Sendable {
    public enum Style: String, Hashable, Sendable, CaseIterable {
        case basicFwd
        case basicRev
        case basicMirrorFwd
        case basicMirrorRev
        case basicPassThruFwd
        case basicPassThruRev
        case monCurveFwd
        case monCurveRev
        case monCurveMirrorFwd
        case monCurveMirrorRev

        public var isMonCurve: Bool {
            switch self {
            case .monCurveFwd, .monCurveRev, .monCurveMirrorFwd, .monCurveMirrorRev: true
            default: false
            }
        }

        public var isReverse: Bool {
            switch self {
            case .basicRev, .basicMirrorRev, .basicPassThruRev, .monCurveRev, .monCurveMirrorRev: true
            default: false
            }
        }
    }

    /// One `ExponentParams` element.
    public struct Parameters: Hashable, Sendable {
        public let exponent: Double
        /// Present exactly for the monCurve styles.
        public let offset: Double?
        /// `nil` applies the parameters to all three channels.
        public let channel: CLFChannel?
    }

    public let style: Style
    /// One element without a channel, or up to three elements with distinct channels, in document order.
    public let parameters: [Parameters]
}

/// An `ASC_CDL` node. Parameters are always in normalized float scaling, whatever the node's bit depths.
public struct CLFASCCDL: Hashable, Sendable {
    public enum Style: String, Hashable, Sendable, CaseIterable {
        case fwd = "Fwd"
        case rev = "Rev"
        case fwdNoClamp = "FwdNoClamp"
        case revNoClamp = "RevNoClamp"
    }

    public let style: Style
    /// From `SOPNode`, or the nominal (1, 1, 1) when it is absent.
    public let slope: SIMD3<Double>
    /// From `SOPNode`, or the nominal (0, 0, 0) when it is absent.
    public let offset: SIMD3<Double>
    /// From `SOPNode`, or the nominal (1, 1, 1) when it is absent.
    public let power: SIMD3<Double>
    /// From `SatNode`, or the nominal 1 when it is absent.
    public let saturation: Double
}

// MARK: - Errors

/// Why a CLF document was rejected, with the element and line where the parser found the problem.
public struct CLFError: Error, Hashable, Sendable, LocalizedError {
    public enum Limit: String, Hashable, Sendable {
        case documentBytes
        case elementDepth
        case elementCount
        case processNodes
        case lut1DLength
        case lut3DGridSize
        case arrayValues
        case textBytes
        case numberBytes
    }

    public enum Kind: Hashable, Sendable {
        case unreadableFile
        case limitExceeded(Limit)
        case missingXMLDeclaration
        case unsupportedEncoding(String)
        /// Document type declarations, and so entity declarations, are not part of CLF and are never processed.
        case documentTypeDeclaration
        case malformedXML(String)
        case unexpectedRoot(String)
        case unknownElement(String)
        case duplicateElement(String)
        case missingElement(String)
        case unknownAttribute(String)
        case missingAttribute(String)
        case invalidAttributeValue(attribute: String, value: String)
        case unexpectedText
        case invalidNumber(String)
        case nonFiniteNumber(String)
        case invalidDimensions(String)
        case tooFewValues(expected: Int, found: Int)
        case tooManyValues(expected: Int)
        case unsupportedVersion(String)
        case bitDepthMismatch(expected: CLFBitDepth, found: CLFBitDepth)
        case duplicateIdentifier(String)
        case duplicateChannel(String)
        case parameterOutOfRange(name: String, value: Double)
        case inconsistentParameters(String)
    }

    public let kind: Kind
    /// The element being read, when known.
    public let element: String?
    /// The 1-based line `XMLParser` reported, when known.
    public let line: Int?

    public init(_ kind: Kind, element: String? = nil, line: Int? = nil) {
        self.kind = kind
        self.element = element
        self.line = line
    }

    public var errorDescription: String? {
        var text = "CLF: \(kind)"
        if let element { text += " in <\(element)>" }
        if let line { text += " at line \(line)" }
        return text
    }
}

// MARK: - Limits

/// Bounds checked before the reader allocates storage for a document's content.
public enum CLFLimits {
    /// 256 MiB. A 129-point cube written one RGB triple per line at about 36 bytes per line is about 77 MB;
    /// the cap leaves room for wider number formatting and indentation while bounding the parser's memory.
    public static let documentBytes = 268_435_456
    /// 32. The deepest CLF structure is four levels (ProcessList › ASC_CDL › SOPNode › Slope, or
    /// ProcessList › Info › CalibrationInfo › child); the margin is for custom metadata below `Info`.
    public static let elementDepth = 32
    /// 1,048,576 elements of any kind, bounding the size of the element tree.
    public static let elementCount = 1_048_576
    /// 1,024 process nodes. Each node compiles to at least one plan stage; real process lists hold a handful.
    public static let processNodes = 1_024
    /// 65,536 entries: LUT1D says implementations are not required to support longer 1D LUTs,
    /// and it is the half-domain length and the float shaper's limit.
    public static let lut1DLength = 65_536
    /// 129 points per axis: the float cube's limit. LUT3D says sizes above 128 should be avoided.
    public static let lut3DGridSize = 129
    /// 16,777,216 array values in the whole document: the float LUT `curves` buffer limit.
    public static let arrayValues = 16_777_216
    /// 1 MiB of text in any element other than `Array`.
    public static let textBytes = 1_048_576
    /// 64 bytes in one written number; longer tokens are rejected before conversion.
    public static let numberBytes = 64
}

// MARK: - Reading

extension CLFProcessList {
    /// The newest `compCLFversion` this reader accepts.
    public static let supportedVersion = "3.0"

    /// Reads a CLF file, checking its size before loading it.
    public init(contentsOf url: URL) throws(CLFError) {
        let size: Int
        do {
            guard let fileSize = try url.resourceValues(forKeys: [.fileSizeKey]).fileSize else {
                throw CLFError(.unreadableFile)
            }
            size = fileSize
        } catch {
            throw CLFError(.unreadableFile)
        }
        guard size <= CLFLimits.documentBytes else { throw CLFError(.limitExceeded(.documentBytes)) }
        let data: Data
        do { data = try Data(contentsOf: url, options: .mappedIfSafe) } catch { throw CLFError(.unreadableFile) }
        try self.init(data: data)
    }

    /// Parses a CLF document held as text.
    public init(xml: String) throws(CLFError) {
        try self.init(data: Data(xml.utf8))
    }

    /// Parses and validates a CLF document.
    public init(data: Data) throws(CLFError) {
        guard data.count <= CLFLimits.documentBytes else { throw CLFError(.limitExceeded(.documentBytes)) }
        try CLFPreflight.check(data)

        let builder = CLFTreeBuilder()
        let parser = XMLParser(data: data)
        parser.shouldProcessNamespaces = false
        parser.shouldReportNamespacePrefixes = false
        parser.shouldResolveExternalEntities = false
        parser.delegate = builder
        let succeeded = parser.parse()
        if let failure = builder.failure { throw failure }
        guard succeeded, let root = builder.root else {
            let reason = parser.parserError.map { ($0 as NSError).localizedDescription } ?? "parse failed"
            throw CLFError(.malformedXML(reason), line: parser.lineNumber)
        }
        self = try CLFValidator.processList(root)
    }
}

// MARK: - Preflight

private enum CLFPreflight {
    /// ProcessList: XML Version and Encoding requires `<?xml version="1.0" encoding="UTF-8"?>` at the start.
    /// Any document type declaration is rejected before parsing, so no entity can be declared or expanded.
    static func check(_ data: Data) throws(CLFError) {
        var bytes = data[...]
        if bytes.starts(with: [0xEF, 0xBB, 0xBF]) { bytes = bytes.dropFirst(3) }
        guard bytes.starts(with: Array("<?xml".utf8)),
              let after = bytes.dropFirst(5).first, [0x20, 0x09, 0x0A, 0x0D].contains(after),
              let end = bytes.prefix(512).firstRange(of: Array("?>".utf8)) else {
            throw CLFError(.missingXMLDeclaration, line: 1)
        }
        let declaration = String(decoding: bytes[bytes.startIndex..<end.lowerBound], as: UTF8.self)
        guard let encoding = pseudoAttribute("encoding", in: declaration) else {
            throw CLFError(.missingXMLDeclaration, line: 1)
        }
        guard encoding.uppercased() == "UTF-8" else { throw CLFError(.unsupportedEncoding(encoding), line: 1) }
        if data.firstRange(of: Array("<!DOCTYPE".utf8)) != nil || data.firstRange(of: Array("<!ENTITY".utf8)) != nil {
            throw CLFError(.documentTypeDeclaration)
        }
        try checkEntityReferences(data)
    }

    /// Without a document type declaration only the five predefined entities can be referenced. `XMLParser`
    /// drops an undeclared reference silently, so `&name;` with any other name is rejected here, before parsing.
    private static func checkEntityReferences(_ data: Data) throws(CLFError) {
        let predefined: [[UInt8]] = ["amp", "lt", "gt", "quot", "apos"].map { Array($0.utf8) }
        var line = 1
        var index = data.startIndex
        while index < data.endIndex {
            let byte = data[index]
            if byte == 0x0A { line += 1 }
            index = data.index(after: index)
            guard byte == UInt8(ascii: "&"), index < data.endIndex, data[index] != UInt8(ascii: "#") else { continue }
            var end = index
            while end < data.endIndex, end - index <= 64, isNameByte(data[end]) { end = data.index(after: end) }
            guard end > index, end < data.endIndex, data[end] == UInt8(ascii: ";") else { continue }
            let name = Array(data[index..<end])
            guard predefined.contains(name) else {
                throw CLFError(.malformedXML("undeclared entity &\(String(decoding: name, as: UTF8.self));"), line: line)
            }
        }
    }

    private static func isNameByte(_ byte: UInt8) -> Bool {
        (0x41...0x5A).contains(byte) || (0x61...0x7A).contains(byte) || (0x30...0x39).contains(byte)
            || byte == UInt8(ascii: "_") || byte == UInt8(ascii: ":") || byte == UInt8(ascii: "-")
            || byte == UInt8(ascii: ".") || byte >= 0x80
    }

    private static func pseudoAttribute(_ name: String, in declaration: String) -> String? {
        guard let nameRange = declaration.range(of: name) else { return nil }
        var rest = declaration[nameRange.upperBound...].drop { $0.isWhitespace }
        guard rest.first == "=" else { return nil }
        rest = rest.dropFirst().drop { $0.isWhitespace }
        guard let quote = rest.first, quote == "\"" || quote == "'" else { return nil }
        rest = rest.dropFirst()
        guard let close = rest.firstIndex(of: quote) else { return nil }
        return String(rest[..<close])
    }
}

// MARK: - Numbers

private enum CLFNumber {
    static func isWhitespace(_ byte: UInt8) -> Bool {
        byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
    }

    /// A decimal number: optional sign, digits with an optional fraction, optional exponent.
    /// Hexadecimal, `inf`, `nan` and other spellings `Double(_:)` accepts are rejected.
    static func parse(_ token: some Collection<UInt8>) -> Double? {
        var index = token.startIndex
        func peek() -> UInt8? { index < token.endIndex ? token[index] : nil }
        func isDigit(_ byte: UInt8?) -> Bool { byte.map { (0x30...0x39).contains($0) } ?? false }
        if peek() == UInt8(ascii: "+") || peek() == UInt8(ascii: "-") { index = token.index(after: index) }
        var mantissaDigits = 0
        while isDigit(peek()) { mantissaDigits += 1; index = token.index(after: index) }
        if peek() == UInt8(ascii: ".") {
            index = token.index(after: index)
            while isDigit(peek()) { mantissaDigits += 1; index = token.index(after: index) }
        }
        guard mantissaDigits > 0 else { return nil }
        if peek() == UInt8(ascii: "e") || peek() == UInt8(ascii: "E") {
            index = token.index(after: index)
            if peek() == UInt8(ascii: "+") || peek() == UInt8(ascii: "-") { index = token.index(after: index) }
            var exponentDigits = 0
            while isDigit(peek()) { exponentDigits += 1; index = token.index(after: index) }
            guard exponentDigits > 0 else { return nil }
        }
        guard index == token.endIndex else { return nil }
        return Double(String(decoding: token, as: UTF8.self))
    }

    /// Splits whitespace-separated numbers, rejecting malformed and non-finite values.
    static func list(_ text: String, element: String, line: Int) throws(CLFError) -> [Double] {
        var result: [Double] = []
        for token in text.utf8.split(whereSeparator: isWhitespace) {
            result.append(try finite(token, element: element, line: line))
        }
        return result
    }

    static func finite(_ token: some Collection<UInt8>, element: String, line: Int) throws(CLFError) -> Double {
        let spelling = String(decoding: token.prefix(CLFLimits.numberBytes), as: UTF8.self)
        guard token.count <= CLFLimits.numberBytes else {
            throw CLFError(.limitExceeded(.numberBytes), element: element, line: line)
        }
        guard let value = parse(token) else { throw CLFError(.invalidNumber(spelling), element: element, line: line) }
        guard value.isFinite else { throw CLFError(.nonFiniteNumber(spelling), element: element, line: line) }
        return value
    }
}

// MARK: - Element tree

private final class CLFElement {
    let name: String
    let attributes: [String: String]
    let line: Int
    var children: [CLFElement] = []
    var text = ""
    /// Set for an `Array` inside `LUT1D`, `LUT3D` or `Matrix`: its validated `dim` values and streamed numbers.
    var dimensions: [Int]?
    var values: [Double] = []
    var expectedValues = 0
    var pendingToken: [UInt8] = []

    init(name: String, attributes: [String: String], line: Int) {
        self.name = name
        self.attributes = attributes
        self.line = line
    }
}

/// Builds a bounded element tree. `Array` values stream straight into storage reserved after `dim` is checked.
private final class CLFTreeBuilder: NSObject, XMLParserDelegate {
    private(set) var root: CLFElement?
    private(set) var failure: CLFError?
    private var stack: [CLFElement] = []
    private var elementCount = 0
    private var arrayValueBudget = CLFLimits.arrayValues

    private func fail(_ error: CLFError, _ parser: XMLParser) {
        if failure == nil { failure = error }
        parser.abortParsing()
    }

    func parser(_ parser: XMLParser, didStartElement elementName: String, namespaceURI: String?,
                qualifiedName qName: String?, attributes attributeDict: [String: String] = [:]) {
        guard failure == nil else { return }
        let line = parser.lineNumber
        elementCount += 1
        guard elementCount <= CLFLimits.elementCount else {
            return fail(CLFError(.limitExceeded(.elementCount), element: elementName, line: line), parser)
        }
        guard stack.count < CLFLimits.elementDepth else {
            return fail(CLFError(.limitExceeded(.elementDepth), element: elementName, line: line), parser)
        }
        if let parent = stack.last, parent.dimensions != nil {
            return fail(CLFError(.unknownElement(elementName), element: parent.name, line: line), parser)
        }
        let element = CLFElement(name: elementName, attributes: attributeDict, line: line)
        let insideInfo = stack.count >= 2 && stack[1].name == "Info"
        if elementName == "Array", !insideInfo, let parent = stack.last,
           ["LUT1D", "LUT3D", "Matrix"].contains(parent.name) {
            do throws(CLFError) {
                let dimensions = try Self.arrayDimensions(attributeDict["dim"], parent: parent.name, line: line)
                let count = dimensions.expected
                guard count <= arrayValueBudget else {
                    throw CLFError(.limitExceeded(.arrayValues), element: elementName, line: line)
                }
                arrayValueBudget -= count
                element.dimensions = dimensions.dim
                element.expectedValues = count
                element.values.reserveCapacity(count)
                element.pendingToken.reserveCapacity(CLFLimits.numberBytes)
            } catch {
                return fail(error, parser)
            }
        }
        stack.append(element)
    }

    /// Array: `dim` has two values in LUT1D and Matrix and four in LUT3D. A Matrix may carry a third,
    /// ignored value (Matrix, Note on backwards compatibility).
    private static func arrayDimensions(_ attribute: String?, parent: String, line: Int)
        throws(CLFError) -> (dim: [Int], expected: Int) {
        guard let attribute else { throw CLFError(.missingAttribute("dim"), element: "Array", line: line) }
        var dim: [Int] = []
        for token in attribute.utf8.split(whereSeparator: CLFNumber.isWhitespace) {
            guard dim.count < 4, token.count <= 9, token.allSatisfy({ (0x30...0x39).contains($0) }),
                  let value = Int(String(decoding: token, as: UTF8.self)) else {
                throw CLFError(.invalidAttributeValue(attribute: "dim", value: attribute), element: "Array", line: line)
            }
            dim.append(value)
        }
        let invalid = CLFError(.invalidDimensions(attribute), element: "Array", line: line)
        switch parent {
        case "LUT1D":
            guard dim.count == 2, dim[1] == 1 || dim[1] == 3 else { throw invalid }
            guard dim[0] <= CLFLimits.lut1DLength else {
                throw CLFError(.limitExceeded(.lut1DLength), element: "Array", line: line)
            }
            guard dim[0] >= 2 else { throw invalid }
            return (dim, dim[0] * dim[1])
        case "LUT3D":
            guard dim.count == 4, dim[0] == dim[1], dim[1] == dim[2], dim[3] == 3 else { throw invalid }
            guard dim[0] <= CLFLimits.lut3DGridSize else {
                throw CLFError(.limitExceeded(.lut3DGridSize), element: "Array", line: line)
            }
            guard dim[0] >= 2 else { throw invalid }
            return (dim, dim[0] * dim[0] * dim[0] * 3)
        default:
            guard dim.count == 2 || dim.count == 3, dim[0] == 3, dim[1] == 3 || dim[1] == 4 else { throw invalid }
            return (Array(dim.prefix(2)), 3 * dim[1])
        }
    }

    func parser(_ parser: XMLParser, foundCharacters string: String) {
        guard failure == nil, let element = stack.last else { return }
        if element.dimensions != nil {
            do throws(CLFError) { try stream(string, into: element, line: parser.lineNumber) } catch {
                fail(error, parser)
            }
        } else {
            guard element.text.utf8.count + string.utf8.count <= CLFLimits.textBytes else {
                return fail(CLFError(.limitExceeded(.textBytes), element: element.name, line: parser.lineNumber),
                            parser)
            }
            element.text += string
        }
    }

    func parser(_ parser: XMLParser, foundCDATA CDATABlock: Data) {
        self.parser(parser, foundCharacters: String(decoding: CDATABlock, as: UTF8.self))
    }

    private func stream(_ string: String, into element: CLFElement, line: Int) throws(CLFError) {
        for byte in string.utf8 {
            if CLFNumber.isWhitespace(byte) {
                try finishToken(element, line: line)
            } else {
                guard element.pendingToken.count < CLFLimits.numberBytes else {
                    throw CLFError(.limitExceeded(.numberBytes), element: "Array", line: line)
                }
                element.pendingToken.append(byte)
            }
        }
    }

    private func finishToken(_ element: CLFElement, line: Int) throws(CLFError) {
        guard !element.pendingToken.isEmpty else { return }
        guard element.values.count < element.expectedValues else {
            throw CLFError(.tooManyValues(expected: element.expectedValues), element: "Array", line: line)
        }
        element.values.append(try CLFNumber.finite(element.pendingToken, element: "Array", line: line))
        element.pendingToken.removeAll(keepingCapacity: true)
    }

    func parser(_ parser: XMLParser, didEndElement elementName: String, namespaceURI: String?,
                qualifiedName qName: String?) {
        guard failure == nil, let element = stack.popLast() else { return }
        if element.dimensions != nil {
            do throws(CLFError) {
                try finishToken(element, line: parser.lineNumber)
                guard element.values.count == element.expectedValues else {
                    throw CLFError(.tooFewValues(expected: element.expectedValues, found: element.values.count),
                                   element: "Array", line: parser.lineNumber)
                }
            } catch {
                return fail(error, parser)
            }
        }
        if let parent = stack.last { parent.children.append(element) } else { root = element }
    }

    func parser(_ parser: XMLParser, foundInternalEntityDeclarationWithName name: String, value: String?) {
        fail(CLFError(.documentTypeDeclaration, line: parser.lineNumber), parser)
    }

    func parser(_ parser: XMLParser, foundExternalEntityDeclarationWithName name: String, publicID: String?,
                systemID: String?) {
        fail(CLFError(.documentTypeDeclaration, line: parser.lineNumber), parser)
    }

    func parser(_ parser: XMLParser, foundUnparsedEntityDeclarationWithName name: String, publicID: String?,
                systemID: String?, notationName: String?) {
        fail(CLFError(.documentTypeDeclaration, line: parser.lineNumber), parser)
    }

    func parser(_ parser: XMLParser, resolveExternalEntityName name: String, systemID: String?) -> Data? {
        fail(CLFError(.documentTypeDeclaration, line: parser.lineNumber), parser)
        return nil
    }
}

// MARK: - Validation

private enum CLFValidator {
    static let commonNodeAttributes: Set<String> = ["id", "name", "inBitDepth", "outBitDepth"]

    static func processList(_ root: CLFElement) throws(CLFError) -> CLFProcessList {
        guard root.name == "ProcessList" else { throw CLFError(.unexpectedRoot(root.name), element: root.name, line: root.line) }
        try attributes(root, allowed: ["id", "compCLFversion", "name", "inverseOf"])
        try containerText(root)
        let id = try required("id", root)
        let version = try required("compCLFversion", root)
        try checkVersion(version, root)

        var descriptions: [CLFText] = []
        var input: CLFText?
        var output: CLFText?
        var info: CLFMetadata?
        var nodes: [CLFNode] = []
        var nodeIDs: Set<String> = []
        for child in root.children {
            switch child.name {
            case "Description": descriptions.append(try text(child))
            case "InputDescriptor":
                guard input == nil else { throw duplicate(child) }
                input = try text(child)
            case "OutputDescriptor":
                guard output == nil else { throw duplicate(child) }
                output = try text(child)
            case "Info":
                guard info == nil else { throw duplicate(child) }
                info = metadata(child)
            default:
                guard nodes.count < CLFLimits.processNodes else {
                    throw CLFError(.limitExceeded(.processNodes), element: child.name, line: child.line)
                }
                let node = try processNode(child)
                if let previous = nodes.last, previous.outBitDepth != node.inBitDepth {
                    throw CLFError(.bitDepthMismatch(expected: previous.outBitDepth, found: node.inBitDepth),
                                   element: child.name, line: child.line)
                }
                if let nodeID = node.id {
                    guard nodeIDs.insert(nodeID).inserted else {
                        throw CLFError(.duplicateIdentifier(nodeID), element: child.name, line: child.line)
                    }
                }
                nodes.append(node)
            }
        }
        guard !nodes.isEmpty else { throw CLFError(.missingElement("ProcessNode"), element: root.name, line: root.line) }
        return CLFProcessList(id: id, name: root.attributes["name"], compCLFVersion: version,
                              inverseOf: root.attributes["inverseOf"], descriptions: descriptions,
                              inputDescriptor: input, outputDescriptor: output, info: info, nodes: nodes)
    }

    /// ProcessList, compCLFversion: the minimum version required to read the file. Versions up to 3.0 are accepted.
    private static func checkVersion(_ version: String, _ element: CLFElement) throws(CLFError) {
        let parts = version.split(separator: ".", omittingEmptySubsequences: false)
        let numbers = parts.map { part in part.count <= 9 && part.allSatisfy(\.isASCII) && part.allSatisfy(\.isNumber) ? Int(part) : nil }
        guard (1...3).contains(parts.count), numbers.allSatisfy({ $0 != nil }) else {
            throw CLFError(.invalidAttributeValue(attribute: "compCLFversion", value: version),
                           element: element.name, line: element.line)
        }
        let values = numbers.compactMap { $0 } + Array(repeating: 0, count: 3 - parts.count)
        guard values.lexicographicallyPrecedes([3, 0, 1]) else {
            throw CLFError(.unsupportedVersion(version), element: element.name, line: element.line)
        }
    }

    // MARK: Nodes

    private static func processNode(_ element: CLFElement) throws(CLFError) -> CLFNode {
        let operation: CLFOperation
        var descriptions: [CLFText] = []
        switch element.name {
        case "Matrix":
            try attributes(element, allowed: commonNodeAttributes)
            operation = .matrix(try matrix(element, descriptions: &descriptions))
        case "Range":
            try attributes(element, allowed: commonNodeAttributes.union(["style"]))
            operation = .range(try range(element, descriptions: &descriptions))
        case "LUT1D":
            try attributes(element, allowed: commonNodeAttributes.union(["interpolation", "halfDomain", "rawHalfs"]))
            operation = .lut1D(try lut1D(element, descriptions: &descriptions))
        case "LUT3D":
            try attributes(element, allowed: commonNodeAttributes.union(["interpolation"]))
            operation = .lut3D(try lut3D(element, descriptions: &descriptions))
        case "Log":
            try attributes(element, allowed: commonNodeAttributes.union(["style"]))
            operation = .log(try log(element, descriptions: &descriptions))
        case "Exponent":
            try attributes(element, allowed: commonNodeAttributes.union(["style"]))
            operation = .exponent(try exponent(element, descriptions: &descriptions))
        case "ASC_CDL":
            try attributes(element, allowed: commonNodeAttributes.union(["style"]))
            operation = .ascCDL(try ascCDL(element, descriptions: &descriptions))
        default:
            throw CLFError(.unknownElement(element.name), element: element.name, line: element.line)
        }
        return CLFNode(id: element.attributes["id"], name: element.attributes["name"],
                       inBitDepth: try bitDepth("inBitDepth", element), outBitDepth: try bitDepth("outBitDepth", element),
                       descriptions: descriptions, operation: operation)
    }

    /// Collects `Description` children and returns the others, rejecting text outside child elements.
    private static func children(of element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> [CLFElement] {
        try containerText(element)
        var others: [CLFElement] = []
        for child in element.children {
            if child.name == "Description" { descriptions.append(try text(child)) } else { others.append(child) }
        }
        return others
    }

    /// The single `Array` child of a LUT1D, LUT3D or Matrix node.
    private static func array(_ element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> CLFElement {
        var found: CLFElement?
        for child in try children(of: element, descriptions: &descriptions) {
            guard child.name == "Array", child.dimensions != nil else {
                throw CLFError(.unknownElement(child.name), element: element.name, line: child.line)
            }
            guard found == nil else { throw duplicate(child) }
            try attributes(child, allowed: ["dim"])
            found = child
        }
        guard let found else { throw CLFError(.missingElement("Array"), element: element.name, line: element.line) }
        return found
    }

    private static func matrix(_ element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> CLFMatrix {
        let array = try array(element, descriptions: &descriptions)
        let v = array.values
        guard array.dimensions?[1] == 4 else { return CLFMatrix(coefficients: v, offsets: nil) }
        return CLFMatrix(coefficients: [v[0], v[1], v[2], v[4], v[5], v[6], v[8], v[9], v[10]],
                         offsets: SIMD3(v[3], v[7], v[11]))
    }

    /// Range: the min pair, the max pair, or all four values; `noClamp` only with all four.
    private static func range(_ element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> CLFRange {
        var values: [String: Double] = [:]
        let names = ["minInValue", "maxInValue", "minOutValue", "maxOutValue"]
        for child in try children(of: element, descriptions: &descriptions) {
            guard names.contains(child.name) else {
                throw CLFError(.unknownElement(child.name), element: element.name, line: child.line)
            }
            guard values[child.name] == nil else { throw duplicate(child) }
            values[child.name] = try numbers(child, count: 1)[0]
        }
        let minIn = values["minInValue"], maxIn = values["maxInValue"]
        let minOut = values["minOutValue"], maxOut = values["maxOutValue"]
        let fail = { (reason: String) in CLFError(.inconsistentParameters(reason), element: element.name, line: element.line) }
        guard (minIn == nil) == (minOut == nil) else { throw fail("minInValue and minOutValue must appear together") }
        guard (maxIn == nil) == (maxOut == nil) else { throw fail("maxInValue and maxOutValue must appear together") }
        guard minIn != nil || maxIn != nil else { throw CLFError(.missingElement("minInValue"), element: element.name, line: element.line) }
        if let minIn, let maxIn, maxIn <= minIn { throw fail("maxInValue must be greater than minInValue") }
        if let minOut, let maxOut, maxOut < minOut { throw fail("maxOutValue must not be less than minOutValue") }

        let style: CLFRange.Style
        switch element.attributes["style"] {
        case nil, "Clamp": style = .clamp
        case "noClamp": style = .noClamp
        case let value?: throw invalidValue("style", value, element)
        }
        if style == .noClamp, minIn == nil || maxIn == nil { throw fail("noClamp requires all four values") }
        return CLFRange(minInValue: minIn, maxInValue: maxIn, minOutValue: minOut, maxOutValue: maxOut, style: style)
    }

    private static func lut1D(_ element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> CLFLUT1D {
        if let value = element.attributes["interpolation"], value != "linear" {
            throw invalidValue("interpolation", value, element)
        }
        let halfDomain = try trueFlag("halfDomain", element)
        let rawHalfs = try trueFlag("rawHalfs", element)
        let array = try array(element, descriptions: &descriptions)
        guard let dim = array.dimensions else { throw CLFError(.missingElement("Array"), element: element.name, line: element.line) }
        if halfDomain, dim[0] != 65_536 {
            throw CLFError(.invalidDimensions("halfDomain requires 65536 entries"), element: "Array", line: array.line)
        }
        var values = array.values
        if rawHalfs {
            for index in values.indices {
                let written = values[index]
                guard written >= 0, written <= 65_535, written.rounded(.towardZero) == written else {
                    throw CLFError(.parameterOutOfRange(name: "rawHalfs", value: written), element: "Array", line: array.line)
                }
                let half = Float16(bitPattern: UInt16(written))
                guard half.isFinite else {
                    throw CLFError(.nonFiniteNumber(String(Int(written))), element: "Array", line: array.line)
                }
                values[index] = Double(half)
            }
        }
        return CLFLUT1D(length: dim[0], components: dim[1], values: values, interpolation: .linear,
                        halfDomain: halfDomain, rawHalfs: rawHalfs)
    }

    private static func lut3D(_ element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> CLFLUT3D {
        let interpolation: CLFLUT3D.Interpolation
        switch element.attributes["interpolation"] {
        case nil, "trilinear": interpolation = .trilinear
        case "tetrahedral": interpolation = .tetrahedral
        case let value?: throw invalidValue("interpolation", value, element)
        }
        let array = try array(element, descriptions: &descriptions)
        guard let dim = array.dimensions else { throw CLFError(.missingElement("Array"), element: element.name, line: element.line) }
        return CLFLUT3D(gridSize: dim[0], values: array.values, interpolation: interpolation)
    }

    private static func log(_ element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> CLFLog {
        let styleName = try required("style", element)
        guard let style = CLFLog.Style(rawValue: styleName) else { throw invalidValue("style", styleName, element) }
        var parameters: [CLFLog.Parameters] = []
        var seen: [CLFElement] = []
        for child in try children(of: element, descriptions: &descriptions) {
            guard child.name == "LogParams" else {
                throw CLFError(.unknownElement(child.name), element: element.name, line: child.line)
            }
            try attributes(child, allowed: ["base", "logSideSlope", "logSideOffset", "linSideSlope", "linSideOffset",
                                            "linSideBreak", "linearSlope", "channel"])
            try leaf(child)
            let p = CLFLog.Parameters(
                base: try number("base", child) ?? 2, logSideSlope: try number("logSideSlope", child) ?? 1,
                logSideOffset: try number("logSideOffset", child) ?? 0, linSideSlope: try number("linSideSlope", child) ?? 1,
                linSideOffset: try number("linSideOffset", child) ?? 0, linSideBreak: try number("linSideBreak", child),
                linearSlope: try number("linearSlope", child), channel: try channel(child))
            try checkLogParameters(p, style: style, child)
            parameters.append(p)
            seen.append(child)
        }
        if style.usesParameters, parameters.isEmpty {
            throw CLFError(.missingElement("LogParams"), element: element.name, line: element.line)
        }
        try checkChannels(parameters.map(\.channel), seen, element)
        if let first = parameters.first, parameters.contains(where: { $0.base != first.base }) {
            throw CLFError(.inconsistentParameters("every LogParams must use the same base"),
                           element: element.name, line: element.line)
        }
        return CLFLog(style: style, parameters: parameters)
    }

    /// Rejects parameters for which the Log formulas are undefined for every input: a base that is not a
    /// positive number other than 1, a zero divisor in the anti-log forms, and a camera break point whose
    /// log argument `linSideSlope × linSideBreak + linSideOffset` is not positive.
    private static func checkLogParameters(_ p: CLFLog.Parameters, style: CLFLog.Style, _ element: CLFElement)
        throws(CLFError) {
        let outOfRange = { (name: String, value: Double) in
            CLFError(.parameterOutOfRange(name: name, value: value), element: element.name, line: element.line)
        }
        guard p.base > 0, p.base != 1 else { throw outOfRange("base", p.base) }
        if style == .logToLin || style == .cameraLogToLin {
            guard p.logSideSlope != 0 else { throw outOfRange("logSideSlope", p.logSideSlope) }
            guard p.linSideSlope != 0 else { throw outOfRange("linSideSlope", p.linSideSlope) }
        }
        guard style.isCamera else { return }
        guard let linSideBreak = p.linSideBreak else {
            throw CLFError(.missingAttribute("linSideBreak"), element: element.name, line: element.line)
        }
        let argument = p.linSideSlope * linSideBreak + p.linSideOffset
        guard argument > 0, argument.isFinite else {
            throw CLFError(.inconsistentParameters("linSideSlope × linSideBreak + linSideOffset must be positive"),
                           element: element.name, line: element.line)
        }
        if style == .cameraLogToLin, let slope = p.linearSlope, slope == 0 { throw outOfRange("linearSlope", slope) }
    }

    private static func exponent(_ element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> CLFExponent {
        let styleName = try required("style", element)
        guard let style = CLFExponent.Style(rawValue: styleName) else { throw invalidValue("style", styleName, element) }
        var parameters: [CLFExponent.Parameters] = []
        var seen: [CLFElement] = []
        for child in try children(of: element, descriptions: &descriptions) {
            guard child.name == "ExponentParams" else {
                throw CLFError(.unknownElement(child.name), element: element.name, line: child.line)
            }
            try attributes(child, allowed: ["exponent", "offset", "channel"])
            try leaf(child)
            guard let exponent = try number("exponent", child) else {
                throw CLFError(.missingAttribute("exponent"), element: child.name, line: child.line)
            }
            let offset = try number("offset", child)
            let outOfRange = { (name: String, value: Double) in
                CLFError(.parameterOutOfRange(name: name, value: value), element: child.name, line: child.line)
            }
            if style.isMonCurve {
                guard let offset else { throw CLFError(.missingAttribute("offset"), element: child.name, line: child.line) }
                guard (1.0...10.0).contains(exponent) else { throw outOfRange("exponent", exponent) }
                guard (0.0...0.9).contains(offset) else { throw outOfRange("offset", offset) }
            } else {
                guard offset == nil else {
                    throw CLFError(.inconsistentParameters("offset is not allowed with a basic style"),
                                   element: child.name, line: child.line)
                }
                // The reverse basic styles raise to 1/g.
                if style.isReverse, exponent == 0 { throw outOfRange("exponent", exponent) }
            }
            parameters.append(CLFExponent.Parameters(exponent: exponent, offset: offset, channel: try channel(child)))
            seen.append(child)
        }
        guard !parameters.isEmpty else {
            throw CLFError(.missingElement("ExponentParams"), element: element.name, line: element.line)
        }
        try checkChannels(parameters.map(\.channel), seen, element)
        return CLFExponent(style: style, parameters: parameters)
    }

    private static func ascCDL(_ element: CLFElement, descriptions: inout [CLFText]) throws(CLFError) -> CLFASCCDL {
        let style: CLFASCCDL.Style
        if let name = element.attributes["style"] {
            guard let value = CLFASCCDL.Style(rawValue: name) else { throw invalidValue("style", name, element) }
            style = value
        } else {
            style = .fwd
        }
        var slope = SIMD3<Double>(repeating: 1)
        var offset = SIMD3<Double>(repeating: 0)
        var power = SIMD3<Double>(repeating: 1)
        var saturation = 1.0
        var sawSOP = false
        var sawSat = false
        for child in try children(of: element, descriptions: &descriptions) {
            switch child.name {
            case "SOPNode":
                guard !sawSOP else { throw duplicate(child) }
                sawSOP = true
                try attributes(child, allowed: [])
                try containerText(child)
                var found: [String: SIMD3<Double>] = [:]
                for part in child.children {
                    guard ["Slope", "Offset", "Power"].contains(part.name) else {
                        throw CLFError(.unknownElement(part.name), element: child.name, line: part.line)
                    }
                    guard found[part.name] == nil else { throw duplicate(part) }
                    let v = try numbers(part, count: 3)
                    found[part.name] = SIMD3(v[0], v[1], v[2])
                }
                for name in ["Slope", "Offset", "Power"] where found[name] == nil {
                    throw CLFError(.missingElement(name), element: child.name, line: child.line)
                }
                slope = found["Slope"] ?? slope
                offset = found["Offset"] ?? offset
                power = found["Power"] ?? power
                for c in 0..<3 where slope[c] < 0 {
                    throw CLFError(.parameterOutOfRange(name: "Slope", value: slope[c]), element: "Slope", line: child.line)
                }
                for c in 0..<3 where power[c] <= 0 {
                    throw CLFError(.parameterOutOfRange(name: "Power", value: power[c]), element: "Power", line: child.line)
                }
            case "SatNode":
                guard !sawSat else { throw duplicate(child) }
                sawSat = true
                try attributes(child, allowed: [])
                try containerText(child)
                var value: Double?
                for part in child.children {
                    guard part.name == "Saturation" else {
                        throw CLFError(.unknownElement(part.name), element: child.name, line: part.line)
                    }
                    guard value == nil else { throw duplicate(part) }
                    value = try numbers(part, count: 1)[0]
                }
                guard let value else { throw CLFError(.missingElement("Saturation"), element: child.name, line: child.line) }
                guard value >= 0 else {
                    throw CLFError(.parameterOutOfRange(name: "Saturation", value: value), element: "Saturation", line: child.line)
                }
                saturation = value
            default:
                throw CLFError(.unknownElement(child.name), element: element.name, line: child.line)
            }
        }
        return CLFASCCDL(style: style, slope: slope, offset: offset, power: power, saturation: saturation)
    }

    // MARK: Helpers

    /// `xml:lang` (ProcessList, Language) and namespace declarations are accepted on every element.
    private static func attributes(_ element: CLFElement, allowed: Set<String>) throws(CLFError) {
        for key in element.attributes.keys.sorted()
        where !allowed.contains(key) && key != "xml:lang" && key != "xmlns" && !key.hasPrefix("xmlns:") {
            throw CLFError(.unknownAttribute(key), element: element.name, line: element.line)
        }
    }

    private static func required(_ name: String, _ element: CLFElement) throws(CLFError) -> String {
        guard let value = element.attributes[name] else {
            throw CLFError(.missingAttribute(name), element: element.name, line: element.line)
        }
        return value
    }

    private static func bitDepth(_ name: String, _ element: CLFElement) throws(CLFError) -> CLFBitDepth {
        let value = try required(name, element)
        guard let depth = CLFBitDepth(rawValue: value) else { throw invalidValue(name, value, element) }
        return depth
    }

    /// halfDomain and rawHalfs: "If this attribute is present, its value must equal 'true'."
    private static func trueFlag(_ name: String, _ element: CLFElement) throws(CLFError) -> Bool {
        guard let value = element.attributes[name] else { return false }
        guard value == "true" else { throw invalidValue(name, value, element) }
        return true
    }

    private static func number(_ name: String, _ element: CLFElement) throws(CLFError) -> Double? {
        guard let value = element.attributes[name] else { return nil }
        let trimmed = value.trimmingCharacters(in: .whitespacesAndNewlines)
        return try CLFNumber.finite(Array(trimmed.utf8), element: element.name, line: element.line)
    }

    private static func channel(_ element: CLFElement) throws(CLFError) -> CLFChannel? {
        guard let value = element.attributes["channel"] else { return nil }
        guard let channel = CLFChannel(rawValue: value) else { throw invalidValue("channel", value, element) }
        return channel
    }

    /// LogParams and ExponentParams, channel: one element without a channel, or up to three with distinct channels.
    private static func checkChannels(_ channels: [CLFChannel?], _ elements: [CLFElement], _ parent: CLFElement)
        throws(CLFError) {
        guard channels.count > 1 else { return }
        var seen: Set<CLFChannel> = []
        for (channel, element) in zip(channels, elements) {
            guard let channel else { throw CLFError(.missingAttribute("channel"), element: element.name, line: element.line) }
            guard seen.insert(channel).inserted else {
                throw CLFError(.duplicateChannel(channel.rawValue), element: element.name, line: element.line)
            }
        }
    }

    private static func numbers(_ element: CLFElement, count: Int) throws(CLFError) -> [Double] {
        try attributes(element, allowed: [])
        try leaf(element)
        let values = try CLFNumber.list(element.text, element: element.name, line: element.line)
        guard values.count <= count else {
            throw CLFError(.tooManyValues(expected: count), element: element.name, line: element.line)
        }
        guard values.count == count else {
            throw CLFError(.tooFewValues(expected: count, found: values.count), element: element.name, line: element.line)
        }
        return values
    }

    private static func text(_ element: CLFElement) throws(CLFError) -> CLFText {
        try attributes(element, allowed: [])
        try leaf(element)
        return CLFText(text: element.text, language: element.attributes["xml:lang"])
    }

    private static func leaf(_ element: CLFElement) throws(CLFError) {
        if let child = element.children.first {
            throw CLFError(.unknownElement(child.name), element: element.name, line: child.line)
        }
    }

    private static func containerText(_ element: CLFElement) throws(CLFError) {
        guard element.text.utf8.allSatisfy(CLFNumber.isWhitespace) else {
            throw CLFError(.unexpectedText, element: element.name, line: element.line)
        }
    }

    private static func metadata(_ element: CLFElement) -> CLFMetadata {
        CLFMetadata(name: element.name, attributes: element.attributes, text: element.text,
                    children: element.children.map(metadata))
    }

    private static func duplicate(_ element: CLFElement) -> CLFError {
        CLFError(.duplicateElement(element.name), element: element.name, line: element.line)
    }

    private static func invalidValue(_ name: String, _ value: String, _ element: CLFElement) -> CLFError {
        CLFError(.invalidAttributeValue(attribute: name, value: value), element: element.name, line: element.line)
    }
}
