import Foundation

/// ASC CDL on straight RGB in a caller-selected encoding. Alpha travels separately.
public struct CDLParameters: Hashable, Sendable {
    public enum Style: Hashable, Sendable {
        /// Clamp to [0, 1] before power and after saturation.
        case clamped
        /// Preserve extended range. A negative slope-plus-offset result bypasses power.
        case unclamped
    }

    public let slope: SIMD3<Double>
    public let offset: SIMD3<Double>
    public let power: SIMD3<Double>
    public let saturation: Double
    public let style: Style
    public let inverse: Bool
    public let behavior: VideoBehaviorVersion

    public init(slope: SIMD3<Double> = SIMD3(repeating: 1), offset: SIMD3<Double> = .zero,
                power: SIMD3<Double> = SIMD3(repeating: 1), saturation: Double = 1,
                style: Style, behavior: VideoBehaviorVersion = .v1) throws {
        try self.init(slope: slope, offset: offset, power: power, saturation: saturation,
                      style: style, inverse: false, behavior: behavior)
    }

    /// Inverse evaluation requires positive slope and saturation. A clamped inverse applies the
    /// CLF Rev equations and cannot recover values clipped by a forward correction.
    public init(slope: SIMD3<Double> = SIMD3(repeating: 1), offset: SIMD3<Double> = .zero,
                power: SIMD3<Double> = SIMD3(repeating: 1), saturation: Double = 1,
                style: Style, inverse: Bool, behavior: VideoBehaviorVersion = .v1) throws {
        self.slope = slope
        self.offset = offset
        self.power = power
        self.saturation = saturation
        self.style = style
        self.inverse = inverse
        self.behavior = behavior
        try validate()
    }

    /// Evaluate finite Double RGB. Forward extended-range overflow saturates at Double's finite limits.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        let (r, g, b) = evaluateRGB((rgb.x, rgb.y, rgb.z), limit: Double.greatestFiniteMagnitude)
        return SIMD3(r, g, b)
    }

    /// Evaluate finite Float RGB with the same equations as Metal.
    public func evaluateFloat(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let (r, g, b) = evaluateRGB((rgb.x, rgb.y, rgb.z), limit: Float.greatestFiniteMagnitude)
        return SIMD3(r, g, b)
    }

    private func evaluateRGB<S: CurveScalar>(_ rgb: (S, S, S), limit: S) -> (S, S, S) {
        if inverse { return evaluateInverseRGB(rgb, limit: limit) }
        let r = applySOP(rgb.0, lane: 0, limit: limit)
        let g = applySOP(rgb.1, lane: 1, limit: limit)
        let b = applySOP(rgb.2, lane: 2, limit: limit)
        guard saturation != 1 else { return (r, g, b) }
        let scale = saturationScale(r, g, b, limit: limit)
        let (nr, ng, nb) = (r / scale, g / scale, b / scale)
        let gray = luma(nr, ng, nb)
        return (applySaturation(nr, gray: gray, scale: scale, limit: limit),
                applySaturation(ng, gray: gray, scale: scale, limit: limit),
                applySaturation(nb, gray: gray, scale: scale, limit: limit))
    }

    // ASC American Cinematographer Manual, “ASC Color Decision List”, Slope through Saturation.
    // Academy S-2014-006, ASC_CDL forward equations (4.29)–(4.30), with luma from SOP output.
    private func applySOP<S: CurveScalar>(_ sample: S, lane: Int, limit: S) -> S {
        switch behavior {
        case .v1, .v2:
            let zero = S(0)
            let scaled = slope[lane] == 1 ? sample : sample * S(slope[lane])
            let shifted = offset[lane] == 0 ? scaled : scaled + S(offset[lane])
            switch style {
            case .clamped:
                let one = S(1)
                // Keep an in-range unit-power sample bit-exact, including signed zero.
                if power[lane] == 1 {
                    return S.below(shifted, zero, { zero }, {
                        S.below(one, shifted, { one }, { shifted })
                    })
                }
                return S.power(S.clamp(shifted, zero, one), S(power[lane]))
            case .unclamped:
                let powered = power[lane] == 1 ? shifted : S.below(shifted, zero, { shifted }, {
                    // Keep the power base valid even on hardware that evaluates both branches.
                    S.power(S.maximum(shifted, zero), S(power[lane]))
                })
                return S.clamp(powered, S(0) - limit, limit)
            }
        }
    }

    private func saturationScale<S: CurveScalar>(_ r: S, _ g: S, _ b: S, limit: S) -> S {
        guard style == .unclamped else { return S(1) }
        // Leave room to subtract luma from a channel with the opposite sign near the finite limit.
        let peak = S.maximum(S.maximum(S.magnitude(r), S.magnitude(g)), S.magnitude(b))
        return S.below(limit / S(4), peak, { S(4) }, { S(1) })
    }

    private func luma<S: CurveScalar>(_ r: S, _ g: S, _ b: S) -> S {
        r * S(0.2126) + g * S(0.7152) + b * S(0.0722)
    }

    private func applySaturation<S: CurveScalar>(_ sample: S, gray: S, scale: S, limit: S) -> S {
        let value = gray + S(saturation) * (sample - gray)
        switch style {
        case .clamped: return S.clamp(value, S(0), S(1))
        case .unclamped: return S.clamp(value * scale, S(0) - limit, limit)
        }
    }

    // Academy CLF v3, “ASC_CDL”, Rev and RevNoClamp.
    private func evaluateInverseRGB<S: CurveScalar>(_ rgb: (S, S, S), limit: S) -> (S, S, S) {
        let (r, g, b) = (clampInverse(rgb.0), clampInverse(rgb.1), clampInverse(rgb.2))
        if saturation == 1 {
            return (undoSOP(r, lane: 0), undoSOP(g, lane: 1), undoSOP(b, lane: 2))
        }
        let scale = saturationScale(r, g, b, limit: limit)
        let (nr, ng, nb) = (r / scale, g / scale, b / scale)
        let gray = luma(nr, ng, nb)
        return (undoSOP(undoSaturation(nr, gray: gray, scale: scale), lane: 0),
                undoSOP(undoSaturation(ng, gray: gray, scale: scale), lane: 1),
                undoSOP(undoSaturation(nb, gray: gray, scale: scale), lane: 2))
    }

    private func clampInverse<S: CurveScalar>(_ sample: S) -> S {
        style == .clamped ? S.clamp(sample, S(0), S(1)) : sample
    }

    private func undoSaturation<S: CurveScalar>(_ sample: S, gray: S, scale: S) -> S {
        (gray + (sample - gray) / S(saturation)) * scale
    }

    private func undoSOP<S: CurveScalar>(_ sample: S, lane: Int) -> S {
        switch behavior {
        case .v1, .v2:
            let base = clampInverse(sample)
            let powered = power[lane] == 1 ? base : S.below(base, S(0), { base }, {
                S.power(S.maximum(base, S(0)), S(1 / power[lane]))
            })
            let shifted = offset[lane] == 0 ? powered : powered - S(offset[lane])
            return clampInverse(slope[lane] == 1 ? shifted : shifted / S(slope[lane]))
        }
    }

    private func metalSOP(lane: Int) -> String {
        let c = "cdlRGB[\(lane)]"
        let hasSlope = "cdlSteps & \(1 << lane)u"
        let hasOffset = "cdlSteps & \(1 << (3 + lane))u"
        let hasPower = "cdlSteps & \(1 << (6 + lane))u"
        let slope = "params[\(lane)]", offset = "params[\(3 + lane)]", power = "params[\(6 + lane)]"
        if inverse {
            let clamp = style == .clamped ? "\(c) = clamp(\(c), 0.f, 1.f);\n" : ""
            return clamp + """
                if (\(hasPower) && !(\(c) < 0.f)) \(c) = pow(max(\(c), 0.f), \(power));
                if (\(hasOffset)) \(c) -= \(offset);
                if (\(hasSlope)) \(c) /= \(slope);

                """ + clamp
        }
        let sop = """
            if (\(hasOffset)) \(c) = (\(hasSlope)) ? \(c) * \(slope) + \(offset) : \(c) + \(offset);
            else if (\(hasSlope)) \(c) *= \(slope);

            """
        switch style {
        case .clamped:
            return sop + """
                if (\(hasPower)) \(c) = pow(clamp(\(c), 0.f, 1.f), \(power));
                else \(c) = \(c) < 0.f ? 0.f : (1.f < \(c) ? 1.f : \(c));

                """
        case .unclamped:
            let limit = ShaderScalar(Double(Float.greatestFiniteMagnitude)).source
            return sop + """
                if (\(hasPower) && !(\(c) < 0.f)) \(c) = pow(max(\(c), 0.f), \(power));
                \(c) = clamp(\(c), -\(limit), \(limit));

                """
        }
    }
}

extension CDLParameters: AnalyticStage {
    package func validate() throws {
        for lane in 0..<3 {
            guard slope[lane] >= 0, Float(slope[lane]).isFinite,
                  Float(offset[lane]).isFinite, Float(power[lane]).isFinite,
                  Float(power[lane]) > 0 else {
                throw ColorError("CDL needs finite Float coefficients, nonnegative slope and positive power.")
            }
        }
        guard saturation >= 0, Float(saturation).isFinite else {
            throw ColorError("CDL needs finite nonnegative saturation in Float.")
        }
        if inverse {
            guard Float(saturation) > 0, (0..<3).allSatisfy({
                Float(slope[$0]) > 0 && Float(1 / power[$0]).isFinite
            }) else {
                throw ColorError("Inverse CDL needs positive Float slope and saturation and finite reciprocal power.")
            }
        }
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        typealias S = ShaderScalar
        let limit = S(Double(Float.greatestFiniteMagnitude))
        // Test identities in Double so a value that rounds to zero or one in Float still takes its own path.
        let saturationStep = 1 << 9
        var steps = saturation == 1 ? 0 : saturationStep
        for lane in 0..<3 {
            if slope[lane] != 1 { steps |= 1 << lane }
            if offset[lane] != 0 { steps |= 1 << (3 + lane) }
            if power[lane] != 1 { steps |= 1 << (6 + lane) }
        }

        let sop = (0..<3).map { metalSOP(lane: $0) }.joined()
        let rgb = (0..<3).map { S("cdlRGB[\($0)]") }
        let input = inverse && style == .clamped ? "clamp(v.xyz, 0.f, 1.f)" : "v.xyz"
        let scale = saturationScale(rgb[0], rgb[1], rgb[2], limit: limit)
        let normalized = rgb.map { $0 / S("cdlScale") }
        let gray = luma(normalized[0], normalized[1], normalized[2])
        let channels = normalized.map { sample -> String in
            let luma = S("cdlGray"), scale = S("cdlScale"), sat = S("params[9]")
            if inverse { return ((luma + (sample - luma) / sat) * scale).source }
            let value = luma + sat * (sample - luma)
            if style == .clamped { return S.clamp(value, S(0), S(1)).source }
            return S.clamp(value * scale, S(0) - limit, limit).source
        }
        var source = """
            { device const float* params = curves + \(base);
              uint cdlSteps = uint(params[10]);
              float3 cdlRGB = \(input);

            """
        if !inverse { source += sop }
        source += """
            if (cdlSteps & \(saturationStep)u) {
                float cdlScale = \(scale.source);
                float cdlGray = \(gray.source);
                cdlRGB = float3(\(channels.joined(separator: ", ")));
            }

            """
        if inverse { source += sop }
        source += "v.xyz = cdlRGB;\n}\n"

        let exponents = (0..<3).map { inverse ? 1 / power[$0] : power[$0] }
        let coefficients = [slope.x, slope.y, slope.z, offset.x, offset.y, offset.z]
            + exponents + [saturation, Double(steps)]
        return (source, coefficients.map(Float.init))
    }
}

/// An inline correction and its XML metadata.
public struct CDLCorrection: Hashable, Sendable {
    public let parameters: CDLParameters
    public let id: String?
    public let descriptions: [String]
    public let sopDescriptions: [String]
    public let satDescriptions: [String]
    public let decisionDescriptions: [String]

    public init(parameters: CDLParameters, id: String? = nil, descriptions: [String] = [],
                sopDescriptions: [String] = [], satDescriptions: [String] = [], decisionDescriptions: [String] = []) {
        self.parameters = parameters
        self.id = id
        self.descriptions = descriptions
        self.sopDescriptions = sopDescriptions
        self.satDescriptions = satDescriptions
        self.decisionDescriptions = decisionDescriptions
    }
}

/// ASC CDL XML interchange for inline corrections. Style and behavior are evaluation choices supplied
/// by the caller when reading, since the XML stores the correction coefficients and metadata.
public struct CDLDocument: Hashable, Sendable {
    public enum Kind: String, Hashable, Sendable {
        case cdl = "ColorDecisionList"
        case cc = "ColorCorrection"
        case ccc = "ColorCorrectionCollection"
    }

    public static let maximumBytes = 4 * 1024 * 1024
    public static let maximumCorrections = 4096
    fileprivate static let maximumElements = maximumCorrections * 16
    fileprivate static let namespace = "urn:ASC:CDL:v1.2"

    public let kind: Kind
    public let corrections: [CDLCorrection]
    public let descriptions: [String]

    public init(kind: Kind, corrections: [CDLCorrection], descriptions: [String] = []) throws {
        guard let first = corrections.first, corrections.count <= Self.maximumCorrections,
              corrections.allSatisfy({ $0.parameters.style == first.parameters.style &&
                  $0.parameters.behavior == first.parameters.behavior }),
              kind != .cc || (corrections.count == 1 && descriptions.isEmpty),
              kind == .cdl || corrections.allSatisfy({ $0.decisionDescriptions.isEmpty }) else {
            throw ColorError("CDL corrections or descriptions do not fit the XML document kind.")
        }
        // ASC CDL XML describes the forward correction only; it has no field for an inverse direction.
        guard corrections.allSatisfy({ !$0.parameters.inverse }) else {
            throw ColorError("CDL XML holds forward corrections only.")
        }
        var ids = Set<String>()
        for correction in corrections {
            if let id = correction.id, !ids.insert(id).inserted {
                throw ColorError("Duplicate CDL correction ID.")
            }
        }
        self.kind = kind
        self.corrections = corrections
        self.descriptions = descriptions
    }

    public static func read(_ data: Data, style: CDLParameters.Style,
                            behavior: VideoBehaviorVersion = .v1) throws -> Self {
        guard data.count <= maximumBytes, !data.contains(0),
              String(data: data, encoding: .utf8) != nil,
              data.range(of: Data("<!DOCTYPE".utf8)) == nil else {
            throw ColorError("CDL XML must be bounded UTF-8 without a document type declaration.")
        }
        let parser = XMLParser(data: data)
        let reader = CDLXMLReader(style: style, behavior: behavior)
        parser.shouldProcessNamespaces = true
        parser.shouldResolveExternalEntities = false
        parser.externalEntityResolvingPolicy = .never
        parser.delegate = reader
        let parsed = parser.parse()
        if let error = reader.failure { throw error }
        guard parsed, let kind = reader.kind else { throw ColorError("Malformed CDL XML.") }
        return try Self(kind: kind, corrections: reader.corrections, descriptions: reader.descriptions)
    }

    public func xmlData() throws -> Data {
        var writer = CDLXMLWriter()
        try writer.append("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
        let namespace = " xmlns=\"\(Self.namespace)\""
        if kind != .cc {
            try writer.open(kind.rawValue, attributes: namespace)
            try writer.writeDescriptions(descriptions)
        }
        for correction in corrections {
            if kind == .cdl {
                try writer.open("ColorDecision")
                try writer.writeDescriptions(correction.decisionDescriptions)
            }
            try writer.writeCorrection(correction, attributes: kind == .cc ? namespace : "")
            if kind == .cdl { try writer.append("</ColorDecision>\n") }
        }
        if kind != .cc { try writer.append("</\(kind.rawValue)>\n") }
        return writer.data
    }
}

private final class CDLXMLReader: NSObject, XMLParserDelegate {
    private enum Tag: String {
        case list = "ColorDecisionList", collection = "ColorCorrectionCollection"
        case decision = "ColorDecision", correction = "ColorCorrection"
        case sop = "SOPNode", sat = "SatNode"
        case slope = "Slope", offset = "Offset", power = "Power", saturation = "Saturation"
        case description = "Description"

        func allows(_ child: Self) -> Bool {
            if child == .description {
                return [.list, .collection, .decision, .correction, .sop, .sat].contains(self)
            }
            switch self {
            case .list: return child == .decision
            case .decision, .collection: return child == .correction
            case .correction: return child == .sop || child == .sat
            case .sop: return [.slope, .offset, .power].contains(child)
            case .sat: return child == .saturation
            default: return false
            }
        }

        var holdsText: Bool {
            [.slope, .offset, .power, .saturation, .description].contains(self)
        }
    }

    private struct Frame {
        let tag: Tag
        var children = Set<Tag>()
    }

    let style: CDLParameters.Style
    let behavior: VideoBehaviorVersion
    var failure: ColorError?
    var kind: CDLDocument.Kind?
    var corrections = [CDLCorrection]()
    var descriptions = [String]()
    private var stack = [Frame]()
    private var namespace: String?
    private var elements = 0
    private var text = ""
    private var id: String?
    private var numbers = [Tag: [Double]]()
    private var scopedDescriptions = [Tag: [String]]()

    init(style: CDLParameters.Style, behavior: VideoBehaviorVersion) {
        self.style = style
        self.behavior = behavior
    }

    func parser(_ parser: XMLParser, didStartElement name: String, namespaceURI: String?,
                qualifiedName: String?, attributes: [String: String]) {
        let uri = namespaceURI ?? ""
        guard elements < CDLDocument.maximumElements, stack.count < 5,
              uri.isEmpty || uri == CDLDocument.namespace,
              let tag = Tag(rawValue: name == "SATNode" ? "SatNode" : name) else {
            reject(parser, "Unsupported or oversized CDL XML structure.")
            return
        }
        if let parent = stack.last {
            guard uri == namespace, parent.tag.allows(tag) else {
                reject(parser, "Unexpected CDL XML element.")
                return
            }
            let repeatable = tag == .description || tag == .decision ||
                (tag == .correction && parent.tag == .collection)
            guard repeatable || stack[stack.count - 1].children.insert(tag).inserted else {
                reject(parser, "Duplicate CDL XML element.")
                return
            }
        } else {
            guard kind == nil, let root = CDLDocument.Kind(rawValue: name) else {
                reject(parser, "Invalid CDL XML root.")
                return
            }
            kind = root
            namespace = uri
        }
        if tag == .correction {
            guard corrections.count < CDLDocument.maximumCorrections else {
                reject(parser, "Too many CDL corrections.")
                return
            }
            id = attributes["id"]
            numbers.removeAll(keepingCapacity: true)
        }
        elements += 1
        stack.append(Frame(tag: tag))
        text = ""
    }

    func parser(_ parser: XMLParser, foundCharacters string: String) {
        if stack.last?.tag.holdsText == true {
            text += string
        } else if !string.utf8.allSatisfy(Self.isSpace) {
            reject(parser, "Unexpected text in CDL XML.")
        }
    }

    func parser(_ parser: XMLParser, foundCDATA data: Data) {
        guard let string = String(data: data, encoding: .utf8) else {
            reject(parser, "Invalid CDL XML text.")
            return
        }
        self.parser(parser, foundCharacters: string)
    }

    func parser(_ parser: XMLParser, didEndElement name: String, namespaceURI: String?,
                qualifiedName: String?) {
        guard failure == nil, let frame = stack.popLast() else { return }
        switch frame.tag {
        case .description:
            if let parent = stack.last?.tag {
                if parent == .list || parent == .collection {
                    descriptions.append(text)
                } else {
                    scopedDescriptions[parent, default: []].append(text)
                }
            }
        case .slope, .offset, .power, .saturation:
            let count = frame.tag == .saturation ? 1 : 3
            // Leave room for one extra token so trailing XML whitespace never becomes an unsplit remainder.
            let tokens = text.utf8.split(maxSplits: count + 1, whereSeparator: Self.isSpace)
            let values = tokens.prefix(count).compactMap { token -> Double? in
                guard token.allSatisfy({ (48...57).contains($0) || [43, 45, 46, 69, 101].contains($0) }) else {
                    return nil
                }
                return Double(String(decoding: token, as: UTF8.self))
            }
            guard tokens.count == count, values.count == count else {
                reject(parser, "Invalid CDL value count or numeric text.")
                return
            }
            numbers[frame.tag] = values
        case .correction:
            do {
                guard let slope = numbers[.slope], let offset = numbers[.offset],
                      let power = numbers[.power], let saturation = numbers[.saturation]?.first else {
                    throw ColorError("CDL correction needs Slope, Offset, Power and Saturation.")
                }
                let parameters = try CDLParameters(slope: SIMD3(slope), offset: SIMD3(offset),
                                                   power: SIMD3(power), saturation: saturation,
                                                   style: style, behavior: behavior)
                corrections.append(CDLCorrection(
                    parameters: parameters, id: id,
                    descriptions: scopedDescriptions.removeValue(forKey: .correction) ?? [],
                    sopDescriptions: scopedDescriptions.removeValue(forKey: .sop) ?? [],
                    satDescriptions: scopedDescriptions.removeValue(forKey: .sat) ?? []))
            } catch {
                reject(parser, error.localizedDescription)
            }
        case .decision:
            guard frame.children.contains(.correction), let correction = corrections.popLast() else {
                reject(parser, "A color decision needs an inline correction.")
                return
            }
            corrections.append(CDLCorrection(
                parameters: correction.parameters, id: correction.id, descriptions: correction.descriptions,
                sopDescriptions: correction.sopDescriptions, satDescriptions: correction.satDescriptions,
                decisionDescriptions: scopedDescriptions.removeValue(forKey: .decision) ?? []))
        default: break
        }
        text = ""
    }

    private func reject(_ parser: XMLParser, _ message: String) {
        if failure == nil { failure = ColorError(message) }
        parser.abortParsing()
    }

    private static func isSpace(_ byte: UInt8) -> Bool {
        byte == 0x20 || byte == 0x09 || byte == 0x0A || byte == 0x0D
    }
}

private struct CDLXMLWriter {
    private(set) var data = Data()
    private var elements = 0

    mutating func append(_ text: String) throws {
        guard text.utf8.count <= CDLDocument.maximumBytes - data.count else {
            throw ColorError("CDL XML exceeds the byte limit.")
        }
        data.append(contentsOf: text.utf8)
    }

    mutating func open(_ tag: String, attributes: String = "", id: String? = nil) throws {
        guard elements < CDLDocument.maximumElements else {
            throw ColorError("CDL XML exceeds the element limit.")
        }
        elements += 1
        try append("<\(tag)\(attributes)")
        if let id {
            try append(" id=\"")
            try escape(id)
            try append("\"")
        }
        try append(">")
    }

    mutating func writeDescriptions(_ descriptions: [String]) throws {
        for description in descriptions {
            try open("Description")
            try escape(description)
            try append("</Description>\n")
        }
    }

    mutating func writeCorrection(_ correction: CDLCorrection, attributes: String) throws {
        try open("ColorCorrection", attributes: attributes, id: correction.id)
        try writeDescriptions(correction.descriptions)
        try open("SOPNode")
        try writeDescriptions(correction.sopDescriptions)
        let parameters = correction.parameters
        for (tag, values) in [("Slope", parameters.slope), ("Offset", parameters.offset),
                              ("Power", parameters.power)] {
            try open(tag)
            try append("\(values.x) \(values.y) \(values.z)</\(tag)>\n")
        }
        try append("</SOPNode>\n")
        try open("SatNode")
        try writeDescriptions(correction.satDescriptions)
        try open("Saturation")
        try append("\(parameters.saturation)</Saturation>\n</SatNode>\n</ColorCorrection>\n")
    }

    private mutating func escape(_ text: String) throws {
        for scalar in text.unicodeScalars {
            switch scalar.value {
            case 9: try append("&#9;")
            case 10: try append("&#10;")
            case 13: try append("&#13;")
            case 34: try append("&quot;")
            case 38: try append("&amp;")
            case 60: try append("&lt;")
            case 62: try append("&gt;")
            case 0x20...0xD7FF, 0xE000...0xFFFD, 0x10000...0x10FFFF: try append(String(scalar))
            default: throw ColorError("CDL metadata contains a character XML cannot represent.")
            }
        }
    }
}
