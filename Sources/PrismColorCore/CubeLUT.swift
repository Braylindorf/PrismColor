import Foundation

/// Straight RGB lookup data in Cube LUT Specification 1.0 order (§§5–7),
/// with stage ranges and shaper-first composition from the DaVinci Resolve LUT developer documentation.
/// See https://github.com/thatcherfreeman/resolve-scripts/blob/main/Documentation/lut_documentation.txt (§§1–4).
public struct CubeLUT: Hashable, Sendable {
    /// Allows a maximum-size combined table in round-trip Float32 decimal while bounding text input.
    public static let maximumFileBytes = 128 * 1024 * 1024
    public static let shaperSizes = 2...65_536
    public static let gridSizes = 2...129
    private static let maximumLineBytes = 250

    public struct Table: Hashable, Sendable {
        public let domainMin: SIMD3<Float>
        public let domainMax: SIMD3<Float>
        public let samples: [SIMD3<Float>]

        public init(samples: [SIMD3<Float>], domainMin: SIMD3<Float> = .zero,
                    domainMax: SIMD3<Float> = SIMD3(repeating: 1)) throws {
            guard CubeLUT.validDomain(domainMin, domainMax) else { throw Issue.invalidDomain }
            guard samples.allSatisfy({ value in (0..<3).allSatisfy { value[$0].isFinite } }) else {
                throw Issue.invalidSample
            }
            self.init(validated: samples, domainMin: domainMin, domainMax: domainMax)
        }

        fileprivate init(validated samples: [SIMD3<Float>], domainMin: SIMD3<Float>, domainMax: SIMD3<Float>) {
            self.samples = samples
            self.domainMin = domainMin
            self.domainMax = domainMax
        }

        fileprivate var hasUniformDomain: Bool {
            // A scalar range must preserve each channel's bits, including the sign of zero.
            domainMin.x.bitPattern == domainMin.y.bitPattern && domainMin.x.bitPattern == domainMin.z.bitPattern
                && domainMax.x.bitPattern == domainMax.y.bitPattern && domainMax.x.bitPattern == domainMax.z.bitPattern
        }
    }

    public struct Cube: Hashable, Sendable {
        public let gridSize: Int
        /// RGB samples at index r + N * (g + N * b), with N equal to gridSize.
        public let table: Table

        public init(gridSize: Int, table: Table) throws {
            guard CubeLUT.gridSizes.contains(gridSize) else { throw Issue.invalidParameters("LUT_3D_SIZE") }
            let expected = gridSize * gridSize * gridSize
            guard table.samples.count == expected else {
                throw Issue.wrongSampleCount(expected: expected, actual: table.samples.count)
            }
            self.init(validated: gridSize, table: table)
        }

        fileprivate init(validated gridSize: Int, table: Table) {
            self.gridSize = gridSize
            self.table = table
        }
    }

    public enum Issue: Error, Equatable, Sendable {
        case fileTooLarge
        case lineTooLong
        case invalidText
        case unknownKeyword(String)
        case duplicateKeyword(String)
        case misplacedKeyword(String)
        case invalidParameters(String)
        case conflictingDomain(String)
        case rangeWithoutTable(String)
        case missingSize
        case invalidDomain
        case invalidSample
        case wrongSampleCount(expected: Int, actual: Int)
        case unrepresentableCubeDomain
    }

    public struct ParseError: Error, Equatable, Sendable {
        /// One-based physical line. Missing rows point to the line after the last physical line.
        /// A file exceeding the byte cap is reported at line one.
        public let line: Int
        public let issue: Issue

        public init(line: Int, issue: Issue) {
            self.line = line
            self.issue = issue
        }
    }

    public let title: String?
    /// Equally spaced knots of three independent 1D curves.
    public let shaper: Table?
    public let cube: Cube?

    public init(title: String? = nil, shaper: Table? = nil, cube: Cube? = nil) throws {
        guard shaper != nil || cube != nil else { throw Issue.missingSize }
        if let title, !Self.validTitle(title.utf8) { throw Issue.invalidParameters("TITLE") }
        if let shaper, !Self.shaperSizes.contains(shaper.samples.count) {
            throw Issue.invalidParameters("LUT_1D_SIZE")
        }
        if shaper != nil, let cube, !cube.table.hasUniformDomain { throw Issue.unrepresentableCubeDomain }
        self.init(validated: title, shaper: shaper, cube: cube)
    }

    private init(validated title: String?, shaper: Table?, cube: Cube?) {
        self.title = title
        self.shaper = shaper
        self.cube = cube
    }

    public init(data: Data) throws {
        guard data.count <= Self.maximumFileBytes else { throw ParseError(line: 1, issue: .fileTooLarge) }
        self = try data.withUnsafeBytes { try Self.parse($0.bindMemory(to: UInt8.self)) }
    }

    public init(text: String) throws {
        guard text.utf8.count <= Self.maximumFileBytes else { throw ParseError(line: 1, issue: .fileTooLarge) }
        var text = text
        self = try text.withUTF8 { try Self.parse($0) }
    }

    /// Emits ASCII with LF endings and Swift's locale-independent round-trip Float32 decimal.
    /// Both tables' headers precede the data, and shaper samples precede cube samples.
    public func encodedText() -> String {
        var result = ""
        if let title { result += "TITLE \"\(title)\"\n" }
        if let shaper { result += "LUT_1D_SIZE \(shaper.samples.count)\n" }
        if let cube { result += "LUT_3D_SIZE \(cube.gridSize)\n" }
        if let shaper, let cube {
            if shaper.hasUniformDomain {
                result += "LUT_1D_INPUT_RANGE \(shaper.domainMin.x) \(shaper.domainMax.x)\n"
            } else {
                result += Self.domainText(shaper)
            }
            result += "LUT_3D_INPUT_RANGE \(cube.table.domainMin.x) \(cube.table.domainMax.x)\n"
        } else if let table = shaper ?? cube?.table {
            result += Self.domainText(table)
        }
        if let shaper {
            for sample in shaper.samples { result += Self.rowText(sample) }
        }
        if let cube {
            for sample in cube.table.samples { result += Self.rowText(sample) }
        }
        return result
    }

    public func encodedData() -> Data { Data(encodedText().utf8) }

    private static func domainText(_ table: Table) -> String {
        "DOMAIN_MIN " + rowText(table.domainMin) + "DOMAIN_MAX " + rowText(table.domainMax)
    }

    private static func rowText(_ rgb: SIMD3<Float>) -> String { "\(rgb.x) \(rgb.y) \(rgb.z)\n" }

    private static func validDomain(_ min: SIMD3<Float>, _ max: SIMD3<Float>) -> Bool {
        (0..<3).allSatisfy { min[$0].isFinite && max[$0].isFinite && min[$0] < max[$0] }
    }

    private static func validTitle(_ bytes: some Collection<UInt8>) -> Bool {
        bytes.count <= maximumLineBytes - 8 && bytes.allSatisfy { (32...126).contains($0) && $0 != 34 }
    }

    private enum Keyword: String {
        case title = "TITLE"
        case min = "DOMAIN_MIN"
        case max = "DOMAIN_MAX"
        case shaperSize = "LUT_1D_SIZE"
        case cubeSize = "LUT_3D_SIZE"
        case shaperRange = "LUT_1D_INPUT_RANGE"
        case cubeRange = "LUT_3D_INPUT_RANGE"
    }

    private typealias Domain = (min: SIMD3<Float>, max: SIMD3<Float>)
    private typealias Bytes = Slice<UnsafeBufferPointer<UInt8>>

    private struct Header {
        var lines: [Keyword: Int] = [:]
        var title: String?
        var shaperSize = 0
        var cubeSize = 0
        var domain: Domain = (.zero, SIMD3(repeating: 1))
        var shaperRange: Domain?
        var cubeRange: Domain?

        var rowCount: Int { shaperSize + cubeSize * cubeSize * cubeSize }
        var shaperDomain: Domain { shaperRange ?? domain }
        var cubeDomain: Domain {
            cubeRange ?? (shaperSize == 0 ? domain : (.zero, SIMD3(repeating: 1)))
        }

        mutating func read(_ keyword: Keyword, arguments: Bytes, line: Int) throws {
            let name = keyword.rawValue
            guard lines[keyword] == nil else { throw ParseError(line: line, issue: .duplicateKeyword(name)) }
            lines[keyword] = line

            if keyword == .title {
                let value = arguments.dropFirst().dropLast()
                guard arguments.count >= 2, arguments.first == 34, arguments.last == 34, validTitle(value) else {
                    throw ParseError(line: line, issue: .invalidParameters(name))
                }
                title = String(decoding: value, as: UTF8.self)
                return
            }

            let values = arguments.split(whereSeparator: isSpace)
            switch keyword {
            case .title:
                break
            case .shaperSize, .cubeSize:
                let limits = keyword == .shaperSize ? shaperSizes : gridSizes
                guard values.count == 1, let token = values.first,
                      let size = Int(String(decoding: token, as: UTF8.self)), limits.contains(size) else {
                    throw ParseError(line: line, issue: .invalidParameters(name))
                }
                if keyword == .shaperSize { shaperSize = size } else { cubeSize = size }
            case .min, .max:
                guard let rgb = triple(values) else { throw ParseError(line: line, issue: .invalidParameters(name)) }
                if keyword == .min { domain.min = rgb } else { domain.max = rgb }
            case .shaperRange, .cubeRange:
                guard values.count == 2, let min = number(values[0]), let max = number(values[1]) else {
                    throw ParseError(line: line, issue: .invalidParameters(name))
                }
                guard min < max else { throw ParseError(line: line, issue: .invalidDomain) }
                let range = (SIMD3(repeating: min), SIMD3(repeating: max))
                if keyword == .shaperRange { shaperRange = range } else { cubeRange = range }
            }
        }

        func validate(at line: Int) throws {
            for (keyword, size) in [(Keyword.shaperRange, shaperSize), (.cubeRange, cubeSize)] where size == 0 {
                if let rangeLine = lines[keyword] {
                    throw ParseError(line: rangeLine, issue: .rangeWithoutTable(keyword.rawValue))
                }
            }
            guard rowCount > 0 else { throw ParseError(line: line, issue: .missingSize) }
            let domainLine = max(lines[.min] ?? 0, lines[.max] ?? 0)
            let firstRange = shaperSize > 0 ? Keyword.shaperRange : .cubeRange
            if domainLine > 0, let rangeLine = lines[firstRange] {
                throw ParseError(line: max(domainLine, rangeLine), issue: .conflictingDomain(firstRange.rawValue))
            }
            guard validDomain(domain.min, domain.max) else {
                throw ParseError(line: domainLine, issue: .invalidDomain)
            }
        }
    }

    private static func parse(_ bytes: UnsafeBufferPointer<UInt8>) throws -> CubeLUT {
        var header = Header()
        var shaperRows: [SIMD3<Float>] = []
        var cubeRows: [SIMD3<Float>] = []
        var line = 0
        var cursor = bytes.starts(with: [0xEF, 0xBB, 0xBF]) ? 3 : 0
        while cursor < bytes.count {
            line += 1
            let start = cursor
            while cursor < bytes.count, bytes[cursor] != 10 {
                // Leave room for the optional CR in CRLF.
                guard cursor - start <= maximumLineBytes else { throw ParseError(line: line, issue: .lineTooLong) }
                cursor += 1
            }
            var end = cursor
            if cursor < bytes.count {
                if end > start, bytes[end - 1] == 13 { end -= 1 }
                cursor += 1
            }
            let raw = bytes[start..<end]
            guard raw.count <= maximumLineBytes else { throw ParseError(line: line, issue: .lineTooLong) }
            guard raw.allSatisfy({ $0 == 9 || (32...126).contains($0) }) else {
                throw ParseError(line: line, issue: .invalidText)
            }
            let content = raw.drop(while: isSpace)
            guard let first = content.first, first != 35 else { continue }
            let rowCount = shaperRows.count + cubeRows.count
            if (65...90).contains(first) || (97...122).contains(first) {
                let word = content.prefix(while: { !isSpace($0) })
                let token = String(decoding: word, as: UTF8.self)
                if let keyword = Keyword(rawValue: token) {
                    guard rowCount == 0 else { throw ParseError(line: line, issue: .misplacedKeyword(token)) }
                    let arguments = content.dropFirst(word.count).drop(while: isSpace)
                    let end = arguments.lastIndex(where: { !isSpace($0) }).map { $0 + 1 } ?? arguments.startIndex
                    try header.read(keyword, arguments: arguments[..<end], line: line)
                    continue
                }
                // Treat bare nonfinite numbers as invalid samples.
                guard Float(token)?.isFinite == false else {
                    throw ParseError(line: line, issue: .unknownKeyword(token))
                }
            }
            if rowCount == 0 { try header.validate(at: line) }
            guard rowCount < header.rowCount else {
                throw ParseError(line: line, issue: .wrongSampleCount(expected: header.rowCount, actual: rowCount + 1))
            }
            guard let rgb = triple(content.split(whereSeparator: isSpace)) else {
                throw ParseError(line: line, issue: .invalidSample)
            }
            // Grow only for validated rows actually present in the file.
            if rowCount < header.shaperSize { shaperRows.append(rgb) } else { cubeRows.append(rgb) }
        }
        let rowCount = shaperRows.count + cubeRows.count
        if rowCount == 0 { try header.validate(at: line + 1) }
        guard rowCount == header.rowCount else {
            throw ParseError(line: line + 1, issue: .wrongSampleCount(expected: header.rowCount, actual: rowCount))
        }

        let shaper = shaperRows.isEmpty ? nil : Table(validated: shaperRows, domainMin: header.shaperDomain.min,
                                                       domainMax: header.shaperDomain.max)
        let cube = cubeRows.isEmpty ? nil : Cube(validated: header.cubeSize,
            table: Table(validated: cubeRows, domainMin: header.cubeDomain.min, domainMax: header.cubeDomain.max))
        return CubeLUT(validated: header.title, shaper: shaper, cube: cube)
    }

    private static func isSpace(_ byte: UInt8) -> Bool { byte == 32 || byte == 9 }

    private static func triple(_ values: [Bytes]) -> SIMD3<Float>? {
        guard values.count == 3, let red = number(values[0]), let green = number(values[1]),
              let blue = number(values[2]) else { return nil }
        return SIMD3(red, green, blue)
    }

    private static func number(_ bytes: Bytes) -> Float? {
        // Restrict Swift's number parser to the Cube decimal alphabet.
        guard bytes.allSatisfy({ (48...57).contains($0) || $0 == 43 || $0 == 45 || $0 == 46 || $0 == 69 || $0 == 101 }),
              let value = Float(String(decoding: bytes, as: UTF8.self)), value.isFinite else { return nil }
        return value
    }
}
