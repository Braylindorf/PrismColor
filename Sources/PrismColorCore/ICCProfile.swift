import CryptoKit
import Foundation

/// ICC.1 curveType and parametricCurveType, retaining table entries in their original precision.
public enum ToneCurve: Equatable, Sendable {
    case identity
    case gamma(Double)
    case sampled([UInt16])
    case parametric(ParametricCurve)
}

struct ICCView: Sendable {
    let data: Data.SubSequence
    var count: Int { data.count }
    func require(_ offset: Int, _ length: Int) throws {
        guard offset >= 0, length >= 0, offset <= count, length <= count - offset else {
            throw ColorError("ICC field at offset \(offset) with length \(length) exceeds \(count) bytes.", reason: .invalidICC)
        }
    }
    func byte(_ i: Int) -> Int { Int(data[data.startIndex + i]) }
    func u16(_ i: Int) -> Int { byte(i) << 8 | byte(i + 1) }
    func u32(_ i: Int) -> Int { u16(i) << 16 | u16(i + 2) }
    func fixed(_ i: Int) -> Double { Double(Int32(bitPattern: UInt32(u32(i)))) / 65536 }
    func slice(_ i: Int, _ n: Int) -> ICCView { ICCView(data: data[(data.startIndex + i)..<(data.startIndex + i + n)]) }
    func sig(_ i: Int) -> String { String(decoding: slice(i, 4).data, as: UTF8.self) }
    func xyz() throws -> XYZ {
        try require(0, 20)
        guard sig(0) == "XYZ " else { throw ColorError("Expected an XYZ tag.", reason: .invalidICC) }
        return [fixed(8), fixed(12), fixed(16)]
    }
    func text() throws -> String? {
        switch sig(0) {
        case "text": return String(decoding: data.dropFirst(8).prefix(while: { $0 != 0 }), as: UTF8.self)
        case "desc":
            try require(8, 4)
            let n = u32(8)
            try require(12, n)
            return String(decoding: slice(12, n).data.prefix(while: { $0 != 0 }), as: UTF8.self)
        case "mluc":
            try require(8, 8)
            let n = u32(8)
            let stride = u32(12)
            guard stride == 12 else { throw ColorError("Invalid mluc record size.", reason: .invalidICC) }
            try require(16, n * stride)
            var first: String?
            var english: String?
            for i in 0..<n {
                let record = 16 + i * stride
                let length = u32(record + 4)
                let offset = u32(record + 8)
                try require(offset, length)
                guard length.isMultiple(of: 2), offset >= 16 + n * stride else {
                    throw ColorError("Invalid mluc string range.", reason: .invalidICC)
                }
                if sig(record) == "enUS", english == nil {
                    english = String(data: slice(offset, length).data, encoding: .utf16BigEndian)
                }
                if i == 0 { first = String(data: slice(offset, length).data, encoding: .utf16BigEndian) }
            }
            return english ?? first
        default: return nil
        }
    }
    func curve() throws -> ToneCurve {
        try require(8, 4)
        switch sig(0) {
        case "curv":
            let n = u32(8)
            try require(12, 2 * n)
            switch n {
            case 0: return .identity
            case 1: return .gamma(Double(u16(12)) / 256)
            default: return .sampled((0..<n).map { UInt16(u16(12 + 2 * $0)) })
            }
        case "para":
            let type = u16(8)
            let counts = [1, 3, 4, 5, 7]
            guard counts.indices.contains(type) else { throw ColorError("Unknown ICC curve type \(type).", reason: .invalidICC) }
            try require(12, 4 * counts[type])
            return .parametric(
                try ParametricCurve(type: type, parameters: (0..<counts[type]).map { fixed(12 + 4 * $0) }))
        default: throw ColorError("Unsupported tone curve signature \(sig(0)).", reason: .invalidICC)
        }
    }
}

/// Nonconforming metadata that can be inspected without reading outside a tag.
public enum ICCIssue: Hashable, Sendable {
    case unalignedTag(String, Int)
    case duplicateTag(String)
    case unknownRenderingIntent(UInt32)
}

/// Immutable exact payload. Header sizes bound inspection; trailing bytes still participate in identity.
public struct ICCProfile: Hashable, Sendable {
    public let bytes: Data
    public let digest: String
    let tags: [String: ICCView]
    public let version: UInt32
    public let deviceClass: ProfileDeviceClass
    public let dataColorSpace, pcs: String
    public var colorModel: ProfileColorModel { .init(iccSignature: dataColorSpace) }
    public let issues: [ICCIssue]
    public let intent: RenderingIntent?
    public let tagSignatures: Set<String>
    public var deviceToPCSTags: Set<String> { tagSignatures.intersection(["A2B0", "A2B1", "A2B2"]) }
    public var pcsToDeviceTags: Set<String> { tagSignatures.intersection(["B2A0", "B2A1", "B2A2"]) }
    public let description, copyright: String?
    public let whitePoint, luminance: XYZ?
    /// Row-major signed 15.16 matrix values.
    public let chad: [Double]?
    public let cicp: SIMD4<UInt8>?
    public let colorants: [String: XYZ]
    public let toneCurves: [String: ToneCurve]

    public init(bytes: Data) throws {
        let view = ICCView(data: bytes)
        try view.require(0, 132)
        guard view.sig(36) == "acsp" else { throw ColorError("Missing ICC acsp signature.", reason: .invalidICC) }
        let size = view.u32(0)
        try view.require(0, size)
        let profile = view.slice(0, size)
        try profile.require(0, 132)
        let count = profile.u32(128)
        let end = 132 + count * 12
        try profile.require(132, count * 12)
        guard count <= 65536 else { throw ColorError("ICC tag count exceeds the inspection limit.", reason: .invalidICC) }
        var issues = [ICCIssue]()
        var tags = [String: ICCView]()
        var ranges = Set<Range<Int>>()
        for i in 0..<count {
            let row = 132 + i * 12
            let name = profile.sig(row)
            let start = profile.u32(row + 4)
            let length = profile.u32(row + 8)
            try profile.require(start, length)
            guard start >= end, length >= 8 else {
                throw ColorError("Invalid ICC tag \(name) at \(start).", reason: .invalidICC)
            }
            if !start.isMultiple(of: 4) { issues.append(.unalignedTag(name, start)) }
            if tags[name] == nil {
                tags[name] = profile.slice(start, length)
            } else {
                issues.append(.duplicateTag(name))
            }
            ranges.insert(start..<start + length)
        }
        var previousEnd = end
        for range in ranges.sorted(by: { $0.lowerBound < $1.lowerBound }) {
            guard range.lowerBound >= previousEnd else { throw ColorError("Overlapping ICC tags.", reason: .invalidICC) }
            previousEnd = range.upperBound
        }
        version = UInt32(profile.u32(8))
        deviceClass = ProfileDeviceClass(rawValue: profile.sig(12)) ?? .unknown
        dataColorSpace = profile.sig(16)
        pcs = profile.sig(20)
        let rawIntent = UInt32(profile.u32(64))
        intent = RenderingIntent(rawValue: rawIntent)
        if intent == nil { issues.append(.unknownRenderingIntent(rawIntent)) }
        self.issues = issues
        self.tags = tags
        tagSignatures = Set(tags.keys)
        description = try tags["desc"]?.text()
        copyright = try tags["cprt"]?.text()
        whitePoint = try tags["wtpt"]?.xyz()
        luminance = try tags["lumi"]?.xyz()
        if let tag = tags["chad"] {
            try tag.require(0, 44)
            guard tag.sig(0) == "sf32" else { throw ColorError("Invalid chad type.", reason: .invalidICC) }
            chad = (0..<9).map { tag.fixed(8 + 4 * $0) }
        } else {
            chad = nil
        }
        if let tag = tags["cicp"] {
            try tag.require(0, 12)
            guard tag.sig(0) == "cicp" else { throw ColorError("Invalid cicp type.", reason: .invalidICC) }
            cicp = SIMD4(UInt8(tag.byte(8)), UInt8(tag.byte(9)), UInt8(tag.byte(10)), UInt8(tag.byte(11)))
        } else {
            cicp = nil
        }
        colorants = try tags.filter { ["rXYZ", "gXYZ", "bXYZ"].contains($0.key) }.mapValues { try $0.xyz() }
        toneCurves = try tags.filter { ["rTRC", "gTRC", "bTRC", "kTRC"].contains($0.key) }.mapValues { try $0.curve() }
        self.bytes = bytes
        digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
    }
    public static func == (lhs: Self, rhs: Self) -> Bool { lhs.digest == rhs.digest && lhs.bytes == rhs.bytes }
    public func hash(into hasher: inout Hasher) { hasher.combine(digest) }
}
