import Foundation

/// The colour model of an ICC profile: the kind of device values it describes (header bytes 16–19).
public enum ProfileColorModel: String, Sendable, Hashable, Codable, CaseIterable {
    case rgb, cmyk, gray, lab, xyz, other

    /// The model named by an ICC colour space signature ("RGB ", "CMYK", "GRAY", "Lab ", "XYZ ").
    public init(iccSignature: String) {
        self =
            switch iccSignature {
            case "RGB ": .rgb
            case "CMYK": .cmyk
            case "GRAY": .gray
            case "Lab ": .lab
            case "XYZ ": .xyz
            default: .other
            }
    }

    /// Device values per colour.
    public var channelCount: Int? {
        switch self {
        case .rgb, .lab, .xyz: 3
        case .cmyk: 4
        case .gray: 1
        case .other: nil
        }
    }

    /// "RGB", "CMYK", "Gray", "Lab", "XYZ", "another".
    public var displayName: String {
        switch self {
        case .rgb: "RGB"
        case .cmyk: "CMYK"
        case .gray: "Gray"
        case .lab: "Lab"
        case .xyz: "XYZ"
        case .other: "another"
        }
    }

}

/// The device class of an ICC profile (header bytes 12–15).
public enum ProfileDeviceClass: String, Sendable, Hashable, Codable, CaseIterable {
    case input = "scnr"
    case display = "mntr"
    case output = "prtr"
    case colorSpace = "spac"
    case deviceLink = "link"
    case abstract = "abst"
    case namedColor = "nmcl"
    case unknown = "????"

    /// Classes that describe a device or working space and can therefore hold document colours.
    public var describesColorSpace: Bool { [.input, .display, .output, .colorSpace].contains(self) }
}

public enum RenderingIntent: UInt32, Sendable, CaseIterable {
    case perceptual, relativeColorimetric, saturation, absoluteColorimetric
}

public enum AssignmentOrigin: String, Sendable { case embedded, assigned, assumed }
public enum BlackPointMode: String, Sendable { case off, colorSyncOption, neutralXYZScale, iso18619 }

/// Treatment of exact additive white when separating RGB or gray to CMYK.
public enum PaperWhiteMode: String, Hashable, Sendable {
    case profile
    case zeroInk
}

/// Numerical conventions for evaluating ICC profile tags.
public enum ICCPolicy: String, Hashable, Sendable {
    /// Literal evaluation of the tags as ICC.1 writes them.
    case specification
    /// PrismColor's conventions for document conversion, including exact paper white. Frozen in `docs/architecture.md`.
    case prismV1
}

/// Selected backend for this conversion, including the reason for any delegation.
public enum ConversionRoute: Equatable, Sendable {
    case owned(ICCPolicy)
    case colorSync
    case colorSyncFallback(reason: String)
}

public struct ConversionOptions: Hashable, Sendable {
    public var intent: RenderingIntent
    public var blackPoint: BlackPointMode

    /// Nil selects the released ColorSync path, or specification evaluation when ISO BPC is requested.
    public var policy: ICCPolicy?
    public var paperWhite: PaperWhiteMode

    public init(intent: RenderingIntent = .relativeColorimetric, blackPoint: BlackPointMode = .off, policy: ICCPolicy? = nil, paperWhite: PaperWhiteMode = .profile) {
        self.paperWhite = paperWhite
        self.policy = policy
        self.intent = intent
        self.blackPoint = blackPoint
    }
}

/// Packed straight color samples. Alpha is always a separate plane.
public struct SampleLayout: Hashable, Sendable {
    public enum Precision: Sendable { case uInt8, uInt16, float32 }
    public let channels: Int
    public let precision: Precision
    public let range: ClosedRange<Double>
    public init(channels: Int, precision: Precision, range: ClosedRange<Double> = 0...1) {
        self.channels = channels
        self.precision = precision
        self.range = range
    }
}

/// A color-engine failure with a stable category and a diagnostic description.
public struct ColorError: LocalizedError, Sendable {
    /// Categories for programmatic recovery. Associated values describe the rejected models.
    public enum Reason: Equatable, Sendable {
        case unspecified
        case invalidICC
        case invalidProfileClass
        case wrongColorModel(expected: ProfileColorModel, found: ProfileColorModel)
        case colorSyncRejectedProfile
        case coreGraphicsRejectedProfile
        case inconsistentColorModel(header: ProfileColorModel, coreGraphics: ProfileColorModel)
        case missingSystemProfile
        case unsupportedConversion
        case transformCreationFailed
        case invalidSamples
        case insufficientOutputCapacity
        case conversionFailed
    }

    /// Stable category. Message-only errors from clients have reason `.unspecified`.
    public let reason: Reason
    /// Human-readable diagnostic.
    public let message: String
    public init(_ message: String) { self.init(message, reason: .unspecified) }
    /// Creates a categorized failure with the supplied diagnostic.
    public init(_ message: String, reason: Reason) {
        self.message = message
        self.reason = reason
    }
    public var errorDescription: String? { message }
}

/// Assignment metadata travels with the document; multiple assignments can reference the same profile.
public struct ProfileAssignment: Hashable, Sendable {
    public let profile: ICCProfile
    public let origin: AssignmentOrigin
    public init(profile: ICCProfile, origin: AssignmentOrigin) {
        self.profile = profile
        self.origin = origin
    }
}

/// Describes an immutable profile pair and its numerical behavior to downstream table caches.
public protocol ProfileBatchConversion: Sendable {
    var sourceProfile: ICCProfile { get }
    var destinationProfile: ICCProfile { get }
    var options: ConversionOptions { get }
    func convert(_ input: [Float]) throws -> [Float]
}
