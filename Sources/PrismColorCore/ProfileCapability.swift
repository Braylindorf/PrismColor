/// The working representation requested for an operation. File opening preserves the incoming depth.
public enum ProfileOperation: CaseIterable, Sendable {
    case createDocument, openPreserving, assign, convertTo, display, export
}

/// How the samples of an operation are stored: unsigned normalized integers or IEEE floats.
public enum SampleFormat: Hashable, Sendable, CaseIterable {
    case uint8, uint10, uint12, uint16, float16, float32

    /// The format a document bit depth selects: 8 and 16 are integers and 32 is float. Nil for other depths.
    public init?(documentDepth: Int) {
        switch documentDepth {
        case 8: self = .uint8
        case 16: self = .uint16
        case 32: self = .float32
        default: return nil
        }
    }

    public var bits: Int {
        switch self {
        case .uint8: 8
        case .uint10: 10
        case .uint12: 12
        case .uint16, .float16: 16
        case .float32: 32
        }
    }

    public var isFloat: Bool { self == .float16 || self == .float32 }
}

/// The signal of a scene-referred encoding.
public enum SceneSignal: Sendable {
    /// Scene-linear light, unbounded above and below.
    case linear
    /// A camera or grading log signal of scene light.
    case log
}

/// Traits established by ICC inspection or by the owner of an encoding.
public enum ProfileRepresentation: Sendable {
    case standard, linear
    case extended(qualified: Bool)
    case unavailable(String)
    /// A typed scene-referred RGB encoding. It has no ICC profile, so it is never a document's profile.
    case scene(SceneSignal)
}

/// A typed HDR or log signal whose definition the engine owns and verifies: one generic source for CPU
/// `Double`, CPU `Float` and Metal, held to the `Double` reference on the device and frozen under
/// `VideoBehaviorVersion` (`docs/video.md`).
public enum VerifiedVideoSignal: Hashable, Sendable {
    /// SMPTE ST 2084 on absolute display light.
    case pq
    /// ARIB STD-B67 / ITU-R BT.2100 HLG on relative scene light.
    case hlg
    /// A published camera or grading log curve (`TransferFunction.log(_:)` or `.vLog`).
    case log
}

public protocol ProfileCapabilitySource {
    var colorModel: ProfileColorModel { get }
    var representation: ProfileRepresentation { get }
    /// The verified typed signal this source defines, or nil. It qualifies an `.extended` RGB encoding for
    /// 16-bit and 32-bit float samples; integer decisions and every other representation are unchanged. An ICC
    /// profile is never a verified signal, since its tables are anonymous. Nil by default.
    var verifiedVideoSignal: VerifiedVideoSignal? { get }
}

extension ProfileCapabilitySource {
    public var verifiedVideoSignal: VerifiedVideoSignal? { nil }
}

extension ICCProfile: ProfileCapabilitySource {
    public var representation: ProfileRepresentation {
        guard deviceClass.describesColorSpace else {
            return .unavailable("This ICC class cannot describe document colors.")
        }
        if colorModel == .rgb {
            if let cicp, [9, 10, 16, 18].contains(cicp.y) { return .extended(qualified: false) }
            if untaggedVideoDigests.contains(digest) { return .extended(qualified: false) }
        }
        // A LUT can override the matrix/TRC path, even if all the accompanying curves are identity.
        let transforms = ["A2B", "B2A", "D2B", "B2D"]
        guard issues.isEmpty, pcs == "XYZ ", whitePoint != nil,
            !tagSignatures.contains(where: { tag in transforms.contains(where: tag.hasPrefix) })
        else { return .standard }
        let keys: [String]
        switch colorModel {
        case .gray: keys = ["kTRC"]
        case .rgb where colorants.count == 3: keys = ["rTRC", "gTRC", "bTRC"]
        default: return .standard
        }
        return keys.allSatisfy {
            switch toneCurves[$0] {
            case .identity, .gamma(1): true
            case .parametric(let p): p.type == 0 && p.parameters == [1]
            default: false
            }
        } ? .linear : .standard
    }
}

public enum CapabilityDecision: Equatable, Sendable {
    case allowed
    case denied(String)
}

/// Central working-space policy for a document bit depth. Depth 8 and 16 are integer samples and 32 is float,
/// as `SampleFormat(documentDepth:)` maps them. Pass the actual embedded profile for a preserving open. See
/// `docs/catalog.md` for the decision tables.
public func profileCapability(
    _ profile: some ProfileCapabilitySource, mode: ProfileColorModel, depth: Int, operation: ProfileOperation
) -> CapabilityDecision {
    capability(profile, mode: mode, format: SampleFormat(documentDepth: depth), operation: operation)
}

/// Central working-space policy for a sample format. For 8-bit and 16-bit integers and 32-bit float it gives
/// the same decision as the depth form. Pass the actual embedded profile for a preserving open.
///
/// - SDR RGB, gray and CMYK: 8- and 16-bit integers. Linear RGB and gray also take 16- and 32-bit float.
/// - `.extended` (HDR or log) RGB: 16-bit integers when qualified. A `verifiedVideoSignal` also takes 16- and
///   32-bit float for assignment, conversion and export; it has no ICC profile to create a document with, and
///   reaches a display through a view transform or display mapping.
/// - `.scene`: see `sceneCapability`.
public func profileCapability(
    _ profile: some ProfileCapabilitySource, mode: ProfileColorModel, format: SampleFormat,
    operation: ProfileOperation
) -> CapabilityDecision {
    capability(profile, mode: mode, format: format, operation: operation)
}

private func capability(
    _ profile: some ProfileCapabilitySource, mode: ProfileColorModel, format: SampleFormat?,
    operation: ProfileOperation
) -> CapabilityDecision {
    guard profile.colorModel == mode else {
        return .denied("The profile does not describe \(mode.displayName) samples.")
    }
    let kind = profile.representation
    if case .unavailable(let reason) = kind { return .denied(reason) }
    if operation == .openPreserving { return .allowed }
    guard [.rgb, .gray, .cmyk].contains(mode) else {
        return .denied("Choose RGB, grayscale or CMYK for a working space.")
    }
    switch kind {
    case .scene(let signal): return sceneCapability(signal, mode: mode, format: format, operation: operation)
    case .extended(let qualified):
        if mode == .rgb, profile.verifiedVideoSignal != nil, let format, format.isFloat {
            return verifiedSignalCapability(operation: operation)
        }
        guard mode == .rgb, format == .uint16 else { return .denied("HDR and log encodings require 16-bit RGB.") }
        return qualified ? .allowed : .denied("This HDR or log encoding has not been qualified for document use.")
    case .linear where format?.isFloat == true && mode != .cmyk: return .allowed
    default:
        if format == .uint8 || format == .uint16 { return .allowed }
        return .denied("Use 8 or 16 bits, or select a linear RGB or grayscale profile for 32 bits.")
    }
}

/// Float decisions for a verified typed HDR or log RGB signal after a preserving open. See `docs/catalog.md`.
private func verifiedSignalCapability(operation: ProfileOperation) -> CapabilityDecision {
    switch operation {
    case .createDocument:
        .denied("A typed video encoding has no ICC profile to embed. Create the document in an ICC working space.")
    case .display:
        .denied("HDR and log signals reach a display through a view transform or display mapping.")
    case .openPreserving, .assign, .convertTo, .export:
        .allowed
    }
}

/// Scene-referred decisions after a preserving open, which accepts every format. See `docs/catalog.md`.
private func sceneCapability(
    _ signal: SceneSignal, mode: ProfileColorModel, format: SampleFormat?, operation: ProfileOperation
) -> CapabilityDecision {
    guard mode == .rgb else { return .denied("Scene-referred encodings describe RGB samples.") }
    switch operation {
    case .createDocument:
        return .denied("A scene-referred space has no ICC profile to embed. Create the document in an ICC working space.")
    case .display:
        return .denied("Scene-referred light reaches a display through a view transform.")
    case .openPreserving:
        return .allowed
    case .assign, .convertTo, .export:
        guard let format else { return .denied("Choose a sample format for scene-referred samples.") }
        if format.isFloat { return .allowed }
        switch signal {
        case .linear:
            return .denied("Scene-linear light needs 16-bit or 32-bit float samples.")
        case .log where operation == .convertTo:
            return .denied("Convert to a log encoding in 16-bit or 32-bit float samples.")
        case .log:
            return format.bits >= 10 ? .allowed : .denied("Log encodings need at least 10-bit samples.")
        }
    }
}
