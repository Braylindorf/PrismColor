import Foundation
import PrismColorCore

/// Source of the definition or exact file. Standards-body profiles are never bundled.
public enum ProfileProvenance: Sendable {
    case generated(publication: String, definition: OwnedDefinition)
    case system
    case standardsBody(publisher: String, sha256: String)
    case installedOnly
}

/// White identified by a video's working-space convention, independently of signal peak.
public enum VideoWhite: Equatable, Sendable {
    case candelasPerSquareMetre(Double)
    case signalPercent(Double)
    case relativeScene(Double)
}

public struct HLGDisplayModel: Sendable {
    public let peak: Double
    public let systemGamma: Double
    public func displayLight(fromScene rgb: SIMD3<Double>) -> SIMD3<Double> {
        HLGDisplay.display(rgb, peak: peak, gamma: systemGamma)
    }
}

public struct VideoDefinition: Sendable {
    /// HLG's signal always decodes to scene light. A display definition applies its OOTF afterwards.
    public let signal: RGBEncoding
    public let reference: LightReference
    public let white: VideoWhite
    public let displayModel: HLGDisplayModel?
}

public enum OwnedDefinition: Sendable {
    case working(ColorEncoding)
    case dotGain(midpoint: Double, encoding: GrayEncoding)
    case video(VideoDefinition)
}

public struct CatalogEntry: Identifiable, Sendable, ProfileCapabilitySource {
    public let id: String
    public let displayName, commonName: String
    public let colorModel: ProfileColorModel
    public let provenance: ProfileProvenance
    public let printingCondition: String?
    /// Canonical system payload to request before considering the entry's generated fallback.
    public internal(set) var namedSystemProfile: NamedCatalogProfile? = nil

    public var representation: ProfileRepresentation {
        if let sceneSignal { return .scene(sceneSignal) }
        return switch provenance {
        case .generated(_, .video): .extended(qualified: false)
        case .generated(_, .working(let encoding)) where encoding.tone.transfer == .gamma(1): .linear
        case .system, .standardsBody, .installedOnly:
            .unavailable("Resolve this profile on this Mac first.")
        default: .standard
        }
    }

    /// The typed PQ, HLG or log signal of a video, scene or camera entry. Every such definition is the
    /// engine's own transfer function, verified on CPU and GPU under `VideoBehaviorVersion` (`docs/video.md`).
    /// It qualifies the `video.*` entries for 16- and 32-bit float samples; `scene.*` and `camera.*` entries
    /// take the scene-referred decisions.
    public var verifiedVideoSignal: VerifiedVideoSignal? {
        guard case .generated(_, .video(let video)) = provenance else { return nil }
        return switch video.signal.tone.transfer {
        case .pq: .pq
        case .hlg: .hlg
        case .vLog, .log: .log
        default: nil
        }
    }

    /// Corresponding 32-bit working space for an owned photographic RGB or gray definition.
    public func linearVariant() throws -> CatalogEntry? {
        guard case .generated(let source, .working(let encoding)) = provenance,
            encoding.tone.transfer != .gamma(1)
        else { return nil }
        let tone = try GrayEncoding(
            white: encoding.tone.white, transfer: .gamma(1),
            range: encoding.tone.range, reference: encoding.tone.reference,
            referenceWhite: encoding.tone.referenceWhite)
        let linear: ColorEncoding
        switch encoding {
        case .rgb(let rgb):
            linear = .rgb(try RGBEncoding(red: rgb.red, green: rgb.green, blue: rgb.blue, tone: tone))
        case .gray: linear = .gray(tone)
        }
        return CatalogEntry(
            id: id + ".linear", displayName: displayName + " (linear light)",
            commonName: commonName + " (linear light)", colorModel: colorModel,
            provenance: .generated(
                publication: source + " — linear-light primaries or neutral axis",
                definition: .working(linear)),
            printingCondition: nil)
    }
}

public enum ProfileCatalog {
    /// In picker order. IDs are independent of names, locales and installation.
    public static let entries = workingSpaces + videoSpaces + pressSpaces + systemGray + sceneWorkingSpaces + cameraSpaces
    public static func entry(id: String) -> CatalogEntry? {
        if id.hasSuffix(".linear") {
            let base = String(id.dropLast(".linear".count))
            return try? entries.first { $0.id == base }?.linearVariant()
        }
        if let entry = entries.first(where: { $0.id == id }) { return entry }
        // `camera.logc3-ei<index>-awg3` for every exposure index the LogC3 specification tabulates.
        let prefix = "camera.logc3-ei", suffix = "-awg3"
        if id.hasPrefix(prefix), id.hasSuffix(suffix), id.count > prefix.count + suffix.count,
            let value = Int(id.dropFirst(prefix.count).dropLast(suffix.count)),
            let index = LogC3ExposureIndex(value)
        {
            return logC3(exposureIndex: index)
        }
        return nil
    }
}

extension ProfileResolution {
    /// The entry's verified signal while the resolution reports the entry's own representation, so the picker,
    /// dispatch and engine take one decision. An available ICC payload is never a verified signal.
    public var verifiedVideoSignal: VerifiedVideoSignal? {
        if case .available = availability { return nil }
        return entry.verifiedVideoSignal
    }
}
