import Foundation
import PrismColorApple
import PrismColorCore

/// A picker can offer a file panel for absent files, or the actual candidate URLs for ambiguous descriptions.
public enum ProfileRecovery: Sendable {
    case none, locateFile
    case chooseFile([URL])
}

public enum ProfileAvailability: Sendable {
    case available(ICCProfile, file: URL?)
    case unavailable(reason: String, recovery: ProfileRecovery)
}

/// Origin of the exact bytes carried by an available resolution.
public enum CatalogByteSource: Sendable {
    case generated, system(NamedCatalogProfile), standardsBody, installed
}

public struct ProfileResolution: Sendable, ProfileCapabilitySource {
    public let entry: CatalogEntry
    public let availability: ProfileAvailability
    public internal(set) var byteSource: CatalogByteSource? = nil
    public var colorModel: ProfileColorModel { entry.colorModel }
    public var representation: ProfileRepresentation {
        switch availability {
        case .available(let p, _): return p.representation
        case .unavailable(let reason, _):
            if case .extended = entry.representation { return entry.representation }
            if case .scene = entry.representation { return entry.representation }
            return .unavailable(reason)
        }
    }
}

/// Snapshot of installed descriptions and digests. Construct off the input thread and reuse across picker rows.
public struct CatalogResolver: Sendable {
    private struct Candidate: Sendable {
        let file: URL
        let digest: String
    }
    private var installed = [String: [Candidate]]()

    public init() {
        self.init(files: InstalledProfile.all(.cmyk).map(\.url))
    }

    /// Index only the supplied installation roots' files. Ignore files outside the supported press catalog.
    public init(files: [URL]) {
        for url in Set(files).sorted(by: { $0.path < $1.path }) {
            guard let bytes = try? Data(contentsOf: url, options: .mappedIfSafe),
                let profile = try? ICCProfile(bytes: bytes), profile.colorModel == .cmyk,
                let description = profile.description
            else { continue }
            installed[description, default: []].append(Candidate(file: url, digest: profile.digest))
        }
    }

    public func resolve(_ entry: CatalogEntry) -> ProfileResolution {
        resolve(entry, loadSystem: { try $0.load() })
    }

    func resolve(_ entry: CatalogEntry, loadSystem: (NamedCatalogProfile) throws -> ICCProfile) -> ProfileResolution {
        do {
            if let name = entry.namedSystemProfile, let profile = try? loadSystem(name),
                profile.description == entry.commonName, profile.colorModel == entry.colorModel
            {
                return .init(entry: entry, availability: .available(profile, file: nil), byteSource: .system(name))
            }
            switch entry.provenance {
            case .generated:
                let profile = try entry.generatedProfile()
                return .init(entry: entry, availability: .available(profile, file: nil), byteSource: .generated)
            case .system:
                throw ColorError("The named macOS profile for \(entry.commonName) is unavailable.")
            case .standardsBody, .installedOnly:
                let candidates = installed[entry.commonName] ?? []
                guard Set(candidates.map(\.digest)).count <= 1 else {
                    return .init(
                        entry: entry,
                        availability: .unavailable(
                            reason: "Different ICC files share the description \(entry.commonName).",
                            recovery: .chooseFile(candidates.map(\.file))))
                }
                guard let candidate = candidates.first else {
                    throw ColorError("Locate an installed copy of \(entry.commonName).")
                }
                return resolve(entry, locatedAt: candidate.file)
            }
        } catch {
            let recovery: ProfileRecovery
            switch entry.provenance {
            case .installedOnly, .standardsBody: recovery = .locateFile
            default: recovery = .none
            }
            return .init(
                entry: entry,
                availability: .unavailable(reason: error.localizedDescription, recovery: recovery))
        }
    }

    /// Validate the user's explicit choice, including its current bytes, expected description and publisher pin.
    public func resolve(_ entry: CatalogEntry, locatedAt url: URL) -> ProfileResolution {
        do {
            let profile = try read(url, model: entry.colorModel)
            let source: CatalogByteSource
            switch entry.provenance {
            case .standardsBody(let publisher, let sha256):
                source = .standardsBody
                guard profile.digest == sha256 else {
                    throw ColorError("This file differs from the \(publisher) profile.")
                }
            case .installedOnly: source = .installed
            default: throw ColorError("This entry is supplied directly by PrismColor or macOS.")
            }
            guard profile.description == entry.commonName else {
                throw ColorError("Expected the ICC description \(entry.commonName).")
            }
            return .init(entry: entry, availability: .available(profile, file: url), byteSource: source)
        } catch {
            return .init(
                entry: entry,
                availability: .unavailable(reason: error.localizedDescription, recovery: .locateFile))
        }
    }

    private func read(_ file: URL, model: ProfileColorModel) throws -> ICCProfile {
        try AppleProfile(ICCProfile(bytes: Data(contentsOf: file)), expecting: model).profile
    }
}

extension CatalogEntry {
    /// Emits the publication-derived ICC with its Prism description, including for system-preferred entries.
    public func generatedProfile() throws -> ICCProfile {
        guard case .generated(_, let definition) = provenance else {
            throw ColorError("This entry has no generated definition.")
        }
        let profile: ICCProfile
        switch definition {
        case .working(.rgb(let rgb)):
            profile = try ICCWriter.rgb(rgb, description: displayName, copyright: "PrismColor")
        case .working(.gray(let gray)), .dotGain(_, let gray):
            profile = try ICCWriter.gray(gray, description: displayName, copyright: "PrismColor")
        case .video:
            throw ColorError("This typed video encoding has no qualified interchange ICC profile.")
        }
        return try AppleProfile(profile).profile
    }
}
