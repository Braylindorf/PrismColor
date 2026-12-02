@preconcurrency import ColorSync
import Foundation
import PrismColorCore

/// An ICC profile installed on this Mac, as listed by ColorSync: the system, local, user and network
/// `ColorSync/Profiles` folders, and any other folder registered with macOS.
public struct InstalledProfile: Sendable, Hashable, Identifiable {
    /// The profile's localized description, for pickers.
    public var name: String
    public var url: URL
    public var colorModel: ProfileColorModel
    public var deviceClass: ProfileDeviceClass
    public var id: URL { url }

    /// Reads and validates the file. The result keeps the file's bytes exactly.
    public func load() throws -> AppleProfile {
        try AppleProfile(ICCProfile(bytes: Data(contentsOf: url)), expecting: colorModel)
    }

    /// Sources of installed profile candidates.
    public enum Discovery: Sendable {
        /// Every profile ColorSync lists, including folders that applications register with macOS.
        case systemListed
        /// ColorSync profiles in the system, local, user and network ColorSync profile folders.
        case colorSyncOnly
    }

    /// Every valid installed profile of `model` (or of every model when nil) that describes a device or colour
    /// space, sorted by name, without duplicate files. Waits for ColorSync's profile cache, which is quick
    /// once the cache is warm; call it off the main thread on first use.
    public static func all(_ model: ProfileColorModel? = nil) -> [InstalledProfile] {
        all(model, discovery: .systemListed)
    }

    /// Enumerates installed profiles from the requested folders, deduplicated by canonical path.
    public static func all(_ model: ProfileColorModel? = nil, discovery: Discovery) -> [InstalledProfile] {
        final class Collector { var found: [InstalledProfile] = [] }
        let collector = Collector()
        let options = [kColorSyncWaitForCacheReply.takeUnretainedValue() as String: true] as CFDictionary
        let box = Unmanaged.passRetained(collector)
        defer { box.release() }
        ColorSyncIterateInstalledProfilesWithOptions(
            { info, user in
                guard let user, let info = info as? [String: Any] else { return true }
                let collector = Unmanaged<Collector>.fromOpaque(user).takeUnretainedValue()
                func value(_ key: Unmanaged<CFString>?) -> Any? {
                    key.flatMap { info[$0.takeUnretainedValue() as String] }
                }
                if let valid = value(kColorSyncProfileIsValid) as? Bool, !valid { return true }
                guard let url = value(kColorSyncProfileURL) as? URL,
                    let space = value(kColorSyncProfileColorSpace) as? String,
                    let deviceClass = (value(kColorSyncProfileClass) as? String).flatMap(
                        ProfileDeviceClass.init(rawValue:)),
                    deviceClass.describesColorSpace
                else { return true }
                let name =
                    value(kColorSyncProfileDescription) as? String ?? url.deletingPathExtension().lastPathComponent
                collector.found.append(
                    InstalledProfile(
                        name: name, url: url, colorModel: ProfileColorModel(iccSignature: space),
                        deviceClass: deviceClass))
                return true
            }, nil, box.toOpaque(), options, nil)
        let colorSyncRoots = FileManager.default.urls(for: .libraryDirectory, in: .allDomainsMask).map {
            $0.appending(path: "ColorSync/Profiles").resolvingSymlinksInPath().standardizedFileURL.path + "/"
        }
        var seen = Set<URL>()
        return collector.found
            .filter {
                let url = $0.url.resolvingSymlinksInPath().standardizedFileURL
                return (model == nil || $0.colorModel == model)
                    && (discovery == .systemListed || colorSyncRoots.contains(where: url.path.hasPrefix))
                    && seen.insert(url).inserted
            }
            .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }
}
