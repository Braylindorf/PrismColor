@preconcurrency import ColorSync
import CoreGraphics
import Foundation
import PrismColorCore

/// Both framework handles are built from the inspected bytes.
public final class AppleProfile: @unchecked Sendable {
    public let profile: ICCProfile
    public let colorSpace: CGColorSpace
    let syncProfile: ColorSyncProfile
    public var digest: String { profile.digest }
    public var colorModel: ProfileColorModel { profile.colorModel }
    public var channelCount: Int { colorSpace.numberOfComponents }
    public var name: String { profile.description ?? profile.dataColorSpace }
    /// The description ColorSync reports for the user's locale, exactly as returned; nil when it has none.
    public var localizedDescription: String? {
        ColorSyncProfileCopyDescriptionString(syncProfile)?.takeRetainedValue() as String?
    }

    public init(_ profile: ICCProfile, expecting model: ProfileColorModel? = nil) throws {
        guard profile.deviceClass.describesColorSpace else {
            throw ColorError("Expected a device or color space profile.", reason: .invalidProfileClass)
        }
        if let model, model != profile.colorModel {
            throw ColorError("Expected \(model), found \(profile.dataColorSpace).", reason: .wrongColorModel(expected: model, found: profile.colorModel))
        }
        guard let sync = ColorSyncProfileCreate(profile.bytes as CFData, nil)?.takeRetainedValue(),
            ColorSyncProfileVerify(sync, nil, nil)
        else { throw ColorError("ColorSync rejected the ICC profile.", reason: .colorSyncRejectedProfile) }
        guard let space = CGColorSpace(iccData: profile.bytes as CFData) else {
            throw ColorError("CoreGraphics rejected the ICC profile.", reason: .coreGraphicsRejectedProfile)
        }
        let actual: ProfileColorModel =
            switch space.model {
            case .rgb: .rgb
            case .cmyk: .cmyk
            case .monochrome: .gray
            case .lab: .lab
            case .XYZ: .xyz
            default: .other
            }
        guard actual != .other, actual == profile.colorModel else {
            throw ColorError(
                "Unsupported or inconsistent model: ICC \(profile.dataColorSpace), CoreGraphics \(space.model.rawValue).",
                reason: .inconsistentColorModel(header: profile.colorModel, coreGraphics: actual)
            )
        }
        self.profile = profile
        self.colorSpace = space
        self.syncProfile = sync
    }

    public static func named(_ name: CFString) throws -> AppleProfile {
        guard let space = CGColorSpace(name: name), let data = space.copyICCData() else {
            throw ColorError("Missing system space \(name).", reason: .missingSystemProfile)
        }
        return try AppleProfile(ICCProfile(bytes: data as Data))
    }
    /// Resolves ColorSync's named profiles, including Generic CMYK and Generic XYZ.
    public static func colorSyncNamed(_ name: CFString) throws -> AppleProfile {
        guard let sync = ColorSyncProfileCreateWithName(name)?.takeRetainedValue(),
            let data = ColorSyncProfileCopyData(sync, nil)?.takeRetainedValue()
        else { throw ColorError("Missing ColorSync profile \(name).", reason: .missingSystemProfile) }
        return try AppleProfile(ICCProfile(bytes: data as Data))
    }
}
