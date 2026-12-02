@preconcurrency import ColorSync
import PrismColorApple
import PrismColorCore

/// A ColorSync profile requested by its public system name.
public enum NamedCatalogProfile: Sendable {
    case sRGB, adobeRGB1998, displayP3, bt709, bt2020, genericCMYK, genericGray, genericGrayGamma22

    /// Relationship to the publication-derived working definition, where the entry has one.
    public enum Relationship: Sendable {
        case sameEncoding, differentCurve(String)
    }

    public var ownedRelationship: Relationship? {
        switch self {
        case .adobeRGB1998, .displayP3, .bt709: .sameEncoding
        case .sRGB: .differentCurve("The system sRGB TRC is sampled. Prism uses the IEC parametric curve.")
        case .bt2020: .differentCurve("The system BT.2020 TRC uses different coefficients from the Prism 10-bit OETF.")
        case .genericCMYK, .genericGray, .genericGrayGamma22: nil
        }
    }

    func load() throws -> ICCProfile {
        let name = switch self {
        case .sRGB: kColorSyncSRGBProfile
        case .adobeRGB1998: kColorSyncAdobeRGB1998Profile
        case .displayP3: kColorSyncDisplayP3Profile
        case .bt709: kColorSyncITUR709Profile
        case .bt2020: kColorSyncITUR2020Profile
        case .genericCMYK: kColorSyncGenericCMYKProfile
        case .genericGray: kColorSyncGenericGrayProfile
        case .genericGrayGamma22: kColorSyncGenericGrayGamma22Profile
        }
        guard let name else { throw ColorError("ColorSync profile name unavailable.") }
        return try AppleProfile.colorSyncNamed(name.takeUnretainedValue()).profile
    }
}
