import CoreGraphics
import PrismColorCore

/// The maximum absolute linear Display P3 channel errors of a candidate layer tag.
public struct TaggedPresentation: Sendable {
    /// Whether the profile is eligible and both measured errors fit the requested limits.
    public let equivalent: Bool
    /// Maximum error at device levels up to 1/32.
    public let shadowError: Double
    /// Maximum error over all sampled levels.
    public let fullRangeError: Double

    /// Compares neutral, primary and secondary patches from 1/4096 to 1 against the
    /// `.prismV1`, ISO-compensated relative conversion to linear Display P3.
    /// Supply `namedSpace` only for an exact named system match and pass the space actually used
    /// as the layer tag. Embedded tags must pass the stricter matrix and curve eligibility checks.
    /// Tolerances are absolute linear P3 channel differences. Ineligible tags return infinite errors.
    public static func probe(
        _ profile: AppleProfile, namedSpace: CGColorSpace? = nil,
        shadowTolerance: Double = 0.000025, fullRangeTolerance: Double = 0.00025
    ) -> Self {
        let rejected = Self(equivalent: false, shadowError: .infinity, fullRangeError: .infinity)
        let icc = profile.profile
        guard icc.colorModel == .rgb, icc.deviceClass == .display, icc.pcs == "XYZ ",
              icc.issues.isEmpty, icc.colorants.count == 3,
              let curve = icc.toneCurves["rTRC"], icc.toneCurves["gTRC"] == curve, icc.toneCurves["bTRC"] == curve
        else { return rejected }
        if namedSpace == nil {
            let allowed: Set<String> = ["rTRC", "gTRC", "bTRC", "rXYZ", "gXYZ", "bXYZ", "wtpt", "desc", "cprt", "chad"]
            guard icc.tagSignatures.isSubset(of: allowed) else { return rejected }
            switch curve {
            case .gamma(563.0 / 256): break
            case .parametric(let p) where p.type == 3 && p.parameters == srgbParameters: break
            default: return rejected
            }
        } else if icc.tagSignatures.contains(where: { ["A2B", "B2A", "D2B", "B2D"].contains(String($0.prefix(3))) }) {
            return rejected
        }
        guard let p3 = try? AppleProfile.named(CGColorSpace.displayP3),
              let reference = try? ICCConversion(from: icc, to: p3.profile, intent: .relativeColorimetric,
                                                  policy: .prismV1, compensateBlack: true),
              let linear = CGColorSpace(name: CGColorSpace.extendedLinearDisplayP3) else { return rejected }
        let space = namedSpace ?? profile.colorSpace
        var shadow = 0.0
        var full = 0.0
        for level in [1.0/4096, 1.0/255, 0.015625, 0.03125, 0.04045, 0.125, 0.25, 0.5, 0.75, 1] {
            for mask in 1...7 {
                let r = mask & 1 == 0 ? 0 : level
                let g = mask & 2 == 0 ? 0 : level
                let b = mask & 4 == 0 ? 0 : level
                guard let color = CGColor(colorSpace: space, components: [r, g, b, 1]),
                      let rgb = color.converted(to: linear, intent: .relativeColorimetric, options: nil)?.components,
                      rgb.count >= 3, let expected = try? reference.linearRGB([r, g, b, 0]) else { return rejected }
                for c in 0..<3 {
                    let delta = abs(rgb[c] - expected[c])
                    guard delta.isFinite else { return rejected }
                    if level <= 0.03125 { shadow = max(shadow, delta) }
                    full = max(full, delta)
                }
            }
        }
        return Self(equivalent: shadow <= shadowTolerance && full <= fullRangeTolerance,
                    shadowError: shadow, fullRangeError: full)
    }

    private static let srgbParameters: [Double] = {
        let exact: [Double] = [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]
        return exact.map { ($0 * 65536).rounded() / 65536 }
    }()
}
