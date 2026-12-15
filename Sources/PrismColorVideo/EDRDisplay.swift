import AppKit
import CoreGraphics
import Foundation
import Metal
import PrismColorCore
import QuartzCore

// EDR display configuration: screen headroom, the headroom roll-off and `CAMetalLayer` targets.
// Apple behavior cited below comes from the macOS SDK headers AppKit/NSScreen.h, QuartzCore/CAMetalLayer.h,
// QuartzCore/CAEDRMetadata.h and CoreGraphics/CGColorSpace.h. See docs/video.md, "EDR display".

/// A screen's extended dynamic range headroom, in color component values where 1.0 is SDR white.
///
/// Read it from an `NSScreen`, or build it from injected numbers. Screen values change at run time; AppKit
/// posts `NSApplication.didChangeScreenParametersNotification` when the current value changes (NSScreen.h),
/// so read a new value then.
public struct EDRHeadroom: Hashable, Sendable {
    /// The largest component value the screen shows now (`maximumExtendedDynamicRangeColorComponentValue`).
    /// NSScreen.h: typically 1.0, and greater only once a rendering context on the screen requests EDR.
    public let current: Double
    /// The largest component value the screen can show with EDR enabled, whether or not it is enabled now
    /// (`maximumPotentialExtendedDynamicRangeColorComponentValue`).
    public let potential: Double
    /// The largest component value for reference rendering (`maximumReferenceExtendedDynamicRangeColorComponentValue`),
    /// or 0 when the screen does not support reference rendering. NSScreen.h: beyond this value the display
    /// hardware may adjust content to fit its dynamic range.
    public let reference: Double

    /// Headroom from injected values. `current` and `potential` below 1.0 or not finite become 1.0, since a
    /// screen always shows SDR white. A `reference` that is not finite or not positive becomes 0 (no reference
    /// rendering); a positive `reference` below 1.0 becomes 1.0.
    public init(current: Double, potential: Double, reference: Double = 0) {
        func atLeastSDR(_ value: Double) -> Double { value.isFinite ? max(1, value) : 1 }
        self.current = atLeastSDR(current)
        self.potential = atLeastSDR(potential)
        self.reference = reference.isFinite && reference > 0 ? max(1, reference) : 0
    }

    /// A screen with no headroom and no reference rendering.
    public static let sdr = EDRHeadroom(current: 1, potential: 1, reference: 0)

    /// Reads the screen's public EDR properties (NSScreen.h, macOS 10.11 and 10.15). Nothing else is queried.
    @MainActor public init(screen: NSScreen) {
        self.init(
            current: Double(screen.maximumExtendedDynamicRangeColorComponentValue),
            potential: Double(screen.maximumPotentialExtendedDynamicRangeColorComponentValue),
            reference: Double(screen.maximumReferenceExtendedDynamicRangeColorComponentValue))
    }

    /// The headroom of `NSScreen.main`, or nil when there is no screen.
    @MainActor public static func mainScreen() -> EDRHeadroom? { NSScreen.main.map { EDRHeadroom(screen: $0) } }

    /// Whether the screen can show component values above SDR white.
    public var supportsEDR: Bool { potential > 1 }
    /// Whether the screen reports a reference rendering ceiling (a nonzero `reference`).
    public var supportsReferenceRendering: Bool { reference > 0 }

    /// The component value that rendered content should not exceed under `policy`.
    public func ceiling(for policy: EDRHeadroomPolicy) -> Double {
        switch policy {
        case .current: current
        case .reference: supportsReferenceRendering ? reference : current
        }
    }

    /// The headroom roll-off that fits content to `ceiling(for: policy)`.
    public func rollOff(
        policy: EDRHeadroomPolicy = .current, kneeFraction: Double = EDRRollOff.defaultKneeFraction,
        behavior: VideoBehaviorVersion = .v1
    ) throws -> EDRRollOff {
        try EDRRollOff(headroom: ceiling(for: policy), kneeFraction: kneeFraction, behavior: behavior)
    }
}

/// Which headroom value content is fitted to.
public enum EDRHeadroomPolicy: Hashable, Sendable {
    /// The headroom the screen grants now.
    case current
    /// The reference rendering ceiling when the screen reports one, otherwise the current headroom.
    case reference
}

/// PrismColor's headroom roll-off: identity up to a knee, then a smooth curve that approaches the ceiling.
///
/// For a knee `k` and ceiling `H` with `0 ≤ k ≤ H`:
/// - `f(x) = x` for `x ≤ k`;
/// - `f(x) = k + (H − k) · t / √(1 + t²)` with `t = (x − k) / (H − k)` for `x > k` and `k < H`;
/// - `f(x) = min(x, H)` when `k = H`.
///
/// The curve is continuous with continuous first and second derivatives at the knee (slope 1, curvature 0),
/// strictly increasing, and stays below `H`, approaching it as `x` grows. It is evaluated as
/// `k + (H − k) / √(1 + 1/t²)`, which is non-decreasing in floating point and reaches `H` once the factor
/// rounds to 1. The result is clamped to `H` so rounding never exceeds it. NaN stays NaN. This curve is
/// PrismColor's own definition.
public struct EDRRollOff: Hashable, Sendable {
    /// The share of the headroom that passes unchanged by default; see `init(headroom:kneeFraction:behavior:)`.
    public static let defaultKneeFraction = 0.75

    public let knee: Double
    public let ceiling: Double
    public let behavior: VideoBehaviorVersion

    /// A roll-off with an explicit knee and ceiling. Both must be finite with `0 ≤ knee ≤ ceiling` and
    /// `ceiling > 0`.
    public init(knee: Double, ceiling: Double, behavior: VideoBehaviorVersion = .v1) throws {
        guard knee.isFinite, ceiling.isFinite, knee >= 0, ceiling > 0, knee <= ceiling else {
            throw ColorError("An EDR roll-off needs a finite knee and ceiling with 0 ≤ knee ≤ ceiling.")
        }
        self.knee = knee
        self.ceiling = ceiling
        self.behavior = behavior
    }

    /// The roll-off for a headroom `H ≥ 1`: knee `k = min(H, max(1, kneeFraction · H))`.
    ///
    /// Values up to SDR white (1.0) always pass unchanged, and above 1.0 the top `1 − kneeFraction` of the
    /// headroom holds the roll-off. With no headroom (`H = 1`) the knee equals the ceiling and the curve clips.
    /// `kneeFraction` must lie in `[0, 1]`.
    public init(
        headroom: Double, kneeFraction: Double = Self.defaultKneeFraction, behavior: VideoBehaviorVersion = .v1
    ) throws {
        guard headroom.isFinite, headroom >= 1, kneeFraction.isFinite, (0...1).contains(kneeFraction) else {
            throw ColorError("An EDR roll-off needs a finite headroom ≥ 1 and a knee fraction in [0, 1].")
        }
        try self.init(knee: min(headroom, max(1, kneeFraction * headroom)), ceiling: headroom, behavior: behavior)
    }

    /// Applies the roll-off to one component value.
    public func apply<T: BinaryFloatingPoint>(_ x: T) -> T {
        switch behavior {
        case .v1, .v2: return Self.v1(x, knee: T(knee), ceiling: T(ceiling))
        }
    }

    /// Applies the roll-off to each component; the screen headroom is a per-component limit (NSScreen.h).
    public func apply<T: BinaryFloatingPoint & SIMDScalar>(_ rgb: SIMD3<T>) -> SIMD3<T> {
        SIMD3(apply(rgb.x), apply(rgb.y), apply(rgb.z))
    }

    private static func v1<T: BinaryFloatingPoint>(_ x: T, knee k: T, ceiling h: T) -> T {
        guard x > k else { return x }  // Identity at and below the knee; NaN takes this branch too.
        let room = h - k
        guard room > 0 else { return min(x, h) }
        // t / √(1 + t²) evaluated as 1 / √(1 + 1/t²): every step is a monotone, correctly rounded operation of
        // t, so the result never decreases as x grows in floating point. Large t gives 1/t² = 0 and factor 1.
        let t = (x - k) / room
        let factor = 1 / (1 + 1 / (t * t)).squareRoot()
        return min(k + room * factor, h)
    }
}

/// Peak and black luminance of a PQ mastering display, in cd/m².
public struct EDRMasteringLuminance: Hashable, Sendable {
    public let minimum: Double
    public let maximum: Double

    /// Nil unless both are finite with `0 ≤ minimum < maximum ≤ 10000`, the PQ range (SMPTE ST 2084).
    public init?(minimum: Double, maximum: Double) {
        guard minimum.isFinite, maximum.isFinite, minimum >= 0, minimum < maximum, maximum <= 10000 else { return nil }
        self.minimum = minimum
        self.maximum = maximum
    }
}

/// A `CAMetalLayer` configuration for showing color on a screen.
public enum EDRDisplayTarget: Hashable, Sendable {
    /// Display-referred linear Display P3 with SDR white at 1.0 and EDR values above it.
    case extendedLinearDisplayP3
    /// Display-referred linear Rec.2020 with SDR white at 1.0 and EDR values above it.
    case extendedLinearRec2020
    /// Rec.2100 PQ signal with HDR10 metadata for the given mastering display; for reference presets.
    case rec2100PQ(EDRMasteringLuminance)
    /// Rec.2100 HLG signal with HLG metadata; for reference presets.
    case rec2100HLG
    /// SDR Rec.709 primaries and D65 white shown through ITU-R BT.1886 with zero black (pure 2.4 power).
    case sdrRec709BT1886
    /// SDR Display P3.
    case sdrDisplayP3

    /// What `apply(to:)` sets, as plain values.
    public var configuration: EDRLayerConfiguration {
        switch self {
        case .extendedLinearDisplayP3, .extendedLinearRec2020:
            // Extended linear spaces carry values outside [0, 1]; rgba16Float holds them (CAMetalLayer pixel
            // formats). No EDR metadata, so CAMetalLayer.h renders samples without tone mapping and may clamp
            // above the current headroom; content is rolled off to the headroom first.
            .init(
                pixelFormat: .rgba16Float,
                colorSpace: .named(
                    self == .extendedLinearDisplayP3
                        ? CGColorSpace.extendedLinearDisplayP3 as String
                        : CGColorSpace.extendedLinearITUR_2020 as String),
                wantsExtendedDynamicRangeContent: true, metadata: nil, sdrWhite: 1, rollsOffToHeadroom: true)
        case .rec2100PQ(let mastering):
            // A normalized format carries the PQ signal; CAEDRMetadata.h assumes opticalOutputScale 10,000 for
            // normalized formats, and the description states it. With metadata the system may tone map.
            .init(
                pixelFormat: .rgb10a2Unorm, colorSpace: .named(CGColorSpace.itur_2100_PQ as String),
                wantsExtendedDynamicRangeContent: true,
                metadata: .hdr10(
                    minLuminance: Float(mastering.minimum), maxLuminance: Float(mastering.maximum),
                    opticalOutputScale: 10000),
                sdrWhite: nil, rollsOffToHeadroom: false)
        case .rec2100HLG:
            // CAEDRMetadata.h: HLG metadata marks scene-referred HLG content; the system applies the OOTF.
            .init(
                pixelFormat: .rgb10a2Unorm, colorSpace: .named(CGColorSpace.itur_2100_HLG as String),
                wantsExtendedDynamicRangeContent: true, metadata: .hlg, sdrWhite: nil, rollsOffToHeadroom: false)
        case .sdrRec709BT1886:
            .init(
                pixelFormat: .rgb10a2Unorm, colorSpace: .rec709BT1886, wantsExtendedDynamicRangeContent: false,
                metadata: nil, sdrWhite: nil, rollsOffToHeadroom: false)
        case .sdrDisplayP3:
            .init(
                pixelFormat: .rgb10a2Unorm, colorSpace: .named(CGColorSpace.displayP3 as String),
                wantsExtendedDynamicRangeContent: false, metadata: nil, sdrWhite: nil, rollsOffToHeadroom: false)
        }
    }

    /// Sets the layer's pixel format, color space, EDR flag and EDR metadata to `configuration`.
    public func apply(to layer: CAMetalLayer) throws { try configuration.apply(to: layer) }
}

/// The four `CAMetalLayer` properties a target sets, plus how content relates to the buffer.
public struct EDRLayerConfiguration: Hashable, Sendable {
    public let pixelFormat: MTLPixelFormat
    public let colorSpace: EDRLayerColorSpace
    public let wantsExtendedDynamicRangeContent: Bool
    /// Nil leaves `CAMetalLayer.edrMetadata` nil.
    public let metadata: EDRMetadataDescription?
    /// The buffer value of SDR white for display-referred linear targets; nil for encoded signals.
    public let sdrWhite: Double?
    /// Whether content passes through `EDRRollOff` for the screen headroom before it reaches the layer.
    public let rollsOffToHeadroom: Bool

    /// Sets `pixelFormat`, `colorspace`, `wantsExtendedDynamicRangeContent` and `edrMetadata` on the layer.
    /// The layer is unchanged when the color space cannot be created.
    public func apply(to layer: CAMetalLayer) throws {
        let space = try colorSpace.makeColorSpace()
        layer.pixelFormat = pixelFormat
        layer.colorspace = space
        layer.wantsExtendedDynamicRangeContent = wantsExtendedDynamicRangeContent
        layer.edrMetadata = metadata?.makeMetadata()
    }
}

/// The color space a layer target tags its drawables with.
public enum EDRLayerColorSpace: Hashable, Sendable {
    /// A CoreGraphics system color space, by its `CGColorSpace` name constant.
    case named(String)
    /// ITU-R BT.709-6 primaries and D65 white with the ITU-R BT.1886 zero-black EOTF (exponent 2.4), written
    /// by `ICCWriter`. Its bytes match the catalog's `rgb.709-24` entry.
    case rec709BT1886

    /// The CoreGraphics name, or PrismColor's identifier for the generated space.
    public var name: String {
        switch self {
        case .named(let name): name
        case .rec709BT1886: "PrismColor.Rec709.BT1886"
        }
    }

    /// The generated ICC profile for `.rec709BT1886`; nil for system color spaces.
    public func profile() throws -> ICCProfile? {
        guard self == .rec709BT1886 else { return nil }
        // ITU-R BT.709-6 Part 1, items 1.3 and 1.4; ITU-R BT.1886 Annex 1 with zero black.
        let tone = try GrayEncoding(white: .d65, transfer: .gamma(2.4))
        let encoding = try RGBEncoding(
            red: Chromaticity(0.64, 0.33), green: Chromaticity(0.30, 0.60), blue: Chromaticity(0.15, 0.06),
            tone: tone)
        return try ICCWriter.rgb(encoding, description: "Prism Rec.709 Display 2.4", copyright: "PrismColor")
    }

    public func makeColorSpace() throws -> CGColorSpace {
        switch self {
        case .named(let name):
            guard let space = CGColorSpace(name: name as CFString) else {
                throw ColorError("CoreGraphics has no color space named \(name).", reason: .missingSystemProfile)
            }
            return space
        case .rec709BT1886:
            guard let profile = try profile(), let space = CGColorSpace(iccData: profile.bytes as CFData) else {
                throw ColorError(
                    "CoreGraphics rejected the Rec.709 BT.1886 profile.", reason: .coreGraphicsRejectedProfile)
            }
            return space
        }
    }
}

/// `CAEDRMetadata` as plain values.
public enum EDRMetadataDescription: Hashable, Sendable {
    /// `CAEDRMetadata.hdr10(minLuminance:maxLuminance:opticalOutputScale:)`, luminance in cd/m².
    case hdr10(minLuminance: Float, maxLuminance: Float, opticalOutputScale: Float)
    /// `CAEDRMetadata.hlg`.
    case hlg

    public func makeMetadata() -> CAEDRMetadata {
        switch self {
        case .hdr10(let minimum, let maximum, let scale):
            .hdr10(minLuminance: minimum, maxLuminance: maximum, opticalOutputScale: scale)
        case .hlg: .hlg
        }
    }
}
