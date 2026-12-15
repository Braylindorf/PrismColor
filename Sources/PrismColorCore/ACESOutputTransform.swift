// Derived from the Academy Color Encoding System (ACES) 2.0 transforms in `aces-aswf/aces-core` and
// `aces-aswf/aces-output`, rewritten in Swift and Metal for PrismColor. See NOTICE.
// Copyright Contributors to the ACES Project.
// SPDX-License-Identifier: Apache-2.0

import Foundation
import simd

// The ACES 2.0 Output Transform for a display preset, forward and inverse, on the CPU and in Metal.
//
// The Academy's ACES 2.0 Output Transform documentation (docs.acescentral.com, Output Transforms) names the
// presets, their limiting primaries, creative white and display encodings. The steps around the rendering
// (the peak clamp, white scaling for a creative white other than the encoding white, the matrix to the
// encoding primaries and the display encodings themselves) are defined, like the rendering, by the Academy's
// Apache-2.0 CTL in `aces-aswf/aces-core` at `ACES2.referenceCommit`; each preset's parameters are those of
// its file in `aces-aswf/aces-output` at `ACES2.presetCommit`. The equations below are derived from them in
// this engine's own structure; a comment of the form "ACES 2.0 CTL, aces-core 069b0bc, lib/<file>,
// <function>" or "ACES 2.0 CTL, aces-output 6d8f907, <path>" marks each value that only the CTL states.

extension ACES2 {
    /// The `aces-aswf/aces-output` commit whose preset files give each Academy preset's peak, limiting
    /// primaries, encoding primaries, display encoding and white scaling for `VideoBehaviorVersion.v1`.
    public static let presetCommit = "6d8f9071a67b044bac0fbcb3d51ad0543f065e66"
}

// MARK: - Display encodings

/// A display transfer function of the ACES 2.0 presets, applied to display-linear light after the Output
/// Transform. ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.DisplayEncoding.ctl, eotf_inv and eotf.
public enum ACESDisplayTransfer: String, Hashable, Sendable, CaseIterable {
    /// ITU-R BT.1886 with zero black and white at 100 cd/m²: V = L^(1/2.4), L relative to 100 cd/m².
    case bt1886
    /// A pure 2.2 power on light relative to 100 cd/m².
    case gamma22
    /// The IEC 61966-2-1 piecewise sRGB curve in the continuous form the CTL evaluates (`moncurve_inv`,
    /// gamma 2.4, offset 0.055, whose linear segment ends where the two pieces meet with equal slope), on
    /// light relative to 100 cd/m².
    case sRGBPiecewise
    /// SMPTE ST 2084 on absolute cd/m².
    case pq
    /// ITU-R BT.2100 HLG for a 1000 cd/m² display with zero black and system gamma 1.2, from absolute
    /// cd/m² (the CTL's PQ → HLG conversion of Report ITU-R BT.2390 §7).
    case hlg
}

/// The display encoding an ACES 2.0 preset implies: the encoding primaries and calibration white, and the
/// transfer function. The Output Transform stage ends in display-linear light in these primaries in absolute
/// cd/m², before the transfer function; `encodingStages` and `decodingStages` are the existing plan stages
/// that add and remove it.
public struct ACESDisplayEncoding: Hashable, Sendable {
    public let primaries: ACESPrimaries
    public let transfer: ACESDisplayTransfer

    /// Display light at signal 1 for the relative transfers (BT.1886, gamma 2.2, sRGB): the CTL's
    /// `ref_luminance`, 100 cd/m² (ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl).
    public static let relativeWhite = ACESToneScale.normalizedWhite
    /// The HLG display's nominal peak and system gamma: ACES 2.0 CTL, aces-core 069b0bc,
    /// lib/Lib.Academy.DisplayEncoding.ctl, ST2084_to_HLG_1000nits_f3 (`L_w`, `gamma`).
    public static let hlgPeak = 1000.0
    public static let hlgSystemGamma = 1.2

    public init(primaries: ACESPrimaries, transfer: ACESDisplayTransfer) {
        self.primaries = primaries
        self.transfer = transfer
    }

    /// The transfer function's encoding direction maps the linear light it receives (relative to
    /// `relativeWhite` for SDR transfers, absolute cd/m² for PQ, HLG scene light for HLG) to the signal.
    public var transferFunction: TransferFunction {
        switch transfer {
        case .bt1886: .gamma(2.4)
        case .gamma22: .gamma(2.2)
        case .sRGBPiecewise: Self.sRGBPiecewise
        case .pq: .pq
        case .hlg: .hlg
        }
    }

    /// Plan stages from the Output Transform's display-linear cd/m² to the display signal. Their input is
    /// non-negative, so each transfer's handling of negative values plays no part.
    public var encodingStages: [TransformStage] {
        let f = transferFunction
        let curves = (0..<3).map { TransformStage.transfer(channel: $0, function: f, encoding: true) }
        switch transfer {
        case .pq: return curves
        case .hlg:
            return [.hlgDisplay(peak: Self.hlgPeak, gamma: Self.hlgSystemGamma, inverse: true)] + curves
        case .bt1886, .gamma22, .sRGBPiecewise: return [Self.scale(1 / Self.relativeWhite)] + curves
        }
    }

    /// Plan stages from the display signal to display-linear cd/m², the inverse of `encodingStages` for
    /// signals in [0, 1].
    public var decodingStages: [TransformStage] {
        let f = transferFunction
        let curves = (0..<3).map { TransformStage.transfer(channel: $0, function: f, encoding: false) }
        switch transfer {
        case .pq: return curves
        case .hlg:
            return curves + [.hlgDisplay(peak: Self.hlgPeak, gamma: Self.hlgSystemGamma, inverse: false)]
        case .bt1886, .gamma22, .sRGBPiecewise: return curves + [Self.scale(Self.relativeWhite)]
        }
    }

    private static func scale(_ s: Double) -> TransformStage {
        let f = Float(s)
        return .matrix(SIMD4(f, 0, 0, 0), SIMD4(0, f, 0, 0), SIMD4(0, 0, f, 0))
    }

    /// `moncurve` with gamma 2.4 and offset 0.055 as an ICC type 3 parametric curve: (x + 0.055) / 1.055
    /// raised to 2.4 above 0.055 / 1.4, and the tangent line through the origin below (ACES 2.0 CTL,
    /// aces-core 069b0bc, lib/Lib.Academy.DisplayEncoding.ctl, moncurve_fwd and moncurve_inv, `fs` and `xb`).
    static let sRGBPiecewise: TransferFunction = {
        let gamma = 2.4
        let offset = 0.055
        let slope = (gamma - 1) / offset * pow(offset * gamma / ((gamma - 1) * (1 + offset)), gamma)
        let parameters = [gamma, 1 / (1 + offset), offset / (1 + offset), slope, offset / (gamma - 1)]
        // The parameters are fixed, finite and positive, so the curve always validates.
        guard let curve = try? ParametricCurve(type: 3, parameters: parameters) else { return .sRGB }
        return .parametric(curve)
    }()
}

// MARK: - Presets

/// The Academy's ACES 2.0 Output Transform presets this engine reproduces. Each case is named after, and
/// its raw value is, the Academy preset name `<limiting>_<peak>_in_<encoding>_<transfer>`; its parameters
/// are those of `d65/…` or `d60/…/Output.Academy.<name>.ctl` in `aces-aswf/aces-output` at
/// `ACES2.presetCommit`. A D60 preset ("D60 simulation") keeps the ACES white as the creative white on a
/// D65 display and scales white so the largest channel of that white reaches the peak; a D65 preset renders
/// ACES neutrals to D65.
public enum ACESOutputPreset: String, Hashable, Sendable, CaseIterable {
    case rec709D65_100nit_in_Rec709D65_BT1886 = "Rec709-D65_100nit_in_Rec709-D65_BT1886"
    case rec709D60_100nit_in_Rec709D65_BT1886 = "Rec709-D60_100nit_in_Rec709-D65_BT1886"
    case p3D65_100nit_in_P3D65_sRGBPiecewise = "P3-D65_100nit_in_P3-D65_sRGB-Piecewise"
    case p3D60_100nit_in_P3D65_sRGBPiecewise = "P3-D60_100nit_in_P3-D65_sRGB-Piecewise"
    case p3D65_500nit_in_Rec2100D65_ST2084 = "P3-D65_500nit_in_Rec2100-D65_ST2084"
    case p3D65_1000nit_in_Rec2100D65_ST2084 = "P3-D65_1000nit_in_Rec2100-D65_ST2084"
    case p3D65_2000nit_in_Rec2100D65_ST2084 = "P3-D65_2000nit_in_Rec2100-D65_ST2084"
    case p3D65_4000nit_in_Rec2100D65_ST2084 = "P3-D65_4000nit_in_Rec2100-D65_ST2084"
    case rec2100D65_500nit_in_Rec2100D65_ST2084 = "Rec2100-D65_500nit_in_Rec2100-D65_ST2084"
    case rec2100D65_1000nit_in_Rec2100D65_ST2084 = "Rec2100-D65_1000nit_in_Rec2100-D65_ST2084"
    case rec2100D65_2000nit_in_Rec2100D65_ST2084 = "Rec2100-D65_2000nit_in_Rec2100-D65_ST2084"
    case rec2100D65_4000nit_in_Rec2100D65_ST2084 = "Rec2100-D65_4000nit_in_Rec2100-D65_ST2084"
    case p3D65_1000nit_in_Rec2100D65_HLG = "P3-D65_1000nit_in_Rec2100-D65_HLG"

    /// The Academy preset name.
    public var academyName: String { rawValue }

    /// The Academy transform ID of the forward or inverse preset.
    public func transformID(inverse: Bool = false) -> String {
        "urn:ampas:aces:transformId:v2.0:" + (inverse ? "InvOutput" : "Output") + ".Academy." + rawValue + ".a2.v1"
    }

    /// The peak luminance the tone scale targets, in cd/m² (`peakLuminance`).
    public var peakLuminance: Double {
        switch self {
        case .rec709D65_100nit_in_Rec709D65_BT1886, .rec709D60_100nit_in_Rec709D65_BT1886,
            .p3D65_100nit_in_P3D65_sRGBPiecewise, .p3D60_100nit_in_P3D65_sRGBPiecewise:
            100
        case .p3D65_500nit_in_Rec2100D65_ST2084, .rec2100D65_500nit_in_Rec2100D65_ST2084: 500
        case .p3D65_1000nit_in_Rec2100D65_ST2084, .rec2100D65_1000nit_in_Rec2100D65_ST2084,
            .p3D65_1000nit_in_Rec2100D65_HLG:
            1000
        case .p3D65_2000nit_in_Rec2100D65_ST2084, .rec2100D65_2000nit_in_Rec2100D65_ST2084: 2000
        case .p3D65_4000nit_in_Rec2100D65_ST2084, .rec2100D65_4000nit_in_Rec2100D65_ST2084: 4000
        }
    }

    /// The limiting primaries and creative white (`limitingPri`).
    public var limitingPrimaries: ACESPrimaries {
        switch self {
        case .rec709D65_100nit_in_Rec709D65_BT1886: ACESPresetPrimaries.rec709
        case .rec709D60_100nit_in_Rec709D65_BT1886: ACESPresetPrimaries.rec709D60
        case .p3D65_100nit_in_P3D65_sRGBPiecewise, .p3D65_500nit_in_Rec2100D65_ST2084,
            .p3D65_1000nit_in_Rec2100D65_ST2084, .p3D65_2000nit_in_Rec2100D65_ST2084,
            .p3D65_4000nit_in_Rec2100D65_ST2084, .p3D65_1000nit_in_Rec2100D65_HLG:
            ACESPresetPrimaries.p3
        case .p3D60_100nit_in_P3D65_sRGBPiecewise: ACESPresetPrimaries.p3D60
        case .rec2100D65_500nit_in_Rec2100D65_ST2084, .rec2100D65_1000nit_in_Rec2100D65_ST2084,
            .rec2100D65_2000nit_in_Rec2100D65_ST2084, .rec2100D65_4000nit_in_Rec2100D65_ST2084:
            ACESPresetPrimaries.rec2100
        }
    }

    /// The display encoding (`encodingPri` and `eotf_enum`).
    public var encoding: ACESDisplayEncoding {
        switch self {
        case .rec709D65_100nit_in_Rec709D65_BT1886, .rec709D60_100nit_in_Rec709D65_BT1886:
            ACESDisplayEncoding(primaries: ACESPresetPrimaries.rec709, transfer: .bt1886)
        case .p3D65_100nit_in_P3D65_sRGBPiecewise, .p3D60_100nit_in_P3D65_sRGBPiecewise:
            ACESDisplayEncoding(primaries: ACESPresetPrimaries.p3, transfer: .sRGBPiecewise)
        case .p3D65_1000nit_in_Rec2100D65_HLG:
            ACESDisplayEncoding(primaries: ACESPresetPrimaries.rec2100, transfer: .hlg)
        case .p3D65_500nit_in_Rec2100D65_ST2084, .p3D65_1000nit_in_Rec2100D65_ST2084,
            .p3D65_2000nit_in_Rec2100D65_ST2084, .p3D65_4000nit_in_Rec2100D65_ST2084,
            .rec2100D65_500nit_in_Rec2100D65_ST2084, .rec2100D65_1000nit_in_Rec2100D65_ST2084,
            .rec2100D65_2000nit_in_Rec2100D65_ST2084, .rec2100D65_4000nit_in_Rec2100D65_ST2084:
            ACESDisplayEncoding(primaries: ACESPresetPrimaries.rec2100, transfer: .pq)
        }
    }

    /// Whether the output is scaled so the creative white's largest encoding channel reaches the peak
    /// (`scale_white`): true exactly for the D60 presets.
    public var scalesWhite: Bool {
        self == .rec709D60_100nit_in_Rec709D65_BT1886 || self == .p3D60_100nit_in_P3D65_sRGBPiecewise
    }
}

/// The preset files' chromaticities: ITU-R BT.709, P3 and ITU-R BT.2100 primaries, with D65 or with the ACES
/// white (ACES 2.0 CTL, aces-output 6d8f907, `limitingPri` and `encodingPri` of each preset file).
enum ACESPresetPrimaries {
    static let rec709 = make((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), .d65)
    static let rec709D60 = make((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), .acesWhite)
    static let p3 = make((0.680, 0.320), (0.265, 0.690), (0.150, 0.060), .d65)
    static let p3D60 = make((0.680, 0.320), (0.265, 0.690), (0.150, 0.060), .acesWhite)
    static let rec2100 = make((0.708, 0.292), (0.170, 0.797), (0.131, 0.046), .d65)

    private static func make(
        _ r: (Double, Double), _ g: (Double, Double), _ b: (Double, Double), _ white: Chromaticity
    ) -> ACESPrimaries {
        // Fixed published chromaticities, all finite with a nonsingular matrix, so construction never throws.
        try! ACESPrimaries(
            red: Chromaticity(r.0, r.1), green: Chromaticity(g.0, g.1), blue: Chromaticity(b.0, b.1), white: white)
    }
}

// MARK: - Output Transform

/// An ACES 2.0 Output Transform that cannot be built.
public enum ACESOutputTransformError: Error, Hashable, Sendable {
    /// The peak or limiting primaries are rejected by the rendering target.
    case target(ACESRenderingTargetError)
    /// The HLG encoding is defined for a display of `ACESDisplayEncoding.hlgPeak`; a higher peak would clip.
    case peakAboveEncoding(peak: Double, limit: Double)
    /// The limiting white has no positive channel in the encoding primaries, so it cannot be scaled.
    case whiteOutsideEncoding
}

/// The ACES 2.0 Output Transform for one display: the rendering of `ACESRenderingTarget` followed by white
/// limiting, white scaling and the matrix to the encoding primaries, forward or inverse.
///
/// Stage domains, which `TransformStage.aces2Output` keeps:
/// - Forward input: linear ACES2065-1 (AP0) RGB, relative scene light (1 is the 100 cd/m² reference).
/// - Forward output: display-linear RGB in `encoding.primaries`, absolute cd/m², before the display transfer
///   function. The limiting RGB is clamped to [0, peak / 100], scaled by `whiteScale`, converted to the
///   encoding primaries and clamped below at 0, as the CTL's `main`, apply_white_scale and eotf_inv do, so
///   channels are non-negative and reach past the peak only through a negative entry of `limitToDisplay`
///   (P3-D65 limited in Rec.2100: blue up to 1.0012 × peak). Append `encoding.encodingStages` for the display
///   signal.
/// - Inverse input: display-linear RGB in `encoding.primaries`, absolute cd/m² (`encoding.decodingStages`
///   produce it). It is converted to the limiting primaries, unscaled and clamped to [0, 1] when the white is
///   scaled, clamped to [0, peak / 100], then rendered backwards to AP0. Inverse output: linear AP0.
///
/// Negative and out-of-range AP0 is handled as the CTL does: converted to AP1, clamped to
/// [0, `target.toneScale.forwardLimit`] and converted back, so negative AP1 channels render as zero. Input
/// whose largest magnitude exceeds `ACESAppearanceModel.magnitudeLimit` is first scaled down to it along its
/// direction, so the matrices cannot overflow in `Float`. Finite input gives finite output.
///
/// ACES 2.0 as defined by `ACES2.referenceCommit` and `ACES2.presetCommit` (`VideoBehaviorVersion.v1`).
public struct ACESOutputTransform: Sendable {
    public let target: ACESRenderingTarget
    public let encoding: ACESDisplayEncoding
    /// Whether the creative white is scaled so its largest encoding channel reaches the peak.
    public let scalesWhite: Bool
    /// False renders AP0 to display light; true inverts it.
    public let inverse: Bool
    /// Limiting RGB → encoding RGB, the plain RGB → XYZ → RGB matrix without chromatic adaptation
    /// (ACES 2.0 CTL, aces-output 6d8f907, `MATRIX_limit_to_display` of each preset file).
    public let limitToDisplay: simd_double3x3
    /// The factor applied after the peak clamp: 1 / the largest channel of `limitToDisplay` · (1, 1, 1) when
    /// `scalesWhite`, otherwise 1 (ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.DisplayEncoding.ctl,
    /// apply_white_scale).
    public let whiteScale: Double
    let kernel: ACESOutputKernel<Double>
    let floatKernel: ACESOutputKernel<Float>
    let floatTables: ACESGamutTableKernel<Float>
    /// The kernel's coefficients followed by the target's tables, as the Metal stage uploads them.
    let coefficients: [Float]

    public var behavior: VideoBehaviorVersion { target.behavior }
    public var peakLuminance: Double { target.peakLuminance }
    public var limitingPrimaries: ACESPrimaries { target.limitingPrimaries }

    /// Builds the transform for a display with peak `peakLuminance` cd/m² limited to `limitingPrimaries`
    /// (whose white is the creative white) and encoded with `encoding`. Throws when the rendering target
    /// cannot be built, when an HLG peak exceeds `ACESDisplayEncoding.hlgPeak`, or when white scaling is
    /// requested and the limiting white has no positive encoding channel.
    public init(
        peakLuminance: Double, limitingPrimaries: ACESPrimaries, encoding: ACESDisplayEncoding,
        scalesWhite: Bool = false, inverse: Bool = false, behavior: VideoBehaviorVersion = .v1
    ) throws(ACESOutputTransformError) {
        let target: ACESRenderingTarget
        do throws(ACESRenderingTargetError) {
            target = try ACESRenderingTarget(
                peakLuminance: peakLuminance, limitingPrimaries: limitingPrimaries, behavior: behavior)
        } catch {
            throw .target(error)
        }
        if encoding.transfer == .hlg, peakLuminance > ACESDisplayEncoding.hlgPeak {
            throw .peakAboveEncoding(peak: peakLuminance, limit: ACESDisplayEncoding.hlgPeak)
        }
        let matrix = encoding.primaries.rgbToXYZ.inverse * limitingPrimaries.rgbToXYZ
        let white = matrix * SIMD3(repeating: 1)
        let largest = white.max()
        guard !scalesWhite || (largest > 0 && largest.isFinite) else { throw .whiteOutsideEncoding }
        self.init(
            target: target, encoding: encoding, scalesWhite: scalesWhite, inverse: inverse,
            limitToDisplay: matrix, whiteScale: scalesWhite ? 1 / largest : 1)
    }

    /// The Academy preset `preset`, forward or inverse.
    public static func preset(
        _ preset: ACESOutputPreset, inverse: Bool = false, behavior: VideoBehaviorVersion = .v1
    ) throws(ACESOutputTransformError) -> ACESOutputTransform {
        try ACESOutputTransform(
            peakLuminance: preset.peakLuminance, limitingPrimaries: preset.limitingPrimaries,
            encoding: preset.encoding, scalesWhite: preset.scalesWhite, inverse: inverse, behavior: behavior)
    }

    private init(
        target: ACESRenderingTarget, encoding: ACESDisplayEncoding, scalesWhite: Bool, inverse: Bool,
        limitToDisplay: simd_double3x3, whiteScale: Double
    ) {
        self.target = target
        self.encoding = encoding
        self.scalesWhite = scalesWhite
        self.inverse = inverse
        self.limitToDisplay = limitToDisplay
        self.whiteScale = whiteScale
        switch target.behavior {
        case .v1, .v2:
            let ap0ToAP1 = ACESPrimaries.ap1.rgbToXYZ.inverse * ACESPrimaries.ap0.rgbToXYZ
            let peak = target.peakLuminance / ACESToneScale.normalizedWhite
            kernel = ACESOutputKernel(
                ap0ToAP1: ACESMatrix(ap0ToAP1), ap1ToAP0: ACESMatrix(ap0ToAP1.inverse),
                limitToDisplay: ACESMatrix(limitToDisplay), displayToLimit: ACESMatrix(limitToDisplay.inverse),
                forwardLimit: target.toneScale.forwardLimit, peak: peak, whiteScale: whiteScale,
                inverseWhiteScale: 1 / whiteScale,
                // Undoing the white scale clamps to [0, 1] (apply_white_scale with `invert`); without white
                // scaling the peak clamp that follows is the only limit.
                whiteLimit: scalesWhite ? 1 : peak,
                input: target.inputModel.kernel, limiting: target.limitingModel.kernel, tone: target.toneScale.kernel,
                chroma: target.chroma, gamut: target.gamut)
        }
        let values = kernel.coefficients.map { Float($0) } + target.tables.coefficients.map { Float($0) }
        coefficients = values
        let split = ACESOutputKernel<Float>.coefficientCount
        floatKernel = ACESOutputKernel(coefficients: Array(values[..<split]))
        floatTables = ACESGamutTableKernel(coefficients: Array(values[split...]))
    }

    /// The same transform in the other direction; it shares this transform's tables.
    public func reversed() -> ACESOutputTransform {
        ACESOutputTransform(
            target: target, encoding: encoding, scalesWhite: scalesWhite, inverse: !inverse,
            limitToDisplay: limitToDisplay, whiteScale: whiteScale)
    }

    /// Linear AP0 → display-linear RGB in the encoding primaries in cd/m², whatever `inverse` says.
    public func displayLight(fromACES aces: SIMD3<Double>) -> SIMD3<Double> {
        let v = kernel.forward((aces.x, aces.y, aces.z), tables: target.tables)
        return SIMD3(v.0, v.1, v.2)
    }

    /// Display-linear RGB in the encoding primaries in cd/m² → linear AP0, whatever `inverse` says.
    public func aces(fromDisplayLight rgb: SIMD3<Double>) -> SIMD3<Double> {
        let v = kernel.inverse((rgb.x, rgb.y, rgb.z), tables: target.tables)
        return SIMD3(v.0, v.1, v.2)
    }

    /// The transform in its direction: `displayLight(fromACES:)`, or `aces(fromDisplayLight:)` when `inverse`.
    public func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        inverse ? aces(fromDisplayLight: rgb) : displayLight(fromACES: rgb)
    }

    /// The `Float` port in the transform's direction, from the same coefficients the Metal stage uploads.
    package func evaluateFloat(_ rgb: SIMD3<Float>) -> SIMD3<Float> {
        let v =
            inverse
            ? floatKernel.inverse((rgb.x, rgb.y, rgb.z), tables: floatTables)
            : floatKernel.forward((rgb.x, rgb.y, rgb.z), tables: floatTables)
        return SIMD3(v.0, v.1, v.2)
    }
}

extension ACESOutputTransform: Hashable {
    public static func == (lhs: Self, rhs: Self) -> Bool {
        lhs.target == rhs.target && lhs.encoding == rhs.encoding && lhs.scalesWhite == rhs.scalesWhite
            && lhs.inverse == rhs.inverse
    }

    public func hash(into hasher: inout Hasher) {
        hasher.combine(target)
        hasher.combine(encoding)
        hasher.combine(scalesWhite)
        hasher.combine(inverse)
    }
}

extension ACESOutputTransform: AnalyticStage {
    package func validate() throws {
        guard coefficients.count == Self.coefficientCount, coefficients.allSatisfy(\.isFinite) else {
            throw ColorError("ACES 2.0 Output Transform coefficients do not fit Float.", reason: .unsupportedConversion)
        }
    }

    /// The number of floats the Metal stage appends to `curves`: the kernel's coefficients, then the tables.
    static var coefficientCount: Int {
        ACESOutputKernel<Float>.coefficientCount + ACESGamutTableKernel<Float>.coefficientCount
    }

    /// One MSL temporary per kernel operation, emitted from the generic kernel with `ACESShaderValue`, and
    /// bounded loops for the table searches. Every preset-dependent value is read from `curves`, so the
    /// source depends only on the direction and `base`.
    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        try validate()
        let program = ACESShaderProgram()
        let count = ACESOutputKernel<ACESShaderValue>.coefficientCount
        let kernel = ACESOutputKernel(coefficients: (0..<count).map { program.named("c[\($0)]") })
        let tables = ACESShaderTables(program: program, offset: count)
        let rgb = (program.named("v.x"), program.named("v.y"), program.named("v.z"))
        let out = inverse ? kernel.inverse(rgb, tables: tables) : kernel.forward(rgb, tables: tables)
        let source =
            "{ device const float* c = curves + \(base);\n" + program.lines.joined(separator: "\n")
            + "\nv.xyz = float3(\(out.0.source), \(out.1.source), \(out.2.source)); }\n"
        return (source, coefficients)
    }
}

// MARK: - Generic kernel

/// The hue-indexed lookups the Output Transform reads, so the CPU tables and the Metal stage's buffer
/// searches drive the same kernel.
protocol ACESHueLookup {
    associatedtype Scalar: ACESScalar
    func cusp(hue: Scalar) -> (Scalar, Scalar)
    func reach(hue: Scalar) -> Scalar
    func upperHullInverseGamma(hue: Scalar) -> Scalar
}

extension ACESGamutTableKernel: ACESHueLookup {
    typealias Scalar = S
}

/// The per-sample Output Transform, generic so the `Double` reference, the `Float` port and the Metal stage
/// instantiate the same equations. It composes the appearance, tone, chroma and gamut kernels exactly as
/// `ACESRenderingTarget`'s operations do, including their ±`magnitudeLimit` bounds.
struct ACESOutputKernel<S: ACESScalar> {
    let ap0ToAP1, ap1ToAP0, limitToDisplay, displayToLimit: ACESMatrix<S>
    /// The AP1 clamp's upper limit, the peak relative to 100 cd/m², the white scale and its reciprocal, and
    /// the clamp applied when the white scale is undone.
    let forwardLimit, peak, whiteScale, inverseWhiteScale, whiteLimit: S
    let input, limiting: ACESAppearanceKernel<S>
    let tone: ACESToneKernel<S>
    let chroma: ACESChromaCompressionKernel<S>
    let gamut: ACESGamutCompressionKernel<S>

    init(
        ap0ToAP1: ACESMatrix<S>, ap1ToAP0: ACESMatrix<S>, limitToDisplay: ACESMatrix<S>, displayToLimit: ACESMatrix<S>,
        forwardLimit: S, peak: S, whiteScale: S, inverseWhiteScale: S, whiteLimit: S, input: ACESAppearanceKernel<S>,
        limiting: ACESAppearanceKernel<S>, tone: ACESToneKernel<S>, chroma: ACESChromaCompressionKernel<S>,
        gamut: ACESGamutCompressionKernel<S>
    ) {
        self.ap0ToAP1 = ap0ToAP1
        self.ap1ToAP0 = ap1ToAP0
        self.limitToDisplay = limitToDisplay
        self.displayToLimit = displayToLimit
        self.forwardLimit = forwardLimit
        self.peak = peak
        self.whiteScale = whiteScale
        self.inverseWhiteScale = inverseWhiteScale
        self.whiteLimit = whiteLimit
        self.input = input
        self.limiting = limiting
        self.tone = tone
        self.chroma = chroma
        self.gamut = gamut
    }

    static var limit: S { S(ACESRenderingTarget.magnitudeLimit) }
    static func bounded(_ x: S) -> S { S.clamp(x, S(0) - limit, limit) }
    static var white: S { S(ACESToneScale.normalizedWhite) }

    /// AP0 → display-linear encoding RGB in cd/m².
    func forward<T: ACESHueLookup>(_ rgb: (S, S, S), tables: T) -> (S, S, S) where T.Scalar == S {
        let limit = Self.limit
        let largest = S.maximum(S.maximum(S.magnitude(rgb.0), S.magnitude(rgb.1)), S.magnitude(rgb.2))
        let fit = S.below(limit, largest, { limit / largest }, { S(1) })
        // ACES 2.0 CTL, aces-core 069b0bc, lib/Lib.Academy.OutputTransform.ctl, clamp_AP0_to_AP1.
        let ap1 = ap0ToAP1.apply((rgb.0 * fit, rgb.1 * fit, rgb.2 * fit))
        let clamped = (
            S.clamp(ap1.0, S(0), forwardLimit), S.clamp(ap1.1, S(0), forwardLimit), S.clamp(ap1.2, S(0), forwardLimit)
        )
        let jmh = input.jmh(fromRGB: ap1ToAP0.apply(clamped))
        let h = jmh.2
        let reach = tables.reach(hue: h)
        // Tone scale and chroma compression (ACESRenderingTarget.toneMapAndCompressChroma).
        let j = Self.bounded(jmh.0)
        let jt = Self.bounded(ACESChromaCompressionKernel.toneMappedLightness(j, appearance: input, tone: tone))
        let m = Self.bounded(
            chroma.compress(
                lightness: j, colorfulness: Self.bounded(jmh.1), hue: h, toneMappedLightness: jt, reach: reach))
        // Gamut compression (ACESRenderingTarget.compressGamut); J_t and M are already bounded.
        let cusp = tables.cusp(hue: h)
        let compressed = gamut.forward(
            lightness: jt, colorfulness: m, cuspLightness: cusp.0, cuspColorfulness: cusp.1,
            upperHullInverseGamma: tables.upperHullInverseGamma(hue: h), reach: reach)
        let limited = limiting.rgb(fromJMh: (compressed.0, compressed.1, h))
        // White limiting, white scaling and the encoding matrix, then eotf_inv's clamp of negatives (ACES 2.0
        // CTL, aces-core 069b0bc, lib/Lib.Academy.DisplayEncoding.ctl, apply_white_scale, display_encoding and
        // eotf_inv), in cd/m².
        let scaled = (
            S.clamp(limited.0, S(0), peak) * whiteScale, S.clamp(limited.1, S(0), peak) * whiteScale,
            S.clamp(limited.2, S(0), peak) * whiteScale
        )
        let display = limitToDisplay.apply(scaled)
        return (
            S.maximum(display.0, S(0)) * Self.white, S.maximum(display.1, S(0)) * Self.white,
            S.maximum(display.2, S(0)) * Self.white
        )
    }

    /// Display-linear encoding RGB in cd/m² → AP0.
    func inverse<T: ACESHueLookup>(_ rgb: (S, S, S), tables: T) -> (S, S, S) where T.Scalar == S {
        let white = Self.white
        let display = displayToLimit.apply((rgb.0 / white, rgb.1 / white, rgb.2 / white))
        func limited(_ x: S) -> S { S.clamp(S.clamp(x * inverseWhiteScale, S(0), whiteLimit), S(0), peak) }
        let jmh = limiting.jmh(fromRGB: (limited(display.0), limited(display.1), limited(display.2)))
        let h = jmh.2
        let reach = tables.reach(hue: h)
        let cusp = tables.cusp(hue: h)
        let decompressed = gamut.inverse(
            lightness: Self.bounded(jmh.0), colorfulness: Self.bounded(jmh.1), cuspLightness: cusp.0,
            cuspColorfulness: cusp.1, upperHullInverseGamma: tables.upperHullInverseGamma(hue: h), reach: reach)
        // ACESRenderingTarget.decompressChromaAndInvertToneMap.
        let jt = Self.bounded(decompressed.0)
        let j = Self.bounded(ACESChromaCompressionKernel.sceneLightness(jt, appearance: input, tone: tone))
        let m = Self.bounded(
            chroma.decompress(
                toneMappedLightness: jt, colorfulness: Self.bounded(decompressed.1), hue: h, lightness: j,
                reach: reach))
        return input.rgb(fromJMh: (j, m, h))
    }

    /// The scalars before the sub-kernels' coefficients.
    static var headCount: Int { 4 * 9 + 5 }

    /// The number of scalars in `coefficients`.
    static var coefficientCount: Int {
        headCount + 2 * ACESAppearanceKernel<S>.coefficientCount + ACESToneKernel<S>.coefficientCount
            + ACESChromaCompressionKernel<S>.coefficientCount + ACESGamutCompressionKernel<S>.coefficientCount
    }

    /// Every scalar in a fixed order: `ap0ToAP1`, `ap1ToAP0`, `limitToDisplay` and `displayToLimit` row-major,
    /// `forwardLimit`, `peak`, `whiteScale`, `inverseWhiteScale`, `whiteLimit`, then the coefficients of
    /// `input`, `limiting`, `tone`, `chroma` and `gamut`.
    var coefficients: [S] {
        ap0ToAP1.entries + ap1ToAP0.entries + limitToDisplay.entries + displayToLimit.entries
            + [forwardLimit, peak, whiteScale, inverseWhiteScale, whiteLimit] + input.coefficients
            + limiting.coefficients + tone.coefficients + chroma.coefficients + gamut.coefficients
    }

    init(coefficients c: [S]) {
        precondition(c.count == Self.coefficientCount)
        func matrix(_ i: Int) -> ACESMatrix<S> { ACESMatrix(entries: Array(c[(9 * i)..<(9 * i + 9)])) }
        var offset = Self.headCount
        func take(_ n: Int) -> [S] {
            defer { offset += n }
            return Array(c[offset..<(offset + n)])
        }
        let appearance = ACESAppearanceKernel<S>.coefficientCount
        self.init(
            ap0ToAP1: matrix(0), ap1ToAP0: matrix(1), limitToDisplay: matrix(2), displayToLimit: matrix(3),
            forwardLimit: c[36], peak: c[37], whiteScale: c[38], inverseWhiteScale: c[39], whiteLimit: c[40],
            input: ACESAppearanceKernel(coefficients: take(appearance)),
            limiting: ACESAppearanceKernel(coefficients: take(appearance)),
            tone: ACESToneKernel(coefficients: take(ACESToneKernel<S>.coefficientCount)),
            chroma: ACESChromaCompressionKernel(coefficients: take(ACESChromaCompressionKernel<S>.coefficientCount)),
            gamut: ACESGamutCompressionKernel(coefficients: take(ACESGamutCompressionKernel<S>.coefficientCount)))
    }
}

extension ACESOutputKernel: Sendable where S: Sendable {}

// MARK: - Metal emission

/// The statements of one Metal stage, in order. Each `ACESShaderValue` operation appends one temporary.
final class ACESShaderProgram {
    private(set) var lines: [String] = []
    private var counter = 0

    /// A fresh temporary name.
    func name() -> String {
        defer { counter += 1 }
        return "t\(counter)"
    }

    /// A value read by name (a coefficient or an input lane), with no statement of its own.
    func named(_ source: String) -> ACESShaderValue { ACESShaderValue(source: source, program: self) }

    /// Binds `expression` to a new `float` temporary.
    func bind(_ expression: String) -> ACESShaderValue {
        let n = name()
        lines.append("float \(n) = \(expression);")
        return named(n)
    }

    /// Binds `expression` to a new `int` temporary and returns its name.
    func bindInteger(_ expression: String) -> String {
        let n = name()
        lines.append("int \(n) = \(expression);")
        return n
    }

    func append(_ line: String) { lines.append(line) }
}

/// An MSL `float` value of the Output Transform stage. Operations on values tied to a program bind their
/// result to a temporary, so no subexpression is written twice; operations on literals alone stay inline.
/// Both branches of `below` are evaluated, and the selection is a ternary on their temporaries. The hue's
/// arctangent uses `precise::atan2`: the fast form returns NaN for (0, 0), which an exact neutral produces.
struct ACESShaderValue: ACESScalar {
    let source: String
    let program: ACESShaderProgram?

    init(_ value: Double) {
        source = ShaderScalar(value).source
        program = nil
    }

    init(source: String, program: ACESShaderProgram?) {
        self.source = source
        self.program = program
    }

    private static func make(_ expression: String, _ operands: Self...) -> Self {
        guard let program = operands.lazy.compactMap(\.program).first else {
            return Self(source: "(" + expression + ")", program: nil)
        }
        return program.bind(expression)
    }

    private static func call(_ function: String, _ operands: Self...) -> Self {
        let arguments = operands.map(\.source).joined(separator: ", ")
        guard let program = operands.lazy.compactMap(\.program).first else {
            return Self(source: function + "(" + arguments + ")", program: nil)
        }
        return program.bind(function + "(" + arguments + ")")
    }

    static func + (lhs: Self, rhs: Self) -> Self { make("\(lhs.source) + \(rhs.source)", lhs, rhs) }
    static func - (lhs: Self, rhs: Self) -> Self { make("\(lhs.source) - \(rhs.source)", lhs, rhs) }
    static func * (lhs: Self, rhs: Self) -> Self { make("\(lhs.source) * \(rhs.source)", lhs, rhs) }
    static func / (lhs: Self, rhs: Self) -> Self { make("\(lhs.source) / \(rhs.source)", lhs, rhs) }
    static func power(_ x: Self, _ y: Self) -> Self { call("pow", x, y) }
    static func maximum(_ x: Self, _ y: Self) -> Self { call("max", x, y) }
    static func minimum(_ x: Self, _ y: Self) -> Self { call("min", x, y) }
    static func magnitude(_ x: Self) -> Self { call("abs", x) }
    static func signed(_ x: Self, _ y: Self) -> Self { call("copysign", x, y) }
    static func naturalLog(_ x: Self) -> Self { call("log", x) }
    static func exponential(_ x: Self) -> Self { call("exp", x) }
    static func logTen(_ x: Self) -> Self { call("log10", x) }
    static func logTwo(_ x: Self) -> Self { call("log2", x) }
    static func expTwo(_ x: Self) -> Self { call("exp2", x) }
    static func squareRoot(_ x: Self) -> Self { call("sqrt", x) }
    static func arcTangent(_ y: Self, _ x: Self) -> Self { call("precise::atan2", y, x) }
    static func cosine(_ x: Self) -> Self { call("cos", x) }
    static func sine(_ x: Self) -> Self { call("sin", x) }
    static func clamp(_ x: Self, _ low: Self, _ high: Self) -> Self { call("clamp", x, low, high) }
    static func below(_ x: Self, _ cut: Self, _ low: () -> Self, _ high: () -> Self) -> Self {
        let lower = low()
        let upper = high()
        return make("\(x.source) < \(cut.source) ? \(lower.source) : \(upper.source)", x, cut, lower, upper)
    }
}

/// The table lookups of `ACESGamutTableKernel` over the stage's buffer, written as MSL with the same
/// arithmetic and the same searches. The bisections run at most 12 steps: the first comparison is at the
/// hue's nominal entry, and each later one halves an interval of at most 361 entries.
struct ACESShaderTables: ACESHueLookup {
    typealias Scalar = ACESShaderValue
    let program: ACESShaderProgram
    /// The index in `c` of the first table.
    let offset: Int

    static let searchSteps = 12
    var size: Int { ACESRenderingTarget.tableSize }
    var count: Int { ACESRenderingTarget.tableEntryCount }

    /// Table `k` in `coefficients` order: hues, cusp lightness, cusp colorfulness, upper hull inverse gamma,
    /// reach colorfulness.
    func table(_ k: Int) -> String { "(c + \(offset + k * count))" }

    /// `ACESTableScalar.wrappedHue`.
    func wrapped(_ hue: ACESShaderValue) -> ACESShaderValue {
        let r = program.bind("fmod(\(hue.source), 360.0f)")
        let positive = program.bind("\(r.source) < 0.0f ? \(r.source) + 360.0f : \(r.source)")
        return program.bind("\(positive.source) >= 360.0f ? 0.0f : \(positive.source)")
    }

    /// `ACESGamutTableKernel.nominalPosition` for a wrapped hue: the truncated, clamped entry index.
    func nominal(_ w: ACESShaderValue, entries: Int) -> String {
        program.bindInteger("int(min(max(\(w.source) / 360.0f * \(entries).0f, 0.0f), \(entries - 1).0f))")
    }

    /// Emits the interval search of `ACESGamutTableKernel` and returns the name of the upper index.
    func search(_ w: ACESShaderValue, low: String, high: String, start: String) -> String {
        let lo = program.bindInteger(low)
        let hi = program.bindInteger(high)
        let i = program.bindInteger(start)
        let k = program.name()
        program.append(
            "for (int \(k) = 0; \(k) < \(Self.searchSteps) && \(lo) + 1 < \(hi); ++\(k)) { "
                + "if (\(w.source) > \(table(0))[\(i)]) \(lo) = \(i); else \(hi) = \(i); \(i) = (\(lo) + \(hi)) / 2; }")
        return hi
    }

    func lerp(_ table: Int, _ hi: String, _ t: ACESShaderValue) -> ACESShaderValue {
        let a = program.bind("\(self.table(table))[\(hi) - 1]")
        let b = program.bind("\(self.table(table))[\(hi)]")
        return a + t * (b - a)
    }

    func reach(hue: ACESShaderValue) -> ACESShaderValue {
        let w = wrapped(hue)
        let base = nominal(w, entries: size)
        let a = program.bind("\(table(4))[\(base) + 1]")
        let b = program.bind("\(table(4))[\(base) + 2]")
        return a + (w - program.bind("float(\(base))")) * (b - a)
    }

    func cusp(hue: ACESShaderValue) -> (ACESShaderValue, ACESShaderValue) {
        let w = wrapped(hue)
        let n = nominal(w, entries: size)
        let hi = search(w, low: "0", high: "\(size + 1)", start: "1 + \(n)")
        let h0 = program.bind("\(table(0))[\(hi) - 1]")
        let h1 = program.bind("\(table(0))[\(hi)]")
        let t = (w - h0) / (h1 - h0)
        return (lerp(1, hi, t), lerp(2, hi, t))
    }

    func upperHullInverseGamma(hue: ACESShaderValue) -> ACESShaderValue {
        let w = wrapped(hue)
        let n = program.bindInteger("1 + " + nominal(w, entries: count))
        let searchLower = "int(round(\(table(5))[0]))"
        let searchUpper = "int(round(\(table(5))[1]))"
        let hi = search(
            w, low: "max(1, \(n) + \(searchLower))", high: "min(\(size + 1), \(n) + \(searchUpper))",
            start: "min(\(n), \(size + 1))")
        program.append("\(hi) = max(1, \(hi));")
        let h0 = program.bind("\(table(0))[\(hi) - 1]")
        return lerp(3, hi, w - h0)
    }
}
