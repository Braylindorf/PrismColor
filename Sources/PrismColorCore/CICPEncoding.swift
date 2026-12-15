import Foundation

// The RGB encoding the engine uses for an ITU-T H.273 (V4, 07/2024; ISO/IEC 23091-2) signal description: the
// one mapping from code points to `RGBEncoding`, shared by video sources, `ColorPipeline` and the catalog's
// typed video entries.

extension VideoSignalDescription {
    /// The encoding of the straight R′G′B′ that the source fetch and `VideoSourceDescriptor.signalStages()`
    /// deliver for this description, or nil when the engine does not model one of its code points.
    ///
    /// - Primaries (H.273 Table 2): 1 BT.709, 5 BT.601 625-line, 6 BT.601 525-line, 9 BT.2020, 11 SMPTE RP 431-2
    ///   (P3 with the DCI white `Chromaticity.dciWhite`) and 12 SMPTE EG 432-1 (P3-D65). Bradford adaptation.
    /// - Transfer (H.273 Table 3): 1, 6 and 14 are the BT.709 OETF (`.bt709`), which H.273 calls functionally
    ///   the same; 15 is the 12-bit BT.2020 form (`.bt2020TwelveBit`); 8 is linear (`.gamma(1)`); all four
    ///   carry relative scene light, as H.273 defines them as opto-electronic characteristics of the source.
    ///   13 is IEC 61966-2-1 (`.sRGB`) on relative display light. 16 is PQ (`.pq`) on absolute display light
    ///   with reference white 100 cd/m², the catalog's unsuffixed PQ convention. 18 is HLG (`.hlg`) on relative
    ///   scene light; its OOTF is the display's. 2 (unspecified) with a finite, positive `gammaLevel` is that
    ///   pure power on relative display light (CoreVideo's `UseGamma`, for example `(1, 2, 1)` with 2.4). A
    ///   gamma level beside a specified transfer is ignored, as the transfer governs.
    /// - Matrix (H.273 Table 4): 0 identity, 1, 5, 6, 9 and 10, the matrices `signalStages()` decodes. Others,
    ///   including 2 (unspecified), are not modeled. The matrix does not change the encoding.
    ///
    /// Range is not part of the encoding: the signal stages decode it, so the encoding's codes are 0...1.
    public func rgbEncoding(behavior: VideoBehaviorVersion = .v1) -> RGBEncoding? {
        switch behavior {
        case .v1, .v2: CICPEncodingV1.encoding(self)
        }
    }
}

private enum CICPEncodingV1 {
    /// Matrices `VideoSourceDescriptor.signalStages()` decodes.
    static let modeledMatrices: Set<CICPMatrixCoefficients> = [
        .identity, .bt709, .bt601_625, .bt601_525, .bt2020NonConstant, .bt2020Constant,
    ]
    /// The catalog's unsuffixed PQ reference white, in cd/m². PQ codes are absolute, so it changes no number.
    static let pqReferenceWhite = 100.0

    static func encoding(_ description: VideoSignalDescription) -> RGBEncoding? {
        guard modeledMatrices.contains(description.matrix), let p = primaries(description.primaries),
            let tone = tone(description, white: p.white)
        else { return nil }
        return try? RGBEncoding(red: p.red, green: p.green, blue: p.blue, tone: tone)
    }

    typealias Primaries = (red: Chromaticity, green: Chromaticity, blue: Chromaticity, white: Chromaticity)

    /// H.273 Table 2 chromaticities (values 1, 5, 6, 7, 9, 11, 12). Values 1, 9 and 12 are the engine's BT.709, BT.2100 and P3-D65 constants
    /// (`ACESPresetPrimaries`); 11 is P3 with `Chromaticity.dciWhite`.
    static func primaries(_ code: CICPColorPrimaries) -> Primaries? {
        func engine(_ p: ACESPrimaries, white: Chromaticity? = nil) -> Primaries {
            (p.red, p.green, p.blue, white ?? p.white)
        }
        return switch code {
        case .bt709: engine(ACESPresetPrimaries.rec709)
        case .bt601_625: (Chromaticity(0.640, 0.330), Chromaticity(0.290, 0.600), Chromaticity(0.150, 0.060), .d65)
        // H.273 Table 2 gives values 6 (SMPTE 170M) and 7 (SMPTE 240M) the same chromaticities.
        case .bt601_525, .smpte240M:
            (Chromaticity(0.630, 0.340), Chromaticity(0.310, 0.595), Chromaticity(0.155, 0.070), .d65)
        case .bt2020: engine(ACESPresetPrimaries.rec2100)
        case .dciP3: engine(ACESPresetPrimaries.p3, white: .dciWhite)
        case .p3D65: engine(ACESPresetPrimaries.p3)
        default: nil
        }
    }

    static func tone(_ description: VideoSignalDescription, white: Chromaticity) -> GrayEncoding? {
        let transfer: TransferFunction
        var reference = LightReference.scene
        var referenceWhite = ReferenceWhite.relative(1)
        switch description.transfer {
        case .bt709, .bt601, .bt2020TenBit: transfer = .bt709
        case .bt2020TwelveBit: transfer = .bt2020TwelveBit
        case .linear: transfer = .gamma(1)
        case .hlg: transfer = .hlg
        case .sRGB:
            transfer = .sRGB
            reference = .display
        case .pq:
            transfer = .pq
            reference = .display
            referenceWhite = .candelasPerSquareMetre(pqReferenceWhite)
        case .unspecified:
            guard let gamma = description.gammaLevel, gamma.isFinite, gamma > 0 else { return nil }
            transfer = .gamma(gamma)
            reference = .display
        default:
            return nil
        }
        return try? GrayEncoding(white: white, transfer: transfer, reference: reference, referenceWhite: referenceWhite)
    }
}
