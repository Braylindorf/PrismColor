import PrismColorCore

extension CatalogEntry {
    /// The signal of an entry in the scene-referred working and camera catalogs, whose IDs start with `scene.`
    /// or `camera.`. Nil for every other entry, including the older typed video entries.
    var sceneSignal: SceneSignal? {
        guard id.hasPrefix("scene.") || id.hasPrefix("camera."),
            case .generated(_, .video(let video)) = provenance
        else { return nil }
        return video.signal.tone.transfer == .gamma(1) ? .linear : .log
    }
}

extension ProfileCatalog {
    /// A typed scene-referred RGB space: relative scene light with diffuse white at 1, full-range signal codes.
    static func sceneSpace(
        _ id: String, _ name: String, _ p: Primaries, white: Chromaticity, transfer: TransferFunction,
        adaptation: ChromaticAdaptation = .bradford, _ source: String
    ) -> CatalogEntry {
        // These parameters are catalog constants. The initializers validate them at catalog construction.
        let tone = try! GrayEncoding(white: white, transfer: transfer, reference: .scene)
        let signal = try! RGBEncoding(red: p.red, green: p.green, blue: p.blue, tone: tone, adaptation: adaptation)
        let definition = VideoDefinition(signal: signal, reference: .scene, white: .relativeScene(1), displayModel: nil)
        return CatalogEntry(
            id: id, displayName: "Prism " + name, commonName: name, colorModel: .rgb,
            provenance: .generated(publication: source, definition: .video(definition)), printingCondition: nil)
    }

    // Academy, ACES2065-1 specification (docs.acescentral.com/encodings/aces2065-1), "Color primaries" table
    // (AP0) and "White point" table; SMPTE ST 2065-1:2021.
    static let ap0 = Primaries(0.73470, 0.26530, 0.00000, 1.000, 0.00010, -0.077)
    // Academy, ACEScg specification (docs.acescentral.com/encodings/acescg), "Color space primaries" table (AP1).
    static let ap1 = Primaries(0.713, 0.293, 0.165, 0.830, 0.128, 0.044)
    // Blackmagic Design, DaVinci Resolve 17 Wide Gamut Intermediate (version 1.1, August 2021), p. 3,
    // "DaVinci WG Primaries and White Point". White is 0.3127, 0.3290.
    static let davinciWideGamut = Primaries(0.8000, 0.3130, 0.1682, 0.9877, 0.0790, -0.1155)
    // ARRI, ALEXA Log C Curve – Usage in VFX (revision 09-Mar-17), Appendix, "ALEXA Wide Gamut RGB" (p. 10).
    // White is 0.3127, 0.3290.
    static let arriWideGamut3 = Primaries(0.6840, 0.3130, 0.2210, 0.8480, 0.0861, -0.1020)
    // ARRI LogC4 Logarithmic Color Space Specification (23 January 2025), §4.2.1 RGB Primaries; §4.2.2 White
    // Point is CIE D65, 0.3127, 0.3290.
    static let arriWideGamut4 = Primaries(0.7347, 0.2653, 0.1424, 0.8576, 0.0991, -0.0308)

    /// ACES spaces request CAT02. Academy P-2013-001 (rev. 23 January 2020) §4.7.4.1 allows Bradford or CAT02
    /// for adapting to the ACES white; ARRI's published AWG4 → AP0 matrix (LogC4 specification, Eq. 6a) is
    /// CAT02 from D65 to the ACES white.
    static let sceneWorkingSpaces: [CatalogEntry] = {
        let aces = " Academy white point table: x 0.32168, y 0.33767. CAT02 adaptation."
        let itu = " Linear scene light, diffuse white 1.0."
        return [
            sceneSpace(
                "scene.aces2065-1", "ACES2065-1", ap0, white: .acesWhite, transfer: .gamma(1), adaptation: .cat02,
                "SMPTE ST 2065-1:2021 and the Academy ACES2065-1 specification, AP0 primaries, linear." + aces),
            sceneSpace(
                "scene.acescg", "ACEScg", ap1, white: .acesWhite, transfer: .gamma(1), adaptation: .cat02,
                "Academy ACEScg specification, AP1 primaries, linear." + aces),
            sceneSpace(
                "scene.acescct", "ACEScct", ap1, white: .acesWhite, transfer: .log(.acesCCT), adaptation: .cat02,
                "Academy ACEScct specification (S-2016-001), AP1 primaries and the ACEScct curve." + aces),
            sceneSpace(
                "scene.davinci-wg", "DaVinci Wide Gamut Linear", davinciWideGamut, white: .d65,
                transfer: .gamma(1),
                "Blackmagic Design, DaVinci Resolve 17 Wide Gamut Intermediate v1.1, DaVinci WG primaries, D65, linear."),
            sceneSpace(
                "scene.davinci-wg-intermediate", "DaVinci Wide Gamut Intermediate", davinciWideGamut, white: .d65,
                transfer: .log(.davinciIntermediate),
                "Blackmagic Design, DaVinci Resolve 17 Wide Gamut Intermediate v1.1, DaVinci WG primaries, D65, DaVinci Intermediate OETF."),
            sceneSpace(
                "scene.awg3", "ARRI Wide Gamut 3 Linear", arriWideGamut3, white: .d65, transfer: .gamma(1),
                adaptation: .cat02,
                "ARRI, ALEXA Log C Curve – Usage in VFX (09-Mar-17), ALEXA Wide Gamut RGB primaries, D65, linear. CAT02 adaptation."),
            sceneSpace(
                "scene.awg4", "ARRI Wide Gamut 4 Linear", arriWideGamut4, white: .d65, transfer: .gamma(1),
                adaptation: .cat02,
                "ARRI LogC4 Specification (23 January 2025) §4.2, ARRI Wide Gamut 4 primaries, D65, linear. CAT02 adaptation."),
            // The catalog's ITU and SMPTE primaries (WorkingSpaces.swift): ITU-R BT.709, SMPTE RP 431-2 P3 with
            // D65 as in the ICC registry's Display P3, and ITU-R BT.2020.
            sceneSpace(
                "scene.rec709-linear", "Linear Rec.709", .rec709, white: .d65, transfer: .gamma(1),
                "ITU-R BT.709 primaries and D65." + itu),
            sceneSpace(
                "scene.p3-d65-linear", "Linear P3-D65", .p3, white: .d65, transfer: .gamma(1),
                "SMPTE RP 431-2 P3 primaries with D65." + itu),
            sceneSpace(
                "scene.rec2020-linear", "Linear Rec.2020", .rec2020, white: .d65, transfer: .gamma(1),
                "ITU-R BT.2020 primaries and D65." + itu),
        ]
    }()
}
