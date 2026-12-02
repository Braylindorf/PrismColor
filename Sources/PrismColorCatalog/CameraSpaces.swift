import PrismColorCore

extension ProfileCatalog {
    // Sony, Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3 (V1.00), p. 7, "Color Primaries and
    // conversion matrix" table. White is D65, 0.31270, 0.32900. S-Gamut3 shares the S-Gamut primaries.
    static let sGamut3 = Primaries(0.73000, 0.28000, 0.14000, 0.85500, 0.10000, -0.05000)
    static let sGamut3Cine = Primaries(0.76600, 0.27500, 0.22500, 0.80000, 0.08900, -0.08700)
    // RED, White Paper on REDWideGamutRGB and Log3G10, Form 915-0187 Rev C, p. 1, "Primaries and White Point".
    // White is D65, 0.3127, 0.3290.
    static let redWideGamut = Primaries(0.780308, 0.304253, 0.121595, 1.493994, 0.095612, -0.084589)
    // Panasonic, V-Log/V-Gamut Reference Manual (Rev.1.0, 28 November 2014), §4.1, Fig. 4.2 "V-Gamut RGB
    // primary". White is D65, 0.3127, 0.3290.
    static let vGamut = Primaries(0.730, 0.280, 0.165, 0.840, 0.100, -0.030)
    // Blackmagic Design, Blackmagic Generation 5 Color Science Technical Reference (May 2021), p. 1,
    // "Blackmagic Camera Wide Gamut, Primaries and White Point".
    static let blackmagicWideGamut = Primaries(0.7177215, 0.3171181, 0.2280410, 0.8615690, 0.1005841, -0.0820452)
    static let blackmagicWhite = Chromaticity(0.3127170, 0.3290312)
    // DJI, White Paper on D-Log and D-Gamut of DJI Cinema Color System, Zenmuse X9 6K & 8K (Rev.1.0, 2022.02),
    // p. 7, "Colorimetric Information" table. White is D65, 0.3127, 0.3290.
    static let dGamut = Primaries(0.71, 0.31, 0.21, 0.88, 0.09, -0.08)

    /// The LogC3 / ARRI Wide Gamut 3 entry for one of the exposure indices ARRI tabulates, with the ID
    /// `camera.logc3-ei<index>-awg3`. EI 800 is the camera catalog's LogC3 entry.
    public static func logC3(exposureIndex: LogC3ExposureIndex) -> CatalogEntry {
        let ei = exposureIndex.value
        return sceneSpace(
            "camera.logc3-ei\(ei)-awg3", "ARRI LogC3 EI \(ei) ARRI Wide Gamut 3", arriWideGamut3, white: .d65,
            transfer: .log(.logC3(exposureIndex)), adaptation: .cat02,
            "ARRI, ALEXA Log C Curve – Usage in VFX (09-Mar-17), Appendix: LogC3 exposure-value parameters for EI \(ei) and ALEXA Wide Gamut RGB primaries, D65. CAT02 adaptation.")
    }

    static let cameraSpaces: [CatalogEntry] = {
        let sony = "Sony, Technical Summary for S-Gamut3.Cine/S-Log3 and S-Gamut3/S-Log3 V1.00: S-Log3 formula and "
        let fujifilm = " F-Gamut primaries (§3) are those of ITU-R BT.2020, D65."
        // The EI 800 parameters are tabulated, so the index exists.
        guard let ei800 = LogC3ExposureIndex(800) else { return [] }
        return [
            sceneSpace(
                "camera.slog3-sgamut3", "S-Log3 S-Gamut3", sGamut3, white: .d65, transfer: .log(.sLog3),
                sony + "S-Gamut3 primaries, D65."),
            sceneSpace(
                "camera.slog3-sgamut3cine", "S-Log3 S-Gamut3.Cine", sGamut3Cine, white: .d65, transfer: .log(.sLog3),
                sony + "S-Gamut3.Cine primaries, D65."),
            logC3(exposureIndex: ei800),
            sceneSpace(
                "camera.logc4-awg4", "ARRI LogC4 ARRI Wide Gamut 4", arriWideGamut4, white: .d65,
                transfer: .log(.logC4), adaptation: .cat02,
                "ARRI LogC4 Specification (23 January 2025): LogC4 curve (§4.1) and ARRI Wide Gamut 4 (§4.2), D65. CAT02 adaptation."),
            sceneSpace(
                "camera.log3g10-rwg", "Log3G10 REDWideGamutRGB", redWideGamut, white: .d65, transfer: .log(.log3G10),
                "RED, White Paper on REDWideGamutRGB and Log3G10, 915-0187 Rev C: Log3G10 and REDWideGamutRGB, D65."),
            sceneSpace(
                "camera.vlog-vgamut", "V-Log V-Gamut", vGamut, white: .d65, transfer: .vLog,
                "Panasonic, V-Log/V-Gamut Reference Manual Rev.1.0: V-Log formula (§3) and V-Gamut (§4.1), D65."),
            sceneSpace(
                "camera.bmdfilm5-bmdwg5", "Blackmagic Film Gen 5 Blackmagic Wide Gamut Gen 5", blackmagicWideGamut,
                white: blackmagicWhite, transfer: .log(.blackmagicFilmGen5),
                "Blackmagic Design, Generation 5 Color Science Technical Reference (May 2021): Blackmagic Wide Gamut primaries and white, Blackmagic Film Generation 5 OETF."),
            sceneSpace(
                "camera.flog-fgamut", "F-Log F-Gamut", .rec2020, white: .d65, transfer: .log(.fLog),
                "Fujifilm, F-Log Data Sheet Ver.1.2: F-Log formula (§2-3)." + fujifilm),
            sceneSpace(
                "camera.flog2-fgamut", "F-Log2 F-Gamut", .rec2020, white: .d65, transfer: .log(.fLog2),
                "Fujifilm, F-Log2 Data Sheet Ver.1.1: F-Log2 formula (§2)." + fujifilm),
            sceneSpace(
                "camera.nlog-bt2020", "N-Log Rec.2020", .rec2020, white: .d65, transfer: .log(.nLog),
                "Nikon, N-Log Specification Document Version 1.0.0: N-Log curve (§2); §3 gives the ITU-R BT.2020 primaries and D65."),
            sceneSpace(
                "camera.dlog-dgamut", "D-Log D-Gamut", dGamut, white: .d65, transfer: .log(.dLog),
                "DJI, White Paper on D-Log and D-Gamut, Zenmuse X9 6K & 8K Rev.1.0: D-Log formula and D-Gamut primaries, D65."),
        ]
    }()
}
