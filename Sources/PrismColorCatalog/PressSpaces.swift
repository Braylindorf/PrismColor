import PrismColorCore

extension ProfileCatalog {
    private static func system(_ id: String, _ name: String, _ model: ProfileColorModel, _ named: NamedCatalogProfile)
        -> CatalogEntry
    {
        CatalogEntry(
            id: "system." + id, displayName: name, commonName: name, colorModel: model,
            provenance: .system, printingCondition: nil, namedSystemProfile: named)
    }

    static let systemGray = [
        system("gray-22", "Generic Gray Gamma 2.2 Profile", .gray, .genericGrayGamma22),
        system("gray", "Generic Gray Profile", .gray, .genericGray),
    ]

    static let pressSpaces: [CatalogEntry] = {
        let iso = " (ISO 12647-2:2004)"
        var entries = [
            ("us-web-coated-v2", "U.S. Web Coated (SWOP) v2", "SWOP"),
            ("fogra27", "Coated FOGRA27" + iso, "FOGRA27"),
            ("fogra39", "Coated FOGRA39" + iso, "FOGRA39"),
            ("gracol-2006", "Coated GRACoL 2006" + iso, "CGATS TR006"),
            ("japan-2001-coated", "Japan Color 2001 Coated", "Japan Color 2001 Coated"),
            ("japan-2001-uncoated", "Japan Color 2001 Uncoated", "Japan Color 2001 Uncoated"),
            ("japan-2002-news", "Japan Color 2002 Newspaper", "Japan Color 2002 Newspaper"),
            ("japan-2003-web", "Japan Color 2003 Web Coated", "Japan Color 2003 Web Coated"),
            ("japan-web-ad", "Japan Web Coated (Ad)", "Japan Web Coated (Ad)"),
            ("us-sheetfed-coated", "U.S. Sheetfed Coated v2", "U.S. Sheetfed Coated"),
            ("us-sheetfed-uncoated", "U.S. Sheetfed Uncoated v2", "U.S. Sheetfed Uncoated"),
            ("us-web-uncoated", "U.S. Web Uncoated v2", "U.S. Web Uncoated"),
            ("fogra29", "Uncoated FOGRA29" + iso, "FOGRA29"),
            ("snap-2007", "US Newsprint (SNAP 2007)", "CGATS TR002"),
            ("fogra28", "Web Coated FOGRA28" + iso, "FOGRA28"),
            ("swop-2006-3", "Web Coated SWOP 2006 Grade 3 Paper", "CGATS TR003"),
            ("swop-2006-5", "Web Coated SWOP 2006 Grade 5 Paper", "CGATS TR005"),
            ("euroscale-coated", "Euroscale Coated v2", "Euroscale Coated"),
            ("euroscale-uncoated", "Euroscale Uncoated v2", "Euroscale Uncoated"),
        ].map { id, name, condition in
            CatalogEntry(
                id: "press." + id, displayName: name, commonName: name, colorModel: .cmyk,
                provenance: .installedOnly, printingCondition: condition)
        }
        entries.append(system("cmyk", "Generic CMYK Profile", .cmyk, .genericCMYK))
        // SHA-256 of the publisher's complete file from ECI's Offset archives or the ICC Profile Registry.
        for (id, description, publisher, condition, digest) in [
            (
                "eci-27", "ISO Coated", "ECI", "FOGRA27",
                "b58db54cc4df6ea2d4b8f9452cab4e881e8cc8e9f27b6c6bc026d7c400bbc571"
            ),
            (
                "eci-39", "ISO Coated v2 (ECI)", "ECI", "FOGRA39",
                "128dc02f7246cc3807af0323695379f64151a8f27a587736acc59f8b6ce894b8"
            ),
            (
                "eci-28", "ISO Web Coated", "ECI", "FOGRA28",
                "122522db97bc3b6cebdc52652e1baa75ccc59d638b4c95230a534be6fe800c4d"
            ),
            (
                "eci-29", "ISO Uncoated", "ECI", "FOGRA29",
                "f4361ea9aed10f111fb30a5525991986d8acbedd8a830a803198bc9edebc906f"
            ),
            (
                "gracol-1v2", "GRACoL2006_Coated1v2.icc", "IDEAlliance", "CGATS TR006",
                "7f822b354f3f4081e3b1dadd381c9f16d583257d1574e583be7d0e3433a6b45b"
            ),
            (
                "swop-3v2", "SWOP2006_Coated3v2.icc", "IDEAlliance", "CGATS TR003",
                "27dc90dbeb399b76c0f91a6b387fe30c38939f034d2500712f3c43094be15e3b"
            ),
            (
                "swop-5v2", "SWOP2006_Coated5v2.icc", "IDEAlliance", "CGATS TR005",
                "0ac00fe6f03901bfd06ef70e72ec2c55fa3c043c6c34c0b6d70f06cc7a40a822"
            ),
            (
                "snap", "SNAP 2007", "SNAP Committee (ICC Registry)", "CGATS TR002",
                "f6431b0d09e9bb7ff78a4acffc7e5a678b03b0efcfc1e89e8cb251d7be252079"
            ),
            (
                "japan-2011", "Japan Color 2011 Coated", "Japan Printing Machinery Association", "JCS2011",
                "73202ea802e57a63a0be05ed993fde8e4d51cc436120e6c47815ce785ff42916"
            ),
        ] {
            entries.append(
                CatalogEntry(
                    id: "press." + id, displayName: description, commonName: description,
                    colorModel: .cmyk, provenance: .standardsBody(publisher: publisher, sha256: digest),
                    printingCondition: condition))
        }
        return entries
    }()
}
