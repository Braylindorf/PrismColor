import PrismColorCore

extension ProfileCatalog {
    static let videoSpaces: [CatalogEntry] = {
        var entries = [CatalogEntry]()
        let bt = "ITU-R BT.2100 reference signal, full-range normalized RGB. "
        func add(
            _ id: String, _ name: String, _ primaries: Primaries, _ tone: GrayEncoding,
            _ white: VideoWhite,
            _ source: String, display: HLGDisplayModel? = nil
        ) {
            let definition = VideoDefinition(
                signal: try! primaries.encoding(tone),
                reference: display == nil ? tone.reference : .display,
                white: white, displayModel: display)
            entries.append(
                CatalogEntry(
                    id: "video." + id, displayName: "Prism " + name, commonName: name,
                    colorModel: .rgb,
                    provenance: .generated(publication: source, definition: .video(definition)),
                    printingCondition: nil))
        }
        for (prefix, label, primaries, xy, levels) in [
            ("p3-d65", "P3 D65", Primaries.p3, Chromaticity.d65, [0, 100, 203, 300]),
            ("p3-dci", "P3 DCI", .p3, Primaries.dciWhite, [0]),
            ("2100", "Rec.2100", .rec2020, .d65, [0, 100, 203, 300, 10000]),
            ("709", "Rec.709", .rec709, .d65, [0, 100, 203, 300]),
        ] {
            for level in levels {
                let white = Double(level == 0 ? 100 : level)
                let suffix = level == 0 ? "" : " W\(level)"
                let tone = try! GrayEncoding(
                    white: xy, transfer: .pq, referenceWhite: .candelasPerSquareMetre(white))
                add(
                    prefix + "-pq" + (level == 0 ? "" : "-w\(level)"), label + " PQ" + suffix, primaries,
                    tone,
                    .candelasPerSquareMetre(white),
                    "SMPTE ST 2084 with indicated primaries. Unsuffixed Prism PQ uses the conventional 100 cd/m² SDR reference level (ITU-R BT.2408 SDR mapping)."
                )
            }
        }
        let scene = try! GrayEncoding(transfer: .hlg, reference: .scene)
        for level in [100, 203, 300, 1000] {
            add(
                "2100-hlg-w\(level)", "Rec.2100 HLG W\(level)", .rec2020, scene,
                .candelasPerSquareMetre(Double(level)),
                bt + "Zero-black 1000 cd/m² display, system gamma 1.2. W denotes graphics white.",
                display: HLGDisplayModel(peak: 1000, systemGamma: 1.2))
        }
        for (id, label, p) in [("2100", "Rec.2100", Primaries.rec2020), ("709", "Rec.709", .rec709)] {
            for percent in [63, 75, 81, 100] {
                add(
                    "\(id)-hlg-scene-w\(percent)", "\(label) HLG Scene W\(percent)", p, scene,
                    .signalPercent(Double(percent)),
                    bt + "Scene white is the indicated percentage of the HLG signal before its inverse OETF.")
            }
        }
        add(
            "709-vlog", "Rec.709 V-Log", .rec709, try! GrayEncoding(transfer: .vLog, reference: .scene),
            .relativeScene(1),
            "ITU-R BT.709 primaries with Panasonic V-Log/V-Gamut Reference Manual V-Log transfer, scene reflectance scale."
        )
        return entries
    }()
}
