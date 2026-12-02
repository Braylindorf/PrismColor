import Foundation
import PrismColorCore

struct Primaries {
    let red, green, blue: Chromaticity
    init(_ rx: Double, _ ry: Double, _ gx: Double, _ gy: Double, _ bx: Double, _ by: Double) {
        red = .init(rx, ry)
        green = .init(gx, gy)
        blue = .init(bx, by)
    }
    func encoding(_ tone: GrayEncoding) throws -> RGBEncoding {
        try RGBEncoding(red: red, green: green, blue: blue, tone: tone)
    }
    // CIE 018:2019 Table 6, 1931 2° observer at 700, 525 and 450 nm respectively.
    static let wide: Self = {
        let r = Chromaticity(xyz: [0.01135916, 0.004102, 0])!
        let g = Chromaticity(xyz: [0.1096, 0.7932, 0.05725001])!
        let b = Chromaticity(xyz: [0.3362, 0.038, 1.77211])!
        return Self(r.x, r.y, g.x, g.y, b.x, b.y)
    }()
    static let rec709 = Self(0.64, 0.33, 0.30, 0.60, 0.15, 0.06)
    static let p3 = Self(0.68, 0.32, 0.265, 0.690, 0.15, 0.06)
    static let rec2020 = Self(0.708, 0.292, 0.170, 0.797, 0.131, 0.046)
    static let pal = Self(0.64, 0.33, 0.29, 0.60, 0.15, 0.06)
    static let dciWhite = Chromaticity(0.314, 0.351)
}

extension ProfileCatalog {
    static let workingSpaces: [CatalogEntry] = {
        // The ICC.1 PCS white is defined in XYZ. Derive xy from that definition at full precision.
        let d50 = Chromaticity(xyz: Colorimetry.d50)!
        let pcsWhite = " ICC.1:2022 §7.2.16 PCS D50 (0.9642, 1, 0.8249)."
        let legacy =
            "Bruce Lindbloom, RGB Working Space Information (WorkingSpaceInfo.html), xy and power-law table."
        // CIE 15:2004 §3, daylight locus at 6000 K (temperature in thousands of kelvin).
        let t = 6.0
        let x60 = 0.244063 + 0.09911 / t + 2.9678 / (t * t) - 4.607 / (t * t * t)
        let d60 = Chromaticity(x60, -3 * x60 * x60 + 2.87 * x60 - 0.275)
        let cinema = "SMPTE RP 431-2 P3 primaries with the indicated white and display exponent."
        let display = "ITU-R BT.1886, ideal zero-black display exponent 2.4."
        var result = [CatalogEntry]()
        func rgb(
            _ id: String, _ common: String, _ name: String, _ p: Primaries, _ w: Chromaticity,
            _ t: TransferFunction, _ source: String, reference: LightReference = .display,
            system: NamedCatalogProfile? = nil
        ) {
            // These parameters are catalog constants. The initializer validates them at catalog construction.
            let encoding = try! p.encoding(GrayEncoding(white: w, transfer: t, reference: reference))
            result.append(
                CatalogEntry(
                    id: "rgb." + id, displayName: name, commonName: common, colorModel: .rgb,
                    provenance: .generated(publication: source, definition: .working(.rgb(encoding))),
                    printingCondition: nil, namedSystemProfile: system))
        }
        rgb(
            "1998", "Adobe RGB (1998)", "Prism RGB compatible with Adobe RGB (1998)",
            .init(0.64, 0.33, 0.21, 0.71, 0.15, 0.06), .d65, .gamma(563.0 / 256),
            "Adobe RGB (1998) Color Image Encoding, normalized reference display.", system: .adobeRGB1998)
        rgb(
            "apple", "Apple RGB", "Prism RGB Classic", .init(0.625, 0.34, 0.28, 0.595, 0.155, 0.07),
            .d65, .gamma(1.8), legacy)
        rgb(
            "colormatch", "ColorMatch RGB", "Prism RGB Prepress",
            .init(0.630, 0.340, 0.295, 0.605, 0.150, 0.075),
            d50, .gamma(1.8), legacy + pcsWhite)
        rgb(
            "display-p3", "Display P3", "Prism Display P3", .p3, .d65, .sRGB,
            "ICC Three Component Color Encoding Registry, Display P3.", system: .displayP3)
        rgb(
            "image-p3", "image P3", "Prism P3 Image", .p3, .d65, .sRGB,
            "Apple Display P3, ICC Three Component Color Encoding Registry. P3-D65 with the IEC sRGB transfer."
        )
        rgb(
            "prophoto", "ProPhoto RGB", "Prism ROMM Primaries 1.8",
            .init(0.7347, 0.2653, 0.1596, 0.8404, 0.0366, 0.0001),
            d50, .gamma(1.8),
            legacy + pcsWhite
                + " ICC registry ROMM RGB D50 characterization. The photographic working-space form uses a pure power. ISO 22028-2 ROMM has a linear toe."
        )
        rgb(
            "srgb", "sRGB IEC61966-2.1", "Prism Standard RGB", .rec709, .d65, .sRGB, "IEC 61966-2-1 sRGB.", system: .sRGB
        )
        for (id, white, xy, gamma) in [
            ("d55-26", "D55", Chromaticity(0.33242, 0.34743), 2.6),
            ("d60-26", "D60", d60, 2.6),
            ("d65-24", "D65", .d65, 2.4), ("d65-26", "D65", .d65, 2.6),
            ("dci-26", "DCI", Primaries.dciWhite, 2.6),
        ] {
            let name = "P3 \(white) Gamma \(gamma)"
            rgb(
                "p3-" + id, name, "Prism " + name, .p3, xy, .gamma(gamma),
                cinema + (white == "D60" ? " Uses the CIE 15:2004 daylight locus at 6000 K." : ""))
        }
        rgb("pal-secam", "PAL/SECAM", "Prism PAL Primaries 2.2", .pal, .d65, .gamma(2.2), legacy)
        rgb(
            "bt2020", "Rec. ITU-R BT.2020-1", "Prism BT.2020 Signal", .rec2020, .d65, .bt709,
            "ITU-R BT.2020-1 Table 4, 10-bit signal coefficients on a normalized full-range RGB axis.",
            reference: .scene, system: .bt2020)
        rgb(
            "bt709", "Rec. ITU-R BT.709-5", "Prism BT.709 Signal", .rec709, .d65, .bt709,
            "ITU-R BT.709-5 opto-electronic transfer characteristic, normalized full-range RGB.",
            reference: .scene, system: .bt709)
        for (id, label, p, source) in [
            ("2020", "Rec.2020", Primaries.rec2020, "ITU-R BT.2020-1"),
            (
                "601-ntsc", "Rec.601 NTSC", .init(0.630, 0.340, 0.310, 0.595, 0.155, 0.070),
                "ITU-R BT.601-7 525-line"
            ),
            ("601-pal", "Rec.601 PAL", .pal, "ITU-R BT.601-7 625-line"),
            ("709", "Rec.709", .rec709, "ITU-R BT.709-5"),
        ] {
            rgb(
                id + "-24", label + " Gamma 2.4", "Prism " + label + " Display 2.4", p, .d65,
                .gamma(2.4), source + " primaries. " + display)
        }
        rgb(
            "wide", "Wide Gamut RGB", "Prism Wide RGB", .wide, d50, .gamma(2.2),
            "EP 1 014 687 A2, Wide Gamut RGB setup: 700/525/450 nm, D50, gamma 2.2. CIE 018:2019 Table 6, DOI 10.25039/CIE.DS.xvudnb9b." + pcsWhite)
        for (id, label, t) in [
            ("gamma18", "Gray Gamma 1.8", TransferFunction.gamma(1.8)),
            ("gamma22", "Gray Gamma 2.2", .gamma(2.2)), ("srgb", "sGray", .sRGB),
        ] {
            let tone = try! GrayEncoding(white: id == "srgb" ? .d65 : d50, transfer: t)
            let source =
                id == "srgb"
                ? "IEC 61966-2-1 neutral axis."
                : "ICC.1:2022 parametricCurveType function 0, named exponent and D50 neutral axis." + pcsWhite
            result.append(
                CatalogEntry(
                    id: "gray." + id, displayName: "Prism " + label, commonName: label,
                    colorModel: .gray,
                    provenance: .generated(publication: source, definition: .working(.gray(tone))),
                    printingCondition: nil))
        }
        for percent in [10, 15, 20, 25, 30] {
            let g = Double(percent) / 100
            // Y = max(u^n, u/16): the power meets a linear shadow segment where u^(n-1) = 1/16.
            let n = log(0.5 - g) / log(0.5)
            let toe = try! ParametricCurve(type: 3, parameters: [n, 1, 0, 1.0 / 16, pow(16, -1 / (n - 1))])
            let tone = try! GrayEncoding(white: d50, transfer: .parametric(toe))
            result.append(
                CatalogEntry(
                    id: "gray.gain-\(percent)", displayName: "Prism Halftone \(percent)%",
                    commonName: "Dot Gain \(percent)%", colorModel: .gray,
                    provenance: .generated(
                        publication:
                            "Yule & Nielsen, The Penetration of Light into Paper and Its Effect on Halftone Reproduction (1951). Prism model: ideal paper Y=1 and solid Y=0, Y=u^n, Y(0.5)=0.5−g, with a linear shadow segment Y=u/16 below their crossing (the slope limit ISO 22028-2 gives ROMM RGB)." + pcsWhite,
                        definition: .dotGain(midpoint: g, encoding: tone)), printingCondition: nil))
        }
        return result
    }()
}
