import Foundation
import PrismColorCore
import simd

/// CMYK press profiles computed from an invented ink set, for tests of legacy lookup tables.
public enum PressFixture {
    /// Wraps table tags in a CMYK output profile with a Lab PCS and generated metadata.
    public static func assemble(_ tables: [String: Data]) throws -> ICCProfile {
        let base = try ICCWriter.gray(white: .d65, curve: .identity, description: "Generated test press", copyright: "Test")
        let data = base.bytes
        func int(_ i: Int) -> Int { Int(UInt32(bigEndian: data.withUnsafeBytes { $0.loadUnaligned(fromByteOffset: i, as: UInt32.self) })) }
        let word = MultiFunctionFixture.word
        var tags = tables
        for i in 0..<int(128) {
            let p = 132+12*i
            let key = String(decoding: data[p..<p+4], as: UTF8.self)
            if key != "kTRC" { tags[key] = data.subdata(in: int(p+4)..<int(p+4)+int(p+8)) }
        }
        var header = data.prefix(128)
        header[12..<24] = Data("prtrCMYKLab ".utf8)
        header += word(tags.count)
        var payload = Data()
        for (key, value) in tags.sorted(by: { $0.key < $1.key }) {
            header += Data(key.utf8) + word(132+12*tags.count+payload.count) + word(value.count)
            payload += value
            while !payload.count.isMultiple(of: 4) { payload.append(0) }
        }
        header += payload
        header[0..<4] = word(header.count)
        return try ICCProfile(bytes: header)
    }

    /// A press with lut16 (`wide`) or lut8 tables. The perceptual separation maps black to a lighter ink black.
    public static func profile(wide: Bool) throws -> ICCProfile {
        let forward = table(wide: wide, inputs: 4, outputs: 3, grid: 7, shaperPower: 0.9) { proof($0) }
        func reverse(liftedBlack: Double) -> Data {
            table(wide: wide, inputs: 3, outputs: 4, grid: 13, shaperPower: 1) { code in
                let scale = wide ? 65535.0 / 65280 : 1
                let chroma = wide ? 65535.0 / 256 : 255
                let lightness = min(100, code.x * scale * 100)
                return separate([liftedBlack + lightness * (1 - liftedBlack / 100), code.y * chroma - 128, code.z * chroma - 128])
            }
        }
        let colorimetric = reverse(liftedBlack: 0), perceptual = reverse(liftedBlack: 8)
        return try assemble([
            "A2B0": forward, "A2B1": forward, "A2B2": forward,
            "B2A0": perceptual, "B2A1": colorimetric, "B2A2": perceptual,
        ])

        // Device inks to the tag's legacy PCS Lab code.
        func proof(_ inks: SIMD4<Double>) -> SIMD4<Double> {
            let lab = Colorimetry.lab(reflected(inks))
            return wide
                ? [lab.x * 652.8 / 65535, (lab.y + 128) * 256 / 65535, (lab.z + 128) * 256 / 65535, 0]
                : [lab.x / 100, (lab.y + 128) / 255, (lab.z + 128) / 255, 0]
        }
    }

    /// Red, green and blue transmittances of the solid cyan, magenta, yellow and black inks.
    private static let inks: [XYZ] = [
        [0.07, 0.36, 0.72], [0.66, 0.08, 0.24], [0.92, 0.80, 0.09], [0.020, 0.018, 0.017],
    ]
    /// Band reflectances to D50 XYZ, scaled so bare paper is the PCS white.
    private static let bands = simd_double3x3(rows: [
        XYZ(0.4522, 0.3994, 0.1484) * Colorimetry.d50.x, XYZ(0.2225, 0.7169, 0.0606) * Colorimetry.d50.y,
        XYZ(0.0168, 0.1177, 0.8655) * Colorimetry.d50.z,
    ])

    // Neugebauer primaries with Demichel coverage and a Yule–Nielsen factor of 2. Inks multiply, so it factors.
    private static func reflected(_ amounts: SIMD4<Double>) -> XYZ {
        var root = XYZ.one
        for (i, ink) in inks.enumerated() {
            let coverage = amounts[i] + 0.5 * amounts[i] * (1 - amounts[i])
            root *= 1 - coverage + coverage * ink.squareRoot()
        }
        return bands * (root * root)
    }

    private static func separate(_ lab: Lab) -> SIMD4<Double> {
        let density = 1 - simd_clamp(bands.inverse * Colorimetry.xyz(lab), .zero, .one).squareRoot()
        let black = 0.9 * density.min() * density.min()
        let color = simd_clamp((density - black) / (1 - black), .zero, .one)
        return SIMD4(color, black)
    }

    /// `node` maps unshaped input coordinates to normalized output codes.
    private static func table(
        wide: Bool, inputs: Int, outputs: Int, grid: Int, shaperPower: Double,
        node: (SIMD4<Double>) -> SIMD4<Double>
    ) -> Data {
        let word = MultiFunctionFixture.word
        var tag = Data((wide ? "mft2" : "mft1").utf8) + word(0) + Data([UInt8(inputs), UInt8(outputs), UInt8(grid), 0])
        for i in 0..<9 { tag += word(i.isMultiple(of: 4) ? 65536 : 0) }
        func append(_ value: Double) {
            let code = Int((min(1, max(0, value)) * (wide ? 65535 : 255)).rounded())
            if wide { tag.append(UInt8(code >> 8)) }
            tag.append(UInt8(truncatingIfNeeded: code))
        }
        if wide { tag += Data([1, 0, 1, 0]) }
        for _ in 0..<inputs { for i in 0..<256 { append(pow(Double(i) / 255, shaperPower)) } }
        for i in 0..<Int(pow(Double(grid), Double(inputs)).rounded()) {
            var index = i
            var sample = SIMD4<Double>.zero
            for c in (0..<inputs).reversed() {
                sample[c] = pow(Double(index % grid) / Double(grid - 1), 1 / shaperPower)
                index /= grid
            }
            let value = node(sample)
            for c in 0..<outputs { append(value[c]) }
        }
        for _ in 0..<outputs { for i in 0..<256 { append(Double(i) / 255) } }
        return tag
    }
}
