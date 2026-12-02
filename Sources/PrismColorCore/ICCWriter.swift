import Foundation
import simd

/// Deterministic ICC v4 display profiles using the relative D50 PCS.
public enum ICCWriter {
    public static func rgb(_ encoding: RGBEncoding, description: String, copyright: String) throws -> ICCProfile {
        let curve = try toneTag(encoding.tone)
        return try rgb(
            encoding, tags: ["rTRC": curve, "gTRC": curve, "bTRC": curve], description: description,
            copyright: copyright)
    }

    /// Write independent ICC channel curves (including exact UInt16 tables) with the supplied RGB colorants.
    public static func rgb(
        _ encoding: RGBEncoding, red: ToneCurve, green: ToneCurve, blue: ToneCurve,
        description: String, copyright: String
    ) throws -> ICCProfile {
        let tags = try ["rTRC": curveTag(red), "gTRC": curveTag(green), "bTRC": curveTag(blue)]
        return try rgb(encoding, tags: tags, description: description, copyright: copyright)
    }

    private static func rgb(_ encoding: RGBEncoding, tags input: [String: Data], description: String, copyright: String)
        throws -> ICCProfile
    {
        var tags = input
        for (i, key) in ["rXYZ", "gXYZ", "bXYZ"].enumerated() { tags[key] = try xyz(encoding.toD50[i]) }
        return try write(
            model: "RGB ", white: encoding.tone.white, tags: tags, description: description, copyright: copyright)
    }

    public static func gray(_ encoding: GrayEncoding, description: String, copyright: String) throws -> ICCProfile {
        try write(
            model: "GRAY", white: encoding.white, tags: ["kTRC": try toneTag(encoding)], description: description,
            copyright: copyright)
    }

    public static func gray(white: Chromaticity, curve: ToneCurve, description: String, copyright: String) throws
        -> ICCProfile
    {
        try write(
            model: "GRAY", white: white, tags: ["kTRC": try curveTag(curve)], description: description,
            copyright: copyright)
    }

    private static func curveTag(_ curve: ToneCurve) throws -> Data {
        switch curve {
        case .identity: return header("curv") + word(0)
        case .gamma(let g):
            guard let bits = UInt16(exactly: (g * 256).rounded()), bits > 0 else {
                throw ColorError("Gamma outside ICC u8Fixed8 range.")
            }
            return header("curv") + word(1) + Data([UInt8(bits >> 8), UInt8(truncatingIfNeeded: bits)])
        case .sampled(let samples):
            guard (2...Int(UInt32.max / 2) - 8).contains(samples.count) else {
                throw ColorError("Invalid ICC sample count.")
            }
            var data = header("curv") + word(samples.count)
            for value in samples {
                data.append(UInt8(value >> 8))
                data.append(UInt8(truncatingIfNeeded: value))
            }
            return data
        case .parametric(let curve):
            return try curve.parameters.reduce(into: header("para") + word(curve.type << 16)) { $0 += try fixed($1) }
        }
    }
    private static func word(_ value: Int) -> Data {
        Data([
            UInt8(truncatingIfNeeded: value >> 24), UInt8(truncatingIfNeeded: value >> 16),
            UInt8(truncatingIfNeeded: value >> 8), UInt8(truncatingIfNeeded: value),
        ])
    }
    private static func fixed(_ v: Double) throws -> Data {
        guard let bits = Int32(exactly: (v * 65536).rounded()) else {
            throw ColorError("ICC fixed-point value out of range.")
        }
        return word(Int(bits))
    }
    private static func header(_ type: String) -> Data { Data(type.utf8) + word(0) }
    private static func xyz(_ v: XYZ) throws -> Data { try header("XYZ ") + fixed(v.x) + fixed(v.y) + fixed(v.z) }
    private static func text(_ value: String) throws -> Data {
        guard value.utf16.count <= (Int(UInt32.max) - 28) / 2 else { throw ColorError("ICC text too long.") }
        let bytes = Data(value.utf16.flatMap { [UInt8($0 >> 8), UInt8(truncatingIfNeeded: $0)] })
        return header("mluc") + word(1) + word(12) + Data("enUS".utf8) + word(bytes.count) + word(28) + bytes
    }
    private static func toneTag(_ encoding: GrayEncoding) throws -> Data {
        guard encoding.range == 0...1 else { throw ColorError("An ICC TRC represents normalized code values.") }
        let type: Int
        let p: [Double]
        switch encoding.transfer {
        case .gamma(let g):
            type = 0
            p = [g]
        case .sRGB:
            type = 3
            p = [2.4, 1 / 1.055, 0.055 / 1.055, 1 / 12.92, 0.04045]
        case .parametric(let curve):
            type = curve.type
            p = curve.parameters
        case .bt709, .bt2020TwelveBit:
            let a = encoding.transfer == .bt709 ? 1.099 : 1.0993
            let b = encoding.transfer == .bt709 ? 0.018 : 0.0181
            type = 3
            p = [1 / 0.45, 1 / a, (a - 1) / a, 1 / 4.5, b * 4.5]
        default: throw ColorError("This transfer has no exact ICC parametric representation.")
        }
        return try p.reduce(into: header("para") + word(type << 16)) { $0 += try fixed($1) }
    }

    private static func write(
        model: String, white: Chromaticity, tags input: [String: Data],
        description: String, copyright: String
    ) throws -> ICCProfile {
        var tags = input
        tags["desc"] = try text(description)
        tags["cprt"] = try text(copyright)
        tags["wtpt"] = try xyz(Colorimetry.d50)
        let adapt = Colorimetry.bradford(from: white.xyz(), to: Colorimetry.d50)
        var chad = header("sf32")
        for row in 0..<3 { for col in 0..<3 { chad += try fixed(adapt[col][row]) } }
        tags["chad"] = chad
        var body = Data(repeating: 0, count: 128)
        body[8..<24] = word(0x0440_0000) + Data(("mntr" + model + "XYZ ").utf8)
        body[24..<36] = Data([7, 208, 0, 1, 0, 1, 0, 0, 0, 0, 0, 0])  // fixed valid UTC epoch, 2000-01-01
        body[36..<40] = Data("acsp".utf8)
        body[64..<68] = word(1)
        body[68..<80] = try xyz(Colorimetry.d50).dropFirst(8)
        body += word(tags.count)
        var payload = Data()
        for (name, tag) in tags.sorted(by: { $0.key < $1.key }) {
            let offset = 132 + 12 * tags.count + payload.count
            guard offset + tag.count + 3 <= Int(UInt32.max) else { throw ColorError("ICC payload too large.") }
            body += Data(name.utf8) + word(offset) + word(tag.count)
            payload += tag
            while !payload.count.isMultiple(of: 4) { payload.append(0) }
        }
        body += payload
        body[0..<4] = word(body.count)
        return try ICCProfile(bytes: body)
    }
}
