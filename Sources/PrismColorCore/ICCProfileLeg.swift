import Foundation
import simd

/// An unsupported ICC structure can be offered to the platform CMM. Invalid table data throws ColorError.
public struct UnsupportedICCTransform: LocalizedError, Sendable {
    public let reason: String
    public var errorDescription: String? { reason }
    init(_ reason: String) { self.reason = reason }
}

enum ICCProfileLeg: Sendable {
    case labPCS
    case matrix(simd_double3x3, [ToneCurve])
    case gray(ToneCurve, lab: Bool)
    case lookup(ICCLookup, lab: Bool, policy: ICCPolicy)

    case multi(ICCMultiFunction, lab: Bool)

    var usesLookup: Bool {
        if case .multi = self { return true }
        if case .lookup = self { return true }
        return false
    }

    init(_ p: ICCProfile, forward: Bool, intent: RenderingIntent, policy: ICCPolicy) throws {
        guard p.deviceClass.describesColorSpace else {
            throw UnsupportedICCTransform("Profile class \(p.deviceClass.rawValue)")
        }
        guard [2, 4].contains(p.version >> 24), ["Lab ", "XYZ "].contains(p.pcs),
            [.gray, .rgb, .cmyk].contains(p.colorModel), let channels = p.colorModel.channelCount
        else {
            throw UnsupportedICCTransform(
                "Unsupported ICC version or spaces \(p.dataColorSpace)/\(p.pcs)")
        }
        let prefix = forward ? "A2B" : "B2A"
        let multi = forward ? "D2B" : "B2D"
        let name = multi + String(intent.rawValue)
        if p.tags[name] != nil {
            throw UnsupportedICCTransform("Multi-process transform \(name)")
        }
        let index = intent == .absoluteColorimetric ? 1 : Int(intent.rawValue)
        if let tag = p.tags[prefix + String(index)] ?? p.tags[prefix + "0"] {
            let type = tag.sig(0)
            if ["mAB ", "mBA "].contains(type) {
                self = .multi(try ICCMultiFunction(tag, forward: forward, inputs: forward ? channels : 3,
                                                   outputs: forward ? 3 : channels), lab: p.pcs == "Lab ")
                return
            }
            guard ["mft1", "mft2"].contains(type) else {
                throw UnsupportedICCTransform("\(prefix) tag type \(type)")
            }
            if type == "mft1" && p.pcs == "XYZ " {
                throw UnsupportedICCTransform("Undefined 8-bit PCSXYZ encoding")
            }
            self = .lookup(
                try ICCLookup(
                    tag, inputs: forward ? channels : 3, outputs: forward ? 3 : channels,
                    xyzInput: !forward && p.pcs == "XYZ "), lab: p.pcs == "Lab ", policy: policy)
            return
        }
        func curve(_ key: String) throws -> ToneCurve {
            guard let curve = p.toneCurves[key] else {
                throw UnsupportedICCTransform("Missing \(key) curve")
            }
            if case .gamma(let g) = curve, g <= 0 { throw ColorError("Invalid ICC exponent.", reason: .invalidICC) }
            if case .parametric(let params) = curve {
                let equation = TransferFunction.parametric(params)
                let first = equation.decode(0)
                let last = equation.decode(1)
                guard first.isFinite && last.isFinite else { throw ColorError("Unbounded \(key) curve.", reason: .invalidICC) }
                if !forward && first == last { throw UnsupportedICCTransform("Noninvertible \(key)") }
            }
            if !forward, case .sampled(let t) = curve {
                let pairs = zip(t, t.dropFirst())
                guard t.first != t.last, pairs.allSatisfy(<=) || pairs.allSatisfy(>=) else {
                    throw UnsupportedICCTransform("Noninvertible \(key)")
                }
            }
            return curve
        }
        if p.colorModel == .gray {
            self = .gray(try curve("kTRC"), lab: p.pcs == "Lab ")
        } else if p.colorModel == .rgb, p.pcs == "XYZ ", let r = p.colorants["rXYZ"],
            let g = p.colorants["gXYZ"], let b = p.colorants["bXYZ"]
        {
            let matrix = simd_double3x3(columns: (r, g, b))
            guard forward || matrix.determinant != 0 else {
                throw ColorError("Singular ICC colorant matrix.", reason: .invalidICC)
            }
            self = .matrix(forward ? matrix : matrix.inverse, try ["rTRC", "gTRC", "bTRC"].map(curve))
        } else {
            throw UnsupportedICCTransform("Missing \(prefix) transform for \(p.dataColorSpace)")
        }
    }

    func toXYZ(_ sample: ICCSample, extendedLinear: Bool = false) -> XYZ {
        switch self {
        case .labPCS: return Colorimetry.xyz(sample.xyz)
        case .matrix(let matrix, let curves):
            var rgb = sample.xyz
            for i in 0..<3 where !extendedLinear || !curves[i].isLinearDisplayCurve {
                rgb[i] = curves[i].apply(rgb[i], inverse: false)
            }
            return matrix * rgb
        case .gray(let curve, let lab):
            let v = extendedLinear && curve.isLinearDisplayCurve ? sample.x : curve.apply(sample.x, inverse: false)
            return lab ? Colorimetry.xyz([v * 100, 0, 0]) : Colorimetry.d50 * v
        case .multi(let table, let lab):
            return Self.decodePCS(table.evaluate(sample).xyz, wide: false, lab: lab)
        case .lookup(let table, let lab, _):
            return Self.decodePCS(table.evaluate(sample).xyz, wide: table.wide, lab: lab)
        }
    }

    func fromXYZ(_ xyz: XYZ, extendedLinear: Bool = false) -> ICCSample {
        switch self {
        case .labPCS: return SIMD4(Colorimetry.lab(xyz), 0)
        case .matrix(let matrix, let curves):
            let rgb = matrix * xyz
            var v = ICCSample.zero
            for i in 0..<3 {
                v[i] = extendedLinear && curves[i].isLinearDisplayCurve ? rgb[i] : curves[i].apply(rgb[i], inverse: true)
            }
            return v
        case .gray(let curve, let lab):
            let v = lab ? Colorimetry.lab(xyz).x / 100 : xyz.y
            return [extendedLinear && curve.isLinearDisplayCurve ? v : curve.apply(v, inverse: true), 0, 0, 0]
        case .multi(let table, let lab):
            return table.evaluate(Self.encodePCS(xyz, wide: false, lab: lab, policy: .specification))
        case .lookup(let table, let lab, let policy):
            return table.evaluate(Self.encodePCS(xyz, wide: table.wide, lab: lab, policy: policy))
        }
    }

    static func decodePCS(_ v: XYZ, wide: Bool, lab: Bool) -> XYZ {
        if !lab { return v * (65535.0 / 32768) }
        let scale = wide ? 65535.0 / 65280 : 1
        return Colorimetry.xyz([
            min(100, v.x * scale * 100), v.y * scale * 255 - 128, v.z * scale * 255 - 128,
        ])
    }

    static func encodePCS(_ xyz: XYZ, wide: Bool, lab: Bool, policy: ICCPolicy) -> ICCSample {
        var sample = ICCSample.zero
        if lab {
            let v = Colorimetry.lab(xyz)
            let scale = wide ? 65280.0 / 65535 : 1
            let chromaSpan = !wide && policy == .prismV1 ? 256.0 : 255.0
            sample.xyz =
                XYZ(min(100, max(0, v.x)) / 100, (v.y + 128) / chromaSpan, (v.z + 128) / chromaSpan)
                * scale
        } else {
            sample.xyz = xyz * (32768.0 / 65535)
        }
        return sample
    }
}
