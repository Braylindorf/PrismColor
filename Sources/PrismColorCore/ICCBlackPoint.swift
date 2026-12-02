import Foundation
import simd

/// Neutral L* estimation and LUT shadow-ramp fitting for ISO 18619.
package struct ICCBlackPoint {
    package typealias Device = SIMD4<Double>
    package typealias Forward = (Device) throws -> XYZ
    package typealias Reverse = (XYZ) throws -> Device

    let profile: ICCProfile
    let forward: (RenderingIntent) throws -> Forward
    let reverse: (RenderingIntent) throws -> Reverse

    package init(
        _ profile: ICCProfile, forward: @escaping (RenderingIntent) throws -> Forward,
        reverse: @escaping (RenderingIntent) throws -> Reverse
    ) {
        self.profile = profile
        self.forward = forward
        self.reverse = reverse
    }

    init(_ profile: ICCProfile, policy: ICCPolicy) {
        self.init(
            profile,
            forward: { intent in
                let leg = try ICCProfileLeg(profile, forward: true, intent: intent, policy: policy)
                return { leg.toXYZ($0) }
            },
            reverse: { intent in
                let leg = try ICCProfileLeg(profile, forward: false, intent: intent, policy: policy)
                return { leg.fromXYZ($0) }
            })
    }

    private static func luminance(_ l: Double) -> Double {
        Colorimetry.xyz([min(50, max(0, l)), 0, 0]).y
    }

    private func localBlack(using toXYZ: Forward) throws -> Device {
        let model = profile.colorModel
        if model == .lab { return [0, 0.5, 0.5, 0] }  // CMM device encoding of L*=a*=b*=0
        let hasReverse =
            !profile.pcsToDeviceTags.isEmpty
            || (0...3).contains { profile.tags["B2D" + String($0)] != nil }
        if model == .cmyk && hasReverse { return try reverse(.perceptual)(.zero) }
        var candidates: [Device] = [.zero, .one]
        if model == .cmyk { candidates += [[0, 0, 0, 1], [1, 1, 1, 0]] }
        return try candidates.min { try toXYZ($0).y < toXYZ($1).y } ?? .zero
    }

    package func source(intent: RenderingIntent) throws -> Double {
        let toXYZ = try forward(intent)
        return try Self.luminance(Colorimetry.lab(toXYZ(localBlack(using: toXYZ))).x)
    }

    package func destination(intent: RenderingIntent, usesLookup: Bool) throws -> Double {
        guard usesLookup else { return try source(intent: intent) }
        let toXYZ = try forward(.relativeColorimetric)
        let fromXYZ = try reverse(intent)
        var initial = Lab.zero
        if intent == .relativeColorimetric {
            initial = try Colorimetry.lab(toXYZ(localBlack(using: toXYZ)))
            initial.x = min(50, initial.x)
            if profile.colorModel == .cmyk {
                initial.y = 0
                initial.z = 0
            }
        }
        let a = min(50, max(-50, initial.y))
        let b = min(50, max(-50, initial.z))
        let input = (0..<256).map { Double($0) * 100 / 255 }
        var output = try input.map { l in
            let lab = Lab(l, a * (1 - l / 100), b * (1 - l / 100))
            return try Colorimetry.lab(toXYZ(fromXYZ(Colorimetry.xyz(lab)))).x
        }
        for i in (0..<255).reversed() { output[i] = min(output[i], output[i + 1]) }
        let low = output[0]
        let range = output[255] - low
        guard range > 0 else { return 0 }
        let relative = intent == .relativeColorimetric
        if relative
            && !zip(input, output).contains(where: { $0 > low + 0.2 * range && abs($0 - $1) >= 4 })
        {
            return Self.luminance(initial.x)
        }
        let shadows = relative ? 0.1..<0.5 : 0.03..<0.25
        var normal = simd_double3x3(diagonal: .zero)
        var rhs = XYZ.zero
        var count = 0
        for (x, l) in zip(input, output) {
            let y = (l - low) / range
            if shadows.contains(y) {
                let basis = XYZ(x * x, x, 1)
                normal += simd_double3x3(columns: (basis * basis.x, basis * basis.y, basis))
                rhs += basis * y
                count += 1
            }
        }
        guard count >= 3, normal.determinant != 0 else { return 0 }
        let q = normal.inverse * rhs
        if abs(q.x) < 1e-10 { return q.y == 0 ? 0 : Self.luminance(-q.z / q.y) }
        let discriminant = q.y * q.y - 4 * q.x * q.z
        return discriminant > 0 ? Self.luminance((-q.y + sqrt(discriminant)) / (2 * q.x)) : 0
    }
}
