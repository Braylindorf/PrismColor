@preconcurrency import ColorSync
import PrismColorCore

extension ColorConversion {
    /// Supply the same ISO estimator with unadjusted platform legs when either profile requires delegation.
    static func blackEstimator(_ profile: AppleProfile, xyz: AppleProfile) -> ICCBlackPoint {
        func evaluate(_ a: AppleProfile, _ b: AppleProfile, _ intent: RenderingIntent) throws
            -> (SIMD4<Double>) throws -> SIMD4<Double>
        {
            let transform = try Self.transform(a, b, intent)
            return { sample in
                var src = SIMD4<Float>(sample)
                var dst = SIMD4<Float>.zero
                try withUnsafeBytes(of: &src) { s in
                    try withUnsafeMutableBytes(of: &dst) { d in
                        guard let input = s.bindMemory(to: Float.self).baseAddress,
                            let output = d.bindMemory(to: Float.self).baseAddress
                        else {
                            throw ColorError("Missing black point measurement buffer.")
                        }
                        try Self.run(transform, 1, input, a.channelCount, output, b.channelCount)
                    }
                }
                return SIMD4<Double>(dst)
            }
        }
        return ICCBlackPoint(
            profile.profile,
            forward: { intent in
                let apply = try evaluate(profile, xyz, intent)
                return { sample in
                    let point = try apply(sample)
                    return XYZ(point.x, point.y, point.z)
                }
            },
            reverse: { intent in
                let apply = try evaluate(xyz, profile, intent)
                return { try apply(SIMD4($0, 0)) }
            })
    }
}
