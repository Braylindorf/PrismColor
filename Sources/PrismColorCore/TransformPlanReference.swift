import Foundation
import simd

extension TransformPlan {
    /// The CPU `Double` reference for the analytic stages video plans use, with the lane semantics of
    /// `MetalProgram`: four lanes, `.channels` pads unused lanes with zero, sampled curves clamp their input to
    /// [0, 1] and interpolate linearly, and every other stage is unclamped. ICC table, Lab and ink stages
    /// have their own references and throw here.
    package func referenceEvaluate(_ sample: SIMD4<Double>) throws -> SIMD4<Double> {
        guard inputs <= 4 else { throw ColorError("The reference evaluator supports at most four lanes.") }
        var v = sample
        for stage in stages {
            switch stage {
            case .channels(let indices):
                guard indices.count <= 4 else { throw ColorError("The reference evaluator supports at most four lanes.") }
                var lanes = SIMD4<Double>.zero
                for (lane, index) in indices.enumerated() { lanes[lane] = v[index] }
                v = lanes
            case .sampled(let c, let samples):
                // NaN passes through; clamping would not remove it and the index would trap.
                if v[c].isNaN { continue }
                let n = samples.count
                let f = min(max(v[c], 0), 1) * Double(n - 1)
                let i = min(Int(f), n - 2)
                let t = f - Double(i)
                v[c] = Double(samples[i]) + (Double(samples[i + 1]) - Double(samples[i])) * t
            case .parametric(let c, let curve, let reflect):
                let function = TransferFunction.parametric(curve)
                v[c] = reflect ? copysign(function.decode(abs(v[c])), v[c]) : function.decode(v[c])
            case .transfer(let c, let function, let encoding):
                v[c] = encoding ? function.encode(v[c]) : function.decode(v[c])
            case .matrix(let a, let b, let c):
                let x = SIMD4(v.x, v.y, v.z, 1)
                v = SIMD4(simd_dot(SIMD4<Double>(a), x), simd_dot(SIMD4<Double>(b), x), simd_dot(SIMD4<Double>(c), x), v.w)
            case .hlgDisplay(let peak, let gamma, let inverse):
                let rgb = SIMD3(v.x, v.y, v.z)
                let mapped = inverse
                    ? HLGDisplay.scene(rgb, peak: peak, gamma: gamma) : HLGDisplay.display(rgb, peak: peak, gamma: gamma)
                v = SIMD4(mapped, v.w)
            case .clampNegative:
                v = simd_max(v, .zero)
            case .clampUnit(let c):
                v[c] = min(max(v[c], 0), 1)
            case .constantLuminance(let inverse):
                let conversion = BT2020ConstantLuminance()
                let rgb = SIMD3(v.x, v.y, v.z)
                v = SIMD4(inverse ? conversion.decode(rgb) : conversion.encode(rgb), v.w)
            case .gamutCompress, .aces2Output, .bt2390ToneMap, .filmicView, .floatLookup, .cdl, .clfLog, .clfExponent,
             .primaryGrade, .liftGammaGain, .toneCurves, .hueCurves, .qualifiedGrade,
             .chromaKey, .spillSuppress, .broadcastLegalize:
                guard let analytic = stage.analytic else { throw ColorError("Missing analytic stage.") }
                let rgb = SIMD3(v.x, v.y, v.z)
                let matte = (analytic as? any MatteStage)?.matte(rgb) ?? v.w
                v = SIMD4(analytic.evaluate(rgb), matte)
            case .lookup, .preciseLookup, .inverseCurve, .xyzToLab, .labToXYZ, .paperWhite, .zeroInk:
                throw ColorError("The video reference evaluator does not evaluate \(stage).")
            }
        }
        return v
    }
}
