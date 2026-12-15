import Foundation
import PrismColorCore

/// Emits Metal statements for plan stages, one stage at a time. `MetalProgram` concatenates them into one
/// fused function; the uber kernel and apps that embed color in their own kernels build on the same
/// emitters, so every path runs the same expressions.
///
/// Statements read and write `float4 v`, and may read `float4 original` (the function's input),
/// `texture3d<float> table` and `device const float* curves`. Stages that need host data append it to
/// `coefficients` (the `curves` buffer) or, for one uniform four-input ink table, to `table`.
public struct MetalStageEmitter: Sendable {
    /// Combined cap on the `curves` buffer, in floats (64 MiB).
    public static let maximumCoefficients = 16 * 1024 * 1024

    public private(set) var grid = 0
    public private(set) var table = [SIMD4<UInt16>]()
    public private(set) var coefficients = [Float]()

    private let behavior: VideoBehaviorVersion

    public init() { self.init(behavior: .v1) }

    /// In v2 a sampled curve leaves a NaN input lane unchanged. Compile with safe math.
    public init(behavior: VideoBehaviorVersion) { self.behavior = behavior }

    static func hlgParameters(peak: Double, gamma: Double, inverse: Bool) throws -> (Float, Float) {
        let luminance = Float(peak)
        let exponent = Float(inverse ? 1 / gamma - 1 : gamma - 1)
        guard luminance.isFinite, luminance > 0, gamma.isFinite, gamma > 0, exponent.isFinite else {
            throw ColorError("HLG display requires a positive Float peak, positive gamma and finite Float exponent.")
        }
        return (luminance, exponent)
    }

    /// Metal statements for one stage. Throws for invalid sampled curves, unsupported HLG
    /// parameters or exceeded lane or buffer limits.
    public mutating func emit(_ stage: TransformStage) throws -> String {
        // CPU representation expands UInt16 generic tables to Float. Limit the combined buffer
        // before appending each stage so multiple individually valid tables remain bounded.
        let maximumCoefficients = Self.maximumCoefficients
        switch stage {
        case .sampled(let c, _), .inverseCurve(let c, _), .parametric(let c, _, _),
             .transfer(let c, _, _), .clampUnit(let c):
            guard (0..<4).contains(c) else { throw ColorError("Metal channel outside four lanes.") }
        default: break
        }
        var code = ""
        switch stage {
        case .channels(let indices):
            guard (1...4).contains(indices.count), indices.allSatisfy({ (0..<4).contains($0) }) else {
                throw ColorError("Metal channel map exceeds four lanes.")
            }
            let lanes = indices.map { "v[" + String($0) + "]" } + Array(repeating: "0.f", count: 4 - indices.count)
            code += "v = float4(" + lanes.joined(separator: ",") + ");\n"
        case .sampled(let c, let samples):
            guard TransformPlan.sampledCurveLengths.contains(samples.count), samples.allSatisfy(\.isFinite) else {
                throw ColorError("Invalid sampled curve.")
            }
            guard samples.count <= maximumCoefficients - coefficients.count else {
                throw ColorError("Curve buffer too large.")
            }
            let offset = coefficients.count
            let n = samples.count
            if behavior == .v2 { code += "if (!isnan(v[\(c)])) " }
            code += """
                { float f = saturate(v[\(c)]) * \(n-1).0f;
                  uint i = min(uint(f), \(n-2)u);
                  v[\(c)] = mix(curves[\(offset)+i], curves[\(offset+1)+i], f-i); }

                """
            coefficients += samples
        case .matrix(let a, let b, let c):
            code += Self.matrix(rows: [a, b, c].map { row in
                "float4(" + (0..<4).map { String(row[$0]) + "f" }.joined(separator: ",") + ")"
            })
        case .constantLuminance(let inverse):
            code += BT2020ConstantLuminance().metalStatements("v.xyz", inverse: inverse)
        case .gamutCompress, .aces2Output, .bt2390ToneMap, .filmicView, .floatLookup, .cdl, .clfLog, .clfExponent,
             .primaryGrade, .liftGammaGain, .toneCurves, .hueCurves, .qualifiedGrade,
             .chromaKey, .spillSuppress, .broadcastLegalize:
            guard let analytic = stage.analytic else { throw ColorError("Missing analytic stage.") }
            let (source, data) = try analytic.metalStatements(base: coefficients.count)
            guard data.count <= maximumCoefficients - coefficients.count else {
                throw ColorError("Stage data exceeds the coefficient buffer.")
            }
            coefficients += data
            code += source
        case .parametric(let c, let curve, let reflect):
            let expr = TransferFunction.parametric(curve).metalExpression(
                input: reflect ? "abs(x)" : "x", encoding: false)
            code += "{ float x = v[\(c)]; v[\(c)] = " + (reflect ? "copysign(" + expr + ",x)" : expr) + "; }\n"
        case .transfer(let c, let f, let encoding):
            code += "v[\(c)] = " + f.metalExpression(input: "v[\(c)]", encoding: encoding) + ";\n"
        case .hlgDisplay(let peak, let gamma, let inverse):
            _ = try Self.hlgParameters(peak: peak, gamma: gamma, inverse: inverse)
            code +=
                "v.xyz *= " + HLGDisplay.metalFactor(rgb: "v.xyz", peak: peak, gamma: gamma, inverse: inverse)
                + ";\n"
        case .clampNegative: code += "v = max(v,0.f);\n"
        case .clampUnit(let c): code += "v[\(c)] = saturate(v[\(c)]);\n"
        case .xyzToLab:
            code += """
                { float3 t = v.xyz / float3(.9642f,1.f,.8249f);
                  constexpr float d = 6.f/29.f;
                  float3 f = select(t/(3.f*d*d)+4.f/29.f, pow(max(t,0.f),float3(1.f/3.f)), t>d*d*d);
                  v.xyz = float3(116.f*f.y-16.f, 500.f*(f.x-f.y), 200.f*(f.y-f.z)); }

                """
        case .inverseCurve(let c, let curve):
            code += "{ float x = saturate(v[\(c)]); "
            switch curve {
            case .identity: break
            case .gamma(let g): code += "x = pow(x,\(Float(1/g))f);"
            case .parametric(let p):
                let expr = TransferFunction.parametric(p).metalExpression(input: "x", encoding: true)
                if p.type >= 3 {
                    let a = p.parameters
                    let d = a[4], f = p.type == 4 ? a[6] : 0
                    let e = p.type == 4 ? a[5] : 0
                    if d <= 0 {
                        code += "x = (pow(max(0.f,x-(\(Float(e))f)),\(Float(1/a[0]))f)-(\(Float(a[2]))f))/\(Float(a[1]))f;"
                    } else {
                        let threshold = TransferFunction.parametric(p).decode(d)
                        let lower = a[3] == 0 ? "\(Float(min(1,d)))f" : "min(\(Float(d))f,saturate((x-(\(Float(f))f))/\(Float(a[3]))f))"
                        if d > 1 { code += "x = \(lower);" }
                        else { code += "x = x < \(Float(threshold))f ? \(lower) : \(expr);" }
                    }
                } else { code += "x = \(expr);" }
            case .sampled(let values):
                guard TransformPlan.sampledCurveLengths.contains(values.count) else {
                    throw ColorError("Invalid inverse curve length.")
                }
                guard values.count <= maximumCoefficients - coefficients.count else { throw ColorError("Inverse table too large.") }
                let base = coefficients.count
                let sign: Float = values[0] <= values[values.count-1] ? 1 : -1
                coefficients += values.map { sign * Float($0) }
                code += """
                    device const float* t = curves + \(base);
                    uint lo = 0, hi = \(values.count-1);
                    float y = clamp(\(sign)f*x*65535.f,t[lo],t[hi]);
                    bool terminal = y == t[hi];
                    while (hi-lo > 1) { uint m=(lo+hi)/2;
                      if (t[m]<y || (!terminal && t[m]==y)) lo=m; else hi=m; }
                    x = (lo+(t[hi]==t[lo] ? 0.f : (y-t[lo])/(t[hi]-t[lo])))/\(values.count-1).f;
                    """
            }
            code += "v[\(c)] = saturate(x); }\n"
        case .labToXYZ:
            code += """
                { float y = (v.x + 16.f) / 116.f;
                  float3 f = float3(y + v.y/500.f, y, y - v.z/200.f);
                  constexpr float d = 6.f/29.f;
                  v.xyz = float3(.9642f,1.f,.8249f) * select(3.f*d*d*(f-4.f/29.f), f*f*f, f>d); }

                """
        case .zeroInk(let channels):
            code += channels == 1 ? "if (original.x == 1.f) v = 0.f;\n" : "if (all(original.xyz == 1.f)) v = 0.f;\n"
        case .paperWhite: code += "if (all(original == 0.f)) v.xyz = 1.f;\n"
        case .lookup(let lut), .preciseLookup(let lut):
            guard lut.grid.count <= 4, lut.outputs <= 4, lut.data.count <= 32 * 1024 * 1024 else {
                throw ColorError("Metal LUT exceeds channel or storage limits.")
            }
            let n = lut.grid[0]
            if case .lookup = stage, grid == 0, lut.grid == [n, n, n, n], n <= 32, lut.outputs == 3 {
                grid = n
                table = lut.data.withUnsafeBytes { bytes in
                    (0..<n * n * n * n).map { i in
                        let c = i % n
                        let m = i / n % n
                        let y = i / (n * n) % n
                        let k = i / (n * n * n)
                        let offset = (((c * n + m) * n + y) * n + k) * 6
                        return SIMD4(
                            bytes.loadUnaligned(fromByteOffset: offset, as: UInt16.self),
                            bytes.loadUnaligned(fromByteOffset: offset + 2, as: UInt16.self),
                            bytes.loadUnaligned(fromByteOffset: offset + 4, as: UInt16.self), 0)
                    }
                }
                code += "v.xyz = lookupInk(v,table);\n"
            } else {
                guard lut.data.count / 2 <= maximumCoefficients - coefficients.count else {
                    throw ColorError("LUT buffer too large.")
                }
                let base = coefficients.count
                lut.data.withUnsafeBytes { bytes in
                    for i in stride(from: 0, to: bytes.count, by: 2) {
                        coefficients.append(Float(bytes.loadUnaligned(fromByteOffset: i, as: UInt16.self)) / 65535)
                    }
                }
                let dims = lut.grid.count
                code += "{ float4 blend = 0, result = 0; uint4 low = 0;\n"
                for (axis, size) in lut.grid.enumerated() {
                    code +=
                        "blend[\(axis)] = saturate(v[\(axis)])*\(size-1).0f; low[\(axis)] = min(uint(blend[\(axis)]),\(size-2)u); blend[\(axis)] -= low[\(axis)];\n"
                }
                code += "for (uint corner=0; corner<\(1<<dims); ++corner) { float w = 1; uint index = 0;\n"
                for (axis, size) in lut.grid.enumerated() {
                    code +=
                        "{ uint bit = (corner>>\(axis))&1; index = index*\(size)+low[\(axis)]+bit; w *= bit ? blend[\(axis)] : 1-blend[\(axis)]; }\n"
                }
                code +=
                    "for (uint j=0;j<\(lut.outputs);++j) result[j] += w*curves[\(base)+index*\(lut.outputs)+j]; } v = result; }\n"
            }
        }
        return code
    }

    /// Statements for a `.matrix` stage whose rows are Metal `float4` expressions dotted with `(v.xyz, 1)`.
    public static func matrix(rows: [String]) -> String {
        "v.xyz = float3(" + rows.map { "dot(float4(v.xyz,1)," + $0 + ")" }.joined(separator: ",") + ");\n"
    }
}
