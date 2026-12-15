import Foundation
import Metal
import PrismColorCore

/// The Metal source fetch: reads a frame's planes and delivers full-resolution normalized samples to a plan.
///
/// Every video kernel, fused or uber, has the same bindings and order of work, so their outputs compare
/// texel for texel:
///
/// ```metal
/// kernel void name(texture2d<float, access::read> plane0 [[texture(0)]],
///                  texture2d<float, access::read> plane1 [[texture(1)]],
///                  texture3d<float> table [[texture(2)]],
///                  texture2d<float, access::write> output [[texture(3)]],
///                  device const float* curves [[buffer(0)]],
///                  constant PrismVideoUniforms& uniforms [[buffer(1)]],
///                  uint2 position [[thread_position_in_grid]])
/// ```
///
/// 1. Threads outside `uniforms.source.size` return.
/// 2. `s = prismFetchSource(plane0, plane1, uniforms.source, position)`.
/// 3. The signal stages (`VideoSourceDescriptor.signalStages(behavior:)`) map `s.xyz` to straight or
///    associated R′G′B′ before the alpha policy. BT.2020 constant luminance includes nonlinear decoding.
/// 4. `c = prismAlphaIn(s, uniforms)`, the color plan on `c`, then `prismAlphaOut(c, s.w, uniforms)`.
/// 5. `output.write(result, position)`: the plan's first three output lanes and alpha.
public enum VideoSourceKernel {
    /// MSL for the alpha policy (`AlphaPolicy`), shared by every video kernel. Include it after
    /// `VideoUniforms.mslSource`. `prismAlphaIn` returns the color the plan receives (lane 3 is 0, as in the
    /// CPU reference); `prismAlphaOut` reassociates where the policy calls for it and puts alpha in lane 3.
    /// Mode 0 straight and 1 associated linear pass color unchanged; mode 2 associated emissive unassociates
    /// where alpha exceeds the threshold and treats color as full-coverage light elsewhere.
    public static let alphaSource = """
        inline float4 prismAlphaIn(float4 s, constant PrismVideoUniforms& u) {
            if (u.alphaMode == 2 && s.w > u.alphaThreshold) return float4(s.xyz / s.w, 0.f);
            return float4(s.xyz, 0.f);
        }
        inline float4 prismAlphaOut(float4 c, float a, constant PrismVideoUniforms& u) {
            if (u.alphaMode == 2 && a > u.alphaThreshold) c.xyz *= a;
            return float4(c.xyz, a);
        }

        """

    /// MSL defining
    /// `float4 prismFetchSource(texture2d<float, access::read> plane0, texture2d<float, access::read> plane1,
    /// constant PrismVideoSource& source, uint2 position)`, which returns range-coded Y′CbCr or R′G′B′ in
    /// lanes 0–2 and alpha in lane 3 (1 without alpha) for the luma texel at `position`. Include it after
    /// `VideoUniforms.mslSource`. `plane1` is unused for single-plane layouts.
    ///
    /// The Metal port of `VideoSourceFetch` at `.v1`, with the same lanes and the same arithmetic in `Float`:
    /// planes are read with `read()` (no sampler), 4:4:4 chroma at the luma texel, and 4:2:2 and 4:2:0 chroma
    /// by sited bilinear upsampling with clamp-to-edge indices into `plane1`'s own size. With
    /// `o = source.chromaOffset` and `s = (2, 1)` for 4:2:2, `(2, 2)` for 4:2:0: `u = (x − o.x) / s.x`,
    /// `v = (y − o.y) / s.y`, `i0 = floor(u)`, `j0 = floor(v)`, `fx = u − i0`, `fy = v − j0`;
    /// `top = fx == 0 ? c00 : c00 + fx·(c10 − c00)`, the result is `top` when `fy == 0`, otherwise
    /// `bottom` likewise and `top + fy·(bottom − top)`. Zero-weight taps are never read, so flat fields stay
    /// bit-exact and a NaN in a neighbor the weights skip never reaches the result. Chroma offsets are
    /// multiples of ½ and frame coordinates are below 2²⁴, so `u`, `v`, `fx` and `fy` are exact in `Float`
    /// and both implementations take the same branches.
    public static let fetchSource = """
        inline float4 prismFetchSource(texture2d<float, access::read> plane0, texture2d<float, access::read> plane1,
                                       constant PrismVideoSource& source, uint2 position) {
            if (source.layout == 0) {
                float luma = plane0.read(position).r;
                if (source.chroma == 0) return float4(luma, plane1.read(position).rg, 1.f);
                float2 scale = float2(2.f, source.chroma == 2 ? 2.f : 1.f);
                float2 uv = (float2(position) - source.chromaOffset) / scale;
                float2 base = floor(uv);
                float2 f = uv - base;
                int2 last = int2(int(plane1.get_width()), int(plane1.get_height())) - 1;
                int2 i0 = int2(base);
                uint x0 = uint(clamp(i0.x, 0, last.x)), x1 = uint(clamp(i0.x + 1, 0, last.x));
                uint y0 = uint(clamp(i0.y, 0, last.y)), y1 = uint(clamp(i0.y + 1, 0, last.y));
                float2 top = plane1.read(uint2(x0, y0)).rg;
                if (f.x != 0.f) top = top + f.x * (plane1.read(uint2(x1, y0)).rg - top);
                if (f.y == 0.f) return float4(luma, top, 1.f);
                float2 bottom = plane1.read(uint2(x0, y1)).rg;
                if (f.x != 0.f) bottom = bottom + f.x * (plane1.read(uint2(x1, y1)).rg - bottom);
                return float4(luma, top + f.y * (bottom - top), 1.f);
            }
            if (source.layout == 3) {
                // v216: Cb, Y0, Cr, Y1. In 4:2:2 the vertical chroma offset is zero.
                float4 pair = plane0.read(uint2(position.x / 2u, position.y));
                float luma = (position.x & 1u) == 0u ? pair.g : pair.a;
                float u = (float(position.x) - source.chromaOffset.x) / 2.f;
                float base = floor(u);
                float f = u - base;
                int last = int(plane0.get_width()) - 1;
                int i0 = int(base);
                uint x0 = uint(clamp(i0, 0, last)), x1 = uint(clamp(i0 + 1, 0, last));
                float2 top = plane0.read(uint2(x0, position.y)).rb;
                if (f != 0.f) top = top + f * (plane0.read(uint2(x1, position.y)).rb - top);
                return float4(luma, top, 1.f);
            }
            float4 t = plane0.read(position);
            if (source.layout == 1) return float4(t.g, t.b, t.a, source.hasAlpha ? t.r : 1.f);
            return float4(t.rgb, source.hasAlpha ? t.a : 1.f);
        }

        """
}

/// What a video kernel writes to its output's alpha lane. The choice is part of the kernel's source.
///
/// The matte m is lane 3 of the color plan's result. Every non-default mode requires a plan with at least one
/// stage that writes a matte (`validate(_:)`): a `MatteStage` whose `matte(_:)` is non-nil, such as `.chromaKey`
/// or `.qualifiedGrade` with `exportsMatte`. The last such stage sets lane 3, and every stage after it must keep
/// lane 3: matrices, curves on color channels, the HLG and constant-luminance stages, the clamps and analytic
/// stages do; `.channels`, which rebuilds the lanes, and ICC table, Lab and ink stages are rejected after it. So m
/// is the last matte stage's matte. With a the source alpha after the fetch and m̂ = clamp(m, 0, 1), the written
/// alpha is clamp(f(a, m̂), 0, 1) with f per mode; the clamps send NaN to 0. `.sourceAlpha` writes a unchanged,
/// unclamped.
///
/// Color follows the alpha policy. Under `.straight` the color is the `.sourceAlpha` kernel's and stays
/// straight, so the output is a straight pair with the written alpha. Under `.associatedEmissive`, where a
/// exceeds the threshold the plan runs on the color unassociated by a (the alpha it was associated with) and
/// its result is reassociated by the written alpha, so the output is an associated pair with the written
/// alpha; at or below the threshold the color is the plan's result on RGB as light, multiplied by neither
/// alpha, as with `.sourceAlpha`. `.associatedLinear` admits only channel and matrix stages, so no plan it
/// runs writes a matte and only `.sourceAlpha` applies.
public enum VideoMatteOutput: Hashable, Sendable {
    /// The source alpha after the alpha policy.
    case sourceAlpha
    /// The plan's matte replaces the source alpha: m̂.
    case replace
    /// The source alpha times the plan's matte: a·m̂.
    case multiply
    /// The screen of the source alpha and the plan's matte: a + m̂ − a·m̂.
    case screen

    /// Throws when the mode needs a matte and no stage of `plan` writes one, or a stage after the last one that
    /// does rebuilds lane 3. `.sourceAlpha` accepts any plan.
    public func validate(_ plan: TransformPlan) throws {
        guard self != .sourceAlpha else { return }
        // A matte stage's `matte(_:)` is nil exactly when the stage writes no matte, whatever the input.
        guard let last = plan.stages.lastIndex(where: { ($0.analytic as? any MatteStage)?.matte(.zero) != nil }) else {
            throw ColorError("A matte output mode needs a plan stage that writes a matte, such as a chroma key or a qualified grade that exports its matte.")
        }
        for stage in plan.stages[(last + 1)...] where stage.analytic == nil {
            switch stage {
            case .matrix, .sampled, .parametric, .transfer, .hlgDisplay, .clampNegative, .clampUnit,
                 .constantLuminance:
                continue
            default:
                throw ColorError("A matte output mode needs every stage after the matte stage to keep lane 3; \(stage) does not.")
            }
        }
    }

    /// The written alpha for source alpha `a` and plan lane 3 `m`, in `Double`.
    package func combine(sourceAlpha a: Double, matte m: Double) -> Double {
        let m = Double.minimum(Double.maximum(m, 0), 1)
        let alpha: Double
        switch self {
        case .sourceAlpha: return a
        case .replace: alpha = m
        case .multiply: alpha = a * m
        case .screen: alpha = a + m - a * m
        }
        return Double.minimum(Double.maximum(alpha, 0), 1)
    }

    /// The CPU `Double` reference for one sample after the signal stages (straight or associated R′G′B′ with
    /// the source alpha in lane 3) through `plan` under `alpha`, returning the color and alpha the fused kernel
    /// writes. `.sourceAlpha` is `AlphaPolicy.referenceEvaluate(_:_:)`.
    package func referenceEvaluate(
        _ plan: TransformPlan, alpha policy: AlphaPolicy, _ rgba: SIMD4<Double>
    ) throws -> SIMD4<Double> {
        guard self != .sourceAlpha else { return try policy.referenceEvaluate(plan, rgba) }
        try policy.validate(plan)
        try validate(plan)
        let a = rgba.w
        var color = SIMD4(rgba.x, rgba.y, rgba.z, 0)
        var unassociated = false
        // Compare in Float, as the GPU does, so CPU and Metal pick the same branch.
        if case .associatedEmissive(let threshold) = policy, Float(a) > threshold {
            color /= a
            unassociated = true
        }
        let out = try plan.referenceEvaluate(color)
        let written = combine(sourceAlpha: a, matte: out.w)
        let rgb = SIMD3(out.x, out.y, out.z) * (unassociated ? written : 1)
        return SIMD4(rgb, written)
    }

    /// The MSL expression for the written alpha before its final clamp, from `a` and the clamped matte `m`.
    fileprivate var mslCombine: String? {
        switch self {
        case .sourceAlpha: nil
        case .replace: "m"
        case .multiply: "a * m"
        case .screen: "a + m - a * m"
        }
    }
}

/// One fused compute kernel, `prismFusedVideo`, that takes a frame's planes to plan output in one pass: the
/// source fetch, the descriptor's signal stages, the alpha policy and the color plan, all inlined, with the
/// bindings and order of `VideoSourceKernel`.
///
/// Bind and dispatch:
/// - `plane0` and `plane1` at textures 0 and 1, the frame's plane textures (bind `plane0` again at 1 for
///   single-plane layouts);
/// - `MetalTables(program, device:)` with `bind(to:)`: `curves` at buffer 0 and `table` at texture 2;
/// - `uniforms` at buffer 1 with `setBytes`;
/// - a writable `rgba16Float` or `rgba32Float` output of the frame's size at texture 3, the caller's choice
///   (Metal writes values beyond ±65,504 to an `rgba16Float` output as ±65,504);
/// - one thread per luma texel (`dispatchThreads` with the frame's width and height); threads outside the
///   frame return.
///
/// The output holds the plan's first three lanes and the alpha `matte` selects (`VideoMatteOutput`), the
/// source alpha by default. The source is a function of the color plan's stages,
/// `descriptor.signalStages(behavior:)` (storage packing, range and matrix) and the matte mode, which the
/// emitters write in as constants. Everything else is read from `uniforms` at run time: layout, chroma sampling,
/// chroma siting, the alpha flag, frame size, alpha mode and threshold. Frames that differ only in those
/// share one source and so one `PipelineCache` entry; uniforms never change the source.
public struct FusedVideoKernel: Sendable {
    /// The kernel function's name in `source`.
    public static let functionName = "prismFusedVideo"

    /// Complete MSL for the kernel, ready to compile with `VideoUniforms.compileOptions()`.
    public let source: String
    /// The color plan's program, whose `table` and `coefficients` are the kernel's host data.
    public let program: MetalProgram
    /// The run-time parameters to bind at buffer 1: source fields from `VideoSourceUniforms(descriptor)`,
    /// alpha fields from the policy, `outputs` from the plan and `source.signalStageCount` from the signal
    /// stages (which this kernel does not read).
    public let uniforms: VideoUniforms

    /// Builds the kernel for frames described by `descriptor`, a color `plan` from straight R′G′B′ (three
    /// inputs, three or four outputs), an `alpha` policy and a `matte` output mode. Throws when the descriptor
    /// has no signal decode, the plan's width is wrong, the policy cannot run the plan
    /// (`AlphaPolicy.validate(_:)`), the matte mode needs a matte the plan does not write
    /// (`VideoMatteOutput.validate(_:)`), or a stage cannot be emitted for Metal. Creates no GPU objects.
    public init(
        descriptor: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy,
        matte: VideoMatteOutput = .sourceAlpha, behavior: VideoBehaviorVersion = .v1
    ) throws {
        try self.init(descriptor: descriptor, plan: plan, alpha: alpha, matte: matte, math: behavior.math)
    }

    init(descriptor: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy,
         matte: VideoMatteOutput, math: VideoMath) throws {
        guard plan.inputs == 3, (3...4).contains(plan.outputs) else {
            throw ColorError("A video color plan takes three channels and returns three or four.")
        }
        try alpha.validate(plan)
        try matte.validate(plan)
        let signalStages = try math.signalStages(for: descriptor)
        var emitter = MetalStageEmitter(math: math)
        var signal = ""
        for stage in signalStages { signal += try emitter.emit(stage) }
        guard emitter.coefficients.isEmpty, emitter.grid == 0 else {
            throw ColorError("Video signal stages carry no host data.")
        }
        program = try MetalProgram(plan, math: math)
        var uniforms = VideoUniforms(source: VideoSourceUniforms(descriptor, behavior: math.base), alpha: alpha)
        uniforms.source.signalStageCount = UInt32(signalStages.count)
        uniforms.outputs = UInt32(plan.outputs)
        self.uniforms = uniforms
        source = "#include <metal_stdlib>\nusing namespace metal;\n" + VideoUniforms.mslSource
            + VideoSourceKernel.fetchSource + VideoSourceKernel.alphaSource + MetalProgram.helperSource
            + "inline float4 prismSignalStages(float4 v) {\n    " + signal + "    return v;\n}\n"
            + program.function(named: "prismColorPlan") + Self.kernel(matte)
    }

    /// The request that compiles `source` through `PipelineCache` with `VideoUniforms.compileOptions()`.
    public func request(device: any MTLDevice) throws -> PipelineRequest {
        try PipelineRequest(source: source, function: Self.functionName, device: device)
    }

    /// The kernel function. With a matte mode the plan's lane 3 combines with the source alpha `s.w`, and the
    /// emissive policy reassociates by the written alpha rather than through `prismAlphaOut`.
    private static func kernel(_ matte: VideoMatteOutput) -> String {
        let head = """
            kernel void prismFusedVideo(texture2d<float, access::read> plane0 [[texture(0)]],
                                        texture2d<float, access::read> plane1 [[texture(1)]],
                                        texture3d<float> table [[texture(2)]],
                                        texture2d<float, access::write> output [[texture(3)]],
                                        device const float* curves [[buffer(0)]],
                                        constant PrismVideoUniforms& uniforms [[buffer(1)]],
                                        uint2 position [[thread_position_in_grid]]) {
                if (position.x >= uniforms.source.size.x || position.y >= uniforms.source.size.y) return;
                float4 s = prismSignalStages(prismFetchSource(plane0, plane1, uniforms.source, position));
                float4 c = prismColorPlan(prismAlphaIn(s, uniforms), table, curves);

            """
        guard let combine = matte.mslCombine else {
            return head + """
                    output.write(prismAlphaOut(c, s.w, uniforms), position);
                }

                """
        }
        return head + """
                float a = s.w;
                float m = fmin(fmax(c.w, 0.f), 1.f);
                float alpha = fmin(fmax(\(combine), 0.f), 1.f);
                if (uniforms.alphaMode == 2 && a > uniforms.alphaThreshold) c.xyz *= alpha;
                output.write(float4(c.xyz, alpha), position);
            }

            """
    }
}
