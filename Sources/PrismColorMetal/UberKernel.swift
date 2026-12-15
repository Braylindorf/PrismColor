import Metal
import PrismColorCore
import Synchronization

/// One uniform-driven video compute pipeline per Metal device. Load it before playback, then change
/// plans and bind their resources while the plan-specific fused pipeline is compiling.
///
/// Analytic stages run from a fixed table of their structures: each structure's `metalStatements(base: 0)` is one
/// case of the kernel's analytic switch, and `encode` picks the case whose statements equal the stage's own, so the
/// uber kernel runs the fused kernel's statements on the same coefficient layout at a run-time `curves` offset.
/// The table holds gamut compression in both directions, the forward ACES 2.0 Output Transform (one per plan),
/// BT.2390, Prism Filmic, CDL in each style and direction, primary grades in each contrast mode, lift/gamma/gain
/// in each mode, tone curves (one stage per curve, its point count read at run time), chroma keys, spill
/// suppression, broadcast legalizers, qualified grades (the qualifier in OKLCh Rec.709, OKLCh Rec.2020 or HSL
/// with any axes, the inner stages, then the blend) whose inner stages it supports, float lookup tables (sizes and
/// domains read from their data), CLF Log and Exponent (one compiled form per lane structure, parameters read from
/// `curves`) and hue curves (point counts and offsets read at run time). The inverse Output Transform throws from
/// `encode`; run the fused kernel for it.
public struct UberKernel: Sendable {
    /// Validated host data for one source, color plan, alpha policy and matte output mode.
    public struct Plan: Sendable {
        public let uniforms: VideoUniforms
        /// Sampled-curve and analytic stage data in stage order, for the `curves` buffer. Empty when the plan
        /// has neither.
        public let coefficients: [Float]
        /// Dispatch parameters bound at buffer 2.
        package let parameters: Parameters
        fileprivate let chromaSize: SIMD2<Int>?
    }

    /// Device resources for a plan. Reuse these across frames with the same uniforms and coefficients.
    public struct Bindings: Sendable {
        public let uniforms: VideoUniforms
        fileprivate let parameters: Parameters
        fileprivate let curves: CurveBuffer
        fileprivate let chromaSize: SIMD2<Int>?
    }

    /// The uber kernel's own run-time parameters beside `VideoUniforms`, passed with `setBytes` at buffer 2
    /// (12 bytes). Mirrored by `PrismUberParameters` in the kernel source.
    package struct Parameters: Sendable, Equatable {
        /// 0 source alpha, 1 replace, 2 multiply, 3 screen (`VideoMatteOutput`).
        package var matteMode: UInt32 = 0
        /// The `curves` offset of the plan's ACES 2.0 Output Transform data. A fixed field keeps that stage's base
        /// provably uniform, which keeps its coefficient loads out of per-thread registers.
        package var acesOffset: UInt32 = 0
        /// Decode PQ, apply the supplied matrix, then encode gamma without interpreting seven stages per pixel.
        package var pqToGamma: UInt32 = 0
    }

    private struct DeviceProgram: Sendable {
        let cache: PipelineCache
        let request: PipelineRequest
        let emptyCurves: CurveBuffer
    }

    /// Read-only after creation. The buffer is private, never mapped for writing and only bound to
    /// the shader's const argument, so simultaneous dispatches can safely share it.
    fileprivate struct CurveBuffer: @unchecked Sendable {
        let buffer: any MTLBuffer
    }

    private static let devices = Mutex([UInt64: DeviceProgram]())
    private static let functionName = "prismUberVideo"

    private let pipeline: any MTLComputePipelineState
    private let emptyCurves: CurveBuffer

    /// Returns the shared pipeline for the device. Concurrent loads wait for the same compile.
    public static func load(device: any MTLDevice) async throws -> UberKernel {
        let program = try devices.withLock { devices in
            if let program = devices[device.registryID] { return program }
            let request = try PipelineRequest(source: source.get(), function: functionName, device: device)
            let cache = try PipelineCache(device: device, capacity: 1)
            guard let emptyCurves = device.makeBuffer(length: MemoryLayout<Float>.stride, options: .storageModeShared) else {
                throw ColorError("Cannot allocate the uber kernel's empty curve buffer.")
            }
            let program = DeviceProgram(cache: cache, request: request, emptyCurves: CurveBuffer(buffer: emptyCurves))
            devices[device.registryID] = program
            return program
        }
        let pipeline = try await program.cache.pipeline(program.request)
        return UberKernel(pipeline: pipeline, emptyCurves: program.emptyCurves)
    }

    package static func compileCount(device: any MTLDevice) -> Int {
        devices.withLock { $0[device.registryID]?.cache.compileCount ?? 0 }
    }

    /// Whether the color plan fits the alpha-independent stage, lane, coefficient and Float limits and every
    /// analytic stage has a structure the kernel compiles. Use the source-aware overload to include signal
    /// stages, alpha and matte validation.
    public static func supports(_ plan: TransformPlan) -> Bool {
        var uniforms = VideoUniforms()
        var parameters = Parameters()
        return (try? encodeStages([], plan: plan, math: .v1, into: &uniforms, &parameters)) != nil
    }

    /// Whether the source, color plan, alpha policy and matte output mode are eligible for the uber fallback.
    public static func supports(
        _ source: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy = .straight,
        matte: VideoMatteOutput = .sourceAlpha
    ) -> Bool {
        (try? encode(source: source, plan: plan, alpha: alpha, matte: matte)) != nil
    }

    /// Encodes the signal stages before the color stages, with the sampled curves' and analytic stages'
    /// values in `coefficients` in stage order. Throws when the source, plan, alpha policy or matte mode is
    /// unsupported, including an analytic stage whose structure the kernel does not compile; run the fused
    /// kernel for those. Encoding uses no GPU resources.
    public static func encode(
        source: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy = .straight,
        matte: VideoMatteOutput = .sourceAlpha
    ) throws -> Plan {
        try VideoMath.v1.encodeUber(source: source, plan: plan, alpha: alpha, matte: matte)
    }

    static func encodePlan(source: VideoSourceDescriptor, plan: TransformPlan, alpha: AlphaPolicy,
                           matte: VideoMatteOutput, math: VideoMath) throws -> Plan {
        try alpha.validate(plan)
        try matte.validate(plan)
        let signal = try math.signalStages(for: source)
        var uniforms = VideoUniforms(source: VideoSourceUniforms(source, behavior: math.base), alpha: alpha)
        var parameters = Parameters()
        let coefficients = try encodeStages(signal, plan: plan, math: math, into: &uniforms, &parameters)
        parameters.matteMode = switch matte {
        case .sourceAlpha: 0
        case .replace: 1
        case .multiply: 2
        case .screen: 3
        }
        let chroma = source.planes.dropFirst().first.map { SIMD2($0.width, $0.height) }
        return Plan(uniforms: uniforms, coefficients: coefficients, parameters: parameters, chromaSize: chroma)
    }

    /// Uploads this plan's coefficients, if any. Uses the existing pipeline and never compiles.
    public func makeBindings(_ plan: Plan) throws -> Bindings {
        var curves = emptyCurves
        if !plan.coefficients.isEmpty {
            guard let buffer = plan.coefficients.withUnsafeBytes({ bytes in
                bytes.baseAddress.flatMap {
                    pipeline.device.makeBuffer(bytes: $0, length: bytes.count, options: .storageModeShared)
                }
            }) else {
                throw ColorError("Cannot allocate the uber kernel's coefficient buffer.")
            }
            curves = CurveBuffer(buffer: buffer)
        }
        return Bindings(uniforms: plan.uniforms, parameters: plan.parameters, curves: curves, chromaSize: plan.chromaSize)
    }

    /// Binds `VideoSourceKernel`'s slots and dispatches one thread per luma texel. Supply a second
    /// plane for bi-planar input. The caller owns the encoder and keeps the frame valid until GPU completion.
    public func dispatch(
        _ bindings: Bindings, plane0: any MTLTexture, plane1: (any MTLTexture)? = nil,
        output: any MTLTexture, to encoder: any MTLComputeCommandEncoder
    ) throws {
        let deviceID = pipeline.device.registryID
        let size = SIMD2<Int>(Int(bindings.uniforms.source.size.x), Int(bindings.uniforms.source.size.y))
        func matches(_ texture: any MTLTexture, size: SIMD2<Int>) -> Bool {
            texture.device.registryID == deviceID && texture.textureType == .type2D
                && texture.width == size.x && texture.height == size.y
        }
        guard bindings.curves.buffer.device.registryID == deviceID, encoder.device.registryID == deviceID,
            matches(plane0, size: size), matches(output, size: size)
        else {
            throw ColorError("Uber kernel resources must use one device and match the 2D frame size.")
        }
        let chroma: any MTLTexture
        if let chromaSize = bindings.chromaSize {
            guard let plane1, matches(plane1, size: chromaSize) else {
                throw ColorError("The uber kernel needs a 2D chroma plane matching the source descriptor.")
            }
            chroma = plane1
        } else {
            // The fetch only reads this slot for bi-planar input, but Metal sees both read bindings.
            chroma = plane0
        }

        encoder.setComputePipelineState(pipeline)
        encoder.setTexture(plane0, index: 0)
        encoder.setTexture(chroma, index: 1)
        encoder.setTexture(nil, index: 2)
        encoder.setTexture(output, index: 3)
        encoder.setBuffer(bindings.curves.buffer, offset: 0, index: 0)
        withUnsafePointer(to: bindings.uniforms) {
            encoder.setBytes($0, length: MemoryLayout<VideoUniforms>.size, index: 1)
        }
        withUnsafePointer(to: bindings.parameters) {
            encoder.setBytes($0, length: MemoryLayout<Parameters>.size, index: 2)
        }
        let width = pipeline.threadExecutionWidth
        let height = min(8, pipeline.maxTotalThreadsPerThreadgroup / width)
        encoder.dispatchThreads(
            .init(width: size.x, height: size.y, depth: 1),
            threadsPerThreadgroup: .init(width: width, height: height, depth: 1))
    }

    /// Stable stage identifiers in the v1 video uniform layout. Zero is unused.
    private enum StageKind: UInt32 {
        case matrix = 1, transfer = 2, constantLuminance = 3, hlgDisplay = 4
        case clampNegative = 5, clampUnit = 6, channels = 7, sampled = 8
        case analytic = 9
    }

    private static func encodeStages(
        _ signal: [TransformStage], plan: TransformPlan, math: VideoMath,
        into uniforms: inout VideoUniforms, _ parameters: inout Parameters
    ) throws -> [Float] {
        // Analytic stages can expand into several uber stages, so check the lower bound before any source.
        let minimum = signal.count + plan.stages.count
        guard minimum <= VideoUniforms.maximumStages else {
            throw ColorError("Uber kernel needs \(minimum) stages including signal decoding; the limit is \(VideoUniforms.maximumStages).")
        }
        guard plan.inputs <= 4, plan.outputs <= 4 else {
            throw ColorError("The uber kernel supports at most four color lanes.")
        }
        var encoder = StageEncoder(math: math)
        for stage in signal { try encoder.append(stage) }
        let signalCount = encoder.stages.count
        for stage in plan.stages { try encoder.append(stage) }
        let count = encoder.stages.count
        guard count <= VideoUniforms.maximumStages else {
            throw ColorError("Uber kernel needs \(count) stages including signal decoding and analytic sub-stages; the limit is \(VideoUniforms.maximumStages).")
        }
        uniforms.source.signalStageCount = UInt32(signalCount)
        uniforms.stageCount = UInt32(count)
        uniforms.outputs = UInt32(plan.outputs)
        parameters.acesOffset = UInt32(encoder.acesOffset ?? 0)
        parameters.pqToGamma = isPQToGamma(plan.stages) ? 1 : 0
        for (index, stage) in encoder.stages.enumerated() { uniforms.stages[index] = stage }
        return encoder.coefficients
    }

    /// Match the entire color plan. Signal decoding, alpha and the original stage layout stay shared.
    private static func isPQToGamma(_ stages: [TransformStage]) -> Bool {
        guard stages.count == 7, case .matrix = stages[3] else { return false }
        for lane in 0..<3 {
            guard case .transfer(let input, .pq, false) = stages[lane], input == lane,
                  case .transfer(let output, .gamma, true) = stages[lane + 4], output == lane
            else { return false }
        }
        return true
    }

    /// Collects uber stages and their `curves` data in order.
    private struct StageEncoder {
        let math: VideoMath
        var stages = [VideoUniformStage]()
        var coefficients = [Float]()
        /// The `curves` offset of the plan's ACES 2.0 Output Transform data, if any.
        var acesOffset: Int?

        mutating func append(_ stage: TransformStage) throws {
            guard stages.count < VideoUniforms.maximumStages else {
                throw ColorError("Uber kernel stages including analytic sub-stages exceed the limit of \(VideoUniforms.maximumStages).")
            }
            if stage.analytic != nil {
                try appendAnalytic(stage)
                return
            }
            if case .sampled(_, let samples) = stage {
                guard samples.count <= MetalStageEmitter.maximumCoefficients - coefficients.count else {
                    throw ColorError("Uber kernel sampled curves exceed the coefficient buffer limit.")
                }
                var result = try encodeStage(stage)
                result.function = UInt32(coefficients.count)
                result.row0.x = math == .v2 ? 1 : 0 // Preserve NaN before indexing.
                coefficients += samples
                stages.append(result)
                return
            }
            stages.append(try encodeStage(stage))
        }

        /// One stage per variant: tone curves split into one stage per curve and a qualified grade into its
        /// qualifier, its inner stages and its blend, which together run the fused kernel's statements in order.
        private mutating func appendAnalytic(_ stage: TransformStage) throws {
            switch stage {
            case .floatLookup(let table):
                let (source, data) = try table.metalStatements(base: 0, runtimeLayout: true)
                try appendVariant(source, data: data, name: name(stage))
            case .clfLog(let curve):
                try appendLanes((0..<3).map { curve.metalLane($0, input: laneInput, parameters: laneParameters) },
                                name: name(stage))
            case .clfExponent(let curve):
                try appendLanes((0..<3).map { curve.metalLane($0, input: laneInput, parameters: laneParameters) },
                                name: name(stage))
            case .hueCurves(let curves):
                let (source, data) = try curves.metalStatements(base: 0, pointCounts: pointCountName)
                try appendVariant(source, data: data, pointCount: curves.metalPointCounts, name: name(stage))
            case .aces2Output(let transform):
                guard !transform.inverse else {
                    throw ColorError("The uber kernel runs the forward ACES 2.0 Output Transform only; run the fused "
                        + "kernel for the inverse.", reason: .unsupportedConversion)
                }
                guard acesOffset == nil else {
                    throw ColorError("The uber kernel runs at most one ACES 2.0 Output Transform per plan; run the fused "
                        + "kernel.", reason: .unsupportedConversion)
                }
                acesOffset = coefficients.count
                let (source, data) = try transform.metalStatements(base: 0)
                try appendVariant(source, data: data, name: name(stage))
            case .toneCurves(let curves):
                for (curve, count) in try analyticToneCurves(curves) {
                    let (source, data) = try curve.metalStatements(base: 0, pointCount: pointCountName)
                    try appendVariant(source, data: data, pointCount: UInt32(count), name: "tone curve")
                }
            case .qualifiedGrade(let grade):
                let (source, data) = grade.qualifier.metalStatements(rgb: "v.xyz", matte: "qgMatte", base: 0)
                try appendVariant(qualifierPrologue + source, data: data, name: "qualifier")
                for inner in grade.stages { try append(inner) }
                try appendVariant(QualifiedGrade.metalBlend(exportsMatte: grade.exportsMatte), data: [],
                                  name: "qualified grade")
            default:
                guard let analytic = stage.analytic else { throw ColorError("Missing analytic stage.") }
                let (source, data) = try analytic.metalStatements(base: 0)
                try appendVariant(source, data: data, name: name(stage))
            }
        }

        private mutating func appendVariant(_ source: String, data: [Float], pointCount: UInt32 = 0, name: String) throws {
            let table = try analyticVariants.get()
            guard let id = table.ids[source] else {
                throw ColorError("The uber kernel does not compile this \(name) stage's structure; run the fused kernel.",
                                 reason: .unsupportedConversion)
            }
            try appendStage(id, data: data, channel: pointCount)
        }

        /// A CLF Log or Exponent stage as the lane-form variant: each lane's form in 8 bits of `channel` (red lowest)
        /// and its parameters in `curves` at a stride of `laneStride` scalars per lane.
        private mutating func appendLanes(_ lanes: [(expression: String, values: [Float])], name: String) throws {
            let table = try analyticVariants.get()
            var forms: UInt32 = 0
            var data = [Float]()
            for (lane, (expression, values)) in lanes.enumerated() {
                guard let form = table.laneForms[expression], values.count <= table.laneStride else {
                    throw ColorError("The uber kernel does not compile this \(name) stage's structure; run the fused kernel.",
                                     reason: .unsupportedConversion)
                }
                forms |= form << (8 * UInt32(lane))
                data += values + Array(repeating: 0, count: table.laneStride - values.count)
            }
            try appendStage(table.lanes, data: data, channel: forms)
        }

        private mutating func appendStage(_ id: UInt32, data: [Float], channel: UInt32) throws {
            guard stages.count < VideoUniforms.maximumStages else {
                throw ColorError("Uber kernel stages including analytic sub-stages exceed the limit of \(VideoUniforms.maximumStages).")
            }
            guard data.count <= MetalStageEmitter.maximumCoefficients - coefficients.count else {
                throw ColorError("Uber kernel stage data exceeds the coefficient buffer limit.")
            }
            var result = VideoUniformStage()
            result.kind = StageKind.analytic.rawValue
            result.function = id
            result.channel = channel
            result.flags = UInt32(coefficients.count)
            coefficients += data
            stages.append(result)
        }

        private func name(_ stage: TransformStage) -> String {
            switch stage {
            case .gamutCompress: "gamut compression"
            case .aces2Output: "ACES 2.0 Output Transform"
            case .bt2390ToneMap: "BT.2390 tone map"
            case .filmicView: "Prism Filmic"
            case .floatLookup: "float lookup table"
            case .cdl: "CDL"
            case .clfLog: "CLF Log"
            case .clfExponent: "CLF Exponent"
            case .primaryGrade: "primary grade"
            case .liftGammaGain: "lift/gamma/gain"
            case .toneCurves: "tone curve"
            case .hueCurves: "hue curve"
            case .qualifiedGrade: "qualified grade"
            case .chromaKey: "chroma key"
            case .spillSuppress: "spill suppression"
            case .broadcastLegalize: "broadcast legalizer"
            default: "analytic"
            }
        }
    }

    /// The tone-curve stages that run `curves` one curve at a time, in its order (master, red, green, blue,
    /// luma), each with its point count. Each one's data is the matching slice of the fused stage's data.
    private static func analyticToneCurves(_ curves: ToneCurves) throws -> [(ToneCurves, Int)] {
        let w = curves.luminanceWeights, b = curves.behavior
        var result = [(ToneCurves, Int)]()
        if let s = curves.master { result.append((try ToneCurves(master: s, luminanceWeights: w, behavior: b), s.points.count)) }
        if let s = curves.red { result.append((try ToneCurves(red: s, luminanceWeights: w, behavior: b), s.points.count)) }
        if let s = curves.green { result.append((try ToneCurves(green: s, luminanceWeights: w, behavior: b), s.points.count)) }
        if let s = curves.blue { result.append((try ToneCurves(blue: s, luminanceWeights: w, behavior: b), s.points.count)) }
        if let s = curves.luma { result.append((try ToneCurves(luma: s, luminanceWeights: w, behavior: b), s.points.count)) }
        return result
    }

    /// The MSL `uint` that holds a tone-curve variant's point count, the hue-curve variant's packed point counts
    /// and the lane-form variant's lane forms (`VideoUniformStage.channel`).
    private static let pointCountName = "prismPointCount"
    /// A CLF lane form's input and parameters in `prismUberLane`.
    private static let laneInput = "x"
    private static let laneParameters = "k"
    /// The qualifier variant's first statement; the uber kernel declares `qgIn` and `qgMatte` across stages.
    private static let qualifierPrologue = "qgIn = v.xyz;\n"

    /// The analytic stage structures the kernel compiles, in variant ID order, and their IDs by statements.
    /// Variant IDs are this table's order; append new structures at the end.
    private struct AnalyticVariants: Sendable {
        var sources = [String]()
        var ids = [String: UInt32]()
        /// The forward ACES 2.0 Output Transform's ID.
        var aces = UInt32.max
        /// The lane-form variant's ID: CLF Log and Exponent, one form per lane.
        var lanes = UInt32.max
        /// CLF Log and Exponent lane expressions, the cases of `prismUberLane`, in form order, and their forms by
        /// expression.
        var laneSources = [String]()
        var laneForms = [String: UInt32]()
        /// The `curves` scalars per lane in the lane-form variant: the most parameters any lane form reads.
        var laneStride = 0

        mutating func add(_ source: String) {
            guard ids[source] == nil else { return }
            ids[source] = UInt32(sources.count)
            sources.append(source)
        }

        mutating func addLane(_ expression: String, parameters: Int) {
            laneStride = max(laneStride, parameters)
            guard laneForms[expression] == nil else { return }
            laneForms[expression] = UInt32(laneSources.count)
            laneSources.append(expression)
        }
    }

    private static let analyticVariants = Result { () throws -> AnalyticVariants in
        var table = AnalyticVariants()
        func add(_ stage: some AnalyticStage) throws { table.add(try stage.metalStatements(base: 0).source) }
        // Gamut compression, forward and inverse.
        for inverse in [false, true] { try add(GamutCompression.reference(inverse: inverse)) }
        // The forward Output Transform reads its data at `Parameters.acesOffset`.
        try add(ACESOutputTransform.preset(.rec709D65_100nit_in_Rec709D65_BT1886))
        table.aces = UInt32(table.sources.count - 1)
        try add(BT2390ToneMap(sourcePeak: 1000, targetPeak: 100))
        try add(PrismFilmic.sdr())
        for style in [CDLParameters.Style.clamped, .unclamped] {
            for inverse in [false, true] { try add(CDLParameters(style: style, inverse: inverse)) }
        }
        for mode in [PrimaryGrade.ContrastMode.sceneLinear, .codeValues] { try add(PrimaryGrade(contrastMode: mode)) }
        for mode in [LiftGammaGain.Mode.perChannel, .luminancePreserving()] { try add(LiftGammaGain(mode: mode)) }
        // Tone curves: master, red, green, blue and luma, with the point count read at run time.
        let spline = try MonotoneSpline(points: [SIMD2(0, 0), SIMD2(1, 1)])
        for curves in [
            try ToneCurves(master: spline), try ToneCurves(red: spline), try ToneCurves(green: spline),
            try ToneCurves(blue: spline), try ToneCurves(luma: spline)
        ] {
            table.add(try curves.metalStatements(base: 0, pointCount: pointCountName).source)
        }
        try add(ChromaKey(key: SIMD3(0, 1, 0)))
        try add(SpillSuppression(key: SIMD3(0, 1, 0), luminanceWeights: ZoneMasks.rec709Luminance))
        try add(BroadcastLegalizer(BroadcastLegal(bitDepth: 10, matrix: .bt709)))
        // Qualifiers: each space with every combination of enabled hue, saturation and luma windows, then the
        // qualified grade's blend without and with an exported matte.
        let window = Qualifier.Window(center: 0, width: 1)
        func addQualifiers(_ space: Qualifier.Space, math: VideoMath) throws {
            for axes in 0..<8 {
                let qualifier = try math.qualifier(
                    space: space, hue: axes & 1 != 0 ? window : nil, saturation: axes & 2 != 0 ? window : nil,
                    luma: axes & 4 != 0 ? window : nil)
                table.add(qualifierPrologue + qualifier.metalStatements(rgb: "v.xyz", matte: "qgMatte", base: 0).source)
            }
        }
        for space in [Qualifier.Space.oklch(.rec709), .oklch(.rec2020), .hsl] {
            try addQualifiers(space, math: .v1)
        }
        for exportsMatte in [false, true] { table.add(QualifiedGrade.metalBlend(exportsMatte: exportsMatte)) }
        // Float lookup tables with sizes and domains read from their data: a shaper, a cube (trilinear, tetrahedral),
        // then a shaper and a cube (trilinear, tetrahedral).
        let shaper = try FloatLookupTable.Shaper(samples: [.zero, .one])
        func cube(_ interpolation: FloatLookupTable.Interpolation) throws -> FloatLookupTable.Cube {
            try FloatLookupTable.Cube(gridSize: 2, samples: Array(repeating: .zero, count: 8), interpolation: interpolation)
        }
        var lookups = [try FloatLookupTable(shaper: shaper)]
        for withShaper in [false, true] {
            for interpolation in FloatLookupTable.Interpolation.allCases {
                lookups.append(try FloatLookupTable(shaper: withShaper ? shaper : nil, cube: cube(interpolation)))
            }
        }
        for lookup in lookups { table.add(try lookup.metalStatements(base: 0, runtimeLayout: true).source) }
        // CLF Log and Exponent: each lane runs its form's expression from `prismUberLane` on its own parameters.
        for lane in CLFLogCurve.metalLaneStructures(input: laneInput, parameters: laneParameters)
            + CLFExponentCurve.metalLaneStructures(input: laneInput, parameters: laneParameters) {
            table.addLane(lane.expression, parameters: lane.values.count)
        }
        guard table.laneSources.count <= 256 else { throw ColorError("CLF lane forms exceed the 8 bits per lane in `channel`.") }
        table.add("""
            for (uint lane = 0u; lane < 3u; ++lane) {
              v[lane] = prismUberLane(v[lane], (\(pointCountName) >> (8u * lane)) & 255u, curves + \(table.laneStride)u * lane);
            }

            """)
        table.lanes = UInt32(table.sources.count - 1)
        // Hue curves in linear Rec.709 and Rec.2020, every curve's point count and offset read at run time.
        for primaries in [OKLabPrimaries.rec709, .rec2020] {
            table.add(try HueCurves(primaries: primaries).metalStatements(base: 0, pointCounts: pointCountName).source)
        }
        // Append new sources after all released IDs. The windowless case already exists.
        try addQualifiers(.hsl, math: .v2)
        return table
    }

    /// The number of analytic stage structures the kernel compiles.
    package static var analyticVariantCount: Int { (try? analyticVariants.get().sources.count) ?? 0 }
    /// The number of CLF lane forms the lane-form variant compiles.
    package static var laneFormCount: Int { (try? analyticVariants.get().laneSources.count) ?? 0 }

    private static let inverseFlag: UInt32 = 1
    private static let reflectFlag: UInt32 = 2
    private static let parametricTypeZeroFlag: UInt32 = 4
    private static let flatToeFlag: UInt32 = 8

    // v1 transfer IDs: 1 gamma, 2 parametric; other IDs select a fixed expression. LogC3 reserves
    // 10000 + EI for each index in the ARRI table in LogCurvesCinema.swift (EI 160 through EI 1600).
    private static let gammaID: UInt32 = 1
    private static let parametricID: UInt32 = 2
    private static let fixedTransfers: [(id: UInt32, function: TransferFunction)] = [
        (3, .sRGB), (4, .bt709), (5, .bt2020TwelveBit), (6, .pq), (7, .hlg), (8, .vLog),
        (9, .log(.sLog3)), (10, .log(.logC4)), (11, .log(.acesCCT)), (12, .log(.davinciIntermediate)),
        (13, .log(.log3G10)), (14, .log(.canonLog2)), (15, .log(.canonLog3)), (16, .log(.blackmagicFilmGen5)),
        (17, .log(.fLog)), (18, .log(.fLog2)), (19, .log(.nLog)), (20, .log(.dLog)),
    ] + (160...1600).compactMap { value in
        LogC3ExposureIndex(value).map { (10000 + UInt32(value), .log(.logC3($0))) }
    }

    private static func encodeStage(_ stage: TransformStage) throws -> VideoUniformStage {
        var result = VideoUniformStage()
        switch stage {
        case .matrix(let a, let b, let c):
            result.kind = StageKind.matrix.rawValue
            (result.row0, result.row1, result.row2) = (a, b, c)
        case .transfer(let channel, let function, let encoding):
            try encodeTransfer(function, channel: channel, inverse: encoding, reflect: false, into: &result)
        case .parametric(let channel, let curve, let reflect):
            try encodeTransfer(.parametric(curve), channel: channel, inverse: false, reflect: reflect, into: &result)
        case .constantLuminance(let inverse):
            result.kind = StageKind.constantLuminance.rawValue
            result.flags = inverse ? inverseFlag : 0
        case .hlgDisplay(let peak, let gamma, let inverse):
            result.kind = StageKind.hlgDisplay.rawValue
            result.flags = inverse ? inverseFlag : 0
            (result.row0.x, result.row0.y) = try MetalStageEmitter.hlgParameters(
                peak: peak, gamma: gamma, inverse: inverse)
        case .clampNegative:
            result.kind = StageKind.clampNegative.rawValue
        case .clampUnit(let channel):
            result.kind = StageKind.clampUnit.rawValue
            result.channel = UInt32(channel)
        case .channels(let indices):
            guard indices.count <= 4 else { throw ColorError("Uber kernel channel maps support at most four lanes.") }
            result.kind = StageKind.channels.rawValue
            for (lane, index) in indices.enumerated() {
                result.channel |= UInt32(index) << (2 * lane)
            }
            result.flags = UInt32(indices.count)
        case .sampled(let channel, let samples):
            // StageEncoder sets the `curves` offset in `function`.
            result.kind = StageKind.sampled.rawValue
            result.channel = UInt32(channel)
            result.flags = UInt32(samples.count)
        case .lookup, .preciseLookup:
            throw ColorError("The uber kernel does not support lookup tables.")
        case .inverseCurve:
            throw ColorError("The uber kernel does not support inverse ICC curves.")
        case .xyzToLab, .labToXYZ:
            throw ColorError("The uber kernel does not support Lab stages.")
        case .paperWhite, .zeroInk:
            throw ColorError("The uber kernel does not support ink stages.")
        case .gamutCompress, .aces2Output, .bt2390ToneMap, .filmicView, .floatLookup, .cdl, .clfLog, .clfExponent,
             .primaryGrade, .liftGammaGain, .toneCurves, .hueCurves, .qualifiedGrade,
             .chromaKey, .spillSuppress, .broadcastLegalize:
            throw ColorError("Analytic stages encode through StageEncoder.")
        }
        return result
    }

    private static func encodeTransfer(
        _ function: TransferFunction, channel: Int, inverse: Bool, reflect: Bool, into stage: inout VideoUniformStage
    ) throws {
        stage.kind = StageKind.transfer.rawValue
        stage.channel = UInt32(channel)
        stage.flags = inverse ? inverseFlag : 0
        switch function {
        case .gamma(let gamma):
            stage.function = gammaID
            stage.row0.x = Float(inverse ? 1 / gamma : gamma)
            guard stage.row0.x.isFinite else { throw ColorError("Gamma exponent must fit the uber kernel's Float uniforms.") }
        case .parametric(let curve):
            stage.function = parametricID
            if reflect { stage.flags |= reflectFlag }
            // TransferFunction.evaluate in Core (piecewisePower, type 0 and types 1–4).
            let p = curve.parameters
            let g = Float(inverse ? 1 / p[0] : p[0])
            if curve.type == 0 {
                stage.flags |= parametricTypeZeroFlag
                stage.row0.x = g
            } else {
                let c = curve.type >= 3 ? p[3] : 0
                let d = curve.type >= 3 ? p[4] : -p[2] / p[1]
                let e = curve.type == 4 ? p[5] : (curve.type == 2 ? p[3] : 0)
                let f = curve.type == 4 ? p[6] : e
                let cut = inverse ? function.decode(d) : d
                if c == 0 { stage.flags |= flatToeFlag }
                stage.row0 = SIMD4(g, Float(p[1]), Float(p[2]), Float(c))
                stage.row1 = SIMD4(Float(d), Float(e), Float(f), Float(cut))
            }
            guard (0..<4).allSatisfy({ stage.row0[$0].isFinite && stage.row1[$0].isFinite }) else {
                throw ColorError("Parametric coefficients must fit the uber kernel's Float uniforms.")
            }
        default:
            guard let id = fixedTransfers.first(where: { $0.function == function })?.id else {
                throw ColorError("The uber kernel does not support this transfer function.")
            }
            stage.function = id
        }
    }

    /// Every analytic variant as one case of `prismUberAnalytic`. `curves` there starts at the stage's offset, so
    /// statements emitted for base 0 read the stage's own data.
    private static func analyticSource(_ table: AnalyticVariants) -> String {
        let cases = table.sources.enumerated().map { id, statements in
            let body = UInt32(id) == table.aces
                ? "{ device const float* curves = acesCurves;\n" + statements + "}\n" : statements
            return "    case \(id)u: {\n" + body + "        break;\n    }\n"
        }.joined()
        let lanes = table.laneSources.enumerated().map { form, expression in
            "    case \(form)u: return \(expression);\n"
        }.joined()
        return """
            // One lane of a CLF Log or Exponent stage: `\(laneInput)` is the lane's value and `\(laneParameters)` its parameters.
            inline float prismUberLane(float \(laneInput), uint form, device const float* \(laneParameters)) {
                switch (form) {
            \(lanes)    }
                return \(laneInput);
            }

            inline float4 prismUberAnalytic(float4 v, uint variant, uint \(pointCountName), device const float* curves,
                                            device const float* acesCurves, thread float3& qgIn, thread float& qgMatte) {
                switch (variant) {
            \(cases)    }
                return v;
            }

            """
    }

    package static var mslSource: String { (try? source.get()) ?? "" }

    private static let source = Result { () throws -> String in
        let analytic = try analyticSource(analyticVariants.get())
        let fixed = fixedTransfers.map { id, function in
            """
                case \(id)u:
                    return inverse ? \(function.metalExpression(input: "x", encoding: true))
                                   : \(function.metalExpression(input: "x", encoding: false));
            """
        }.joined(separator: "\n")
        let matrix = MetalStageEmitter.matrix(rows: ["stage.row0", "stage.row1", "stage.row2"])
        let constantLuminance = BT2020ConstantLuminance()
        // Gamma and parametric expressions follow TransferFunction.evaluate (gamma and piecewisePower).
        // HLG luminance and exponent follow HLGDisplay.luminance and HLGDisplay.factor.
        return "#include <metal_stdlib>\nusing namespace metal;\n"
            + VideoUniforms.mslSource + VideoSourceKernel.fetchSource + VideoSourceKernel.alphaSource + """
            struct PrismUberParameters {
                uint matteMode;
                uint acesOffset;
                uint pqToGamma;
            };

            inline float prismUberParametric(float x, bool inverse, constant PrismVideoStage& stage) {
                float g = stage.row0.x;
                if (stage.flags & \(parametricTypeZeroFlag)u) return pow(max(0.f, x), g);
                float a = stage.row0.y, b = stage.row0.z, c = stage.row0.w;
                float d = stage.row1.x, e = stage.row1.y, f = stage.row1.z, cut = stage.row1.w;
                if (inverse) {
                    if (x < cut) return stage.flags & \(flatToeFlag)u ? d : (x - f) / c;
                    return (pow(max(x - e, 0.f), g) - b) / a;
                }
                return x < cut ? c * x + f : pow(max(a * x + b, 0.f), g) + e;
            }

            inline float prismUberTransfer(float x, constant PrismVideoStage& stage) {
                bool inverse = (stage.flags & \(inverseFlag)u) != 0;
                switch (stage.function) {
                case \(gammaID)u:
                    return copysign(pow(abs(x), stage.row0.x), x);
                case \(parametricID)u:
                    if (stage.flags & \(reflectFlag)u) return copysign(prismUberParametric(abs(x), inverse, stage), x);
                    return prismUberParametric(x, inverse, stage);
            \(fixed)
                }
                return x;
            }

            inline float4 prismUberStage(float4 v, constant PrismVideoStage& stage, device const float* curves) {
                switch (stage.kind) {
                case \(StageKind.matrix.rawValue)u:
                    \(matrix)        break;
                case \(StageKind.transfer.rawValue)u:
                    v[stage.channel] = prismUberTransfer(v[stage.channel], stage);
                    break;
                case \(StageKind.constantLuminance.rawValue)u:
                    if (stage.flags & \(inverseFlag)u) \(constantLuminance.metalStatements("v.xyz", inverse: true))
                    else \(constantLuminance.metalStatements("v.xyz", inverse: false))
                    break;
                case \(StageKind.hlgDisplay.rawValue)u: {
                    float y = v.r * 0.2627f + v.g * 0.6780f + v.b * 0.0593f;
                    float peak = stage.row0.x, exponent = stage.row0.y;
                    float factor = 0.f;
                    if (0.f < y) {
                        factor = stage.flags & \(inverseFlag)u ? pow(y / peak, exponent) / peak : peak * pow(y, exponent);
                    }
                    v.xyz *= factor;
                    break;
                }
                case \(StageKind.clampNegative.rawValue)u:
                    v = max(v, 0.f);
                    break;
                case \(StageKind.clampUnit.rawValue)u:
                    v[stage.channel] = saturate(v[stage.channel]);
                    break;
                case \(StageKind.channels.rawValue)u: {
                    uint map = stage.channel, count = stage.flags;
                    v = float4(v[map & 3u], count > 1u ? v[(map >> 2u) & 3u] : 0.f,
                               count > 2u ? v[(map >> 4u) & 3u] : 0.f, count > 3u ? v[map >> 6u] : 0.f);
                    break;
                }
                case \(StageKind.sampled.rawValue)u: {
                    if (stage.row0.x != 0.f && isnan(v[stage.channel])) break;
                    float f = saturate(v[stage.channel]) * float(stage.flags - 1u);
                    uint low = min(uint(f), stage.flags - 2u);
                    uint offset = stage.function + low;
                    v[stage.channel] = mix(curves[offset], curves[offset + 1u], f - low);
                    break;
                }
                }
                return v;
            }

            """ + analytic + """
            inline float4 prismUberSignalStages(float4 v, constant PrismVideoUniforms& u, device const float* curves) {
                for (uint i = 0u; i < u.source.signalStageCount; ++i) v = prismUberStage(v, u.stages[i], curves);
                return v;
            }

            // A qualified grade's qualifier, inner stages and blend run as consecutive stages that share qgIn and qgMatte.
            // The ACES variant reads `curves + p.acesOffset`, a base the compiler knows is uniform, so its many
            // coefficient loads do not cost per-thread registers.
            inline float4 prismUberColorStages(float4 v, constant PrismVideoUniforms& u, constant PrismUberParameters& p,
                                               device const float* curves) {
                if (p.pqToGamma != 0u) {
                    uint base = u.source.signalStageCount;
                    v.x = \(TransferFunction.pq.metalExpression(input: "v.x", encoding: false));
                    v.y = \(TransferFunction.pq.metalExpression(input: "v.y", encoding: false));
                    v.z = \(TransferFunction.pq.metalExpression(input: "v.z", encoding: false));
                    constant PrismVideoStage& stage = u.stages[base + 3u];
                    \(matrix)
                    float3 exponent = float3(u.stages[base + 4u].row0.x, u.stages[base + 5u].row0.x,
                                             u.stages[base + 6u].row0.x);
                    v.xyz = copysign(pow(abs(v.xyz), exponent), v.xyz);
                    return v;
                }
                float3 qgIn = 0.f;
                float qgMatte = 0.f;
                for (uint i = u.source.signalStageCount; i < u.stageCount; ++i) {
                    constant PrismVideoStage& stage = u.stages[i];
                    if (stage.kind == \(StageKind.analytic.rawValue)u) {
                        v = prismUberAnalytic(v, stage.function, stage.channel, curves + stage.flags, curves + p.acesOffset,
                                              qgIn, qgMatte);
                    } else {
                        v = prismUberStage(v, stage, curves);
                    }
                }
                return v;
            }

            kernel void \(functionName)(texture2d<float, access::read> plane0 [[texture(0)]],
                                        texture2d<float, access::read> plane1 [[texture(1)]],
                                        texture3d<float> table [[texture(2)]],
                                        texture2d<float, access::write> output [[texture(3)]],
                                        device const float* curves [[buffer(0)]],
                                        constant PrismVideoUniforms& uniforms [[buffer(1)]],
                                        constant PrismUberParameters& parameters [[buffer(2)]],
                                        uint2 position [[thread_position_in_grid]]) {
                if (any(position >= uniforms.source.size)) return;
                float4 s = prismFetchSource(plane0, plane1, uniforms.source, position);
                s.xyz = prismUberSignalStages(s, uniforms, curves).xyz;
                float4 c = prismUberColorStages(prismAlphaIn(s, uniforms), uniforms, parameters, curves);
                if (parameters.matteMode == 0u) {
                    output.write(prismAlphaOut(c, s.w, uniforms), position);
                    return;
                }
                // VideoMatteOutput's combine, as FusedVideoKernel writes it for each mode.
                float a = s.w;
                float m = fmin(fmax(c.w, 0.f), 1.f);
                float combined = parameters.matteMode == 1u ? m : parameters.matteMode == 2u ? a * m : a + m - a * m;
                float alpha = fmin(fmax(combined, 0.f), 1.f);
                if (uniforms.alphaMode == 2 && a > uniforms.alphaThreshold) c.xyz *= alpha;
                output.write(float4(c.xyz, alpha), position);
            }
            """
    }
}
