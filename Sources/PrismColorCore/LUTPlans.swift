import Foundation

/// Limits and unsupported data encountered when compiling an already parsed LUT.
public enum LUTPlanError: LocalizedError, Equatable, Sendable {
    /// The one-based CLF node index. An equally spaced shaper cannot address half-float bit patterns.
    case unsupportedHalfDomain(node: Int)
    case tooManyStages(limit: Int)
    case tooManyCoefficients(limit: Int)
    /// The one-based CLF node index whose normalized samples overflow Float32.
    case unrepresentableLUTSample(node: Int)

    public var errorDescription: String? {
        switch self {
        case .unsupportedHalfDomain(let node): "CLF node \(node) uses a half-domain LUT, which these plans do not support."
        case .tooManyStages(let limit): "The compiled CLF plan exceeds \(limit) stages."
        case .tooManyCoefficients(let limit): "The compiled CLF plan exceeds \(limit) Float32 coefficients."
        case .unrepresentableLUTSample(let node): "CLF node \(node) has a normalized sample outside the Float32 range."
        }
    }
}

extension CubeLUT {
    /// A plan on straight RGB in the first table's declared input units, with alpha carried through.
    /// Trilinear is the v1 default, matching the default of the underlying float cube.
    public func transformPlan(interpolation: FloatLookupTable.Interpolation = .trilinear,
                              behavior: VideoBehaviorVersion = .v1) throws -> TransformPlan {
        switch behavior {
        case .v1, .v2:
            let shaper = try shaper.map {
                try FloatLookupTable.Shaper(samples: $0.samples, domainMin: $0.domainMin, domainMax: $0.domainMax)
            }
            let cube = try cube.map {
                try FloatLookupTable.Cube(gridSize: $0.gridSize, samples: $0.table.samples,
                                          domainMin: $0.table.domainMin, domainMax: $0.table.domainMax,
                                          interpolation: interpolation)
            }
            let lookup = try FloatLookupTable(shaper: shaper, cube: cube)
            return try TransformPlan(inputs: 3, stages: [.floatLookup(lookup)])
        }
    }
}

extension CLFProcessList {
    /// Compile on straight RGB with alpha carried through. Both endpoints use normalized float
    /// scaling: divide integer codes by the corresponding bit depth's scale factor, and use floating
    /// point values as-is. The plan does not quantize or clamp at bit-depth boundaries.
    public func transformPlan(behavior: VideoBehaviorVersion = .v1) throws -> TransformPlan {
        switch behavior {
        case .v1, .v2:
            // Match TransformPlan and MetalStageEmitter. Count expansions before creating stages or samples.
            let stageLimit = 1_024
            let coefficientLimit = CLFLimits.arrayValues
            guard nodes.count <= stageLimit else { throw LUTPlanError.tooManyStages(limit: stageLimit) }
            let stageCount = nodes.reduce(0) { $0 + $1.planStageCount(behavior: behavior) }
            guard stageCount <= stageLimit else { throw LUTPlanError.tooManyStages(limit: stageLimit) }

            var coefficientCount = 0
            for (index, node) in nodes.enumerated() {
                let values: [Double]
                switch node.operation {
                case .lut1D(let lut):
                    guard !lut.halfDomain else { throw LUTPlanError.unsupportedHalfDomain(node: index + 1) }
                    coefficientCount += 3 * lut.length
                    values = lut.values
                case .lut3D(let lut):
                    coefficientCount += lut.values.count
                    values = lut.values
                default: continue
                }
                guard coefficientCount <= coefficientLimit else {
                    throw LUTPlanError.tooManyCoefficients(limit: coefficientLimit)
                }
                let scale = node.outBitDepth.scaleFactor
                guard values.allSatisfy({ Float($0 / scale).isFinite }) else {
                    throw LUTPlanError.unrepresentableLUTSample(node: index + 1)
                }
            }

            var stages = [TransformStage]()
            stages.reserveCapacity(stageCount)
            for node in nodes {
                try node.appendPlanStages(to: &stages, behavior: behavior)
            }
            return try TransformPlan(inputs: 3, stages: stages)
        }
    }
}

private extension CLFNode {
    func planStageCount(behavior: VideoBehaviorVersion) -> Int {
        if case .range(let range) = operation { return range.planStageCount(behavior: behavior) }
        if case .matrix(let matrix) = operation, origin(for: matrix, behavior: behavior) != .zero { return 2 }
        return 1
    }

    // Per-channel LUT domains use a diagonal Matrix before a unit Range. For an expanding
    // channel, translate to its zero crossing before scaling to avoid cancellation near black.
    private func origin(for matrix: CLFMatrix, behavior: VideoBehaviorVersion) -> SIMD3<Float> {
        guard behavior == .v2, let offsets = matrix.offsets else { return .zero }
        let a = matrix.coefficients
        guard a[1] == 0, a[2] == 0, a[3] == 0, a[5] == 0, a[6] == 0, a[7] == 0 else { return .zero }
        var origin = SIMD3<Float>.zero
        for i in 0..<3 where abs(a[i * 4] * inBitDepth.scaleFactor / outBitDepth.scaleFactor) > 1 {
            let x = Float(-offsets[i] / a[i * 4] / inBitDepth.scaleFactor)
            if x.isFinite { origin[i] = x }
        }
        return origin
    }

    func appendPlanStages(to stages: inout [TransformStage], behavior: VideoBehaviorVersion) throws {
        // CLF v3, Implementation Notes, “Conversion Between Integer and Normalized Float Scaling”.
        let inputScale = inBitDepth.scaleFactor
        let outputScale = outBitDepth.scaleFactor
        switch operation {
        case .matrix(let matrix):
            // CLF v3, “Matrix”. The fourth column is in output code units and never uses inputScale.
            let scale = inputScale / outputScale
            var offsets = (matrix.offsets ?? .zero) / outputScale
            let a = matrix.coefficients
            let pivot = origin(for: matrix, behavior: behavior)
            if pivot != .zero {
                stages.append(.matrix([1, 0, 0, -pivot.x], [0, 1, 0, -pivot.y], [0, 0, 1, -pivot.z]))
                for i in 0..<3 where pivot[i] != 0 {
                    offsets[i] += Double(pivot[i]) * (a[i * 4] * scale)
                }
            }
            stages.append(.matrix(SIMD4(Float(a[0] * scale), Float(a[1] * scale), Float(a[2] * scale), Float(offsets.x)),
                                  SIMD4(Float(a[3] * scale), Float(a[4] * scale), Float(a[5] * scale), Float(offsets.y)),
                                  SIMD4(Float(a[6] * scale), Float(a[7] * scale), Float(a[8] * scale), Float(offsets.z))))
        case .range(let range):
            try range.appendPlanStages(to: &stages, inputScale: inputScale, outputScale: outputScale, behavior: behavior)
        case .lut1D(let lut):
            // CLF v3, “LUT1D”. The domain is nominal normalized input, with linear interpolation.
            let samples = (0..<lut.length).map { i -> SIMD3<Float> in
                if lut.components == 1 { return SIMD3(repeating: Float(lut.values[i] / outputScale)) }
                let j = 3 * i
                return SIMD3(Float(lut.values[j] / outputScale), Float(lut.values[j + 1] / outputScale),
                             Float(lut.values[j + 2] / outputScale))
            }
            stages.append(.floatLookup(try FloatLookupTable(shaper: .init(samples: samples))))
        case .lut3D(let lut):
            // CLF v3, “LUT3D” and “Appendix A: Interpolation”. Transpose the red and blue index axes.
            let n = lut.gridSize
            var samples = [SIMD3<Float>]()
            samples.reserveCapacity(n * n * n)
            for b in 0..<n {
                for g in 0..<n {
                    for r in 0..<n {
                        samples.append(SIMD3<Float>(lut.entry(r: r, g: g, b: b) / outputScale))
                    }
                }
            }
            let interpolation: FloatLookupTable.Interpolation = lut.interpolation == .trilinear ? .trilinear : .tetrahedral
            let cube = try FloatLookupTable.Cube(gridSize: n, samples: samples, interpolation: interpolation)
            stages.append(.floatLookup(try FloatLookupTable(cube: cube)))
        case .log(let log):
            stages.append(.clfLog(try CLFLogCurve(log, behavior: behavior)))
        case .exponent(let exponent):
            stages.append(.clfExponent(try CLFExponentCurve(exponent, behavior: behavior)))
        case .ascCDL(let cdl):
            let clamped = cdl.style == .fwd || cdl.style == .rev
            let inverse = cdl.style == .rev || cdl.style == .revNoClamp
            stages.append(.cdl(try CDLParameters(slope: cdl.slope, offset: cdl.offset, power: cdl.power,
                                                 saturation: cdl.saturation, style: clamped ? .clamped : .unclamped,
                                                 inverse: inverse, behavior: behavior)))
        }
    }
}

private extension CLFRange {
    func planStageCount(behavior: VideoBehaviorVersion) -> Int {
        guard minOutValue != nil, maxOutValue != nil, minOutValue != maxOutValue else { return 1 }
        return (style == .noClamp ? 1 : 5) + (behavior == .v2 && minInValue != 0 ? 1 : 0)
    }

    // CLF v3, “Range”. Use the written output bound for a one-sided clamp, even when rounding
    // makes it differ from the scaled input bound. The unclamped side retains its normalized value.
    func appendPlanStages(to stages: inout [TransformStage], inputScale: Double, outputScale: Double,
                          behavior: VideoBehaviorVersion) throws {
        if let minInValue, let maxInValue, let minOutValue, let maxOutValue {
            let inLower = minInValue / inputScale
            let inWidth = maxInValue / inputScale - inLower
            let outLower = minOutValue / outputScale
            let outWidth = maxOutValue / outputScale - outLower
            if minOutValue == maxOutValue {
                stages.append(Self.affine(scale: 0, offset: outLower))
                return
            }
            guard inWidth.isFinite, inWidth > 0, outWidth.isFinite, outWidth > 0 else {
                throw ColorError("CLF Range needs finite, ordered normalized endpoints.")
            }
            // Separate the translation from the scale. For a narrow interval the two independently
            // rounded coefficients of x * scale - lower * scale can lose most of a sample interval.
            // Keep the part of a Double endpoint that the Float translation cannot represent.
            var lower = inLower
            if behavior == .v2, inLower != 0 {
                let origin = Double(Float(inLower))
                stages.append(Self.affine(scale: 1, offset: -origin))
                lower -= origin
            }
            if style == .noClamp {
                let scale = outWidth / inWidth
                guard Float(scale) > 0 else { throw ColorError("CLF Range scale underflows Float.") }
                stages.append(Self.affine(scale: scale, offset: outLower - lower * scale))
            } else {
                let scale = 1 / inWidth
                guard Float(scale) > 0, Float(outWidth) > 0 else {
                    throw ColorError("CLF Range scale underflows Float.")
                }
                stages.append(Self.affine(scale: scale, offset: -lower * scale))
                for channel in 0..<3 { stages.append(.clampUnit(channel: channel)) }
                stages.append(Self.affine(scale: outWidth, offset: outLower))
            }
        } else if let bound = minOutValue ?? maxOutValue {
            // A direct RGB clamp passes unclamped samples through exactly, even at a distant bound.
            // .clampNegative also writes alpha and has no parameter for the bound.
            stages.append(.clfExponent(try .rangeBound(bound / outputScale, upper: minOutValue == nil,
                                                       behavior: behavior)))
        }
    }

    static func affine(scale: Double, offset: Double) -> TransformStage {
        let s = Float(scale), o = Float(offset)
        return .matrix(SIMD4(s, 0, 0, o), SIMD4(0, s, 0, o), SIMD4(0, 0, s, o))
    }
}

/// One CLF `Log` node, on straight RGB in normalized floating-point scaling.
public struct CLFLogCurve: Hashable, Sendable {
    public let style: CLFLog.Style
    public let behavior: VideoBehaviorVersion
    private let channels: [Channel]

    private struct Channel: Hashable, Sendable {
        let logBase: Double
        let logSlope: Double
        let logOffset: Double
        let linSlope: Double
        let linOffset: Double
        let toe: Toe?

        struct Toe: Hashable, Sendable {
            let linBreak: Double
            let logBreak: Double
            let slope: Double
            let offset: Double
        }

        // CLF v3, “Log”, “Solving for LogParams”. Base conversion keeps the exponent and logarithm
        // well-defined even if the original base rounds to 1 in Float32.
        init(_ p: CLFLog.Parameters?, camera: Bool) {
            let base = p?.base ?? 2
            logBase = log2(base)
            logSlope = p?.logSideSlope ?? 1
            logOffset = p?.logSideOffset ?? 0
            linSlope = p?.linSideSlope ?? 1
            linOffset = p?.linSideOffset ?? 0
            if camera, let linBreak = p?.linSideBreak {
                let argument = linSlope * linBreak + linOffset
                let logBreak = logSlope * (log2(argument) / logBase) + logOffset
                let slope = p?.linearSlope ?? logSlope * (linSlope / (argument * log(base)))
                toe = Toe(linBreak: linBreak, logBreak: logBreak, slope: slope, offset: logBreak - slope * linBreak)
            } else {
                // A missing channel has the nominal log parameters and no prescribed camera break.
                toe = nil
            }
        }
    }

    fileprivate init(_ log: CLFLog, behavior: VideoBehaviorVersion) throws {
        style = log.style
        self.behavior = behavior
        channels = CLFChannel.allCases.map { lane in
            Channel(log.parameters.first { $0.channel == nil || $0.channel == lane }, camera: log.style.isCamera)
        }
        try validate()
    }

    // CLF v3, “Log”. FLT_MIN denotes the least positive normal Float32, including in Double math.
    // `parameter` makes each LogParams-derived constant; the default writes its value.
    private func evaluateChannel<S: CurveScalar>(_ x: S, lane: Int,
                                                 parameter: @escaping (Double) -> S = { S($0) }) -> S {
        let p = channels[lane]
        let floor = S(Double(Float.leastNormalMagnitude))
        switch behavior {
        case .v1, .v2:
            switch style {
            case .log10: return S.logTen(S.maximum(x, floor))
            case .antiLog10: return S.power(S(10), x)
            case .log2: return S.logTwo(S.maximum(x, floor))
            case .antiLog2: return S.expTwo(x)
            case .linToLog, .cameraLinToLog:
                let logSegment = {
                    parameter(p.logSlope)
                        * (S.logTwo(S.maximum(parameter(p.linSlope) * x + parameter(p.linOffset), floor))
                            / parameter(p.logBase))
                        + parameter(p.logOffset)
                }
                guard let toe = p.toe else { return logSegment() }
                return S.below(parameter(toe.linBreak), x, logSegment,
                               { parameter(toe.slope) * x + parameter(toe.offset) })
            case .logToLin, .cameraLogToLin:
                let logSegment = {
                    let exponent = (x - parameter(p.logOffset)) / parameter(p.logSlope)
                    return (S.expTwo(exponent * parameter(p.logBase)) - parameter(p.linOffset)) / parameter(p.linSlope)
                }
                guard let toe = p.toe else { return logSegment() }
                return S.below(parameter(toe.logBreak), x, logSegment,
                               { (x - parameter(toe.offset)) / parameter(toe.slope) })
            }
        }
    }
}

extension CLFLogCurve: AnalyticStage {
    package func validate() throws {
        guard style.usesParameters else { return }
        let inverse = style == .logToLin || style == .cameraLogToLin
        for p in channels {
            guard [p.logBase, p.logSlope, p.logOffset, p.linSlope, p.linOffset].allSatisfy({ Float($0).isFinite }),
                  Float(p.logBase) != 0, !inverse || (Float(p.logSlope) != 0 && Float(p.linSlope) != 0) else {
                throw ColorError("CLF Log needs finite Float coefficients and nonzero Float divisors.")
            }
            if let toe = p.toe {
                guard [toe.linBreak, toe.logBreak, toe.slope, toe.offset].allSatisfy({ Float($0).isFinite }),
                      !inverse || Float(toe.slope) != 0 else {
                    throw ColorError("CLF camera Log needs finite Float toe coefficients and a nonzero inverse toe slope.")
                }
            }
        }
    }

    package func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(evaluateChannel(rgb.x, lane: 0), evaluateChannel(rgb.y, lane: 1), evaluateChannel(rgb.z, lane: 2))
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        let channels = (0..<3).map { evaluateChannel(ShaderScalar("v[\($0)]"), lane: $0).source }
        return ("v.xyz = float3(\(channels.joined(separator: ", ")));\n", [])
    }

    /// Lane `lane`'s expression of the MSL `float` `input` with each parameter read from `parameters[i]`, in order of
    /// use, instead of written as a literal, and those parameters' values. Apart from the loads it is the expression
    /// `metalStatements(base:)` writes for the lane, for a kernel that compiles each lane structure once (the uber
    /// kernel).
    package func metalLane(_ lane: Int, input: String, parameters: String) -> (expression: String, values: [Float]) {
        clfLane(parameters) { evaluateChannel(ShaderScalar(input), lane: lane, parameter: $0) }
    }

    /// `metalLane` for one lane of every lane structure: each style, with and without a camera toe.
    package static func metalLaneStructures(input: String, parameters: String) -> [(expression: String, values: [Float])] {
        var result = [(expression: String, values: [Float])]()
        for behavior in VideoBehaviorVersion.allCases {
            for style in CLFLog.Style.allCases {
                for linSideBreak in style.isCamera ? [nil, 0.25] : [nil] as [Double?] {
                    let values = style.usesParameters ? [CLFLog.Parameters(
                        base: 10, logSideSlope: 0.25, logSideOffset: 0.5, linSideSlope: 2, linSideOffset: 0.01,
                        linSideBreak: linSideBreak, linearSlope: nil, channel: nil)] : []
                    guard let curve = try? CLFLogCurve(CLFLog(style: style, parameters: values), behavior: behavior)
                    else { continue }
                    result.append(curve.metalLane(0, input: input, parameters: parameters))
                }
            }
        }
        return result
    }
}

/// Builds a CLF lane expression whose parameters are loads from `parameters`, numbered in order of use.
private func clfLane(
    _ parameters: String, _ build: (@escaping (Double) -> ShaderScalar) -> ShaderScalar
) -> (expression: String, values: [Float]) {
    var values = [Float]()
    let expression = build { value in
        values.append(Float(value))
        return ShaderScalar("\(parameters)[\(values.count - 1)]")
    }
    return (expression.source, values)
}

/// A CLF `Exponent` node or one-sided `Range` clamp, on straight RGB in normalized float scaling.
public struct CLFExponentCurve: Hashable, Sendable {
    public let behavior: VideoBehaviorVersion
    private let operation: Operation

    private enum Operation: Hashable, Sendable {
        case power(CLFExponent.Style, [Channel])
        case rangeBound(Double, upper: Bool)
    }

    private struct Channel: Hashable, Sendable {
        let power: Double
        let toe: Toe?

        struct Toe: Hashable, Sendable {
            let offset: Double
            let cut: Double
            let slope: Double
        }

        init(exponent: Double, offset: Double, reverse: Bool) {
            power = reverse ? 1 / exponent : exponent
            // CLF v3, “Exponent”, monCurve equations and zero-divisor notes. At exponent 1
            // the toe's limiting slope is 1. At offset 0, only the nonnegative power leg remains.
            if exponent != 1, offset != 0 {
                let xBreak = offset / (exponent - 1)
                let baseAtBreak = (xBreak + offset) / (1 + offset)
                let yBreak = pow(baseAtBreak, exponent)
                // The slope is the power leg's derivative at the break, equivalent to yBreak/xBreak.
                let slope = exponent / (1 + offset) * pow(baseAtBreak, exponent - 1)
                toe = Toe(offset: offset, cut: reverse ? yBreak : xBreak, slope: slope)
            } else {
                toe = nil
            }
        }
    }

    fileprivate init(_ exponent: CLFExponent, behavior: VideoBehaviorVersion) throws {
        // CLF v3, “Exponent”, ExponentParams attributes. Missing channels take the nominal
        // exponent and offset, with negative inputs still following the declared style.
        let channels = CLFChannel.allCases.map { lane in
            let p = exponent.parameters.first { $0.channel == nil || $0.channel == lane }
            return Channel(exponent: p?.exponent ?? 1, offset: p?.offset ?? 0, reverse: exponent.style.isReverse)
        }
        try self.init(operation: .power(exponent.style, channels), behavior: behavior)
    }

    private init(operation: Operation, behavior: VideoBehaviorVersion) throws {
        self.operation = operation
        self.behavior = behavior
        try validate()
    }

    fileprivate static func rangeBound(_ edge: Double, upper: Bool, behavior: VideoBehaviorVersion) throws -> Self {
        try Self(operation: .rangeBound(edge, upper: upper), behavior: behavior)
    }

    // `parameter` makes each ExponentParams-derived constant and the Range bound; the default writes its value.
    private func evaluateChannel<S: CurveScalar>(_ x: S, lane: Int,
                                                 parameter: @escaping (Double) -> S = { S($0) }) -> S {
        switch behavior {
        case .v1, .v2:
            switch operation {
            case .power(let style, let channels):
                return Self.evaluateExponent(x, style: style, channel: channels[lane], parameter: parameter)
            case .rangeBound(let edge, let upper):
                let bound = parameter(edge)
                return upper ? S.below(bound, x, { bound }, { x }) : S.below(x, bound, { bound }, { x })
            }
        }
    }

    // CLF v3, “Exponent”, basic and monCurve equations.
    private static func evaluateExponent<S: CurveScalar>(_ x: S, style: CLFExponent.Style, channel p: Channel,
                                                         parameter: (Double) -> S) -> S {
        let zero = S(0)
        func power(_ x: S) -> S {
            if p.power == 1 { return x }
            if p.power == 0 { return S(1) }
            return S.power(x, parameter(p.power))
        }
        func monCurve(_ x: S) -> S {
            guard let toe = p.toe else { return p.power == 1 ? x : power(S.maximum(zero, x)) }
            return S.below(x, parameter(toe.cut), {
                style.isReverse ? x / parameter(toe.slope) : x * parameter(toe.slope)
            }, {
                if style.isReverse { return parameter(1 + toe.offset) * power(x) - parameter(toe.offset) }
                return power((x + parameter(toe.offset)) / parameter(1 + toe.offset))
            })
        }

        switch style {
        case .basicFwd, .basicRev: return power(S.maximum(zero, x))
        case .basicMirrorFwd, .basicMirrorRev: return S.signed(power(S.magnitude(x)), x)
        case .basicPassThruFwd, .basicPassThruRev: return S.below(x, zero, { x }, { power(x) })
        case .monCurveFwd, .monCurveRev: return monCurve(x)
        case .monCurveMirrorFwd, .monCurveMirrorRev:
            return S.below(x, zero, { zero - monCurve(zero - x) }, { monCurve(x) })
        }
    }
}

extension CLFExponentCurve: AnalyticStage {
    package func validate() throws {
        let channels: [Channel]
        switch operation {
        case .power(_, let values): channels = values
        case .rangeBound(let edge, _):
            guard Float(edge).isFinite else { throw ColorError("CLF Range needs a finite Float bound.") }
            return
        }
        for p in channels {
            guard Float(p.power).isFinite, p.power == 0 || Float(p.power) != 0 else {
                throw ColorError("CLF Exponent needs a representable Float power.")
            }
            if let toe = p.toe {
                guard Float(toe.cut).isFinite, Float(toe.slope).isFinite, Float(toe.slope) > 0 else {
                    throw ColorError("CLF Exponent needs a finite Float break and positive Float toe slope.")
                }
            }
        }
    }

    package func evaluate(_ rgb: SIMD3<Double>) -> SIMD3<Double> {
        SIMD3(evaluateChannel(rgb.x, lane: 0), evaluateChannel(rgb.y, lane: 1), evaluateChannel(rgb.z, lane: 2))
    }

    package func metalStatements(base: Int) throws -> (source: String, coefficients: [Float]) {
        let channels = (0..<3).map { evaluateChannel(ShaderScalar("v[\($0)]"), lane: $0).source }
        return ("v.xyz = float3(\(channels.joined(separator: ", ")));\n", [])
    }

    /// Lane `lane`'s expression of the MSL `float` `input` with each parameter read from `parameters[i]`, in order of
    /// use, instead of written as a literal, and those parameters' values. Apart from the loads it is the expression
    /// `metalStatements(base:)` writes for the lane, for a kernel that compiles each lane structure once (the uber
    /// kernel).
    package func metalLane(_ lane: Int, input: String, parameters: String) -> (expression: String, values: [Float]) {
        clfLane(parameters) { evaluateChannel(ShaderScalar(input), lane: lane, parameter: $0) }
    }

    /// `metalLane` for one lane of every lane structure: each style with a power of one, zero and any other value,
    /// with and without a monCurve toe, and both one-sided Range bounds.
    package static func metalLaneStructures(input: String, parameters: String) -> [(expression: String, values: [Float])] {
        var result = [(expression: String, values: [Float])]()
        for behavior in VideoBehaviorVersion.allCases {
            var curves = [false, true].compactMap { try? rangeBound(0.5, upper: $0, behavior: behavior) }
            for style in CLFExponent.Style.allCases {
                for exponent in [1, 0, 2.5] {
                    for offset in style.isMonCurve ? [0, 0.1] : [nil] as [Double?] {
                        let values = [CLFExponent.Parameters(exponent: exponent, offset: offset, channel: nil)]
                        if let curve = try? CLFExponentCurve(CLFExponent(style: style, parameters: values),
                                                             behavior: behavior) {
                            curves.append(curve)
                        }
                    }
                }
            }
            result += curves.map { $0.metalLane(0, input: input, parameters: parameters) }
        }
        return result
    }
}
