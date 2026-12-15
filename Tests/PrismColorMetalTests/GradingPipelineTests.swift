import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

// Every grading stage in one `ColorPipeline`: a primary grade in linear light, lift/gamma/gain wheels and tone
// curves in the log grading space, hue curves in linear Rec.2020 and a qualified grade holding a primary grade and
// a CDL. Accuracy budgets follow docs/video.md "Accuracy budgets", in display units: 12-bit code values for the
// Rec.709 BT.1886 and Rec.2100 PQ signals, ΔE00 p99 and maximum for SDR, and for extended-linear EDR values
// relative error above 1% of the view's peak (in units of SDR white) and absolute error below it. Each budget
// states the value measured on this implementation (Apple M1 Pro, video compile options).

// MARK: - Encodings

/// Scene encodings with the values of PrismColorCatalog's entries (CameraSpaces.swift, SceneWorkingSpaces.swift).
private enum Spaces {
    static func scene(
        _ r: (Double, Double), _ g: (Double, Double), _ b: (Double, Double), white: Chromaticity = .d65,
        transfer: TransferFunction, adaptation: ChromaticAdaptation = .bradford
    ) throws -> RGBEncoding {
        try RGBEncoding(
            red: Chromaticity(r.0, r.1), green: Chromaticity(g.0, g.1), blue: Chromaticity(b.0, b.1),
            tone: GrayEncoding(white: white, transfer: transfer, reference: .scene), adaptation: adaptation)
    }

    /// `camera.slog3-sgamut3cine`: Sony S-Gamut3.Cine primaries, D65, S-Log3.
    static func sLog3() throws -> RGBEncoding {
        try scene((0.76600, 0.27500), (0.22500, 0.80000), (0.08900, -0.08700), transfer: .log(.sLog3))
    }

    /// `camera.logc4-awg4`: ARRI Wide Gamut 4, D65, LogC4, CAT02.
    static func logC4() throws -> RGBEncoding {
        try scene((0.7347, 0.2653), (0.1424, 0.8576), (0.0991, -0.0308), transfer: .log(.logC4), adaptation: .cat02)
    }

    /// `scene.davinci-wg-intermediate`: DaVinci Wide Gamut, D65, DaVinci Intermediate.
    static func davinciIntermediate() throws -> RGBEncoding {
        try scene((0.8000, 0.3130), (0.1682, 0.9877), (0.0790, -0.1155), transfer: .log(.davinciIntermediate))
    }

    /// `scene.rec709-linear`: ITU-R BT.709 primaries, D65, linear scene light.
    static func linearRec709() throws -> RGBEncoding {
        try scene((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), transfer: .gamma(1))
    }

    /// Display-linear encodings for the CIELAB comparison and the hand-composed EDR conversion.
    static func displayRec709() throws -> RGBEncoding {
        try RGBEncoding(red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06),
                        tone: GrayEncoding(transfer: .gamma(1)))
    }

    static func linearP3Display(white: Double) throws -> RGBEncoding {
        try RGBEncoding(red: .init(0.680, 0.320), green: .init(0.265, 0.690), blue: .init(0.150, 0.060),
                        tone: GrayEncoding(transfer: .gamma(1), reference: .display,
                                           referenceWhite: .candelasPerSquareMetre(white)))
    }

    static func linearRec2020Display(white: Double = 1) throws -> RGBEncoding {
        try RGBEncoding(red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046),
                        tone: GrayEncoding(transfer: .gamma(1), reference: .display,
                                           referenceWhite: .candelasPerSquareMetre(white)))
    }
}

// MARK: - Running plans

/// Runs a plan through the fused `samples` pipeline with the video compile options.
private func onDevice(_ plan: TransformPlan, _ inputs: [SIMD4<Double>]) throws -> [SIMD3<Double>] {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
    let input = inputs.map { SIMD4<Float>($0) }
    let buffer = try #require(device.makeBuffer(bytes: input, length: input.count * 16))
    let output = try #require(device.makeBuffer(length: input.count * 16))
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(resources.samples)
    encoder.setBuffer(buffer, offset: 0, index: 1)
    encoder.setBuffer(output, offset: 0, index: 2)
    resources.bindTables(to: encoder)
    encoder.dispatchThreads(
        .init(width: input.count, height: 1, depth: 1), threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
    let result = UnsafeBufferPointer(start: output.contents().assumingMemoryBound(to: SIMD4<Float>.self), count: input.count)
    return result.map { SIMD3<Double>(Double($0.x), Double($0.y), Double($0.z)) }
}

/// The CPU `Double` reference of a plan.
private func onCPU(_ plan: TransformPlan, _ inputs: [SIMD4<Double>]) throws -> [SIMD3<Double>] {
    try inputs.map { v in
        let out = try plan.referenceEvaluate(v)
        return SIMD3(out.x, out.y, out.z)
    }
}

private struct Random {
    var state: UInt64
    mutating func next() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(state >> 11) / Double(1 << 53)
    }
}

/// Log code values: a neutral ramp over the full code range, the six primaries and secondaries around mid
/// code at increasing saturation, and random codes (super-white and sub-black codes included).
private func logCodes() -> [SIMD4<Double>] {
    var random = Random(state: 0x6EAD_C0DE)
    var codes = (0...128).map { SIMD4(SIMD3(repeating: Double($0) / 128), 0) }
    let corners: [SIMD3<Double>] = [[1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1]]
    for corner in corners {
        for k in 0...20 {
            for gray in [0.3, 0.45, 0.6] {
                codes.append(SIMD4(SIMD3(repeating: gray) + (corner - 0.5) * (Double(k) / 40), 0))
            }
        }
    }
    for _ in 0..<2500 { codes.append(SIMD4(random.next(), random.next(), random.next(), 0)) }
    for _ in 0..<500 {
        codes.append(SIMD4(random.next() * 1.2 - 0.1, random.next() * 1.2 - 0.1, random.next() * 1.2 - 0.1, 0))
    }
    return codes
}

private func percentile99(_ values: [Double]) -> Double {
    let sorted = values.sorted()
    return sorted[min(sorted.count - 1, Int((Double(sorted.count) * 0.99).rounded(.up)) - 1)]
}

// MARK: - Display comparison

/// The error measures of one output against the CPU reference.
private struct DisplayError: CustomStringConvertible {
    var codesMax = 0.0, codesP99 = 0.0
    var deltaEMax = 0.0, deltaEP99 = 0.0
    var relative = 0.0, absolute = 0.0
    var description: String {
        "codes max \(codesMax) p99 \(codesP99), ΔE00 max \(deltaEMax) p99 \(deltaEP99), relative \(relative) absolute \(absolute)"
    }
}

private func compare(
    _ gpu: [SIMD3<Double>], _ cpu: [SIMD3<Double>], _ display: ColorPipeline.PresetDisplay
) throws -> DisplayError {
    var e = DisplayError()
    switch display {
    case .rec709BT1886, .rec2100PQ1000:
        let codes = zip(gpu, cpu).flatMap { g, c -> [Double] in (0..<3).map { (i: Int) -> Double in abs(g[i] - c[i]) * 4095 } }
        e.codesMax = codes.max() ?? 0
        e.codesP99 = percentile99(codes)
        if display == .rec709BT1886 {
            let linear = try Spaces.displayRec709()
            // BT.1886 with zero black: L = V^2.4, relative to the 100 cd/m² white.
            func lab(_ v: SIMD3<Double>) -> Lab {
                let l = SIMD3((0..<3).map { copysign(pow(abs(v[$0]), 2.4), v[$0]) })
                return Colorimetry.lab(linear.toD50 * l)
            }
            let deltas = zip(gpu, cpu).map { Colorimetry.deltaE2000(lab($0), lab($1)) }
            e.deltaEMax = deltas.max() ?? 0
            e.deltaEP99 = percentile99(deltas)
        }
    case .displayP3EDR:
        // 1% of the 1000 cd/m² view peak, in units of the 203 cd/m² SDR white.
        let floor = 0.01 * 1000 / ColorPipeline.edrSDRWhite()
        for (g, c) in zip(gpu, cpu) {
            for i in 0..<3 {
                let error = abs(g[i] - c[i])
                if abs(c[i]) >= floor { e.relative = max(e.relative, error / abs(c[i])) } else { e.absolute = max(e.absolute, error) }
            }
        }
    }
    return e
}

/// Budgets per workflow and output, set from the measured values `cpuMatchesMetal` prints. The ACES workflow
/// meets `ColorPipelineTests`' budgets for the ungraded presets. The wide-gamut workflow's maxima come from a few
/// far out-of-gamut LogC4 codes, where the grading stages' own `Float` error (hue curves 4e-4 relative, the
/// OKLCh round trip) meets a steep part of the rendering; its p99 values stay at the ungraded level.
private func withinBudget(_ e: DisplayError, _ workflow: Workflow, _ display: ColorPipeline.PresetDisplay) -> Bool {
    switch (workflow, display) {
    // Measured codes max 0.11, p99 0.010; ΔE00 max 3.2e-4, p99 1.8e-4.
    case (.aces, .rec709BT1886): e.codesMax < 0.5 && e.codesP99 < 0.05 && e.deltaEMax < 1e-3 && e.deltaEP99 < 3e-4
    // Measured codes max 0.031, p99 0.023.
    case (.aces, .rec2100PQ1000): e.codesMax < 0.25 && e.codesP99 < 0.05
    // Measured 3.7e-5 relative above the floor, 2.8e-6 absolute below it.
    case (.aces, .displayP3EDR): e.relative < 4e-4 && e.absolute < 2e-5
    // Measured codes max 0.25, p99 0.047; ΔE00 max 0.0062 (5 of 3507 samples above 1e-3: a bright cyan whose
    // luma-vs-saturation gain extrapolates to zero, so `Float` clips its chroma where `Double` keeps a trace),
    // p99 2.6e-4.
    case (.wideGamut, .rec709BT1886): e.codesMax < 0.5 && e.codesP99 < 0.1 && e.deltaEMax < 0.01 && e.deltaEP99 < 5e-4
    // Measured codes max 1.21 at LogC4 (0.005, 0.076, 0.632), whose red channel Prism Filmic's gamut
    // compression brings to 0.16 cd/m², near PQ black; p99 0.025.
    case (.wideGamut, .rec2100PQ1000): e.codesMax < 2 && e.codesP99 < 0.05
    // Measured 2.5e-4 relative above the floor, 3.3e-6 absolute below it.
    case (.wideGamut, .displayP3EDR): e.relative < 5e-4 && e.absolute < 2e-5
    }
}

// MARK: - Grades under test

/// The ACES workflow (S-Log3 into ACEScg working, ACEScct grading) and the wide-gamut workflow (LogC4 into linear
/// Rec.2020 working, DaVinci Wide Gamut Intermediate grading).
private enum Workflow: CaseIterable {
    case aces, wideGamut

    var linear: RGBEncoding { self == .aces ? ColorPipeline.acesCG : ColorPipeline.linearRec2020 }

    func grading() throws -> RGBEncoding { self == .aces ? ColorPipeline.acesCCT : try Spaces.davinciIntermediate() }

    func source() throws -> RGBEncoding { self == .aces ? try Spaces.sLog3() : try Spaces.logC4() }

    /// The luma weights of the wheels and tone curves in the grading space. ACEScct takes AP1's luminance row.
    /// DaVinci Wide Gamut's row has a negative blue weight, which the wheels and tone curves reject, so the
    /// wide-gamut grade takes the working space's (linear Rec.2020) row.
    func gradingWeights() -> SIMD3<Double> {
        ColorPipeline.luminanceWeights(for: self == .aces ? ColorPipeline.acesCCT : ColorPipeline.linearRec2020)
    }

    /// The encoding of the qualified grade: OKLCh on linear Rec.2020 for ACES, HSL on the log codes otherwise.
    func qualifiedEncoding() throws -> RGBEncoding { self == .aces ? ColorPipeline.linearRec2020 : try grading() }
}

/// Two sets of grading values with the same structure, and identity values.
private enum Variant { case a, b, identity }

/// DaVinci Intermediate's code for 0.18 scene light, the code-value contrast pivot on DaVinci Wide Gamut.
private let davinciMidGray = 0.336043

/// One stage of each grading kind. Value edits between variants keep the kernel structure.
private struct Grade {
    var primary: PrimaryGrade
    var wheels: LiftGammaGain
    var curves: ToneCurves
    var hue: HueCurves
    var qualified: QualifiedGrade

    /// The operations in pipeline order: primary grade in linear light, wheels and tone curves in the grading
    /// space, hue curves in linear Rec.2020, then the qualified grade.
    func looks(_ workflow: Workflow) throws -> ColorPipeline.Looks {
        ColorPipeline.Looks(operations: [
            .init(stages: [.primaryGrade(primary)], in: workflow.linear),
            .init(stages: [.liftGammaGain(wheels)], in: nil),
            .init(stages: [.toneCurves(curves)], in: nil),
            .init(stages: [.hueCurves(hue)], in: ColorPipeline.linearRec2020),
            .init(stages: [.qualifiedGrade(qualified)], in: try workflow.qualifiedEncoding()),
        ])
    }

    /// The same operations with no stages: the encoding route of `looks` without any grade.
    static func emptyLooks(_ workflow: Workflow) throws -> ColorPipeline.Looks {
        ColorPipeline.Looks(operations: [
            .init(stages: [], in: workflow.linear), .init(stages: [], in: nil), .init(stages: [], in: nil),
            .init(stages: [], in: ColorPipeline.linearRec2020), .init(stages: [], in: try workflow.qualifiedEncoding()),
        ])
    }
}

private func spline(_ points: [SIMD2<Double>], behavior: VideoBehaviorVersion = .v1) throws -> MonotoneSpline {
    try MonotoneSpline(points: points, behavior: behavior)
}

private func hueSpline(_ points: [SIMD2<Double>], behavior: VideoBehaviorVersion = .v1) throws -> PeriodicHueSpline {
    try PeriodicHueSpline(points: points, behavior: behavior)
}

private func primary(
    _ workflow: Workflow, _ v: Variant, behavior: VideoBehaviorVersion = .v1
) throws -> PrimaryGrade {
    let encoding = workflow.linear
    let weights = ColorPipeline.luminanceWeights(for: encoding)
    switch v {
    case .a:
        return try PrimaryGrade(encoding: encoding, exposureStops: 0.25, contrast: 1.12, saturation: 1.08,
                                luminanceWeights: weights, temperatureKelvin: 5600, tint: 3,
                                offset: [0.002, 0, -0.001], masterOffset: 0.001, behavior: behavior)
    case .b:
        return try PrimaryGrade(encoding: encoding, exposureStops: -0.4, contrast: 0.9, saturation: 0.85,
                                luminanceWeights: weights, temperatureKelvin: 7400, tint: -4,
                                offset: [-0.001, 0.003, 0.002], masterOffset: -0.002, behavior: behavior)
    case .identity:
        return try PrimaryGrade(encoding: encoding, luminanceWeights: weights, behavior: behavior)
    }
}

private func wheels(
    _ workflow: Workflow, _ v: Variant, mode: LiftGammaGain.Mode? = nil, behavior: VideoBehaviorVersion = .v1
) throws -> LiftGammaGain {
    let mode = mode ?? .luminancePreserving(weights: workflow.gradingWeights())
    switch v {
    case .a:
        return try LiftGammaGain(lift: [0.01, -0.005, 0], gamma: [1.04, 1, 0.97], gain: [1.03, 1, 0.98],
                                 offset: [0.002, 0, -0.002], masterLift: 0.005, masterGamma: 1.02, masterGain: 1.01,
                                 masterOffset: -0.003, mode: mode, behavior: behavior)
    case .b:
        return try LiftGammaGain(lift: [-0.008, 0.004, 0.012], gamma: [0.96, 1.03, 1.05], gain: [0.97, 1.02, 1.04],
                                 offset: [-0.001, 0.002, 0.001], masterLift: -0.004, masterGamma: 0.98,
                                 masterGain: 0.99, masterOffset: 0.002, mode: mode, behavior: behavior)
    case .identity:
        return try LiftGammaGain(mode: mode, behavior: behavior)
    }
}

private func curves(
    _ workflow: Workflow, _ v: Variant, luma: Bool = true, behavior: VideoBehaviorVersion = .v1
) throws -> ToneCurves {
    let weights = workflow.gradingWeights()
    let master: [SIMD2<Double>], red: [SIMD2<Double>], lumaPoints: [SIMD2<Double>]
    switch v {
    case .a:
        master = [[0, 0.01], [0.4, 0.42], [0.8, 0.79], [1.4, 1.36]]
        red = [[0, 0], [0.5, 0.51], [1.4, 1.4]]
        lumaPoints = [[0, 0], [0.5, 0.49], [1.4, 1.42]]
    case .b:
        master = [[0, -0.01], [0.35, 0.33], [0.85, 0.87], [1.4, 1.43]]
        red = [[0, 0.005], [0.45, 0.44], [1.4, 1.38]]
        lumaPoints = [[0, 0], [0.55, 0.57], [1.4, 1.39]]
    case .identity:
        master = [[0, 0], [0.4, 0.4], [0.8, 0.8], [1.4, 1.4]]
        red = [[0, 0], [0.5, 0.5], [1.4, 1.4]]
        lumaPoints = [[0, 0], [0.5, 0.5], [1.4, 1.4]]
    }
    return try ToneCurves(master: spline(master, behavior: behavior), red: spline(red, behavior: behavior),
                          luma: luma ? spline(lumaPoints, behavior: behavior) : nil, luminanceWeights: weights,
                          behavior: behavior)
}

private func hue(
    _ v: Variant, primaries: OKLabPrimaries = .rec2020, hueKnots: Int = 3, behavior: VideoBehaviorVersion = .v1
) throws -> HueCurves {
    let hues = Array([20.0, 140, 260, 330].prefix(hueKnots))
    let shift: [Double], gain: [Double], luma: [Double], lumaSat: [SIMD2<Double>], satSat: [SIMD2<Double>]
    switch v {
    case .a:
        shift = [6, -4, 3, 1]
        gain = [1.1, 0.95, 1.05, 1]
        luma = [0.01, -0.005, 0.004, 0]
        lumaSat = [[0, 0.9], [0.6, 1.05], [1, 0.95]]
        satSat = [[0, 1], [0.5, 1.08], [1, 0.92]]
    case .b:
        shift = [-5, 7, -2, 2]
        gain = [0.92, 1.08, 0.97, 1.02]
        luma = [-0.008, 0.006, -0.002, 0.001]
        lumaSat = [[0, 1.1], [0.5, 0.97], [1, 1.04]]
        satSat = [[0, 0.95], [0.45, 0.9], [1, 1.06]]
    case .identity:
        shift = [0, 0, 0, 0]
        gain = [1, 1, 1, 1]
        luma = [0, 0, 0, 0]
        lumaSat = [[0, 1], [0.6, 1], [1, 1]]
        satSat = [[0, 1], [0.5, 1], [1, 1]]
    }
    func knots(_ values: [Double]) -> [SIMD2<Double>] { zip(hues, values).map { SIMD2($0, $1) } }
    return try HueCurves(primaries: primaries, hueVsHue: hueSpline(knots(shift), behavior: behavior),
                         hueVsSaturation: hueSpline(knots(gain), behavior: behavior),
                         hueVsLuma: hueSpline(knots(luma), behavior: behavior),
                         lumaVsSaturation: spline(lumaSat, behavior: behavior),
                         saturationVsSaturation: spline(satSat, behavior: behavior), behavior: behavior)
}

private func qualifier(
    _ workflow: Workflow, _ v: Variant, hueAxis: Bool = true, behavior: VideoBehaviorVersion = .v1
) throws -> Qualifier {
    typealias Window = Qualifier.Window
    let b = v == .b
    switch workflow {
    case .aces:
        return try Qualifier(
            space: .oklch(.rec2020),
            hue: hueAxis ? Window(center: b ? 200 : 40, width: b ? 70 : 50, softness: b ? 20 : 30) : nil,
            saturation: Window(center: b ? 0.1 : 0.12, width: b ? 0.12 : 0.16, softness: b ? 0.08 : 0.06),
            luma: Window(center: b ? 0.5 : 0.6, width: b ? 0.5 : 0.6, softness: b ? 0.3 : 0.2),
            neutralSaturation: b ? 0.03 : 0.02, neutralHueWeight: b ? 0.2 : 0, invert: b, gamma: b ? 0.8 : 1.2,
            behavior: behavior)
    case .wideGamut:
        return try Qualifier(
            space: .hsl,
            hue: hueAxis ? Window(center: b ? 210 : 30, width: b ? 60 : 40, softness: b ? 25 : 20) : nil,
            saturation: Window(center: b ? 0.25 : 0.3, width: b ? 0.3 : 0.4, softness: b ? 0.15 : 0.1),
            luma: Window(center: b ? 0.45 : 0.4, width: b ? 0.4 : 0.5, softness: b ? 0.2 : 0.15),
            neutralSaturation: b ? 0.06 : 0.05, neutralHueWeight: b ? 0.1 : 0, invert: b, gamma: b ? 0.9 : 1.1,
            behavior: behavior)
    }
}

private func qualified(
    _ workflow: Workflow, _ v: Variant, hueAxis: Bool = true, cdl: Bool = true, behavior: VideoBehaviorVersion = .v1
) throws -> QualifiedGrade {
    let encoding = try workflow.qualifiedEncoding()
    let inner: PrimaryGrade
    let correction: CDLParameters
    switch (workflow, v) {
    case (.aces, .a):
        inner = try PrimaryGrade(encoding: encoding, exposureStops: 0.2, contrast: 1.1, saturation: 1.2, behavior: behavior)
    case (.aces, .b):
        inner = try PrimaryGrade(encoding: encoding, exposureStops: -0.3, contrast: 0.92, saturation: 0.8, behavior: behavior)
    case (.aces, .identity):
        inner = try PrimaryGrade(encoding: encoding, behavior: behavior)
    case (.wideGamut, .identity):
        inner = try PrimaryGrade(encoding: encoding, contrastMode: .codeValues, pivot: davinciMidGray, behavior: behavior)
    case (.wideGamut, _):
        let b = v == .b
        inner = try PrimaryGrade(encoding: encoding, contrast: b ? 0.9 : 1.1, contrastMode: .codeValues,
                                 pivot: davinciMidGray, saturation: b ? 0.85 : 1.15, offset: b ? [0, 0.004, -0.002] : [0.003, 0, -0.003],
                                 behavior: behavior)
    }
    switch v {
    case .a:
        correction = try CDLParameters(slope: [1.06, 0.98, 0.94], offset: [-0.01, 0.003, 0.015], power: [0.96, 1, 1.05],
                                       saturation: 1.1, style: .unclamped, behavior: behavior)
    case .b:
        correction = try CDLParameters(slope: [0.95, 1.03, 1.07], offset: [0.008, -0.004, -0.01], power: [1.04, 0.98, 0.95],
                                       saturation: 0.9, style: .unclamped, behavior: behavior)
    case .identity:
        correction = try CDLParameters(style: .unclamped, behavior: behavior)
    }
    let stages: [TransformStage] = cdl ? [.primaryGrade(inner), .cdl(correction)] : [.primaryGrade(inner)]
    return try QualifiedGrade(qualifier: qualifier(workflow, v, hueAxis: hueAxis, behavior: behavior), stages: stages)
}

private func grade(_ workflow: Workflow, _ v: Variant) throws -> Grade {
    try Grade(primary: primary(workflow, v), wheels: wheels(workflow, v), curves: curves(workflow, v), hue: hue(v),
              qualified: qualified(workflow, v))
}

/// The workflow's preset pipeline with `looks`.
private func pipeline(
    _ workflow: Workflow, _ display: ColorPipeline.PresetDisplay, looks: ColorPipeline.Looks,
    behavior: VideoBehaviorVersion = .v1
) throws -> ColorPipeline {
    switch workflow {
    case .aces:
        return try ColorPipeline.aces(source: .scene(workflow.source()), display: display, looks: looks, behavior: behavior)
    case .wideGamut:
        return try ColorPipeline.wideGamut(
            source: .scene(workflow.source()), display: display, workingSpace: ColorPipeline.linearRec2020,
            gradingSpace: workflow.grading(), looks: looks, behavior: behavior)
    }
}

// MARK: - Composition

/// `EncodingConversion`'s plan stages without the identities the pipeline omits.
private func conversion(_ from: RGBEncoding, _ to: RGBEncoding) throws -> [TransformStage] {
    try EncodingConversion(from: from, to: to).transformPlan().stages.filter { stage in
        switch stage {
        case .transfer(_, .gamma(1), _): false
        case .matrix(let a, let b, let c): !(a == SIMD4(1, 0, 0, 0) && b == SIMD4(0, 1, 0, 0) && c == SIMD4(0, 0, 1, 0))
        default: true
        }
    }
}

private func sameProgram(_ a: TransformPlan, _ b: TransformPlan) throws -> Bool {
    let pa = try MetalProgram(a), pb = try MetalProgram(b)
    return a.stages.count == b.stages.count && pa.source == pb.source && pa.coefficients == pb.coefficients
}

// MARK: - Frozen fixtures

private func fixtureClose(_ actual: SIMD3<Double>, _ expected: SIMD3<Double>) -> Bool {
    (0..<3).allSatisfy { abs(actual[$0] - expected[$0]) <= 1e-12 * max(1, abs(expected[$0])) }
}

/// Camera log code values: black, mid gray, a bright neutral, a saturated red, a saturated cyan, a skin tone and
/// a bright warm highlight.
private let fixtureInputs: [SIMD3<Double>] = [
    SIMD3(repeating: 0.1), SIMD3(repeating: 0.41), SIMD3(repeating: 0.6), [0.62, 0.30, 0.28], [0.30, 0.52, 0.58],
    [0.52, 0.42, 0.36], [0.80, 0.72, 0.60],
]

/// Frozen `.v1` outputs of grade `.a` through each workflow × output for `fixtureInputs`, CPU `Double`: display
/// codes for Rec.709 BT.1886 and Rec.2100 PQ, extended-linear Display P3 (SDR white 1.0) for EDR.
private let outputFixtures: [(Workflow, ColorPipeline.PresetDisplay, [SIMD3<Double>])] = [
    (.aces, .rec709BT1886, [
        [0.029311826397811915, 0.021185545867731092, 0.025533690539647345],
        [0.8002225333643089, 0.44260825365075346, 0.2757343080682975],
        [0.920730109604951, 0.7986744200529964, 0.7501254505698169],
        [0.999999990686774, 0.47087880956830785, 0.3325603210943009],
        [8.282100971842431e-08, 0.6582936563886828, 0.7249937899876207],
        [0.9641553846049046, 0.42580301483238786, 5.507907189845627e-08],
        [0.999999990686774, 0.9428628954769563, 0.9058831368453656],
    ]),
    (.aces, .displayP3EDR, [
        [0.00012222489038025936, 6.509732208550451e-05, 9.550049867825691e-05],
        [0.4365218650062773, 0.12478558214350492, 0.04493087437207883],
        [1.3641903709248324, 0.8673428577091963, 0.6750092152848411],
        [1.879573710226538, 0.079652214069442, 0.011575297170240681],
        [1.4874908804696219e-09, 0.33767099230618225, 0.45473528160663007],
        [0.8913575439833813, 0.10619679293266329, -7.232158491868312e-11],
        [3.7173821290958093, 2.525401318289114, 1.844751113737177],
    ]),
    (.aces, .rec2100PQ1000, [
        [0.03174295428661788, 0.02522510138660259, 0.02963815431142495],
        [0.47584975924016937, 0.3867357521252138, 0.2940918532139713],
        [0.6026624640805283, 0.568270428190171, 0.5404034402659442],
        [0.6186104378569356, 0.4007367376716455, 0.19209035629292565],
        [0.34798800763957755, 0.46656100654319105, 0.49973891697885264],
        [0.5427158272979827, 0.3885015048707929, 0.07582035867524621],
        [0.7112116981327847, 0.6812328292755474, 0.6460780638823348],
    ]),
    (.wideGamut, .rec709BT1886, [
        [0.10425213000311746, 0.0422645004434614, 0.03364708357225059],
        [1.0401693480837035, 0.9517986549230667, 0.6956511503900691],
        [1.0000218916490362, 1.0000025105465957, 0.9996636145841655],
        [1.0015838483449817, 1.0001817066986942, 0.9752219684369576],
        [0.8429703766823725, 1.009264858161464, 1.001646553417576],
        [1.0109634493290924, 1.0012650742127915, 0.8042411618878135],
        [0.9999999931120933, 1.0000000006912155, 0.9999999870487953],
    ]),
    (.wideGamut, .displayP3EDR, [
        [0.005946019458880499, 0.0010430460754542593, 0.0002754386343542073],
        [4.400891623582497, 1.5392816914968777, 0.22439772263751834],
        [4.816056189737845, 4.418500949364328, 4.000521737609332],
        [5.435129656382141, 3.6571581019690034, 2.1603208520009605],
        [0.6003643883563637, 3.3549551023071262, 3.4573594869468267],
        [5.838762324263622, 2.58377873883918, 0.33467372342119706],
        [4.926765796835279, 4.92462589831819, 4.9218794963054995],
    ]),
    (.wideGamut, .rec2100PQ1000, [
        [0.14725914881315022, 0.08744421596782717, 0.04140770015631069],
        [0.7185140765164487, 0.6327192712379306, 0.41101845882551474],
        [0.7466667024710658, 0.7402965285257702, 0.7293322533361406],
        [0.751827096247041, 0.721245945520214, 0.6634251280314751],
        [0.5834177230616484, 0.7053975449243263, 0.7133623587329095],
        [0.751827096247041, 0.6865448576254842, 0.45523258791315707],
        [0.751827096247041, 0.7517956899524028, 0.7517344109377184],
    ]),
]

// MARK: - Tests

@Suite struct GradingPipelineTests {
    /// Both workflows with every grading stage to each output, on the device against the CPU `Double` reference
    /// of the same plan.
    @Test func cpuMatchesMetal() throws {
        for workflow in Workflow.allCases {
            let looks = try grade(workflow, .a).looks(workflow)
            for display in ColorPipeline.PresetDisplay.allCases {
                let p = try pipeline(workflow, display, looks: looks)
                let samples = logCodes()
                let e = try compare(try onDevice(p.plan, samples), try onCPU(p.plan, samples), display)
                print("GradingPipeline", workflow, display, p.plan.stages.count, "stages:", e)
                #expect(withinBudget(e, workflow, display), "\(workflow) \(display): \(e)")
            }
        }
    }

    /// The composed plan equals the stage sequence composed by hand: identical stage count, Metal source and
    /// coefficients, and bit-identical CPU output.
    @Test func planEqualsHandComposition() throws {
        let rec2020 = ColorPipeline.linearRec2020

        let acesGrade = try grade(.aces, .a)
        let sLog3 = try Spaces.sLog3()
        let aces = try pipeline(.aces, .rec709BT1886, looks: acesGrade.looks(.aces))
        let acesTransform = try ACESOutputTransform.preset(.rec709D65_100nit_in_Rec709D65_BT1886)
        let acesHand = try TransformPlan(inputs: 3, stages:
            conversion(sLog3, ColorPipeline.acesCG) + [.gamutCompress(.reference), .primaryGrade(acesGrade.primary)]
            + conversion(ColorPipeline.acesCG, ColorPipeline.acesCCT)
            + [.liftGammaGain(acesGrade.wheels), .toneCurves(acesGrade.curves)]
            + conversion(ColorPipeline.acesCCT, rec2020) + [.hueCurves(acesGrade.hue), .qualifiedGrade(acesGrade.qualified)]
            + conversion(rec2020, ColorPipeline.aces2065_1) + [.aces2Output(acesTransform)]
            + acesTransform.encoding.encodingStages)

        let wideGrade = try grade(.wideGamut, .a)
        let logC4 = try Spaces.logC4()
        let dwgi = try Spaces.davinciIntermediate()
        let wide = try pipeline(.wideGamut, .displayP3EDR, looks: wideGrade.looks(.wideGamut))
        let filmic = try PrismFilmic.hdr(peak: 1000)
        let wideHand = try TransformPlan(inputs: 3, stages:
            conversion(logC4, rec2020) + [.primaryGrade(wideGrade.primary)] + conversion(rec2020, dwgi)
            + [.liftGammaGain(wideGrade.wheels), .toneCurves(wideGrade.curves)] + conversion(dwgi, rec2020)
            + [.hueCurves(wideGrade.hue)] + conversion(rec2020, dwgi) + [.qualifiedGrade(wideGrade.qualified)]
            + conversion(dwgi, rec2020) + [.filmicView(filmic)]
            + conversion(try Spaces.linearRec2020Display(), try Spaces.linearP3Display(white: 203))
            + [.gamutCompress(try displayP3CompressionFixture())])

        let samples = logCodes()
        for (p, hand) in [(aces.plan, acesHand), (wide.plan, wideHand)] {
            #expect(try sameProgram(p, hand))
            #expect(try onCPU(p, samples) == onCPU(hand, samples))
        }
    }

    /// Changing every grading value keeps the kernel source, so the cached pipeline is reused and the tables
    /// update in place; a structural change compiles a new source and the update throws before writing.
    @Test func valueEditsKeepKernelSource() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        for workflow in Workflow.allCases {
            for display in ColorPipeline.PresetDisplay.allCases {
                func program(_ g: Grade) throws -> MetalProgram {
                    try MetalProgram(pipeline(workflow, display, looks: g.looks(workflow)).plan)
                }
                let a = try grade(workflow, .a)
                let first = try program(a), second = try program(grade(workflow, .b))
                #expect(first.source == second.source, "\(workflow) \(display)")
                #expect(first.coefficients != second.coefficients)
                let tables = try MetalTables(first, device: device)
                #expect(tables.sharesKernel(with: second))
                try tables.update(from: second)
                let written = UnsafeBufferPointer(
                    start: tables.coefficients.contents().assumingMemoryBound(to: Float.self),
                    count: second.coefficients.count)
                #expect(Array(written) == second.coefficients)

                var structural = [(String, Grade)]()
                var g = a
                g.primary = try PrimaryGrade(encoding: workflow.linear, exposureStops: 0.25, contrast: 1.12,
                                             contrastMode: .codeValues, pivot: 0.18, saturation: 1.08)
                structural.append(("primary contrast mode", g))
                g = a
                g.wheels = try wheels(workflow, .a, mode: .perChannel)
                structural.append(("wheels mode", g))
                g = a
                g.curves = try curves(workflow, .a, luma: false)
                structural.append(("luma curve removed", g))
                g = a
                g.hue = try hue(.a, hueKnots: 4)
                structural.append(("hue knot count", g))
                g = a
                g.qualified = try qualified(workflow, .a, hueAxis: false)
                structural.append(("qualifier hue axis", g))
                g = a
                g.qualified = try qualified(workflow, .a, cdl: false)
                structural.append(("qualified inner stages", g))
                for (change, changed) in structural {
                    let other = try program(changed)
                    #expect(other.source != first.source, "\(workflow) \(display) \(change)")
                    #expect(!tables.sharesKernel(with: other), "\(change)")
                    #expect(throws: MetalTables.UpdateError.self, "\(change)") { try tables.update(from: other) }
                }
                #expect(Array(written) == second.coefficients)
            }
        }
    }

    /// Identity grading values give exactly the output of the same encoding route without any grade (each
    /// operation's encoding entered, no stages), on the CPU. Against the pipeline without grading operations the
    /// output differs only by the extra conversions' `Float` matrices and log round trips.
    @Test func identityGradingIsNoGrade() throws {
        let samples = logCodes()
        for workflow in Workflow.allCases {
            let identity = try grade(workflow, .identity).looks(workflow)
            for display in ColorPipeline.PresetDisplay.allCases {
                let graded = try onCPU(pipeline(workflow, display, looks: identity).plan, samples)
                let route = try onCPU(pipeline(workflow, display, looks: Grade.emptyLooks(workflow)).plan, samples)
                #expect(graded == route, "\(workflow) \(display)")
                let plain = try onCPU(pipeline(workflow, display, looks: .init()).plan, samples)
                let e = try compare(graded, plain, display)
                print("GradingPipeline identity", workflow, display, "against no grading operations:", e)
                // Measured codes max 0.034 (wide-gamut PQ near black), ΔE00 max 6.5e-6, EDR 3.0e-6 relative above
                // the floor and 1.8e-7 absolute below it.
                #expect(e.codesMax < 0.1 && e.deltaEMax < 2e-5 && e.relative < 1e-5 && e.absolute < 1e-6,
                        "\(workflow) \(display): \(e)")
            }
        }
    }

    /// The grading luminance weights come from the encoding's primaries and white.
    @Test func luminanceWeights() throws {
        let ap1 = ColorPipeline.luminanceWeights(for: ColorPipeline.acesCCT)
        #expect(simd_reduce_max(abs(ap1 - SIMD3(0.2722287, 0.6740818, 0.0536895))) < 1e-7)
        #expect(ColorPipeline.luminanceWeights(for: ColorPipeline.acesCG) == ap1)
        #expect(ColorPipeline.luminanceWeights(for: ColorPipeline.acesCG)
                == LiftGammaGain.luminanceWeights(ColorPipeline.acesCG))
        let rec2020 = ColorPipeline.luminanceWeights(for: ColorPipeline.linearRec2020)
        #expect(simd_reduce_max(abs(rec2020 - ZoneMasks.rec2020Luminance)) < 1e-4)
        // DaVinci Wide Gamut's imaginary blue primary (y = −0.1155) gives a negative luminance weight: `PrimaryGrade` and `ZoneMasks` take it, while the wheels and tone curves reject it.
        let dwg = ColorPipeline.luminanceWeights(for: try Spaces.davinciIntermediate())
        print("GradingPipeline DaVinci Wide Gamut luminance weights:", dwg)
        #expect(abs(dwg.sum() - 1) < 1e-12)
        #expect(dwg.z < 0)
        #expect(throws: (any Error).self) { try LiftGammaGain(mode: .luminancePreserving(weights: dwg)) }
        #expect(throws: (any Error).self) { try ToneCurves(luminanceWeights: dwg) }
        _ = try ZoneMasks(luminanceWeights: dwg, shadowsToMidtones: -4 ... -1, midtonesToHighlights: 1...3,
                          highlightsToSpecular: 3.5...5)
        _ = try PrimaryGrade(encoding: try Spaces.davinciIntermediate(), contrastMode: .codeValues,
                             pivot: davinciMidGray, saturation: 1.1, luminanceWeights: dwg)
        // `PrimaryGrade`'s default weights are its encoding's own luminance row.
        for encoding in [ColorPipeline.acesCG, ColorPipeline.linearRec2020] {
            let defaults = try PrimaryGrade(encoding: encoding).luminanceWeights
            #expect(simd_reduce_max(abs(defaults - ColorPipeline.luminanceWeights(for: encoding))) < 1e-12)
        }
    }

    /// Every grading stage, and a qualified grade's qualifier and inner stages, carries its behavior version
    /// into the pipeline's check: a stage built for another version than the pipeline's throws for its slot.
    @Test func behaviorVersions() throws {
        let g = try grade(.aces, .a)
        for stage: TransformStage in [.primaryGrade(g.primary), .liftGammaGain(g.wheels), .toneCurves(g.curves),
                                      .hueCurves(g.hue)] {
            #expect(ColorPipeline.behaviorVersions(of: stage) == [.v1])
        }
        #expect(ColorPipeline.behaviorVersions(of: .qualifiedGrade(g.qualified)) == [.v1, .v1, .v1])
        #expect(ColorPipeline.behaviorVersions(of: .matrix([1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0])) == [])

        func operation(_ kind: Int, _ v: VideoBehaviorVersion) throws -> ColorPipeline.Look {
            switch kind {
            case 0: .init(stages: [.primaryGrade(try primary(.aces, .a, behavior: v))], in: ColorPipeline.acesCG)
            case 1: .init(stages: [.liftGammaGain(try wheels(.aces, .a, behavior: v))], in: nil)
            case 2: .init(stages: [.toneCurves(try curves(.aces, .a, behavior: v))], in: nil)
            case 3: .init(stages: [.hueCurves(try hue(.a, behavior: v))], in: ColorPipeline.linearRec2020)
            case 4: .init(stages: [.chromaKey(try ChromaKey(key: [0, 1, 0], behavior: v))], in: nil)
            case 5: .init(stages: [.spillSuppress(try SpillSuppression(
                key: [0, 1, 0], luminanceWeights: ZoneMasks.rec709Luminance, behavior: v))], in: nil)
            case 6: .init(stages: [.broadcastLegalize(BroadcastLegalizer(
                try BroadcastLegal(bitDepth: 10, matrix: .bt709, behavior: v)))], in: nil)
            default: .init(stages: [.qualifiedGrade(try qualified(.aces, .a, behavior: v))], in: ColorPipeline.linearRec2020)
            }
        }
        for kind in 0..<8 {
            for stageVersion in VideoBehaviorVersion.allCases {
                let look = try operation(kind, stageVersion)
                for stage in look.stages {
                    #expect(ColorPipeline.behaviorVersions(of: stage).contains(stageVersion), "kind \(kind)")
                }
                for pipelineVersion in VideoBehaviorVersion.allCases {
                    let looks = ColorPipeline.Looks(operations: [look])
                    do {
                        _ = try pipeline(.aces, .rec709BT1886, looks: looks, behavior: pipelineVersion)
                        #expect(stageVersion == pipelineVersion, "kind \(kind)")
                    } catch let error as ColorPipelineError {
                        #expect(error == .behaviorMismatch(.grade), "kind \(kind)")
                        #expect(stageVersion != pipelineVersion, "kind \(kind)")
                    }
                }
            }
        }
    }

    /// Hue curves and OKLCh qualifiers need zero-origin, relative linear RGB in exactly their primaries, and a
    /// primary grade needs the encoding it was built for.
    @Test func encodingRules() throws {
        let rec2020 = ColorPipeline.linearRec2020
        let rec709 = try Spaces.linearRec709()
        let dwgi = try Spaces.davinciIntermediate()
        /// The `ColorPipelineError` a build throws, or nil when it succeeds. Other errors fail the test.
        func error(_ stages: [TransformStage], in encoding: RGBEncoding?, grade: Bool = false) -> ColorPipelineError? {
            do {
                let look = ColorPipeline.Look(stages: stages, in: encoding)
                let looks = grade ? ColorPipeline.Looks(grade: look) : ColorPipeline.Looks(operations: [look])
                _ = try pipeline(.aces, .rec709BT1886, looks: looks)
                return nil
            } catch let e as ColorPipelineError {
                return e
            } catch {
                Issue.record("Unexpected error \(error)")
                return nil
            }
        }
        let hue2020 = try hue(.a), hue709 = try hue(.a, primaries: .rec709)
        let oklch = try qualified(.aces, .a)
        let hsl = try qualified(.wideGamut, .a)
        let hslWithHue = try QualifiedGrade(qualifier: qualifier(.wideGamut, .a), stages: [.hueCurves(hue2020)])
        let hslWithCDL = try QualifiedGrade(qualifier: qualifier(.wideGamut, .a),
                                            stages: [.cdl(CDLParameters(style: .unclamped))])
        let acesPrimary = try primary(.aces, .a)
        let absolute = try Spaces.linearRec2020Display(white: 100)
        let relativeDisplay = try RGBEncoding(
            red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046),
            tone: GrayEncoding(transfer: .gamma(1), reference: .display))
        let accepted: [(String, [TransformStage], RGBEncoding?)] = [
            ("hue curves on linear Rec.2020", [.hueCurves(hue2020)], rec2020),
            ("hue curves on linear Rec.709", [.hueCurves(hue709)], rec709),
            ("OKLCh qualifier on linear Rec.2020", [.qualifiedGrade(oklch)], rec2020),
            ("HSL qualifier on log codes", [.qualifiedGrade(hsl)], dwgi),
            ("HSL qualifier in ACEScct", [.qualifiedGrade(hslWithCDL)], nil),
            ("primary grade on its own encoding", [.primaryGrade(acesPrimary)], ColorPipeline.acesCG),
        ]
        for (name, stages, encoding) in accepted {
            #expect(error(stages, in: encoding) == nil, "\(name)")
        }
        let rejected: [(String, [TransformStage], RGBEncoding?)] = [
            ("hue curves on ACEScg", [.hueCurves(hue2020)], ColorPipeline.acesCG),
            ("hue curves in the ACEScct grading space", [.hueCurves(hue2020)], nil),
            ("Rec.709 hue curves on linear Rec.2020", [.hueCurves(hue709)], rec2020),
            ("Rec.2020 hue curves on linear Rec.709", [.hueCurves(hue2020)], rec709),
            ("hue curves on log codes", [.hueCurves(hue2020)], dwgi),
            ("OKLCh qualifier on log codes", [.qualifiedGrade(oklch)], dwgi),
            ("OKLCh qualifier on ACEScg", [.qualifiedGrade(oklch)], ColorPipeline.acesCG),
            ("inner hue curves on log codes", [.qualifiedGrade(hslWithHue)], dwgi),
            ("ACEScg primary grade in the ACEScct grading space", [.primaryGrade(acesPrimary)], nil),
            ("ACEScg primary grade on linear Rec.2020", [.primaryGrade(acesPrimary)], rec2020),
            ("inner log-code primary grade in ACEScct", [.qualifiedGrade(hsl)], nil),
        ]
        for (name, stages, encoding) in rejected {
            #expect(error(stages, in: encoding) == .incompatibleEncodings(.grade), "\(name)")
        }
        #expect(error([.hueCurves(hue2020)], in: ColorPipeline.acesCG, grade: true) == .incompatibleEncodings(.grade))
        // Display-referred linear light: relative white is accepted, absolute cd/m² is not.
        func display(_ encoding: RGBEncoding) -> ColorPipelineError? {
            do throws(ColorPipelineError) {
                _ = try ColorPipeline(source: .scene(encoding), workingSpace: encoding,
                                      looks: .init(operations: [.init(stages: [.hueCurves(hue2020)], in: encoding)]),
                                      view: .bypass, display: .export(encoding))
                return nil
            } catch { return error }
        }
        #expect(display(relativeDisplay) == nil)
        #expect(display(absolute) == .incompatibleEncodings(.grade))
    }

    /// The CPU `Double` plan reproduces the frozen `.v1` fixtures; budget 1e-12 relative above 1, absolute below.
    @Test func frozenFixtures() throws {
        #expect(outputFixtures.count == Workflow.allCases.count * ColorPipeline.PresetDisplay.allCases.count)
        for (workflow, display, expected) in outputFixtures {
            let p = try pipeline(workflow, display, looks: grade(workflow, .a).looks(workflow))
            let out = try onCPU(p.plan, fixtureInputs.map { SIMD4($0, 0) })
            for (actual, value) in zip(out, expected) {
                #expect(fixtureClose(actual, value), "\(workflow) \(display): \(actual)")
            }
        }
    }
}

