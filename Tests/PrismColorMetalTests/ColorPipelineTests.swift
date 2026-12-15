@preconcurrency import ColorSync
import Foundation
import Metal
import PrismColorApple
import PrismColorCore
import PrismColorMetal
import Testing
import simd

// Accuracy budgets follow docs/video.md "Accuracy budgets", in display units: 12-bit code values for the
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

    /// `scene.davinci-wg` and `scene.davinci-wg-intermediate`: DaVinci Wide Gamut, D65.
    static func davinciWideGamut(intermediate: Bool) throws -> RGBEncoding {
        try scene((0.8000, 0.3130), (0.1682, 0.9877), (0.0790, -0.1155),
                  transfer: intermediate ? .log(.davinciIntermediate) : .gamma(1))
    }

    /// Display-linear encodings for the CIELAB comparison: ITU-R BT.709 primaries, D65.
    static func displayRec709() throws -> RGBEncoding {
        try RGBEncoding(red: .init(0.64, 0.33), green: .init(0.30, 0.60), blue: .init(0.15, 0.06),
                        tone: GrayEncoding(transfer: .gamma(1)))
    }

    static func linearP3Display(white: Double) throws -> RGBEncoding {
        try RGBEncoding(red: .init(0.680, 0.320), green: .init(0.265, 0.690), blue: .init(0.150, 0.060),
                        tone: GrayEncoding(transfer: .gamma(1), reference: .display,
                                           referenceWhite: .candelasPerSquareMetre(white)))
    }

    static func linearRec2020Display() throws -> RGBEncoding {
        try RGBEncoding(red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046),
                        tone: GrayEncoding(transfer: .gamma(1), reference: .display,
                                           referenceWhite: .candelasPerSquareMetre(1)))
    }

    static func srgbProfile() throws -> AppleProfile {
        try AppleProfile.colorSyncNamed(try #require(kColorSyncSRGBProfile).takeUnretainedValue())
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
    var random = Random(state: 0x5EED_C0DE)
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

/// sRGB device codes: the 9³ grid and random codes, as the scene bridge's qualification uses.
private func srgbCodes() -> [SIMD4<Double>] {
    var random = Random(state: 0xC0FFEE)
    var codes = [SIMD4<Double>]()
    for r in 0...8 { for g in 0...8 { for b in 0...8 { codes.append(SIMD4(Double(r) / 8, Double(g) / 8, Double(b) / 8, 0)) } } }
    for _ in 0..<1000 { codes.append(SIMD4(random.next(), random.next(), random.next(), 0)) }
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

/// Budgets per preset output, set from the measured values each test prints.
private func withinBudget(_ e: DisplayError, _ display: ColorPipeline.PresetDisplay) -> Bool {
    switch display {
    // BT.1886 codes: measured at most 0.46 (sRGB through the wide-gamut preset; the inverse EOTF's slope grows
    // without bound toward zero, so a `Float` ulp of light near black is a large fraction of a code), p99 at
    // most 0.023. ΔE00: maximum 4.0e-4, p99 2.2e-4.
    case .rec709BT1886: e.codesMax < 0.5 && e.codesP99 < 0.05 && e.deltaEMax < 1e-3 && e.deltaEP99 < 3e-4
    // PQ codes: measured at most 0.14, p99 0.025 (the `Float` PQ encode).
    case .rec2100PQ1000: e.codesMax < 0.25 && e.codesP99 < 0.05
    // EDR: measured at most 1.1e-4 relative above the floor and 5.6e-6 absolute below it (LogC4 through
    // ACES 2.0, whose own stage budget is 4e-4).
    case .displayP3EDR: e.relative < 4e-4 && e.absolute < 2e-5
    }
}

// MARK: - Pipelines under test

private enum Preset: CaseIterable { case aces, wideGamut }

private enum Input: CaseIterable { case sLog3, logC4, iccSRGB }

/// The preset from `input`. The wide-gamut preset works in DaVinci Wide Gamut Intermediate, as Resolve does.
private func pipeline(
    _ preset: Preset, _ input: Input, _ display: ColorPipeline.PresetDisplay, looks: ColorPipeline.Looks = .init()
) throws -> ColorPipeline {
    let working = preset == .aces ? ColorPipeline.acesCG : try Spaces.davinciWideGamut(intermediate: true)
    let source: ColorPipeline.Source
    switch input {
    case .sLog3: source = .scene(try Spaces.sLog3())
    case .logC4: source = .scene(try Spaces.logC4())
    case .iccSRGB:
        // The bridge ends in linear working-space RGB, the working space's linear form.
        let linear = preset == .aces ? ColorPipeline.acesCG : try Spaces.davinciWideGamut(intermediate: false)
        let bridge = try SceneBridge(from: Spaces.srgbProfile(), to: linear)
        source = .plan(try #require(bridge.inspectPlan().plan), output: linear)
    }
    switch preset {
    case .aces: return try ColorPipeline.aces(source: source, display: display, looks: looks)
    case .wideGamut: return try ColorPipeline.wideGamut(source: source, display: display, workingSpace: working, looks: looks)
    }
}

private func inputs(_ input: Input) -> [SIMD4<Double>] { input == .iccSRGB ? srgbCodes() : logCodes() }

// MARK: - CPU against Metal


// MARK: - Video source through the fused kernel

private func fourCC(_ code: String) -> UInt32 { code.utf8.reduce(0) { $0 << 8 | UInt32($1) } }

private struct Frame {
    let descriptor: VideoSourceDescriptor
    let planes: [VideoSourcePlane]
    let textures: [any MTLTexture]
}

private func texture<T>(
    _ values: [T], format: MTLPixelFormat, width: Int, height: Int, texelBytes: Int, device: any MTLDevice
) throws -> any MTLTexture {
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: format, width: width, height: height, mipmapped: false)
    d.storageMode = .shared
    d.usage = .shaderRead
    let texture = try #require(device.makeTexture(descriptor: d))
    values.withUnsafeBytes {
        texture.replace(region: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0,
                        withBytes: $0.baseAddress!, bytesPerRow: width * texelBytes)
    }
    return texture
}

/// A 10-bit MSB-packed 4:2:2 bi-planar frame (`x422` / `xf22`) with the given codes.
private func frame(
    width: Int, height: Int, signal: VideoSignalDescription, device: any MTLDevice,
    codes: (_ plane: Int, _ index: Int) -> UInt16
) throws -> Frame {
    let descriptor = try VideoSourceDescriptor(
        pixelFormat: fourCC(signal.range == .narrow ? "x422" : "xf22"), width: width, height: height,
        layout: .biPlanarYCbCr, chroma: .yuv422, packing: .msbPacked(bits: 10), signal: signal, hasAlpha: false)
    let sizes = descriptor.planes
    let y = (0..<width * height).map { codes(0, $0) << 6 }
    let c = (0..<sizes[1].width * sizes[1].height * 2).map { codes(1, $0) << 6 }
    return Frame(
        descriptor: descriptor,
        planes: [try VideoSourcePlane(width: width, height: height, components: 1, uInt16: y),
                 try VideoSourcePlane(width: sizes[1].width, height: sizes[1].height, components: 2, uInt16: c)],
        textures: [try texture(y, format: .r16Unorm, width: width, height: height, texelBytes: 2, device: device),
                   try texture(c, format: .rg16Unorm, width: sizes[1].width, height: sizes[1].height,
                               texelBytes: 4, device: device)])
}

private func runFused(_ kernel: FusedVideoKernel, frame: Frame, device: any MTLDevice) throws -> [SIMD3<Double>] {
    let library = try device.makeLibrary(source: kernel.source, options: VideoUniforms.compileOptions())
    let pipeline = try device.makeComputePipelineState(
        function: try #require(library.makeFunction(name: FusedVideoKernel.functionName)))
    let (width, height) = (frame.descriptor.width, frame.descriptor.height)
    let d = MTLTextureDescriptor.texture2DDescriptor(pixelFormat: .rgba32Float, width: width, height: height, mipmapped: false)
    d.storageMode = .shared
    d.usage = .shaderWrite
    let output = try #require(device.makeTexture(descriptor: d))
    let tables = try MetalTables(kernel.program, device: device)
    var uniforms = kernel.uniforms
    let queue = try #require(device.makeCommandQueue())
    let command = try #require(queue.makeCommandBuffer())
    let encoder = try #require(command.makeComputeCommandEncoder())
    encoder.setComputePipelineState(pipeline)
    encoder.setTexture(frame.textures[0], index: 0)
    encoder.setTexture(frame.textures[1], index: 1)
    tables.bind(to: encoder)
    encoder.setTexture(output, index: 3)
    withUnsafeBytes(of: &uniforms) { encoder.setBytes($0.baseAddress!, length: $0.count, index: 1) }
    encoder.dispatchThreads(.init(width: width, height: height, depth: 1), threadsPerThreadgroup: .init(width: 8, height: 8, depth: 1))
    encoder.endEncoding()
    command.commit()
    command.waitUntilCompleted()
    #expect(command.status == .completed)
    var texels = [SIMD4<Float>](repeating: .zero, count: width * height)
    texels.withUnsafeMutableBytes {
        output.getBytes($0.baseAddress!, bytesPerRow: width * 16, from: MTLRegionMake2D(0, 0, width, height), mipmapLevel: 0)
    }
    return texels.map { SIMD3<Double>(Double($0.x), Double($0.y), Double($0.z)) }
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

private func cdl() throws -> CDLParameters {
    try CDLParameters(slope: [1.08, 0.97, 0.92], offset: [-0.012, 0.004, 0.02], power: [0.95, 1.0, 1.06],
                      saturation: 1.1, style: .unclamped)
}

/// A smooth 9³ look cube over [0, 1] in its encoding's code values.
private func cube(gain: Float = 0.9) throws -> FloatLookupTable {
    var samples = [SIMD3<Float>]()
    for b in 0..<9 { for g in 0..<9 { for r in 0..<9 {
        let v = SIMD3<Float>(Float(r), Float(g), Float(b)) / 8
        samples.append(v * gain + (1 - gain) * SIMD3(repeating: (v.x + v.y + v.z) / 3) + 0.01 * v * v)
    } } }
    return try FloatLookupTable(cube: FloatLookupTable.Cube(gridSize: 9, samples: samples))
}



// MARK: - Kernel source and fallbacks


// MARK: - Validation


// MARK: - Frozen fixtures

private func fixtureClose(_ actual: SIMD3<Double>, _ expected: SIMD3<Double>) -> Bool {
    (0..<3).allSatisfy { abs(actual[$0] - expected[$0]) <= 1e-12 * max(1, abs(expected[$0])) }
}

/// S-Log3 S-Gamut3.Cine code values: black (95 / 1023), 18% gray (420 / 1023), 90% white, a saturated red, a
/// saturated cyan, and a bright warm highlight.
private let fixtureInputs: [SIMD3<Double>] = [
    SIMD3(repeating: 95.0 / 1023), SIMD3(repeating: 420.0 / 1023), SIMD3(repeating: 0.5954), [0.62, 0.30, 0.28],
    [0.30, 0.52, 0.58], [0.80, 0.72, 0.60],
]

/// Frozen `.v1` outputs of each preset × output for `fixtureInputs` from S-Log3 S-Gamut3.Cine, CPU `Double`:
/// display codes for Rec.709 BT.1886 and Rec.2100 PQ, extended-linear Display P3 (SDR white 1.0) for EDR.
private let outputFixtures: [(Preset, ColorPipeline.PresetDisplay, [SIMD3<Double>])] = [
    (.aces, .rec709BT1886, [
        [0.0, 0.0, 0.0],
        [0.38311758979359206, 0.38311760095182545, 0.3831176182211178],
        [0.720957485142025, 0.7209574938822364, 0.7209575074092197],
        [0.9760691175875428, 0.13575977917017443, 0.2516681959721169],
        [0.059236676846971495, 0.575033156033624, 0.7000553533129579],
        [0.999999990686774, 0.8814920600944511, 0.7661441473375404],
    ]),
    (.aces, .displayP3EDR, [
        [0.0, 0.0, 0.0],
        [0.0714854711018381, 0.07148547888277294, 0.07148548675764757],
        [0.5219035843236199, 0.5219036305435467, 0.5219036689174693],
        [0.7570956681085813, 0.00811104642989062, 0.03010273445091211],
        [1.0959787383191255e-09, 0.2176219519143643, 0.38629765609152183],
        [2.7291813865055894, 1.5641721252380532, 0.7344473790752599],
    ]),
    (.aces, .rec2100PQ1000, [
        [7.309559025783966e-07, 7.309559025783966e-07, 7.309559025783966e-07],
        [0.3298370641311604, 0.3298370673078459, 0.32983707618014513],
        [0.5138869986136225, 0.513887001152134, 0.5138870082420438],
        [0.5234616137850518, 0.28845022264044434, 0.25913958492687544],
        [0.31759933962049214, 0.42512993261659476, 0.48324507897542385],
        [0.6739191441680646, 0.6307862344873616, 0.5503720865384975],
    ]),
    (.wideGamut, .rec709BT1886, [
        [0.0, 0.0, 0.0],
        [0.40900771637001365, 0.4090077302521736, 0.4090077305327996],
        [0.8714641378923309, 0.8714641530029091, 0.8714641457371115],
        [1.1784009351383948, 0.16396873209943238, 0.3879662080463093],
        [0.2483884292121255, 0.715876312209016, 0.8967230566874678],
        [1.008572063670393, 0.9954158244610236, 0.9033735758363588],
    ]),
    (.wideGamut, .displayP3EDR, [
        [0.0, 0.0, 0.0],
        [0.12774002108570762, 0.127740033112841, 0.12774003718485893],
        [0.9932141803716408, 0.9932142738841567, 0.993214305544069],
        [1.6064636664596916, 0.016491933372801897, 0.03022351332964574],
        [0.04740230125169928, 0.39123979632281464, 0.8866961284042403],
        [4.449751025361483, 2.863978176637791, 1.1074763366942506],
    ]),
    (.wideGamut, .rec2100PQ1000, [
        [7.309559025783966e-07, 7.309559025783966e-07, 7.309559025783966e-07],
        [0.3797964277666629, 0.37979643049252404, 0.37979643317996026],
        [0.5799773145850021, 0.5799773177840442, 0.5799773209379883],
        [0.5994431405376337, 7.309559025783966e-07, 7.309559025783966e-07],
        [9.833705139730732e-07, 0.48012965792852697, 0.567278229119678],
        [0.7284628650281709, 0.6947708669832731, 0.592303343494911],
    ]),
]

// MARK: - Tests

@Suite struct ColorPipelineTests {
    /// Both presets from S-Log3, LogC4 and ICC sRGB to each output, on the device against the CPU `Double`
    /// reference of the same plan.
    @Test func cpuMatchesMetal() throws {
        for preset in Preset.allCases {
            for input in Input.allCases {
                for display in ColorPipeline.PresetDisplay.allCases {
                    let p = try pipeline(preset, input, display)
                    let samples = inputs(input)
                    let e = try compare(try onDevice(p.plan, samples), try onCPU(p.plan, samples), display)
                    print("ColorPipeline", preset, input, display, p.plan.stages.count, "stages:", e)
                    // Measured maxima over all inputs, printed above: see `withinBudget` for the limits.
                    #expect(withinBudget(e, display), "\(preset) \(input) \(display): \(e)")
                }
            }
        }
    }

    /// A CICP-described S-Log3 frame (10-bit 4:2:2 Y′CbCr, BT.709 matrix, narrow and full range) through both
    /// presets in `FusedVideoKernel`, against the CPU fetch and the `Double` plan.
    @Test func videoSourceThroughFusedKernel() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        var random = Random(state: 0xF00D)
        for range in [VideoSignalRange.narrow, .full] {
            let signal = VideoSignalDescription(
                primaries: .unspecified, transfer: .unspecified, matrix: .bt709, range: range, chromaLocation: .left)
            let video = try frame(width: 33, height: 17, signal: signal, device: device) { plane, _ in
                // Legal codes for the range, including the S-Log3 black and super-white codes.
                let low = range == .narrow ? (plane == 0 ? 64 : 64) : 0
                let high = range == .narrow ? (plane == 0 ? 940 : 960) : 1023
                return UInt16(Double(low) + random.next() * Double(high - low))
            }
            let fetch = try VideoSourceFetch(descriptor: video.descriptor, planes: video.planes)
            let rgb = try fetch.fetchRGB()
            for preset in Preset.allCases {
                for display in ColorPipeline.PresetDisplay.allCases {
                    let source = ColorPipeline.Source.video(video.descriptor, encoding: try Spaces.sLog3())
                    let p = switch preset {
                    case .aces: try ColorPipeline.aces(source: source, display: display)
                    case .wideGamut: try ColorPipeline.wideGamut(
                        source: source, display: display, workingSpace: try Spaces.davinciWideGamut(intermediate: true))
                    }
                    let kernel = try FusedVideoKernel(descriptor: try #require(p.videoSource), plan: p.plan, alpha: .straight)
                    let gpu = try runFused(kernel, frame: video, device: device)
                    let cpu = try rgb.map { v in
                        let out = try AlphaPolicy.straight.referenceEvaluate(p.plan, v)
                        return SIMD3(out.x, out.y, out.z)
                    }
                    let e = try compare(gpu, cpu, display)
                    print("ColorPipeline fused", range, preset, display, e)
                    #expect(withinBudget(e, display), "\(range) \(preset) \(display): \(e)")
                }
            }
        }
    }

    /// A narrow-range log signal reaches the curve as code / 1023: S-Log3 code 420 (Sony's 18% gray) decodes to
    /// 0.18 and code 95 (black) to 0, whatever the range flag. `.rangeDecoded` gives the curve the range-decoded
    /// signal instead.
    @Test func logRangeMapping() throws {
        let device = try #require(MTLCreateSystemDefaultDevice())
        let sLog3 = try Spaces.sLog3()
        let linear = try Spaces.scene((0.76600, 0.27500), (0.22500, 0.80000), (0.08900, -0.08700), transfer: .gamma(1))
        func video(_ range: VideoSignalRange, code: UInt16) throws -> Frame {
            let signal = VideoSignalDescription(primaries: .unspecified, transfer: .unspecified, matrix: .bt709, range: range)
            return try frame(width: 2, height: 1, signal: signal, device: device) { plane, _ in plane == 0 ? code : 512 }
        }
        func pipeline(_ frame: Frame, _ mapping: ColorPipeline.LogCodeMapping) throws -> ColorPipeline {
            try ColorPipeline(source: .video(frame.descriptor, encoding: sLog3, logCodes: mapping), workingSpace: sLog3,
                              view: .bypass, display: .export(linear))
        }
        /// Scene-linear S-Gamut3.Cine light of a neutral Y′ code; the three channels agree within `spread`.
        func decoded(_ range: VideoSignalRange, _ mapping: ColorPipeline.LogCodeMapping, code: UInt16) throws -> Double {
            let f = try video(range, code: code)
            let v = try AlphaPolicy.straight.referenceEvaluate(
                try pipeline(f, mapping).plan, try VideoSourceFetch(descriptor: f.descriptor, planes: f.planes).fetchRGB(x: 0, y: 0))
            // The `Float` coefficients of the signal matrix and the S-Gamut3.Cine self-conversion leave the
            // channels up to 1e-8 apart (measured 2.2e-8 relative at most).
            #expect(abs(v.x - v.y) <= 1e-7 * abs(v.y) + 1e-9 && abs(v.z - v.y) <= 1e-7 * abs(v.y) + 1e-9)
            return v.y
        }
        // Measured: within 2.2e-8 of 0.18 and 1e-9 of 0, from the `Float` stage coefficients.
        for range in [VideoSignalRange.narrow, .full] {
            #expect(abs(try decoded(range, .codeValues, code: 420) - 0.18) < 1e-7, "\(range)")
            #expect(abs(try decoded(range, .codeValues, code: 95)) < 1e-7, "\(range)")
        }
        // `.rangeDecoded` hands the curve (420 − 64) / 876, about a third of a stop below 0.18.
        let rangeDecoded = try decoded(.narrow, .rangeDecoded, code: 420)
        #expect(abs(rangeDecoded - TransferFunction.log(.sLog3).decode((420.0 - 64) / 876)) < 1e-7)
        #expect(abs(rangeDecoded - 0.173) < 1e-3)
        // V-Log has its own transfer case but uses the same narrow-range code mapping.
        let vLog = try Spaces.scene((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), transfer: .vLog)
        let rec709 = try Spaces.scene((0.64, 0.33), (0.30, 0.60), (0.15, 0.06), transfer: .gamma(1))
        let panasonic = try video(.narrow, code: 433)
        let signal = try VideoSourceFetch(descriptor: panasonic.descriptor, planes: panasonic.planes).fetchRGB(x: 0, y: 0)
        for (mapping, input) in [(ColorPipeline.LogCodeMapping.codeValues, 433.0 / 1023),
                                 (.rangeDecoded, (433.0 - 64) / 876)] {
            let route = try ColorPipeline(source: .video(panasonic.descriptor, encoding: vLog, logCodes: mapping),
                                          workingSpace: vLog, view: .bypass, display: .export(rec709))
            let output = try AlphaPolicy.straight.referenceEvaluate(route.plan, signal)
            #expect(abs(output.y - TransferFunction.vLog.decode(input)) < 1e-7)
        }
        // Only a narrow-range log source with `.codeValues` adds the stage.
        let narrow = try video(.narrow, code: 512), full = try video(.full, code: 512)
        #expect(try pipeline(narrow, .codeValues).plan.stages.count == pipeline(full, .codeValues).plan.stages.count + 1)
        #expect(try pipeline(narrow, .rangeDecoded).plan.stages.count == pipeline(full, .codeValues).plan.stages.count)
    }

    /// The pipeline plan equals the stage sequence composed by hand from the same pieces: identical stage
    /// count, Metal source and coefficients, and bit-identical CPU output.
    @Test func planEqualsHandComposition() throws {
        let sLog3 = try Spaces.sLog3()
        let looks = ColorPipeline.Looks(
            cdl: .cdl(try cdl()), lut: .lut(try cube(), in: ColorPipeline.acesCCT),
            grade: .grade(try TransformPlan(inputs: 3, stages: [.matrix([1.02, 0, 0, 0.001], [0, 1, 0, 0], [0, 0, 0.98, 0])])))
        let aces = try ColorPipeline.aces(source: .scene(sLog3), display: .rec2100PQ1000, looks: looks)
        let acesTransform = try ACESOutputTransform.preset(.p3D65_1000nit_in_Rec2100D65_ST2084)
        let acesStages: [TransformStage] =
            try conversion(sLog3, ColorPipeline.acesCG) + [.gamutCompress(.reference)]
            + conversion(ColorPipeline.acesCG, ColorPipeline.acesCCT) + [.cdl(try cdl()), .floatLookup(try cube())]
            + looks.grade!.stages + conversion(ColorPipeline.acesCCT, ColorPipeline.aces2065_1)
            + [.aces2Output(acesTransform)] + acesTransform.encoding.encodingStages
        let acesHand = try TransformPlan(inputs: 3, stages: acesStages)

        let logC4 = try Spaces.logC4()
        let dwgi = try Spaces.davinciWideGamut(intermediate: true)
        let filmic = try PrismFilmic.hdr(peak: 1000)
        let wide = try ColorPipeline.wideGamut(
            source: .scene(logC4), display: .displayP3EDR, workingSpace: dwgi, looks: .init(cdl: .cdl(try cdl())))
        let wideHand = try TransformPlan(inputs: 3, stages:
            try conversion(logC4, dwgi) + [.cdl(try cdl())] + conversion(dwgi, ColorPipeline.linearRec2020)
            + [.filmicView(filmic)] + conversion(try Spaces.linearRec2020Display(), try Spaces.linearP3Display(white: 203))
            + [.gamutCompress(try displayP3CompressionFixture())])

        let samples = logCodes()
        for (p, hand) in [(aces.plan, acesHand), (wide.plan, wideHand)] {
            #expect(try sameProgram(p, hand))
            let a = try onCPU(p, samples), b = try onCPU(hand, samples)
            #expect(a == b)
        }
    }

    /// Neutral input stays neutral through both presets to every output, on the CPU: equal code values from
    /// either camera and equal sRGB codes through the ICC bridge.
    @Test func neutralRampsStayNeutral() throws {
        for preset in Preset.allCases {
            for input in Input.allCases {
                for display in ColorPipeline.PresetDisplay.allCases {
                    let p = try pipeline(preset, input, display)
                    let ramp = (0...256).map { SIMD4(SIMD3(repeating: Double($0) / 256), 0) }
                    var worst = 0.0
                    for out in try onCPU(p.plan, ramp) {
                        let scale = max(out.max(), display == .displayP3EDR ? 0.01 : 1.0 / 4095)
                        worst = max(worst, (out.max() - out.min()) / scale)
                    }
                    // Channel spread relative to the largest channel (at least one 12-bit code or 0.01 of SDR white):
                    // measured at most 2.4e-7 (EDR), from the `Float` coefficients of the conversion matrices.
                    print("ColorPipeline neutral spread", preset, input, display, worst)
                    #expect(worst < 1e-6, "\(preset) \(input) \(display): \(worst)")
                }
            }
        }
    }

    /// Which changes keep the fused kernel's source (and so its `PipelineCache` entry), and that pipelines with
    /// rendering, LUT or CDL stages have no uber-kernel fallback.
    @Test func kernelSourceIdentity() throws {
        let sLog3 = try Spaces.sLog3()
        func source(_ p: ColorPipeline) throws -> String { try MetalProgram(p.plan).source }
        func aces(_ preset: ACESOutputPreset, _ display: ColorPipeline.Display, looks: ColorPipeline.Looks = .init(),
                  rgc: Bool = true) throws -> ColorPipeline {
            try ColorPipeline(
                source: .scene(sLog3), workingSpace: ColorPipeline.acesCG, gradingSpace: ColorPipeline.acesCCT,
                gamutCompression: rgc ? .reference : nil, looks: looks, view: .aces(preset), display: display)
        }
        // ACES presets that share a display encoding emit the same source: preset values travel in `curves`.
        let pq = try source(aces(.p3D65_1000nit_in_Rec2100D65_ST2084, .rec2100PQ(peak: 4000)))
        for preset in [ACESOutputPreset.p3D65_2000nit_in_Rec2100D65_ST2084, .p3D65_4000nit_in_Rec2100D65_ST2084,
                       .rec2100D65_1000nit_in_Rec2100D65_ST2084, .rec2100D65_500nit_in_Rec2100D65_ST2084] {
            #expect(try source(aces(preset, .rec2100PQ(peak: 4000))) == pq, "\(preset)")
        }
        let edr = try source(aces(.p3D65_1000nit_in_Rec2100D65_ST2084, .extendedLinearDisplayP3(sdrWhite: 203)))
        #expect(try source(aces(.rec2100D65_4000nit_in_Rec2100D65_ST2084, .extendedLinearDisplayP3(sdrWhite: 203))) == edr)
        let sdr = try source(aces(.rec709D65_100nit_in_Rec709D65_BT1886, .rec709BT1886()))
        #expect(try source(aces(.rec709D60_100nit_in_Rec709D65_BT1886, .rec709BT1886())) == sdr)
        // A LUT with new samples on the same grid and domain keeps the source; its samples are host data.
        let lut1 = try aces(.rec709D65_100nit_in_Rec709D65_BT1886, .rec709BT1886(),
                            looks: .init(lut: .lut(try cube(gain: 0.9), in: ColorPipeline.acesCCT)))
        let lut2 = try aces(.rec709D65_100nit_in_Rec709D65_BT1886, .rec709BT1886(),
                            looks: .init(lut: .lut(try cube(gain: 0.8), in: ColorPipeline.acesCCT)))
        #expect(try source(lut1) == source(lut2))
        // The display encoding, SDR white, presence of RGC and source encoding can change the source.
        #expect(try source(aces(.rec709D65_100nit_in_Rec709D65_BT1886, .rec709BT1886())) != pq)
        #expect(try source(aces(.p3D65_1000nit_in_Rec2100D65_ST2084, .extendedLinearDisplayP3(sdrWhite: 100))) != edr)
        #expect(try source(aces(.rec709D65_100nit_in_Rec709D65_BT1886, .rec709BT1886(), rgc: false)) != sdr)
        let logC4 = try ColorPipeline.aces(source: .scene(try Spaces.logC4()), display: .rec709BT1886)
        #expect(try source(logC4) != sdr)
        // The presets, and a pipeline of transfers and matrices alone (a camera log file to an ACES2065-1
        // export), fit the uber kernel.
        for preset in Preset.allCases {
            for display in ColorPipeline.PresetDisplay.allCases {
                #expect(UberKernel.supports(try pipeline(preset, .sLog3, display).plan))
            }
        }
        let export = try ColorPipeline(
            source: .scene(sLog3), workingSpace: ColorPipeline.acesCG, view: .bypass, display: .export(ColorPipeline.aces2065_1))
        #expect(UberKernel.supports(export.plan))
    }

    @Test func parameterEditsReusePipeline() async throws {
        let sLog3 = try Spaces.sLog3()
        let correction = try cdl()
        let filmic = try PrismFilmic.hdr(peak: 1000)
        let display: ColorPipeline.Display = .rec2100PQ(peak: 4000)
        func sceneProgram(cdl: CDLParameters = correction, rgc: GamutCompression = .reference,
                          look: PrismFilmic = filmic) throws -> MetalProgram {
            let pipeline = try ColorPipeline(
                source: .scene(sLog3), workingSpace: ColorPipeline.acesCG, gamutCompression: rgc,
                looks: .init(cdl: .cdl(cdl)), view: .prismFilmic(look), display: display)
            return try MetalProgram(pipeline.plan)
        }
        let pqSignal = try RGBEncoding(
            red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046),
            tone: GrayEncoding(transfer: .pq, reference: .display, referenceWhite: .candelasPerSquareMetre(10000)))
        func displayProgram(_ toneMap: BT2390ToneMap) throws -> MetalProgram {
            let pipeline = try ColorPipeline(
                source: .scene(pqSignal), workingSpace: try Spaces.linearRec2020Display(),
                view: .bt2390(toneMap), display: display)
            #expect(UberKernel.supports(pipeline.plan))
            return try MetalProgram(pipeline.plan)
        }

        let device = try #require(MTLCreateSystemDefaultDevice())
        let cache = try PipelineCache(device: device)
        func expectReuse(_ first: MetalProgram, _ second: MetalProgram) async throws {
            #expect(first.source == second.source)
            #expect(first.coefficients != second.coefficients)
            let a = try await cache.pipeline(PipelineRequest(first, device: device))
            let b = try await cache.pipeline(PipelineRequest(second, device: device))
            #expect(a === b)
        }
        let base = try sceneProgram()
        try await expectReuse(base, sceneProgram(cdl: CDLParameters(style: .unclamped)))
        try await expectReuse(base, sceneProgram(rgc: GamutCompression(
            thresholds: [0.6, 0.7, 0.8], limits: [1.2, 1.3, 1.4], power: 1.1)))
        try await expectReuse(base, sceneProgram(look: PrismFilmic.hdr(peak: 2000)))
        try await expectReuse(
            displayProgram(BT2390ToneMap(sourcePeak: 1000, targetPeak: 100)),
            displayProgram(BT2390ToneMap(sourceBlack: 0.005, sourcePeak: 2000, targetBlack: 0.1, targetPeak: 1000)))
    }

    @Test func validation() throws {
        let sLog3 = try Spaces.sLog3()
        let pqSignal = try RGBEncoding(
            red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046),
            tone: GrayEncoding(transfer: .pq, reference: .display, referenceWhite: .candelasPerSquareMetre(10000)))
        let displayLinear2020 = try Spaces.linearRec2020Display()
        let correction = try cdl()
        let filmic2000 = try PrismFilmic.hdr(peak: 2000)
        /// The `ColorPipelineError` a build throws, or nil when it succeeds. Other errors fail the test.
        func error(_ build: () throws -> ColorPipeline) -> ColorPipelineError? {
            do {
                _ = try build()
                return nil
            } catch let error as ColorPipelineError {
                return error
            } catch {
                Issue.record("Untyped error \(error)")
                return nil
            }
        }
        // Scene light to a display without a view, and HDR to SDR without one.
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG, view: .bypass,
                                          display: .rec709BT1886()) } == .missingViewTransform)
        #expect(error { try ColorPipeline(source: .scene(pqSignal), workingSpace: displayLinear2020, view: .bypass,
                                          display: .rec709BT1886()) } == .missingViewTransform)
        #expect(error { try ColorPipeline(source: .scene(pqSignal), workingSpace: displayLinear2020, view: .bypass,
                                          display: .rec2100PQ(peak: 1000)) } == nil)
        // Display-referred HDR to SDR through BT.2390.
        let eetf = try BT2390ToneMap(sourcePeak: 1000, targetPeak: 100)
        #expect(error { try ColorPipeline(source: .scene(pqSignal), workingSpace: displayLinear2020, view: .bt2390(eetf),
                                          display: .rec709BT1886()) } == nil)
        // Incompatible slot encodings.
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG,
                                          looks: .init(cdl: .cdl(correction, in: displayLinear2020)),
                                          view: .aces(.rec709D65_100nit_in_Rec709D65_BT1886), display: .rec709BT1886()) }
                == .incompatibleEncodings(.cdl))
        #expect(error { try ColorPipeline(source: .scene(pqSignal), workingSpace: displayLinear2020,
                                          gamutCompression: .reference, view: .bt2390(eetf), display: .rec709BT1886()) }
                == .incompatibleEncodings(.gamutCompression))
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG, view: .bt2390(eetf),
                                          display: .rec709BT1886()) } == .incompatibleEncodings(.view))
        #expect(error { try ColorPipeline(source: .scene(pqSignal), workingSpace: displayLinear2020,
                                          view: .prismFilmic(.sdr()), display: .rec709BT1886()) } == .incompatibleEncodings(.view))
        #expect(error { try ColorPipeline(source: .scene(pqSignal), workingSpace: ColorPipeline.acesCG,
                                          view: .prismFilmic(.sdr()), display: .rec709BT1886()) } == .incompatibleEncodings(.source))
        // The ACES view's encoding must be the display's; view peaks must fit the display.
        let rec709 = try ACESOutputTransform.preset(.rec709D65_100nit_in_Rec709D65_BT1886)
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG,
                                          view: .aces(rec709), display: .rec2100PQ(peak: 1000)) }
                == .acesEncodingMismatch(rec709.encoding))
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG,
                                          view: .aces(rec709), display: .rec709BT1886(white: 120)) }
                == .acesEncodingMismatch(rec709.encoding))
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG,
                                          view: .aces(rec709.reversed()), display: .rec709BT1886()) }
                != nil)
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG,
                                          view: .aces(.p3D65_2000nit_in_Rec2100D65_ST2084), display: .rec2100PQ(peak: 1000)) }
                == .viewPeakExceedsDisplay(viewPeak: 2000, displayPeak: 1000))
        let hdrFilmic = try PrismFilmic.hdr(peak: 1000)
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.linearRec2020,
                                          view: .prismFilmic(hdrFilmic), display: .rec709BT1886()) }
                == .viewPeakExceedsDisplay(viewPeak: 1000, displayPeak: 100))
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.linearRec2020,
                                          view: .prismFilmic(filmic2000), display: .rec2100HLG) }
                == .viewPeakExceedsDisplay(viewPeak: 2000, displayPeak: 1000))
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.linearRec2020,
                                          view: .prismFilmic(hdrFilmic), display: .extendedLinearDisplayP3(sdrWhite: 0)) }
                == .invalidDisplay("The EDR SDR white must be finite and positive."))
        // Slot widths and plan length.
        let gray = try TransformPlan(inputs: 3, stages: [.channels([0])])
        #expect(error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG,
                                          looks: .init(grade: .grade(gray)), view: .aces(.rec709D65_100nit_in_Rec709D65_BT1886),
                                          display: .rec709BT1886()) } == .slotWidth(.grade, inputs: 3, outputs: 1))
        #expect(error { try ColorPipeline(source: .plan(gray, output: ColorPipeline.acesCG), workingSpace: ColorPipeline.acesCG,
                                          view: .bypass, display: .export(ColorPipeline.aces2065_1)) }
                == .slotWidth(.source, inputs: 3, outputs: 1))
        let long = try TransformPlan(inputs: 3, stages: Array(repeating: .matrix([1, 0, 0, 0.001], [0, 1, 0, 0], [0, 0, 1, 0]),
                                                              count: 1020))
        let tooLong = error { try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG,
                                                looks: .init(grade: .grade(long)), view: .bypass,
                                                display: .export(ColorPipeline.acesCCT)) }
        guard case .planTooLong(let count, 1024) = tooLong else {
            Issue.record("Expected planTooLong, got \(String(describing: tooLong))")
            return
        }
        #expect(count > 1024)
        // A video source whose CICP transfer contradicts its declared encoding.
        let device = try #require(MTLCreateSystemDefaultDevice())
        let pqVideo = try frame(width: 2, height: 2, signal: VideoSignalDescription(
            primaries: .bt2020, transfer: .pq, matrix: .bt2020NonConstant), device: device) { _, _ in 512 }
        guard case .videoSource = error({ try ColorPipeline(
            source: .video(pqVideo.descriptor, encoding: sLog3), workingSpace: ColorPipeline.acesCG,
            view: .aces(.rec709D65_100nit_in_Rec709D65_BT1886), display: .rec709BT1886()) }) else {
            Issue.record("Expected a video source error")
            return
        }
    }

    /// The display options the presets do not use, on the device against the CPU `Double` reference: Display P3
    /// SDR (the ACES preset's sRGB-piecewise curve and IEC 61966-2-1 for Prism Filmic), Rec.2100 HLG,
    /// extended-linear Rec.2020, the BT.2390 view from a PQ source, and caller display stages.
    @Test func otherDisplaysMatchMetal() throws {
        let sLog3 = try Spaces.sLog3()
        let pqSignal = try RGBEncoding(
            red: .init(0.708, 0.292), green: .init(0.170, 0.797), blue: .init(0.131, 0.046),
            tone: GrayEncoding(transfer: .pq, reference: .display, referenceWhite: .candelasPerSquareMetre(10000)))
        let clamp = (0..<3).map { TransformStage.clampUnit(channel: $0) }
        func aces(_ preset: ACESOutputPreset, _ display: ColorPipeline.Display) throws -> ColorPipeline {
            try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.acesCG, gamutCompression: .reference,
                              view: .aces(preset), display: display)
        }
        func filmic(_ f: PrismFilmic, _ display: ColorPipeline.Display, stages: [TransformStage] = []) throws -> ColorPipeline {
            try ColorPipeline(source: .scene(sLog3), workingSpace: ColorPipeline.linearRec2020, view: .prismFilmic(f),
                              display: display, displayStages: stages)
        }
        let hdr = try PrismFilmic.hdr(peak: 1000)
        let cases: [(String, ColorPipeline, linear: Double?)] = [
            ("ACES P3 SDR", try aces(.p3D65_100nit_in_P3D65_sRGBPiecewise, .displayP3()), nil),
            ("Filmic P3 SDR", try filmic(.sdr(), .displayP3()), nil),
            ("ACES HLG", try aces(.p3D65_1000nit_in_Rec2100D65_HLG, .rec2100HLG), nil),
            ("Filmic HLG", try filmic(hdr, .rec2100HLG), nil),
            ("Filmic Rec.2020 EDR", try filmic(hdr, .extendedLinearRec2020(sdrWhite: 203)), 0.01 * 1000 / 203),
            ("Filmic 709 + caller clamp", try filmic(.sdr(), .rec709BT1886(), stages: clamp), nil),
            ("PQ → BT.2390 → 709", try ColorPipeline(
                source: .scene(pqSignal), workingSpace: try Spaces.linearRec2020Display(),
                view: .bt2390(try BT2390ToneMap(sourcePeak: 1000, targetPeak: 100)), display: .rec709BT1886()), nil),
        ]
        let samples = logCodes()
        for (name, p, floor) in cases {
            let gpu = try onDevice(p.plan, samples), cpu = try onCPU(p.plan, samples)
            if let floor {
                var relative = 0.0, absolute = 0.0
                for (g, c) in zip(gpu, cpu) {
                    for i in 0..<3 {
                        let e = abs(g[i] - c[i])
                        if abs(c[i]) >= floor { relative = max(relative, e / abs(c[i])) } else { absolute = max(absolute, e) }
                    }
                }
                print("ColorPipeline", name, "relative", relative, "absolute", absolute)
                // Measured 4.3e-5 relative and 1.6e-6 absolute (Prism Filmic's own budget is 3.1e-4).
                #expect(relative < 4e-4 && absolute < 2e-5, "\(name)")
            } else {
                let codes = zip(gpu, cpu).flatMap { g, c -> [Double] in (0..<3).map { (i: Int) -> Double in abs(g[i] - c[i]) * 4095 } }
                print("ColorPipeline", name, "codes max", codes.max()!, "p99", percentile99(codes))
                if name.hasPrefix("PQ") {
                    // The `Float` PQ decode (2e-4 relative near white, docs/video.md "GPU runtime") meets the
                    // BT.1886 inverse EOTF's steep slope near black: measured 0.21 of a 12-bit code at most, p99
                    // 0.088. ΔE00: measured 0.0041 at most and p99 0.0016.
                    let e = try compare(gpu, cpu, .rec709BT1886)
                    print("ColorPipeline", name, e)
                    #expect(codes.max()! < 1 && percentile99(codes) < 0.15 && e.deltaEMax < 6e-3 && e.deltaEP99 < 2e-3,
                            "\(name): \(e)")
                } else {
                    // 12-bit codes: measured at most 0.067 (Prism Filmic HLG), p99 at most 0.0097.
                    #expect(codes.max()! < 0.5 && percentile99(codes) < 0.05, "\(name)")
                }
            }
        }
        // Caller display stages run last: the clamp holds every Prism Filmic BT.1886 code in [0, 1].
        let clamped = try onCPU(cases[5].1.plan, samples)
        #expect(clamped.allSatisfy { $0.min() >= 0 && $0.max() <= 1 })
    }

    /// The CPU `Double` plan reproduces the frozen `.v1` fixtures; budget 1e-12 relative above 1, absolute below.
    @Test func frozenFixtures() throws {
        for (preset, display, expected) in outputFixtures {
            let p = try pipeline(preset, .sLog3, display)
            let out = try onCPU(p.plan, fixtureInputs.map { SIMD4($0, 0) })
            for (actual, value) in zip(out, expected) {
                #expect(fixtureClose(actual, value), "\(preset) \(display): \(actual)")
            }
        }
    }
}
