import Foundation
import Metal
import PrismColorCore
import PrismColorMetal
import Testing
import simd

// MARK: - Helpers

extension SIMD3 where Scalar == Double {
    fileprivate func allSatisfy(_ predicate: (Double) -> Bool) -> Bool { predicate(x) && predicate(y) && predicate(z) }
}

/// Runs a one-stage plan through the fused `samples` pipeline with the video compile options.
private func onDevice(_ stage: TransformStage, _ inputs: [SIMD3<Double>]) throws -> [SIMD3<Double>] {
    let device = try #require(MTLCreateSystemDefaultDevice())
    let queue = try #require(device.makeCommandQueue())
    let plan = try TransformPlan(inputs: 3, stages: [stage])
    let resources = try MetalResources(MetalProgram(plan), device: device, options: VideoUniforms.compileOptions())
    let input = inputs.map { SIMD4<Float>(SIMD3<Float>($0), 0) }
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

/// The CPU `Double` reference of a one-stage plan.
private func onCPU(_ stage: TransformStage, _ rgb: SIMD3<Double>) throws -> SIMD3<Double> {
    let v = try TransformPlan(inputs: 3, stages: [stage]).referenceEvaluate(SIMD4(rgb, 0))
    return SIMD3(v.x, v.y, v.z)
}

/// A linear D65 encoding for fixed, valid test primaries.
private func linearEncoding(_ r: Chromaticity, _ g: Chromaticity, _ b: Chromaticity) -> RGBEncoding {
    try! RGBEncoding(red: r, green: g, blue: b, tone: GrayEncoding(transfer: .gamma(1)))
}
// ITU-R BT.2100-3 Table 2 and ITU-R BT.709-6 Table 1 item 1.3 primaries, D65 white.
private let bt2020 = linearEncoding(Chromaticity(0.708, 0.292), Chromaticity(0.170, 0.797), Chromaticity(0.131, 0.046))
private let bt709 = linearEncoding(Chromaticity(0.64, 0.33), Chromaticity(0.30, 0.60), Chromaticity(0.15, 0.06))
private let bt2020ToD50 = bt2020.toD50
/// CIELAB of display-linear BT.2020 RGB in cd/m², relative to a white of `white` cd/m², through the
/// Bradford-adapted ICC D50 matrix.
private func lab(_ rgb: SIMD3<Double>, white: Double) -> Lab { Colorimetry.lab(bt2020ToD50 * (rgb / white)) }

/// A deterministic spread of colors: neutral, saturated and mixed, from deep shadow to far above white.
private func sampleColors(scale: Double) -> [SIMD3<Double>] {
    var state: UInt64 = 0x9E37_79B9_7F4A_7C15
    func next() -> Double {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return Double(state >> 11) / Double(1 << 53)
    }
    var colors = [SIMD3<Double>]()
    for k in 0..<400 { colors.append(SIMD3(repeating: scale * exp2(Double(k) / 20 - 14))) }
    for _ in 0..<4000 {
        let exposure = scale * exp2(next() * 26 - 14)
        colors.append(SIMD3(next(), next(), next()) * exposure)
    }
    return colors
}

/// Relative error above `floor` and absolute error below it, per channel (docs/video.md "Accuracy budgets" scene-linear and absolute units).
private func worstError(_ gpu: [SIMD3<Double>], _ cpu: [SIMD3<Double>], floor: Double) -> (relative: Double, absolute: Double) {
    var relative = 0.0, absolute = 0.0
    for (g, c) in zip(gpu, cpu) {
        for i in 0..<3 {
            let error = abs(g[i] - c[i])
            if abs(c[i]) >= floor { relative = max(relative, error / abs(c[i])) } else { absolute = max(absolute, error) }
        }
    }
    return (relative, absolute)
}

private func percentile99(_ values: [Double]) -> Double {
    let sorted = values.sorted()
    return sorted[min(sorted.count - 1, Int((Double(sorted.count) * 0.99).rounded(.up)) - 1)]
}

private func close(_ a: Double, _ b: Double, relative: Double = 1e-12, absolute: Double = 1e-12) -> Bool {
    abs(a - b) <= max(absolute, relative * abs(b))
}

private func close(_ a: SIMD3<Double>, _ b: SIMD3<Double>, relative: Double = 1e-12, absolute: Double = 1e-12) -> Bool {
    (0..<3).allSatisfy { close(a[$0], b[$0], relative: relative, absolute: absolute) }
}

// MARK: - BT.2390 EETF

/// Mastering display black LB and peak LW to target black Lmin and peak Lmax, in cd/m².
private let eetfCases: [(Double, Double, Double, Double)] = [
    (0, 10000, 0, 100), (0, 1000, 0, 100), (0, 4000, 0, 1000), (0.005, 1000, 0.1, 100), (0, 1000, 0.05, 600),
]

/// BT.2408-9 Annex 5 anchors: the 1:1 region below the knee start, the source peak at the spline's end point
/// maxLum (plus the Step 3 lift), the source black at the target black, and the clamp outside [LB, LW].
@Test func eetfAnchors() throws {
    let pq = TransferFunction.pq
    for (lb, lw, lmin, lmax) in eetfCases {
        let eetf = try BT2390ToneMap(sourceBlack: lb, sourcePeak: lw, targetBlack: lmin, targetPeak: lmax)
        let range = pq.encode(lw) - pq.encode(lb)
        let minLum = (pq.encode(lmin) - pq.encode(lb)) / range
        let maxLum = (pq.encode(lmax) - pq.encode(lb)) / range
        let kneeStart = 1.5 * maxLum - 0.5
        func luminance(normalized e: Double) -> Double { pq.decode(e * range + pq.encode(lb)) }
        // Source black and anything darker map to the target black.
        #expect(close(eetf.luminance(lb), lmin, relative: 1e-12), "\(lb)…\(lw) → \(lmin)…\(lmax)")
        #expect(close(eetf.luminance(0), lmin, relative: 1e-12))
        // The source peak maps to E3 = maxLum + b(1 − maxLum)⁴, which is the target peak when b = 0.
        let peak = luminance(normalized: maxLum + minLum * pow(1 - maxLum, 4))
        #expect(close(eetf.luminance(lw), peak, relative: 1e-12))
        #expect(close(eetf.luminance(lw * 1.5), eetf.luminance(lw), relative: 0))
        if minLum == 0 { #expect(close(eetf.luminance(lw), lmax, relative: 1e-12)) }
        // Below KS the curve is 1:1 in normalized PQ, up to the tapered lift.
        for e1 in stride(from: 0.0, to: kneeStart, by: kneeStart / 64) {
            let expected = luminance(normalized: e1 + minLum * pow(1 - e1, 4))
            #expect(close(eetf.luminance(luminance(normalized: e1)), expected, relative: 1e-10, absolute: 1e-12))
        }
        if lb == 0, minLum == 0 {
            let knee = luminance(normalized: kneeStart)
            for l in stride(from: knee / 100, to: knee, by: knee / 100) {
                #expect(close(eetf.luminance(l), l, relative: 1e-10))
            }
        }
        // The spline leaves KS with slope 1 and reaches 1 with slope 0 (normalized PQ, one-sided differences).
        func e3(_ e1: Double) -> Double { (pq.encode(eetf.luminance(luminance(normalized: e1))) - pq.encode(lb)) / range }
        let h = 1e-6
        let lift = { (e: Double) in 1 - 4 * minLum * pow(1 - e, 3) }
        #expect(abs((e3(kneeStart + h) - e3(kneeStart)) / h - lift(kneeStart)) < 1e-4)
        #expect(abs((e3(1) - e3(1 - h)) / h) < 1e-4)
    }
}

/// The EETF is nondecreasing in luminance over a dense ramp and keeps maxRGB chromaticity.
@Test func eetfMonotonicAndChromaticity() throws {
    for (lb, lw, lmin, lmax) in eetfCases {
        let eetf = try BT2390ToneMap(sourceBlack: lb, sourcePeak: lw, targetBlack: lmin, targetPeak: lmax)
        var previous = -Double.infinity
        for k in 0...20000 {
            let l = lw * 1.2 * pow(Double(k) / 20000, 3)
            let mapped = eetf.luminance(l)
            #expect(mapped >= previous, "\(lw) → \(lmax) at \(l)")
            #expect(mapped >= lmin * (1 - 1e-12) && mapped <= lmax * 1.01)
            previous = mapped
        }
        for rgb in [SIMD3(900.0, 30, 2), SIMD3(5.0, 40, 400), SIMD3(0.2, 0.01, 0.05), SIMD3(3000.0, 2000, 1)] {
            let out = eetf.apply(rgb)
            #expect(close(out / out.max(), rgb / rgb.max(), relative: 1e-12))
            #expect(close(out.max(), eetf.luminance(rgb.max()), relative: 1e-12))
        }
        // Negative channels count as zero; a sample with no positive channel is the neutral target black.
        #expect(close(eetf.apply(SIMD3(100, -5, 20)), eetf.apply(SIMD3(100, 0, 20))))
        #expect(eetf.apply(SIMD3(-1, -2, 0)) == SIMD3(repeating: eetf.luminance(0)))
        #expect(eetf.apply(SIMD3(repeating: -.greatestFiniteMagnitude)).allSatisfy { $0.isFinite })
        #expect(eetf.apply(SIMD3(.greatestFiniteMagnitude, 1, 0)).allSatisfy { $0.isFinite })
    }
}

@Test func eetfValidation() throws {
    #expect(throws: ColorError.self) { try BT2390ToneMap(sourcePeak: 0, targetPeak: 100) }
    #expect(throws: ColorError.self) { try BT2390ToneMap(sourcePeak: 20000, targetPeak: 100) }
    #expect(throws: ColorError.self) { try BT2390ToneMap(sourcePeak: .nan, targetPeak: 100) }
    #expect(throws: ColorError.self) { try BT2390ToneMap(sourceBlack: 10, sourcePeak: 5, targetPeak: 100) }
    #expect(throws: ColorError.self) { try BT2390ToneMap(sourcePeak: 1000, targetBlack: 100, targetPeak: 100) }
    // KS < 0: a 10 000 cd/m² master on a 10 cd/m² display has no 1:1 region.
    #expect(throws: ColorError.self) { try BT2390ToneMap(sourcePeak: 10000, targetPeak: 10) }
    // b ≥ 0.25 would make E2 + b(1 − E2)⁴ decrease near black.
    #expect(throws: ColorError.self) { try BT2390ToneMap(sourcePeak: 1000, targetBlack: 10, targetPeak: 900) }
    // A target peak at or above the source peak has no knee: the curve is 1:1 up to the source peak.
    let flat = try BT2390ToneMap(sourcePeak: 1000, targetPeak: 4000)
    for l in [0.01, 1, 100, 999, 1000] { #expect(close(flat.luminance(l), l, relative: 1e-10)) }
    #expect(close(flat.luminance(2000), 1000, relative: 1e-12))
    let plan = try TransformPlan(inputs: 3, stages: [.bt2390ToneMap(BT2390ToneMap(sourcePeak: 1000, targetPeak: 100))])
    #expect(plan.outputs == 3)
    #expect(throws: ColorError.self) {
        try TransformPlan(inputs: 1, stages: [.bt2390ToneMap(BT2390ToneMap(sourcePeak: 1000, targetPeak: 100))])
    }
}

// MARK: - BT.2408

/// BT.2408-9 Table 1: nominal luminance (cd/m²), %PQ and %HLG for the grey card, greyscale chart maxima
/// and HDR Reference White, from scene reflectance through the scene-referred mapping and the 1 000 cd/m²
/// HLG display.
@Test func bt2408TableOne() throws {
    #expect(BT2408.graphicsWhite() == 203)
    #expect(BT2408.graphicsWhiteHLGSignal() == 0.75)
    let rows: [(reflectance: Double, luminance: Double, pq: Double, hlg: Double)] = [
        (0.18, 26, 38, 38), (0.83, 162, 56, 71), (0.90, 179, 57, 73), (1.00, 203, 58, 75),
    ]
    for row in rows {
        let scene = BT2408.hlgSceneLight(fromSDRScene: SIMD3(repeating: row.reflectance))
        let display = HLGDisplay.display(scene, peak: 1000, gamma: 1.2)
        #expect(display.x.rounded() == row.luminance, "\(row.reflectance): \(display.x) cd/m²")
        #expect((100 * TransferFunction.pq.encode(row.luminance)).rounded() == row.pq)
        #expect((100 * TransferFunction.hlg.encode(scene.x)).rounded() == row.hlg)
    }
    // §5.1.4.1: scene gain OETF_HLG⁻¹(0.75) rounds to 0.265.
    let gain = BT2408.hlgSceneLight(fromSDRScene: SIMD3(repeating: 1)).x
    #expect((gain * 1000).rounded() == 265)
    // §5.1.2: SDR white maps to 203 cd/m², 58 %PQ.
    let pqWhite = BT2408.pqDisplayLight(fromSDR: SIMD3(1, 1, 1))
    #expect(pqWhite == SIMD3(repeating: 203))
    #expect((100 * TransferFunction.pq.encode(pqWhite.x)).rounded() == 58)
    // §5.1.3.1 and §5.1.3.3: SDR display white is 0.203 of the HLG display peak and reaches 75 %HLG.
    let hlgWhite = BT2408.hlgSceneLight(fromSDRDisplay: SIMD3(1, 1, 1))
    #expect(close(HLGDisplay.display(hlgWhite, peak: 1000, gamma: 1.2).x / 1000, 0.203))
    #expect((100 * TransferFunction.hlg.encode(hlgWhite.x)).rounded() == 75)
    #expect(close(hlgWhite, SIMD3(repeating: pow(0.203, 1 / 1.2))))
}

// MARK: - Prism Filmic

@Test func filmicPresets() throws {
    let sdr = PrismFilmic.sdr()
    #expect(sdr.peak == 100 && sdr.inset == 0.3 && sdr.outset == 0.3)
    // BT.709 OETF and BT.1886 at 0.18: 11.70 cd/m² with log-log slope 1.341.
    #expect(abs(sdr.midGray - 11.69919) < 1e-5 && abs(sdr.contrast - 1.341413) < 1e-6)
    #expect(sdr.blackExposure == -12 && sdr.shoulderExposure == 1 && sdr.peakExposure == 6.5)
    let hdr = try PrismFilmic.hdr()
    #expect(hdr.peak == 1000 && hdr.contrast == 1.2)
    #expect(close(hdr.midGray, 203 * pow(0.18, 1.2)))
    #expect(close(hdr.shoulderExposure, -log2(0.18)) && close(hdr.peakExposure, hdr.shoulderExposure + 7))
    for filmic in [sdr, hdr, try PrismFilmic.hdr(peak: 400), try PrismFilmic.hdr(peak: 4000), try PrismFilmic.hdr(peak: 10000)] {
        _ = try TransformPlan(inputs: 3, stages: [.filmicView(filmic)])
    }
    #expect(throws: ColorError.self) { try PrismFilmic.hdr(peak: 300) }
    #expect(throws: ColorError.self) { try PrismFilmic.hdr(peak: .infinity) }
}

@Test func filmicValidation() throws {
    func make(
        peak: Double = 100, midGray: Double = 11.7, contrast: Double = 1.3, black: Double = -12, shoulder: Double = 1,
        top: Double = 6.5, inset: Double = 0.3, outset: Double = 0.3
    ) throws -> PrismFilmic {
        try PrismFilmic(
            peak: peak, midGray: midGray, contrast: contrast, blackExposure: black, shoulderExposure: shoulder,
            peakExposure: top, inset: inset, outset: outset)
    }
    _ = try make()
    #expect(throws: ColorError.self) { try make(peak: 0) }
    #expect(throws: ColorError.self) { try make(midGray: 100) }
    #expect(throws: ColorError.self) { try make(contrast: 0) }
    #expect(throws: ColorError.self) { try make(contrast: .nan) }
    #expect(throws: ColorError.self) { try make(black: 0) }
    #expect(throws: ColorError.self) { try make(shoulder: 7) }
    #expect(throws: ColorError.self) { try make(inset: 1) }
    #expect(throws: ColorError.self) { try make(outset: -0.1) }
    // The shoulder starts above the peak.
    #expect(throws: ColorError.self) { try make(contrast: 3, shoulder: 2, top: 3) }
    // The shoulder is too short to compress: its power would be at most 1.
    #expect(throws: ColorError.self) { try make(shoulder: 0, top: 2) }
    // Float range of the toe.
    #expect(throws: ColorError.self) { try make(contrast: 4, black: -12, top: 6.5) }
}

/// Neutral ramps: nondecreasing, neutral out, mid gray at `midGray`, black and peak reached exactly at their
/// exposures and held outside them.
@Test func filmicNeutralAxis() throws {
    for filmic in [PrismFilmic.sdr(), try PrismFilmic.hdr(), try PrismFilmic.hdr(peak: 4000)] {
        #expect(close(filmic.toneCurve(0.18), filmic.midGray, relative: 1e-12))
        #expect(close(filmic.apply(SIMD3(repeating: 0.18)), SIMD3(repeating: filmic.midGray), relative: 1e-12))
        let black = 0.18 * exp2(filmic.blackExposure)
        #expect(filmic.toneCurve(black) == 0 && filmic.toneCurve(black / 2) == 0 && filmic.toneCurve(0) == 0)
        #expect(filmic.toneCurve(black * 1.01) > 0)
        let top = 0.18 * exp2(filmic.peakExposure)
        #expect(close(filmic.toneCurve(top), filmic.peak, relative: 1e-15))
        #expect(filmic.toneCurve(top * 0.99) < filmic.peak && filmic.toneCurve(top * 0.99) > 0.999 * filmic.peak)
        #expect(filmic.toneCurve(top * 1e6) == filmic.peak)
        var previous = -1.0
        for k in 0...40000 {
            let x = 0.18 * exp2(filmic.blackExposure - 1 + Double(k) / 40000 * (filmic.peakExposure - filmic.blackExposure + 2))
            let rgb = filmic.apply(SIMD3(repeating: x))
            // The curve itself never decreases; the matrices round the neutral output by an ulp or so.
            #expect(filmic.toneCurve(x) >= filmic.toneCurve(x * (1 - 1e-12)), "\(x)")
            #expect(rgb.x >= previous * (1 - 1e-14), "\(x)")
            #expect(close(rgb.y, rgb.x, relative: 1e-12, absolute: 1e-15) && close(rgb.z, rgb.x, relative: 1e-12, absolute: 1e-15))
            previous = rgb.x
        }
        // The shoulder joins the mid-tone power law with matching value and slope.
        let shoulder = 0.18 * exp2(filmic.shoulderExposure)
        func slope(_ x: Double, _ h: Double) -> Double { (log2(filmic.toneCurve(x * exp2(h))) - log2(filmic.toneCurve(x))) / h }
        #expect(abs(slope(shoulder, 1e-6) - slope(shoulder, -1e-6)) < 1e-4)
        #expect(abs(slope(0.18, 1e-6) - filmic.contrast) < 1e-4)
    }
    // HDR: diffuse white lands on BT.2408 Graphics White; the toe's normalization adds 4e-5.
    let hdr = try PrismFilmic.hdr()
    #expect(close(hdr.toneCurve(1), 203, relative: 5e-5))
}

/// The `docs/rendering.md` definition, written out independently: inset and outset primaries moved toward D65 in
/// CIE 1931 xy, the log2 shaper, the two-piece sigmoid and the clip.
private func filmicDefinition(_ f: PrismFilmic, _ rgb: SIMD3<Double>) -> SIMD3<Double> {
    func toward(_ amount: Double) -> simd_double3x3 {
        let w = Chromaticity(0.3127, 0.3290)
        let p = [bt2020.red, bt2020.green, bt2020.blue].map {
            Chromaticity(w.x + (1 - amount) * ($0.x - w.x), w.y + (1 - amount) * ($0.y - w.y))
        }
        return bt2020.fromD50 * linearEncoding(p[0], p[1], p[2]).toD50
    }
    let inset = toward(f.inset), outset = toward(f.outset).inverse
    let (g, black, shoulder, top) = (f.contrast, f.blackExposure, f.shoulderExposure, f.peakExposure)
    func lower(_ e: Double) -> Double { f.midGray * (exp2(g * (e - black)) - 1) / (exp2(-g * black) - 1) }
    func curve(_ x: Double) -> Double {
        let e = min(max(log2(max(x, 0.18 * exp2(black)) / 0.18), black), top)
        if e <= shoulder { return lower(e) }
        let stops = log2(f.peak / lower(shoulder))
        let power = g / (1 - exp2(g * (black - shoulder))) * (top - shoulder) / stops
        return f.peak * exp2(-stops * pow((top - e) / (top - shoulder), power))
    }
    let p = inset * rgb
    let o = outset * SIMD3(curve(p.x), curve(p.y), curve(p.z))
    return simd_clamp(o, .zero, SIMD3(repeating: f.peak))
}

@Test func filmicMatchesDefinition() throws {
    for filmic in [PrismFilmic.sdr(), try PrismFilmic.hdr(), try PrismFilmic.hdr(peak: 4000)] {
        for rgb in sampleColors(scale: 1) + [SIMD3(-1, 0.5, 2), SIMD3(0.3, -0.2, 0.01), SIMD3(5000, 0, 0)] {
            #expect(close(filmic.apply(rgb), filmicDefinition(filmic, rgb), relative: 1e-10, absolute: 1e-12 * filmic.peak),
                    "\(rgb)")
        }
    }
}

/// Below the shoulder and well above the toe the transform is homogeneous (a per-channel power law between
/// two matrices), so a saturated ramp keeps its chromaticity exactly there.
@Test func filmicMidTonesKeepChromaticity() throws {
    let luma = SIMD3(0.2627, 0.6780, 0.0593)
    for filmic in [PrismFilmic.sdr(), try PrismFilmic.hdr()] {
        let w = Chromaticity(0.3127, 0.3290)
        let p = [bt2020.red, bt2020.green, bt2020.blue].map {
            Chromaticity(w.x + 0.7 * ($0.x - w.x), w.y + 0.7 * ($0.y - w.y))
        }
        let inset = bt2020.fromD50 * linearEncoding(p[0], p[1], p[2]).toD50
        var worst = 0.0
        for color in [SIMD3(1.0, 0, 0), SIMD3(0, 1, 0), SIMD3(0, 0, 1), SIMD3(1, 0.5, 0), SIMD3(0.2, 0.4, 1)] {
            var reference: Chromaticity?
            for e in stride(from: -10.0, through: 10, by: 0.1) {
                let x = color * (0.18 / simd_dot(luma, color) * exp2(e))
                let channels = inset * x
                guard channels.min() >= 0.18 * exp2(filmic.blackExposure + 8),
                    channels.max() <= 0.18 * exp2(filmic.shoulderExposure)
                else { continue }
                let xy = try #require(Chromaticity(xyz: bt2020ToD50 * filmic.apply(x)))
                if let r = reference { worst = max(worst, hypot(xy.x - r.x, xy.y - r.y)) } else { reference = xy }
            }
            #expect(reference != nil)
        }
        print("Prism Filmic mid-tone chromaticity drift (xy):", worst)
        // The window's low end keeps the toe's offset below 2^(−8γ) ≤ 1.3e-3 of a channel.
        #expect(worst < 2.5e-4)
    }
}

/// Saturated ramps hold their CIELAB hue (relative to the display peak) while they are colorful: the measured
/// drift is the hue range over the ramp, −8 to +12 stops around mid gray, where L* ≥ 10 and chroma is at least
/// 30% of the ramp's maximum. The drift comes from the shoulder, where channels compress at different rates on
/// the way to white. Measured: SDR worst 25.19° (BT.709 red), mean 10.54°; HDR 1000 worst 23.82° (BT.2020
/// red), mean 9.41°. The numbers are deterministic (the fixtures freeze them); the budgets add under 1°.
@Test func filmicHueStability() throws {
    // Linear BT.709 to BT.2020 through the shared D50 matrices; both whites are D65, so Bradford cancels.
    let toBT2020 = bt2020.fromD50 * bt709.toD50
    let hues: [(String, SIMD3<Double>)] = [
        ("2020 red", SIMD3(1, 0, 0)), ("2020 green", SIMD3(0, 1, 0)), ("2020 blue", SIMD3(0, 0, 1)),
        ("2020 cyan", SIMD3(0, 1, 1)), ("2020 magenta", SIMD3(1, 0, 1)), ("2020 yellow", SIMD3(1, 1, 0)),
        ("709 red", toBT2020 * SIMD3(1, 0, 0)), ("709 green", toBT2020 * SIMD3(0, 1, 0)),
        ("709 blue", toBT2020 * SIMD3(0, 0, 1)), ("709 cyan", toBT2020 * SIMD3(0, 1, 1)),
        ("709 magenta", toBT2020 * SIMD3(1, 0, 1)), ("709 yellow", toBT2020 * SIMD3(1, 1, 0)),
        ("709 orange", toBT2020 * SIMD3(1, 0.5, 0)), ("709 skin", toBT2020 * SIMD3(0.8, 0.55, 0.45)),
    ]
    let luma = SIMD3(0.2627, 0.6780, 0.0593)
    for (name, filmic, budget, meanBudget) in [("SDR", PrismFilmic.sdr(), 26.0, 11.0), ("HDR", try PrismFilmic.hdr(), 24.5, 10.0)] {
        var drifts = [String: Double]()
        for (hue, color) in hues {
            let points = stride(from: -8.0, through: 12, by: 0.05).map { e -> Lab in
                lab(filmic.apply(color * (0.18 / simd_dot(luma, color) * exp2(e))), white: filmic.peak)
            }
            let chroma = points.map { hypot($0.y, $0.z) }
            let limit = 0.3 * chroma.max()!
            let angles = zip(points, chroma).filter { $0.0.x >= 10 && $0.1 >= limit }.map { (point, _) -> Double in
                atan2(point.z, point.y) * 180 / Double.pi
            }
            let unwrapped = angles.map { (angle: Double) -> Double in
                let turned: Double = angle - angles[0] + 540
                return turned.truncatingRemainder(dividingBy: 360) - 180
            }
            drifts[hue] = unwrapped.max()! - unwrapped.min()!
        }
        let worst = drifts.values.max()!
        let mean = drifts.values.reduce(0, +) / Double(drifts.count)
        print("Prism Filmic \(name) CIELAB hue drift: worst \(worst)°, mean \(mean)°,",
              drifts.sorted { $0.key < $1.key }.map { "\($0.key) \(String(format: "%.2f", $0.value))" }.joined(separator: ", "))
        #expect(worst <= budget && mean <= meanBudget)
    }
}

/// No NaN or infinity for any finite input, negative channels included; the output stays in [0, peak].
@Test func filmicExtremeInputs() throws {
    let extremes: [SIMD3<Double>] = [
        SIMD3(-1, -1, -1), SIMD3(-1e300, 0, 1e300), SIMD3(.greatestFiniteMagnitude, -.greatestFiniteMagnitude, 0),
        SIMD3(.leastNonzeroMagnitude, 0, -.leastNonzeroMagnitude), SIMD3(1e-30, 5, -3), SIMD3(4, -0.5, 0.01),
        SIMD3(0, 0, 0), SIMD3(-0.0, 0, 0), SIMD3(1e30, 1e30, 1e30),
    ]
    for filmic in [PrismFilmic.sdr(), try PrismFilmic.hdr()] {
        for rgb in extremes {
            let out = filmic.apply(rgb)
            #expect(out.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= filmic.peak }, "\(rgb) → \(out)")
        }
        #expect(filmic.apply(SIMD3(-1, -1, -1)) == .zero)
        #expect(close(filmic.apply(SIMD3(repeating: 1e30)), SIMD3(repeating: filmic.peak), relative: 1e-14))
        let gpu = try onDevice(.filmicView(filmic), extremes.map { simd_clamp($0, SIMD3(repeating: -3e38), SIMD3(repeating: 3e38)) })
        #expect(gpu.allSatisfy { $0.allSatisfy { $0.isFinite && $0 >= 0 && $0 <= filmic.peak } }, "\(gpu)")
    }
    for (lb, lw, lmin, lmax) in eetfCases {
        let eetf = try BT2390ToneMap(sourceBlack: lb, sourcePeak: lw, targetBlack: lmin, targetPeak: lmax)
        let gpu = try onDevice(.bt2390ToneMap(eetf), extremes.map { simd_clamp($0, SIMD3(repeating: -3e38), SIMD3(repeating: 3e38)) })
        #expect(gpu.allSatisfy { $0.allSatisfy { $0.isFinite && $0 >= 0 } }, "\(gpu)")
    }
}

// MARK: - CPU against Metal

@Test func eetfEndpointsKeepMetalSource() throws {
    let knee = try BT2390ToneMap(sourceBlack: 0.005, sourcePeak: 1000, targetBlack: 0.1, targetPeak: 100)
    let noKnee = try BT2390ToneMap(sourcePeak: 2000, targetBlack: 0.01, targetPeak: 2000)
    let first = try knee.metalStatements(base: 7)
    let second = try noKnee.metalStatements(base: 7)
    #expect(first.source == second.source)
    #expect(first.coefficients.count == second.coefficients.count)
    #expect(first.coefficients != second.coefficients)

    let probes: [SIMD3<Double>] = [.zero, SIMD3(400, 200, 0), SIMD3(2000, 50, 1), SIMD3(4000, 1000, 0)]
    let gpu = try onDevice(.bt2390ToneMap(noKnee), probes)
    let error = worstError(gpu, probes.map(noKnee.apply), floor: 0.02)
    #expect(error.relative <= 5e-4 && error.absolute <= 2e-5)
}

@Test func filmicParametersKeepMetalSource() throws {
    let adjusted = try PrismFilmic(peak: 400, midGray: 20, contrast: 1.2, blackExposure: -10, shoulderExposure: 2,
                                   peakExposure: 9, inset: 0.2, outset: 0.4)
    let first = try PrismFilmic.sdr().metalStatements(base: 7)
    let second = try adjusted.metalStatements(base: 7)
    #expect(first.source == second.source)
    #expect(first.coefficients.count == second.coefficients.count)
    #expect(first.coefficients != second.coefficients)
}

/// The fused kernel against the CPU `Double` reference on the Float-rounded inputs, over dense ramps.
@Test func toneMappingOnDevice() throws {
    // Filmic inputs span 2^-14 … 2^12 scene-linear; EETF inputs span 2^-25 … 2 of the source peak in cd/m².
    let cases: [(String, TransformStage, scale: Double, peak: Double)] = [
        ("EETF 10000 → 100", .bt2390ToneMap(try BT2390ToneMap(sourcePeak: 10000, targetPeak: 100)), 10000 / 2048, 100),
        ("EETF 1000 → 100", .bt2390ToneMap(try BT2390ToneMap(sourcePeak: 1000, targetPeak: 100)), 1000 / 2048, 100),
        ("EETF 4000 → 1000", .bt2390ToneMap(try BT2390ToneMap(sourcePeak: 4000, targetPeak: 1000)), 4000 / 2048, 1000),
        ("EETF 0.005–1000 → 0.1–100",
         .bt2390ToneMap(try BT2390ToneMap(sourceBlack: 0.005, sourcePeak: 1000, targetBlack: 0.1, targetPeak: 100)),
         1000 / 2048, 100),
        ("Filmic SDR", .filmicView(PrismFilmic.sdr()), 1, 100),
        ("Filmic HDR 1000", .filmicView(try PrismFilmic.hdr()), 1, 1000),
        ("Filmic HDR 4000", .filmicView(try PrismFilmic.hdr(peak: 4000)), 1, 4000),
    ]
    for (name, stage, scale, peak) in cases {
        let inputs = sampleColors(scale: scale)
        let rounded = inputs.map { SIMD3<Double>(SIMD3<Float>($0)) }
        let gpu = try onDevice(stage, rounded)
        let cpu = try rounded.map { try onCPU(stage, $0) }
        let floor = 1e-5 * peak
        let error = worstError(gpu, cpu, floor: floor)
        var line = "\(name): relative \(error.relative) above \(floor) cd/m², absolute \(error.absolute) below"
        if peak == 100 {
            let differences = zip(gpu, cpu).map { Colorimetry.deltaE2000(lab($0, white: 100), lab($1, white: 100)) }
            line += ", ΔE00 p99 \(percentile99(differences)) max \(differences.max()!)"
            // Measured at most p99 0.0009 and maximum 0.0015 (the EETF's Float PQ decode); twice that and more.
            #expect(percentile99(differences) <= 0.002 && differences.max()! <= 0.005, "\(name)")
        }
        print(line)
        // Measured: EETF at most 1.0e-4 relative (the Float PQ decode near white cancels, 2e-4 by docs/video.md, "GPU runtime"),
        // Prism Filmic at most 3.1e-4 (fast exp2 and pow on the shoulder); absolute below the floor at most
        // 7.9e-10 of the peak.
        #expect(error.relative <= 5e-4 && error.absolute <= 1e-8 * peak, "\(name)")
    }
}

// MARK: - Frozen fixtures

/// Literal inputs and outputs of every public operation under `.v1`, recorded from this implementation. A change
/// to any of these numbers is a behavior change and needs a new `VideoBehaviorVersion` (docs/development.md rule 4).
/// Budget 1e-13 relative (1e-13 absolute below 1), which leaves room only for libm last-bit differences.
@Test func toneMappingFixtures() throws {
    typealias Fixture = [(SIMD3<Double>, SIMD3<Double>)]
    func check(_ name: String, _ fixture: Fixture, _ operation: (SIMD3<Double>) -> SIMD3<Double>) {
        for (input, expected) in fixture {
            let actual = operation(input)
            #expect(close(actual, expected, relative: 1e-13, absolute: 1e-13), "\(name) \(input): \(actual)")
        }
    }
    let eetfA = try BT2390ToneMap(sourcePeak: 1000, targetPeak: 100)
    check("EETF 0–1000 → 0–100", [
        (SIMD3(0.0, 0.0, 0.0), SIMD3(0.0, 0.0, 0.0)),
        (SIMD3(0.01, 0.01, 0.01), SIMD3(0.010000000000000061, 0.010000000000000061, 0.010000000000000061)),
        (SIMD3(1.0, 1.0, 1.0), SIMD3(1.0000000000000029, 1.0000000000000029, 1.0000000000000029)),
        (SIMD3(26.0, 26.0, 26.0), SIMD3(25.99999999999977, 25.99999999999977, 25.99999999999977)),
        (SIMD3(203.0, 203.0, 203.0), SIMD3(88.2436405386478, 88.2436405386478, 88.2436405386478)),
        (SIMD3(600.0, 600.0, 600.0), SIMD3(99.57535197282645, 99.57535197282645, 99.57535197282645)),
        (SIMD3(1000.0, 1000.0, 1000.0), SIMD3(100.00000000000524, 100.00000000000524, 100.00000000000524)),
        (SIMD3(5000.0, 5000.0, 5000.0), SIMD3(100.00000000000524, 100.00000000000524, 100.00000000000524)),
        (SIMD3(800.0, 120.0, 5.0), SIMD3(99.96434781462699, 14.994652172194048, 0.6247771738414187)),
        (SIMD3(2.0, 30.0, 400.0), SIMD3(0.48799204667540547, 7.3198807001310815, 97.59840933508109)),
        (SIMD3(-3.0, 50.0, 10.0), SIMD3(0.0, 46.14295475466458, 9.228590950932917)),
    ]) { eetfA.apply($0) }
    let eetfB = try BT2390ToneMap(sourceBlack: 0.005, sourcePeak: 4000, targetBlack: 0.1, targetPeak: 600)
    check("EETF 0.005–4000 → 0.1–600", [
        (SIMD3(0.0, 0.0, 0.0), SIMD3(0.09999999999999992, 0.09999999999999992, 0.09999999999999992)),
        (SIMD3(0.01, 0.01, 0.01), SIMD3(0.12045510546390546, 0.12045510546390546, 0.12045510546390546)),
        (SIMD3(1.0, 1.0, 1.0), SIMD3(1.5759090990970133, 1.5759090990970133, 1.5759090990970133)),
        (SIMD3(26.0, 26.0, 26.0), SIMD3(27.70599710257525, 27.70599710257525, 27.70599710257525)),
        (SIMD3(203.0, 203.0, 203.0), SIMD3(204.59417503610837, 204.59417503610837, 204.59417503610837)),
        (SIMD3(600.0, 600.0, 600.0), SIMD3(453.1117146215715, 453.1117146215715, 453.1117146215715)),
        (SIMD3(1000.0, 1000.0, 1000.0), SIMD3(538.2288915017018, 538.2288915017018, 538.2288915017018)),
        (SIMD3(5000.0, 5000.0, 5000.0), SIMD3(600.7645912845703, 600.7645912845703, 600.7645912845703)),
        (SIMD3(800.0, 120.0, 5.0), SIMD3(505.73044945256913, 75.85956741788537, 3.1608153090785573)),
        (SIMD3(2.0, 30.0, 400.0), SIMD3(1.816108988379618, 27.24163482569427, 363.2217976759236)),
        (SIMD3(-3.0, 50.0, 10.0), SIMD3(0.0, 51.86083709979697, 10.372167419959395)),
    ]) { eetfB.apply($0) }
    let sdr = PrismFilmic.sdr()
    check("Prism Filmic SDR", [
        (SIMD3(0.0, 0.0, 0.0), SIMD3(0.0, 0.0, 0.0)),
        (SIMD3(0.001, 0.001, 0.001), SIMD3(0.010871574274596453, 0.01087157427459647, 0.010871574274596459)),
        (SIMD3(0.18, 0.18, 0.18), SIMD3(11.699185725296083, 11.699185725296077, 11.699185725296084)),
        (SIMD3(1.0, 1.0, 1.0), SIMD3(72.08185238640463, 72.08185238640468, 72.08185238640465)),
        (SIMD3(4.0, 4.0, 4.0), SIMD3(98.1939661424036, 98.19396614240357, 98.19396614240362)),
        (SIMD3(16.0, 16.0, 16.0), SIMD3(99.99999997962976, 99.9999999796297, 99.99999997962978)),
        (SIMD3(200.0, 200.0, 200.0), SIMD3(99.99999999999996, 99.99999999999993, 100.0)),
        (SIMD3(0.5, 0.05, 0.01), SIMD3(43.19422569762033, 0.8274803162269369, 0.0)),
        (SIMD3(0.02, 0.3, 0.9), SIMD3(0.0, 25.054404651016014, 72.81188192800536)),
        (SIMD3(8.0, 1.0, 0.1), SIMD3(100.0, 85.78975290232678, 61.02842543515711)),
        (SIMD3(-0.2, 0.4, 1.5), SIMD3(0.0, 40.534827250985295, 93.736252443021)),
        (SIMD3(0.3, 0.25, 0.2), SIMD3(23.12937687448891, 18.1517493822719, 13.40883520174522)),
    ]) { sdr.apply($0) }
    let hdr = try PrismFilmic.hdr()
    check("Prism Filmic HDR 1000", [
        (SIMD3(0.0, 0.0, 0.0), SIMD3(0.0, 0.0, 0.0)),
        (SIMD3(0.001, 0.001, 0.001), SIMD3(0.0497941230966005, 0.049794123096600626, 0.04979412309660052)),
        (SIMD3(0.18, 0.18, 0.18), SIMD3(25.931225630663818, 25.931225630663807, 25.93122563066383)),
        (SIMD3(1.0, 1.0, 1.0), SIMD3(203.00819087188015, 203.0081908718806, 203.00819087188017)),
        (SIMD3(4.0, 4.0, 4.0), SIMD3(627.0738945004623, 627.0738945004622, 627.0738945004625)),
        (SIMD3(16.0, 16.0, 16.0), SIMD3(930.283759821733, 930.2837598217327, 930.2837598217335)),
        (SIMD3(200.0, 200.0, 200.0), SIMD3(999.9999999999995, 999.9999999999992, 1000.0)),
        (SIMD3(0.5, 0.05, 0.01), SIMD3(85.5241889749413, 4.010075408737117, 0.0)),
        (SIMD3(0.02, 0.3, 0.9), SIMD3(0.0, 45.96549397200647, 175.69285184097092)),
        (SIMD3(8.0, 1.0, 0.1), SIMD3(920.6838999393514, 284.3127534929456, 81.97602246524157)),
        (SIMD3(-0.2, 0.4, 1.5), SIMD3(0.0, 63.21220024032162, 316.1864444755939)),
        (SIMD3(0.3, 0.25, 0.2), SIMD3(47.775597922325915, 38.433264180259, 29.351628997185706)),
    ]) { hdr.apply($0) }
    let hdr4000 = try PrismFilmic.hdr(peak: 4000)
    check("Prism Filmic HDR 4000", [
        (SIMD3(0.0, 0.0, 0.0), SIMD3(0.0, 0.0, 0.0)),
        (SIMD3(0.001, 0.001, 0.001), SIMD3(0.0497941230966005, 0.049794123096600626, 0.04979412309660052)),
        (SIMD3(0.18, 0.18, 0.18), SIMD3(25.931225630663818, 25.931225630663807, 25.93122563066383)),
        (SIMD3(1.0, 1.0, 1.0), SIMD3(203.0081908718801, 203.00819087188057, 203.00819087188012)),
        (SIMD3(4.0, 4.0, 4.0), SIMD3(853.3396726137477, 853.3396726137472, 853.3396726137477)),
        (SIMD3(16.0, 16.0, 16.0), SIMD3(2263.0485112761658, 2263.0485112761644, 2263.048511276166)),
        (SIMD3(200.0, 200.0, 200.0), SIMD3(3999.999999999998, 3999.999999999997, 4000.0)),
        (SIMD3(0.5, 0.05, 0.01), SIMD3(85.5241889749413, 4.010075408737117, 0.0)),
        (SIMD3(0.02, 0.3, 0.9), SIMD3(0.0, 45.96549397200647, 175.69285184097092)),
        (SIMD3(8.0, 1.0, 0.1), SIMD3(1559.538447074082, 235.6699494150393, 18.338315218422608)),
        (SIMD3(-0.2, 0.4, 1.5), SIMD3(0.0, 62.707431451414244, 319.64870955743004)),
        (SIMD3(0.3, 0.25, 0.2), SIMD3(47.775597922325915, 38.433264180259, 29.351628997185706)),
    ]) { hdr4000.apply($0) }
    check("BT.2408 PQ display light", [
        (SIMD3(0.0, 0.0, 0.0), SIMD3(0.0, 0.0, 0.0)),
        (SIMD3(0.01, 0.01, 0.01), SIMD3(2.0300000000000002, 2.0300000000000002, 2.0300000000000002)),
        (SIMD3(0.18, 0.18, 0.18), SIMD3(36.54, 36.54, 36.54)),
        (SIMD3(1.0, 1.0, 1.0), SIMD3(203.0, 203.0, 203.0)),
        (SIMD3(0.8, 0.4, 0.1), SIMD3(162.4, 81.2, 20.3)),
        (SIMD3(1.1, -0.05, 0.5), SIMD3(223.3, -10.15, 101.5)),
    ]) { BT2408.pqDisplayLight(fromSDR: $0) }
    check("BT.2408 HLG from SDR display light", [
        (SIMD3(0.0, 0.0, 0.0), SIMD3(0.0, 0.0, 0.0)),
        (SIMD3(0.01, 0.01, 0.01), SIMD3(0.00570488242531327, 0.00570488242531327, 0.00570488242531327)),
        (SIMD3(0.18, 0.18, 0.18), SIMD3(0.06343181221947149, 0.06343181221947149, 0.06343181221947149)),
        (SIMD3(1.0, 1.0, 1.0), SIMD3(0.2647971856240786, 0.2647971856240786, 0.2647971856240786)),
        (SIMD3(0.8, 0.4, 0.1), SIMD3(0.23880244483807372, 0.11940122241903686, 0.029850305604759216)),
        (SIMD3(1.1, -0.05, 0.5), SIMD3(0.35911734994090755, -0.01632351590640489, 0.16323515906404887)),
    ]) { BT2408.hlgSceneLight(fromSDRDisplay: $0) }
    check("BT.2408 HLG from SDR scene light", [
        (SIMD3(0.0, 0.0, 0.0), SIMD3(0.0, 0.0, 0.0)),
        (SIMD3(0.01, 0.01, 0.01), SIMD3(0.0026496256042100727, 0.0026496256042100727, 0.0026496256042100727)),
        (SIMD3(0.18, 0.18, 0.18), SIMD3(0.0476932608757813, 0.0476932608757813, 0.0476932608757813)),
        (SIMD3(1.0, 1.0, 1.0), SIMD3(0.26496256042100724, 0.26496256042100724, 0.26496256042100724)),
        (SIMD3(0.8, 0.4, 0.1), SIMD3(0.2119700483368058, 0.1059850241684029, 0.026496256042100725)),
        (SIMD3(1.1, -0.05, 0.5), SIMD3(0.291458816463108, -0.013248128021050362, 0.13248128021050362)),
    ]) { BT2408.hlgSceneLight(fromSDRScene: $0) }
    // The stages in a plan give the same numbers as `apply`.
    for (stage, f) in [(TransformStage.bt2390ToneMap(eetfB), { eetfB.apply($0) }), (.filmicView(sdr), { sdr.apply($0) })] {
        for rgb in [SIMD3(0.3, 2.0, 40.0), SIMD3(900.0, 5.0, 0.0)] { #expect(try onCPU(stage, rgb) == f(rgb)) }
    }
}

/// Peak and mid gray travel to the GPU as Float coefficients, so values that underflow Float are rejected.
@Test func filmicRejectsPeaksBelowFloatRange() throws {
    let sdr = PrismFilmic.sdr()
    func filmic(peak: Double, midGray: Double) throws -> PrismFilmic {
        try PrismFilmic(peak: peak, midGray: midGray, contrast: sdr.contrast, blackExposure: sdr.blackExposure,
                        shoulderExposure: sdr.shoulderExposure, peakExposure: sdr.peakExposure,
                        inset: sdr.inset, outset: sdr.outset)
    }
    #expect(throws: ColorError.self) { try filmic(peak: 1e-100, midGray: 1e-101) }
    #expect(throws: ColorError.self) { try filmic(peak: 100, midGray: 1e-50) }
    _ = try filmic(peak: sdr.peak, midGray: sdr.midGray)
}
